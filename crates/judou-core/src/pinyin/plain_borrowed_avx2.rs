//! AVX2 variant of `convert_plain_borrowed`. Implements the 5-stage
//! pipeline from design spec §7.2 at 16 chars/iter.
//!
//! # Safety
//! The entry function `convert_plain_borrowed_avx2` is itself `unsafe`:
//! its body executes `#[target_feature(enable = "avx2,bmi2,fma")]` code
//! unconditionally, so the caller must have already runtime-verified
//! that the host CPU advertises `avx2`, `bmi2`, and `fma`. The inner
//! `#[target_feature]` worker stays `unsafe` and is invoked only from
//! inside the trampoline. Keeping the feature gate in the caller
//! (Task 3.6's runtime dispatcher) instead of the trampoline body keeps
//! the is-enabled check out of the hot path.

#![cfg(target_arch = "x86_64")]
// Task 3.4: this module is defined standalone and unit-tested in
// isolation; Task 3.6 wires the runtime dispatcher that makes
// `convert_plain_borrowed_avx2` reachable from release builds. Until
// then, the release (non-test) build sees the whole module as
// unreachable dead code — which is expected.
#![allow(dead_code)]
// Every worker carries `#[target_feature(enable = "avx2,...")]`, so the
// whole body is an unsafe context. The redundant per-call `unsafe` blocks
// spelled out in the spec keep the intrinsics visually marked; silencing
// the lint here keeps the spec's shape without 26 boilerplate warnings.
#![allow(unused_unsafe)]

use core::arch::x86_64::*;
use std::borrow::Cow;

use crate::dict::DictData;
use crate::pinyin::PinyinConverter;
use crate::pinyin::plain_borrowed_scalar::{resolve_polyphonic, resolve_sentinel_single_slot};
use crate::pinyin::plain_cow_writer::PlainCowWriter;
use crate::pinyin::plain_tables::{
    PLAIN_PTR_BY_CP, PLAIN_STRING_POOL, plain_ptr_is_sentinel, plain_ptr_len, plain_ptr_offset,
};

use super::format::format_syllable_with;
use super::{CJK_BASE, CJK_LIMIT, PinyinOptions, PinyinStyle};

// ---------------------------------------------------------------------------
// Safe entry + inner worker
// ---------------------------------------------------------------------------

/// Trampoline into the AVX2 Plain converter. Runs the
/// `#[target_feature(enable = "avx2,bmi2,fma")]` worker unconditionally.
///
/// # Safety
/// The caller MUST have runtime-verified all three target features
/// before calling, e.g.:
///
/// ```ignore
/// if is_x86_feature_detected!("avx2")
///     && is_x86_feature_detected!("bmi2")
///     && is_x86_feature_detected!("fma")
/// {
///     unsafe { convert_plain_borrowed_avx2(conv, input) }
/// } else {
///     convert_plain_borrowed_scalar(conv, input)
/// }
/// ```
///
/// The runtime dispatcher (Task 3.6) is the one-and-only in-crate caller
/// that satisfies this contract; keeping the gate at the dispatcher
/// level (rather than inside this body) keeps the feature check out of
/// the Plain hot path.
pub unsafe fn convert_plain_borrowed_avx2(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    // SAFETY: caller's contract guarantees avx2 + bmi2 + fma are present.
    unsafe { convert_plain_borrowed_avx2_inner(conv, input) }
}

#[target_feature(enable = "avx2,bmi2,fma")]
unsafe fn convert_plain_borrowed_avx2_inner(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    let bytes = input.as_bytes();
    // Writer capacity mirrors the scalar path: every emitted slot
    // consumes ≥ 1 input byte, so `input.len()` is a safe upper bound.
    let mut writer = PlainCowWriter::with_capacity(input.len());
    let mut out_idx: usize = 0;
    let mut pos: usize = 0;
    // Resolve the phrase-starter bitset once; the base pointer stays
    // stable for the whole run and is fed to Stage B's gather.
    let bitset_ptr = DictData::global().pinyin_phrase_starter_bitset().as_ptr() as *const i32;

    while pos < bytes.len() {
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            emit_ascii_range(&mut writer, &mut out_idx, &input[pos..pos + skip]);
            pos += skip;
            continue;
        }

        if bytes[pos] < 0x80 {
            // simd::ascii_skip returned 0 on an ASCII byte (can happen on
            // very short tails). Emit it one byte at a time to preserve
            // scalar-path per-byte allocation behaviour.
            emit_ascii_range(&mut writer, &mut out_idx, &input[pos..pos + 1]);
            pos += 1;
            continue;
        }

        if is_cjk_lead(bytes[pos]) {
            let run_end = classify_cjk_run_end(bytes, pos);
            let run_chars = (run_end - pos) / 3;
            if run_chars >= 16 {
                let consumed_chars = unsafe {
                    avx2_cjk_run(
                        conv,
                        input,
                        pos,
                        run_end,
                        &mut writer,
                        &mut out_idx,
                        bitset_ptr,
                    )
                };
                if consumed_chars > 0 {
                    pos += consumed_chars * 3;
                    continue;
                }
                // SIMD couldn't enter (insufficient over-read margin at
                // end of buffer); fall back to scalar for this whole run.
                let consumed_bytes =
                    scalar_tail(conv, input, pos, run_end, &mut writer, &mut out_idx);
                pos += consumed_bytes;
                continue;
            }
            if run_chars > 0 {
                let consumed_bytes =
                    scalar_tail(conv, input, pos, run_end, &mut writer, &mut out_idx);
                pos += consumed_bytes;
                continue;
            }
            // run_chars == 0: is_cjk_lead said yes but classify_cjk_run_end
            // rejected (malformed continuation bytes). Fall through to
            // single-char passthrough.
        }

        let ch_len = emit_single_non_cjk(conv, input, pos, &mut writer, &mut out_idx);
        pos += ch_len;
    }

    writer.finish()
}

// ---------------------------------------------------------------------------
// Helpers — outer-loop bookkeeping
// ---------------------------------------------------------------------------

/// Returns `true` if `b` could plausibly be the UTF-8 lead byte of a CJK
/// Unified Ideograph (U+4E00..U+A000). The actual CJK classification is
/// confirmed after decode via the flat-table range check
/// (`CJK_BASE..CJK_LIMIT`); this is a cheap pre-filter. `0xE4..=0xE9`
/// covers U+4000..U+A000 — a superset of the flat table, but the
/// downstream range check tightens it.
#[inline]
fn is_cjk_lead(b: u8) -> bool {
    matches!(b, 0xE4..=0xE9)
}

/// Return the byte offset in `bytes` where the run of CJK lead bytes
/// starting at `start` ends. The run extends while every 3-byte group
/// has a CJK lead byte followed by two UTF-8 continuation bytes
/// (`0x80..=0xBF`). The returned offset is guaranteed to be
/// `start + 3 * n` for some `n >= 0`.
#[inline]
fn classify_cjk_run_end(bytes: &[u8], start: usize) -> usize {
    let mut p = start;
    while p + 3 <= bytes.len()
        && is_cjk_lead(bytes[p])
        && (bytes[p + 1] & 0xC0) == 0x80
        && (bytes[p + 2] & 0xC0) == 0x80
        // Reject U+4000..U+4E00 (lead=0xE4 but cont1 < 0xB8). Without
        // this, the SIMD gather in `avx2_cjk_run`/`gather_packed` would
        // index `PLAIN_PTR_BY_CP` with negative offsets on real input
        // containing codepoints like U+47DE (common in rare CJK blocks
        // the flat table doesn't cover). Invariant relied on by
        // `gather_packed`'s SAFETY clause: every classified lane has
        // `cp >= CJK_BASE`. Upper bound (`cp < CJK_LIMIT = U+A000`) is
        // automatic because `is_cjk_lead` caps lead at 0xE9.
        && !(bytes[p] == 0xE4 && bytes[p + 1] < 0xB8)
    {
        p += 3;
    }
    p
}

/// Emit one `Cow::Owned(String)` per byte of a pure-ASCII slice, matching
/// the per-byte allocation behaviour of `convert_plain_borrowed_scalar`'s
/// ASCII fast-skip block.
#[inline]
fn emit_ascii_range(writer: &mut PlainCowWriter, out_idx: &mut usize, s: &str) {
    for i in 0..s.len() {
        // SAFETY: `*out_idx < writer.capacity()`; capacity is `input.len()`
        // and we emit at most one slot per input byte.
        unsafe {
            writer.write_owned(*out_idx, s[i..i + 1].to_owned());
        }
        *out_idx += 1;
    }
    writer.commit_up_to(*out_idx);
}

/// Emit one slot for a single non-CJK multi-byte character. Mirrors the
/// scalar path's "non-CJK non-ASCII" branch. Returns the char's UTF-8
/// length in bytes.
#[inline]
fn emit_single_non_cjk(
    conv: &PinyinConverter<'_>,
    input: &str,
    pos: usize,
    writer: &mut PlainCowWriter,
    out_idx: &mut usize,
) -> usize {
    // SAFETY: `pos` is a UTF-8 char boundary (the outer loop only
    // advances by byte counts that end on a char boundary).
    let ch = unsafe { input[pos..].chars().next().unwrap_unchecked() };
    let ch_len = ch.len_utf8();
    let cp = ch as u32;

    if (CJK_BASE..CJK_LIMIT).contains(&cp) {
        // A CJK char that slipped past the outer classifier
        // (e.g. the `run_chars == 0` edge case). Resolve via the
        // polyphonic slow path so phrase-trie matches aren't lost.
        let tail = &input.as_bytes()[pos..];
        let consumed = resolve_polyphonic(conv, tail, ch, ch_len, writer, out_idx);
        writer.commit_up_to(*out_idx);
        return consumed;
    }

    if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
        let s = conv
            .syllables
            .get(reading_idx as usize)
            .copied()
            .unwrap_or("?");
        let owned = format_syllable_with(s, &PinyinOptions::with_style(PinyinStyle::Plain));
        // SAFETY: `*out_idx < writer.capacity()`.
        unsafe {
            writer.write_owned(*out_idx, owned);
        }
    } else {
        // SAFETY: same as above.
        unsafe {
            writer.write_owned(*out_idx, ch.to_string());
        }
    }
    *out_idx += 1;
    writer.commit_up_to(*out_idx);
    ch_len
}

/// Scalar fallback for a sub-16-char CJK run. Walks chars one at a
/// time, delegating to the same helpers the scalar path uses, so any
/// phrase-trie / char-trie matches stay consistent. Returns the number
/// of input bytes consumed (always a multiple of 3).
#[inline]
fn scalar_tail(
    conv: &PinyinConverter<'_>,
    input: &str,
    start: usize,
    end: usize,
    writer: &mut PlainCowWriter,
    out_idx: &mut usize,
) -> usize {
    let bytes = input.as_bytes();
    let mut pos = start;
    while pos < end {
        // SAFETY: `pos` is on a CJK UTF-8 boundary (guaranteed by
        // `classify_cjk_run_end`).
        let ch = unsafe { input[pos..].chars().next().unwrap_unchecked() };
        let ch_len = ch.len_utf8();
        let cp = ch as u32;
        let tail = &bytes[pos..];

        // `classify_cjk_run_end` classifies by UTF-8 lead byte (0xE4..=0xE9),
        // which admits U+4000..U+4E00 — three-byte codepoints that are not
        // real CJK Unified Ideographs. Guard the flat-table index exactly
        // as the scalar hot loop does, routing stray BMP-adjacent
        // codepoints through the non-CJK branch instead of panicking on
        // an out-of-bounds index.
        if !(CJK_BASE..CJK_LIMIT).contains(&cp) {
            let consumed = emit_single_non_cjk(conv, input, pos, writer, out_idx);
            pos += consumed;
            continue;
        }

        // Phrase-trie longest-prefix match BEFORE flat-table
        // classification — mirrors the scalar hot loop.
        if let Some((matched_len, value_bytes)) = conv.phrase_trie.longest_prefix_match(tail)
            && matched_len > ch_len
        {
            debug_assert!(matched_len % 3 == 0);
            let char_count = matched_len / 3;
            if let Some(index_bytes) = conv
                .phrase_trie
                .phrase_pinyin_indices_bytes(value_bytes, char_count)
                && !index_bytes.is_empty()
            {
                super::plain_borrowed_scalar::emit_phrase_indices_from_bytes(
                    writer,
                    out_idx,
                    index_bytes,
                );
                writer.commit_up_to(*out_idx);
                pos += matched_len;
                continue;
            }
        }

        let idx = (cp - CJK_BASE) as usize;
        let sidx = conv.flat_table[idx];
        if sidx == super::POLYPHONIC {
            let consumed = resolve_polyphonic(conv, tail, ch, ch_len, writer, out_idx);
            writer.commit_up_to(*out_idx);
            pos += consumed;
            continue;
        }

        // Monophonic CJK lane — direct-gather.
        let packed = PLAIN_PTR_BY_CP[idx];
        if plain_ptr_is_sentinel(packed) {
            // Defence-in-depth: spec §6.3 invariant 3 forbids this on
            // live flat slots, but fall back to the runtime formatter
            // rather than UB on a bogus slice.
            let s = conv.syllables.get(sidx as usize).copied().unwrap_or("?");
            let owned = format_syllable_with(s, &PinyinOptions::with_style(PinyinStyle::Plain));
            unsafe {
                writer.write_owned(*out_idx, owned);
            }
        } else {
            let offset = plain_ptr_offset(packed) as usize;
            let len = plain_ptr_len(packed) as usize;
            // SAFETY: build.rs enforces offset+len <= pool.len() and UTF-8.
            let s: &'static str =
                unsafe { std::str::from_utf8_unchecked(&PLAIN_STRING_POOL[offset..offset + len]) };
            unsafe {
                writer.write_borrowed(*out_idx, s);
            }
        }
        *out_idx += 1;
        writer.commit_up_to(*out_idx);
        pos += ch_len;
    }
    pos - start
}

// ---------------------------------------------------------------------------
// Stage A — SIMD UTF-8 decode (16 CJK chars → two 8×i32 lanes)
// ---------------------------------------------------------------------------

/// Decode 16 consecutive 3-byte CJK UTF-8 chars starting at `chunk_ptr`
/// into two `__m256i` lanes each holding 8 codepoints (lo: chars 0..8,
/// hi: chars 8..16).
///
/// Implementation note: `_mm256_shuffle_epi8` is a per-128-bit-lane
/// operation, so a naive 32-byte load does not line up with char
/// boundaries in the high lane of each register (16 isn't divisible by
/// 3). We therefore issue four independent 16-byte loads at offsets
/// `0, 12, 24, 36` — each window holds exactly four 3-byte chars
/// starting on a char boundary at offset 0 — and splice the results
/// into the two `__m256i` outputs.
///
/// # Safety
/// The 48 bytes at `chunk_ptr..chunk_ptr+48` must be a valid UTF-8
/// slice where every char is a 3-byte sequence (`0xEx 0x8y 0x8y`).
/// The four 16-byte loads start at offsets `0`, `12`, `24`, `36`, so
/// the highest-addressed load reads bytes `[36, 52)` relative to
/// `chunk_ptr`. The caller must therefore ensure that at least 52
/// bytes are readable from `chunk_ptr` — i.e. `chunk_ptr` points into
/// an owned buffer whose end is `>= chunk_ptr + 52`. Bytes `[48, 52)`
/// are read but never consumed by the shuffle masks (the masks only
/// index bytes `[0, 12)` inside each 16-byte window).
///
/// `avx2_cjk_run`'s inner-loop gate `pos + 52 <= bytes.len()` (where
/// `bytes = input.as_bytes()`) is the concrete guarantee that satisfies
/// this precondition: `chunk_ptr = bytes.as_ptr().add(pos)`, and
/// `bytes.len() - pos >= 52` means every one of the four loads stays
/// within the owned `&str` buffer. When fewer than 52 bytes remain,
/// the SIMD loop exits and the remainder is handed to `scalar_tail`.
#[target_feature(enable = "avx2")]
unsafe fn decode16_cjk(chunk_ptr: *const u8) -> (__m256i, __m256i) {
    // Four 16-byte unaligned loads, each starting on a char boundary.
    let w0 = unsafe { _mm_loadu_si128(chunk_ptr as *const __m128i) };
    let w1 = unsafe { _mm_loadu_si128(chunk_ptr.add(12) as *const __m128i) };
    let w2 = unsafe { _mm_loadu_si128(chunk_ptr.add(24) as *const __m128i) };
    let w3 = unsafe { _mm_loadu_si128(chunk_ptr.add(36) as *const __m128i) };

    // Per-128-bit-lane byte shuffles: pull bytes 0/3/6/9 as lead bytes,
    // 1/4/7/10 as c1 bytes, 2/5/8/11 as c2 bytes. One 16-byte window =
    // 4 codepoints.
    #[rustfmt::skip]
    const SHUF_LEAD_128: [i8; 16] = [
         0, -1, -1, -1,  3, -1, -1, -1,  6, -1, -1, -1,  9, -1, -1, -1,
    ];
    #[rustfmt::skip]
    const SHUF_C1_128: [i8; 16] = [
         1, -1, -1, -1,  4, -1, -1, -1,  7, -1, -1, -1, 10, -1, -1, -1,
    ];
    #[rustfmt::skip]
    const SHUF_C2_128: [i8; 16] = [
         2, -1, -1, -1,  5, -1, -1, -1,  8, -1, -1, -1, 11, -1, -1, -1,
    ];
    let m_lead = unsafe { _mm_loadu_si128(SHUF_LEAD_128.as_ptr() as *const __m128i) };
    let m_c1 = unsafe { _mm_loadu_si128(SHUF_C1_128.as_ptr() as *const __m128i) };
    let m_c2 = unsafe { _mm_loadu_si128(SHUF_C2_128.as_ptr() as *const __m128i) };

    let lead0 = unsafe { _mm_shuffle_epi8(w0, m_lead) };
    let c1_0 = unsafe { _mm_shuffle_epi8(w0, m_c1) };
    let c2_0 = unsafe { _mm_shuffle_epi8(w0, m_c2) };
    let lead1 = unsafe { _mm_shuffle_epi8(w1, m_lead) };
    let c1_1 = unsafe { _mm_shuffle_epi8(w1, m_c1) };
    let c2_1 = unsafe { _mm_shuffle_epi8(w1, m_c2) };
    let lead2 = unsafe { _mm_shuffle_epi8(w2, m_lead) };
    let c1_2 = unsafe { _mm_shuffle_epi8(w2, m_c1) };
    let c2_2 = unsafe { _mm_shuffle_epi8(w2, m_c2) };
    let lead3 = unsafe { _mm_shuffle_epi8(w3, m_lead) };
    let c1_3 = unsafe { _mm_shuffle_epi8(w3, m_c1) };
    let c2_3 = unsafe { _mm_shuffle_epi8(w3, m_c2) };

    // Splice the four 4-char 128-bit halves into two 8-char 256-bit regs.
    let lead_lo = unsafe { _mm256_set_m128i(lead1, lead0) };
    let c1_lo = unsafe { _mm256_set_m128i(c1_1, c1_0) };
    let c2_lo = unsafe { _mm256_set_m128i(c2_1, c2_0) };
    let lead_hi = unsafe { _mm256_set_m128i(lead3, lead2) };
    let c1_hi = unsafe { _mm256_set_m128i(c1_3, c1_2) };
    let c2_hi = unsafe { _mm256_set_m128i(c2_3, c2_2) };

    let mask0f = unsafe { _mm256_set1_epi32(0x0F) };
    let mask3f = unsafe { _mm256_set1_epi32(0x3F) };

    // cp = ((lead & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F)
    let a = unsafe {
        _mm256_or_si256(
            _mm256_or_si256(
                _mm256_slli_epi32(_mm256_and_si256(lead_lo, mask0f), 12),
                _mm256_slli_epi32(_mm256_and_si256(c1_lo, mask3f), 6),
            ),
            _mm256_and_si256(c2_lo, mask3f),
        )
    };
    let b = unsafe {
        _mm256_or_si256(
            _mm256_or_si256(
                _mm256_slli_epi32(_mm256_and_si256(lead_hi, mask0f), 12),
                _mm256_slli_epi32(_mm256_and_si256(c1_hi, mask3f), 6),
            ),
            _mm256_and_si256(c2_hi, mask3f),
        )
    };
    (a, b)
}

// ---------------------------------------------------------------------------
// Stage B — phrase-starter bitset mask (8 lanes at a time)
// ---------------------------------------------------------------------------

/// Returns a 32-bit packed mask (`_mm256_movemask_epi8` result) where a
/// non-zero nibble in lane `i` (i.e. bits `4i..4i+4`) means codepoint
/// lane `i` is a phrase starter (spec §6.3 invariant 4).
///
/// # Safety
/// `cps` lanes must be codepoints in `CJK_BASE..CJK_LIMIT`. Out-of-range
/// lanes may gather nonsense bits; the caller is expected to classify
/// via the CJK run-extent check before calling.
#[target_feature(enable = "avx2,bmi2")]
unsafe fn phrase_starter_mask(cps: __m256i, base_ptr: *const i32) -> u32 {
    let base = unsafe { _mm256_set1_epi32(CJK_BASE as i32) };
    let off = unsafe { _mm256_sub_epi32(cps, base) };
    // Split each 64-bit bitset word into two 32-bit halves so
    // i32-gather can address them. `word_idx = off / 64`; effective
    // 32-bit word index = `word_idx * 2 (+ 1 if bit_idx >= 32)`.
    let word_idx = unsafe { _mm256_srli_epi32(off, 6) };
    let bit_idx = unsafe { _mm256_and_si256(off, _mm256_set1_epi32(63)) };
    let lo = unsafe { _mm256_i32gather_epi32::<4>(base_ptr, _mm256_slli_epi32(word_idx, 1)) };
    let hi = unsafe {
        _mm256_i32gather_epi32::<4>(
            base_ptr,
            _mm256_add_epi32(_mm256_slli_epi32(word_idx, 1), _mm256_set1_epi32(1)),
        )
    };
    let hi_select = unsafe { _mm256_cmpgt_epi32(bit_idx, _mm256_set1_epi32(31)) };
    let word = unsafe { _mm256_blendv_epi8(lo, hi, hi_select) };
    let sh = unsafe { _mm256_and_si256(bit_idx, _mm256_set1_epi32(31)) };
    let shifted = unsafe { _mm256_srlv_epi32(word, sh) };
    let bit = unsafe { _mm256_and_si256(shifted, _mm256_set1_epi32(1)) };
    let nz = unsafe { _mm256_cmpgt_epi32(bit, _mm256_setzero_si256()) };
    unsafe { _mm256_movemask_epi8(nz) as u32 }
}

// ---------------------------------------------------------------------------
// Stage C — packed-ptr gather
// ---------------------------------------------------------------------------

/// Gather 8 packed 24:8 (offset:len) pointer words from `PLAIN_PTR_BY_CP`
/// in a single `vpgatherdd`.
///
/// # Safety
/// `cps` lanes must be codepoints in `CJK_BASE..CJK_LIMIT` so the
/// computed offset `cp - CJK_BASE` is `< PLAIN_PTR_BY_CP.len()` (0x5200).
#[target_feature(enable = "avx2")]
unsafe fn gather_packed(cps: __m256i) -> __m256i {
    let base = unsafe { _mm256_set1_epi32(CJK_BASE as i32) };
    let off = unsafe { _mm256_sub_epi32(cps, base) };
    // SAFETY: off values are < 0x5200 after CJK classification.
    unsafe { _mm256_i32gather_epi32::<4>(PLAIN_PTR_BY_CP.as_ptr() as *const i32, off) }
}

// ---------------------------------------------------------------------------
// Stage D — vectorised Cow::Borrowed writer (8 lanes / block)
// ---------------------------------------------------------------------------

/// Writes one 8-lane block of packed pointers into the writer. For each
/// non-sentinel lane, emits a `Cow::Borrowed` pointing at the pool
/// slice; for sentinel lanes, records the lane in `sentinel_bitmap` so
/// Stage E can resolve them later. `block_index` is 0 for the low 8
/// lanes of a 16-char iteration and 1 for the high 8 lanes.
///
/// # Safety
/// `packed` must hold 8 packed `u32` pointer entries consistent with
/// `PLAIN_PTR_BY_CP`. `*out_idx + 8 <= writer.capacity()`.
#[target_feature(enable = "avx2")]
unsafe fn commit_lane_block(
    packed: __m256i,
    writer: &mut PlainCowWriter,
    out_idx: &mut usize,
    sentinel_bitmap: &mut u32,
    block_index: u32,
) {
    // A lane is a sentinel iff its packed value equals `u32::MAX`
    // (spec §6.3 invariant 3). movemask returns 4 bits per i32 lane.
    let all_ones = unsafe { _mm256_set1_epi32(-1) };
    let is_sent = unsafe { _mm256_cmpeq_epi32(packed, all_ones) };
    let smask = unsafe { _mm256_movemask_epi8(is_sent) as u32 };

    // Materialise the packed vector so we can walk the 8 lanes scalarly.
    // Note: we still need the stack buffer because the packed entries
    // encode offset/len into `PLAIN_STRING_POOL`, not the
    // `Cow<'static, str>` representation (which is a non-repr(C) enum —
    // spec §11 forbids hand-rolling its store layout). A direct
    // `_mm256_storeu_si256` into the `Vec<Cow>` spare capacity would be
    // UB on that layout, so the vector store targets a u32 scratch buffer
    // and each lane still funnels through `write_borrowed`, which delegates
    // to `ptr::write(slot, Cow::Borrowed(..))`.
    let mut buf: [u32; 8] = [0; 8];
    unsafe {
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, packed);
    }

    // Approach G fast path: when no lane is a sentinel (the overwhelming
    // common case on real CJK text — phrase-starter bailout already ran,
    // so this block is dominated by monophonic characters with live pool
    // entries), the per-lane `plain_ptr_is_sentinel` branch is dead and
    // only inhibits LLVM from scheduling the 8 `write_borrowed` stores
    // freely. Emit 8 straight-line borrowed-writes with no dynamic
    // branches and skip the nibble-collapse loop that feeds Stage E.
    if smask == 0 {
        let pool_base = PLAIN_STRING_POOL.as_ptr();
        let base_idx = *out_idx;
        for i in 0..8 {
            // SAFETY: `i < 8` and `buf.len() == 8`.
            let p = unsafe { *buf.get_unchecked(i) };
            let off = plain_ptr_offset(p) as usize;
            let len = plain_ptr_len(p) as usize;
            // SAFETY: build.rs enforces off+len <= PLAIN_STRING_POOL.len()
            // and that the slice is valid UTF-8 (spec §6.3 invariants 1, 3).
            // `smask == 0` proves this lane is non-sentinel.
            let s: &'static str = unsafe {
                let slice = core::slice::from_raw_parts(pool_base.add(off), len);
                std::str::from_utf8_unchecked(slice)
            };
            // SAFETY: `base_idx + i < writer.capacity()` — writer capacity
            // is `input.len()`, and every decoded 3-byte CJK char maps to
            // one output slot.
            unsafe {
                writer.write_borrowed(base_idx + i, s);
            }
        }
        *out_idx = base_idx + 8;
        writer.commit_up_to(*out_idx);
        return;
    }

    // Mixed case: some lanes are sentinels. Record their positions for
    // Stage E and walk the rest scalarly.
    let mut lane_bits: u32 = 0;
    for i in 0..8 {
        if (smask >> (i * 4)) & 0xF != 0 {
            lane_bits |= 1 << i;
        }
    }
    *sentinel_bitmap |= lane_bits << (block_index * 8);

    for i in 0..8 {
        let p = buf[i];
        if plain_ptr_is_sentinel(p) {
            continue;
        }
        let off = plain_ptr_offset(p) as usize;
        let len = plain_ptr_len(p) as usize;
        // SAFETY: build.rs enforces off+len <= PLAIN_STRING_POOL.len()
        // and that the slice is valid UTF-8 (spec §6.3 invariants 1, 3).
        let s: &'static str = unsafe {
            std::str::from_utf8_unchecked(PLAIN_STRING_POOL.get_unchecked(off..off + len))
        };
        // SAFETY: `*out_idx + i < writer.capacity()` — writer capacity
        // is `input.len()`, and every decoded 3-byte CJK char maps to
        // one output slot.
        unsafe {
            writer.write_borrowed(*out_idx + i, s);
        }
    }
    *out_idx += 8;
    writer.commit_up_to(*out_idx);
}

// ---------------------------------------------------------------------------
// avx2_cjk_run — Stage A..E orchestrator for one ≥ 16-char CJK run
// ---------------------------------------------------------------------------

/// Process a CJK run of at least 16 chars, advancing 16 chars at a
/// time via the SIMD pipeline. Returns the number of chars consumed.
///
/// # Safety
/// `input.as_bytes()[start..end]` must be a contiguous run of 3-byte
/// CJK UTF-8 chars (`end - start` is a multiple of 3 and `>= 48`).
/// `*out_idx + (end - start) / 3 <= writer.capacity()`.
#[target_feature(enable = "avx2,bmi2,fma")]
unsafe fn avx2_cjk_run(
    conv: &PinyinConverter<'_>,
    input: &str,
    start: usize,
    end: usize,
    writer: &mut PlainCowWriter,
    out_idx: &mut usize,
    bitset_ptr: *const i32,
) -> usize {
    let bytes = input.as_bytes();
    let mut pos = start;
    let mut consumed_chars: usize = 0;

    // `decode16_cjk` issues a 16-byte load at offset +36, so we need
    // at least 52 bytes available from `pos` (48 consumed + 4 over-read).
    // The tail bytes (4) aren't consumed by shuffle masks, but the load
    // must still be inside the owned buffer. Gate the SIMD loop on
    // `pos + 52 <= bytes.len()` — any remainder hands back to scalar.
    while pos + 48 <= end && pos + 52 <= bytes.len() {
        let chunk_ptr = unsafe { bytes.as_ptr().add(pos) };
        let (cps_lo, cps_hi) = unsafe { decode16_cjk(chunk_ptr) };

        // Stage B — detect any phrase starter in the 16-lane window.
        // If one is present, bail out to scalar at the lowest set lane
        // so phrase-trie resolution runs the same way as the scalar
        // path (spec §7.2 Stage B').
        let mask_lo = unsafe { phrase_starter_mask(cps_lo, bitset_ptr) };
        let mask_hi = unsafe { phrase_starter_mask(cps_hi, bitset_ptr) };
        if mask_lo != 0 || mask_hi != 0 {
            // movemask returns 4 bits per i32 lane; the first set nibble
            // corresponds to lane `tz / 4`.
            let starter_lane: usize = if mask_lo != 0 {
                (mask_lo.trailing_zeros() / 4) as usize
            } else {
                8 + (mask_hi.trailing_zeros() / 4) as usize
            };

            // Replay chars [0..starter_lane) via scalar (none of those
            // are phrase starters, so no phrase match can begin there),
            // then hand the starter char to `resolve_polyphonic` which
            // consumes the full matched_len.
            if starter_lane > 0 {
                let prefix_end = pos + starter_lane * 3;
                let prefix_consumed = scalar_tail(conv, input, pos, prefix_end, writer, out_idx);
                pos += prefix_consumed;
                consumed_chars += prefix_consumed / 3;
                if pos >= end {
                    return consumed_chars;
                }
            }

            // Handle the starter char (and any phrase match it heads).
            // SAFETY: `pos` is on a CJK UTF-8 boundary.
            let ch = unsafe { input[pos..].chars().next().unwrap_unchecked() };
            let ch_len = ch.len_utf8();
            let tail = &bytes[pos..];
            let resolved = resolve_polyphonic(conv, tail, ch, ch_len, writer, out_idx);
            writer.commit_up_to(*out_idx);
            pos += resolved;
            consumed_chars += resolved / 3;
            // Continue the SIMD loop from the new `pos` instead of
            // returning. Returning forces the outer
            // `convert_plain_borrowed_avx2_inner` loop to re-run
            // `classify_cjk_run_end` from scratch on every starter
            // hit, which is O(remaining run) per char. For a
            // pure-starter input (e.g. `的的的…`) that collapses to
            // O(n²) and drops throughput by four orders of magnitude.
            // The `end` bound stays valid: the classified run is a
            // contiguous block of 3-byte CJK UTF-8 and
            // `resolve_polyphonic` only consumes whole CJK chars
            // within that block.
            continue;
        }

        // Stages C + D — gather 16 packed pointers and write them.
        let packed_lo = unsafe { gather_packed(cps_lo) };
        let packed_hi = unsafe { gather_packed(cps_hi) };
        let mut sentinel_bitmap: u32 = 0;
        let block_start_idx = *out_idx;
        unsafe {
            commit_lane_block(packed_lo, writer, out_idx, &mut sentinel_bitmap, 0);
            commit_lane_block(packed_hi, writer, out_idx, &mut sentinel_bitmap, 1);
        }

        // Stage E — sentinel slow path. Each set bit in
        // `sentinel_bitmap` corresponds to a lane in [0, 16); those
        // lanes were skipped by `commit_lane_block` and we patch them
        // here via a single-slot resolver. We deliberately do NOT call
        // `resolve_sentinel` (which can traverse the phrase trie and
        // advance by more than one slot) because `commit_lane_block`
        // has already written the downstream lanes — a multi-slot
        // advance would clobber them. `resolve_sentinel_single_slot`
        // enforces the single-slot-advance invariant: it skips the
        // phrase trie entirely and falls back to the char-trie
        // default reading (or `"?"`). Correctness relies on Stage B'
        // having already bailed to scalar for any lane that IS a
        // phrase starter, so nothing reaching Stage E can head a
        // multi-char phrase match.
        if sentinel_bitmap != 0 {
            let mut bm = sentinel_bitmap;
            while bm != 0 {
                let lane = bm.trailing_zeros() as usize;
                bm &= bm - 1;
                let cp_off = pos + lane * 3;
                let slot_idx = block_start_idx + lane;
                resolve_sentinel_single_slot(conv, input, cp_off, writer, slot_idx);
            }
            writer.commit_up_to(*out_idx);
        }

        pos += 48;
        consumed_chars += 16;
    }

    consumed_chars
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pinyin::plain_borrowed_scalar::convert_plain_borrowed_scalar;

    #[test]
    fn avx2_matches_scalar_small() {
        if !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("bmi2")
            || !is_x86_feature_detected!("fma")
        {
            return;
        }
        let conv = PinyinConverter::new(DictData::global());
        let mut inputs: Vec<String> = vec![
            "中国".into(),
            "你好世界".into(),
            "一二三四五六七八九十".into(),
            "中文和English".into(),
            "银行".into(),
            "".into(),
            "Hello".into(),
            "中国人民共和国万岁万岁万万岁中国人民共和国万岁万岁万万岁".into(),
        ];

        // Stage E regression: construct a ≥16-char CJK run whose first
        // lane is NOT a phrase starter (so Stage B' does not bail) but
        // which includes at least one POLYPHONIC-but-not-phrase-starter
        // codepoint. That is the exact cell where `commit_lane_block`
        // writes a sentinel and Stage E has to patch the slot via
        // `resolve_sentinel_single_slot`; if the old `resolve_sentinel`
        // (which traverses the phrase trie) ever re-enters here, it
        // would corrupt downstream lanes and this parity check would
        // catch it.
        let dict = DictData::global();
        let bitset = dict.pinyin_phrase_starter_bitset();
        let flat = conv.flat_table;
        let is_starter = |cp: u32| -> bool {
            let off = (cp - CJK_BASE) as usize;
            (bitset[off >> 6] >> (off & 63)) & 1 != 0
        };
        let mut picked: Option<char> = None;
        for cp in CJK_BASE..CJK_LIMIT {
            let idx = (cp - CJK_BASE) as usize;
            if flat[idx] == super::super::POLYPHONIC
                && !is_starter(cp)
                && let Some(c) = char::from_u32(cp)
            {
                picked = Some(c);
                break;
            }
        }
        if let Some(poly_non_starter) = picked {
            // Build 20 CJK chars: 19 copies of a known non-starter
            // monophonic filler + 1 polyphonic-non-starter in the middle.
            // Pick a filler that itself is not a phrase starter.
            let mut filler_cp = None;
            for cp in CJK_BASE..CJK_LIMIT {
                let idx = (cp - CJK_BASE) as usize;
                if flat[idx] != super::super::POLYPHONIC
                    && !is_starter(cp)
                    && let Some(c) = char::from_u32(cp)
                {
                    filler_cp = Some(c);
                    break;
                }
            }
            if let Some(filler) = filler_cp {
                let mut s = String::new();
                for i in 0..20 {
                    if i == 7 {
                        s.push(poly_non_starter);
                    } else {
                        s.push(filler);
                    }
                }
                inputs.push(s);
            }
        }

        for s in &inputs {
            // SAFETY: avx2 + bmi2 + fma verified at the top of this test.
            let a = unsafe { convert_plain_borrowed_avx2(&conv, s) };
            let b = convert_plain_borrowed_scalar(&conv, s);
            assert_eq!(a, b, "avx2 vs scalar mismatch on {s:?}");
        }
    }

    #[test]
    fn avx2_classify_cjk_run_end_stops_at_ascii() {
        // 中国 = 6 bytes of CJK, then 'A' (ASCII), then 国 (3 bytes CJK).
        let s = "中国A国";
        let bytes = s.as_bytes();
        assert_eq!(classify_cjk_run_end(bytes, 0), 6);
    }

    #[test]
    fn avx2_is_cjk_lead_covers_cjk_block() {
        assert!(is_cjk_lead(0xE4)); // 中 is 0xE4 0xB8 0xAD
        assert!(is_cjk_lead(0xE9));
        assert!(!is_cjk_lead(0x7A));
        assert!(!is_cjk_lead(0xEA)); // outside CJK range
    }
}
