//! AVX-512 widened variant of `convert_plain_borrowed`. Mirrors the
//! 5-stage pipeline from `plain_borrowed_avx2.rs` (spec §7.2) at
//! **32 chars/iter** — twice the AVX2 batch size.
//!
//! # Safety
//! The entry function `convert_plain_borrowed_avx512` is `unsafe`:
//! its body executes `#[target_feature(enable = "avx512vl,avx512bw,avx512f,bmi2")]`
//! code unconditionally, so the caller must have already runtime-verified
//! that the host CPU advertises `avx512vl`, `avx512bw`, `avx512f`, and
//! `bmi2`. The inner `#[target_feature]` worker stays `unsafe` and is
//! invoked only from inside the trampoline. Keeping the feature gate in
//! the caller (Task 3.6's runtime dispatcher) instead of the trampoline
//! body keeps the is-enabled check out of the hot path.
//!
//! # Feature gate
//! Behind Cargo feature `plain-avx512` (default OFF — AVX-512 adoption
//! is uneven on consumer Zen, spec §5.1).

#![cfg(all(target_arch = "x86_64", feature = "plain-avx512"))]
// Task 3.5: this module is defined standalone and unit-tested in
// isolation; Task 3.6 wires the runtime dispatcher that makes
// `convert_plain_borrowed_avx512` reachable from release builds. Until
// then, the release (non-test) build sees the whole module as
// unreachable dead code — which is expected.
#![allow(dead_code)]
// Every worker carries `#[target_feature(enable = "avx512...")]`, so the
// whole body is an unsafe context. The redundant per-call `unsafe`
// blocks spelled out in the spec keep the intrinsics visually marked;
// silencing the lint here keeps the spec's shape.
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

/// Trampoline into the AVX-512 Plain converter. Runs the
/// `#[target_feature(enable = "avx512vl,avx512bw,avx512f,bmi2")]`
/// worker unconditionally.
///
/// # Safety
/// The caller MUST have runtime-verified all four target features
/// before calling, e.g.:
///
/// ```ignore
/// if is_x86_feature_detected!("avx512vl")
///     && is_x86_feature_detected!("avx512bw")
///     && is_x86_feature_detected!("avx512f")
///     && is_x86_feature_detected!("bmi2")
/// {
///     unsafe { convert_plain_borrowed_avx512(conv, input) }
/// } else {
///     convert_plain_borrowed_scalar(conv, input)
/// }
/// ```
///
/// The runtime dispatcher (Task 3.6) is the one-and-only in-crate caller
/// that satisfies this contract; keeping the gate at the dispatcher
/// level (rather than inside this body) keeps the feature check out of
/// the Plain hot path. Calling this on a host without AVX-512 is
/// undefined behaviour.
pub unsafe fn convert_plain_borrowed_avx512(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    // SAFETY: caller's contract guarantees avx512vl+bw+f + bmi2 are present.
    unsafe { convert_plain_borrowed_avx512_inner(conv, input) }
}

#[target_feature(enable = "avx512vl,avx512bw,avx512f,bmi2")]
unsafe fn convert_plain_borrowed_avx512_inner(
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
            if run_chars >= 32 {
                let consumed_chars = unsafe {
                    avx512_cjk_run(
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
/// Unified Ideograph (U+4E00..U+A000). Same pre-filter as the AVX2 path.
#[inline]
fn is_cjk_lead(b: u8) -> bool {
    matches!(b, 0xE4..=0xE9)
}

/// Return the byte offset in `bytes` where the run of CJK lead bytes
/// starting at `start` ends. Identical contract to the AVX2 version:
/// the returned offset is `start + 3 * n` for some `n >= 0`.
#[inline]
fn classify_cjk_run_end(bytes: &[u8], start: usize) -> usize {
    let mut p = start;
    while p + 3 <= bytes.len()
        && is_cjk_lead(bytes[p])
        && (bytes[p + 1] & 0xC0) == 0x80
        && (bytes[p + 2] & 0xC0) == 0x80
        // Reject U+4000..U+4E00 (lead=0xE4 but cont1 < 0xB8). Same
        // invariant the AVX-512 lane gather relies on. See matching
        // fix in plain_borrowed_avx2.rs.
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
/// scalar path's "non-CJK non-ASCII" branch.
#[inline]
fn emit_single_non_cjk(
    conv: &PinyinConverter<'_>,
    input: &str,
    pos: usize,
    writer: &mut PlainCowWriter,
    out_idx: &mut usize,
) -> usize {
    // SAFETY: `pos` is a UTF-8 char boundary.
    let ch = unsafe { input[pos..].chars().next().unwrap_unchecked() };
    let ch_len = ch.len_utf8();
    let cp = ch as u32;

    if (CJK_BASE..CJK_LIMIT).contains(&cp) {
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

/// Scalar fallback for a sub-32-char CJK run (or whenever the AVX-512
/// pipeline bails). Delegates to the same helpers the scalar path uses
/// so any phrase-trie / char-trie matches stay consistent.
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
        // SAFETY: `pos` is on a CJK UTF-8 boundary.
        let ch = unsafe { input[pos..].chars().next().unwrap_unchecked() };
        let ch_len = ch.len_utf8();
        let cp = ch as u32;
        let tail = &bytes[pos..];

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

        let packed = PLAIN_PTR_BY_CP[idx];
        if plain_ptr_is_sentinel(packed) {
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
// Stage A — SIMD UTF-8 decode (32 CJK chars → two 16×i32 __m512i lanes)
// ---------------------------------------------------------------------------

/// Decode 32 consecutive 3-byte CJK UTF-8 chars starting at `chunk_ptr`
/// into two `__m512i` lanes each holding 16 codepoints (lo: chars 0..16,
/// hi: chars 16..32).
///
/// Implementation note: `_mm512_shuffle_epi8` is a per-128-bit-lane
/// operation (same as AVX2's `_mm256_shuffle_epi8`), so a naive 64-byte
/// load does not line up with char boundaries in any lane but the low
/// one (16 isn't divisible by 3). We therefore issue eight independent
/// 16-byte loads at offsets `0, 12, 24, 36, 48, 60, 72, 84` — each
/// window holds exactly four 3-byte chars starting on a char boundary
/// at offset 0 — and splice them into two `__m512i` outputs via
/// `_mm512_inserti32x4`.
///
/// # Safety
/// The 96 bytes at `chunk_ptr..chunk_ptr+96` must be a valid UTF-8
/// slice where every char is a 3-byte sequence (`0xEx 0x8y 0x8y`).
/// The eight 16-byte loads start at offsets `0, 12, 24, 36, 48, 60,
/// 72, 84`, so the highest-addressed load reads bytes `[84, 100)`
/// relative to `chunk_ptr`. The caller must therefore ensure that at
/// least 100 bytes are readable from `chunk_ptr` — i.e. `chunk_ptr`
/// points into an owned buffer whose end is `>= chunk_ptr + 100`.
/// Bytes `[96, 100)` are read but never consumed by the shuffle masks
/// (the masks only index bytes `[0, 12)` inside each 16-byte window).
///
/// `avx512_cjk_run`'s inner-loop gate `pos + 96 <= end && pos + 100 <=
/// bytes.len()` (where `bytes = input.as_bytes()`) is the concrete
/// guarantee that satisfies this precondition: `chunk_ptr =
/// bytes.as_ptr().add(pos)`, and `bytes.len() - pos >= 100` means every
/// one of the eight loads stays within the owned `&str` buffer. When
/// fewer than 100 bytes remain, the SIMD loop exits and the remainder
/// is handed to `scalar_tail`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn decode32_cjk(chunk_ptr: *const u8) -> (__m512i, __m512i) {
    // Eight 16-byte unaligned loads, each starting on a char boundary
    // (window = 4 chars).
    let w0 = unsafe { _mm_loadu_si128(chunk_ptr as *const __m128i) };
    let w1 = unsafe { _mm_loadu_si128(chunk_ptr.add(12) as *const __m128i) };
    let w2 = unsafe { _mm_loadu_si128(chunk_ptr.add(24) as *const __m128i) };
    let w3 = unsafe { _mm_loadu_si128(chunk_ptr.add(36) as *const __m128i) };
    let w4 = unsafe { _mm_loadu_si128(chunk_ptr.add(48) as *const __m128i) };
    let w5 = unsafe { _mm_loadu_si128(chunk_ptr.add(60) as *const __m128i) };
    let w6 = unsafe { _mm_loadu_si128(chunk_ptr.add(72) as *const __m128i) };
    let w7 = unsafe { _mm_loadu_si128(chunk_ptr.add(84) as *const __m128i) };

    // Assemble four 4-char 128-bit windows into one __m512i (16 chars).
    let words_lo = unsafe {
        let z = _mm512_castsi128_si512(w0);
        let z = _mm512_inserti32x4::<1>(z, w1);
        let z = _mm512_inserti32x4::<2>(z, w2);
        _mm512_inserti32x4::<3>(z, w3)
    };
    let words_hi = unsafe {
        let z = _mm512_castsi128_si512(w4);
        let z = _mm512_inserti32x4::<1>(z, w5);
        let z = _mm512_inserti32x4::<2>(z, w6);
        _mm512_inserti32x4::<3>(z, w7)
    };

    // Per-128-bit-lane byte shuffle masks (same layout as AVX2
    // decode16_cjk, replicated across all four 128-bit lanes of a
    // __m512i). Pull bytes 0/3/6/9 as lead bytes, 1/4/7/10 as c1,
    // 2/5/8/11 as c2. One 16-byte window = 4 codepoints.
    #[rustfmt::skip]
    const SHUF_LEAD_512: [i8; 64] = [
         0, -1, -1, -1,  3, -1, -1, -1,  6, -1, -1, -1,  9, -1, -1, -1,
         0, -1, -1, -1,  3, -1, -1, -1,  6, -1, -1, -1,  9, -1, -1, -1,
         0, -1, -1, -1,  3, -1, -1, -1,  6, -1, -1, -1,  9, -1, -1, -1,
         0, -1, -1, -1,  3, -1, -1, -1,  6, -1, -1, -1,  9, -1, -1, -1,
    ];
    #[rustfmt::skip]
    const SHUF_C1_512: [i8; 64] = [
         1, -1, -1, -1,  4, -1, -1, -1,  7, -1, -1, -1, 10, -1, -1, -1,
         1, -1, -1, -1,  4, -1, -1, -1,  7, -1, -1, -1, 10, -1, -1, -1,
         1, -1, -1, -1,  4, -1, -1, -1,  7, -1, -1, -1, 10, -1, -1, -1,
         1, -1, -1, -1,  4, -1, -1, -1,  7, -1, -1, -1, 10, -1, -1, -1,
    ];
    #[rustfmt::skip]
    const SHUF_C2_512: [i8; 64] = [
         2, -1, -1, -1,  5, -1, -1, -1,  8, -1, -1, -1, 11, -1, -1, -1,
         2, -1, -1, -1,  5, -1, -1, -1,  8, -1, -1, -1, 11, -1, -1, -1,
         2, -1, -1, -1,  5, -1, -1, -1,  8, -1, -1, -1, 11, -1, -1, -1,
         2, -1, -1, -1,  5, -1, -1, -1,  8, -1, -1, -1, 11, -1, -1, -1,
    ];
    let m_lead = unsafe { _mm512_loadu_si512(SHUF_LEAD_512.as_ptr() as *const __m512i) };
    let m_c1 = unsafe { _mm512_loadu_si512(SHUF_C1_512.as_ptr() as *const __m512i) };
    let m_c2 = unsafe { _mm512_loadu_si512(SHUF_C2_512.as_ptr() as *const __m512i) };

    let lead_lo = unsafe { _mm512_shuffle_epi8(words_lo, m_lead) };
    let c1_lo = unsafe { _mm512_shuffle_epi8(words_lo, m_c1) };
    let c2_lo = unsafe { _mm512_shuffle_epi8(words_lo, m_c2) };
    let lead_hi = unsafe { _mm512_shuffle_epi8(words_hi, m_lead) };
    let c1_hi = unsafe { _mm512_shuffle_epi8(words_hi, m_c1) };
    let c2_hi = unsafe { _mm512_shuffle_epi8(words_hi, m_c2) };

    let mask0f = unsafe { _mm512_set1_epi32(0x0F) };
    let mask3f = unsafe { _mm512_set1_epi32(0x3F) };

    // cp = ((lead & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F)
    let a = unsafe {
        _mm512_or_si512(
            _mm512_or_si512(
                _mm512_slli_epi32::<12>(_mm512_and_si512(lead_lo, mask0f)),
                _mm512_slli_epi32::<6>(_mm512_and_si512(c1_lo, mask3f)),
            ),
            _mm512_and_si512(c2_lo, mask3f),
        )
    };
    let b = unsafe {
        _mm512_or_si512(
            _mm512_or_si512(
                _mm512_slli_epi32::<12>(_mm512_and_si512(lead_hi, mask0f)),
                _mm512_slli_epi32::<6>(_mm512_and_si512(c1_hi, mask3f)),
            ),
            _mm512_and_si512(c2_hi, mask3f),
        )
    };
    (a, b)
}

// ---------------------------------------------------------------------------
// Stage B — phrase-starter bitset mask (16 lanes at a time → __mmask16)
// ---------------------------------------------------------------------------

/// Returns a 16-bit mask where bit `i` is set iff codepoint lane `i` is
/// a phrase starter (spec §6.3 invariant 4). AVX-512's k-masks make
/// this strictly cleaner than the AVX2 movemask→nibble-collapse.
///
/// # Safety
/// `cps` lanes must be codepoints in `CJK_BASE..CJK_LIMIT`. Out-of-range
/// lanes may gather nonsense bits; the caller is expected to classify
/// via the CJK run-extent check before calling.
#[target_feature(enable = "avx512f,avx512vl,avx512bw,bmi2")]
unsafe fn phrase_starter_mask(cps: __m512i, base_ptr: *const i32) -> __mmask16 {
    let base = unsafe { _mm512_set1_epi32(CJK_BASE as i32) };
    let off = unsafe { _mm512_sub_epi32(cps, base) };
    // Split each 64-bit bitset word into two 32-bit halves so
    // i32-gather can address them. `word_idx = off / 64`; effective
    // 32-bit word index = `word_idx * 2 (+ 1 if bit_idx >= 32)`.
    let word_idx = unsafe { _mm512_srli_epi32::<6>(off) };
    let bit_idx = unsafe { _mm512_and_si512(off, _mm512_set1_epi32(63)) };
    let lo_idx = unsafe { _mm512_slli_epi32::<1>(word_idx) };
    let hi_idx = unsafe { _mm512_or_si512(_mm512_slli_epi32::<1>(word_idx), _mm512_set1_epi32(1)) };
    // SAFETY: `off < 0x5200`, so `word_idx < 0x148`, and the
    // phrase-starter bitset is emitted with enough 64-bit words to
    // cover the whole flat table (see build.rs). Both 32-bit gather
    // halves stay in-bounds.
    let lo = unsafe { _mm512_i32gather_epi32::<4>(lo_idx, base_ptr) };
    let hi = unsafe { _mm512_i32gather_epi32::<4>(hi_idx, base_ptr) };
    // Pick `hi` if bit_idx >= 32, else `lo`.
    let hi_select = unsafe { _mm512_cmpgt_epi32_mask(bit_idx, _mm512_set1_epi32(31)) };
    let word = unsafe { _mm512_mask_blend_epi32(hi_select, lo, hi) };
    let sh = unsafe { _mm512_and_si512(bit_idx, _mm512_set1_epi32(31)) };
    let shifted = unsafe { _mm512_srlv_epi32(word, sh) };
    let bit = unsafe { _mm512_and_si512(shifted, _mm512_set1_epi32(1)) };
    // Lane is a starter iff its low bit is set → test against 1.
    unsafe { _mm512_test_epi32_mask(bit, _mm512_set1_epi32(1)) }
}

// ---------------------------------------------------------------------------
// Stage C — packed-ptr gather (16 lanes)
// ---------------------------------------------------------------------------

/// Gather 16 packed 24:8 (offset:len) pointer words from
/// `PLAIN_PTR_BY_CP` in a single `vpgatherdd` (AVX-512 widened).
///
/// # Safety
/// `cps` lanes must be codepoints in `CJK_BASE..CJK_LIMIT` so the
/// computed offset `cp - CJK_BASE` is `< PLAIN_PTR_BY_CP.len()` (0x5200).
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn gather_packed(cps: __m512i) -> __m512i {
    let base = unsafe { _mm512_set1_epi32(CJK_BASE as i32) };
    let off = unsafe { _mm512_sub_epi32(cps, base) };
    // SAFETY: off values are < 0x5200 after CJK classification.
    unsafe { _mm512_i32gather_epi32::<4>(off, PLAIN_PTR_BY_CP.as_ptr() as *const i32) }
}

// ---------------------------------------------------------------------------
// Stage D — vectorised Cow::Borrowed writer (16 lanes / block)
// ---------------------------------------------------------------------------

/// Writes one 16-lane block of packed pointers into the writer. For
/// each non-sentinel lane, emits a `Cow::Borrowed` pointing at the pool
/// slice; for sentinel lanes, records the lane in `sentinel_bitmap` so
/// Stage E can resolve them later. `block_index` is 0 for the low 16
/// lanes of a 32-char iteration and 1 for the high 16 lanes.
///
/// Unlike the AVX2 variant, the sentinel mask is produced directly by
/// `_mm512_cmpeq_epi32_mask` as a `__mmask16` — no movemask →
/// nibble-collapse is needed.
///
/// # Safety
/// `packed` must hold 16 packed `u32` pointer entries consistent with
/// `PLAIN_PTR_BY_CP`. `*out_idx + 16 <= writer.capacity()`.
#[target_feature(enable = "avx512f,avx512vl,avx512bw")]
unsafe fn commit_lane_block(
    packed: __m512i,
    writer: &mut PlainCowWriter,
    out_idx: &mut usize,
    sentinel_bitmap: &mut u32,
    block_index: u32,
) {
    // A lane is a sentinel iff its packed value equals `u32::MAX`
    // (spec §6.3 invariant 3). AVX-512's k-mask compare yields the
    // 16-bit predicate directly.
    let all_ones = unsafe { _mm512_set1_epi32(-1) };
    let smask: __mmask16 = unsafe { _mm512_cmpeq_epi32_mask(packed, all_ones) };
    *sentinel_bitmap |= (smask as u32) << (block_index * 16);

    // Materialise the packed vector so we can walk the 16 lanes scalarly.
    // Note: the stack store is unavoidable even on the fast path — the
    // packed u32 entries encode offset/len into `PLAIN_STRING_POOL`, not
    // the `Cow<'static, str>` representation (a non-repr(C) enum — spec
    // §11 forbids hand-rolling its layout), so a direct
    // `_mm512_storeu_si512` into `Vec<Cow>` spare capacity would be UB.
    // Every lane still funnels through `write_borrowed`, which delegates
    // to `ptr::write(slot, Cow::Borrowed(..))`.
    let mut buf: [u32; 16] = [0; 16];
    unsafe {
        _mm512_storeu_si512(buf.as_mut_ptr() as *mut __m512i, packed);
    }

    // Approach G fast path: when no lane is a sentinel (the overwhelming
    // common case on real CJK text — phrase-starter bailout has already
    // fired so this block is dominated by monophonic chars with live
    // pool entries), the per-lane `plain_ptr_is_sentinel` branch is dead
    // and only inhibits LLVM from scheduling the 16 `write_borrowed`
    // stores freely.
    if smask == 0 {
        let pool_base = PLAIN_STRING_POOL.as_ptr();
        let base_idx = *out_idx;
        for i in 0..16 {
            // SAFETY: `i < 16` and `buf.len() == 16`.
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
        *out_idx = base_idx + 16;
        writer.commit_up_to(*out_idx);
        return;
    }

    // Mixed case: some lanes are sentinels. `buf[i]` reads pair with
    // `*out_idx + i` writes that aren't on any buf-derived iterator —
    // mirrors the AVX2 lane loop's structure.
    #[allow(clippy::needless_range_loop)]
    for i in 0..16 {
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
    *out_idx += 16;
    writer.commit_up_to(*out_idx);
}

// ---------------------------------------------------------------------------
// avx512_cjk_run — Stage A..E orchestrator for one ≥ 32-char CJK run
// ---------------------------------------------------------------------------

/// Process a CJK run of at least 32 chars, advancing 32 chars at a
/// time via the AVX-512 pipeline. Returns the number of chars consumed.
///
/// # Safety
/// `input.as_bytes()[start..end]` must be a contiguous run of 3-byte
/// CJK UTF-8 chars (`end - start` is a multiple of 3 and `>= 96`).
/// `*out_idx + (end - start) / 3 <= writer.capacity()`.
#[target_feature(enable = "avx512vl,avx512bw,avx512f,bmi2")]
unsafe fn avx512_cjk_run(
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

    // `decode32_cjk` issues a 16-byte load at offset +84, so we need
    // at least 100 bytes available from `pos` (96 consumed + 4
    // over-read). The tail bytes (4) aren't consumed by shuffle masks,
    // but the load must still be inside the owned buffer. Gate the
    // SIMD loop on `pos + 100 <= bytes.len()`; remainder hands back to
    // scalar.
    while pos + 96 <= end && pos + 100 <= bytes.len() {
        let chunk_ptr = unsafe { bytes.as_ptr().add(pos) };
        let (cps_lo, cps_hi) = unsafe { decode32_cjk(chunk_ptr) };

        // Stage B — detect any phrase starter in the 32-lane window.
        // If one is present, bail out to scalar at the lowest set lane
        // so phrase-trie resolution runs the same way as the scalar
        // path (spec §7.2 Stage B').
        let mask_lo = unsafe { phrase_starter_mask(cps_lo, bitset_ptr) };
        let mask_hi = unsafe { phrase_starter_mask(cps_hi, bitset_ptr) };
        if mask_lo != 0 || mask_hi != 0 {
            // k-mask is 1 bit per lane — no nibble collapse.
            let starter_lane: usize = if mask_lo != 0 {
                (mask_lo as u32).trailing_zeros() as usize
            } else {
                16 + (mask_hi as u32).trailing_zeros() as usize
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
            // `convert_plain_borrowed_avx512_inner` loop to re-run
            // `classify_cjk_run_end` from scratch on every starter
            // hit, which is O(remaining run) per char. For a
            // pure-starter input that collapses to O(n²). The `end`
            // bound stays valid because the classified run is a
            // contiguous block of 3-byte CJK UTF-8 and
            // `resolve_polyphonic` only consumes whole CJK chars
            // within that block.
            continue;
        }

        // Stages C + D — gather 32 packed pointers (two 16-lane
        // batches) and write them.
        let packed_lo = unsafe { gather_packed(cps_lo) };
        let packed_hi = unsafe { gather_packed(cps_hi) };
        let mut sentinel_bitmap: u32 = 0;
        let block_start_idx = *out_idx;
        unsafe {
            commit_lane_block(packed_lo, writer, out_idx, &mut sentinel_bitmap, 0);
            commit_lane_block(packed_hi, writer, out_idx, &mut sentinel_bitmap, 1);
        }

        // Stage E — sentinel slow path. Each set bit in
        // `sentinel_bitmap` corresponds to a lane in [0, 32); those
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

        pos += 96;
        consumed_chars += 32;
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

    /// Parity check: AVX-512 widened path vs scalar reference, on
    /// inputs that exercise all five pipeline stages. Gated on the host
    /// actually advertising AVX-512 — executing AVX-512 intrinsics on a
    /// non-AVX-512 host is UB even when the Cargo feature is on.
    #[test]
    fn avx512_matches_scalar_small() {
        if !is_x86_feature_detected!("avx512vl")
            || !is_x86_feature_detected!("avx512bw")
            || !is_x86_feature_detected!("avx512f")
            || !is_x86_feature_detected!("bmi2")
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
            // 32-char CJK string — just hits the SIMD batch size once.
            "中国人民共和国万岁万岁万万岁中国人民共和国万岁万岁万万岁中国人民".into(),
            // 64-char — exercises the inner loop twice.
            "中国人民共和国万岁万岁万万岁中国人民共和国万岁万岁万万岁中国人民\
             中国人民共和国万岁万岁万万岁中国人民共和国万岁万岁万万岁中国人民"
                .into(),
        ];

        // Stage E regression: construct a ≥32-char CJK run whose first
        // lane is NOT a phrase starter (so Stage B' does not bail) but
        // which includes at least one POLYPHONIC-but-not-phrase-starter
        // codepoint. That is the exact cell where `commit_lane_block`
        // writes a sentinel and Stage E has to patch the slot via
        // `resolve_sentinel_single_slot`; if `resolve_sentinel` (which
        // traverses the phrase trie) ever re-enters here, it would
        // corrupt downstream lanes and this parity check would catch it.
        let dict = DictData::global();
        let bitset = dict.pinyin_phrase_starter_bitset();
        let flat = conv.flat_table;
        let is_starter = |cp: u32| -> bool {
            let off = (cp - CJK_BASE) as usize;
            (bitset[off >> 6] >> (off & 63)) & 1 != 0
        };
        let mut poly_pick: Option<char> = None;
        for cp in CJK_BASE..CJK_LIMIT {
            let idx = (cp - CJK_BASE) as usize;
            if flat[idx] == super::super::POLYPHONIC
                && !is_starter(cp)
                && let Some(c) = char::from_u32(cp)
            {
                poly_pick = Some(c);
                break;
            }
        }
        if let Some(poly_non_starter) = poly_pick {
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
                // Build 40 CJK chars so we get one full 32-char batch
                // plus an 8-char tail (handed to scalar_tail). The
                // polyphonic non-starter sits in lane 20 of the batch.
                let mut s = String::new();
                for i in 0..40 {
                    if i == 20 {
                        s.push(poly_non_starter);
                    } else {
                        s.push(filler);
                    }
                }
                inputs.push(s);
            }
        }

        for s in &inputs {
            // SAFETY: all four target features verified at the top.
            let a = unsafe { convert_plain_borrowed_avx512(&conv, s) };
            let b = convert_plain_borrowed_scalar(&conv, s);
            assert_eq!(a, b, "avx512 vs scalar mismatch on {s:?}");
        }
    }

    #[test]
    fn avx512_classify_cjk_run_end_stops_at_ascii() {
        let s = "中国A国";
        let bytes = s.as_bytes();
        assert_eq!(classify_cjk_run_end(bytes, 0), 6);
    }

    #[test]
    fn avx512_is_cjk_lead_covers_cjk_block() {
        assert!(is_cjk_lead(0xE4));
        assert!(is_cjk_lead(0xE9));
        assert!(!is_cjk_lead(0x7A));
        assert!(!is_cjk_lead(0xEA));
    }
}
