//! Stage 2 (spec §12): scalar direct-gather hot loop for Plain.
//!
//! Consumes the two baked tables emitted by `build.rs`:
//! `PLAIN_PTR_BY_CP` (packed 24:8 offset:len per slot) and
//! `PLAIN_STRING_POOL`. Outer-layer structure mirrors
//! `tonemark_borrowed.rs` (ASCII fast-skip via `simd::ascii_skip`, CJK-run
//! gather); inner layer is scalar pending the Stage 3 SIMD pipeline.
//!
//! Sandhi is skipped outright: spec §6.3 invariant 5 guarantees Plain
//! is sandhi-invariant, enforced at build time in `write_plain_tables`.
//!
//! Stage 3 (Task 3.3) renamed this file from `plain_borrowed.rs` to
//! `plain_borrowed_scalar.rs` to make room for the AVX2 / AVX-512 siblings
//! (Tasks 3.4 / 3.5) and retrofitted the slot writer onto
//! [`PlainCowWriter`] so the scalar and SIMD variants share one audited
//! `unsafe` writer (spec §11).

use super::plain_cow_writer::PlainCowWriter;
use super::plain_tables::{
    PLAIN_PTR_BY_CP, PLAIN_STRING_POOL, plain_ptr_is_sentinel, plain_ptr_len, plain_ptr_offset,
};

use super::format::format_syllable_with;
use super::{
    CJK_BASE, CJK_LIMIT, POLYPHONIC, PinyinConverter, PinyinOptions, PinyinStyle, SANDHI_SENTINEL,
};
use crate::dict::DictData;
use std::borrow::Cow;

/// Resolve one concrete (non-POLYPHONIC) syllable index to its Plain
/// form. Used by the phrase-trie match block and the polyphone slow
/// path, where we have the resolved idx but not its codepoint — so we
/// can't direct-index into `PLAIN_PTR_BY_CP`. `syllables_plain()` is
/// the syllable-indexed parallel of `PLAIN_STRING_POOL` (same baked
/// strings) so the returned `Cow::Borrowed` points at the static
/// dictionary blob, matching the monophonic lane's borrowedness
/// contract (tests/pinyin_ref.rs::plain_syllables_borrow_from_baked_table).
#[inline]
pub(crate) fn plain_for_idx(idx: u16) -> Cow<'static, str> {
    let table = DictData::global().syllables_plain();
    match table.get(idx as usize) {
        Some(&s) => Cow::Borrowed(s),
        None => Cow::Owned(format_syllable_with(
            "?",
            &PinyinOptions::with_style(PinyinStyle::Plain),
        )),
    }
}

/// Emit Plain syllables for a run of resolved phrase-trie indices,
/// read directly from the trie's value-region byte slice (two LE bytes
/// per `u16`). Shared between the longest-prefix-match block inside the
/// CJK lane and the POLYPHONIC slow path: both loops map each decoded
/// index via `plain_for_idx`, passing `SANDHI_SENTINEL` through as a
/// `"?"` passthrough.
///
/// Task 2.8: the slice is borrowed from the `'static` trie value region
/// (`DictData::global()`), so this avoids the per-match `Vec<u16>`
/// allocation that `get_phrase_pinyin_indices` used to return.
///
/// Task 3.3: writes go through [`PlainCowWriter`] so the scalar and
/// SIMD Plain paths share one audited `unsafe` writer (spec §11).
#[inline]
pub(crate) fn emit_phrase_indices_from_bytes(
    writer: &mut PlainCowWriter,
    out_idx: &mut usize,
    index_bytes: &[u8],
) {
    debug_assert!(index_bytes.len().is_multiple_of(2));
    let mut i = 0;
    while i + 2 <= index_bytes.len() {
        let idx = u16::from_le_bytes([index_bytes[i], index_bytes[i + 1]]);
        // SAFETY: `*out_idx < writer.capacity()` is guaranteed by the
        // `input.len()` capacity bound in `convert_plain_borrowed_scalar`:
        // every phrase index corresponds to one CJK character (3 UTF-8
        // bytes), so the total emitted slot count is bounded by
        // `input.len()`.
        if idx == SANDHI_SENTINEL {
            unsafe {
                writer.write_borrowed(*out_idx, "?");
            }
        } else {
            match plain_for_idx(idx) {
                Cow::Borrowed(s) => unsafe { writer.write_borrowed(*out_idx, s) },
                Cow::Owned(s) => unsafe { writer.write_owned(*out_idx, s) },
            }
        }
        *out_idx += 1;
        i += 2;
    }
}

/// Decode a non-sentinel packed 24:8 (offset:len) entry into a borrowed
/// Plain slice in `PLAIN_STRING_POOL`. Callers load `PLAIN_PTR_BY_CP[idx]`
/// once on the hot path — the monophonic CJK lane reuses the already-probed
/// `u32` (avoids a second table load inside the sentinel branch).
#[inline]
fn plain_from_cp_packed(packed: u32) -> &'static str {
    debug_assert!(
        !plain_ptr_is_sentinel(packed),
        "plain_from_cp_packed called on sentinel slot"
    );
    let offset = plain_ptr_offset(packed) as usize;
    let len = plain_ptr_len(packed) as usize;
    let slice = &PLAIN_STRING_POOL[offset..offset + len];
    // Safety: build-time invariant 1 guarantees this slice is valid UTF-8.
    unsafe { std::str::from_utf8_unchecked(slice) }
}

/// Resolve one POLYPHONIC CJK codepoint starting at the head of `tail`
/// (a byte slice rooted at the codepoint's UTF-8 lead byte). Writes one
/// or more slots into `writer` starting at `*out_idx` (advancing it),
/// and returns the number of **input bytes** consumed. Shared by the
/// scalar Plain hot loop (`convert_plain_borrowed_scalar`) and the
/// AVX2 Stage-E sentinel slow path (`plain_borrowed_avx2.rs`).
///
/// Semantics mirror the original inline block extracted in Task 3.4:
/// (a) probe the phrase trie for a longest-prefix match; if the match
/// is multi-char, emit each phrase reading and consume `matched_len`
/// bytes; (b) otherwise fall through to a single-char phrase-first-index
/// lookup; (c) otherwise char-trie default; (d) otherwise `"?"`.
///
/// Caller is responsible for calling `writer.commit_up_to` after this
/// returns (kept out of the helper so AVX2 Stage E can batch commits).
#[inline]
pub(crate) fn resolve_polyphonic(
    conv: &PinyinConverter<'_>,
    tail: &[u8],
    ch: char,
    ch_len: usize,
    writer: &mut PlainCowWriter,
    out_idx: &mut usize,
) -> usize {
    if let Some((matched_len, value_bytes)) = conv.phrase_trie.longest_prefix_match(tail)
        && matched_len > 0
    {
        debug_assert!(
            matched_len % 3 == 0,
            "phrase-trie match length must be a multiple of 3 (CJK = 3-byte UTF-8)"
        );
        let char_count = matched_len / 3;
        if let Some(index_bytes) = conv
            .phrase_trie
            .phrase_pinyin_indices_bytes(value_bytes, char_count)
            && !index_bytes.is_empty()
        {
            emit_phrase_indices_from_bytes(writer, out_idx, index_bytes);
            return matched_len;
        }
        // Fall through to single-char phrase-first-index lookup.
        if let Some(single_idx) = conv.phrase_trie.get_first_pinyin_index(value_bytes) {
            // SAFETY: *out_idx < writer.capacity() (caller's capacity bound).
            if single_idx == SANDHI_SENTINEL {
                unsafe {
                    writer.write_borrowed(*out_idx, "?");
                }
            } else {
                match plain_for_idx(single_idx) {
                    Cow::Borrowed(s) => unsafe { writer.write_borrowed(*out_idx, s) },
                    Cow::Owned(s) => unsafe { writer.write_owned(*out_idx, s) },
                }
            }
            *out_idx += 1;
            return ch_len;
        }
    }
    // SAFETY: *out_idx < writer.capacity() (caller's capacity bound).
    if let Some(single_idx) = conv.char_trie.default_reading(ch) {
        if single_idx == SANDHI_SENTINEL {
            unsafe {
                writer.write_borrowed(*out_idx, "?");
            }
        } else {
            match plain_for_idx(single_idx) {
                Cow::Borrowed(s) => unsafe { writer.write_borrowed(*out_idx, s) },
                Cow::Owned(s) => unsafe { writer.write_owned(*out_idx, s) },
            }
        }
    } else {
        unsafe {
            writer.write_borrowed(*out_idx, "?");
        }
    }
    *out_idx += 1;
    ch_len
}

/// Resolve a single sentinel lane encountered by the AVX2 pipeline's
/// Stage E. The sentinel is at byte offset `cp_off` inside `input`; the
/// corresponding slot `slot_idx` was skipped by Stage D, so this helper
/// writes it now. Only used by the AVX2 path — the scalar path calls
/// `resolve_polyphonic` directly inside its main loop.
///
/// The AVX2 pipeline's Stage B' already consumes every phrase-starter
/// sentinel (via a full scalar bail-out), so by the time Stage E runs
/// every sentinel is either (a) a non-phrase-starter POLYPHONIC char,
/// or (b) a lane where the packed-ptr gather just happened to produce
/// `u32::MAX` (defence-in-depth). Both cases resolve to exactly one
/// output slot via `resolve_polyphonic`, which advances `*out_idx`.
///
/// Caller must hold `slot_idx == *out_idx` before calling — we reuse
/// `resolve_polyphonic` which treats `*out_idx` as the write cursor.
/// Advancement of the running AVX2 `out_idx` happens inside the
/// 16-lane `commit_lane_block`; here we only want to patch the single
/// sentinel slot, so the caller must save/restore the cursor.
#[inline]
// Retained for scalar callers that legitimately want phrase-trie
// traversal at a single sentinel; Stage E itself uses the single-slot
// sibling `resolve_sentinel_single_slot` (which cannot clobber
// downstream lanes already filled by `commit_lane_block`).
#[allow(dead_code)]
pub(crate) fn resolve_sentinel(
    conv: &PinyinConverter<'_>,
    input: &str,
    cp_off: usize,
    writer: &mut PlainCowWriter,
    slot_idx: usize,
) {
    let bytes = input.as_bytes();
    let tail = &bytes[cp_off..];
    // SAFETY: cp_off is the start of a CJK char (3-byte UTF-8), validated
    // by the caller's UTF-8 decode + CJK classification.
    let ch = unsafe { input[cp_off..].chars().next().unwrap_unchecked() };
    let ch_len = ch.len_utf8();
    let mut cursor = slot_idx;
    let _consumed = resolve_polyphonic(conv, tail, ch, ch_len, writer, &mut cursor);
    // `cursor` advanced by exactly 1 in practice (Stage B' handles
    // multi-char phrases), but we only promise to patch slot_idx.
    debug_assert!(cursor >= slot_idx + 1);
}

/// Variant of [`resolve_sentinel`] used by the AVX2 Stage E slow path
/// that patches a single sentinel lane WITHOUT touching the phrase
/// trie. This guarantees the write cursor advances by exactly one
/// slot, so the helper can never clobber downstream lanes that
/// `commit_lane_block` has already filled.
///
/// Decoupling Stage E from the phrase trie (rather than relying on the
/// Stage B' bail-out to have pre-filtered phrase starters) keeps the
/// invariant local and defends against any future change that might
/// weaken B's exhaustiveness. It also avoids the (otherwise redundant)
/// phrase-trie traversal in the SIMD hot path.
///
/// Resolution order (single-char only): char-trie `default_reading` →
/// `"?"` passthrough. Multi-char phrase matches are intentionally
/// *not* consulted here; Stage B' is responsible for those.
#[inline]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn resolve_sentinel_single_slot(
    conv: &PinyinConverter<'_>,
    input: &str,
    cp_off: usize,
    writer: &mut PlainCowWriter,
    slot_idx: usize,
) {
    // SAFETY: cp_off is the start of a CJK char (3-byte UTF-8), validated
    // by the caller's UTF-8 decode + CJK classification.
    let ch = unsafe { input[cp_off..].chars().next().unwrap_unchecked() };
    // SAFETY: slot_idx < writer.capacity() (caller's capacity bound —
    // the AVX2 pipeline pre-reserves `input.len()` slots).
    if let Some(single_idx) = conv.char_trie.default_reading(ch) {
        if single_idx == SANDHI_SENTINEL {
            unsafe {
                writer.write_borrowed(slot_idx, "?");
            }
        } else {
            match plain_for_idx(single_idx) {
                Cow::Borrowed(s) => unsafe { writer.write_borrowed(slot_idx, s) },
                Cow::Owned(s) => unsafe { writer.write_owned(slot_idx, s) },
            }
        }
    } else {
        unsafe {
            writer.write_borrowed(slot_idx, "?");
        }
    }
}

/// Stage 2 entry point — scalar direct-gather for Plain under default
/// `PinyinOptions` (v_to_u=false). Caller (pinyin/mod.rs::convert_with)
/// guarantees those preconditions.
///
/// Task 3.3: renamed from `convert_plain_borrowed` to
/// `convert_plain_borrowed_scalar`; the Stage 3 runtime dispatcher
/// (Task 3.6) will select between this and the AVX2 / AVX-512 siblings.
pub fn convert_plain_borrowed_scalar(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;

    // Writer capacity: `input.len()` is a safe upper bound on emitted
    // slots. Each emitted slot consumes either 1 ASCII byte (ASCII
    // fast-skip / non-CJK passthrough minimum) or ≥ 3 input bytes (CJK
    // mono/polyphone/phrase lanes — CJK UTF-8 is 3 bytes and every
    // phrase index corresponds to one such character). So the total
    // slot count is bounded by `input.len()`.
    let mut writer = PlainCowWriter::with_capacity(input.len());
    let mut out_idx: usize = 0;

    while pos < len {
        // Outer layer: ASCII fast-skip, identical to tonemark_borrowed.rs.
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            for i in 0..skip {
                // SAFETY: out_idx < writer.capacity() — see capacity rationale above.
                unsafe {
                    writer.write_owned(out_idx, input[pos + i..pos + i + 1].to_owned());
                }
                out_idx += 1;
            }
            writer.commit_up_to(out_idx);
            pos += skip;
            continue;
        }

        // Classify one UTF-8 scalar. CJK run is advanced char-by-char
        // in the inner loop; the run is implicit (keep going until we
        // hit an ASCII byte or EOF).
        let ch = unsafe { input[pos..].chars().next().unwrap_unchecked() };
        let ch_len = ch.len_utf8();
        let cp = ch as u32;

        if !(CJK_BASE..CJK_LIMIT).contains(&cp) {
            // Non-CJK non-ASCII: char-trie default reading or passthrough.
            // SAFETY: out_idx < writer.capacity() — see capacity rationale above.
            if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
                let s = conv
                    .syllables
                    .get(reading_idx as usize)
                    .copied()
                    .unwrap_or("?");
                let owned = format_syllable_with(s, &PinyinOptions::with_style(PinyinStyle::Plain));
                unsafe {
                    writer.write_owned(out_idx, owned);
                }
            } else {
                unsafe {
                    writer.write_owned(out_idx, ch.to_string());
                }
            }
            out_idx += 1;
            writer.commit_up_to(out_idx);
            pos += ch_len;
            continue;
        }

        // CJK lane. Phrase-trie longest-prefix match BEFORE flat-table
        // classification — mirrors gather::convert_raw (§2.4 hotfix).
        // Monophonic characters like `银` still need the phrase lookup
        // so that `银行` resolves to ["yin", "hang"] rather than
        // defaulting each char independently.
        //
        // Task 2.8: read indices directly from the trie's byte region
        // (zero allocation) via `phrase_pinyin_indices_bytes`.
        let tail = &bytes[pos..];
        if let Some((matched_len, value_bytes)) = conv.phrase_trie.longest_prefix_match(tail)
            && matched_len > ch_len
        {
            // Runtime guard: defence in depth. The DATrie upstream fix
            // (reject input 0x00 in `longest_prefix_match`) removes the
            // only known source of ragged matches, but pinyin correctness
            // should not rely on every trie caller having that fix. A
            // ragged match (length not a multiple of 3) cannot be consumed
            // by the CJK lane, so fall through to flat-table classification
            // for this one codepoint instead of panicking in debug or
            // emitting garbage in release.
            if matched_len.is_multiple_of(3) {
                let char_count = matched_len / 3;
                if let Some(index_bytes) = conv
                    .phrase_trie
                    .phrase_pinyin_indices_bytes(value_bytes, char_count)
                    && !index_bytes.is_empty()
                {
                    emit_phrase_indices_from_bytes(&mut writer, &mut out_idx, index_bytes);
                    writer.commit_up_to(out_idx);
                    pos += matched_len;
                    continue;
                }
            } else {
                debug_assert!(
                    false,
                    "ragged phrase-trie match len={matched_len} (DATrie upstream should reject 0x00 input)"
                );
            }
        }

        // CJK lane. Flat-table lookup.
        let idx = (cp - CJK_BASE) as usize;
        let sidx = conv.flat_table[idx];

        if sidx == POLYPHONIC {
            // Phrase-trie slow path: inline zero-alloc disambiguation.
            let consumed = resolve_polyphonic(conv, tail, ch, ch_len, &mut writer, &mut out_idx);
            writer.commit_up_to(out_idx);
            pos += consumed;
            continue;
        }

        // Monophonic CJK lane. Direct gather from the baked table.
        // Spec §6.3 invariant 1 guarantees PLAIN_PTR_BY_CP[idx] is a
        // non-sentinel packed entry whenever the flat table is non-POLYPHONIC.
        let packed = PLAIN_PTR_BY_CP[idx];
        debug_assert!(
            !plain_ptr_is_sentinel(packed),
            "spec §6.3 invariant 1 violated at cp={cp:#X} (flat={sidx})"
        );
        // SAFETY: out_idx < writer.capacity().
        if plain_ptr_is_sentinel(packed) {
            // Defence-in-depth: spec §6.2 calls out "unmapped" (char-trie
            // readings) as also reaching the sentinel. Format via the
            // runtime formatter rather than UB on a bogus slice.
            let s = conv.syllables.get(sidx as usize).copied().unwrap_or("?");
            let owned = format_syllable_with(s, &PinyinOptions::with_style(PinyinStyle::Plain));
            unsafe {
                writer.write_owned(out_idx, owned);
            }
        } else {
            let s = plain_from_cp_packed(packed);
            unsafe {
                writer.write_borrowed(out_idx, s);
            }
        }
        out_idx += 1;
        writer.commit_up_to(out_idx);
        pos += ch_len;
    }

    writer.finish()
}

/// Test-only surface re-exporting the baked Stage-2 Plain tables so
/// integration tests (see `tests/plain_tables_invariants.rs`) can
/// re-verify spec §6.3 invariants 1, 2, 3, 5 at runtime. Gated behind
/// the `test-hooks` Cargo feature; the production build keeps the
/// statics crate-private via `plain_tables`' `pub(crate)` module gate.
#[cfg(feature = "test-hooks")]
pub mod __test_hooks {
    pub use crate::pinyin::plain_tables::{
        PLAIN_PTR_BY_CP, PLAIN_STRING_POOL, plain_ptr_is_sentinel, plain_ptr_len, plain_ptr_offset,
    };
}
