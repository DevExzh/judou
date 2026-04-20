//! SIMD-accelerated gather helpers for pinyin lookup.
//!
//! This module exposes a thin, `pub(crate)` wrapper over
//! [`crate::simd::pinyin_gather`] that operates on a growable
//! [`Vec<u16>`] output buffer. The wrapper is intended for use from the
//! pinyin hot path (Tasks 10/11/12 of the v0.3.0 rework), where the
//! syllable-index buffer is reused across CJK runs.
//!
//! Semantics (mirroring `crate::simd::scalar::pinyin_gather`):
//!
//! * Codepoints in `U+4E00..=U+9FFF` are looked up in `char_table` at
//!   `cp - CJK_BASE` and the raw `u16` entry is written. Polyphonic or
//!   unmapped entries carry the in-table sentinel `0xFFFF`.
//! * Codepoints outside that range write `0` (the out-of-range sentinel
//!   used by the batched gather; callers must handle these via the
//!   non-flat-table path, e.g. char-trie or passthrough).
//!
//! In addition, Task 23 moved the internal converter hot-loop bodies
//! and a handful of small helpers here so `pinyin/mod.rs` can stay as
//! a thin dispatcher. The public [`super::PinyinConverter`] methods in
//! `mod.rs` are one-line delegators onto the free functions below;
//! their behaviour is unchanged.

use crate::dict::DictData;

use super::format::format_syllable;
use super::tables::pick_table;
use super::{
    CJK_BASE, CJK_LIMIT, POLYPHONIC, PinyinConverter, PinyinOptions, PinyinStyle, SANDHI_SENTINEL,
    sandhi,
};
use std::borrow::Cow;

/// Reusable scratch buffers for CJK-run codepoint decoding and
/// SIMD-gather syllable indices. Owned by [`PinyinConverter`] and
/// reused across calls to keep zero allocations in the hot path.
///
/// Fields past `indices` are also reused by
/// [`convert_tonemark_borrowed`] (and the heteronym variant) to hold
/// the per-call decode/sandhi buffers that used to be fresh `Vec`s.
/// Callers are responsible for `clear()`ing each buffer before use.
#[derive(Default)]
pub(crate) struct Scratch {
    pub codepoints: Vec<u32>,
    pub indices: Vec<u16>,
    pub input_chars: Vec<char>,
    pub natural_idx: Vec<Option<u16>>,
    pub run_byte_offsets: Vec<usize>,
    pub sandhi_indices: Vec<u16>,
    /// Snapshot of `sandhi_indices` captured before
    /// `apply_tone_sandhi` mutates it, used to diff for the
    /// index-to-syllable rewrite pass. Replaces the prior
    /// `sandhi_indices.clone()` allocation.
    pub sandhi_prev: Vec<u16>,
    /// Per-phrase-hit decoded chars for the polyphone/phrase-trie
    /// branches. Cleared before each use.
    pub consumed_chars: Vec<char>,
}

/// Gather pinyin syllable indices for a run of codepoints via the
/// dispatched SIMD backend.
///
/// `out` is cleared and resized to `codepoints.len()` before the call;
/// every slot is written by [`crate::simd::pinyin_gather`], so the
/// initial fill value does not leak into observable state.
///
/// # Panics
///
/// Panics if `char_table.len() < 0x5200` (the flat CJK table length);
/// see [`crate::simd::pinyin_gather`] for the authoritative precondition.
pub(crate) fn gather_cjk_run(codepoints: &[u32], char_table: &[u16], out: &mut Vec<u16>) {
    out.clear();
    out.resize(codepoints.len(), 0);
    crate::simd::pinyin_gather(codepoints, char_table, out.as_mut_slice());
}

// ---------------------------------------------------------------------------
// Internal helpers (moved from mod.rs during Task 23)
// ---------------------------------------------------------------------------

/// Look up a syllable string by index, returning "?" if out of bounds.
#[inline]
pub(super) fn syllable_str(conv: &PinyinConverter<'_>, idx: u16) -> &'static str {
    let i = idx as usize;
    if i < conv.syllables.len() {
        conv.syllables[i]
    } else {
        "?"
    }
}

/// Disambiguate a polyphonic character using the phrase trie.
///
/// Falls back to the char trie's `default_reading`, then to "?".
pub(super) fn disambiguate(
    conv: &PinyinConverter<'_>,
    input: &str,
    byte_pos: usize,
    ch: char,
) -> String {
    let tail = &input.as_bytes()[byte_pos..];

    if let Some((_matched_len, value_bytes)) = conv.phrase_trie.longest_prefix_match(tail)
        && let Some(idx) = conv.phrase_trie.get_first_pinyin_index(value_bytes)
    {
        return syllable_str(conv, idx).to_owned();
    }

    if let Some(idx) = conv.char_trie.default_reading(ch) {
        return syllable_str(conv, idx).to_owned();
    }

    "?".to_owned()
}

/// Disambiguate polyphonic characters starting at `byte_pos` using
/// phrase-level trie matching, returning syllable indices.
pub(super) fn disambiguate_phrase_indexed(
    conv: &PinyinConverter<'_>,
    input: &str,
    byte_pos: usize,
    ch: char,
) -> (Vec<u16>, usize) {
    let tail = &input.as_bytes()[byte_pos..];

    if let Some((matched_len, value_bytes)) = conv.phrase_trie.longest_prefix_match(tail)
        && matched_len > 0
    {
        debug_assert!(
            matched_len % 3 == 0,
            "phrase-trie match length must be a multiple of 3 (CJK = 3-byte UTF-8)"
        );
        let char_count = matched_len / 3;
        let indices = conv
            .phrase_trie
            .get_phrase_pinyin_indices(value_bytes, char_count);
        if !indices.is_empty() {
            return (indices.to_vec(), matched_len);
        }
    }

    if let Some((_matched_len, value_bytes)) = conv.phrase_trie.longest_prefix_match(tail)
        && let Some(idx) = conv.phrase_trie.get_first_pinyin_index(value_bytes)
    {
        return (vec![idx], ch.len_utf8());
    }
    if let Some(idx) = conv.char_trie.default_reading(ch) {
        return (vec![idx], ch.len_utf8());
    }
    (vec![SANDHI_SENTINEL], ch.len_utf8())
}

// ---------------------------------------------------------------------------
// Converter hot loops (moved from mod.rs during Task 23)
// ---------------------------------------------------------------------------

/// Core conversion pass. Produces tone-mark syllables (with sandhi
/// applied) plus a parallel `Vec<bool>` where `true` marks entries
/// that came from a CJK pinyin reading and `false` marks passthrough
/// characters, and a parallel `Vec<u16>` of post-sandhi dict-syllable
/// indices (with `SANDHI_SENTINEL` for passthrough entries). Used by
/// both `convert` and `convert_with`.
///
/// Entries backed by the static syllable blob are emitted as
/// `Cow::Borrowed`, so CJK-heavy input incurs no per-syllable
/// allocation on this path.
pub(super) fn convert_raw(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> (Vec<Cow<'static, str>>, Vec<bool>, Vec<u16>) {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;

    let mut tone_mark_result: Vec<Cow<'static, str>> = Vec::with_capacity(input.len() / 2);
    let mut input_chars: Vec<char> = Vec::with_capacity(input.len() / 2);
    let mut has_pinyin: Vec<bool> = Vec::with_capacity(input.len() / 2);
    let mut sandhi_indices: Vec<u16> = Vec::with_capacity(input.len() / 2);

    let mut run_byte_offsets: Vec<usize> = Vec::new();

    while pos < len {
        // --- ASCII fast lane ---
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            for i in 0..skip {
                tone_mark_result.push(Cow::Owned(input[pos + i..pos + i + 1].to_owned()));
                input_chars.push(bytes[pos + i] as char);
                has_pinyin.push(false);
                sandhi_indices.push(SANDHI_SENTINEL);
            }
            pos += skip;
            continue;
        }

        let run_start = pos;
        run_byte_offsets.clear();
        {
            let mut scratch = conv.scratch.borrow_mut();
            let Scratch {
                codepoints,
                indices,
                ..
            } = &mut *scratch;
            codepoints.clear();
            let mut scan = pos;
            while scan < len {
                let b = bytes[scan];
                if b < 0x80 {
                    break;
                }
                let ch = input[scan..].chars().next().unwrap();
                run_byte_offsets.push(scan);
                codepoints.push(ch as u32);
                scan += ch.len_utf8();
            }
            gather_cjk_run(codepoints, &conv.flat_table[..], indices);
        }

        let run_len = run_byte_offsets.len();
        let mut i = 0;
        while i < run_len {
            debug_assert_eq!(pos, run_byte_offsets[i]);
            let cp = {
                let scratch = conv.scratch.borrow();
                scratch.codepoints[i]
            };
            let ch = unsafe { char::from_u32_unchecked(cp) };
            let ch_len = ch.len_utf8();

            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                let tail = &bytes[pos..];
                if let Some((matched_len, value_bytes)) =
                    conv.phrase_trie.longest_prefix_match(tail)
                    && matched_len > ch_len
                {
                    debug_assert!(
                        matched_len % 3 == 0,
                        "phrase-trie match length must be a multiple of 3 (CJK = 3-byte UTF-8)"
                    );
                    let char_count = matched_len / 3;
                    let indices = conv
                        .phrase_trie
                        .get_phrase_pinyin_indices(value_bytes, char_count);
                    if !indices.is_empty() {
                        let consumed_chars: Vec<char> =
                            input[pos..pos + matched_len].chars().collect();
                        for (k, &idx) in indices.iter().enumerate() {
                            tone_mark_result.push(Cow::Borrowed(syllable_str(conv, idx)));
                            input_chars.push(if k < consumed_chars.len() {
                                consumed_chars[k]
                            } else {
                                ch
                            });
                            has_pinyin.push(true);
                            sandhi_indices.push(idx);
                        }
                        pos += matched_len;
                        let new_i = run_byte_offsets[i..]
                            .iter()
                            .position(|&off| off >= pos)
                            .map(|rel| i + rel);
                        match new_i {
                            Some(n) => i = n,
                            None => {
                                i = run_len;
                            },
                        }
                        continue;
                    }
                }

                let syllable_idx = {
                    let scratch = conv.scratch.borrow();
                    scratch.indices[i]
                };

                if syllable_idx == POLYPHONIC {
                    let (idx_vec, consumed) = disambiguate_phrase_indexed(conv, input, pos, ch);
                    let consumed_chars: Vec<char> = input[pos..pos + consumed].chars().collect();
                    for (k, &idx) in idx_vec.iter().enumerate() {
                        let syl: Cow<'static, str> = if idx == SANDHI_SENTINEL {
                            Cow::Borrowed("?")
                        } else {
                            Cow::Borrowed(syllable_str(conv, idx))
                        };
                        tone_mark_result.push(syl);
                        input_chars.push(if k < consumed_chars.len() {
                            consumed_chars[k]
                        } else {
                            ch
                        });
                        has_pinyin.push(true);
                        sandhi_indices.push(idx);
                    }
                    pos += consumed;
                    let new_i = run_byte_offsets[i..]
                        .iter()
                        .position(|&off| off >= pos)
                        .map(|rel| i + rel);
                    match new_i {
                        Some(n) => i = n,
                        None => {
                            i = run_len;
                        },
                    }
                    continue;
                } else {
                    let syllable = syllable_str(conv, syllable_idx);
                    tone_mark_result.push(Cow::Borrowed(syllable));
                    input_chars.push(ch);
                    has_pinyin.push(true);
                    sandhi_indices.push(syllable_idx);
                }
            } else {
                if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
                    tone_mark_result.push(Cow::Borrowed(syllable_str(conv, reading_idx)));
                    input_chars.push(ch);
                    has_pinyin.push(true);
                    sandhi_indices.push(reading_idx);
                } else {
                    tone_mark_result.push(Cow::Owned(ch.to_string()));
                    input_chars.push(ch);
                    has_pinyin.push(false);
                    sandhi_indices.push(SANDHI_SENTINEL);
                }
            }

            pos += ch_len;
            i += 1;
        }

        debug_assert!(pos > run_start || run_len == 0);
        if run_len == 0 {
            break;
        }
    }

    debug_assert_eq!(tone_mark_result.len(), sandhi_indices.len());
    debug_assert_eq!(tone_mark_result.len(), input_chars.len());
    {
        let mut scratch = conv.scratch.borrow_mut();
        scratch.sandhi_prev.clear();
        scratch.sandhi_prev.extend_from_slice(&sandhi_indices);
        sandhi::apply_tone_sandhi(
            &input_chars,
            &mut sandhi_indices,
            DictData::global().syllable_tones(),
        );
        for i in 0..sandhi_indices.len() {
            if sandhi_indices[i] != scratch.sandhi_prev[i] {
                tone_mark_result[i] = Cow::Borrowed(syllable_str(conv, sandhi_indices[i]));
            }
        }
    }
    sandhi::apply_neutral_sandhi_cows(
        &input_chars,
        &mut tone_mark_result,
        Some(&mut sandhi_indices),
    );

    (tone_mark_result, has_pinyin, sandhi_indices)
}

/// Stage 1 Plain fast path. Mirrors `convert_raw` but:
/// (a) never runs sandhi (spec §6.3 invariant 5 guarantees Plain is
///     sandhi-invariant: `plain(syl_orig) == plain(syl_mutated)` for
///     every sandhi-reachable pair);
/// (b) skips `phrase_trie.longest_prefix_match` whenever the
///     `PHRASE_STARTER_BITSET` bit for the current codepoint is clear,
///     which empirically covers ~95% of CJK characters on natural text;
/// (c) formats each emitted syllable via
///     `format_syllable_with(..., Plain)` directly — Stage 2 replaces
///     this with a `PLAIN_PTR_BY_CP` table lookup.
///
/// Only called by `convert_with` when `opts.style == Plain && !opts.v_to_u
/// && opts.neutral_tone_with_five && !opts.strict_initial` (the Stage 1
/// dispatch quad; see `pinyin/mod.rs` `convert_with`). Spec §5.2 only
/// mandates the first two flags, but the fast path cannot honor non-default
/// `neutral_tone_with_five` or `strict_initial` either, so the extra guards
/// are safe (and will be relaxed as the baked Plain tables land in Stage 2).
//
// Task 2.5 superseded this Stage 1 fast path with the scalar direct-gather
// module `plain_borrowed`. The function is left in place for Task 2.8 to
// tombstone; silence dead_code until then.
#[allow(dead_code)]
pub(super) fn convert_raw_plain_fast_path(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    use super::format::format_syllable_with;

    let bitset = DictData::global().pinyin_phrase_starter_bitset();
    let plain_opts = PinyinOptions::with_style(PinyinStyle::Plain);

    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;

    let mut result: Vec<Cow<'static, str>> = Vec::with_capacity(input.len() / 2);
    let mut run_byte_offsets: Vec<usize> = Vec::new();

    while pos < len {
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            for i in 0..skip {
                result.push(Cow::Owned(input[pos + i..pos + i + 1].to_owned()));
            }
            pos += skip;
            continue;
        }

        let run_start = pos;
        run_byte_offsets.clear();
        {
            let mut scratch = conv.scratch.borrow_mut();
            let Scratch {
                codepoints,
                indices,
                ..
            } = &mut *scratch;
            codepoints.clear();
            let mut scan = pos;
            while scan < len {
                let b = bytes[scan];
                if b < 0x80 {
                    break;
                }
                let lead = bytes[scan];
                let width = if (0xE0..=0xEF).contains(&lead) {
                    3
                } else {
                    input[scan..].chars().next().unwrap().len_utf8()
                };
                let cp = input[scan..].chars().next().unwrap() as u32;
                run_byte_offsets.push(scan);
                codepoints.push(cp);
                scan += width;
            }
            gather_cjk_run(codepoints, &conv.flat_table[..], indices);
        }

        let run_len = run_byte_offsets.len();
        let mut i = 0;
        while i < run_len {
            debug_assert_eq!(pos, run_byte_offsets[i]);
            let cp = {
                let scratch = conv.scratch.borrow();
                scratch.codepoints[i]
            };
            let ch = unsafe { char::from_u32_unchecked(cp) };
            let ch_len = ch.len_utf8();

            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                let off = (cp - CJK_BASE) as usize;
                let is_phrase_starter = (bitset[off >> 6] >> ((off as u64) & 63)) & 1 != 0;

                if is_phrase_starter {
                    let tail = &bytes[pos..];
                    if let Some((matched_len, value_bytes)) =
                        conv.phrase_trie.longest_prefix_match(tail)
                        && matched_len > ch_len
                    {
                        let char_count = matched_len / 3;
                        let indices_slice = conv
                            .phrase_trie
                            .get_phrase_pinyin_indices(value_bytes, char_count);
                        if !indices_slice.is_empty() {
                            for &idx in &indices_slice {
                                let syl = syllable_str(conv, idx);
                                result.push(Cow::Owned(format_syllable_with(syl, &plain_opts)));
                            }
                            pos += matched_len;
                            let new_i = run_byte_offsets[i..]
                                .iter()
                                .position(|&o| o >= pos)
                                .map(|rel| i + rel);
                            match new_i {
                                Some(n) => i = n,
                                None => {
                                    i = run_len;
                                },
                            }
                            continue;
                        }
                    }
                }

                let syllable_idx = {
                    let scratch = conv.scratch.borrow();
                    scratch.indices[i]
                };

                if syllable_idx == POLYPHONIC {
                    let (idx_vec, consumed) = disambiguate_phrase_indexed(conv, input, pos, ch);
                    for &idx in &idx_vec {
                        if idx == SANDHI_SENTINEL {
                            result.push(Cow::Borrowed("?"));
                        } else {
                            let syl = syllable_str(conv, idx);
                            result.push(Cow::Owned(format_syllable_with(syl, &plain_opts)));
                        }
                    }
                    pos += consumed;
                    let new_i = run_byte_offsets[i..]
                        .iter()
                        .position(|&o| o >= pos)
                        .map(|rel| i + rel);
                    match new_i {
                        Some(n) => i = n,
                        None => {
                            i = run_len;
                        },
                    }
                    continue;
                } else {
                    let syl = syllable_str(conv, syllable_idx);
                    result.push(Cow::Owned(format_syllable_with(syl, &plain_opts)));
                }
            } else {
                if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
                    let syl = syllable_str(conv, reading_idx);
                    result.push(Cow::Owned(format_syllable_with(syl, &plain_opts)));
                } else {
                    result.push(Cow::Owned(ch.to_string()));
                }
            }

            pos += ch_len;
            i += 1;
        }

        debug_assert!(pos > run_start || run_len == 0);
        if run_len == 0 {
            break;
        }
    }

    result
}

/// Convert input to pinyin for a simple style. Top-level dispatcher shared by
/// [`PinyinConverter::convert`].
pub(super) fn convert(
    conv: &PinyinConverter<'_>,
    input: &str,
    style: PinyinStyle,
) -> Vec<Cow<'static, str>> {
    let (tone_mark_result, has_pinyin, sandhi_indices) = convert_raw(conv, input);
    if style == PinyinStyle::ToneMark {
        tone_mark_result
    } else {
        // Task B: wire `pick_table` into the owned path. For every style
        // covered by the baked matrix (all non-ToneMark styles under
        // default flags), a single dispatcher call outside the loop plus
        // a direct index into the returned `&'static [&'static str]`
        // replaces the per-syllable `format_syllable` runtime formatter.
        // Task E: emit `Cow::Borrowed` from the blob so CJK-heavy input
        // remains zero-alloc-per-syllable.
        let opts = PinyinOptions::with_style(style);
        let table = pick_table(&opts);
        tone_mark_result
            .iter()
            .zip(has_pinyin.iter())
            .zip(sandhi_indices.iter())
            .map(|((s, &is_pinyin), &idx)| -> Cow<'static, str> {
                if is_pinyin && idx != SANDHI_SENTINEL {
                    Cow::Borrowed(table[idx as usize])
                } else if is_pinyin {
                    // Passthrough CJK reading from char_trie/disambiguation
                    // that landed on `SANDHI_SENTINEL` (e.g., disambiguate
                    // fallback "?"). The tone-mark string is already the
                    // right shape for `format_syllable` to transform.
                    Cow::Owned(format_syllable(s, style))
                } else {
                    s.clone()
                }
            })
            .collect()
    }
}

// ToneMark borrowed hot loop: moved to
// `super::tonemark_borrowed::convert_tonemark_borrowed` in Task G so
// its hot loop does not contend for inlining budget with
// `convert_raw` / `convert_prescan` in this compilation unit.

// ---------------------------------------------------------------------------
// Stage 1 parity test helper
// ---------------------------------------------------------------------------

/// Test-only reference path: runs the pre-Stage-1 recipe (tone-mark
/// `convert_raw` + per-syllable `format_syllable_with`) so an
/// integration test can diff it against `convert_raw_plain_fast_path`.
///
/// Exposed as `#[doc(hidden)] pub` because integration tests
/// (`crates/judou-core/tests/pinyin_plain_fast_path_parity.rs`) compile
/// as a separate crate that only sees `pub` items, and `#[cfg(test)]`
/// does NOT apply to the library when integration tests build it.
/// Not part of the stable API; callers outside this crate must not
/// depend on it.
#[doc(hidden)]
pub fn convert_plain_reference_for_test(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    use super::format::format_syllable_with;
    let plain_opts = PinyinOptions::with_style(PinyinStyle::Plain);
    let (tone_mark_result, has_pinyin, _sandhi_indices) = convert_raw(conv, input);
    tone_mark_result
        .iter()
        .zip(has_pinyin.iter())
        .map(|(s, &is_pinyin)| -> Cow<'static, str> {
            if is_pinyin {
                Cow::Owned(format_syllable_with(s, &plain_opts))
            } else {
                s.clone()
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// convert_prescan (pipeline fusion path)
// ---------------------------------------------------------------------------

pub(crate) fn convert_prescan(
    conv: &PinyinConverter<'_>,
    input: &str,
    chunks: &[crate::pipeline::InputChunk],
    codepoints: &[u32],
    style: PinyinStyle,
    _word_boundaries: Option<&[core::ops::Range<usize>]>,
) -> Vec<Cow<'static, str>> {
    let mut tone_mark_result: Vec<Cow<'static, str>> = Vec::with_capacity(input.len() / 2);
    let mut input_chars: Vec<char> = Vec::with_capacity(input.len() / 2);
    let mut has_pinyin: Vec<bool> = Vec::with_capacity(input.len() / 2);
    let mut sandhi_indices: Vec<u16> = Vec::with_capacity(input.len() / 2);
    let mut syl_buf: Vec<u16> = Vec::new();

    for chunk in chunks {
        match chunk {
            crate::pipeline::InputChunk::Ascii { start, end } => {
                for i in *start..*end {
                    tone_mark_result.push(Cow::Owned(input[i..i + 1].to_owned()));
                    input_chars.push(input.as_bytes()[i] as char);
                    has_pinyin.push(false);
                    sandhi_indices.push(SANDHI_SENTINEL);
                }
            },
            crate::pipeline::InputChunk::Cjk {
                start,
                cp_offset,
                count,
                ..
            } => {
                let cps = &codepoints[*cp_offset..*cp_offset + *count];

                syl_buf.clear();
                syl_buf.resize(*count, 0);
                crate::simd::pinyin_gather(cps, &conv.flat_table[..], &mut syl_buf);

                let mut i = 0;
                while i < *count {
                    let cp = cps[i];
                    let syllable_idx = syl_buf[i];

                    if !(CJK_BASE..CJK_LIMIT).contains(&cp) {
                        let ch = unsafe { char::from_u32_unchecked(cp) };
                        if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
                            tone_mark_result.push(Cow::Borrowed(syllable_str(conv, reading_idx)));
                            input_chars.push(ch);
                            has_pinyin.push(true);
                            sandhi_indices.push(reading_idx);
                        } else {
                            tone_mark_result.push(Cow::Owned(ch.to_string()));
                            input_chars.push(ch);
                            has_pinyin.push(false);
                            sandhi_indices.push(SANDHI_SENTINEL);
                        }
                        i += 1;
                        continue;
                    }

                    if syllable_idx == POLYPHONIC {
                        let char_pos = *start + i * 3;
                        let ch = unsafe { char::from_u32_unchecked(cp) };
                        let (idx_vec, consumed) =
                            disambiguate_phrase_indexed(conv, input, char_pos, ch);
                        let consumed_chars: Vec<char> =
                            input[char_pos..char_pos + consumed].chars().collect();
                        for (j, &idx) in idx_vec.iter().enumerate() {
                            let syl: Cow<'static, str> = if idx == SANDHI_SENTINEL {
                                Cow::Borrowed("?")
                            } else {
                                Cow::Borrowed(syllable_str(conv, idx))
                            };
                            tone_mark_result.push(syl);
                            input_chars.push(if j < consumed_chars.len() {
                                consumed_chars[j]
                            } else {
                                ch
                            });
                            has_pinyin.push(true);
                            sandhi_indices.push(idx);
                        }
                        debug_assert_eq!(consumed % 3, 0);
                        let advance = consumed / 3;
                        if i + advance >= *count {
                            break;
                        }
                        i += advance;
                        continue;
                    } else {
                        let syllable = syllable_str(conv, syllable_idx);
                        let ch = unsafe { char::from_u32_unchecked(cp) };
                        tone_mark_result.push(Cow::Borrowed(syllable));
                        input_chars.push(ch);
                        has_pinyin.push(true);
                        sandhi_indices.push(syllable_idx);
                    }
                    i += 1;
                }
            },
            crate::pipeline::InputChunk::Other { start, end } => {
                for ch in input[*start..*end].chars() {
                    tone_mark_result.push(Cow::Owned(ch.to_string()));
                    input_chars.push(ch);
                    has_pinyin.push(false);
                    sandhi_indices.push(SANDHI_SENTINEL);
                }
            },
        }
    }

    debug_assert_eq!(tone_mark_result.len(), sandhi_indices.len());
    debug_assert_eq!(tone_mark_result.len(), input_chars.len());
    {
        let mut scratch = conv.scratch.borrow_mut();
        scratch.sandhi_prev.clear();
        scratch.sandhi_prev.extend_from_slice(&sandhi_indices);
        sandhi::apply_tone_sandhi(
            &input_chars,
            &mut sandhi_indices,
            DictData::global().syllable_tones(),
        );
        for i in 0..sandhi_indices.len() {
            if sandhi_indices[i] != scratch.sandhi_prev[i] {
                tone_mark_result[i] = Cow::Borrowed(syllable_str(conv, sandhi_indices[i]));
            }
        }
    }
    sandhi::apply_neutral_sandhi_cows(
        &input_chars,
        &mut tone_mark_result,
        Some(&mut sandhi_indices),
    );

    if style == PinyinStyle::ToneMark {
        tone_mark_result
    } else {
        // Task C: mirror Task B's owned-path pick_table hoist into the
        // pre-scan fusion path. One dispatcher call outside the loop
        // hands back a `&'static [&'static str]` whose entries we index
        // by the post-sandhi dict index in `sandhi_indices`. Slots with
        // `SANDHI_SENTINEL` (disambiguate fallback "?" / ASCII / Other)
        // fall through to the runtime formatter, preserving behaviour.
        // Task E: emit `Cow::Borrowed` from the blob.
        let opts = PinyinOptions::with_style(style);
        let table = pick_table(&opts);
        tone_mark_result
            .iter()
            .zip(has_pinyin.iter())
            .zip(sandhi_indices.iter())
            .map(|((s, &is_pinyin), &idx)| -> Cow<'static, str> {
                if is_pinyin && idx != SANDHI_SENTINEL {
                    Cow::Borrowed(table[idx as usize])
                } else if is_pinyin {
                    Cow::Owned(format_syllable(s, style))
                } else {
                    s.clone()
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::DictData;
    use crate::simd::scalar::{CJK_BASE, CJK_LAST};

    /// Reference lookup mirroring `crate::simd::scalar::pinyin_gather`:
    /// in-range → raw table entry (may be `0xFFFF`), out-of-range → `0`.
    fn scalar_lookup(cp: u32, table: &[u16]) -> u16 {
        if (CJK_BASE..=CJK_LAST).contains(&cp) {
            table[(cp - CJK_BASE) as usize]
        } else {
            0
        }
    }

    #[test]
    fn gather_matches_scalar_lookup() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        let input: Vec<u32> = "我们喜欢北京烤鸭中国人民"
            .chars()
            .map(|c| c as u32)
            .collect();
        let mut out = Vec::new();
        gather_cjk_run(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
        assert_eq!(out.len(), input.len());
    }

    #[test]
    fn gather_returns_sentinel_for_unknown_codepoints() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        // 'a' is below CJK_BASE, '啊' is in range, U+FFFD is above CJK_LAST.
        let input: Vec<u32> = vec!['a' as u32, '啊' as u32, '\u{FFFD}' as u32];
        let mut out = Vec::new();
        gather_cjk_run(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
        // Out-of-range codepoints produce the gather's 0 sentinel (matches
        // the scalar reference); callers route these through the non-flat
        // path.
        assert_eq!(out[0], 0, "ASCII must produce the 0 sentinel");
        assert_eq!(out[2], 0, "U+FFFD must produce the 0 sentinel");
    }

    #[test]
    fn gather_matches_scalar_for_long_run() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        let s = "我们喜欢北京烤鸭中国人民万岁天安门长城黄河长江珠江三峡西湖东湖南山北海";
        let input: Vec<u32> = s.chars().map(|c| c as u32).collect();
        assert!(
            input.len() >= 32,
            "need at least one full SIMD block, got {}",
            input.len()
        );
        let mut out = Vec::new();
        gather_cjk_run(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
    }

    // -- Scratch / convert_ref / sandhi / disambiguate tests ------------------
    //
    // Moved from pinyin/mod.rs during Task 23 (file-split refactor) so
    // mod.rs can stay at ≤ 400 lines. These tests exercise logic whose
    // implementation now lives in this module.

    use crate::pinyin::{PinyinConverter, PinyinOptions, PinyinStyle};
    use std::cell::RefCell;

    #[test]
    fn tonemark_is_borrowed_direct() {
        let conv = PinyinConverter::new(DictData::global());
        let out = conv.convert_ref("好", PinyinStyle::ToneMark);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_borrowed());
        assert_eq!(out[0].as_str(), "hǎo");
    }

    #[test]
    fn scratch_is_reused() {
        let c = PinyinConverter::new(DictData::global());
        let _ = c.convert("中国人", PinyinStyle::Plain);
        let cap1 = c.scratch_capacity();
        let _ = c.convert("你好世界", PinyinStyle::Plain);
        let cap2 = c.scratch_capacity();
        assert!(
            cap1 > 0 && cap2 >= cap1,
            "scratch must grow from zero and not shrink (cap1={cap1}, cap2={cap2})"
        );
    }

    #[test]
    fn scratch_accessor_exists_and_starts_empty() {
        let c = PinyinConverter::new(DictData::global());
        assert_eq!(c.scratch_capacity(), 0, "fresh converter has empty scratch");
    }

    #[test]
    fn scratch_capacity_reflects_manual_reserves() {
        let c = PinyinConverter::new(DictData::global());
        c.scratch_reserve_for_test(128);
        assert!(c.scratch_capacity() >= 128);
    }

    #[test]
    fn convert_ref_tonemark_borrows_from_dict() {
        let c = PinyinConverter::new(DictData::global());
        let syls = c.convert_ref("中国人", PinyinStyle::ToneMark);
        assert!(syls.iter().all(|s| s.is_borrowed()));
    }

    #[test]
    fn convert_raw_simd_parity() {
        let c = PinyinConverter::new(DictData::global());
        let got = c.convert("我们喜欢 Beijing 烤鸭", PinyinStyle::Plain);
        assert_eq!(got.join(" "), "wo men xi huan   B e i j i n g   kao ya");
    }

    #[test]
    fn heteronym_monophonic_matches_monomorphic() {
        let ju = crate::Judou::new();
        let mono = ju.pinyin("你好世界", PinyinStyle::ToneMark);
        let het: Vec<std::borrow::Cow<'static, str>> = ju
            .pinyin_heteronym_with(
                "你好世界",
                &PinyinOptions {
                    heteronym: true,
                    ..Default::default()
                },
            )
            .into_iter()
            .map(|row| row[0].clone())
            .collect();
        assert_eq!(mono, het);
    }

    #[test]
    fn heteronym_respects_style_plain() {
        let ju = crate::Judou::new();
        let opts = PinyinOptions {
            style: PinyinStyle::Plain,
            heteronym: true,
            ..Default::default()
        };
        let got = ju.pinyin_heteronym_with("重", &opts);
        assert_eq!(got.len(), 1);
        assert_eq!(
            got[0].iter().map(|s| s.as_ref()).collect::<Vec<&str>>(),
            vec!["zhong", "chong", "tong"]
        );
    }

    #[test]
    fn heteronym_takes_style_argument() {
        let ju = crate::Judou::new();
        let tm = ju.pinyin_heteronym("重", PinyinStyle::ToneMark);
        assert_eq!(tm, vec![vec!["zhòng", "chóng", "tóng"]]);

        let plain = ju.pinyin_heteronym("重", PinyinStyle::Plain);
        assert_eq!(plain, vec![vec!["zhong", "chong", "tong"]]);
    }

    #[test]
    fn convert_ref_is_fully_borrowed_on_1mib() {
        let ju = crate::Judou::new();
        let big = "中国人民".repeat(65_536);
        let syls = ju.pinyin_ref(&big, crate::PinyinStyle::ToneMark);
        assert!(syls.iter().all(|s| s.is_borrowed()));
    }

    #[test]
    fn non_cjk_passthrough_empty() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert("", PinyinStyle::ToneMark);
        assert!(result.is_empty());
    }

    #[test]
    fn basic_pinyin_lookup_multiple_chars() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert("\u{4E2D}\u{56FD}", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 2);
        for r in &result {
            assert!(!r.is_empty() && r != "?");
        }
    }

    #[test]
    fn pinyin_mixed_cjk_and_ascii() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert("A\u{4E2D}B", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], "A");
        assert_eq!(result[2], "B");
        assert!(!result[1].is_empty() && result[1] != "?");
    }

    #[test]
    fn convert_heteronym_non_cjk() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert_heteronym("AB");
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], vec!["A"]);
        assert_eq!(result[1], vec!["B"]);
    }

    #[test]
    fn convert_heteronym_empty() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert_heteronym("");
        assert!(result.is_empty());
    }

    #[test]
    fn sandhi_across_ascii_gap_still_fires() {
        let c = PinyinConverter::new(DictData::global());
        let got = c.convert("不对", PinyinStyle::ToneMark).join(" ");
        assert_eq!(got, "bú duì");
        let got2 = c.convert("不 对", PinyinStyle::ToneMark).join(" ");
        assert_eq!(got2, "bú   duì");
    }

    /// Task B invariant: blob-backed `pick_table` output equals the
    /// runtime-formatter output syllable-by-syllable for a small fixed
    /// CJK fixture spanning tones 1/2/3/4/neutral plus a neutral-tone
    /// trailing particle. Guards against codegen drift between the
    /// baked ToneMark blob and `format_syllable_with`.
    ///
    /// Task C extension: also exercises non-ToneMark styles (Plain,
    /// ToneNumber) on both the owned `convert` path and the pre-scan
    /// `convert_prescan` fusion path, per-syllable, to guard against
    /// blob drift in the newly hoisted `pick_table` call sites. Fixture
    /// widened with 四 (sì, tone 4) to cover all four lexical tones.
    #[test]
    fn convert_tonemark_blob_matches_format_syllable_with() {
        use crate::pinyin::format::format_syllable_with;
        use crate::pinyin::tables::pick_table;

        let conv = PinyinConverter::new(DictData::global());
        // Tone 1 中 (zhōng), tone 2 文 (wén), tone 3 处/好 (chǔ/hǎo),
        // tone 4 四 (sì), neutral 子 (zi). Now covers all four lexical
        // tones plus neutral.
        let fixture = "中文处理四好子";
        let got = conv.convert(fixture, PinyinStyle::ToneMark);
        assert_eq!(got.len(), fixture.chars().count());

        // Each output syllable must equal `format_syllable_with` applied
        // to itself with ToneMark/default flags (which is the identity
        // for ToneMark), proving the blob-backed path agrees with the
        // runtime formatter for every emitted syllable.
        let opts = PinyinOptions {
            style: PinyinStyle::ToneMark,
            ..Default::default()
        };
        for syl in &got {
            assert_eq!(
                *syl,
                format_syllable_with(syl, &opts),
                "blob-backed ToneMark output drifted from format_syllable_with for {syl:?}"
            );
        }

        // Secondary invariant: for every CJK syllable in the fixture,
        // the post-sandhi dict index returned by `convert_raw` indexes
        // into the ToneMark blob (via `pick_table`) to recover the same
        // string the convert path emitted. This is the exact access
        // pattern Task E will lift into `Cow::Borrowed`.
        let tonemark_table = pick_table(&opts);
        let (raw_strings, has_pinyin, sandhi_indices) = super::convert_raw(&conv, fixture);
        assert_eq!(raw_strings.len(), sandhi_indices.len());
        for (i, (&is_pinyin, &idx)) in has_pinyin.iter().zip(sandhi_indices.iter()).enumerate() {
            if is_pinyin && idx != SANDHI_SENTINEL {
                assert_eq!(
                    raw_strings[i], tonemark_table[idx as usize],
                    "pick_table[{idx}] disagrees with convert_raw string at position {i}"
                );
            }
        }

        // Task B/C coverage: non-ToneMark styles on both the owned path
        // (`convert`, post-Task-B) and the pre-scan fusion path
        // (`convert_prescan`, Task C) must match `format_syllable_with`
        // syllable-by-syllable. Each failure points at the exact index
        // and style that diverged.
        let scan = crate::pipeline::pre_scan(fixture);
        for &style in &[PinyinStyle::Plain, PinyinStyle::ToneNumber] {
            let style_opts = PinyinOptions::with_style(style);

            // Owned path — post-Task-B blob lookup.
            let owned = conv.convert(fixture, style);
            assert_eq!(owned.len(), fixture.chars().count());
            for (i, syl) in owned.iter().enumerate() {
                let expected = format_syllable_with(&got[i], &style_opts);
                assert_eq!(
                    *syl, expected,
                    "owned convert({style:?})[{i}] blob drift: got {syl:?}, want {expected:?}"
                );
            }

            // Pre-scan fusion path — Task C blob lookup. Must agree
            // syllable-by-syllable with the owned-path output for the
            // same fixture/style.
            let prescan =
                conv.convert_prescan(fixture, &scan.chunks, &scan.codepoints, style, None);
            assert_eq!(prescan.len(), owned.len());
            for (i, (p, o)) in prescan.iter().zip(owned.iter()).enumerate() {
                assert_eq!(
                    p, o,
                    "convert_prescan({style:?})[{i}] disagrees with convert({style:?})[{i}]: \
                     prescan={p:?}, owned={o:?}"
                );
            }
        }
    }

    #[test]
    fn disambiguate_falls_back_gracefully() {
        use crate::trie::DATrie;
        let empty_phrase = DATrie::empty();
        let empty_char = DATrie::empty();
        static SYLLABLES: &[&str] = &["zhong1"];
        let conv = PinyinConverter {
            flat_table: &[0u16; 0x5200],
            phrase_trie: &empty_phrase,
            char_trie: &empty_char,
            syllables: SYLLABLES,
            syllable_refs: SYLLABLES,
            scratch: RefCell::new(Scratch::default()),
        };
        let result = disambiguate(&conv, "\u{4E2D}", 0, '\u{4E2D}');
        assert_eq!(result, "?");
    }
}
