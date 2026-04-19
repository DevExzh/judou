//! Heteronym (polyphonic "all readings") conversion path.
//!
//! Mirrors the monophonic ToneMark hot loop in
//! [`super::PinyinConverter::convert_tonemark_borrowed`], but for every
//! polyphonic codepoint emits **all** readings — borrowed from the
//! global ToneMark syllable table when possible.
//!
//! # How it differs from Task 18's predecessor
//!
//! The pre-Task-18 implementation obtained reading strings via
//! `char_trie.all_readings_for_char(ch, &syllable_refs)` and then
//! linearly scanned `DictData::syllables()` to try to re-borrow each
//! string. Task 18 landed `DictData::heteronym_indices(cp) -> &'static
//! [u16]` which returns syllable-table indices directly — zero search,
//! zero allocation, O(log N) dispatch via a binary-searched codepoint
//! blob.
//!
//! This module uses `heteronym_indices` for every polyphonic CJK
//! codepoint in `U+4E00..U+9FA0` (the flat-table range) and falls back
//! to the old `disambiguate` / `default_reading` path only when the
//! heteronym blob has no entry for the codepoint (e.g. a char the
//! build step decided resolves via phrase/context heuristics, or a
//! CJK-Ext-A/B codepoint outside the flat table).
//!
//! Sandhi is not run in heteronym mode (each cell already carries
//! every reading), matching the pre-Task-19 behaviour.

use super::{
    CJK_BASE, CJK_LIMIT, POLYPHONIC, PinyinConverter, PinyinOptions, PinyinSyllable,
    format::format_syllable_with,
    gather::{self, Scratch},
};
use crate::dict::DictData;

/// Heteronym borrowed hot loop. Called from
/// [`PinyinConverter::convert_heteronym_tonemark_borrowed`] (a thin
/// forwarder kept in `pinyin/mod.rs` for API stability).
pub(super) fn convert_heteronym_tonemark_borrowed<'a>(
    conv: &PinyinConverter<'a>,
    input: &str,
) -> Vec<Vec<PinyinSyllable<'static>>> {
    let dict = DictData::global();
    let static_syllables: &'static [String] = dict.syllables();
    let syl_static = |idx: u16| -> &'static str {
        let i = idx as usize;
        debug_assert!(i < static_syllables.len(), "syllable idx OOB");
        static_syllables[i].as_str()
    };

    // Produce a row of borrowed syllables from a list of heteronym
    // syllable indices. Task 18's blob guarantees each `idx` points at
    // a valid `static_syllables` slot, so every element of the row can
    // be a zero-allocation borrow.
    let row_from_indices = |idx_list: &'static [u16]| -> Vec<PinyinSyllable<'static>> {
        idx_list
            .iter()
            .map(|&i| PinyinSyllable::borrowed(syl_static(i)))
            .collect()
    };

    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;
    let mut result: Vec<Vec<PinyinSyllable<'static>>> = Vec::with_capacity(input.len() / 2);

    // Per-run byte offsets within `input` for each codepoint collected
    // into the scratch buffer. Cleared & reused across runs. Lives
    // outside the loop so its allocation is amortized across the call.
    let mut run_byte_offsets: Vec<usize> = Vec::new();

    while pos < len {
        // --- ASCII fast lane ---
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            for i in 0..skip {
                let s = input[pos + i..pos + i + 1].to_owned();
                result.push(vec![PinyinSyllable::owned(s)]);
            }
            pos += skip;
            continue;
        }

        // --- Collect a non-ASCII run and SIMD-gather syllable indices
        // in one batch. The run runs from `pos` until the next ASCII byte
        // (or end of input). Polyphonic resolution and out-of-range
        // fallback remain per-position.
        let run_start = pos;
        run_byte_offsets.clear();
        {
            let mut scratch = conv.scratch.borrow_mut();
            let Scratch {
                codepoints,
                indices,
            } = &mut *scratch;
            codepoints.clear();
            let mut scan = pos;
            while scan < len {
                let b = bytes[scan];
                if b < 0x80 {
                    break;
                }
                // SAFETY: `input` is valid UTF-8, so any non-ASCII byte
                // begins a valid multi-byte sequence.
                let ch = input[scan..].chars().next().unwrap();
                run_byte_offsets.push(scan);
                codepoints.push(ch as u32);
                scan += ch.len_utf8();
            }
            gather::gather_cjk_run(codepoints, &conv.flat_table[..], indices);
        }

        let run_len = run_byte_offsets.len();
        let mut i = 0;
        while i < run_len {
            debug_assert_eq!(pos, run_byte_offsets[i]);
            let cp = {
                let scratch = conv.scratch.borrow();
                scratch.codepoints[i]
            };
            // SAFETY: cp was decoded from valid UTF-8 above.
            let ch = unsafe { char::from_u32_unchecked(cp) };
            let ch_len = ch.len_utf8();

            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                // Use the SIMD-gathered syllable index for the monophonic
                // fast path.
                let syllable_idx = {
                    let scratch = conv.scratch.borrow();
                    scratch.indices[i]
                };

                if syllable_idx == POLYPHONIC {
                    // O(log N) lookup — replaces the pre-Task-19
                    // `static_syllables.iter().find(...)` linear scan.
                    let idx_list = dict.heteronym_indices(cp);
                    if !idx_list.is_empty() {
                        result.push(row_from_indices(idx_list));
                    } else {
                        // No heteronym blob entry: char is polyphonic per
                        // the flat table but the build step decided it
                        // resolves via phrase / context heuristics. Fall
                        // through to the old scalar path.
                        let resolved = gather::disambiguate(conv, input, pos, ch);
                        // Try to borrow if it matches a stored syllable.
                        let sy = static_syllables
                            .iter()
                            .find(|t| t.as_str() == resolved.as_str())
                            .map(|t| PinyinSyllable::borrowed(t.as_str()))
                            .unwrap_or_else(|| PinyinSyllable::owned(resolved));
                        result.push(vec![sy]);
                    }
                } else {
                    result.push(vec![PinyinSyllable::borrowed(syl_static(syllable_idx))]);
                }
            } else {
                // CJK Extension A/B and special characters. The SIMD
                // gather wrote 0 here (out-of-range sentinel); fall back
                // to the scalar non-CJK-range path.
                let idx_list = dict.heteronym_indices(cp);
                if !idx_list.is_empty() {
                    result.push(row_from_indices(idx_list));
                } else if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
                    result.push(vec![PinyinSyllable::borrowed(syl_static(reading_idx))]);
                } else {
                    result.push(vec![PinyinSyllable::owned(ch.to_string())]);
                }
            }

            pos += ch_len;
            i += 1;
        }

        // Sanity: the run must have advanced `pos` past `run_start`,
        // otherwise the outer loop would spin forever.
        debug_assert!(pos > run_start || run_len == 0);
        // If the run was empty (pos was already at EOF or produced no
        // codepoints), bail to avoid an infinite loop.
        if run_len == 0 {
            break;
        }
    }

    result
}

// ---------------------------------------------------------------------------
// Owned-string heteronym path (`convert_heteronym`, `convert_heteronym_with`)
// ---------------------------------------------------------------------------

/// Owned-string heteronym hot loop (mirror of
/// [`PinyinConverter::convert_heteronym`]).
pub(super) fn convert_heteronym(conv: &PinyinConverter<'_>, input: &str) -> Vec<Vec<String>> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;
    let mut result: Vec<Vec<String>> = Vec::with_capacity(input.len() / 2);

    while pos < len {
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            for i in 0..skip {
                result.push(vec![input[pos + i..pos + i + 1].to_owned()]);
            }
            pos += skip;
            continue;
        }

        let ch = match input[pos..].chars().next() {
            Some(c) => c,
            None => break,
        };
        let ch_len = ch.len_utf8();
        let cp = ch as u32;

        if (CJK_BASE..CJK_LIMIT).contains(&cp) {
            let idx = (cp - CJK_BASE) as usize;
            let syllable_idx = conv.flat_table[idx];

            if syllable_idx == POLYPHONIC {
                if let Some(readings) = conv
                    .char_trie
                    .all_readings_for_char(ch, &conv.syllable_refs)
                {
                    result.push(readings);
                } else {
                    let resolved = gather::disambiguate(conv, input, pos, ch);
                    result.push(vec![resolved]);
                }
            } else {
                result.push(vec![gather::syllable_str(conv, syllable_idx).to_owned()]);
            }
        } else if let Some(readings) = conv
            .char_trie
            .all_readings_for_char(ch, &conv.syllable_refs)
        {
            result.push(readings);
        } else if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
            result.push(vec![gather::syllable_str(conv, reading_idx).to_owned()]);
        } else {
            result.push(vec![ch.to_string()]);
        }

        pos += ch_len;
    }

    result
}

/// Heteronym mode honouring [`PinyinOptions`] (mirror of
/// [`PinyinConverter::convert_heteronym_with`]).
pub(super) fn convert_heteronym_with(
    conv: &PinyinConverter<'_>,
    input: &str,
    opts: &PinyinOptions,
) -> Vec<Vec<String>> {
    let raw = convert_heteronym(conv, input);
    let has_pinyin: Vec<bool> = {
        let mut flags: Vec<bool> = Vec::with_capacity(raw.len());
        let mut input_chars = input.chars();
        for group in &raw {
            match input_chars.next() {
                Some(ch) => {
                    let cp = ch as u32;
                    let is_cjk = (CJK_BASE..CJK_LIMIT).contains(&cp);
                    let is_ext = (0x3400..0x4DC0).contains(&cp)
                        || (0x20000..0x30000).contains(&cp)
                        || cp == 0x3007;
                    let _ = group;
                    flags.push(is_cjk || is_ext);
                },
                None => flags.push(false),
            }
        }
        flags
    };
    raw.into_iter()
        .zip(has_pinyin)
        .map(|(group, is_pinyin)| {
            if is_pinyin {
                group
                    .iter()
                    .map(|s| format_syllable_with(s, opts))
                    .collect()
            } else {
                group
            }
        })
        .collect()
}
