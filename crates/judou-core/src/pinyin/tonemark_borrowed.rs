//! Dedicated hot-loop module for `ToneMark` style on the borrowed
//! (`PinyinSyllable<'static>`) return path.
//!
//! This function is the one exercised by `Judou::pinyin(..., ToneMark)`
//! (via `pinyin_ref` → `convert_ref` → `convert_ref_with` → here) and by
//! `Judou::pinyin_ref(..., ToneMark)` directly. Extracted from
//! `pinyin/gather.rs` during Task G of the v0.3.0 perf rework so the
//! compiler inlines the hot loop in isolation instead of fighting for
//! inlining budget against the sibling hot loops `convert_raw`
//! and `convert_prescan`, both of which are independently large and
//! were observed to displace this function's inlining decisions after
//! Task E's return-type flip.

use crate::dict::DictData;

use super::gather::{Scratch, disambiguate_phrase_indexed, gather_cjk_run};
use super::{
    CJK_BASE, CJK_LIMIT, POLYPHONIC, PinyinConverter, PinyinSyllable, SANDHI_SENTINEL, sandhi,
};

/// All ASCII byte values 0..=127 stored contiguously so we can hand out
/// 1-byte `&'static str` slices pointing into this array. This is the
/// backing storage for [`ASCII_SYLLABLES`] and lets the borrowed
/// ToneMark hot loop emit `PinyinSyllable::borrowed(...)` for ASCII
/// input without ever calling `String::to_owned()`.
static ASCII_BYTES: [u8; 128] = {
    let mut a = [0u8; 128];
    let mut i = 0;
    while i < 128 {
        a[i] = i as u8;
        i += 1;
    }
    a
};

/// One `&'static str` per ASCII byte, each a 1-byte slice into
/// [`ASCII_BYTES`]. Initialised on first use. All 128 entries are
/// always-valid UTF-8 because bytes < 0x80 are single-byte UTF-8 by
/// definition.
static ASCII_SYLLABLES: std::sync::OnceLock<[&'static str; 128]> = std::sync::OnceLock::new();

#[inline]
fn ascii_syllables() -> &'static [&'static str; 128] {
    ASCII_SYLLABLES.get_or_init(|| {
        let mut out: [&'static str; 128] = [""; 128];
        let base: *const u8 = ASCII_BYTES.as_ptr();
        let mut i = 0usize;
        while i < 128 {
            // SAFETY: `ASCII_BYTES` is a `'static` array of length 128
            // and `i < 128`, so `base.add(i)` is in-bounds. Each single
            // byte with value `i < 128` is a valid 1-byte UTF-8
            // sequence, so the resulting `&str` is well-formed. The
            // backing storage has `'static` lifetime.
            out[i] = unsafe {
                let slice = core::slice::from_raw_parts(base.add(i), 1);
                core::str::from_utf8_unchecked(slice)
            };
            i += 1;
        }
        out
    })
}

/// ToneMark borrowed hot loop. Mirrors `convert_raw` but emits
/// [`PinyinSyllable<'static>`] borrowing from `DictData::global()` when
/// possible.
pub(crate) fn convert_tonemark_borrowed(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<PinyinSyllable<'static>> {
    let static_syllables: &'static [&'static str] = DictData::global().syllables();
    let syl_static = |idx: u16| -> &'static str {
        let i = idx as usize;
        debug_assert!(i < static_syllables.len(), "syllable idx OOB");
        static_syllables[i]
    };

    // Phrase-starter bitmap: bit `(cp - CJK_BASE)` is set iff the pinyin
    // phrase trie contains a multi-char phrase starting at `cp`. This is
    // an exact mirror of the trie's root children (see dict/mod.rs §4.2
    // `pinyin_phrase_starter_bitset`, Invariant 4 of spec §6.3), so
    // skipping `longest_prefix_match` when the bit is 0 is sound — the
    // call could never have matched a multi-char phrase anyway. Used
    // identically by the Plain/AVX2 and AVX-512 fast paths.
    let phrase_starter_bits: &'static [u64; 328] =
        DictData::global().pinyin_phrase_starter_bitset();

    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;

    let mut result: Vec<PinyinSyllable<'static>> = Vec::with_capacity(input.len() / 2);

    // Hold a single mutable borrow of the scratch cell for the whole
    // call and split it via destructuring. `disambiguate_phrase_indexed`
    // does not touch `conv.scratch`, so no nested borrows are required.
    let mut scratch_guard = conv.scratch.borrow_mut();
    let Scratch {
        codepoints,
        indices,
        input_chars,
        natural_idx,
        run_byte_offsets,
        sandhi_indices,
        sandhi_prev,
        consumed_chars,
    } = &mut *scratch_guard;

    input_chars.clear();
    natural_idx.clear();
    run_byte_offsets.clear();

    while pos < len {
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            // ASCII fastlane: emit a `PinyinSyllable::borrowed` pointing
            // at a precomputed 1-byte `&'static str` for each ASCII byte
            // instead of calling `String::to_owned()` once per byte.
            // Pure-ASCII inputs previously paid one heap allocation per
            // character; this loop now allocates nothing.
            let ascii_tbl = ascii_syllables();
            for i in 0..skip {
                let b = bytes[pos + i];
                debug_assert!(b < 0x80, "ascii_skip returned non-ASCII byte");
                result.push(PinyinSyllable::borrowed(ascii_tbl[b as usize]));
                input_chars.push(b as char);
                natural_idx.push(None);
            }
            pos += skip;
            continue;
        }

        let run_start = pos;
        run_byte_offsets.clear();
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

        let run_len = run_byte_offsets.len();
        let mut i = 0;
        while i < run_len {
            debug_assert_eq!(pos, run_byte_offsets[i]);
            let cp = codepoints[i];
            let ch = unsafe { char::from_u32_unchecked(cp) };
            let ch_len = ch.len_utf8();

            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                // Gate the phrase-trie probe on the phrase-starter
                // bitmap. ~95% of CJK chars are not phrase starters;
                // this skips a full double-array-trie walk for them.
                let bit = (cp - CJK_BASE) as usize;
                let is_starter =
                    (phrase_starter_bits[bit >> 6] >> (bit & 63)) & 1 != 0;
                if is_starter {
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
                        let phrase_indices = conv
                            .phrase_trie
                            .get_phrase_pinyin_indices(value_bytes, char_count);
                        if !phrase_indices.is_empty() {
                            consumed_chars.clear();
                            consumed_chars.extend(input[pos..pos + matched_len].chars());
                            for (k, &idx) in phrase_indices.iter().enumerate() {
                                let s_static = syl_static(idx);
                                result.push(PinyinSyllable::borrowed(s_static));
                                input_chars.push(if k < consumed_chars.len() {
                                    consumed_chars[k]
                                } else {
                                    ch
                                });
                                natural_idx.push(Some(idx));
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
                }

                let syllable_idx = indices[i];

                if syllable_idx == POLYPHONIC {
                    // Use the index-returning disambiguation path so we
                    // avoid a per-polyphone linear scan over ~1600
                    // static syllables with string compare
                    // (previously ~23% of total runtime on this bench,
                    // inside `__memcmp_evex_movbe`). The indexed path
                    // returns dict indices directly, letting us borrow
                    // from the blob with a single O(1) lookup.
                    let (idx_vec, consumed) = disambiguate_phrase_indexed(conv, input, pos, ch);
                    consumed_chars.clear();
                    consumed_chars.extend(input[pos..pos + consumed].chars());
                    for (k, &idx) in idx_vec.iter().enumerate() {
                        let (borrowed_view, idx_opt): (PinyinSyllable<'static>, Option<u16>) =
                            if idx == SANDHI_SENTINEL {
                                (PinyinSyllable::borrowed("?"), None)
                            } else {
                                (PinyinSyllable::borrowed(syl_static(idx)), Some(idx))
                            };
                        result.push(borrowed_view);
                        input_chars.push(if k < consumed_chars.len() {
                            consumed_chars[k]
                        } else {
                            ch
                        });
                        natural_idx.push(idx_opt);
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
                    let s_static = syl_static(syllable_idx);
                    result.push(PinyinSyllable::borrowed(s_static));
                    input_chars.push(ch);
                    natural_idx.push(Some(syllable_idx));
                }
            } else {
                if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
                    let s_static = syl_static(reading_idx);
                    result.push(PinyinSyllable::borrowed(s_static));
                    input_chars.push(ch);
                    natural_idx.push(Some(reading_idx));
                } else {
                    let s = ch.to_string();
                    result.push(PinyinSyllable::owned(s));
                    input_chars.push(ch);
                    natural_idx.push(None);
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

    debug_assert_eq!(result.len(), natural_idx.len());

    sandhi_indices.clear();
    sandhi_indices.extend(natural_idx.iter().map(|o| o.unwrap_or(SANDHI_SENTINEL)));
    sandhi_prev.clear();
    sandhi_prev.extend_from_slice(sandhi_indices);
    sandhi::apply_tone_sandhi(
        input_chars,
        sandhi_indices,
        DictData::global().syllable_tones(),
    );
    for i in 0..result.len() {
        if sandhi_indices[i] != sandhi_prev[i] {
            let s_static = syl_static(sandhi_indices[i]);
            result[i] = PinyinSyllable::borrowed(s_static);
        }
    }
    sandhi::apply_neutral_sandhi_syllables(input_chars, &mut result);
    debug_assert_eq!(result.len(), natural_idx.len());

    result
}
