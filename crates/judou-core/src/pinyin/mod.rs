// crates/judou-core/src/pinyin/mod.rs

//! Pinyin conversion module.
//!
//! Converts CJK characters to their pinyin (romanized) readings. Two
//! code paths are used:
//!
//! 1. **Flat table fast path** (~85% of chars): a `[u16; 0x5200]` table
//!    maps `(codepoint - CJK_BASE)` to a syllable index. Non-polyphonic
//!    characters are resolved in O(1).
//!
//! 2. **Phrase trie slow path** (~15%): polyphonic characters (flat table
//!    value `0xFFFF`) are disambiguated by context using a longest-prefix
//!    match on the pinyin phrase trie.

use crate::dict::DictData;
use crate::trie::DATrie;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// First codepoint in the CJK Unified Ideographs block (U+4E00).
const CJK_BASE: u32 = 0x4E00;

/// One past the last codepoint covered by the flat table.
const CJK_LIMIT: u32 = CJK_BASE + 0x5200;

/// Sentinel value in the flat table indicating a polyphonic character.
const POLYPHONIC: u16 = 0xFFFF;

// ---------------------------------------------------------------------------
// PinyinStyle
// ---------------------------------------------------------------------------

/// The output style for pinyin syllables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PinyinStyle {
    /// Unicode tone marks on vowels (e.g., "zhong1" -> "zhōng").
    ToneMark,
    /// Tone number suffix (e.g., "zhong1").
    ToneNumber,
    /// No tone information (e.g., "zhong").
    Plain,
    /// Only the initial consonant (e.g., "zh").
    Initial,
    /// Only the first letter (e.g., "z").
    FirstLetter,
    /// Only the final (yunmu), i.e. syllable minus the initial (e.g., "ōng").
    Final,
}

// ---------------------------------------------------------------------------
// PinyinConverter
// ---------------------------------------------------------------------------

/// Converts Chinese text to pinyin readings.
///
/// Holds references to the flat lookup table (fast path) and the phrase
/// trie (slow path). The struct is cheap to construct -- it borrows
/// static data and allocates only a small `Vec<&str>` for syllable
/// references.
pub struct PinyinConverter<'a> {
    flat_table: &'a [u16; 0x5200],
    phrase_trie: &'a DATrie<'static>,
    char_trie: &'a DATrie<'static>,
    syllables: &'a [String],
    syllable_refs: Vec<&'a str>,
}

impl<'a> PinyinConverter<'a> {
    /// Create a pinyin converter from dictionary data.
    pub fn new(dict: &'a DictData) -> Self {
        let syllables = dict.syllables();
        let syllable_refs: Vec<&'a str> = syllables.iter().map(|s| s.as_str()).collect();
        Self {
            flat_table: dict.pinyin_char_table(),
            phrase_trie: dict.pinyin_phrase_trie(),
            char_trie: dict.pinyin_char_trie(),
            syllables,
            syllable_refs,
        }
    }

    /// Convert input text to pinyin, returning one syllable string per
    /// CJK character and passing through non-CJK characters unchanged.
    ///
    /// # Arguments
    ///
    /// * `input` - UTF-8 input text.
    /// * `style` - The desired pinyin output style.
    ///
    /// # Returns
    ///
    /// A `Vec<String>` with one entry per character in the input. CJK
    /// characters are mapped to their pinyin reading; non-CJK characters
    /// are passed through as-is.
    pub fn convert(&self, input: &str, style: PinyinStyle) -> Vec<String> {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos: usize = 0;

        // Collect tone-mark results first, then apply sandhi, then format.
        let mut tone_mark_result: Vec<String> = Vec::with_capacity(input.len() / 2);
        // Track the input character for each result entry (for sandhi context).
        let mut input_chars: Vec<char> = Vec::with_capacity(input.len() / 2);
        // Track which entries have pinyin readings (vs passthrough).
        let mut has_pinyin: Vec<bool> = Vec::with_capacity(input.len() / 2);

        while pos < len {
            // --- ASCII fast lane ---
            let skip = crate::simd::ascii_skip(&bytes[pos..]);
            if skip > 0 {
                for i in 0..skip {
                    tone_mark_result.push(input[pos + i..pos + i + 1].to_owned());
                    input_chars.push(bytes[pos + i] as char);
                    has_pinyin.push(false);
                }
                pos += skip;
                continue;
            }

            // --- Decode one UTF-8 character ---
            let ch = match input[pos..].chars().next() {
                Some(c) => c,
                None => break,
            };
            let ch_len = ch.len_utf8();
            let cp = ch as u32;

            // --- CJK lookup ---
            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                // First try multi-char phrase match at this position.
                // This handles phrases like 多重 where the first char
                // is monophonic but the phrase has context-dependent readings.
                let tail = &bytes[pos..];
                if let Some((matched_len, value_bytes)) =
                    self.phrase_trie.longest_prefix_match(tail)
                    && matched_len > ch_len
                {
                    let char_count = input[pos..pos + matched_len].chars().count();
                    let indices = self
                        .phrase_trie
                        .get_phrase_pinyin_indices(value_bytes, char_count);
                    if !indices.is_empty() {
                        let consumed_chars: Vec<char> =
                            input[pos..pos + matched_len].chars().collect();
                        for (i, &idx) in indices.iter().enumerate() {
                            tone_mark_result.push(self.syllable_str(idx).to_owned());
                            input_chars.push(if i < consumed_chars.len() {
                                consumed_chars[i]
                            } else {
                                ch
                            });
                            has_pinyin.push(true);
                        }
                        pos += matched_len;
                        continue;
                    }
                }

                // No multi-char phrase match — use flat table / char trie.
                let idx = (cp - CJK_BASE) as usize;
                let syllable_idx = self.flat_table[idx];

                if syllable_idx == POLYPHONIC {
                    let (syllables, consumed) = self.disambiguate_phrase(input, pos, ch);
                    // Track input chars for the consumed phrase.
                    let consumed_chars: Vec<char> = input[pos..pos + consumed].chars().collect();
                    for (i, syl) in syllables.iter().enumerate() {
                        tone_mark_result.push(syl.clone());
                        input_chars.push(if i < consumed_chars.len() {
                            consumed_chars[i]
                        } else {
                            ch
                        });
                        has_pinyin.push(true);
                    }
                    pos += consumed;
                    continue;
                } else {
                    let syllable = self.syllable_str(syllable_idx);
                    tone_mark_result.push(syllable.to_owned());
                    input_chars.push(ch);
                    has_pinyin.push(true);
                }
            } else {
                // Not in the flat table range — try char trie for CJK
                // Extension A/B and special characters like 〇 (U+3007).
                if let Some(reading_idx) = self.char_trie.default_reading(ch) {
                    tone_mark_result.push(self.syllable_str(reading_idx).to_owned());
                    input_chars.push(ch);
                    has_pinyin.push(true);
                } else {
                    tone_mark_result.push(ch.to_string());
                    input_chars.push(ch);
                    has_pinyin.push(false);
                }
            }

            pos += ch_len;
        }

        // Apply tone sandhi rules (不/一).
        apply_tone_sandhi(&mut tone_mark_result, &input_chars);

        // Format to the requested style. Only format entries with pinyin
        // readings; passthrough entries are kept as-is.
        if style == PinyinStyle::ToneMark {
            tone_mark_result
        } else {
            tone_mark_result
                .iter()
                .zip(has_pinyin.iter())
                .map(|(s, &is_pinyin)| {
                    if is_pinyin {
                        format_syllable(s, style)
                    } else {
                        s.clone()
                    }
                })
                .collect()
        }
    }

    /// Convert input text to pinyin, returning all possible readings for
    /// each polyphonic character (heteronym mode).
    ///
    /// Each element of the outer `Vec` corresponds to one character in
    /// the input. For non-polyphonic CJK characters and non-CJK
    /// characters, the inner `Vec` has exactly one element.
    pub fn convert_heteronym(&self, input: &str) -> Vec<Vec<String>> {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos: usize = 0;
        let mut result: Vec<Vec<String>> = Vec::with_capacity(input.len() / 2);

        while pos < len {
            // --- ASCII fast lane ---
            let skip = crate::simd::ascii_skip(&bytes[pos..]);
            if skip > 0 {
                // Slice from the input &str to avoid char→String overhead.
                for i in 0..skip {
                    result.push(vec![input[pos + i..pos + i + 1].to_owned()]);
                }
                pos += skip;
                continue;
            }

            // --- Decode one UTF-8 character ---
            let ch = match input[pos..].chars().next() {
                Some(c) => c,
                None => break,
            };
            let ch_len = ch.len_utf8();
            let cp = ch as u32;

            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                let idx = (cp - CJK_BASE) as usize;
                let syllable_idx = self.flat_table[idx];

                if syllable_idx == POLYPHONIC {
                    // Try to get all readings from the char trie.
                    if let Some(readings) = self
                        .char_trie
                        .all_readings_for_char(ch, &self.syllable_refs)
                    {
                        result.push(readings);
                    } else {
                        // Fallback: use phrase trie disambiguation for a
                        // single best reading.
                        let resolved = self.disambiguate(input, pos, ch);
                        result.push(vec![resolved]);
                    }
                } else {
                    let syllable = self.syllable_str(syllable_idx);
                    result.push(vec![syllable.to_owned()]);
                }
            } else {
                // Not in flat table range — try char trie for CJK
                // Extension A/B and special characters like 〇 (U+3007).
                if let Some(readings) = self
                    .char_trie
                    .all_readings_for_char(ch, &self.syllable_refs)
                {
                    result.push(readings);
                } else if let Some(reading_idx) = self.char_trie.default_reading(ch) {
                    result.push(vec![self.syllable_str(reading_idx).to_owned()]);
                } else {
                    result.push(vec![ch.to_string()]);
                }
            }

            pos += ch_len;
        }

        result
    }

    /// Convert using pre-scanned chunks (pipeline fusion path).
    ///
    /// Avoids re-scanning for ASCII/CJK boundaries by consuming the
    /// pre-classified [`InputChunk`]s and shared codepoints buffer
    /// produced by `pre_scan`. An optional `word_boundaries` slice from
    /// segmentation can be provided for future disambiguation refinement.
    pub(crate) fn convert_prescan(
        &self,
        input: &str,
        chunks: &[crate::pipeline::InputChunk],
        codepoints: &[u32],
        style: PinyinStyle,
        _word_boundaries: Option<&[core::ops::Range<usize>]>,
    ) -> Vec<String> {
        let mut tone_mark_result: Vec<String> = Vec::with_capacity(input.len() / 2);
        let mut input_chars: Vec<char> = Vec::with_capacity(input.len() / 2);
        let mut has_pinyin: Vec<bool> = Vec::with_capacity(input.len() / 2);
        let mut syl_buf: Vec<u16> = Vec::new();

        for chunk in chunks {
            match chunk {
                crate::pipeline::InputChunk::Ascii { start, end } => {
                    for i in *start..*end {
                        tone_mark_result.push(input[i..i + 1].to_owned());
                        input_chars.push(input.as_bytes()[i] as char);
                        has_pinyin.push(false);
                    }
                },
                crate::pipeline::InputChunk::Cjk {
                    start,
                    cp_offset,
                    count,
                    ..
                } => {
                    let cps = &codepoints[*cp_offset..*cp_offset + *count];

                    // Batch lookup via pinyin_gather (SIMD-accelerated).
                    syl_buf.clear();
                    syl_buf.resize(*count, 0);
                    crate::simd::pinyin_gather(cps, &self.flat_table[..], &mut syl_buf);

                    let mut i = 0;
                    while i < *count {
                        let cp = cps[i];
                        let syllable_idx = syl_buf[i];

                        // Characters outside the flat table range (e.g., CJK
                        // Extension A U+4000-U+4DFF) get syllable_idx=0 from
                        // pinyin_gather. Detect and handle via char_trie.
                        if !(CJK_BASE..CJK_LIMIT).contains(&cp) {
                            let ch = unsafe { char::from_u32_unchecked(cp) };
                            if let Some(reading_idx) = self.char_trie.default_reading(ch) {
                                tone_mark_result.push(self.syllable_str(reading_idx).to_owned());
                                input_chars.push(ch);
                                has_pinyin.push(true);
                            } else {
                                tone_mark_result.push(ch.to_string());
                                input_chars.push(ch);
                                has_pinyin.push(false);
                            }
                            i += 1;
                            continue;
                        }

                        if syllable_idx == POLYPHONIC {
                            // Slow path: phrase-level disambiguation.
                            let char_pos = *start + i * 3;
                            // SAFETY: cps[i] was decoded from valid UTF-8 in pre_scan,
                            // so it is a valid Unicode scalar value.
                            let ch = unsafe { char::from_u32_unchecked(cp) };
                            let (syllables, consumed) =
                                self.disambiguate_phrase(input, char_pos, ch);
                            let consumed_chars: Vec<char> =
                                input[char_pos..char_pos + consumed].chars().collect();
                            for (j, syl) in syllables.iter().enumerate() {
                                tone_mark_result.push(syl.clone());
                                input_chars.push(if j < consumed_chars.len() {
                                    consumed_chars[j]
                                } else {
                                    ch
                                });
                                has_pinyin.push(true);
                            }
                            debug_assert_eq!(consumed % 3, 0);
                            let advance = consumed / 3;
                            if i + advance >= *count {
                                // Phrase consumed past the end of this CJK chunk.
                                break;
                            }
                            i += advance;
                            continue;
                        } else {
                            // Fast path: direct syllable lookup.
                            let syllable = self.syllable_str(syllable_idx);
                            let ch = unsafe { char::from_u32_unchecked(cp) };
                            tone_mark_result.push(syllable.to_owned());
                            input_chars.push(ch);
                            has_pinyin.push(true);
                        }
                        i += 1;
                    }
                },
                crate::pipeline::InputChunk::Other { start, end } => {
                    for ch in input[*start..*end].chars() {
                        tone_mark_result.push(ch.to_string());
                        input_chars.push(ch);
                        has_pinyin.push(false);
                    }
                },
            }
        }

        // Apply tone sandhi rules (不/一).
        apply_tone_sandhi(&mut tone_mark_result, &input_chars);

        // Format to the requested style.
        if style == PinyinStyle::ToneMark {
            tone_mark_result
        } else {
            tone_mark_result
                .iter()
                .zip(has_pinyin.iter())
                .map(|(s, &is_pinyin)| {
                    if is_pinyin {
                        format_syllable(s, style)
                    } else {
                        s.clone()
                    }
                })
                .collect()
        }
    }

    // -- Internal helpers -----------------------------------------------------

    /// Disambiguate polyphonic characters starting at `byte_pos` using
    /// phrase-level trie matching.
    ///
    /// If a multi-character phrase matches, returns per-character syllable
    /// readings and the total bytes consumed. Otherwise falls back to
    /// single-character disambiguation.
    fn disambiguate_phrase(&self, input: &str, byte_pos: usize, ch: char) -> (Vec<String>, usize) {
        let tail = &input.as_bytes()[byte_pos..];

        if let Some((matched_len, value_bytes)) = self.phrase_trie.longest_prefix_match(tail)
            && matched_len > 0
        {
            let char_count = input[byte_pos..byte_pos + matched_len].chars().count();
            let indices = self
                .phrase_trie
                .get_phrase_pinyin_indices(value_bytes, char_count);
            if !indices.is_empty() {
                let syllables: Vec<String> = indices
                    .iter()
                    .map(|&idx| self.syllable_str(idx).to_owned())
                    .collect();
                return (syllables, matched_len);
            }
        }

        // No phrase match — single-character fallback.
        let reading = self.disambiguate(input, byte_pos, ch);
        (vec![reading], ch.len_utf8())
    }

    /// Disambiguate a polyphonic character using the phrase trie.
    ///
    /// Falls back to the char trie's `default_reading`, then to the
    /// syllable at index 0 (or "?" if the syllable table is empty).
    fn disambiguate(&self, input: &str, byte_pos: usize, ch: char) -> String {
        let tail = &input.as_bytes()[byte_pos..];

        // Try phrase-level match first.
        if let Some((_matched_len, value_bytes)) = self.phrase_trie.longest_prefix_match(tail)
            && let Some(idx) = self.phrase_trie.get_first_pinyin_index(value_bytes)
        {
            return self.syllable_str(idx).to_owned();
        }

        // Fall back to single-character default from the char trie.
        if let Some(idx) = self.char_trie.default_reading(ch) {
            return self.syllable_str(idx).to_owned();
        }

        // Last resort: return "?" as a placeholder.
        "?".to_owned()
    }

    /// Look up a syllable string by index, returning "?" if out of
    /// bounds.
    #[inline]
    fn syllable_str(&self, idx: u16) -> &str {
        let i = idx as usize;
        if i < self.syllables.len() {
            &self.syllables[i]
        } else {
            "?"
        }
    }
}

// ---------------------------------------------------------------------------
// Tone sandhi
// ---------------------------------------------------------------------------

/// Get the tone number of a tone-marked syllable (1-4, or 5 for neutral).
fn syllable_tone(syllable: &str) -> u8 {
    for c in syllable.chars() {
        if let Some(t) = tone_number(c) {
            return t;
        }
    }
    5 // neutral
}

/// Chinese counting digit characters (excluding 一 itself).
/// When 一 is followed by one of these, it is in an enumeration context
/// and tone sandhi should not apply.
fn is_counting_digit(ch: char) -> bool {
    matches!(
        ch,
        '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '零'
    )
}

/// Apply tone sandhi rules for 不 and 一 in-place.
///
/// Rules:
/// - 不 before a 4th-tone syllable: bù → bú
/// - 不 in A不A pattern: bù → bu (neutral)
/// - 一 before a 4th-tone syllable: yī → yí
/// - 一 before a 1st/2nd/3rd-tone syllable: yī → yì
/// - 一 in A一A pattern: yī → yi (neutral)
fn apply_tone_sandhi(result: &mut [String], input_chars: &[char]) {
    let n = result.len();
    if n < 2 {
        return;
    }

    for i in 0..n {
        let ch = input_chars[i];

        if ch == '不' {
            // Check for A不A pattern (same char before and after).
            if i > 0 && i + 1 < n && input_chars[i - 1] == input_chars[i + 1] {
                result[i] = "bu".to_owned();
                continue;
            }
            // Before a 4th-tone syllable: bù → bú.
            if i + 1 < n && syllable_tone(&result[i + 1]) == 4 {
                result[i] = "bú".to_owned();
            }
        } else if ch == '一' {
            // Skip sandhi when 一 is in a counting/enumeration context
            // (e.g., 一二三四五).
            if i + 1 < n && is_counting_digit(input_chars[i + 1]) {
                continue;
            }
            // Check for A一A pattern.
            if i > 0 && i + 1 < n && input_chars[i - 1] == input_chars[i + 1] {
                result[i] = "yi".to_owned();
                continue;
            }
            // Before a 4th-tone syllable: yī → yí.
            if i + 1 < n && syllable_tone(&result[i + 1]) == 4 {
                result[i] = "yí".to_owned();
            }
            // Before a 1st/2nd/3rd-tone syllable: yī → yì.
            else if i + 1 < n {
                let next_tone = syllable_tone(&result[i + 1]);
                if (1..=3).contains(&next_tone) {
                    result[i] = "yì".to_owned();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Format helpers
// ---------------------------------------------------------------------------

/// Map a tone-marked letter to its tone number (1-4).
/// Returns `None` for letters without tone marks (neutral tone / tone 5).
/// Handles both precomposed diacritics and combining diacritical marks.
fn tone_number(c: char) -> Option<u8> {
    match c {
        'ā' => Some(1),
        'á' => Some(2),
        'ǎ' => Some(3),
        'à' => Some(4),
        'ē' => Some(1),
        'é' => Some(2),
        'ě' => Some(3),
        'è' => Some(4),
        'ī' => Some(1),
        'í' => Some(2),
        'ǐ' => Some(3),
        'ì' => Some(4),
        'ō' => Some(1),
        'ó' => Some(2),
        'ǒ' => Some(3),
        'ò' => Some(4),
        'ū' => Some(1),
        'ú' => Some(2),
        'ǔ' => Some(3),
        'ù' => Some(4),
        'ǖ' => Some(1),
        'ǘ' => Some(2),
        'ǚ' => Some(3),
        'ǜ' => Some(4),
        // Consonant tone marks (e.g., 嗯 → ń, ňg)
        'ń' | 'ḿ' => Some(2),
        'ň' => Some(3),
        'ǹ' => Some(4),
        // Combining diacritical marks (for sequences like ê̄, m̀, m̄)
        '\u{0304}' => Some(1), // combining macron
        '\u{0301}' => Some(2), // combining acute accent
        '\u{030C}' => Some(3), // combining caron
        '\u{0300}' => Some(4), // combining grave accent
        'ê' => None,
        _ => None,
    }
}

/// Strip the tone diacritic from a letter, returning the base letter.
/// For combining diacritical marks (U+0300-U+030C), returns `None` to
/// indicate the character should be dropped entirely.
fn strip_tone(c: char) -> Option<char> {
    match c {
        'ā' | 'á' | 'ǎ' | 'à' => Some('a'),
        'ē' | 'é' | 'ě' | 'è' => Some('e'),
        'ī' | 'í' | 'ǐ' | 'ì' => Some('i'),
        'ō' | 'ó' | 'ǒ' | 'ò' => Some('o'),
        'ū' | 'ú' | 'ǔ' | 'ù' => Some('u'),
        'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' | 'ü' => Some('ü'),
        'ń' | 'ň' | 'ǹ' => Some('n'),
        'ḿ' => Some('m'),
        'ê' => Some('ê'),
        // Combining diacritical marks: drop entirely
        '\u{0300}' | '\u{0301}' | '\u{0304}' | '\u{030C}' => None,
        _ => Some(c),
    }
}

/// Known initial consonants, ordered longest-first so "zh", "ch", "sh"
/// are matched before "z", "c", "s".
const INITIALS: &[&str] = &[
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r",
    "z", "c", "s", "y", "w",
];

/// Extract the initial consonant(s) from a ToneMark syllable.
fn extract_initial(syllable: &str) -> &str {
    for initial in INITIALS {
        if syllable.starts_with(initial) {
            return initial;
        }
    }
    ""
}

/// Format a syllable string according to the given `PinyinStyle`.
///
/// The input `syllable` is expected to be in tone-mark form (e.g., "zhōng").
/// Handles both precomposed diacritics and combining diacritical marks.
pub fn format_syllable(syllable: &str, style: PinyinStyle) -> String {
    match style {
        PinyinStyle::ToneMark => syllable.to_owned(),

        PinyinStyle::ToneNumber => {
            let mut result = String::with_capacity(syllable.len());
            let mut detected_tone: u8 = 5;
            for c in syllable.chars() {
                if let Some(t) = tone_number(c) {
                    detected_tone = t;
                    if let Some(base) = strip_tone(c) {
                        // In ToneNumber style, ü is conventionally written as v.
                        if base == 'ü' {
                            result.push('v');
                        } else {
                            result.push(base);
                        }
                    }
                    // Combining marks: strip_tone returns None, so skip them.
                } else if c == 'ü' {
                    result.push('v');
                } else {
                    result.push(c);
                }
            }
            result.push(char::from(b'0' + detected_tone));
            result
        },

        PinyinStyle::Plain => {
            let mut s = String::with_capacity(syllable.len());
            for c in syllable.chars() {
                if let Some(base) = strip_tone(c) {
                    s.push(base);
                }
                // Combining marks: strip_tone returns None, so skip them.
            }
            s
        },

        PinyinStyle::Initial => extract_initial(syllable).to_owned(),

        PinyinStyle::FirstLetter => syllable
            .chars()
            .next()
            .and_then(|c| strip_tone(c).map(|base| base.to_string()))
            .unwrap_or_default(),

        PinyinStyle::Final => {
            let initial = extract_initial(syllable);
            syllable[initial.len()..].to_owned()
        },
    }
}

// ---------------------------------------------------------------------------
// Convenience functions
// ---------------------------------------------------------------------------

/// Convert Chinese text to pinyin with tone marks.
///
/// This is a convenience wrapper around `PinyinConverter`.
pub fn to_pinyin(dict: &DictData, input: &str) -> Vec<String> {
    PinyinConverter::new(dict).convert(input, PinyinStyle::ToneMark)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- PinyinStyle tests ----------------------------------------------------

    #[test]
    fn pinyin_style_enum_construction() {
        let styles = [
            PinyinStyle::ToneMark,
            PinyinStyle::ToneNumber,
            PinyinStyle::Plain,
            PinyinStyle::Initial,
            PinyinStyle::FirstLetter,
            PinyinStyle::Final,
        ];
        assert_eq!(styles.len(), 6);
    }

    #[test]
    fn pinyin_style_debug() {
        let s = format!("{:?}", PinyinStyle::ToneMark);
        assert!(s.contains("ToneMark"));
    }

    #[test]
    fn pinyin_style_eq() {
        assert_eq!(PinyinStyle::ToneMark, PinyinStyle::ToneMark);
        assert_ne!(PinyinStyle::ToneMark, PinyinStyle::Plain);
    }

    #[test]
    fn pinyin_style_clone() {
        let a = PinyinStyle::ToneMark;
        let b = a;
        assert_eq!(a, b);
    }

    #[test]
    fn pinyin_style_hash() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(PinyinStyle::ToneMark);
        set.insert(PinyinStyle::Plain);
        assert_eq!(set.len(), 2);
        assert!(set.contains(&PinyinStyle::ToneMark));
    }

    // -- Constants tests ------------------------------------------------------

    #[test]
    fn cjk_constants_are_correct() {
        assert_eq!(CJK_BASE, 0x4E00);
        assert_eq!(CJK_LIMIT, 0x4E00 + 0x5200);
        assert_eq!(POLYPHONIC, 0xFFFF);
    }

    // -- format_syllable tests ------------------------------------------------

    #[test]
    fn format_syllable_tone_mark_passthrough() {
        assert_eq!(format_syllable("zhong1", PinyinStyle::ToneMark), "zhong1");
        assert_eq!(format_syllable("", PinyinStyle::ToneMark), "");
    }

    // -- Char byte offset tests -----------------------------------------------

    #[test]
    fn char_byte_offsets_ascii() {
        let s = "Hello";
        let offsets: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        assert_eq!(offsets, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn char_byte_offsets_cjk() {
        let s = "\u{4E2D}\u{56FD}"; // 中国
        let offsets: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        // Each CJK char is 3 bytes in UTF-8.
        assert_eq!(offsets, vec![0, 3]);
    }

    #[test]
    fn char_byte_offsets_mixed() {
        let s = "A\u{4E2D}B"; // "A中B"
        let offsets: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        // 'A' at 0 (1 byte), '中' at 1 (3 bytes), 'B' at 4 (1 byte).
        assert_eq!(offsets, vec![0, 1, 4]);
    }

    // -- Non-CJK passthrough tests -------------------------------------------

    #[test]
    fn non_cjk_passthrough_ascii() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert("Hello", PinyinStyle::ToneMark);
        assert_eq!(result, vec!["H", "e", "l", "l", "o"]);
    }

    #[test]
    fn non_cjk_passthrough_empty() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert("", PinyinStyle::ToneMark);
        assert!(result.is_empty());
    }

    #[test]
    fn non_cjk_passthrough_punctuation() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert("!", PinyinStyle::ToneMark);
        assert_eq!(result, vec!["!"]);
    }

    #[test]
    fn non_cjk_passthrough_japanese() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        // Hiragana is outside CJK range, should pass through.
        let result = conv.convert("\u{3053}\u{3093}", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], "\u{3053}");
        assert_eq!(result[1], "\u{3093}");
    }

    // -- Converter creation tests ---------------------------------------------

    #[test]
    fn converter_new_does_not_panic() {
        let dd = DictData::global();
        let _conv = PinyinConverter::new(dd);
    }

    #[test]
    fn converter_syllable_refs_match_syllables() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        assert_eq!(conv.syllable_refs.len(), conv.syllables.len());
        for (owned, borrowed) in conv.syllables.iter().zip(conv.syllable_refs.iter()) {
            assert_eq!(owned.as_str(), *borrowed);
        }
    }

    // -- Basic pinyin lookup tests (with global dict) -------------------------

    #[test]
    fn basic_pinyin_lookup_known_char() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        // '中' (U+4E2D) should produce a non-empty pinyin reading.
        let result = conv.convert("\u{4E2D}", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 1, "expected 1 result for single CJK char");
        assert!(
            !result[0].is_empty() && result[0] != "?",
            "pinyin for '中' should not be empty or '?', got: {:?}",
            result[0]
        );
    }

    #[test]
    fn basic_pinyin_lookup_multiple_chars() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        // "中国" should produce 2 pinyin readings.
        let result = conv.convert("\u{4E2D}\u{56FD}", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 2);
        for (i, r) in result.iter().enumerate() {
            assert!(
                !r.is_empty() && r != "?",
                "pinyin for char {} should not be empty or '?', got: {:?}",
                i,
                r
            );
        }
    }

    #[test]
    fn pinyin_mixed_cjk_and_ascii() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert("A\u{4E2D}B", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], "A");
        assert_eq!(result[2], "B");
        // Middle element should be the pinyin for '中'.
        assert!(!result[1].is_empty() && result[1] != "?");
    }

    // -- convert_heteronym tests ----------------------------------------------

    #[test]
    fn convert_heteronym_non_cjk() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert_heteronym("AB");
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], vec!["A"]);
        assert_eq!(result[1], vec!["B"]);
    }

    #[test]
    fn convert_heteronym_known_char() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert_heteronym("\u{4E2D}");
        assert_eq!(result.len(), 1);
        assert!(!result[0].is_empty());
        // Each inner vec should have at least one reading.
        for reading in &result[0] {
            assert!(!reading.is_empty());
        }
    }

    #[test]
    fn convert_heteronym_empty() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert_heteronym("");
        assert!(result.is_empty());
    }

    // -- to_pinyin convenience function tests ---------------------------------

    #[test]
    fn to_pinyin_convenience_function() {
        let dd = DictData::global();
        let result = to_pinyin(dd, "\u{4E2D}");
        assert_eq!(result.len(), 1);
        assert!(!result[0].is_empty() && result[0] != "?");
    }

    // -- disambiguate helper tests (unit-level) -------------------------------

    #[test]
    fn disambiguate_falls_back_gracefully() {
        // With empty tries, disambiguate should return "?" for any char.
        let empty_phrase = DATrie::empty();
        let empty_char = DATrie::empty();
        let syllables: Vec<String> = vec!["zhong1".to_string()];
        let syllable_refs: Vec<&str> = syllables.iter().map(|s| s.as_str()).collect();
        let conv = PinyinConverter {
            flat_table: &[0u16; 0x5200],
            phrase_trie: &empty_phrase,
            char_trie: &empty_char,
            syllables: &syllables,
            syllable_refs,
        };
        let result = conv.disambiguate("\u{4E2D}", 0, '\u{4E2D}');
        assert_eq!(result, "?");
    }

    // ── tone_number tests ────────────────────────────────────────

    #[test]
    fn tone_number_a_variants() {
        assert_eq!(tone_number('ā'), Some(1));
        assert_eq!(tone_number('á'), Some(2));
        assert_eq!(tone_number('ǎ'), Some(3));
        assert_eq!(tone_number('à'), Some(4));
        assert_eq!(tone_number('a'), None);
    }

    #[test]
    fn tone_number_u_umlaut_variants() {
        assert_eq!(tone_number('ǖ'), Some(1));
        assert_eq!(tone_number('ǘ'), Some(2));
        assert_eq!(tone_number('ǚ'), Some(3));
        assert_eq!(tone_number('ǜ'), Some(4));
    }

    #[test]
    fn tone_number_non_toned_returns_none() {
        assert_eq!(tone_number('z'), None);
        assert_eq!(tone_number('n'), None);
        assert_eq!(tone_number('ê'), None);
    }

    #[test]
    fn tone_number_combining_marks() {
        assert_eq!(tone_number('\u{0304}'), Some(1)); // combining macron
        assert_eq!(tone_number('\u{0301}'), Some(2)); // combining acute
        assert_eq!(tone_number('\u{030C}'), Some(3)); // combining caron
        assert_eq!(tone_number('\u{0300}'), Some(4)); // combining grave
    }

    // ── strip_tone tests ─────────────────────────────────────────

    #[test]
    fn strip_tone_a() {
        assert_eq!(strip_tone('ā'), Some('a'));
        assert_eq!(strip_tone('á'), Some('a'));
        assert_eq!(strip_tone('ǎ'), Some('a'));
        assert_eq!(strip_tone('à'), Some('a'));
        assert_eq!(strip_tone('a'), Some('a'));
    }

    #[test]
    fn strip_tone_u_umlaut() {
        assert_eq!(strip_tone('ǖ'), Some('ü'));
        assert_eq!(strip_tone('ǘ'), Some('ü'));
        assert_eq!(strip_tone('ǚ'), Some('ü'));
        assert_eq!(strip_tone('ǜ'), Some('ü'));
        assert_eq!(strip_tone('ü'), Some('ü'));
    }

    #[test]
    fn strip_tone_ascii_unchanged() {
        assert_eq!(strip_tone('z'), Some('z'));
        assert_eq!(strip_tone('h'), Some('h'));
    }

    #[test]
    fn strip_tone_combining_marks() {
        assert_eq!(strip_tone('\u{0300}'), None); // combining grave
        assert_eq!(strip_tone('\u{0301}'), None); // combining acute
        assert_eq!(strip_tone('\u{0304}'), None); // combining macron
        assert_eq!(strip_tone('\u{030C}'), None); // combining caron
    }

    // ── format_syllable tests ────────────────────────────────────

    #[test]
    fn format_tone_number() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::ToneNumber), "zhong1");
        assert_eq!(format_syllable("guó", PinyinStyle::ToneNumber), "guo2");
        assert_eq!(format_syllable("hǎo", PinyinStyle::ToneNumber), "hao3");
        assert_eq!(format_syllable("mà", PinyinStyle::ToneNumber), "ma4");
    }

    #[test]
    fn format_tone_number_neutral() {
        assert_eq!(format_syllable("ma", PinyinStyle::ToneNumber), "ma5");
        assert_eq!(format_syllable("de", PinyinStyle::ToneNumber), "de5");
    }

    #[test]
    fn format_plain() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::Plain), "zhong");
        assert_eq!(format_syllable("guó", PinyinStyle::Plain), "guo");
        assert_eq!(format_syllable("lǜ", PinyinStyle::Plain), "lü");
    }

    #[test]
    fn format_initial() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::Initial), "zh");
        assert_eq!(format_syllable("shì", PinyinStyle::Initial), "sh");
        assert_eq!(format_syllable("chī", PinyinStyle::Initial), "ch");
        assert_eq!(format_syllable("bā", PinyinStyle::Initial), "b");
        assert_eq!(format_syllable("rén", PinyinStyle::Initial), "r");
    }

    #[test]
    fn format_initial_vowel_syllable() {
        assert_eq!(format_syllable("ān", PinyinStyle::Initial), "");
        assert_eq!(format_syllable("ér", PinyinStyle::Initial), "");
    }

    #[test]
    fn format_first_letter() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::FirstLetter), "z");
        assert_eq!(format_syllable("guó", PinyinStyle::FirstLetter), "g");
        assert_eq!(format_syllable("rén", PinyinStyle::FirstLetter), "r");
    }

    #[test]
    fn format_first_letter_vowel_tone_marked() {
        // Regression: vowel-initial syllables with tone marks must strip
        // the diacritic, not return a raw UTF-8 lead byte.
        assert_eq!(format_syllable("ān", PinyinStyle::FirstLetter), "a");
        assert_eq!(format_syllable("ér", PinyinStyle::FirstLetter), "e");
        assert_eq!(format_syllable("ǐ", PinyinStyle::FirstLetter), "i");
        assert_eq!(format_syllable("ōu", PinyinStyle::FirstLetter), "o");
    }

    #[test]
    fn format_final_consonant_initial() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::Final), "ōng");
        assert_eq!(format_syllable("shì", PinyinStyle::Final), "ì");
        assert_eq!(format_syllable("chī", PinyinStyle::Final), "ī");
        assert_eq!(format_syllable("bā", PinyinStyle::Final), "ā");
        assert_eq!(format_syllable("rén", PinyinStyle::Final), "én");
        assert_eq!(format_syllable("guó", PinyinStyle::Final), "uó");
    }

    #[test]
    fn format_final_vowel_initial() {
        // Vowel-initial syllables: initial is empty, so Final == full syllable.
        assert_eq!(format_syllable("ān", PinyinStyle::Final), "ān");
        assert_eq!(format_syllable("ér", PinyinStyle::Final), "ér");
    }

    #[test]
    fn format_u_umlaut_tone_number() {
        // In ToneNumber style, ü is conventionally written as v.
        assert_eq!(format_syllable("lǜ", PinyinStyle::ToneNumber), "lv4");
        assert_eq!(format_syllable("nǚ", PinyinStyle::ToneNumber), "nv3");
    }

    #[test]
    fn format_combining_marks_tone_number() {
        // ê̄ = ê + U+0304 (combining macron) → tone 1
        assert_eq!(format_syllable("ê\u{0304}", PinyinStyle::ToneNumber), "ê1");
        // m̀ = m + U+0300 (combining grave) → tone 4
        assert_eq!(format_syllable("m\u{0300}", PinyinStyle::ToneNumber), "m4");
        // m̄ = m + U+0304 (combining macron) → tone 1
        assert_eq!(format_syllable("m\u{0304}", PinyinStyle::ToneNumber), "m1");
    }

    #[test]
    fn format_combining_marks_plain() {
        // Combining marks should be stripped entirely in Plain style.
        assert_eq!(format_syllable("ê\u{0304}", PinyinStyle::Plain), "ê");
        assert_eq!(format_syllable("m\u{0300}", PinyinStyle::Plain), "m");
    }

    #[test]
    fn format_empty_syllable() {
        assert_eq!(format_syllable("", PinyinStyle::ToneMark), "");
        assert_eq!(format_syllable("", PinyinStyle::ToneNumber), "5");
        assert_eq!(format_syllable("", PinyinStyle::Plain), "");
        assert_eq!(format_syllable("", PinyinStyle::Initial), "");
        assert_eq!(format_syllable("", PinyinStyle::FirstLetter), "");
        assert_eq!(format_syllable("", PinyinStyle::Final), "");
    }

    // ── extract_initial tests ────────────────────────────────────

    #[test]
    fn extract_initial_two_letter() {
        assert_eq!(extract_initial("zhōng"), "zh");
        assert_eq!(extract_initial("chī"), "ch");
        assert_eq!(extract_initial("shì"), "sh");
    }

    #[test]
    fn extract_initial_single_letter() {
        assert_eq!(extract_initial("bā"), "b");
        assert_eq!(extract_initial("guó"), "g");
        assert_eq!(extract_initial("rén"), "r");
        assert_eq!(extract_initial("yī"), "y");
        assert_eq!(extract_initial("wǒ"), "w");
    }

    #[test]
    fn extract_initial_no_initial() {
        assert_eq!(extract_initial("ān"), "");
        assert_eq!(extract_initial("ér"), "");
    }
}
