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

pub mod disambig;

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

        // Rough estimate: one result entry per character.
        let mut result: Vec<String> = Vec::with_capacity(input.len() / 2);

        while pos < len {
            // --- ASCII fast lane ---
            let skip = crate::simd::ascii_skip(&bytes[pos..]);
            if skip > 0 {
                // Each ASCII byte is its own character; push individually.
                // Slice from the input &str to avoid char→String overhead.
                for i in 0..skip {
                    result.push(input[pos + i..pos + i + 1].to_owned());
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

            // --- CJK flat-table lookup ---
            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                let idx = (cp - CJK_BASE) as usize;
                let syllable_idx = self.flat_table[idx];

                if syllable_idx == POLYPHONIC {
                    // Slow path: phrase-level disambiguation. May resolve
                    // multiple characters at once when a phrase matches.
                    let (syllables, consumed) = self.disambiguate_phrase(input, pos, ch);
                    for syl in &syllables {
                        if style == PinyinStyle::ToneMark {
                            result.push(syl.clone());
                        } else {
                            result.push(format_syllable(syl, style));
                        }
                    }
                    pos += consumed;
                    continue;
                } else {
                    // Fast path: direct syllable lookup.
                    let syllable = self.syllable_str(syllable_idx);
                    if style == PinyinStyle::ToneMark {
                        result.push(syllable.to_owned());
                    } else {
                        result.push(format_syllable(syllable, style));
                    }
                }
            } else {
                // Non-CJK: pass through unchanged.
                result.push(ch.to_string());
            }

            pos += ch_len;
        }

        result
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
                result.push(vec![ch.to_string()]);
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
        let mut result: Vec<String> = Vec::with_capacity(input.len() / 2);
        let mut syl_buf: Vec<u16> = Vec::new();

        for chunk in chunks {
            match chunk {
                crate::pipeline::InputChunk::Ascii { start, end } => {
                    for i in *start..*end {
                        result.push(input[i..i + 1].to_owned());
                    }
                }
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
                        let syllable_idx = syl_buf[i];
                        if syllable_idx == POLYPHONIC {
                            // Slow path: phrase-level disambiguation.
                            let char_pos = *start + i * 3;
                            // SAFETY: cps[i] was decoded from valid UTF-8 in pre_scan,
                            // so it is a valid Unicode scalar value.
                            let ch = unsafe { char::from_u32_unchecked(cps[i]) };
                            let (syllables, consumed) =
                                self.disambiguate_phrase(input, char_pos, ch);
                            for syl in &syllables {
                                if style == PinyinStyle::ToneMark {
                                    result.push(syl.clone());
                                } else {
                                    result.push(format_syllable(syl, style));
                                }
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
                            if style == PinyinStyle::ToneMark {
                                result.push(syllable.to_owned());
                            } else {
                                result.push(format_syllable(syllable, style));
                            }
                        }
                        i += 1;
                    }
                }
                crate::pipeline::InputChunk::Other { start, end } => {
                    for ch in input[*start..*end].chars() {
                        result.push(ch.to_string());
                    }
                }
            }
        }

        result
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
// Format helpers
// ---------------------------------------------------------------------------

/// Map a tone-marked vowel to its tone number (1-4).
/// Returns `None` for vowels without tone marks (neutral tone / tone 5).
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
        'ê' => None,
        _ => None,
    }
}

/// Strip the tone diacritic from a vowel, returning the base letter.
fn strip_tone(c: char) -> char {
    match c {
        'ā' | 'á' | 'ǎ' | 'à' => 'a',
        'ē' | 'é' | 'ě' | 'è' => 'e',
        'ī' | 'í' | 'ǐ' | 'ì' => 'i',
        'ō' | 'ó' | 'ǒ' | 'ò' => 'o',
        'ū' | 'ú' | 'ǔ' | 'ù' => 'u',
        'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' | 'ü' => 'ü',
        'ê' => 'ê',
        _ => c,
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
pub fn format_syllable(syllable: &str, style: PinyinStyle) -> String {
    match style {
        PinyinStyle::ToneMark => syllable.to_owned(),

        PinyinStyle::ToneNumber => {
            let mut result = String::with_capacity(syllable.len());
            let mut detected_tone: u8 = 5;
            for c in syllable.chars() {
                if let Some(t) = tone_number(c) {
                    detected_tone = t;
                    result.push(strip_tone(c));
                } else {
                    result.push(c);
                }
            }
            result.push(char::from(b'0' + detected_tone));
            result
        }

        PinyinStyle::Plain => {
            let mut s = String::with_capacity(syllable.len());
            for c in syllable.chars() {
                s.push(strip_tone(c));
            }
            s
        }

        PinyinStyle::Initial => extract_initial(syllable).to_owned(),

        PinyinStyle::FirstLetter => syllable
            .chars()
            .next()
            .map(|c| strip_tone(c).to_string())
            .unwrap_or_default(),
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
        ];
        assert_eq!(styles.len(), 5);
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

    // ── strip_tone tests ─────────────────────────────────────────

    #[test]
    fn strip_tone_a() {
        assert_eq!(strip_tone('ā'), 'a');
        assert_eq!(strip_tone('á'), 'a');
        assert_eq!(strip_tone('ǎ'), 'a');
        assert_eq!(strip_tone('à'), 'a');
        assert_eq!(strip_tone('a'), 'a');
    }

    #[test]
    fn strip_tone_u_umlaut() {
        assert_eq!(strip_tone('ǖ'), 'ü');
        assert_eq!(strip_tone('ǘ'), 'ü');
        assert_eq!(strip_tone('ǚ'), 'ü');
        assert_eq!(strip_tone('ǜ'), 'ü');
        assert_eq!(strip_tone('ü'), 'ü');
    }

    #[test]
    fn strip_tone_ascii_unchanged() {
        assert_eq!(strip_tone('z'), 'z');
        assert_eq!(strip_tone('h'), 'h');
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
    fn format_u_umlaut_tone_number() {
        assert_eq!(format_syllable("lǜ", PinyinStyle::ToneNumber), "lü4");
    }

    #[test]
    fn format_empty_syllable() {
        assert_eq!(format_syllable("", PinyinStyle::ToneMark), "");
        assert_eq!(format_syllable("", PinyinStyle::ToneNumber), "5");
        assert_eq!(format_syllable("", PinyinStyle::Plain), "");
        assert_eq!(format_syllable("", PinyinStyle::Initial), "");
        assert_eq!(format_syllable("", PinyinStyle::FirstLetter), "");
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
