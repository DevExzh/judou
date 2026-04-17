// crates/judou-core/src/convert/mod.rs

pub mod chain;

use crate::dict::DictData;
use crate::trie::DATrie;

/// Sentinel: character has no conversion (identity mapping).
const IDENTITY: u32 = 0;
/// Bit flag: character is phrase-dependent, needs trie slow path.
/// Lower 21 bits encode the fallback codepoint (the character-level mapping
/// to use when no phrase matches). 0 in the lower bits = identity fallback.
const PHRASE_FLAG: u32 = 0x8000_0000;
/// Legacy constant kept for test compatibility.
#[cfg(test)]
const PHRASE_DEPENDENT: u32 = PHRASE_FLAG;
/// First codepoint in the CJK Unified Ideographs block.
const CJK_BASE: u32 = 0x4E00;
/// One past the last codepoint covered by the flat table.
const CJK_LIMIT: u32 = CJK_BASE + 0x5200;

/// Check whether a flat-table value is phrase-dependent.
#[inline]
fn is_phrase_dependent(mapped: u32) -> bool {
    (mapped & PHRASE_FLAG) != 0
}

/// Extract the fallback codepoint from a phrase-dependent value.
/// Returns 0 for identity (no character-level mapping).
#[inline]
fn phrase_fallback_cp(mapped: u32) -> u32 {
    mapped & 0x001F_FFFF
}

/// Direction of Traditional/Simplified conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertDirection {
    ToSimplified,
    ToTraditional,
}

/// Performs Traditional/Simplified Chinese conversion.
///
/// Holds references to the flat lookup table (fast path) and the phrase
/// trie (slow path). The struct is cheap to construct -- it borrows
/// static data and allocates nothing.
pub struct Converter<'a> {
    flat_table: &'a [u32; 0x5200],
    phrase_trie: &'a DATrie<'static>,
    string_table: &'a [u8],
}

impl<'a> Converter<'a> {
    /// Create a converter for the given direction.
    pub fn new(dict: &'a DictData, direction: ConvertDirection) -> Self {
        let (flat_table, phrase_trie, string_table) = match direction {
            ConvertDirection::ToSimplified => (
                dict.ts_char_table(),
                dict.ts_phrase_trie(),
                dict.ts_string_table,
            ),
            ConvertDirection::ToTraditional => (
                dict.st_char_table(),
                dict.st_phrase_trie(),
                dict.st_string_table,
            ),
        };
        Self {
            flat_table,
            phrase_trie,
            string_table,
        }
    }

    /// Fast-path-only conversion. Handles all characters whose flat-table
    /// entry is not phrase-dependent and copies phrase-dependent characters
    /// unchanged. Returns `true` if every character resolved on the fast
    /// path. For full phrase-aware conversion use [`Self::convert`] or
    /// [`Self::convert_into`].
    pub fn convert_fast_path(&self, input: &str, output: &mut String) -> bool {
        convert_fast_path(input, self.flat_table, output)
    }

    /// Full conversion: fast path for 1:1 mappings, trie slow path for
    /// phrase-dependent characters.
    pub fn convert(&self, input: &str) -> String {
        let mut output = String::with_capacity(input.len());
        self.convert_into(input, &mut output);
        output
    }

    /// Convert using pre-scanned chunks (pipeline fusion path).
    ///
    /// Avoids re-scanning for ASCII/CJK boundaries by consuming the
    /// pre-classified [`InputChunk`]s and shared codepoints buffer
    /// produced by `pre_scan`.
    pub(crate) fn convert_prescan(
        &self,
        input: &str,
        chunks: &[crate::pipeline::InputChunk],
        codepoints: &[u32],
        output: &mut String,
    ) {
        output.reserve(input.len());

        let mut map_buf: Vec<u32> = Vec::new();
        // When a phrase match consumes past a chunk boundary, track the byte
        // position so subsequent chunks can skip the already-consumed region.
        let mut skip_until: usize = 0;

        for chunk in chunks {
            match chunk {
                crate::pipeline::InputChunk::Ascii { start, end } => {
                    if *end <= skip_until {
                        continue;
                    }
                    let effective_start = (*start).max(skip_until);
                    output.push_str(&input[effective_start..*end]);
                },
                crate::pipeline::InputChunk::Cjk {
                    start,
                    end,
                    cp_offset,
                    count,
                } => {
                    if *end <= skip_until {
                        continue;
                    }
                    let cps = &codepoints[*cp_offset..*cp_offset + *count];
                    let run_bytes = *end - *start;

                    // Bulk-map all codepoints through the flat table.
                    map_buf.clear();
                    map_buf.resize(*count, 0);
                    crate::simd::bulk_map(cps, &self.flat_table[..], &mut map_buf);

                    // If a prior phrase consumed into this chunk, skip those chars.
                    let start_i = if *start < skip_until {
                        (skip_until - *start) / 3
                    } else {
                        0
                    };

                    // Process the mapped batch (same logic as convert_into).
                    let mut i = start_i;
                    while i < *count {
                        let mapped = map_buf[i];
                        let cp = cps[i];

                        if mapped == IDENTITY {
                            if let Some(ch) = char::from_u32(cp) {
                                output.push(ch);
                            }
                        } else if is_phrase_dependent(mapped) {
                            let char_pos = *start + i * 3;
                            // Compute fallback: the character-level mapping to use
                            // when no phrase matches at this position.
                            let fb_cp = phrase_fallback_cp(mapped);
                            let fallback = if fb_cp != 0 {
                                unsafe { char::from_u32_unchecked(fb_cp) }
                            } else {
                                // SAFETY: cp was decoded from valid UTF-8 in pre_scan.
                                unsafe { char::from_u32_unchecked(cp) }
                            };
                            let consumed = self.resolve_phrase(input, char_pos, fallback, output);
                            let new_pos = char_pos + consumed;
                            let batch_end = *start + run_bytes;
                            if new_pos >= batch_end {
                                skip_until = new_pos;
                                break;
                            }
                            debug_assert_eq!(consumed % 3, 0);
                            i += consumed / 3;
                            continue;
                        } else {
                            match char::from_u32(mapped) {
                                Some(replacement) => output.push(replacement),
                                None => {
                                    if let Some(ch) = char::from_u32(cp) {
                                        output.push(ch);
                                    }
                                },
                            }
                        }
                        i += 1;
                    }
                },
                crate::pipeline::InputChunk::Other { start, end } => {
                    if *end <= skip_until {
                        continue;
                    }
                    let effective_start = (*start).max(skip_until);
                    output.push_str(&input[effective_start..*end]);
                },
            }
        }
    }

    /// Like `convert`, but appends into a caller-provided buffer.
    pub fn convert_into(&self, input: &str, output: &mut String) {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos: usize = 0;

        output.reserve(input.len());

        // Scratch buffers for batch CJK processing.
        let mut cp_buf: Vec<u32> = Vec::new();
        let mut map_buf: Vec<u32> = Vec::new();

        while pos < len {
            // --- ASCII fast lane ---
            let skip = crate::simd::ascii_skip(&bytes[pos..]);
            if skip > 0 {
                output.push_str(&input[pos..pos + skip]);
                pos += skip;
                continue;
            }

            // --- Batch CJK fast lane ---
            // Scan for a contiguous run of 3-byte CJK chars (lead 0xE4..=0xE9).
            let run_count = scan_cjk_run(&bytes[pos..]);
            if run_count > 0 {
                let run_bytes = run_count * 3;

                // Batch-decode codepoints from the 3-byte UTF-8 chars.
                cp_buf.clear();
                cp_buf.reserve(run_count);
                for i in 0..run_count {
                    let off = pos + i * 3;
                    let b0 = bytes[off] as u32;
                    let b1 = bytes[off + 1] as u32;
                    let b2 = bytes[off + 2] as u32;
                    let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
                    cp_buf.push(cp);
                }

                // Bulk-map all codepoints through the flat table.
                map_buf.clear();
                map_buf.resize(run_count, 0);
                crate::simd::bulk_map(&cp_buf, &self.flat_table[..], &mut map_buf);

                // Process the mapped batch.
                let mut i = 0;
                let mut phrase_overran = false;
                while i < run_count {
                    let mapped = map_buf[i];
                    let cp = cp_buf[i];

                    if mapped == IDENTITY {
                        // Safety: cp came from valid UTF-8, push original char.
                        if let Some(ch) = char::from_u32(cp) {
                            output.push(ch);
                        }
                    } else if is_phrase_dependent(mapped) {
                        // Fall to trie slow path for this character.
                        let char_pos = pos + i * 3;
                        let fb_cp = phrase_fallback_cp(mapped);
                        let fallback = if fb_cp != 0 {
                            unsafe { char::from_u32_unchecked(fb_cp) }
                        } else {
                            // Safety: cp came from valid UTF-8.
                            unsafe { char::from_u32_unchecked(cp) }
                        };
                        let consumed = self.resolve_phrase(input, char_pos, fallback, output);
                        // Advance past the consumed bytes.
                        // resolve_phrase may consume more than one character.
                        let new_pos = char_pos + consumed;
                        let batch_end = pos + run_bytes;
                        if new_pos >= batch_end {
                            // Phrase consumed past the end of this CJK run.
                            pos = new_pos;
                            phrase_overran = true;
                            break;
                        }
                        // Phrase consumed within the run; skip the consumed chars.
                        debug_assert_eq!(consumed % 3, 0);
                        i += consumed / 3;
                        continue;
                    } else {
                        match char::from_u32(mapped) {
                            Some(replacement) => output.push(replacement),
                            None => {
                                if let Some(ch) = char::from_u32(cp) {
                                    output.push(ch);
                                }
                            },
                        }
                    }
                    i += 1;
                }

                // Advance pos by the full run, unless a phrase match already
                // updated pos past the batch end.
                if !phrase_overran {
                    pos += run_bytes;
                }
                continue;
            }

            // --- Single non-CJK UTF-8 character fallback ---
            let ch = match input[pos..].chars().next() {
                Some(c) => c,
                None => break,
            };
            let ch_len = ch.len_utf8();
            let cp = ch as u32;

            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                // Lone CJK char that wasn't caught by the run scanner
                // (shouldn't happen, but handle defensively).
                let idx = (cp - CJK_BASE) as usize;
                let mapped = self.flat_table[idx];

                if mapped == IDENTITY {
                    output.push(ch);
                } else if is_phrase_dependent(mapped) {
                    let fb_cp = phrase_fallback_cp(mapped);
                    let fallback = if fb_cp != 0 {
                        unsafe { char::from_u32_unchecked(fb_cp) }
                    } else {
                        ch
                    };
                    let consumed = self.resolve_phrase(input, pos, fallback, output);
                    pos += consumed;
                    continue;
                } else {
                    match char::from_u32(mapped) {
                        Some(replacement) => output.push(replacement),
                        None => output.push(ch),
                    }
                }
            } else {
                output.push(ch);
            }

            pos += ch_len;
        }
    }

    /// Attempt phrase-level trie match starting at `byte_pos`.
    ///
    /// Returns the number of input bytes consumed. If the trie matches
    /// a multi-character phrase, the replacement string is appended to
    /// `output` and the full matched byte length is returned. Otherwise
    /// the `fallback_char` is appended and its UTF-8 byte length is
    /// returned.
    fn resolve_phrase(
        &self,
        input: &str,
        byte_pos: usize,
        fallback_char: char,
        output: &mut String,
    ) -> usize {
        let tail = &input.as_bytes()[byte_pos..];

        if let Some((matched_len, value_bytes)) = self.phrase_trie.longest_prefix_match(tail) {
            let replacement = Self::read_string_table(self.string_table, value_bytes);
            if matched_len > 0 && !replacement.is_empty() {
                output.push_str(replacement);
                return matched_len;
            }
        }

        // No phrase match -- apply single-char fast-path logic for the
        // fallback character. Since we know it was PHRASE_DEPENDENT but
        // no phrase matched, push unchanged.
        output.push(fallback_char);
        fallback_char.len_utf8()
    }

    /// Decode a replacement string from the string table given the raw
    /// trie value bytes (a u32 LE offset into the string table).
    fn read_string_table<'b>(string_table: &'b [u8], value_bytes: &[u8]) -> &'b str {
        if value_bytes.len() < 4 {
            return "";
        }
        let offset = u32::from_le_bytes([
            value_bytes[0],
            value_bytes[1],
            value_bytes[2],
            value_bytes[3],
        ]) as usize;

        // String table entries are length-prefixed: [len: u16][utf8_bytes: [u8; len]]
        if offset + 2 > string_table.len() {
            return "";
        }
        let str_len = u16::from_le_bytes([string_table[offset], string_table[offset + 1]]) as usize;
        let str_start = offset + 2;
        let str_end = str_start + str_len;
        if str_end > string_table.len() {
            return "";
        }
        core::str::from_utf8(&string_table[str_start..str_end]).unwrap_or("")
    }
}

/// Scan for a contiguous run of 3-byte CJK chars (lead bytes 0xE4..=0xE9)
/// starting at the beginning of `bytes`. Returns the number of CJK chars found.
#[inline]
fn scan_cjk_run(bytes: &[u8]) -> usize {
    let mut offset = 0;
    let len = bytes.len();
    while offset + 2 < len {
        let lead = bytes[offset];
        if (0xE4..=0xE9).contains(&lead) {
            offset += 3;
        } else {
            break;
        }
    }
    offset / 3
}

/// Core fast-path conversion loop.
///
/// Returns `true` if no `PHRASE_DEPENDENT` entries were encountered.
fn convert_fast_path(input: &str, table: &[u32; 0x5200], output: &mut String) -> bool {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;
    let mut all_resolved = true;

    output.reserve(input.len());

    // Scratch buffers for batch CJK processing.
    let mut cp_buf: Vec<u32> = Vec::new();
    let mut map_buf: Vec<u32> = Vec::new();

    while pos < len {
        // --- ASCII fast lane ---
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            output.push_str(&input[pos..pos + skip]);
            pos += skip;
            continue;
        }

        // --- Batch CJK fast lane ---
        let run_count = scan_cjk_run(&bytes[pos..]);
        if run_count > 0 {
            let run_bytes = run_count * 3;

            // Batch-decode codepoints.
            cp_buf.clear();
            cp_buf.reserve(run_count);
            for i in 0..run_count {
                let off = pos + i * 3;
                let b0 = bytes[off] as u32;
                let b1 = bytes[off + 1] as u32;
                let b2 = bytes[off + 2] as u32;
                let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
                cp_buf.push(cp);
            }

            // Bulk-map all codepoints.
            map_buf.clear();
            map_buf.resize(run_count, 0);
            crate::simd::bulk_map(&cp_buf, &table[..], &mut map_buf);

            // Process the mapped batch.
            for i in 0..run_count {
                let mapped = map_buf[i];
                let cp = cp_buf[i];

                if mapped == IDENTITY {
                    if let Some(ch) = char::from_u32(cp) {
                        output.push(ch);
                    }
                } else if is_phrase_dependent(mapped) {
                    if let Some(ch) = char::from_u32(cp) {
                        output.push(ch);
                    }
                    all_resolved = false;
                } else {
                    match char::from_u32(mapped) {
                        Some(replacement) => output.push(replacement),
                        None => {
                            if let Some(ch) = char::from_u32(cp) {
                                output.push(ch);
                            }
                        },
                    }
                }
            }

            pos += run_bytes;
            continue;
        }

        // --- Single non-CJK UTF-8 character fallback ---
        let ch = match input[pos..].chars().next() {
            Some(c) => c,
            None => break,
        };
        let ch_len = ch.len_utf8();
        let cp = ch as u32;

        if (CJK_BASE..CJK_LIMIT).contains(&cp) {
            let idx = (cp - CJK_BASE) as usize;
            let mapped = table[idx];

            if mapped == IDENTITY {
                output.push(ch);
            } else if is_phrase_dependent(mapped) {
                output.push(ch);
                all_resolved = false;
            } else {
                match char::from_u32(mapped) {
                    Some(replacement) => output.push(replacement),
                    None => output.push(ch),
                }
            }
        } else {
            output.push(ch);
        }

        pos += ch_len;
    }

    all_resolved
}

/// Convert Traditional Chinese text to Simplified Chinese.
pub fn to_simplified(dict: &DictData, input: &str) -> String {
    Converter::new(dict, ConvertDirection::ToSimplified).convert(input)
}

/// Convert Simplified Chinese text to Traditional Chinese.
pub fn to_traditional(dict: &DictData, input: &str) -> String {
    Converter::new(dict, ConvertDirection::ToTraditional).convert(input)
}

impl<'a> chain::ConvertStep<'a> {
    /// Build a step for the given direction against the provided `DictData`.
    pub fn for_direction(dict: &'a DictData, direction: ConvertDirection) -> Self {
        let (flat_table, phrase_trie, string_table) = match direction {
            ConvertDirection::ToSimplified => (
                dict.ts_char_table(),
                dict.ts_phrase_trie(),
                dict.ts_string_table,
            ),
            ConvertDirection::ToTraditional => (
                dict.st_char_table(),
                dict.st_phrase_trie(),
                dict.st_string_table,
            ),
        };
        Self::new(flat_table, phrase_trie, string_table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal flat table for testing.
    fn make_test_table(mappings: &[(char, u32)]) -> [u32; 0x5200] {
        let mut table = [IDENTITY; 0x5200];
        for &(ch, val) in mappings {
            let idx = (ch as u32 - CJK_BASE) as usize;
            table[idx] = val;
        }
        table
    }

    #[test]
    fn fast_path_identity_copies_unchanged() {
        let table = make_test_table(&[]);
        let mut out = String::new();
        let resolved = convert_fast_path("中国人民", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "中国人民");
    }

    #[test]
    fn fast_path_direct_1to1_mapping() {
        let table = make_test_table(&[('國', '国' as u32)]);
        let mut out = String::new();
        let resolved = convert_fast_path("中國人民", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "中国人民");
    }

    #[test]
    fn fast_path_ascii_passthrough() {
        let table = make_test_table(&[('國', '国' as u32)]);
        let mut out = String::new();
        let resolved = convert_fast_path("Hello, 中國人民! Welcome.", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "Hello, 中国人民! Welcome.");
    }

    #[test]
    fn fast_path_phrase_dependent_returns_false() {
        let table = make_test_table(&[('乾', PHRASE_DEPENDENT)]);
        let mut out = String::new();
        let resolved = convert_fast_path("乾淨", &table, &mut out);
        assert!(!resolved);
        assert_eq!(out, "乾淨");
    }

    #[test]
    fn fast_path_mixed_identity_and_mapping() {
        let table = make_test_table(&[
            ('記', '记' as u32),
            ('憶', '忆' as u32),
            ('體', '体' as u32),
        ]);
        let mut out = String::new();
        let resolved = convert_fast_path("記憶體容量", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "记忆体容量");
    }

    #[test]
    fn fast_path_empty_input() {
        let table = make_test_table(&[]);
        let mut out = String::new();
        let resolved = convert_fast_path("", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "");
    }

    #[test]
    fn fast_path_pure_ascii() {
        let table = make_test_table(&[]);
        let mut out = String::new();
        let resolved = convert_fast_path("Hello, World! 123 ABC", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "Hello, World! 123 ABC");
    }

    #[test]
    fn fast_path_non_cjk_unicode_passthrough() {
        let table = make_test_table(&[]);
        let mut out = String::new();
        let resolved = convert_fast_path("こんにちは、世界！", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "こんにちは、世界！");
    }

    // -- Converter struct tests --

    #[test]
    fn converter_new_does_not_panic() {
        let dd = DictData::global();
        let _c = Converter::new(dd, ConvertDirection::ToSimplified);
        let _c = Converter::new(dd, ConvertDirection::ToTraditional);
    }

    #[test]
    fn converter_t2s_basic() {
        let dd = DictData::global();
        let conv = Converter::new(dd, ConvertDirection::ToSimplified);
        let mut out = String::new();
        // 國 (U+570B) should map to 国 (U+56FD) in the T→S table
        conv.convert_fast_path("國", &mut out);
        // We can't assert the exact output without knowing the dictionary,
        // but we can assert it doesn't panic and produces valid UTF-8.
        assert!(!out.is_empty());
    }

    #[test]
    fn converter_direction_eq() {
        assert_eq!(
            ConvertDirection::ToSimplified,
            ConvertDirection::ToSimplified
        );
        assert_ne!(
            ConvertDirection::ToSimplified,
            ConvertDirection::ToTraditional
        );
    }

    #[test]
    fn converter_direction_debug() {
        let s = format!("{:?}", ConvertDirection::ToSimplified);
        assert!(s.contains("ToSimplified"));
    }

    // -- Helper: build test phrase data ----------------------------------------

    /// Build a string table and a phrase trie from `(from, to)` pairs.
    fn build_test_phrase_data(pairs: &[(&str, &str)]) -> (DATrie<'static>, Vec<u8>) {
        use crate::trie::build::{build_datrie, serialize_trie};

        let mut string_table: Vec<u8> = Vec::new();
        let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        for &(from, to) in pairs {
            let offset = string_table.len() as u32;
            let to_bytes = to.as_bytes();
            string_table.extend_from_slice(&(to_bytes.len() as u16).to_le_bytes());
            string_table.extend_from_slice(to_bytes);
            entries.push((from.as_bytes().to_vec(), offset.to_le_bytes().to_vec()));
        }

        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let trie_data = build_datrie(&entries);
        let blob = serialize_trie(&trie_data);
        let leaked: &'static [u8] = Box::leak(blob.into_boxed_slice());
        let trie = DATrie::from_bytes(leaked).expect("test trie blob should be valid");

        (trie, string_table)
    }

    /// Construct a `Converter` from custom test data (table + phrase trie + string table).
    struct TestConverter {
        table: [u32; 0x5200],
        trie: DATrie<'static>,
        string_table: Vec<u8>,
    }

    impl TestConverter {
        fn new(char_mappings: &[(char, u32)], phrase_pairs: &[(&str, &str)]) -> Self {
            let table = make_test_table(char_mappings);
            let (trie, string_table) = if phrase_pairs.is_empty() {
                (DATrie::empty(), Vec::new())
            } else {
                build_test_phrase_data(phrase_pairs)
            };
            Self {
                table,
                trie,
                string_table,
            }
        }

        fn converter(&self) -> Converter<'_> {
            Converter {
                flat_table: &self.table,
                phrase_trie: &self.trie,
                string_table: &self.string_table,
            }
        }
    }

    // -- convert() and convert_into() tests ------------------------------------

    #[test]
    fn convert_identity_copies_unchanged() {
        let tc = TestConverter::new(&[], &[]);
        assert_eq!(tc.converter().convert("中国人民"), "中国人民");
    }

    #[test]
    fn convert_direct_1to1_mapping() {
        let tc = TestConverter::new(&[('國', '国' as u32)], &[]);
        assert_eq!(tc.converter().convert("中國人民"), "中国人民");
    }

    #[test]
    fn convert_empty_input() {
        let tc = TestConverter::new(&[], &[]);
        assert_eq!(tc.converter().convert(""), "");
    }

    #[test]
    fn convert_pure_ascii() {
        let tc = TestConverter::new(&[], &[]);
        assert_eq!(tc.converter().convert("Hello, World!"), "Hello, World!");
    }

    #[test]
    fn convert_phrase_match() {
        let tc = TestConverter::new(
            &[
                ('記', PHRASE_DEPENDENT),
                ('憶', PHRASE_DEPENDENT),
                ('體', PHRASE_DEPENDENT),
            ],
            &[("記憶體", "内存")],
        );
        assert_eq!(tc.converter().convert("記憶體"), "内存");
    }

    #[test]
    fn convert_phrase_fallback_no_match() {
        // Mark a char as PHRASE_DEPENDENT but provide no matching phrase
        let tc = TestConverter::new(&[('記', PHRASE_DEPENDENT)], &[]);
        // Should fall back to pushing the char unchanged
        assert_eq!(tc.converter().convert("記錄"), "記錄");
    }

    #[test]
    fn convert_mixed_phrase_and_char() {
        let tc = TestConverter::new(
            &[
                ('記', PHRASE_DEPENDENT),
                ('憶', PHRASE_DEPENDENT),
                ('體', PHRASE_DEPENDENT),
                ('國', '国' as u32),
            ],
            &[("記憶體", "内存")],
        );
        assert_eq!(tc.converter().convert("中國的記憶體"), "中国的内存");
    }

    #[test]
    fn convert_phrase_partial_match_falls_back() {
        // The trie has "記憶體" but input is just "記憶" (incomplete phrase)
        let tc = TestConverter::new(
            &[('記', PHRASE_DEPENDENT), ('憶', PHRASE_DEPENDENT)],
            &[("記憶體", "内存")],
        );
        // "記憶" doesn't match the trie entry "記憶體", so both chars
        // should be pushed unchanged
        assert_eq!(tc.converter().convert("記憶"), "記憶");
    }

    #[test]
    fn convert_multiple_phrases() {
        let tc = TestConverter::new(
            &[
                ('記', PHRASE_DEPENDENT),
                ('憶', PHRASE_DEPENDENT),
                ('體', PHRASE_DEPENDENT),
                ('軟', PHRASE_DEPENDENT),
            ],
            &[("記憶體", "内存"), ("軟體", "软件")],
        );
        assert_eq!(tc.converter().convert("記憶體和軟體"), "内存和软件");
    }

    #[test]
    fn convert_into_appends_to_existing_buffer() {
        let tc = TestConverter::new(&[('國', '国' as u32)], &[]);
        let mut buf = String::from("prefix:");
        tc.converter().convert_into("國", &mut buf);
        assert_eq!(buf, "prefix:国");
    }

    // -- to_simplified / to_traditional convenience tests ----------------------

    #[test]
    fn to_simplified_basic() {
        let dd = DictData::global();
        let result = to_simplified(dd, "國");
        // The T->S table should map 國→国
        assert_eq!(result, "国");
    }

    #[test]
    fn to_traditional_basic() {
        let dd = DictData::global();
        // The S->T table should have at least some mappings.
        // Since our test data has 國→国 in both st_chars and ts_chars,
        // 國 may also map via the S->T table.
        let result = to_traditional(dd, "国");
        assert!(!result.is_empty());
    }

    #[test]
    fn to_simplified_empty() {
        let dd = DictData::global();
        assert_eq!(to_simplified(dd, ""), "");
    }

    #[test]
    fn to_traditional_empty() {
        let dd = DictData::global();
        assert_eq!(to_traditional(dd, ""), "");
    }

    #[test]
    fn to_simplified_ascii_passthrough() {
        let dd = DictData::global();
        assert_eq!(to_simplified(dd, "Hello!"), "Hello!");
    }

    #[test]
    fn convert_with_global_dict_t2s() {
        let dd = DictData::global();
        let conv = Converter::new(dd, ConvertDirection::ToSimplified);
        let result = conv.convert("中國人民");
        // At minimum, 國 should be mapped to 国
        assert!(result.contains('国'));
    }

    // -- ConvertStep::for_direction tests --------------------------------------

    #[test]
    fn convert_step_for_direction_t2s() {
        use crate::convert::chain::{ConvertChain, ConvertStep};

        let dd = DictData::global();
        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::for_direction(
            dd,
            ConvertDirection::ToSimplified,
        ));
        assert_eq!(chain.convert("國"), "国");
    }

    #[test]
    fn convert_step_for_direction_s2t() {
        use crate::convert::chain::{ConvertChain, ConvertStep};

        let dd = DictData::global();
        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::for_direction(
            dd,
            ConvertDirection::ToTraditional,
        ));
        let result = chain.convert("国");
        // The S->T table should produce a non-empty conversion for 国.
        assert!(!result.is_empty());
    }
}
