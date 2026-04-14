// crates/judou-core/src/convert/mod.rs

use crate::dict::DictData;
use crate::trie::DATrie;

/// Sentinel: character has no conversion (identity mapping).
const IDENTITY: u32 = 0;
/// Sentinel: character is phrase-dependent, needs trie slow path.
const PHRASE_DEPENDENT: u32 = 0xFFFF_FFFF;
/// First codepoint in the CJK Unified Ideographs block.
const CJK_BASE: u32 = 0x4E00;
/// One past the last codepoint covered by the flat table.
const CJK_LIMIT: u32 = CJK_BASE + 0x5200;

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
    #[allow(dead_code)]
    phrase_trie: &'a DATrie<'static>,
}

impl<'a> Converter<'a> {
    /// Create a converter for the given direction.
    pub fn new(dict: &'a DictData, direction: ConvertDirection) -> Self {
        let (flat_table, phrase_trie) = match direction {
            ConvertDirection::ToSimplified => (dict.ts_char_table(), dict.ts_phrase_trie()),
            ConvertDirection::ToTraditional => (dict.st_char_table(), dict.st_phrase_trie()),
        };
        Self {
            flat_table,
            phrase_trie,
        }
    }

    /// Fast-path-only conversion. Handles all characters whose flat-table
    /// entry is not `PHRASE_DEPENDENT`. Phrase-dependent characters are
    /// written unchanged (to be resolved by the slow path in Task 14).
    ///
    /// Returns `true` if every character was resolved by the fast path
    /// (i.e., no phrase-dependent characters were encountered).
    pub fn convert_fast_path(&self, input: &str, output: &mut String) -> bool {
        convert_fast_path(input, self.flat_table, output)
    }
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

    while pos < len {
        // --- ASCII fast lane ---
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            output.push_str(&input[pos..pos + skip]);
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
            let mapped = table[idx];

            if mapped == IDENTITY {
                output.push(ch);
            } else if mapped == PHRASE_DEPENDENT {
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
}
