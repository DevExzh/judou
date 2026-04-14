// crates/judou-core/src/pinyin/disambig.rs

//! Phrase-level pinyin disambiguation.
//!
//! When a CJK character is polyphonic (flat table value `0xFFFF`), we
//! attempt a longest-prefix match against the pinyin phrase trie to
//! select the correct reading based on context.

use crate::trie::DATrie;

/// Try to disambiguate the pinyin reading for the character at the
/// beginning of `input_bytes` using a phrase-level trie lookup.
///
/// Performs `longest_prefix_match` on the trie. If a phrase matches
/// and we can extract the first syllable index, that index is
/// returned. Otherwise `default_index` is returned.
///
/// # Arguments
///
/// * `input_bytes` - UTF-8 bytes starting at the polyphonic character.
/// * `phrase_trie` - The pinyin phrase trie.
/// * `default_index` - Fallback syllable index when no phrase matches.
///
/// # Returns
///
/// A `u16` syllable index into the syllable table.
pub fn disambiguate_char(
    input_bytes: &[u8],
    phrase_trie: &DATrie<'_>,
    default_index: u16,
) -> u16 {
    if let Some((_matched_len, value_bytes)) = phrase_trie.longest_prefix_match(input_bytes) {
        if let Some(idx) = phrase_trie.get_first_pinyin_index(value_bytes) {
            return idx;
        }
    }
    default_index
}

/// Decode the per-character syllable indices from a phrase trie value.
///
/// Delegates to `phrase_trie.get_phrase_pinyin_indices(value_bytes, char_count)`.
///
/// # Arguments
///
/// * `phrase_trie` - The pinyin phrase trie.
/// * `value_bytes` - Raw value bytes from a trie match.
/// * `char_count` - Expected number of characters in the phrase.
///
/// # Returns
///
/// A `Vec<u16>` of syllable indices, one per character in the phrase.
pub fn decode_phrase_pinyin(
    phrase_trie: &DATrie<'_>,
    value_bytes: &[u8],
    char_count: usize,
) -> Vec<u16> {
    phrase_trie.get_phrase_pinyin_indices(value_bytes, char_count)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disambiguate_char_returns_default_on_empty_trie() {
        let trie = DATrie::empty();
        let result = disambiguate_char("中国".as_bytes(), &trie, 42);
        assert_eq!(result, 42);
    }

    #[test]
    fn disambiguate_char_returns_default_on_no_match() {
        let trie = DATrie::empty();
        let result = disambiguate_char(b"", &trie, 7);
        assert_eq!(result, 7);
    }

    #[test]
    fn decode_phrase_pinyin_returns_empty_on_empty_trie() {
        let trie = DATrie::empty();
        // With an empty trie, any value_bytes will fail to decode.
        let result = decode_phrase_pinyin(&trie, &[0, 0, 0, 0], 2);
        assert!(result.is_empty());
    }

    #[test]
    fn decode_phrase_pinyin_returns_empty_on_short_value() {
        let trie = DATrie::empty();
        let result = decode_phrase_pinyin(&trie, &[0, 0], 1);
        assert!(result.is_empty());
    }

    #[test]
    fn decode_phrase_pinyin_returns_empty_on_empty_value() {
        let trie = DATrie::empty();
        let result = decode_phrase_pinyin(&trie, &[], 0);
        assert!(result.is_empty());
    }
}
