//! Verify the tables used by the shared pinyin gather and Plain formatter.

use judou_core::PinyinStyle;
use judou_core::dict::{CJK_BASE, DictData};
use judou_core::pinyin::format_syllable;

#[test]
fn plain_table_matches_runtime_formatter() {
    let dict = DictData::global();
    let plain = dict.syllables_plain();
    assert_eq!(plain.len(), dict.syllables().len());
    for (&syllable, &actual) in dict.syllables().iter().zip(plain) {
        assert_eq!(
            actual,
            format_syllable(syllable, PinyinStyle::Plain),
            "{syllable}"
        );
    }
}

#[test]
fn flat_slots_agree_with_character_trie() {
    let dict = DictData::global();
    let trie = dict.pinyin_char_trie();
    let plain = dict.syllables_plain();
    for (off, &slot) in dict.pinyin_char_table().iter().enumerate() {
        let ch = char::from_u32(CJK_BASE + off as u32).unwrap();
        let mut buf = [0; 4];
        let indices = trie
            .exact_match(ch.encode_utf8(&mut buf).as_bytes())
            .map(|value| trie.get_phrase_pinyin_indices(value, usize::MAX))
            .unwrap_or_default();
        // Only monophonic characters have a concrete flat-table index.
        match indices.as_slice() {
            &[idx] => {
                assert_eq!(slot, idx, "{ch}");
                assert!((slot as usize) < plain.len(), "{ch}");
            },
            _ => assert_eq!(slot, u16::MAX, "{ch}"),
        }
    }
}

#[test]
fn plain_can_skip_tone_and_neutral_sandhi() {
    let dict = DictData::global();
    let plain = dict.syllables_plain();
    for (expected, variants) in [
        ("bu", &["bù", "bú", "bu"][..]),
        ("yi", &["yī", "yí", "yì", "yi"][..]),
    ] {
        for &reading in variants {
            let idx = dict.syllables().iter().position(|&s| s == reading).unwrap();
            assert_eq!(plain[idx], expected, "{reading}");
        }
    }
}
