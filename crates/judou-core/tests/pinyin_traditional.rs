//! Phrase selection across Traditional, Simplified and mixed spellings.

use std::sync::OnceLock;

use judou_core::{Judou, PinyinOptions, PinyinStyle};
use proptest::prelude::*;

#[path = "../benches/support/corpus.rs"]
mod corpus;

#[test]
fn traditional_and_mixed_phrases() {
    use PinyinStyle::ToneMark;
    let ju = Judou::new();
    // Reference readings from data/pinyin/phrases.txt. The last 行 in
    // 銀行行员 requires the longer key, even though 银行 already matches.
    for (text, expected) in [
        ("銀行", "yín háng"),
        ("音樂", "yīn yuè"),
        ("頭髮", "tóu fà"),
        ("頭发", "tóu fà"),
        ("头髮", "tóu fà"),
        ("重慶", "chóng qìng"),
        ("長大", "zhǎng dà"),
        ("長城", "cháng chéng"),
        ("銀行行员", "yín háng háng yuán"),
        ("银行行員", "yín háng háng yuán"),
        ("中國农业銀行", "zhōng guó nóng yè yín háng"),
        ("重覆", "chóng fù"),
        ("應徵", "yìng zhēng"),
        ("幷州", "bīng zhōu"),
        ("船伕曲", "chuán fū qǔ"),
        ("揹着手", "bèi zhe shǒu"),
        ("重山覆水", "chóng shān fù shuǐ"),
        ("鉅人長德", "jù rén cháng dé"),
        ("乾燥", "gān zào"),
        ("扭轉乾坤", "niǔ zhuǎn qián kūn"),
        ("兢兢乾乾", "jīng jīng qián qián"),
        ("彷彿", "fǎng fú"),
        ("彷佛", "páng fó"),
    ] {
        let syllables = ju.pinyin(text, ToneMark);
        assert_eq!(syllables.len(), text.chars().count());
        assert_eq!(syllables.join(" "), expected, "{text}");
    }
}

#[test]
fn all_entry_points_keep_original_positions_and_character_readings() {
    use PinyinStyle::*;
    let ju = Judou::new();
    let input = "A銀行🙂音樂\0重慶，頭发，乾，髮";
    let simple = "A银行🙂音乐\0重庆，头发，乾，髮";
    let expected = ju.pinyin(simple, ToneMark);
    assert_eq!(expected[expected.len() - 3..], ["qián", "，", "fà"]);
    assert_eq!(ju.pinyin(input, ToneMark), expected);
    assert_eq!(
        ju.pinyin_ref(input, ToneMark),
        ju.pinyin_ref(simple, ToneMark)
    );
    let opts = PinyinOptions {
        style: ToneNumber,
        neutral_tone_with_five: false,
        ..Default::default()
    };
    assert_eq!(ju.pinyin_with(input, &opts), ju.pinyin_with(simple, &opts));
    assert_eq!(
        ju.pinyin_ref_with(input, &opts),
        ju.pinyin_ref_with(simple, &opts)
    );
    let pipeline = ju.pipeline(input).to_simplified().pinyin(ToneMark).run();
    assert_eq!(pipeline.pinyin().unwrap(), expected);
    assert_eq!(pipeline.converted().unwrap(), ju.to_simplified(input));

    // Heteronyms expand each original character in dictionary order.
    // Phrase matching only supplies readings for missing characters.
    let rows = ju.pinyin_heteronym("音樂", ToneMark);
    assert_eq!(rows[1], ["lè", "yuè", "yào", "luò", "liáo"]);
    assert_eq!(
        ju.pinyin_heteronym_ref("音樂")[1],
        ju.pinyin_heteronym_ref("樂")[0]
    );
    assert_eq!(
        ju.pinyin_heteronym_with("銀行", &opts)[1],
        ju.pinyin_heteronym_with("行", &opts)[0]
    );
    assert_eq!(
        ju.pinyin_heteronym_ref_with("銀行", &opts)[1],
        ju.pinyin_heteronym_ref_with("行", &opts)[0]
    );
}

#[test]
fn every_converted_dictionary_phrase_uses_a_source_reading() {
    let ju = Judou::new();
    let mut spellings = std::collections::HashMap::new();
    for line in include_str!("../../../data/pinyin/phrases.txt").lines() {
        let source = line.split_whitespace().next().unwrap();
        let traditional = ju.to_traditional(source);
        if source.chars().count() != traditional.chars().count() {
            continue;
        }
        // Different source readings can converge on a single spelling,
        // e.g. both 兢兢干干 and 兢兢乾乾 become 兢兢乾乾. At least one
        // source must agree, even when conversion spans only part of a key.
        let same = ju.pinyin(source, PinyinStyle::ToneMark)
            == ju.pinyin(&traditional, PinyinStyle::ToneMark);
        *spellings.entry(traditional).or_insert(false) |= same;
    }
    for (key, found) in spellings {
        assert!(found, "no matching source reading for {key}");
    }
}

proptest! {
    #[test]
    fn traditional_real_slices_keep_phrase_readings(
        start in 0..corpus::TARGET_BYTES, count in 1..513usize
    ) {
        static TEXT: OnceLock<Vec<char>> = OnceLock::new();
        let text = TEXT.get_or_init(|| corpus::real_text(corpus::TARGET_BYTES).chars().collect());
        let start = start % text.len();
        let slice = &text[start..(start+count).min(text.len())];
        let s: String = slice.iter().collect();
        let ju = Judou::new();
        let t = ju.to_traditional(&s);
        prop_assume!(slice.len() == t.chars().count());
        let style = PinyinStyle::ToneMark;
        let expected = ju.pinyin(&s, style);
        let got = ju.pinyin(&t, style);
        prop_assert_eq!(got.len(), slice.len());
        prop_assert_eq!(expected.len(), slice.len());

        // Don't skip an entire slice because it contains, e.g., 只/隻.
        // Allow only differing standalone defaults at the changed position,
        // or the explicit 特徵 reading in phrases.txt (特征 has no entry).
        for (i, (&a, b)) in slice.iter().zip(t.chars()).enumerate() {
            if got[i] == expected[i] {
                continue;
            }
            if (a, b) == ('征', '徵') && i > 0 && slice[i - 1] == '特'
                && expected[i] == "zhēng" && got[i] == "zhǐ"
            {
                continue;
            }
            prop_assert_ne!(a, b, "index {} in {:?} -> {:?}", i, s, t);
            prop_assert_eq!(&expected[i], &ju.pinyin(&a.to_string(), style)[0], "index {} in {:?}", i, s);
            prop_assert_eq!(&got[i], &ju.pinyin(&b.to_string(), style)[0], "index {} in {:?}", i, t);
        }
    }
}
