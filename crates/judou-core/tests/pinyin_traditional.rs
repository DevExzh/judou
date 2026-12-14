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
        ("特徵", "tè zhēng"),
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
        // 重覆 is a T→S alias only. The S→T spelling of 重复 is 重複.
        ("重複", "chóng fù"),
        ("應徵", "yìng zhēng"),
        ("幷州", "bīng zhōu"),
        ("船伕曲", "chuán fū qǔ"),
        ("揹着手", "bèi zhe shǒu"),
        ("重山覆水", "chóng shān fù shuǐ"),
        ("鉅人長德", "jù rén cháng dé"),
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
fn ambiguous_forms_follow_the_conversion_of_the_whole_key() {
    let ju = Judou::new();
    for (source, target) in [
        ("干道", "幹道"),
        ("干连", "干連"),
        ("一卷", "一卷"),
        ("书卷", "書卷"),
        ("几案", "几案"),
        ("干干", "乾乾"),
        ("干娘", "乾孃"),
        ("霉干菜", "黴乾菜"),
        ("不干不净", "不乾不淨"),
    ] {
        assert_eq!(ju.to_traditional(source), target);
    }
    for (text, expected) in [
        ("乾道", "qián dào"),
        ("幹道", "gàn dào"),
        ("大目乾連", "dà mù qián lián"),
        ("乾坤", "qián kūn"),
        ("主乾", "zhǔ qián"),
        ("公乾", "gōng qián"),
        ("主幹", "zhǔ gàn"),
        ("公幹", "gōng gàn"),
        ("一捲", "yì juǎn"),
        ("一卷", "yí juàn"),
        ("书捲", "shū juǎn"),
        ("書捲", "shū juǎn"),
        ("書卷", "shū juàn"),
        ("幾案", "jǐ àn"),
        ("几案", "jī àn"),
        // Even though 干干 converts to 乾乾, gàn is impossible for 乾.
        ("乾乾", "qián qián"),
        ("干干", "gàn gàn"),
        ("乾乾淨淨", "gān gān jìng jìng"),
        ("乾娘", "gān niáng"),
        ("霉乾菜", "méi gān cài"),
        ("不干不淨", "bù gān bú jìng"),
        ("乾燥", "gān zào"),
        ("乾淨", "gān jìng"),
        ("乾杯", "gān bēi"),
    ] {
        assert_eq!(
            ju.pinyin(text, PinyinStyle::ToneMark).join(" "),
            expected,
            "{text}"
        );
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

// The S→T converter and pinyin dictionary choose longest matches
// independently. For example 老干 → 老幹 consumes the 干 of 干涉.
// Accept only the affected syllable in each such overlap in this corpus.
// Matching 幹涉 as 干涉 would invent a key. In 兵家伙 the overlap works
// in reverse: 兵家 consumes 家, whereas 兵傢 leaves 傢伙 available.
fn conversion_overlap(
    source: &[char],
    target: &[char],
    i: usize,
    before: &str,
    after: &str,
) -> bool {
    [
        ("国发上冲冠", "國發上衝冠", 1, "fà", "fā"),
        ("事干儿", "事幹兒", 1, "gān", "gàn"),
        ("利于思", "利於思", 2, "sāi", "sī"),
        ("又干预", "又幹預", 1, "gān", "gàn"),
        ("老干涉", "老幹涉", 1, "gān", "gàn"),
        ("在念头", "在唸頭", 2, "tou", "tóu"),
        ("兵家伙", "兵傢伙", 2, "huǒ", "huo"),
    ]
    .iter()
    .any(|&(s, t, pos, a, b)| {
        let Some(start) = i.checked_sub(pos) else {
            return false;
        };
        let end = start + s.chars().count();
        end <= source.len()
            && (before, after) == (a, b)
            && source[start..end].iter().copied().eq(s.chars())
            && target[start..end].iter().copied().eq(t.chars())
    })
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
        let converted: Vec<_> = t.chars().collect();
        for (i, (&a, &b)) in slice.iter().zip(&converted).enumerate() {
            if got[i] == expected[i] || conversion_overlap(slice, &converted, i, &expected[i], &got[i]) {
                continue;
            }
            prop_assert_ne!(a, b, "index {} in {:?} -> {:?}", i, s, t);
            prop_assert_eq!(&expected[i], &ju.pinyin(&a.to_string(), style)[0], "index {} in {:?}", i, s);
            prop_assert_eq!(&got[i], &ju.pinyin(&b.to_string(), style)[0], "index {} in {:?}", i, t);
        }
    }
}
