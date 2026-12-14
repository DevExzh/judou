//! The pipeline's pinyin phase must produce exactly what the standalone
//! `Judou::pinyin` produces on the same text, in every style.
//!
//! The pipeline computes pinyin on its original input, also when it
//! converts the script (`to_simplified` / `to_traditional`), so the
//! reference is always standalone pinyin of the original input.
//!
//! Regression: the pipeline used to probe the phrase trie only at
//! polyphonic characters, so `银行` came out as `yín xíng` instead of
//! `yín háng`, and it passed non-BMP-CJK ideographs such as `〇` and
//! `𠀀` through unconverted.

#[path = "../benches/support/corpus.rs"]
mod corpus;

use judou_core::{Judou, PinyinStyle, SegmentMode};
use proptest::prelude::*;

const STYLES: [PinyinStyle; 11] = [
    PinyinStyle::Plain,
    PinyinStyle::ToneMark,
    PinyinStyle::ToneNumber,
    PinyinStyle::ToneNumberInline,
    PinyinStyle::Initial,
    PinyinStyle::FirstLetter,
    PinyinStyle::Final,
    PinyinStyle::FinalPlain,
    PinyinStyle::FinalToneNumber,
    PinyinStyle::Bopomofo,
    PinyinStyle::BopomofoFirst,
];

/// The pipeline runs its phases concurrently from this input size on.
const CONCURRENT_PHASES_MIN_BYTES: usize = 32 * 1024;

#[derive(Clone, Copy, Debug)]
enum Shape {
    PinyinOnly,
    Segment,
    Simplified,
    Traditional,
    Full,
}

const SHAPES: [Shape; 5] = [
    Shape::PinyinOnly,
    Shape::Segment,
    Shape::Simplified,
    Shape::Traditional,
    Shape::Full,
];

/// Run the pipeline in `shape` and compare its pinyin with the
/// standalone converter on the original input.
fn assert_matches_standalone(ju: &Judou, input: &str, style: PinyinStyle, shape: Shape) {
    let builder = ju.pipeline(input).pinyin(style);
    let builder = match shape {
        Shape::PinyinOnly => builder,
        Shape::Segment => builder.segment(SegmentMode::Dag),
        Shape::Simplified => builder.to_simplified(),
        Shape::Traditional => builder.to_traditional(),
        Shape::Full => builder.segment(SegmentMode::Dag).to_simplified(),
    };
    let result = builder.run();
    let got = result.pinyin().expect("pinyin was requested");
    let want = ju.pinyin(input, style);
    if got != &want[..] {
        let at = got.iter().zip(&want).position(|(a, b)| a != b);
        panic!(
            "pipeline ({shape:?}, {style:?}) disagrees with standalone pinyin on {} bytes: \
             first difference at syllable {at:?} (lengths {} vs {})",
            input.len(),
            got.len(),
            want.len(),
        );
    }
}

#[test]
fn bank_reads_yin_hang_in_the_pipeline() {
    let ju = Judou::new();
    let result = ju.pipeline("银行").pinyin(PinyinStyle::ToneMark).run();
    assert_eq!(result.pinyin().unwrap(), ["yín", "háng"]);
    assert_eq!(ju.pinyin("银行", PinyinStyle::ToneMark), ["yín", "háng"]);
}

#[test]
fn pipeline_pinyin_equals_standalone_on_fixed_cases() {
    const CASES: &[&str] = &[
        // Phrases starting with a monophonic character.
        "银行",
        "银行行长",
        "多重",
        "音乐",
        "快乐",
        "睡觉",
        "了解",
        "头发",
        "那里便宜",
        // Phrases starting with a polyphonic character.
        "行为",
        "重庆",
        "长大",
        "朝阳",
        "觉得",
        "便宜",
        "好好学习",
        // Tone sandhi contexts for 一 and 不.
        "一个",
        "不对",
        "一起来",
        "看一看",
        "不要不行",
        "一心一意",
        "第一",
        // Traditional text, mixed scripts and characters outside the
        // U+4E00 block that still have readings.
        "銀行行長",
        "我們喜歡聽音樂，不對！",
        "Hello世界123银行ABC",
        "〇一二〇年",
        "㐀不 对",
        "𠀀银行𠀁",
        "银行。\n重庆，长大！",
        "emoji 😀 银行 ok",
    ];
    let ju = Judou::new();
    for &input in CASES {
        for style in STYLES {
            for shape in SHAPES {
                assert_matches_standalone(&ju, input, style, shape);
            }
        }
    }
}

/// Inputs below and above the concurrency threshold, so both the
/// serial and the concurrent pipeline are covered.
#[test]
fn pipeline_pinyin_equals_standalone_around_concurrency_threshold() {
    let ju = Judou::new();
    let real = corpus::real_text(CONCURRENT_PHASES_MIN_BYTES * 3);
    let mixed = corpus::real_mixed_text(CONCURRENT_PHASES_MIN_BYTES * 3);
    let trad = corpus::naive_traditional(&real);
    for text in [&real, &mixed, &trad] {
        for len in [
            CONCURRENT_PHASES_MIN_BYTES / 2,
            CONCURRENT_PHASES_MIN_BYTES - 1,
            CONCURRENT_PHASES_MIN_BYTES + 1,
            CONCURRENT_PHASES_MIN_BYTES * 2,
        ] {
            let input = prefix(text, len);
            for style in STYLES {
                for shape in SHAPES {
                    assert_matches_standalone(&ju, input, style, shape);
                }
            }
        }
    }
}

/// Longest prefix of `text` that is at most `len` bytes long.
fn prefix(text: &str, len: usize) -> &str {
    let mut end = len.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Slice `text` at `[start, start + len)`, widened to char boundaries.
fn slice(text: &str, start: usize, len: usize) -> &str {
    let mut start = start % text.len();
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let rest = &text[start..];
    prefix(rest, len)
}

fn corpora() -> &'static [String; 3] {
    static CORPORA: std::sync::OnceLock<[String; 3]> = std::sync::OnceLock::new();
    CORPORA.get_or_init(|| {
        let real = corpus::real_text(256 * 1024);
        let trad = corpus::naive_traditional(&real);
        [real, corpus::real_mixed_text(256 * 1024), trad]
    })
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 24,
        .. ProptestConfig::default()
    })]

    /// Random slices of real text, sized to land on both sides of the
    /// concurrency threshold.
    #[test]
    fn pipeline_pinyin_equals_standalone_on_real_text(
        which in 0usize..3,
        start in any::<usize>(),
        len in prop_oneof![1usize..CONCURRENT_PHASES_MIN_BYTES, CONCURRENT_PHASES_MIN_BYTES..96 * 1024],
        style in 0usize..STYLES.len(),
        shape in 0usize..SHAPES.len(),
    ) {
        let ju = Judou::new();
        let input = slice(&corpora()[which], start, len);
        assert_matches_standalone(&ju, input, STYLES[style], SHAPES[shape]);
    }
}
