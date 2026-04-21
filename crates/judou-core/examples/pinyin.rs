//! Pinyin output styles and options: `Judou::pinyin`, `Judou::pinyin_with`,
//! and the five most-common `PinyinStyle`s plus `PinyinOptions` flags.
//!
//! Run with: `cargo run --example pinyin -p judou-core`

use judou_core::{Judou, PinyinOptions, PinyinStyle};

fn main() {
    let ju = Judou::new();
    let input = "中国人";

    // The five styles featured in the README.
    for style in [
        PinyinStyle::ToneMark,
        PinyinStyle::ToneNumber,
        PinyinStyle::Plain,
        PinyinStyle::Initial,
        PinyinStyle::FirstLetter,
    ] {
        let py = ju.pinyin(input, style);
        println!("{style:?}: {:?}", py);
    }

    // Options: ü → "u:" (pypinyin v_to_u) and neutral-tone suffix control.
    let opts = PinyinOptions {
        style: PinyinStyle::ToneNumber,
        v_to_u: true,
        neutral_tone_with_five: true,
        strict_initial: false,
        heteronym: false,
    };
    let nv = ju.pinyin_with("女子", &opts);
    println!("女子 with v_to_u + ToneNumber: {:?}", nv);

    // Non-CJK passthrough: ASCII and digits come out unchanged.
    let mixed = ju.pinyin("Hello 中国 2026", PinyinStyle::ToneMark);
    println!("mixed: {:?}", mixed);

    // Invariant: every CJK character produces one syllable slot.
    let py = ju.pinyin(input, PinyinStyle::ToneMark);
    assert_eq!(py.len(), input.chars().count());

    // Invariant: ToneNumber output contains at least one ASCII digit.
    let nums = ju.pinyin(input, PinyinStyle::ToneNumber);
    assert!(nums.iter().any(|s| s.chars().any(|c| c.is_ascii_digit())));
}
