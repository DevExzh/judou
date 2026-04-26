//! Zero-allocation pinyin: `Judou::pinyin_ref` returns
//! `Vec<PinyinSyllable<'static>>` where each ToneMark syllable borrows
//! directly from the embedded dictionary blob.
//!
//! Run with: `cargo run --example zero_alloc_ref -p judou-core`

use judou_core::{Judou, PinyinStyle, PinyinSyllable};

fn main() {
    let ju = Judou::new();
    let input = "中国人";

    // The `'static` lifetime is part of the return type — binding the
    // variable explicitly proves that the syllables outlive `input`.
    let syls: Vec<PinyinSyllable<'static>> = ju.pinyin_ref(input, PinyinStyle::ToneMark);

    for s in &syls {
        println!("syllable: {}", s.as_str());
    }

    // Invariant: one syllable per CJK char.
    assert_eq!(syls.len(), input.chars().count());

    // Invariant: the exact expected ToneMark readings.
    assert_eq!(syls[0].as_str(), "zhōng");
    assert_eq!(syls[1].as_str(), "guó");
    assert_eq!(syls[2].as_str(), "rén");

    // Syllables are `'static` — they can outlive the reference we
    // originally handed in. Stop using `input` to make that explicit.
    let _ = input;
    let joined: String = syls
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    println!("joined (after input dropped): {joined}");
}
