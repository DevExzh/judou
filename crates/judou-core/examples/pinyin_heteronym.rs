//! Polyphonic (heteronym) pinyin: `Judou::pinyin_heteronym` and
//! `Judou::pinyin_heteronym_with`.
//!
//! Run with: `cargo run --example pinyin_heteronym -p judou-core`

use judou_core::{Judou, PinyinOptions, PinyinStyle};

fn main() {
    let ju = Judou::new();

    // 行 and 长 each have multiple common readings.
    let input = "银行行长";

    let readings = ju.pinyin_heteronym(input, PinyinStyle::ToneMark);
    for (ch, row) in input.chars().zip(readings.iter()) {
        println!("{ch}: {:?}", row);
    }

    // Same query with explicit PinyinOptions so you can tweak style/flags.
    let opts = PinyinOptions {
        style: PinyinStyle::ToneNumber,
        heteronym: true,
        ..Default::default()
    };
    let readings_num = ju.pinyin_heteronym_with(input, &opts);
    println!("as ToneNumber: {:?}", readings_num);

    // Invariant: one row per character.
    assert_eq!(readings.len(), input.chars().count());

    // Invariant: at least one character is polyphonic (has >1 reading).
    assert!(readings.iter().any(|row| row.len() > 1));
}
