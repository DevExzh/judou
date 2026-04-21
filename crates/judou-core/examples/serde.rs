//! Serde round-trip: serialize `Token`s and pinyin results to JSON and
//! back. Requires the `serde` feature.
//!
//! Run with: `cargo run --example serde -p judou-core --features serde`

use judou_core::{Judou, PinyinStyle, SegmentMode, Token};

fn main() {
    let ju = Judou::new();
    let input = "我们喜欢北京烤鸭";

    let tokens: Vec<Token> = ju.tokenize(input, SegmentMode::Dag);
    let json = serde_json::to_string(&tokens).expect("serialize tokens");
    println!("tokens JSON: {json}");

    let roundtrip: Vec<Token> = serde_json::from_str(&json).expect("deserialize tokens");
    assert_eq!(roundtrip.len(), tokens.len());
    for (a, b) in tokens.iter().zip(roundtrip.iter()) {
        assert_eq!(a.text, b.text);
        assert_eq!(a.start, b.start);
        assert_eq!(a.end, b.end);
    }

    // Pinyin also round-trips as plain strings.
    let py = ju.pinyin(input, PinyinStyle::ToneMark);
    let py_owned: Vec<String> = py.iter().map(|c| c.to_string()).collect();
    let py_json = serde_json::to_string(&py_owned).expect("serialize pinyin");
    println!("pinyin JSON: {py_json}");

    let py_back: Vec<String> = serde_json::from_str(&py_json).expect("deserialize pinyin");
    assert_eq!(py_back, py_owned);
}
