#![cfg(feature = "serde")]

use judou_core::{PinyinOptions, PinyinStyle, PinyinSyllable, SegmentMode, SegmentOptions, Token};
use std::borrow::Cow;

#[test]
fn pinyin_syllable_is_transparent_string() {
    let s = PinyinSyllable::from(String::from("nǐ"));
    let j = serde_json::to_string(&s).unwrap();
    assert_eq!(j, "\"nǐ\"");
    let back: PinyinSyllable<'static> = serde_json::from_str(&j).unwrap();
    assert_eq!(back.as_str(), "nǐ");
}

#[test]
fn enums_use_external_tag_names() {
    assert_eq!(serde_json::to_string(&SegmentMode::Dag).unwrap(), "\"Dag\"");
    assert_eq!(
        serde_json::to_string(&PinyinStyle::ToneMark).unwrap(),
        "\"ToneMark\""
    );
}

#[test]
fn token_and_options_roundtrip() {
    let t = Token {
        text: Cow::Borrowed("hi"),
        start: 0,
        end: 2,
    };
    let j = serde_json::to_string(&t).unwrap();
    assert!(j.contains("\"text\":\"hi\""));
    let back: Token<'_> = serde_json::from_str(&j).unwrap();
    assert_eq!(back.text, "hi");
    assert_eq!(back.start, 0);
    assert_eq!(back.end, 2);

    let opts = SegmentOptions::default();
    let j = serde_json::to_string(&opts).unwrap();
    let back: SegmentOptions = serde_json::from_str(&j).unwrap();
    assert_eq!(opts, back);

    let popts = PinyinOptions::default();
    let j = serde_json::to_string(&popts).unwrap();
    let back: PinyinOptions = serde_json::from_str(&j).unwrap();
    assert_eq!(back.style, popts.style);
    assert_eq!(back.v_to_u, popts.v_to_u);
    assert_eq!(back.neutral_tone_with_five, popts.neutral_tone_with_five);
    assert_eq!(back.strict_initial, popts.strict_initial);
    assert_eq!(back.heteronym, popts.heteronym);
}

#[test]
fn token_roundtrip_with_escape() {
    let j = "{\"text\":\"he\\nllo\",\"start\":0,\"end\":6}";
    let t: Token<'_> = serde_json::from_str(j).unwrap();
    assert_eq!(t.text, "he\nllo");
}
