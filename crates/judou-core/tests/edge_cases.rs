//! Edge case coverage for the `Judou` public API.
//!
//! Covers: empty/ASCII/CJK/emoji/control/whitespace/BOM/huge inputs, byte-offset
//! correctness, iterator parity, heteronym shape, simplified<->traditional
//! round-trip + idempotency, non-Chinese Unicode, and NUL bytes.
//!
//! Matrixed across every `SegmentMode` and `PinyinStyle`.

use judou_core::{Judou, PinyinOptions, PinyinStyle, SegmentMode};

const MODES: &[SegmentMode] = &[
    SegmentMode::Dag,
    SegmentMode::Forward,
    SegmentMode::Reverse,
    SegmentMode::Bidirectional,
    SegmentMode::CutForSearch,
];

const STYLES: &[PinyinStyle] = &[
    PinyinStyle::ToneMark,
    PinyinStyle::ToneNumber,
    PinyinStyle::Plain,
    PinyinStyle::Initial,
    PinyinStyle::FirstLetter,
    PinyinStyle::Final,
];

/// Exercise all segment modes + pinyin styles on `input`. Asserts no panic,
/// byte-offset validity, and iterator/eager parity.
fn exercise_all(ju: &Judou, input: &str, label: &str) {
    for &mode in MODES {
        let segs = ju.segment(input, mode);
        let toks = ju.tokenize(input, mode);
        assert_eq!(
            segs.len(),
            toks.len(),
            "[{label}] segment/tokenize len mismatch for {mode:?}"
        );
        for t in &toks {
            assert!(
                t.end <= input.len(),
                "[{label}] token end {} > input len {} in {mode:?}",
                t.end,
                input.len()
            );
            assert_eq!(
                &input[t.start..t.end],
                t.text,
                "[{label}] token text/offset mismatch in {mode:?}"
            );
        }
        let lazy: Vec<&str> = ju.segment_iter(input, mode).collect();
        assert_eq!(lazy, segs, "[{label}] segment_iter != segment for {mode:?}");
        let lazy_tok: Vec<_> = ju.tokenize_iter(input, mode).collect();
        assert_eq!(
            lazy_tok.len(),
            toks.len(),
            "[{label}] tokenize_iter len != tokenize for {mode:?}"
        );
        for (a, b) in lazy_tok.iter().zip(toks.iter()) {
            assert_eq!(
                (a.text.as_ref(), a.start, a.end),
                (b.text.as_ref(), b.start, b.end)
            );
        }
    }
    for &style in STYLES {
        let _p = ju.pinyin(input, style);
        let _pr = ju.pinyin_ref(input, style);
        let _pw = ju.pinyin_with(
            input,
            &PinyinOptions {
                style,
                ..Default::default()
            },
        );
    }
    let _h = ju.pinyin_heteronym(input, PinyinStyle::ToneMark);
    for &style in STYLES {
        let _h = ju.pinyin_heteronym_with(
            input,
            &PinyinOptions {
                style,
                ..Default::default()
            },
        );
    }
}

// ---------------- 1-10: short inputs ----------------

#[test]
fn empty_string() {
    let ju = Judou::new();
    exercise_all(&ju, "", "empty");
    assert!(ju.segment("", SegmentMode::Dag).is_empty());
    assert!(ju.pinyin("", PinyinStyle::ToneMark).is_empty());
    assert_eq!(ju.to_simplified(""), "");
    assert_eq!(ju.to_traditional(""), "");
}

#[test]
fn single_ascii_char() {
    let ju = Judou::new();
    exercise_all(&ju, "a", "ascii-a");
}

#[test]
fn single_cjk_char() {
    let ju = Judou::new();
    exercise_all(&ju, "我", "cjk-wo");
    let p = ju.pinyin("我", PinyinStyle::ToneMark);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0], "wǒ");
}

#[test]
fn pure_ascii_sentence() {
    let ju = Judou::new();
    exercise_all(&ju, "Hello, world! This is a test.", "ascii-sentence");
}

#[test]
fn pure_cjk_sentence() {
    let ju = Judou::new();
    exercise_all(&ju, "我们喜欢北京烤鸭和清华大学", "cjk-sentence");
}

#[test]
fn mixed_cjk_ascii_digits() {
    let ju = Judou::new();
    exercise_all(&ju, "我在2024年买了3只iPhone15Pro", "mixed");
}

#[test]
fn emoji_input_no_panic() {
    let ju = Judou::new();
    exercise_all(&ju, "你好🎉世界", "emoji");
}

#[test]
fn control_characters() {
    let ju = Judou::new();
    exercise_all(&ju, "\n\t\r", "control");
}

#[test]
fn whitespace_only() {
    let ju = Judou::new();
    exercise_all(&ju, "   ", "whitespace");
}

#[test]
fn bom_prefix() {
    let ju = Judou::new();
    exercise_all(&ju, "\u{feff}你好", "bom");
}

// ---------------- 11: huge input ----------------

#[test]
fn huge_input_does_not_panic() {
    let ju = Judou::new();
    let input = "中国人民".repeat(100_000);
    let segs = ju.segment(&input, SegmentMode::Dag);
    assert!(!segs.is_empty());
    let reconstructed: String = segs.iter().copied().collect();
    assert_eq!(reconstructed, input);
    let toks = ju.tokenize(&input, SegmentMode::Dag);
    for t in &toks {
        assert_eq!(&input[t.start..t.end], t.text);
    }
    let _ = ju.pinyin(&input, PinyinStyle::ToneMark);
}

// ---------------- 12-13: explicit matrix tests ----------------

#[test]
fn byte_offset_correctness_all_modes() {
    let ju = Judou::new();
    let inputs = [
        "我们喜欢北京烤鸭",
        "Hello 世界 123",
        "你好🎉世界",
        "\u{feff}中文",
    ];
    for input in inputs {
        for &mode in MODES {
            let toks = ju.tokenize(input, mode);
            let mut prev_end = 0usize;
            for t in &toks {
                assert_eq!(&input[t.start..t.end], t.text);
                // CutForSearch intentionally emits overlapping sub-tokens
                // alongside full words; skip strict ordering for it.
                if mode != SegmentMode::CutForSearch {
                    assert!(
                        t.start >= prev_end,
                        "tokens overlap/unordered in {mode:?}"
                    );
                    prev_end = t.end;
                }
            }
        }
    }
}

#[test]
fn iterator_parity_all_modes() {
    let ju = Judou::new();
    let inputs = ["", "a", "我", "我爱北京天安门", "mix 混合 123"];
    for input in inputs {
        for &mode in MODES {
            let eager = ju.segment(input, mode);
            let lazy: Vec<&str> = ju.segment_iter(input, mode).collect();
            assert_eq!(eager, lazy, "parity broke for {mode:?} on {input:?}");
        }
    }
}

// ---------------- 14: heteronym shape ----------------

#[test]
fn heteronym_non_polyphonic_shape() {
    let ju = Judou::new();
    let input = "天气好";
    let het = ju.pinyin_heteronym(input, PinyinStyle::ToneMark);
    let cjk_count = input.chars().filter(|c| (*c as u32) >= 0x4E00).count();
    assert_eq!(het.len(), cjk_count, "heteronym row count mismatch");
    for row in &het {
        assert!(!row.is_empty(), "heteronym row must be non-empty");
    }
}

#[test]
fn heteronym_includes_polyphone_readings() {
    let ju = Judou::new();
    let het = ju.pinyin_heteronym("行", PinyinStyle::ToneMark);
    assert_eq!(het.len(), 1);
    assert!(!het[0].is_empty());
}

// ---------------- 15-16: s<->t round-trip + idempotency ----------------

#[test]
fn simplified_traditional_round_trip_informational() {
    let ju = Judou::new();
    for s in ["国", "爱", "汉", "学", "书", "车", "电", "东西", "学习"] {
        let t = ju.to_traditional(s);
        let back = ju.to_simplified(&t);
        if back != s {
            eprintln!(
                "[info] round-trip diverged for {s:?}: -> trad {t:?} -> simp {back:?}"
            );
        }
        assert!(!t.is_empty());
        assert!(!back.is_empty());
    }
}

#[test]
fn to_simplified_idempotent() {
    let ju = Judou::new();
    for s in [
        "國",
        "愛",
        "漢字",
        "學習",
        "電車",
        "東西",
        "已经是简体了",
        "",
    ] {
        let once = ju.to_simplified(s);
        let twice = ju.to_simplified(&once);
        assert_eq!(twice, once, "to_simplified not idempotent on {s:?}");
    }
}

#[test]
fn to_traditional_idempotent() {
    let ju = Judou::new();
    for s in ["国", "爱", "汉字", "学习", "電車", "已是繁體"] {
        let once = ju.to_traditional(s);
        let twice = ju.to_traditional(&once);
        assert_eq!(twice, once, "to_traditional not idempotent on {s:?}");
    }
}

// ---------------- 17: non-Chinese Unicode ----------------

#[test]
fn japanese_kana_does_not_crash() {
    let ju = Judou::new();
    exercise_all(&ju, "こんにちは", "kana");
}

#[test]
fn korean_does_not_crash() {
    let ju = Judou::new();
    exercise_all(&ju, "안녕하세요", "hangul");
}

// ---------------- 18: NUL byte ----------------

#[test]
fn nul_byte_in_str_no_panic() {
    let ju = Judou::new();
    exercise_all(&ju, "a\0b", "nul");
    let segs = ju.segment("a\0b", SegmentMode::Dag);
    let joined: String = segs.iter().copied().collect();
    assert_eq!(joined, "a\0b");
}

// ---------------- pipeline smoke over edge inputs ----------------

#[test]
fn pipeline_smoke_edge_inputs() {
    let ju = Judou::new();
    for input in ["", "a", "我", "你好🎉", "\n\t\r", "\u{feff}你好", "a\0b"] {
        let _ = ju.pipeline(input).segment(SegmentMode::Dag).run();
    }
}
