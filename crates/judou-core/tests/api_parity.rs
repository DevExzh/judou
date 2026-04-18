use judou_core::{Judou, PinyinStyle, SegmentMode};

const SAMPLES: &[&str] = &[
    "",
    "hello world",
    "我们喜欢北京烤鸭",
    "記憶體容量",
    "Rust 是 systems 语言。",
    "🚀 emoji test 🤖",
    "中国人民银行",
    "this is a pure ASCII sentence with punctuation!",
];

#[test]
fn segment_parity_across_modes() {
    let ju = Judou::new();
    for mode in [
        SegmentMode::Dag,
        SegmentMode::Forward,
        SegmentMode::Reverse,
        SegmentMode::Bidirectional,
        SegmentMode::CutForSearch,
        SegmentMode::Full,
    ] {
        for s in SAMPLES {
            let a = ju.segment(s, mode);
            let b = ju.segment(s, mode);
            assert_eq!(a, b, "non-determinism for {:?} on {:?}", mode, s);
        }
    }
}

#[test]
fn tokenize_parity() {
    let ju = Judou::new();
    for s in SAMPLES {
        let t = ju.tokenize(s, SegmentMode::Dag);
        let reconstructed: String = t.iter().map(|tk| tk.text).collect();
        for tk in &t {
            assert_eq!(&s[tk.start..tk.end], tk.text);
        }
        assert_eq!(reconstructed, *s);
    }
}

#[test]
fn pinyin_parity() {
    let ju = Judou::new();
    let input = "中国人民银行";
    let styles = [
        PinyinStyle::ToneMark,
        PinyinStyle::Plain,
        PinyinStyle::Initial,
        PinyinStyle::Bopomofo,
        PinyinStyle::ToneNumber,
    ];
    for s in styles {
        let a = ju.pinyin(input, s);
        let b = ju.pinyin(input, s);
        assert_eq!(a, b, "non-determinism for style {:?}", s);
    }
}

use std::sync::Arc;
use std::thread;

#[test]
fn threaded_parity() {
    let ju = Arc::new(Judou::new());
    let expected = ju.segment("中国人民银行中国人民银行", SegmentMode::Dag);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let j = Arc::clone(&ju);
            let exp = expected.clone();
            thread::spawn(move || {
                for _ in 0..200 {
                    assert_eq!(
                        j.segment("中国人民银行中国人民银行", SegmentMode::Dag),
                        exp
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
