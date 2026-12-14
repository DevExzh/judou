use wasm_bindgen_test::*;
wasm_bindgen_test_configure!(run_in_browser);

use judou_wasm::Judou;

#[wasm_bindgen_test]
fn segment_basic() {
    let ju = Judou::new();
    let words = ju.segment("我们喜欢北京烤鸭", "dag");
    assert!(
        !words.is_empty(),
        "segmentation should produce at least one token"
    );
}

#[wasm_bindgen_test]
fn segment_forward() {
    let ju = Judou::new();
    let words = ju.segment("我们喜欢北京烤鸭", "forward");
    assert!(!words.is_empty());
}

#[wasm_bindgen_test]
fn segment_reverse() {
    let ju = Judou::new();
    let words = ju.segment("我们喜欢北京烤鸭", "reverse");
    assert!(!words.is_empty());
}

#[wasm_bindgen_test]
fn segment_bidi() {
    let ju = Judou::new();
    let words = ju.segment("我们喜欢北京烤鸭", "bidi");
    assert!(!words.is_empty());
}

#[wasm_bindgen_test]
fn to_simplified() {
    let ju = Judou::new();
    let result = ju.to_simplified("記憶體容量");
    assert!(
        !result.is_empty(),
        "simplified conversion should produce non-empty output"
    );
}

#[wasm_bindgen_test]
fn to_traditional() {
    let ju = Judou::new();
    let result = ju.to_traditional("内存容量");
    assert!(
        !result.is_empty(),
        "traditional conversion should produce non-empty output"
    );
}

#[wasm_bindgen_test]
fn pinyin_tone_mark() {
    let ju = Judou::new();
    let py = ju.pinyin("中国人", "tone-mark");
    assert_eq!(py.len(), 3, "should have one pinyin per character");
}

#[wasm_bindgen_test]
fn pinyin_plain() {
    let ju = Judou::new();
    let py = ju.pinyin("中国人", "plain");
    assert_eq!(py.len(), 3);
    for s in &py {
        assert!(
            s.chars().all(|c| c.is_ascii_alphabetic()),
            "plain pinyin should be ASCII-only, got: {s}"
        );
    }
}
