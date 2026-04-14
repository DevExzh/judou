use judou_core::{Judou, PinyinStyle, SegmentMode};

#[test]
fn segment_dag_basic() {
    let ju = Judou::new();
    let words = ju.segment("我们喜欢北京烤鸭", SegmentMode::Dag);
    assert!(!words.is_empty());
    let joined: String = words.into_iter().collect();
    assert_eq!(joined, "我们喜欢北京烤鸭");
}

#[test]
fn segment_all_modes() {
    let ju = Judou::new();
    let input = "我们喜欢北京烤鸭";
    for mode in [
        SegmentMode::Dag,
        SegmentMode::Forward,
        SegmentMode::Reverse,
        SegmentMode::Bidirectional,
    ] {
        let words = ju.segment(input, mode);
        let joined: String = words.into_iter().collect();
        assert_eq!(joined, input, "mode {:?} failed", mode);
    }
}

#[test]
fn to_simplified_basic() {
    let ju = Judou::new();
    let result = ju.to_simplified("國");
    assert_eq!(result, "国");
}

#[test]
fn to_traditional_basic() {
    let ju = Judou::new();
    let result = ju.to_traditional("国");
    assert!(!result.is_empty());
}

#[test]
fn pinyin_tone_mark() {
    let ju = Judou::new();
    let result = ju.pinyin("中国人", PinyinStyle::ToneMark);
    assert_eq!(result.len(), 3);
    for s in &result {
        assert!(!s.is_empty());
    }
}

#[test]
fn pinyin_tone_number() {
    let ju = Judou::new();
    let result = ju.pinyin("中国", PinyinStyle::ToneNumber);
    assert_eq!(result.len(), 2);
    for s in &result {
        assert!(s.chars().any(|c| c.is_ascii_digit()));
    }
}

#[test]
fn pinyin_plain() {
    let ju = Judou::new();
    let result = ju.pinyin("中", PinyinStyle::Plain);
    assert_eq!(result.len(), 1);
    assert!(
        result[0]
            .chars()
            .all(|c| c.is_ascii_alphabetic() || c == 'ü')
    );
}

#[test]
fn pipeline_full() {
    let ju = Judou::new();
    let result = ju
        .pipeline("我們喜歡聽音樂")
        .segment(SegmentMode::Dag)
        .to_simplified()
        .pinyin(PinyinStyle::ToneMark)
        .run();

    assert!(result.segments().is_some());
    assert!(result.converted().is_some());
    assert!(result.pinyin().is_some());
}

#[test]
fn empty_input() {
    let ju = Judou::new();
    assert!(ju.segment("", SegmentMode::Dag).is_empty());
    assert_eq!(ju.to_simplified(""), "");
    assert_eq!(ju.to_traditional(""), "");
    assert!(ju.pinyin("", PinyinStyle::ToneMark).is_empty());
}

#[test]
fn ascii_passthrough() {
    let ju = Judou::new();
    assert_eq!(ju.to_simplified("Hello World"), "Hello World");
    assert_eq!(ju.to_traditional("Hello World"), "Hello World");
}

#[test]
fn mixed_ascii_cjk() {
    let ju = Judou::new();
    let words = ju.segment("Hello世界abc你好", SegmentMode::Dag);
    let joined: String = words.into_iter().collect();
    assert_eq!(joined, "Hello世界abc你好");
}

#[test]
fn judou_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Judou>();
}

#[test]
fn judou_default() {
    let ju = Judou::default();
    let words = ju.segment("测试", SegmentMode::Dag);
    assert!(!words.is_empty());
}
