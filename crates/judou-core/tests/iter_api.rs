use judou_core::{Judou, SegmentMode};

#[test]
fn segment_iter_matches_segment() {
    let ju = Judou::new();
    let input = "我们喜欢北京烤鸭";
    let eager = ju.segment(input, SegmentMode::Dag);
    let lazy: Vec<&str> = ju.segment_iter(input, SegmentMode::Dag).collect();
    assert_eq!(eager, lazy);
}

#[test]
fn tokenize_iter_matches_tokenize() {
    let ju = Judou::new();
    let input = "中国人民银行";
    let eager = ju.tokenize(input, SegmentMode::Dag);
    let lazy: Vec<_> = ju.tokenize_iter(input, SegmentMode::Dag).collect();
    assert_eq!(eager.len(), lazy.len());
    for (a, b) in eager.iter().zip(lazy.iter()) {
        assert_eq!(a.text, b.text);
        assert_eq!(a.start, b.start);
        assert_eq!(a.end, b.end);
    }
}

#[test]
fn segment_iter_is_lazy_take() {
    let ju = Judou::new();
    let v: Vec<&str> = ju
        .segment_iter("我们喜欢北京烤鸭", SegmentMode::Dag)
        .take(2)
        .collect();
    assert_eq!(v.len(), 2);
}
