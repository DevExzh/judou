//! Segmentation: `Judou::segment`, `Judou::tokenize`, every `SegmentMode`,
//! and `SegmentOptions { use_hmm }`.
//!
//! Run with: `cargo run --example segment -p judou-core`

use judou_core::{Judou, SegmentMode, SegmentOptions};

fn main() {
    let ju = Judou::new();
    let input = "我们喜欢北京烤鸭";

    for mode in [
        SegmentMode::Dag,
        SegmentMode::Forward,
        SegmentMode::Reverse,
        SegmentMode::Bidirectional,
        SegmentMode::CutForSearch,
        SegmentMode::Full,
    ] {
        let words = ju.segment(input, mode);
        println!("{mode:?}: {:?}", words);
    }

    // `tokenize` gives byte offsets you can use to highlight the original.
    let tokens = ju.tokenize(input, SegmentMode::Dag);
    for t in &tokens {
        println!("  [{:>2}..{:<2}] {}", t.start, t.end, t.text);
    }

    // `SegmentOptions` lets you disable the HMM OOV merge pass (jieba's HMM=False).
    let opts = SegmentOptions::default()
        .with_mode(SegmentMode::Dag)
        .with_hmm(false);
    let no_hmm = ju.segment_with(input, &opts);
    println!("Dag, HMM off: {:?}", no_hmm);

    // Invariant: DAG segmentation is a partition of the input byte stream.
    let dag_words = ju.segment(input, SegmentMode::Dag);
    assert_eq!(dag_words.concat(), input);
    assert!(!dag_words.is_empty());

    // Invariant: tokens carry correct byte offsets.
    let sum_spans: usize = tokens.iter().map(|t| t.end - t.start).sum();
    assert_eq!(sum_spans, input.len());
}
