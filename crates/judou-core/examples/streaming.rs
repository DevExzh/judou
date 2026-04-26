//! Streaming segmentation: `Judou::segment_iter` and `Judou::tokenize_iter`
//! with early termination via `.take(n)`.
//!
//! Each iterator holds a pooled `Segmenter` guard that returns to the pool
//! on drop, so sequential iterators reuse one pool slot.
//!
//! Run with: `cargo run --example streaming -p judou-core`

use judou_core::{Judou, SegmentMode};

fn main() {
    let ju = Judou::new();
    let input = "我们喜欢北京烤鸭和上海小笼包";

    // Take only the first 3 words.
    let first3: Vec<&str> = ju.segment_iter(input, SegmentMode::Dag).take(3).collect();
    println!("first 3 segments: {:?}", first3);

    // tokenize_iter yields Token<'_> with byte offsets.
    let tokens: Vec<_> = ju.tokenize_iter(input, SegmentMode::Dag).collect();
    for t in &tokens {
        println!("  [{:>2}..{:<2}] {}", t.start, t.end, t.text);
    }

    // Run a second iterator back-to-back. The first iterator's pool guard
    // was dropped on collect, so the segmenter is back in the pool.
    let again: Vec<&str> = ju.segment_iter(input, SegmentMode::Dag).collect();
    assert_eq!(again.concat(), input);

    // Invariant: .take(3) returned at most 3 items.
    assert!(first3.len() <= 3);
    // Invariant: full iteration recovers the input.
    assert_eq!(
        ju.segment_iter(input, SegmentMode::Dag)
            .collect::<Vec<_>>()
            .concat(),
        input
    );
}
