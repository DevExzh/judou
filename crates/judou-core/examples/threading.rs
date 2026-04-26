//! Sharing a `Judou` handle across threads via `Arc<Judou>`.
//!
//! `Judou` is `Send + Sync`: the dictionary is `&'static` and the
//! segmenter pool is lock-free, so concurrent calls scale near-linearly
//! up to pool capacity without any user-side locking.
//!
//! Run with: `cargo run --example threading -p judou-core`

use std::sync::Arc;
use std::thread;

use judou_core::{Judou, PinyinStyle, SegmentMode};

fn main() {
    let ju = Arc::new(Judou::new());
    let input = "我们喜欢北京烤鸭";

    // Single-threaded reference result.
    let reference_segments = ju.segment(input, SegmentMode::Dag);
    let reference_pinyin = ju.pinyin(input, PinyinStyle::ToneMark);

    // Spawn N worker threads that each reproduce both calls.
    const N: usize = 8;
    let handles: Vec<_> = (0..N)
        .map(|_| {
            let ju = Arc::clone(&ju);
            let input = input.to_owned();
            thread::spawn(move || {
                let segs = ju.segment(&input, SegmentMode::Dag);
                let py = ju.pinyin(&input, PinyinStyle::ToneMark);
                (segs.concat(), py.len())
            })
        })
        .collect();

    for (i, h) in handles.into_iter().enumerate() {
        let (joined, py_len) = h.join().expect("worker panicked");
        println!(
            "thread {i}: joined.len()={}, pinyin slots={}",
            joined.len(),
            py_len
        );
        // Invariant: every thread's segmentation covers the full input.
        assert_eq!(joined, input);
        assert_eq!(py_len, reference_pinyin.len());
    }

    // Static invariant: the reference segmentation is non-empty.
    assert!(!reference_segments.is_empty());
}
