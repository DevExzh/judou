//! Fused pipeline: `Judou::pipeline(...).segment(..).to_simplified().pinyin(..).run()`.
//!
//! Run with: `cargo run --example pipeline -p judou-core`

use judou_core::{Judou, PinyinStyle, SegmentMode};

fn main() {
    let ju = Judou::new();
    let input = "我們喜歡聽音樂";

    let result = ju
        .pipeline(input)
        .segment(SegmentMode::Dag)
        .to_simplified()
        .pinyin(PinyinStyle::ToneMark)
        .run();

    if let Some(segs) = result.segment_strs() {
        println!("segments: {:?}", segs);
    }
    if let Some(conv) = result.converted() {
        println!("converted: {conv}");
    }
    if let Some(py) = result.pinyin() {
        println!("pinyin: {:?}", py);
    }

    // Invariant: all three stages produced output.
    assert!(result.segment_strs().is_some());
    assert!(result.converted().is_some());
    assert!(result.pinyin().is_some());
    assert_eq!(result.pinyin_style(), Some(PinyinStyle::ToneMark));
}
