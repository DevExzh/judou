// crates/judou-core/tests/concurrency.rs

use std::sync::Arc;
use std::thread;

use judou_core::{Judou, PinyinStyle, SegmentMode};

const INPUTS: &[&str] = &[
    "我们喜欢北京烤鸭",
    "中国人民银行",
    "記憶體容量",
    "hello world",
    "Rust 是 systems 语言。",
];

#[test]
fn threaded_stress_matches_single_threaded() {
    let ju = Arc::new(Judou::new());

    // Single-threaded oracle
    let oracle_seg: Vec<Vec<String>> = INPUTS
        .iter()
        .map(|s| {
            ju.segment(s, SegmentMode::Dag)
                .iter()
                .map(|x| x.to_string())
                .collect()
        })
        .collect();
    let oracle_py: Vec<Vec<String>> = INPUTS
        .iter()
        .map(|s| {
            ju.pinyin(s, PinyinStyle::ToneMark)
                .into_iter()
                .map(|c| c.into_owned())
                .collect()
        })
        .collect();

    let handles: Vec<_> = (0..16)
        .map(|tid| {
            let j = Arc::clone(&ju);
            let oseg = oracle_seg.clone();
            let opy = oracle_py.clone();
            thread::spawn(move || {
                let mut lcg: u64 = 1 + tid as u64;
                for _ in 0..10_000 {
                    lcg = lcg
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let i = (lcg >> 32) as usize % INPUTS.len();
                    let got: Vec<String> = j
                        .segment(INPUTS[i], SegmentMode::Dag)
                        .iter()
                        .map(|x| x.to_string())
                        .collect();
                    assert_eq!(got, oseg[i]);
                    let got_py: Vec<String> = j
                        .pinyin_ref(INPUTS[i], PinyinStyle::ToneMark)
                        .into_iter()
                        .map(|s| s.into_owned())
                        .collect();
                    assert_eq!(got_py, opy[i]);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn panic_in_segment_preserves_pool() {
    // Pool is private; use a catch_unwind around a simulated panic in a
    // user closure to assert Judou itself is still usable afterward.
    let ju = Arc::new(Judou::new());
    let j = Arc::clone(&ju);
    let _ = std::panic::catch_unwind(move || {
        let _v = j.segment("中国人", SegmentMode::Dag);
        panic!("simulated");
    });
    // Still works after panic.
    let out = ju.segment("中国人", SegmentMode::Dag);
    assert!(!out.is_empty());
}
