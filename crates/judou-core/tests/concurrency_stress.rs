// crates/judou-core/tests/concurrency_stress.rs
//
// Concurrency stress tests for the lock-free SegmenterPool introduced
// in v0.2. Spawns many threads contending on a single `Judou` handle
// and asserts correctness, absence of deadlock, and panic-safety of
// the pool guard's Drop.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use judou_core::{Judou, PinyinStyle, SegmentMode};

const MODES: &[SegmentMode] = &[
    SegmentMode::Dag,
    SegmentMode::Forward,
    SegmentMode::Reverse,
    SegmentMode::Bidirectional,
    SegmentMode::CutForSearch,
];

const SHORT_INPUTS: &[&str] = &[
    "我们喜欢北京烤鸭",
    "中国人民银行",
    "記憶體容量",
    "hello world",
    "Rust 是 systems 语言。",
    "自然语言处理",
];

const LONG_INPUT: &str = "在信息爆炸的时代,自然语言处理技术的快速发展使得机器能够理解和生成人类语言,\
从机器翻译、语音识别到智能问答、情感分析,人工智能正在深刻地改变着人们的生产和生活方式。\
Rust 是一门赋予每个人构建可靠且高效软件能力的语言,zero-cost abstractions + memory safety。\
中国科学院计算技术研究所位于北京市海淀区中关村科学城。我们喜欢北京烤鸭和上海小笼包。";

fn build_inputs() -> Vec<String> {
    let mut v: Vec<String> = SHORT_INPUTS.iter().map(|s| s.to_string()).collect();
    v.push(LONG_INPUT.to_string());
    v.push(SHORT_INPUTS.concat());
    v.push(LONG_INPUT.repeat(2));
    v
}

/// 32 threads x 1000 calls, round-robin across all 5 modes.
#[test]
fn stress_segment_32_threads_round_robin_modes() {
    let ju = Arc::new(Judou::new());
    let inputs = Arc::new(build_inputs());

    let oracle: Vec<Vec<Vec<String>>> = inputs
        .iter()
        .map(|s| {
            MODES
                .iter()
                .map(|&m| {
                    ju.segment(s, m)
                        .iter()
                        .map(|x| x.to_string())
                        .collect()
                })
                .collect()
        })
        .collect();
    let oracle = Arc::new(oracle);

    let handles: Vec<_> = (0..32usize)
        .map(|tid| {
            let j = Arc::clone(&ju);
            let inputs = Arc::clone(&inputs);
            let oracle = Arc::clone(&oracle);
            thread::spawn(move || {
                for i in 0..1000usize {
                    let input_idx = (tid.wrapping_mul(7).wrapping_add(i)) % inputs.len();
                    let mode_idx = i % MODES.len();
                    let input = &inputs[input_idx];
                    let mode = MODES[mode_idx];
                    let got: Vec<String> = j
                        .segment(input, mode)
                        .iter()
                        .map(|x| x.to_string())
                        .collect();
                    assert_eq!(
                        got, oracle[input_idx][mode_idx],
                        "mismatch tid={} i={} mode={:?}",
                        tid, i, mode
                    );
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("segment thread panicked");
    }
}

/// 16 threads x 500 calls of pinyin_ref(ToneMark) on short + long CJK.
#[test]
fn stress_pinyin_ref_16_threads() {
    let ju = Arc::new(Judou::new());
    let inputs = Arc::new(build_inputs());

    let oracle: Vec<Vec<String>> = inputs
        .iter()
        .map(|s| {
            ju.pinyin_ref(s, PinyinStyle::ToneMark)
                .into_iter()
                .map(|syl| syl.into_owned())
                .collect()
        })
        .collect();
    let oracle = Arc::new(oracle);

    let handles: Vec<_> = (0..16usize)
        .map(|tid| {
            let j = Arc::clone(&ju);
            let inputs = Arc::clone(&inputs);
            let oracle = Arc::clone(&oracle);
            thread::spawn(move || {
                for i in 0..500usize {
                    let idx = (tid * 31 + i * 13) % inputs.len();
                    let input = &inputs[idx];
                    let got: Vec<String> = j
                        .pinyin_ref(input, PinyinStyle::ToneMark)
                        .into_iter()
                        .map(|syl| syl.into_owned())
                        .collect();
                    assert_eq!(got, oracle[idx], "pinyin mismatch tid={} i={}", tid, i);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("pinyin thread panicked");
    }
}

/// 8 threads x 100 calls of pipeline().segment().to_simplified().pinyin().run()
#[test]
fn stress_pipeline_8_threads() {
    let ju = Arc::new(Judou::new());
    let inputs = Arc::new(build_inputs());

    let oracle: Vec<(Vec<String>, String, Vec<String>)> = inputs
        .iter()
        .map(|s| {
            let r = ju
                .pipeline(s)
                .segment(SegmentMode::Dag)
                .to_simplified()
                .pinyin(PinyinStyle::ToneMark)
                .run();
            let segs: Vec<String> = r
                .segment_strs()
                .unwrap()
                .iter()
                .map(|x| x.to_string())
                .collect();
            let conv = r.converted().unwrap().to_string();
            let py: Vec<String> = r.pinyin().unwrap().to_vec();
            (segs, conv, py)
        })
        .collect();
    let oracle = Arc::new(oracle);

    let handles: Vec<_> = (0..8usize)
        .map(|tid| {
            let j = Arc::clone(&ju);
            let inputs = Arc::clone(&inputs);
            let oracle = Arc::clone(&oracle);
            thread::spawn(move || {
                for i in 0..100usize {
                    let idx = (tid * 5 + i * 3) % inputs.len();
                    let input = &inputs[idx];
                    let r = j
                        .pipeline(input)
                        .segment(SegmentMode::Dag)
                        .to_simplified()
                        .pinyin(PinyinStyle::ToneMark)
                        .run();
                    let segs: Vec<String> = r
                        .segment_strs()
                        .unwrap()
                        .iter()
                        .map(|x| x.to_string())
                        .collect();
                    let conv = r.converted().unwrap().to_string();
                    let py: Vec<String> = r.pinyin().unwrap().to_vec();
                    let (eseg, econv, epy) = &oracle[idx];
                    assert_eq!(&segs, eseg, "pipeline segs mismatch tid={} i={}", tid, i);
                    assert_eq!(&conv, econv, "pipeline conv mismatch tid={} i={}", tid, i);
                    assert_eq!(&py, epy, "pipeline pinyin mismatch tid={} i={}", tid, i);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("pipeline thread panicked");
    }
}

/// Interleave segment_iter (holds a pool guard for the iterator's
/// lifetime) with plain segment() calls from other threads.
#[test]
fn stress_segment_iter_interleaved_with_segment() {
    let ju = Arc::new(Judou::new());
    let inputs = Arc::new(build_inputs());
    let iter_ok = Arc::new(AtomicUsize::new(0));
    let seg_ok = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();

    for tid in 0..8usize {
        let j = Arc::clone(&ju);
        let inputs = Arc::clone(&inputs);
        let counter = Arc::clone(&iter_ok);
        handles.push(thread::spawn(move || {
            for i in 0..200usize {
                let idx = (tid * 11 + i) % inputs.len();
                let input = &inputs[idx];
                if i % 3 == 0 {
                    let collected: Vec<String> = j
                        .segment_iter(input, SegmentMode::Dag)
                        .take(3)
                        .map(|s| s.to_string())
                        .collect();
                    assert!(collected.len() <= 3);
                } else {
                    let collected: Vec<String> = j
                        .segment_iter(input, SegmentMode::Dag)
                        .map(|s| s.to_string())
                        .collect();
                    let oracle: Vec<String> = j
                        .segment(input, SegmentMode::Dag)
                        .iter()
                        .map(|x| x.to_string())
                        .collect();
                    assert_eq!(collected, oracle);
                }
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    for tid in 0..16usize {
        let j = Arc::clone(&ju);
        let inputs = Arc::clone(&inputs);
        let counter = Arc::clone(&seg_ok);
        handles.push(thread::spawn(move || {
            for i in 0..400usize {
                let idx = (tid * 7 + i) % inputs.len();
                let input = &inputs[idx];
                let mode = MODES[i % MODES.len()];
                let got = j.segment(input, mode);
                assert!(!got.is_empty() || input.is_empty());
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    for h in handles {
        h.join().expect("interleaved thread panicked");
    }

    assert_eq!(iter_ok.load(Ordering::Relaxed), 8 * 200);
    assert_eq!(seg_ok.load(Ordering::Relaxed), 16 * 400);
}

/// Panic in the middle of segmentation must not corrupt the pool.
#[test]
fn stress_panic_recovery_pool_guard_drop_sound() {
    let ju = Arc::new(Judou::new());

    for _ in 0..32 {
        let _ = ju.segment("预热", SegmentMode::Dag);
    }

    let j_panic = Arc::clone(&ju);
    let panic_handle = thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut iter =
                j_panic.segment_iter("我们喜欢北京烤鸭和上海小笼包", SegmentMode::Dag);
            let _ = iter.next();
            panic!("simulated panic with live pool guard");
        }));
        assert!(result.is_err(), "expected panic");
    });
    panic_handle.join().expect("outer wrapper should not panic");

    let handles: Vec<_> = (0..16usize)
        .map(|tid| {
            let j = Arc::clone(&ju);
            thread::spawn(move || {
                for i in 0..200usize {
                    let input = SHORT_INPUTS[(tid + i) % SHORT_INPUTS.len()];
                    if i % 50 == 49 {
                        let j2 = Arc::clone(&j);
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let _v = j2.segment(input, SegmentMode::Dag);
                            panic!("nested panic");
                        }));
                    }
                    let v = j.segment(input, SegmentMode::Dag);
                    assert!(!v.is_empty());
                    let py = j.pinyin_ref(input, PinyinStyle::ToneMark);
                    let _ = py.len();
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("post-panic thread should succeed");
    }

    let out = ju.segment("中国人民银行", SegmentMode::Dag);
    assert!(!out.is_empty());
}
