//! PGO training harness. Not a criterion bench; runs once per invocation
//! and exits. Exercises every PinyinStyle on every committed training
//! corpus file so `-Cprofile-generate` captures all hot paths.
//!
//! Gated behind the `pgo-training` feature so `cargo bench` never picks
//! this up accidentally.

use std::fs;
use std::path::PathBuf;

use judou_core::{Judou, PinyinStyle, SegmentMode};

const STYLES: &[PinyinStyle] = &[
    PinyinStyle::Plain,
    PinyinStyle::ToneMark,
    PinyinStyle::ToneNumber,
    PinyinStyle::ToneNumberInline,
    PinyinStyle::Initial,
    PinyinStyle::FirstLetter,
    PinyinStyle::Final,
    PinyinStyle::FinalPlain,
    PinyinStyle::FinalToneNumber,
    PinyinStyle::Bopomofo,
    PinyinStyle::BopomofoFirst,
];

const CORPUS_FILES: &[&str] = &[
    "cjk_1mib.txt",
    "short_10k.txt",
    "mixed.txt",
    "polyphone_heavy.txt",
];

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benches")
        .join("pgo_training")
}

fn main() {
    let ju = Judou::new();
    let dir = corpus_dir();
    for name in CORPUS_FILES {
        let path = dir.join(name);
        let input =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {path:?}: {e}"));
        // Exercise segmentation + simplified/traditional so profile data
        // covers the supporting hot paths the pipeline shares.
        for _ in 0..2 {
            let _ = ju.segment(&input, SegmentMode::Dag);
        }
        let _ = ju.to_simplified(&input);
        let _ = ju.to_traditional(&input);
        // Exercise every pinyin style on every corpus file. Plain runs
        // three extra times so the SIMD-dispatched borrowed path
        // dominates the collected profile.
        for &style in STYLES {
            let reps = if matches!(style, PinyinStyle::Plain) {
                4
            } else {
                1
            };
            for _ in 0..reps {
                let out = ju.pinyin(&input, style);
                // Prevent the optimiser from discarding the work before
                // profile data is written.
                std::hint::black_box(&out);
                let out_ref = ju.pinyin_ref(&input, style);
                std::hint::black_box(&out_ref);
            }
        }
    }
}
