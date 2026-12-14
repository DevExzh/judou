//! Byte-exact regression tests across the public output APIs.
//!
//! `public_outputs_match_golden_fingerprints` computes FNV-64 fingerprints
//! (see `benches/support/golden.rs`) of:
//!
//! * `Judou::segment` and a serial `Segmenter` in every `SegmentMode`, and
//!   `Segmenter::segment_with` with the HMM off;
//! * `to_simplified`, `to_traditional`, `ConvertChain` with 3 and 4 steps,
//!   and `Converter::convert_into` appending to a non-empty buffer;
//! * `pinyin` and `pinyin_ref` in all 11 styles, `pinyin_with` /
//!   `pinyin_ref_with` / `pinyin_heteronym_with` with the `v_to_u`,
//!   `neutral_tone_with_five = false` and `strict_initial` flags,
//!   `pinyin_heteronym` in all 11 styles and `pinyin_heteronym_ref`;
//! * pipelines: Dag + conversion + pinyin (every style on some inputs),
//!   pinyin only, conversion only, and non-Dag modes;
//!
//! over the inputs in [`inputs`] (each input's own hash is recorded too),
//! and compares them with `tests/fixtures/golden_outputs.tsv`.
//! `parallel_segment_matches_serial` checks `Judou::segment` against a
//! serial `Segmenter` for the four parallel modes at every worker count.
//!
//! **Run with at least 2 CPUs** (8 to exercise every worker count). With a
//! single CPU, `Judou::segment` never takes its parallel path, so both tests
//! refuse to run unless `JUDOU_GOLDEN_ALLOW_SERIAL=1` is set.
//!
//! Any difference is a behaviour change. If the change is intended (a bug
//! fix), regenerate the fixture and explain the new output in the commit:
//!
//! ```sh
//! JUDOU_BLESS=1 cargo test -p judou-core --test golden_outputs
//! ```
//!
//! The fixture was generated from the unmodified library code of `main`
//! (commit b50d18f).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use judou_core::dict::DictData;
use judou_core::segment::Segmenter;
use judou_core::{Judou, SegmentMode};

#[path = "../benches/support/corpus.rs"]
mod corpus;
#[path = "../benches/support/golden.rs"]
mod golden;

const FIXTURE: &str = include_str!("fixtures/golden_outputs.tsv");
const FIXTURE_PATH: &str = "tests/fixtures/golden_outputs.tsv";

const HEADER: &str = "\
# Golden output fingerprints for tests/golden_outputs.rs.
# Columns: input, api, variant (mode / style), FNV-1a 64 fingerprint.
# Regenerate: JUDOU_BLESS=1 cargo test -p judou-core --test golden_outputs
";

/// Longest prefix of `s` that is at most `max` bytes and ends on a char
/// boundary.
fn prefix(s: &str, max: usize) -> &str {
    let mut end = max.min(s.len());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Repeats `seed` `n` times.
fn rep(seed: &str, n: usize) -> String {
    seed.repeat(n)
}

/// Size above which `Judou::segment` may split its input across worker
/// threads (`PARALLEL_THRESHOLD_BYTES` in `src/segment/parallel.rs`; it was
/// 64 KiB when the fixture was generated and is 32 KiB now).
const PARALLEL_THRESHOLD: usize = 64 * 1024;

/// Fails unless the parallel segmentation path can actually run.
fn require_parallelism() {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    if cpus < 2 && std::env::var_os("JUDOU_GOLDEN_ALLOW_SERIAL").is_none_or(|v| v != "1") {
        panic!(
            "available_parallelism() = {cpus}: Judou::segment would never take its parallel \
             path, so parallel segmentation bugs would go unnoticed. Run this test with at \
             least 2 CPUs (e.g. `taskset -c 2,3`), or set JUDOU_GOLDEN_ALLOW_SERIAL=1 to \
             accept serial-only coverage."
        );
    }
}

/// Inputs that get the pipeline sweep over all 11 pinyin styles.
const PIPELINE_STYLE_INPUTS: &[&str] = &[
    "sandhi",
    "polyphone",
    "golden_fixture",
    "long_phrases",
    "real",
];

/// The test inputs. Sized so the whole test runs in a few seconds in the
/// unoptimised test profile; `real` is over the 64 KiB threshold above
/// which `Judou::segment` splits the input across worker threads.
fn inputs() -> Vec<(&'static str, String)> {
    let real = corpus::real_text(96 * 1024);
    assert!(real.len() > PARALLEL_THRESHOLD);
    // Built from data/convert/st_chars.txt, independently of the library.
    let trad = corpus::naive_traditional(prefix(&real, 32 * 1024));
    vec![
        // Periodic bench seeds.
        ("rep", rep("我们喜欢北京烤鸭和上海小笼包也喜欢广州早茶", 64)),
        (
            "punct",
            rep(
                "我们喜欢北京烤鸭和上海小笼包。也喜欢广州早茶！\
                 这是一段测试数据，用于评估分词器在长文本上的表现。\
                 北京大学位于北京市海淀区。中国科学院是中国最高学术机构？",
                16,
            ),
        ),
        ("mixed", rep("Hello世界test测试foo你好bar数据baz中文", 64)),
        // Tone sandhi of 不 and 一.
        (
            "sandhi",
            rep("不对一样不同一个不是一天不好一年不会一定不要一起", 32)
                + "一一不不，一不一。看一看，想一想，不一会儿，一不小心，第一，一九九一年，不不不。"
                + golden::SANDHI_EXTRA,
        ),
        // Conversion and pinyin phrases longer than four characters.
        ("long_phrases", golden::LONG_PHRASES.to_owned()),
        // Polyphones (行 长 重 为 和 得 着 中 ...).
        (
            "polyphone",
            prefix(
                include_str!("../benches/pgo_training/polyphone_heavy.txt"),
                16 * 1024,
            )
            .to_owned(),
        ),
        (
            "pgo_mixed",
            prefix(include_str!("../benches/pgo_training/mixed.txt"), 16 * 1024).to_owned(),
        ),
        // Hand-written corpus of ASCII/CJK mixing, punctuation, numbers,
        // polyphones and sandhi.
        (
            "golden_fixture",
            prefix(
                &include_str!("fixtures/pinyin_golden_input.txt").replace("\r\n", "\n"),
                32 * 1024,
            )
            .to_owned(),
        ),
        // Edge cases: empty, single characters, non-BMP and unmapped
        // characters, full-width forms, control characters, CRLF.
        ("empty", String::new()),
        ("single_han", "中".to_owned()),
        ("single_ascii", "a".to_owned()),
        (
            "edge",
            "𠀀𪚥😀é\u{0301}\u{3000}ＡＢＣ１２３\u{FEFF}\t\r\n\0〇々ㄅ①Ⅻ﹏～……——「」『』《》\
             中華人民共和國萬歲 臺灣 后来 乾燥 乾隆 頭髮 发展 皇后 理发店"
                .to_owned(),
        ),
        // Non-repetitive running text.
        ("trad", trad),
        ("real_mixed", corpus::real_mixed_text(32 * 1024)),
        ("real", real),
    ]
}

/// Splits a golden line into its key (`input\tapi\tvariant`) and value.
fn split(line: &str) -> (&str, &str) {
    let mut cut = 0;
    for _ in 0..3 {
        cut += line[cut..]
            .find('\t')
            .unwrap_or_else(|| panic!("malformed golden line {line:?}"))
            + 1;
    }
    (&line[..cut - 1], &line[cut..])
}

fn describe(key: &str) -> String {
    let mut parts = key.split('\t');
    let (input, api, variant) = (
        parts.next().unwrap_or(""),
        parts.next().unwrap_or(""),
        parts.next().unwrap_or(""),
    );
    format!("input={input} api={api} variant={variant}")
}

#[test]
fn public_outputs_match_golden_fingerprints() {
    require_parallelism();
    let ju = Judou::new();
    let inputs = inputs();
    let mut actual = golden::golden_lines(&ju, &inputs);
    actual.extend(golden::golden_lines_ext(
        &ju,
        &inputs,
        PIPELINE_STYLE_INPUTS,
    ));

    if std::env::var_os("JUDOU_BLESS").is_some_and(|v| v == "1") {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_PATH);
        let mut text = HEADER.to_owned();
        for line in &actual {
            text.push_str(line);
            text.push('\n');
        }
        std::fs::write(&path, text).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
        eprintln!("blessed {} ({} lines)", path.display(), actual.len());
        return;
    }

    let expected: BTreeMap<&str, &str> = FIXTURE
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(split)
        .collect();
    let got: BTreeMap<&str, &str> = actual.iter().map(|l| split(l)).collect();
    assert_eq!(got.len(), actual.len(), "duplicate golden keys");

    let mut report = String::new();
    let mut failures = 0usize;
    for (key, value) in &got {
        match expected.get(key) {
            Some(want) if want == value => {},
            Some(want) => {
                failures += 1;
                let _ = writeln!(
                    report,
                    "  DIFF    {}\n          expected {want}\n          actual   {value}",
                    describe(key)
                );
            },
            None => {
                failures += 1;
                let _ = writeln!(
                    report,
                    "  EXTRA   {} (not in fixture): {value}",
                    describe(key)
                );
            },
        }
    }
    for key in expected.keys().filter(|k| !got.contains_key(*k)) {
        failures += 1;
        let _ = writeln!(report, "  MISSING {}", describe(key));
    }
    assert!(
        failures == 0,
        "{failures} of {} golden outputs diverged from {FIXTURE_PATH}:\n{report}\n\
         If the change is intended, regenerate with \
         `JUDOU_BLESS=1 cargo test -p judou-core --test golden_outputs` \
         and justify the new output in the commit message.",
        got.len()
    );
}

/// `Judou::segment` must return exactly the serial segmenter's words for
/// the four modes it parallelises, whatever the number of workers. The
/// worker count is `min(ceil(len / 32 KiB), CPUs, 8)` and the library has
/// no knob to force it, so the inputs are padded to exact multiples of
/// 32 KiB. On a machine with fewer than 8 CPUs the larger counts collapse
/// to the CPU count.
#[test]
fn parallel_segment_matches_serial() {
    require_parallelism();
    let mut serial = Segmenter::new(DictData::global());
    let real = corpus::real_text(256 * 1024);
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let modes = [
        ("Dag", SegmentMode::Dag),
        ("Forward", SegmentMode::Forward),
        ("Reverse", SegmentMode::Reverse),
        ("Bidirectional", SegmentMode::Bidirectional),
    ];
    let check = |what: &str, mode_name: &str, input: &str, got: &[&str], expected: &[&str]| {
        if got != expected {
            let first = got
                .iter()
                .zip(expected)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(expected.len()));
            panic!(
                "{what} ({mode_name}) differs from the serial Segmenter on a {}-byte \
                 real-text input ({cpus} CPUs): {} vs {} words, first difference at word \
                 {first}: {:?} vs {:?}",
                input.len(),
                got.len(),
                expected.len(),
                got.get(first),
                expected.get(first)
            );
        }
    };
    // Public API: every thread cap, on inputs above and below the
    // threshold. The internal chunk layout is not assumed.
    for len in [40 * 1024, 100 * 1024, 256 * 1024] {
        let input = prefix(&real, len);
        for (mode_name, mode) in modes {
            let expected: Vec<&str> = serial
                .segment(input, mode)
                .iter()
                .map(|r| &input[r.clone()])
                .collect();
            for threads in [0, 1, 2, 3, 5, 8] {
                let got = Judou::new().with_max_threads(threads).segment(input, mode);
                check(
                    &format!("Judou::segment, {threads} threads"),
                    mode_name,
                    input,
                    &got,
                    &expected,
                );
            }
        }
    }
    // Explicit chunk-count sweep through the internal driver.
    #[cfg(feature = "test-hooks")]
    {
        let input = prefix(&real, 128 * 1024);
        for (mode_name, mode) in modes {
            let expected: Vec<&str> = serial
                .segment(input, mode)
                .iter()
                .map(|r| &input[r.clone()])
                .collect();
            for n_chunks in 2..=48 {
                let min_chunk = input.len() / n_chunks;
                // `None` means the worker pool is busy (the other test may be
                // using it): retry for up to ~10 s.
                let ranges = (0..2000)
                    .find_map(|_| {
                        let r = judou_core::__parallel_test_hooks::segment_parallel_with(
                            input, mode, 4, min_chunk, 64,
                        );
                        if r.is_none() {
                            std::thread::sleep(std::time::Duration::from_millis(5));
                        }
                        r
                    })
                    .expect("the parallel driver never ran");
                let got: Vec<&str> = ranges.into_iter().map(|r| &input[r]).collect();
                check(
                    &format!("{n_chunks} chunks"),
                    mode_name,
                    input,
                    &got,
                    &expected,
                );
            }
        }
    }
}
