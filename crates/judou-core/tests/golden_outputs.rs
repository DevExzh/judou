//! Byte-exact regression test across the public output APIs.
//!
//! Computes FNV-64 fingerprints (see `benches/support/golden.rs`) of
//! `Judou::segment` and a serial `Segmenter` in every `SegmentMode`,
//! `Segmenter::segment_with` with the HMM off, `to_simplified`,
//! `to_traditional`, `pinyin` and `pinyin_ref` in all 11 styles,
//! `pinyin_heteronym` and three pipeline variants, over the inputs in
//! [`inputs`], and compares them with `tests/fixtures/golden_outputs.tsv`.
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

use judou_core::Judou;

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

/// The test inputs. Sized so the whole test runs in a few seconds in the
/// unoptimised test profile; `real` is well over the 64 KiB threshold above
/// which `Judou::segment` splits the input across worker threads.
fn inputs(ju: &Judou) -> Vec<(&'static str, String)> {
    let real = corpus::real_text(192 * 1024);
    let trad = ju.to_traditional(prefix(&real, 64 * 1024));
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
                + "一一不不，一不一。看一看，想一想，不一会儿，一不小心，第一，一九九一年，不不不。",
        ),
        // Polyphones (行 长 重 为 和 得 着 中 ...).
        (
            "polyphone",
            prefix(
                include_str!("../benches/pgo_training/polyphone_heavy.txt"),
                32 * 1024,
            )
            .to_owned(),
        ),
        (
            "pgo_mixed",
            prefix(include_str!("../benches/pgo_training/mixed.txt"), 32 * 1024).to_owned(),
        ),
        // Hand-written corpus of ASCII/CJK mixing, punctuation, numbers,
        // polyphones and sandhi.
        (
            "golden_fixture",
            prefix(
                &include_str!("fixtures/pinyin_golden_input.txt").replace("\r\n", "\n"),
                64 * 1024,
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
        ("real_mixed", corpus::real_mixed_text(64 * 1024)),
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
    let ju = Judou::new();
    let actual = golden::golden_lines(&ju, &inputs(&ju));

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
