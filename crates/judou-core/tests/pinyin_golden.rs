use judou_core::{Judou, PinyinOptions, PinyinStyle};
use std::collections::BTreeMap;

const INPUT_RAW: &str = include_str!("fixtures/pinyin_golden_input.txt");
const EXPECTED: &str = include_str!("fixtures/pinyin_golden_expected.json");

/// Normalised view of the input fixture. `include_str!` returns the file
/// verbatim, so on Windows checkouts where git's autocrlf has rewritten
/// the corpus to CRLF the engine would pass `\r\n` through and disagree
/// with the LF-only baseline embedded in the expected JSON. Keeping the
/// normalisation in one place lets the test stay platform-independent.
fn input() -> String {
    INPUT_RAW.replace("\r\n", "\n")
}

fn styles() -> &'static [PinyinStyle] {
    use PinyinStyle::*;
    &[
        Plain,
        ToneMark,
        ToneNumber,
        ToneNumberInline,
        Initial,
        FirstLetter,
        Final,
        FinalPlain,
        FinalToneNumber,
        Bopomofo,
        BopomofoFirst,
    ]
}

fn flag_variants() -> Vec<(&'static str, PinyinOptions)> {
    vec![
        (
            "Plain_vtou",
            PinyinOptions {
                style: PinyinStyle::Plain,
                v_to_u: true,
                ..Default::default()
            },
        ),
        (
            "Initial_strict",
            PinyinOptions {
                style: PinyinStyle::Initial,
                strict_initial: true,
                ..Default::default()
            },
        ),
        (
            "FirstLetter_strict",
            PinyinOptions {
                style: PinyinStyle::FirstLetter,
                strict_initial: true,
                ..Default::default()
            },
        ),
        (
            "ToneNumber_n5",
            PinyinOptions {
                style: PinyinStyle::ToneNumber,
                neutral_tone_with_five: true,
                ..Default::default()
            },
        ),
        (
            "ToneNumberInline_n5",
            PinyinOptions {
                style: PinyinStyle::ToneNumberInline,
                neutral_tone_with_five: true,
                ..Default::default()
            },
        ),
    ]
}

fn produce() -> BTreeMap<String, String> {
    let ju = Judou::new();
    let input = input();
    let mut got: BTreeMap<String, String> = BTreeMap::new();
    for &style in styles() {
        got.insert(format!("{style:?}"), ju.pinyin(&input, style).join(" "));
    }
    for (key, opts) in flag_variants() {
        got.insert(key.to_string(), ju.pinyin_with(&input, &opts).join(" "));
    }
    got
}

fn first_diff(a: &str, b: &str) -> Option<(usize, String, String)> {
    let len = a.len().min(b.len());
    for (i, (x, y)) in a.bytes().zip(b.bytes()).take(len).enumerate() {
        if x != y {
            let start = i.saturating_sub(16);
            let end_a = (i + 16).min(a.len());
            let end_b = (i + 16).min(b.len());
            let got_ctx = String::from_utf8_lossy(&a.as_bytes()[start..end_a]).to_string();
            let exp_ctx = String::from_utf8_lossy(&b.as_bytes()[start..end_b]).to_string();
            return Some((i, got_ctx, exp_ctx));
        }
    }
    if a.len() != b.len() {
        Some((len, format!("len={}", a.len()), format!("len={}", b.len())))
    } else {
        None
    }
}

#[test]
fn golden_corpus_matches() {
    let got = produce();
    let expected: BTreeMap<String, String> =
        serde_json::from_str(EXPECTED).expect("expected.json must be valid JSON");

    for key in expected.keys() {
        assert!(
            got.contains_key(key),
            "variant missing from produced output: {key}"
        );
    }
    for key in got.keys() {
        assert!(
            expected.contains_key(key),
            "unexpected variant in produced output: {key}"
        );
    }
    for (k, exp) in &expected {
        let gv = &got[k];
        if let Some((offset, got_ctx, exp_ctx)) = first_diff(gv, exp) {
            panic!(
                "variant {k} differs at byte {offset}\n  got:      {:?}\n  expected: {:?}",
                got_ctx, exp_ctx
            );
        }
    }
}

#[test]
#[ignore = "one-shot writer; run manually to regenerate the expected JSON baseline"]
fn generate_golden() {
    let got = produce();
    let json = serde_json::to_string_pretty(&got).unwrap();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("pinyin_golden_expected.json");
    std::fs::write(&path, json).expect("write expected.json");
}
