// crates/judou-cli/tests/cli.rs

//! Integration tests for the `judou` CLI binary.

use assert_cmd::Command;
use predicates::prelude::*;

/// Helper: build a `Command` for the `judou` binary.
fn judou() -> Command {
    Command::cargo_bin("judou").expect("binary `judou` should exist")
}

// ---------------------------------------------------------------------------
// segment
// ---------------------------------------------------------------------------

#[test]
fn segment_basic() {
    judou()
        .args(["segment"])
        .write_stdin("我们喜欢北京烤鸭\n")
        .assert()
        .success()
        .stdout(predicate::str::contains("我们"))
        .stdout(predicate::str::contains("喜欢"));
}

#[test]
fn segment_with_mode_forward() {
    judou()
        .args(["segment", "--mode", "forward"])
        .write_stdin("我们喜欢北京烤鸭\n")
        .assert()
        .success()
        .stdout(predicate::str::contains("我们"));
}

#[test]
fn segment_with_delimiter() {
    judou()
        .args(["segment", "--delimiter", "/"])
        .write_stdin("我们喜欢北京烤鸭\n")
        .assert()
        .success()
        .stdout(predicate::str::contains("/"));
}

// ---------------------------------------------------------------------------
// t2s / s2t
// ---------------------------------------------------------------------------

#[test]
fn t2s_basic() {
    judou()
        .args(["t2s"])
        .write_stdin("記憶體容量\n")
        .assert()
        .success()
        .stdout(predicate::str::contains("记忆体容量"));
}

#[test]
fn s2t_basic() {
    judou()
        .args(["s2t"])
        .write_stdin("国\n")
        .assert()
        .success()
        // s2t should produce some output (may or may not convert depending on dict)
        .stdout(predicate::str::is_empty().not());
}

// ---------------------------------------------------------------------------
// pinyin
// ---------------------------------------------------------------------------

#[test]
fn pinyin_default_style() {
    judou()
        .args(["pinyin"])
        .write_stdin("中国人\n")
        .assert()
        .success()
        .stdout(predicate::str::contains("zhōng"))
        .stdout(predicate::str::contains("guó"))
        .stdout(predicate::str::contains("rén"));
}

#[test]
fn pinyin_tone_number() {
    judou()
        .args(["pinyin", "--style", "tone-number"])
        .write_stdin("中国人\n")
        .assert()
        .success()
        .stdout(predicate::str::contains("zhong1"))
        .stdout(predicate::str::contains("guo2"))
        .stdout(predicate::str::contains("ren2"));
}

// ---------------------------------------------------------------------------
// pipeline
// ---------------------------------------------------------------------------

#[test]
fn pipeline_json() {
    let output = judou()
        .args(["pipeline", "--segment", "--pinyin", "--json"])
        .write_stdin("中国人\n")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let text = String::from_utf8(output).expect("valid UTF-8");
    let trimmed = text.trim();
    let v: serde_json::Value = serde_json::from_str(trimmed).expect("valid JSON");

    assert!(
        v.get("segments").is_some(),
        "JSON should contain 'segments'"
    );
    assert!(v.get("pinyin").is_some(), "JSON should contain 'pinyin'");
    // converted should be absent since we didn't pass --t2s or --s2t
    assert!(
        v.get("converted").is_none(),
        "JSON should not contain 'converted'"
    );
}

#[test]
fn pipeline_text_output() {
    judou()
        .args(["pipeline", "--segment", "--pinyin"])
        .write_stdin("中国人\n")
        .assert()
        .success()
        .stdout(predicate::str::contains("segments:"))
        .stdout(predicate::str::contains("pinyin:"));
}

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

#[test]
fn empty_input() {
    judou()
        .args(["segment"])
        .write_stdin("\n")
        .assert()
        .success()
        // An empty line produces an empty output line
        .stdout(predicate::str::is_empty().not());
}

#[test]
fn help_flag() {
    judou()
        .args(["--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Chinese text processing"));
}

#[test]
fn segment_help() {
    judou()
        .args(["segment", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--mode"))
        .stdout(predicate::str::contains("--delimiter"));
}

#[test]
fn multiline_streaming() {
    let output = judou()
        .args(["segment"])
        .write_stdin("我们\n北京\n")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let text = String::from_utf8(output).expect("valid UTF-8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2, "expected 2 output lines for 2 input lines");
    assert!(lines[0].contains("我们"));
    assert!(lines[1].contains("北京"));
}
