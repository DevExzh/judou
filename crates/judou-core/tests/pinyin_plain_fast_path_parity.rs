//! Stage 1 parity gate for the new `convert_raw_plain_fast_path`.

use judou_core::PinyinStyle;
use judou_core::dict::DictData;
use judou_core::pinyin::{PinyinConverter, PinyinOptions};

fn assert_parity(label: &str, input: &str) {
    let conv = PinyinConverter::new(DictData::global());
    let fast = conv.convert_with(input, &PinyinOptions::with_style(PinyinStyle::Plain));
    let reference = judou_core::pinyin::gather::convert_plain_reference_for_test(&conv, input);

    assert_eq!(
        fast.len(),
        reference.len(),
        "{label}: length mismatch ({} vs {})",
        fast.len(),
        reference.len()
    );
    for (i, (f, r)) in fast.iter().zip(reference.iter()).enumerate() {
        assert_eq!(
            f.as_ref(),
            r.as_ref(),
            "{label}: divergence at element {i}: fast={f:?} reference={r:?}"
        );
    }
}

#[test]
fn parity_cjk_1mib_fixture() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/fixtures/cjk_1mib.txt");
    let input = std::fs::read_to_string(path)
        .expect("cjk_1mib.txt fixture must exist for the throughput bench");
    assert_parity("cjk_1mib", &input);
}

#[test]
fn parity_all_polyphone_fixture() {
    let input = "重行长乐少和为难差朝便当着".repeat(2048);
    assert_parity("all_polyphone", &input);
}

#[test]
fn parity_phrase_heavy_fixture() {
    let input = "中国人民共和国北京大学清华大学".repeat(2048);
    assert_parity("phrase_heavy", &input);
}

#[test]
fn parity_mixed_cjk_ascii_fixture() {
    let input = "Hello 世界! 我是 AI, 123 + 你好 = 早上好。\n".repeat(2048);
    assert_parity("mixed_cjk_ascii", &input);
}

#[test]
fn parity_empty_and_ascii_only() {
    assert_parity("empty", "");
    assert_parity("ascii_only", "Hello, world!");
}
