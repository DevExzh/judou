//! Stage 2 parity gate (spec §12): the scalar direct-gather path must
//! produce byte-identical output to the Stage 1 fast path (`convert`
//! with `PinyinStyle::Plain`) on every corpus we ship tests for.

use judou_core::{Judou, PinyinOptions, PinyinStyle};

fn stage1(ju: &Judou, s: &str) -> Vec<String> {
    ju.pinyin(s, PinyinStyle::Plain)
        .into_iter()
        .map(|c| c.into_owned())
        .collect()
}

fn stage2(ju: &Judou, s: &str) -> Vec<String> {
    ju.pinyin_with(s, &PinyinOptions::with_style(PinyinStyle::Plain))
        .into_iter()
        .map(|c| c.into_owned())
        .collect()
}

fn assert_parity(label: &str, s: &str) {
    let ju = Judou::new();
    let a = stage1(&ju, s);
    let b = stage2(&ju, s);
    assert_eq!(
        a, b,
        "[{label}] Stage 1 vs Stage 2 Plain output diverged\n  input = {s:?}\n  stage1 = {a:?}\n  stage2 = {b:?}"
    );
}

#[test]
fn parity_basic_cjk() {
    assert_parity("basic", "中国人民");
    assert_parity("greeting", "你好世界");
    assert_parity("single", "好");
}

#[test]
fn parity_mixed_ascii_cjk() {
    assert_parity("mixed", "Hello 中国 World 烤鸭!");
    assert_parity("ascii-only", "Hello, world!");
    assert_parity("cjk-gap", "不 对");
}

#[test]
fn parity_polyphone_heavy() {
    // 重 (zhong/chong), 长 (chang/zhang), 行 (xing/hang) — polyphonic.
    assert_parity("polyphone", "重复的长度不行");
    assert_parity("yibu-sandhi", "不对不是一个");
    assert_parity("yinhang-bank", "他去银行里存钱");
    assert_parity("xingwei-behavior", "这个行为不对");
    assert_parity("xing-nested", "银行行长");
}

#[test]
fn parity_empty_and_edges() {
    assert_parity("empty", "");
    assert_parity("one-ascii", "a");
    assert_parity("one-cjk", "中");
    assert_parity("combining", "ê\u{0304}");
}

#[test]
fn parity_long_1mib_equivalent() {
    // 256 KiB of CJK (~85 K chars) — smaller than the bench fixture
    // but large enough to exercise scratch reuse + outer-loop paths.
    let chunk = "我们喜欢北京烤鸭中国人民万岁天安门长城黄河长江珠江三峡";
    let big = chunk.repeat(4096);
    assert_parity("1mib-equiv", &big);
}

#[test]
fn parity_all_cjk_block() {
    // Sweep every codepoint currently mapped in the flat table. Uses
    // a coarse stride so the test stays snappy; the invariants test
    // (Task 2.7) exhaustively covers every slot.
    let mut s = String::with_capacity(0x5200 * 3 / 16);
    for offset in (0..0x5200usize).step_by(16) {
        if let Some(c) = char::from_u32(0x4E00 + offset as u32) {
            s.push(c);
        }
    }
    assert_parity("sweep-stride-16", &s);
}
