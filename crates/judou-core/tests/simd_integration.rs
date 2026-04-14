//! Integration tests for the SIMD scanner dispatch layer.
//!
//! These tests exercise the public API from outside the crate, verifying
//! that the dispatch layer works end-to-end on whatever hardware the tests
//! run on.

use judou_core::simd;
use judou_core::simd::scalar::{CJK_BASE, CJK_TABLE_LEN};

#[test]
fn detected_level_is_printed() {
    let level = simd::detected_level();
    println!("Integration test: detected SIMD level = {level}");
}

// -----------------------------------------------------------------------
//  ascii_skip
// -----------------------------------------------------------------------

#[test]
fn ascii_skip_all_ascii_long() {
    let input = vec![b'Q'; 1024];
    assert_eq!(simd::ascii_skip(&input), 1024);
}

#[test]
fn ascii_skip_non_ascii_at_every_alignment() {
    // Place a non-ASCII byte at every possible offset in a 128-byte buffer
    // to exercise all SIMD tail / alignment paths.
    for pos in 0..128 {
        let mut buf = vec![b'A'; 128];
        buf[pos] = 0xE4;
        assert_eq!(
            simd::ascii_skip(&buf),
            pos,
            "failed at position {pos}"
        );
    }
}

// -----------------------------------------------------------------------
//  cjk_classify
// -----------------------------------------------------------------------

#[test]
fn cjk_classify_realistic_sentence() {
    // All CJK, every character is 3 bytes.
    let s = "\u{6211}\u{4EEC}\u{559C}\u{6B22}\u{5317}\u{4EAC}\u{70E4}\u{9E2D}".as_bytes();
    let mask = simd::cjk_classify(s);

    // Lead bytes are at positions 0, 3, 6, 9, 12, 15, 18, 21.
    let expected: u64 = (0..8).map(|i| 1u64 << (i * 3)).sum();
    assert_eq!(mask, expected);
}

#[test]
fn cjk_classify_empty() {
    assert_eq!(simd::cjk_classify(b""), 0);
}

// -----------------------------------------------------------------------
//  bulk_map
// -----------------------------------------------------------------------

#[test]
fn bulk_map_round_trip() {
    // Create an identity+1 table, map a range of CJK codepoints, verify.
    let table: Vec<u32> = (0..CJK_TABLE_LEN as u32)
        .map(|i| CJK_BASE + i + 1)
        .collect();

    let cps: Vec<u32> = (CJK_BASE..CJK_BASE + 100).collect();
    let mut out = vec![0u32; cps.len()];
    simd::bulk_map(&cps, &table, &mut out);

    for (i, &cp) in cps.iter().enumerate() {
        assert_eq!(out[i], cp + 1, "mismatch at codepoint U+{cp:04X}");
    }
}

#[test]
#[should_panic(expected = "table must have at least")]
fn bulk_map_panics_on_small_table() {
    let table = vec![0u32; 10]; // way too small
    let cps = [0x4E00u32];
    let mut out = [0u32; 1];
    simd::bulk_map(&cps, &table, &mut out);
}

#[test]
#[should_panic(expected = "output buffer too small")]
fn bulk_map_panics_on_small_output() {
    let table = vec![0u32; CJK_TABLE_LEN];
    let cps = [0x4E00u32, 0x4E01];
    let mut out = [0u32; 1]; // too small
    simd::bulk_map(&cps, &table, &mut out);
}

// -----------------------------------------------------------------------
//  pinyin_gather
// -----------------------------------------------------------------------

#[test]
fn pinyin_gather_round_trip() {
    let table: Vec<u16> = (0..CJK_TABLE_LEN as u16).collect();
    let cps: Vec<u32> = (CJK_BASE..CJK_BASE + 50).collect();
    let mut out = vec![0u16; cps.len()];
    simd::pinyin_gather(&cps, &table, &mut out);

    for (i, &cp) in cps.iter().enumerate() {
        assert_eq!(
            out[i],
            (cp - CJK_BASE) as u16,
            "mismatch at codepoint U+{cp:04X}"
        );
    }
}

#[test]
fn pinyin_gather_out_of_range_writes_zero() {
    let table: Vec<u16> = vec![0xFFFF; CJK_TABLE_LEN];
    let cps = [0x41u32, 0x4DFF, 0xA000, 0x10000];
    let mut out = [0xBBu16; 4];
    simd::pinyin_gather(&cps, &table, &mut out);
    assert_eq!(out, [0, 0, 0, 0]);
}
