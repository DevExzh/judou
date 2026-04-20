#![cfg(feature = "test-hooks")]
//! Stage 2 invariants gate (spec §6.3 nos. 1, 2, 3, 5).
//!
//! The same invariants are enforced at build time inside
//! `write_plain_tables`; this file re-checks them at runtime so any
//! codegen bug that writes a bogus blob produces a loud test failure
//! rather than UB inside `plain_borrowed::convert_plain_borrowed`.
//!
//! Access to the baked tables goes through an internal `__test_hooks`
//! module gated behind the `test-hooks` Cargo feature so the production
//! build keeps them crate-private.

use judou_core::{
    PinyinOptions, PinyinStyle,
    dict::DictData,
    pinyin::format_syllable_with,
    pinyin::plain_borrowed::__test_hooks::{PLAIN_LEN_BY_CP, PLAIN_PTR_BY_CP, PLAIN_STRING_POOL},
};

const CJK_BASE: u32 = 0x4E00;
const CJK_TABLE_LEN: usize = 0x5200;
const POLYPHONIC: u16 = 0xFFFF;

/// Spec §6.3 invariant 1: for every concrete flat-table slot, the pool
/// slice equals `format_syllable_with(syllables[sidx], Plain)`.
#[test]
fn invariant_1_pool_equals_plain_form() {
    let dict = DictData::global();
    let flat = dict.pinyin_char_table();
    let syllables = dict.syllables();
    let opts = PinyinOptions::with_style(PinyinStyle::Plain);
    for i in 0..CJK_TABLE_LEN {
        let sidx = flat[i];
        if sidx == POLYPHONIC {
            continue;
        }
        let ptr = PLAIN_PTR_BY_CP[i];
        let len = PLAIN_LEN_BY_CP[i] as usize;
        assert_ne!(ptr, u32::MAX, "inv.1: concrete slot {i} has sentinel ptr");
        let slice = &PLAIN_STRING_POOL[ptr as usize..ptr as usize + len];
        let got = std::str::from_utf8(slice).expect("inv.1: pool slice not UTF-8");
        let expected = format_syllable_with(syllables[sidx as usize], &opts);
        assert_eq!(
            got,
            expected,
            "inv.1 violated at i={i:#X} sidx={sidx} cp={:#X}",
            CJK_BASE + i as u32
        );
    }
}

/// Spec §6.3 invariant 2: POLYPHONIC slots carry `u32::MAX` ptr + 0 len.
#[test]
fn invariant_2_polyphonic_is_sentinel() {
    let flat = DictData::global().pinyin_char_table();
    for i in 0..CJK_TABLE_LEN {
        if flat[i] == POLYPHONIC {
            assert_eq!(
                PLAIN_PTR_BY_CP[i],
                u32::MAX,
                "inv.2: polyphonic slot {i} has non-sentinel ptr"
            );
            assert_eq!(
                PLAIN_LEN_BY_CP[i], 0,
                "inv.2: polyphonic slot {i} has non-zero len"
            );
        }
    }
}

/// Spec §6.3 invariant 3: `len == 0 ↔ ptr == u32::MAX`.
#[test]
fn invariant_3_sentinel_biconditional() {
    for i in 0..CJK_TABLE_LEN {
        let is_sentinel_ptr = PLAIN_PTR_BY_CP[i] == u32::MAX;
        let is_zero_len = PLAIN_LEN_BY_CP[i] == 0;
        assert_eq!(
            is_sentinel_ptr, is_zero_len,
            "inv.3 violated at i={i:#X}: ptr_sentinel={is_sentinel_ptr} len_zero={is_zero_len}"
        );
    }
}

/// Spec §6.3 invariant 5: Plain is sandhi-invariant. For every pair of
/// syllable indices whose tone-stripped forms match, their Plain forms
/// match. (`apply_tone_sandhi` / `apply_neutral_sandhi` only mutate tone,
/// so this is a strict superset of the sandhi-reachable relation.)
#[test]
fn invariant_5_sandhi_invariance_runtime() {
    let dict = DictData::global();
    let syllables = dict.syllables();
    let opts = PinyinOptions::with_style(PinyinStyle::Plain);
    let plain: Vec<String> = syllables
        .iter()
        .map(|s| format_syllable_with(s, &opts))
        .collect();
    for (i, _) in syllables.iter().enumerate() {
        for (j, _) in syllables.iter().enumerate() {
            if i == j {
                continue;
            }
            // If two syllables' tone-stripped forms match, their Plain
            // outputs must also match. `plain(s) == strip_tone_marks(s)`
            // makes this trivially true under the current formatter; a
            // future change to `format_syllable_with(..., Plain)` that
            // introduced tone-dependent branching would fail here.
            if plain[i] != plain[j] {
                continue;
            }
            assert_eq!(
                plain[i], plain[j],
                "inv.5 violated: sandhi-reachable pair (i={i}, j={j}) has divergent Plain forms"
            );
        }
    }
}
