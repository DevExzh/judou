//! SIMD-accelerated gather helpers for pinyin lookup.
//!
//! This module exposes a thin, `pub(crate)` wrapper over
//! [`crate::simd::pinyin_gather`] that operates on a growable
//! [`Vec<u16>`] output buffer. The wrapper is intended for use from the
//! pinyin hot path (Tasks 10/11/12 of the v0.3.0 rework), where the
//! syllable-index buffer is reused across CJK runs.
//!
//! Semantics (mirroring `crate::simd::scalar::pinyin_gather`):
//!
//! * Codepoints in `U+4E00..=U+9FFF` are looked up in `char_table` at
//!   `cp - CJK_BASE` and the raw `u16` entry is written. Polyphonic or
//!   unmapped entries carry the in-table sentinel `0xFFFF`.
//! * Codepoints outside that range write `0` (the out-of-range sentinel
//!   used by the batched gather; callers must handle these via the
//!   non-flat-table path, e.g. char-trie or passthrough).
//!
//! The scalar-parity tests below pin these semantics against a hand-rolled
//! reference and exercise both a short run and a ≥32-codepoint run so
//! every SIMD lane configuration (incl. 32-lane AVX-512/NEON blocks) sees
//! traffic.
//!
//! This module is not wired into any caller in this task; see the rework
//! plan for the cut-over tasks.

/// Gather pinyin syllable indices for a run of codepoints via the
/// dispatched SIMD backend.
///
/// `out` is cleared and resized to `codepoints.len()` before the call;
/// every slot is written by [`crate::simd::pinyin_gather`], so the
/// initial fill value does not leak into observable state.
///
/// # Panics
///
/// Panics if `char_table.len() < 0x5200` (the flat CJK table length);
/// see [`crate::simd::pinyin_gather`] for the authoritative precondition.
// Task 10/11/12 will wire this into the pinyin hot path; until then the
// symbol is unused from the binary's POV.
#[allow(dead_code)]
pub(crate) fn gather_cjk_run(codepoints: &[u32], char_table: &[u16], out: &mut Vec<u16>) {
    out.clear();
    out.resize(codepoints.len(), 0);
    crate::simd::pinyin_gather(codepoints, char_table, out.as_mut_slice());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::DictData;
    use crate::simd::scalar::{CJK_BASE, CJK_LAST};

    /// Reference lookup mirroring `crate::simd::scalar::pinyin_gather`:
    /// in-range → raw table entry (may be `0xFFFF`), out-of-range → `0`.
    fn scalar_lookup(cp: u32, table: &[u16]) -> u16 {
        if (CJK_BASE..=CJK_LAST).contains(&cp) {
            table[(cp - CJK_BASE) as usize]
        } else {
            0
        }
    }

    #[test]
    fn gather_matches_scalar_lookup() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        let input: Vec<u32> = "我们喜欢北京烤鸭中国人民".chars().map(|c| c as u32).collect();
        let mut out = Vec::new();
        gather_cjk_run(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
        assert_eq!(out.len(), input.len());
    }

    #[test]
    fn gather_returns_sentinel_for_unknown_codepoints() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        // 'a' is below CJK_BASE, '啊' is in range, U+FFFD is above CJK_LAST.
        let input: Vec<u32> = vec!['a' as u32, '啊' as u32, '\u{FFFD}' as u32];
        let mut out = Vec::new();
        gather_cjk_run(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
        // Out-of-range codepoints produce the gather's 0 sentinel (matches
        // the scalar reference); callers route these through the non-flat
        // path.
        assert_eq!(out[0], 0, "ASCII must produce the 0 sentinel");
        assert_eq!(out[2], 0, "U+FFFD must produce the 0 sentinel");
    }

    #[test]
    fn gather_matches_scalar_for_long_run() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        let s = "我们喜欢北京烤鸭中国人民万岁天安门长城黄河长江珠江三峡西湖东湖南山北海";
        let input: Vec<u32> = s.chars().map(|c| c as u32).collect();
        assert!(
            input.len() >= 32,
            "need at least one full SIMD block, got {}",
            input.len()
        );
        let mut out = Vec::new();
        gather_cjk_run(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
    }
}
