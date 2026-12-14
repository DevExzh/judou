//! SIMD scanner layer — runtime dispatch and platform implementations.
//!
//! This module provides four safe public functions that delegate to the
//! best available SIMD implementation detected at first use.  Detection
//! is performed once via [`std::sync::OnceLock`] and cached for the
//! lifetime of the process.
//!
//! # Platform priority
//!
//! | Architecture | Detection | Priority |
//! |---|---|---|
//! | x86_64 | `is_x86_feature_detected!` | AVX-512BW > AVX2 > SSE4.2 > scalar |
//! | aarch64 | always available | NEON |
//! | wasm32 | compile-time cfg | simd128 or scalar |
//! | other | n/a | scalar |

pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;

#[cfg(target_arch = "x86_64")]
pub(crate) mod sse42;

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512bw;

pub(crate) mod neon;

// Without `simd128` the wasm32 kernels are compiled but never dispatched to.
#[cfg_attr(
    all(target_arch = "wasm32", not(target_feature = "simd128")),
    allow(dead_code)
)]
pub(crate) mod wasm_simd;

use std::sync::OnceLock;

// ---------------------------------------------------------------------------
//  Function-pointer type aliases
// ---------------------------------------------------------------------------

type AsciiSkipFn = fn(&[u8]) -> usize;
type CjkClassifyFn = fn(&[u8]) -> u64;
type BulkMapFn = fn(&[u32], &[u32], &mut [u32]);
type PinyinGatherFn = fn(&[u32], &[u16], &mut [u16]);

// ---------------------------------------------------------------------------
//  Scanner: holds the selected function pointers
// ---------------------------------------------------------------------------

/// The set of function pointers for the four scanner primitives.
///
/// Created once via [`Scanner::detect`] and cached in a process-global
/// [`OnceLock`].
#[derive(Clone, Copy)]
pub struct Scanner {
    ascii_skip_fn: AsciiSkipFn,
    cjk_classify_fn: CjkClassifyFn,
    bulk_map_fn: BulkMapFn,
    pinyin_gather_fn: PinyinGatherFn,
    level: SimdLevel,
}

/// The SIMD instruction set selected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar,
    Sse42,
    Avx2,
    Avx512Bw,
    Neon,
    WasmSimd128,
}

impl std::fmt::Display for SimdLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SimdLevel::Scalar => write!(f, "scalar"),
            SimdLevel::Sse42 => write!(f, "SSE4.2"),
            SimdLevel::Avx2 => write!(f, "AVX2"),
            SimdLevel::Avx512Bw => write!(f, "AVX-512BW"),
            SimdLevel::Neon => write!(f, "NEON"),
            SimdLevel::WasmSimd128 => write!(f, "wasm-simd128"),
        }
    }
}

// ---------------------------------------------------------------------------
//  Safe wrappers that trampoline through unsafe arch-specific functions
// ---------------------------------------------------------------------------

// These wrappers exist so we can store a *safe* `fn` pointer in Scanner.
// Each wrapper is a normal safe function whose body calls the corresponding
// unsafe arch function.  The safety contract is upheld because the dispatch
// layer only installs a wrapper after confirming the feature is available.

// --- Scalar (always safe) ---
fn scalar_ascii_skip(input: &[u8]) -> usize {
    scalar::ascii_skip(input)
}
fn scalar_cjk_classify(input: &[u8]) -> u64 {
    scalar::cjk_classify(input)
}
fn scalar_bulk_map(cps: &[u32], table: &[u32], out: &mut [u32]) {
    scalar::bulk_map(cps, table, out);
}
fn scalar_pinyin_gather(cps: &[u32], table: &[u16], out: &mut [u16]) {
    scalar::pinyin_gather(cps, table, out);
}

// --- SSE4.2 ---
#[cfg(target_arch = "x86_64")]
fn sse42_ascii_skip(input: &[u8]) -> usize {
    // SAFETY: this wrapper is only installed when is_x86_feature_detected!("sse4.2") is true.
    unsafe { sse42::ascii_skip(input) }
}
#[cfg(target_arch = "x86_64")]
fn sse42_cjk_classify(input: &[u8]) -> u64 {
    unsafe { sse42::cjk_classify(input) }
}
#[cfg(target_arch = "x86_64")]
fn sse42_bulk_map(cps: &[u32], table: &[u32], out: &mut [u32]) {
    unsafe { sse42::bulk_map(cps, table, out) }
}
#[cfg(target_arch = "x86_64")]
fn sse42_pinyin_gather(cps: &[u32], table: &[u16], out: &mut [u16]) {
    unsafe { sse42::pinyin_gather(cps, table, out) }
}

// --- AVX2 ---
#[cfg(target_arch = "x86_64")]
fn avx2_ascii_skip(input: &[u8]) -> usize {
    // SAFETY: installed only when is_x86_feature_detected!("avx2") is true.
    unsafe { avx2::ascii_skip(input) }
}
#[cfg(target_arch = "x86_64")]
fn avx2_cjk_classify(input: &[u8]) -> u64 {
    unsafe { avx2::cjk_classify(input) }
}
#[cfg(target_arch = "x86_64")]
fn avx2_bulk_map(cps: &[u32], table: &[u32], out: &mut [u32]) {
    unsafe { avx2::bulk_map(cps, table, out) }
}
#[cfg(target_arch = "x86_64")]
fn avx2_pinyin_gather(cps: &[u32], table: &[u16], out: &mut [u16]) {
    unsafe { avx2::pinyin_gather(cps, table, out) }
}

// --- AVX-512BW ---
#[cfg(target_arch = "x86_64")]
fn avx512bw_ascii_skip(input: &[u8]) -> usize {
    // SAFETY: installed only when is_x86_feature_detected!("avx512bw") is true.
    unsafe { avx512bw::ascii_skip(input) }
}
#[cfg(target_arch = "x86_64")]
fn avx512bw_cjk_classify(input: &[u8]) -> u64 {
    unsafe { avx512bw::cjk_classify(input) }
}
#[cfg(target_arch = "x86_64")]
fn avx512bw_bulk_map(cps: &[u32], table: &[u32], out: &mut [u32]) {
    unsafe { avx512bw::bulk_map(cps, table, out) }
}
#[cfg(target_arch = "x86_64")]
fn avx512bw_pinyin_gather(cps: &[u32], table: &[u16], out: &mut [u16]) {
    unsafe { avx512bw::pinyin_gather(cps, table, out) }
}

// --- NEON ---
#[cfg(target_arch = "aarch64")]
fn neon_ascii_skip(input: &[u8]) -> usize {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe { neon::ascii_skip(input) }
}
#[cfg(target_arch = "aarch64")]
fn neon_cjk_classify(input: &[u8]) -> u64 {
    unsafe { neon::cjk_classify(input) }
}
#[cfg(target_arch = "aarch64")]
fn neon_bulk_map(cps: &[u32], table: &[u32], out: &mut [u32]) {
    unsafe { neon::bulk_map(cps, table, out) }
}
#[cfg(target_arch = "aarch64")]
fn neon_pinyin_gather(cps: &[u32], table: &[u16], out: &mut [u16]) {
    unsafe { neon::pinyin_gather(cps, table, out) }
}

// --- WASM simd128 ---
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn wasm_simd_ascii_skip(input: &[u8]) -> usize {
    unsafe { wasm_simd::ascii_skip(input) }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn wasm_simd_cjk_classify(input: &[u8]) -> u64 {
    unsafe { wasm_simd::cjk_classify(input) }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn wasm_simd_bulk_map(cps: &[u32], table: &[u32], out: &mut [u32]) {
    unsafe { wasm_simd::bulk_map(cps, table, out) }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn wasm_simd_pinyin_gather(cps: &[u32], table: &[u16], out: &mut [u16]) {
    unsafe { wasm_simd::pinyin_gather(cps, table, out) }
}

// ---------------------------------------------------------------------------
//  Detection
// ---------------------------------------------------------------------------

impl Scanner {
    /// Detect the best available SIMD level and return a `Scanner` with
    /// the appropriate function pointers installed.
    fn detect() -> Scanner {
        // ---- x86_64 runtime detection ----
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512bw") {
                return Scanner {
                    ascii_skip_fn: avx512bw_ascii_skip,
                    cjk_classify_fn: avx512bw_cjk_classify,
                    bulk_map_fn: avx512bw_bulk_map,
                    pinyin_gather_fn: avx512bw_pinyin_gather,
                    level: SimdLevel::Avx512Bw,
                };
            }
            if is_x86_feature_detected!("avx2") {
                return Scanner {
                    ascii_skip_fn: avx2_ascii_skip,
                    cjk_classify_fn: avx2_cjk_classify,
                    bulk_map_fn: avx2_bulk_map,
                    pinyin_gather_fn: avx2_pinyin_gather,
                    level: SimdLevel::Avx2,
                };
            }
            if is_x86_feature_detected!("sse4.2") {
                return Scanner {
                    ascii_skip_fn: sse42_ascii_skip,
                    cjk_classify_fn: sse42_cjk_classify,
                    bulk_map_fn: sse42_bulk_map,
                    pinyin_gather_fn: sse42_pinyin_gather,
                    level: SimdLevel::Sse42,
                };
            }
        }

        // ---- AArch64: NEON is mandatory ----
        #[cfg(target_arch = "aarch64")]
        {
            return Scanner {
                ascii_skip_fn: neon_ascii_skip,
                cjk_classify_fn: neon_cjk_classify,
                bulk_map_fn: neon_bulk_map,
                pinyin_gather_fn: neon_pinyin_gather,
                level: SimdLevel::Neon,
            };
        }

        // ---- WASM: compile-time simd128 ----
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return Scanner {
                ascii_skip_fn: wasm_simd_ascii_skip,
                cjk_classify_fn: wasm_simd_cjk_classify,
                bulk_map_fn: wasm_simd_bulk_map,
                pinyin_gather_fn: wasm_simd_pinyin_gather,
                level: SimdLevel::WasmSimd128,
            };
        }

        // ---- Fallback: scalar ----
        #[allow(unreachable_code)]
        Scanner {
            ascii_skip_fn: scalar_ascii_skip,
            cjk_classify_fn: scalar_cjk_classify,
            bulk_map_fn: scalar_bulk_map,
            pinyin_gather_fn: scalar_pinyin_gather,
            level: SimdLevel::Scalar,
        }
    }

    /// Returns the SIMD instruction set that was selected.
    pub fn level(&self) -> SimdLevel {
        self.level
    }
}

// ---------------------------------------------------------------------------
//  Global singleton
// ---------------------------------------------------------------------------

/// Process-global scanner instance, initialized on first access.
static SCANNER: OnceLock<Scanner> = OnceLock::new();

/// Returns a reference to the process-global `Scanner`, detecting the best
/// SIMD level on first call.
pub fn scanner() -> &'static Scanner {
    SCANNER.get_or_init(Scanner::detect)
}

// ---------------------------------------------------------------------------
//  Public safe API
// ---------------------------------------------------------------------------

/// Returns the byte offset of the first non-ASCII byte in `input`, or
/// `input.len()` if all bytes are ASCII (`< 0x80`).
///
/// Uses the best available SIMD implementation.
#[inline]
pub fn ascii_skip(input: &[u8]) -> usize {
    (scanner().ascii_skip_fn)(input)
}

/// Returns a bitmask where bit N is set if `input[N]` is a UTF-8 lead byte
/// for CJK Unified Ideographs (U+4E00..=U+9FFF).
///
/// Only the first `min(input.len(), 64)` bytes are examined (matching the
/// 64-bit width of the returned mask).
#[inline]
pub fn cjk_classify(input: &[u8]) -> u64 {
    (scanner().cjk_classify_fn)(input)
}

/// For each codepoint in `codepoints`, looks up `table[codepoint - 0x4E00]`
/// if the codepoint is in U+4E00..=U+9FFF, otherwise writes `0` to `output`.
///
/// # Panics
///
/// Panics if `output.len() < codepoints.len()` or
/// `table.len() < CJK_TABLE_LEN` (20992).
#[inline]
pub fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    assert!(
        table.len() >= scalar::CJK_TABLE_LEN,
        "bulk_map: table must have at least {} entries, got {}",
        scalar::CJK_TABLE_LEN,
        table.len(),
    );
    assert!(
        output.len() >= codepoints.len(),
        "bulk_map: output buffer too small: need {}, got {}",
        codepoints.len(),
        output.len(),
    );
    (scanner().bulk_map_fn)(codepoints, table, output)
}

/// For each codepoint in `codepoints`, looks up `table[codepoint - 0x4E00]`
/// if the codepoint is in U+4E00..=U+9FFF, otherwise writes `0` to `output`.
///
/// Same pattern as [`bulk_map`] but with `u16` values for pinyin syllable
/// indices.
///
/// # Panics
///
/// Panics if `output.len() < codepoints.len()` or
/// `table.len() < CJK_TABLE_LEN` (20992).
#[inline]
pub fn pinyin_gather(codepoints: &[u32], table: &[u16], output: &mut [u16]) {
    assert!(
        table.len() >= scalar::CJK_TABLE_LEN,
        "pinyin_gather: table must have at least {} entries, got {}",
        scalar::CJK_TABLE_LEN,
        table.len(),
    );
    assert!(
        output.len() >= codepoints.len(),
        "pinyin_gather: output buffer too small: need {}, got {}",
        codepoints.len(),
        output.len(),
    );
    (scanner().pinyin_gather_fn)(codepoints, table, output)
}

/// Returns the [`SimdLevel`] selected for this process.
///
/// Useful for diagnostics and benchmarking.
pub fn detected_level() -> SimdLevel {
    scanner().level()
}

// ---------------------------------------------------------------------------
//  Unit tests (dispatch layer)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_returns_a_valid_level() {
        let level = detected_level();
        // On any platform, we must get *some* level.
        println!("Detected SIMD level: {level}");

        #[cfg(target_arch = "x86_64")]
        assert!(matches!(
            level,
            SimdLevel::Scalar | SimdLevel::Sse42 | SimdLevel::Avx2 | SimdLevel::Avx512Bw
        ));

        #[cfg(target_arch = "aarch64")]
        assert_eq!(level, SimdLevel::Neon);
    }

    #[test]
    fn dispatched_ascii_skip_matches_scalar() {
        let cases: &[&[u8]] = &[
            b"",
            b"All ASCII text here.",
            "Mixed \u{4F60}\u{597D} world".as_bytes(),
            &[0xFF],
            &[b'z'; 200],
        ];
        for &input in cases {
            assert_eq!(
                scalar::ascii_skip(input),
                ascii_skip(input),
                "dispatched ascii_skip mismatch for len={}",
                input.len(),
            );
        }
    }

    #[test]
    fn dispatched_cjk_classify_matches_scalar() {
        let cases: &[&[u8]] = &[
            b"",
            b"Only ASCII",
            "\u{4E00}\u{4E8C}\u{4E09}\u{56DB}\u{4E94}\u{516D}\u{4E03}\u{516B}\u{4E5D}\u{5341}"
                .as_bytes(),
            "Hello \u{4E16}\u{754C}!".as_bytes(),
            "\u{4DFF}\u{4E00}\u{9FFF}\u{A000}".as_bytes(),
        ];
        for &input in cases {
            assert_eq!(
                scalar::cjk_classify(input),
                cjk_classify(input),
                "dispatched cjk_classify mismatch",
            );
        }
    }

    #[test]
    fn dispatched_bulk_map_matches_scalar() {
        let table: Vec<u32> = (0..scalar::CJK_TABLE_LEN as u32)
            .map(|i| scalar::CJK_BASE + i + 1)
            .collect();
        let cps: Vec<u32> = vec![0x41, 0x4E00, 0x4E01, 0x9FFF, 0xA000, 0x20000];
        let mut out_scalar = vec![0u32; cps.len()];
        let mut out_dispatch = vec![0u32; cps.len()];
        scalar::bulk_map(&cps, &table, &mut out_scalar);
        bulk_map(&cps, &table, &mut out_dispatch);
        assert_eq!(out_scalar, out_dispatch);
    }

    #[test]
    fn dispatched_pinyin_gather_matches_scalar() {
        let table: Vec<u16> = (0..scalar::CJK_TABLE_LEN as u16).collect();
        let cps: Vec<u32> = vec![0x41, 0x4E00, 0x9FFF, 0xA000];
        let mut out_scalar = vec![0u16; cps.len()];
        let mut out_dispatch = vec![0u16; cps.len()];
        scalar::pinyin_gather(&cps, &table, &mut out_scalar);
        pinyin_gather(&cps, &table, &mut out_dispatch);
        assert_eq!(out_scalar, out_dispatch);
    }
}
