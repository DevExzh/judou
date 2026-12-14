//! Per-converter SIMD selection. All backends feed the same phrase resolver
//! and formatter. The test hooks can select a specific backend for parity.

use crate::simd;

#[derive(Clone, Copy)]
pub(super) struct Backend {
    pub(super) ascii_skip: fn(&[u8]) -> usize,
    gather: unsafe fn(&[u32], &[u16], &mut [u16]),
}

impl Backend {
    pub(super) fn detect() -> Self {
        #[cfg(all(target_arch = "x86_64", feature = "plain-avx512"))]
        if let Some(backend) = Self::avx512() {
            return backend;
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(backend) = Self::avx2() {
            return backend;
        }
        // Retain runtime dispatch to SSE, NEON, wasm SIMD or scalar.
        Self {
            ascii_skip: simd::ascii_skip,
            gather: simd::pinyin_gather,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) const SCALAR: Self = Self {
        ascii_skip: simd::scalar::ascii_skip,
        gather: simd::scalar::pinyin_gather,
    };

    #[cfg(target_arch = "x86_64")]
    pub(super) fn avx2() -> Option<Self> {
        if !is_x86_feature_detected!("avx2") {
            return None;
        }
        Some(Self {
            // SAFETY: AVX2 was detected above.
            ascii_skip: |bytes| unsafe { simd::avx2::ascii_skip(bytes) },
            gather: simd::avx2::pinyin_gather,
        })
    }

    #[cfg(all(target_arch = "x86_64", feature = "plain-avx512"))]
    pub(super) fn avx512() -> Option<Self> {
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512f") {
            return None;
        }
        Some(Self {
            // SAFETY: AVX-512BW was detected above.
            ascii_skip: |bytes| unsafe { simd::avx512bw::ascii_skip(bytes) },
            gather: simd::avx512bw::pinyin_gather,
        })
    }

    pub(super) fn gather(self, codepoints: &[u32], table: &[u16], out: &mut Vec<u16>) {
        assert!(table.len() >= simd::scalar::CJK_TABLE_LEN);
        out.resize(codepoints.len(), 0);
        // SAFETY: constructors check CPU support for the selected kernel.
        // The table covers the CJK range and out has one slot per codepoint.
        unsafe { (self.gather)(codepoints, table, out) };
    }
}
