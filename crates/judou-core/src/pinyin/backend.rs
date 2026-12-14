//! Per-converter SIMD selection. All backends feed the same phrase resolver
//! and formatter. The test hooks can select a specific backend for parity.

use crate::simd;

#[derive(Clone, Copy)]
pub(super) struct Backend {
    pub(super) ascii_skip: fn(&[u8]) -> usize,
    decode_fn: fn(&str, &mut Vec<u32>),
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
            decode_fn: decode_scalar,
            gather: simd::pinyin_gather,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) const SCALAR: Self = Self {
        ascii_skip: simd::scalar::ascii_skip,
        decode_fn: decode_scalar,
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
            // SAFETY: AVX2 was detected above.
            decode_fn: |s, out| unsafe { decode_avx2(s, out) },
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
            // Widen the gather but keep the eight-character UTF-8 decoder.
            decode_fn: Self::avx2().map_or(decode_scalar, |backend| backend.decode_fn),
            gather: simd::avx512bw::pinyin_gather,
        })
    }

    pub(super) fn decode(self, input: &str, out: &mut Vec<u32>) {
        out.clear();
        out.reserve(input.len() / 3);
        (self.decode_fn)(input, out);
    }

    pub(super) fn gather(self, codepoints: &[u32], table: &[u16], out: &mut Vec<u16>) {
        assert!(table.len() >= simd::scalar::CJK_TABLE_LEN);
        out.resize(codepoints.len(), 0);
        // SAFETY: constructors check CPU support for the selected kernel.
        // The table covers the CJK range and out has one slot per codepoint.
        unsafe { (self.gather)(codepoints, table, out) };
    }
}

fn decode_scalar(input: &str, out: &mut Vec<u32>) {
    out.extend(input.chars().map(u32::from));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn decode_avx2(input: &str, cps: &mut Vec<u32>) {
    use core::arch::x86_64::*;
    let mut rest = input;
    // The two 128-bit lanes overlap by eight bytes. Pack each group of
    // three bytes into the low bytes of one u32, ignoring the overlap.
    #[rustfmt::skip]
    let shuffle = _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1,  6,  7,  8, -1,  9, 10, 11, -1,
        4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1,
    );
    while let Some(chunk) = rest.as_bytes().first_chunk::<24>() {
        // SAFETY: both 16-byte windows lie within the 24-byte chunk.
        let window = unsafe {
            _mm256_set_m128i(
                _mm_loadu_si128(chunk.as_ptr().add(8).cast()),
                _mm_loadu_si128(chunk.as_ptr().cast()),
            )
        };
        let w = _mm256_shuffle_epi8(window, shuffle);
        // rest starts on a UTF-8 boundary. If every third byte has the
        // 1110 prefix, all eight scalars are three bytes wide, so byte
        // 24 is also a boundary. Otherwise consume a batch with chars()
        // to avoid retrying the vector check for each mixed-width scalar.
        let lead = _mm256_and_si256(w, _mm256_set1_epi32(0xf0));
        if _mm256_movemask_epi8(_mm256_cmpeq_epi32(lead, _mm256_set1_epi32(0xe0))) != -1 {
            // Decode up to eight blocks as one slice so mixed text pays
            // neither a vector probe nor an iterator limit per character.
            const MIXED_BATCH_BYTES: usize = 8 * 24;
            let mut end = rest.len().min(MIXED_BATCH_BYTES);
            while !rest.is_char_boundary(end) {
                end -= 1;
            }
            decode_scalar(&rest[..end], cps);
            rest = &rest[end..];
            continue;
        }
        // 1110aaaa 10bbbbbb 10cccccc -> aaaabbbbbbcccccc
        let x = _mm256_slli_epi32(_mm256_and_si256(w, _mm256_set1_epi32(15)), 12);
        let y = _mm256_and_si256(_mm256_srli_epi32(w, 2), _mm256_set1_epi32(0xfc0));
        let z = _mm256_and_si256(_mm256_srli_epi32(w, 16), _mm256_set1_epi32(63));
        let decoded = _mm256_or_si256(x, _mm256_or_si256(y, z));
        let mut block = [0u32; 8];
        // SAFETY: the block holds exactly one 256-bit vector.
        unsafe { _mm256_storeu_si256(block.as_mut_ptr().cast(), decoded) };
        cps.extend_from_slice(&block);
        rest = &rest[24..];
    }
    decode_scalar(rest, cps);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_matches_chars_at_vector_and_utf8_boundaries() {
        let backend = Backend::detect();
        let mut out = Vec::new();
        let triples: String = (0x800..=0xffff).filter_map(char::from_u32).collect();
        backend.decode(&triples, &mut out);
        assert!(out.iter().copied().eq(triples.chars().map(u32::from)));
        // Split the mixed-width fallback batch inside a four-byte scalar.
        for n in 189..=192 {
            let input = format!("{}🙂{}", "a".repeat(n), "好".repeat(16));
            backend.decode(&input, &mut out);
            assert!(out.iter().copied().eq(input.chars().map(u32::from)));
        }
        for n in 0..=33 {
            let prefix = "中".repeat(n);
            for suffix in ["", "a", "é", "🙂", "𠀀好", "\0", " unaligned中国人"] {
                let input = format!("{prefix}{suffix}");
                backend.decode(&input, &mut out);
                assert!(out.iter().copied().eq(input.chars().map(u32::from)));
                let mixed = format!("{input}{}", "你好".repeat(40));
                backend.decode(&mixed, &mut out);
                assert!(out.iter().copied().eq(mixed.chars().map(u32::from)));
            }
        }
    }
}
