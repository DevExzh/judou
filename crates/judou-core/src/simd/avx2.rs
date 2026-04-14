//! AVX2 (256-bit) implementations of the four scanner primitives.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::scalar;

#[target_feature(enable = "avx2")]
pub unsafe fn ascii_skip(input: &[u8]) -> usize {
    unsafe {
        let len = input.len();
        let ptr = input.as_ptr();
        let mut offset: usize = 0;

        while offset + 32 <= len {
            let chunk = _mm256_loadu_si256(ptr.add(offset) as *const __m256i);
            let mask = _mm256_movemask_epi8(chunk) as u32;
            if mask != 0 {
                return offset + mask.trailing_zeros() as usize;
            }
            offset += 32;
        }

        offset + scalar::ascii_skip(&input[offset..])
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn cjk_classify(input: &[u8]) -> u64 {
    unsafe {
        let len = input.len().min(64);
        if len == 0 {
            return 0;
        }

        let ptr = input.as_ptr();
        let mut result: u64 = 0;

        let chunks = if len > 32 { 2 } else { 1 };

        for chunk_idx in 0..chunks {
            let base = chunk_idx * 32;
            let remaining = len - base;

            if remaining >= 32 {
                let data = _mm256_loadu_si256(ptr.add(base) as *const __m256i);
                let chunk_mask = classify_cjk_lead_avx2(data);
                result |= (chunk_mask as u64) << base;
            } else {
                let tail_mask = scalar::cjk_classify(&input[base..len]);
                result |= tail_mask << base;
            }
        }

        // Fixup for 0xE4 boundary
        let mut fixup = result;
        while fixup != 0 {
            let bit = fixup.trailing_zeros() as usize;
            fixup &= fixup - 1;
            if bit < input.len() && input[bit] == 0xE4 {
                if bit + 1 >= input.len() || input[bit + 1] < 0xB8 {
                    result &= !(1u64 << bit);
                }
            }
        }

        result
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn classify_cjk_lead_avx2(data: __m256i) -> u32 {
    let base = _mm256_set1_epi8(0xE4u8 as i8);
    let limit = _mm256_set1_epi8(5i8);

    let adjusted = _mm256_subs_epu8(data, base);
    let clamped = _mm256_min_epu8(adjusted, limit);
    let in_range = _mm256_cmpeq_epi8(clamped, adjusted);
    let ge_base = _mm256_cmpeq_epi8(_mm256_max_epu8(data, base), data);
    let combined = _mm256_and_si256(in_range, ge_base);
    _mm256_movemask_epi8(combined) as u32
}

#[target_feature(enable = "avx2")]
pub unsafe fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    unsafe {
        debug_assert!(table.len() >= scalar::CJK_TABLE_LEN);
        debug_assert!(output.len() >= codepoints.len());

        let len = codepoints.len();
        let mut offset = 0;

        let base_v = _mm256_set1_epi32(scalar::CJK_BASE as i32);
        let zero_v = _mm256_setzero_si256();
        let table_ptr = table.as_ptr() as *const i32;

        while offset + 8 <= len {
            let cp_v = _mm256_loadu_si256(codepoints.as_ptr().add(offset) as *const __m256i);
            let offset_cp = _mm256_sub_epi32(cp_v, base_v);
            let range_limit = _mm256_set1_epi32((scalar::CJK_LAST - scalar::CJK_BASE) as i32);
            let clamped = _mm256_min_epu32(offset_cp, range_limit);
            let in_range = _mm256_cmpeq_epi32(clamped, offset_cp);

            let gathered = _mm256_mask_i32gather_epi32::<4>(zero_v, table_ptr, offset_cp, in_range);

            _mm256_storeu_si256(output.as_mut_ptr().add(offset) as *mut __m256i, gathered);

            offset += 8;
        }

        scalar::bulk_map(&codepoints[offset..], table, &mut output[offset..]);
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn pinyin_gather(codepoints: &[u32], table: &[u16], output: &mut [u16]) {
    unsafe {
        debug_assert!(
            table.len() >= scalar::CJK_TABLE_LEN,
            "table must have at least {} entries",
            scalar::CJK_TABLE_LEN
        );
        debug_assert!(
            output.len() >= codepoints.len(),
            "output buffer too small: need {}, got {}",
            codepoints.len(),
            output.len()
        );

        let len = codepoints.len();
        let mut offset = 0;

        let base_v = _mm256_set1_epi32(scalar::CJK_BASE as i32);
        let range_limit = _mm256_set1_epi32((scalar::CJK_LAST - scalar::CJK_BASE) as i32);
        let zero_128 = _mm_setzero_si128();

        while offset + 8 <= len {
            // Load 8 codepoints
            let cp_v = _mm256_loadu_si256(codepoints.as_ptr().add(offset) as *const __m256i);

            // index = codepoint - CJK_BASE (wraps for out-of-range)
            let index_v = _mm256_sub_epi32(cp_v, base_v);

            // Range check: index <= (CJK_LAST - CJK_BASE) via min_epu32 + cmpeq
            let clamped = _mm256_min_epu32(index_v, range_limit);
            let in_range = _mm256_cmpeq_epi32(clamped, index_v);

            // Extract per-lane mask (1 bit per 32-bit lane)
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(in_range)) as u32;

            if mask == 0 {
                // Fast-zero path: all 8 codepoints are out-of-range
                _mm_storeu_si128(output.as_mut_ptr().add(offset) as *mut __m128i, zero_128);
            } else {
                // Extract indices and scalar-load from u16 table
                let mut indices = [0i32; 8];
                _mm256_storeu_si256(indices.as_mut_ptr() as *mut __m256i, index_v);

                for (lane, &idx) in indices.iter().enumerate() {
                    if mask & (1 << lane) != 0 {
                        // In-range: load from table
                        *output.get_unchecked_mut(offset + lane) =
                            *table.get_unchecked(idx as usize);
                    } else {
                        // Out-of-range: write 0
                        *output.get_unchecked_mut(offset + lane) = 0;
                    }
                }
            }

            offset += 8;
        }

        // Handle tail (< 8 remaining)
        if offset < len {
            scalar::pinyin_gather(&codepoints[offset..], table, &mut output[offset..]);
        }
    }
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    use crate::simd::scalar::{CJK_BASE, CJK_TABLE_LEN};

    macro_rules! require_avx2 {
        () => {
            if !is_x86_feature_detected!("avx2") {
                eprintln!("skipping test: AVX2 not available");
                return;
            }
        };
    }

    #[test]
    fn avx2_ascii_skip_matches_scalar() {
        require_avx2!();
        let cases: &[&[u8]] = &[
            b"",
            b"Hello",
            b"AAAAAAAABBBBBBBBCCCCCCCCDDDDDDDD",
            &[0xFF],
            "Hello \u{6211}\u{4EEC} world".as_bytes(),
            &vec![b'x'; 100],
        ];
        for &input in cases {
            let scalar_result = scalar::ascii_skip(input);
            let avx2_result = unsafe { ascii_skip(input) };
            assert_eq!(
                scalar_result,
                avx2_result,
                "ascii_skip mismatch for input len={}",
                input.len()
            );
        }
    }

    #[test]
    fn avx2_cjk_classify_matches_scalar() {
        require_avx2!();
        let cases: &[&[u8]] = &[
            b"",
            b"Hello, World!",
            "\u{4E2D}\u{56FD}\u{4EBA}\u{6C11}".as_bytes(),
            "Hi\u{6211}\u{4EEC}ok\u{4E16}\u{754C}xyz".as_bytes(),
            "\u{4DFF}\u{4E00}\u{9FFF}\u{A000}".as_bytes(),
            &vec![b'A'; 64],
        ];
        for &input in cases {
            let scalar_result = scalar::cjk_classify(input);
            let avx2_result = unsafe { cjk_classify(input) };
            assert_eq!(
                scalar_result,
                avx2_result,
                "cjk_classify mismatch for input {:?}",
                &input[..input.len().min(20)]
            );
        }
    }

    #[test]
    fn avx2_bulk_map_matches_scalar() {
        require_avx2!();
        let table: Vec<u32> = (0..CJK_TABLE_LEN as u32)
            .map(|i| CJK_BASE + i + 1)
            .collect();
        let cps: Vec<u32> = (0..20)
            .map(|i| if i % 2 == 0 { CJK_BASE + i } else { 0x41 + i })
            .collect();
        let mut out_scalar = vec![0u32; cps.len()];
        let mut out_avx2 = vec![0u32; cps.len()];
        scalar::bulk_map(&cps, &table, &mut out_scalar);
        unsafe { bulk_map(&cps, &table, &mut out_avx2) };
        assert_eq!(out_scalar, out_avx2);
    }

    #[test]
    fn avx2_pinyin_gather_matches_scalar() {
        require_avx2!();
        let table: Vec<u16> = (0..CJK_TABLE_LEN as u16).collect();
        // Use 20 elements to exercise: 2 SIMD iterations (16) + scalar tail (4),
        // with mixed in-range / out-of-range lanes.
        let cps: Vec<u32> = (0..20)
            .map(|i| if i % 2 == 0 { CJK_BASE + i } else { 0x41 + i })
            .collect();
        let mut out_scalar = vec![0u16; cps.len()];
        let mut out_avx2 = vec![0u16; cps.len()];
        scalar::pinyin_gather(&cps, &table, &mut out_scalar);
        unsafe { pinyin_gather(&cps, &table, &mut out_avx2) };
        assert_eq!(out_scalar, out_avx2);
    }
}
