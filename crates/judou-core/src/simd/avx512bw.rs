//! AVX-512BW (512-bit) implementations of the four scanner primitives.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::scalar;

#[target_feature(enable = "avx512bw")]
pub unsafe fn ascii_skip(input: &[u8]) -> usize {
    unsafe {
        let len = input.len();
        let ptr = input.as_ptr();
        let mut offset: usize = 0;

        let high_bit = _mm512_set1_epi8(0x80u8 as i8);

        while offset + 64 <= len {
            let chunk = _mm512_loadu_si512(ptr.add(offset) as *const __m512i);
            let mask = _mm512_test_epi8_mask(chunk, high_bit);
            if mask != 0 {
                return offset + mask.trailing_zeros() as usize;
            }
            offset += 64;
        }

        offset + scalar::ascii_skip(&input[offset..])
    }
}

#[target_feature(enable = "avx512bw")]
pub unsafe fn cjk_classify(input: &[u8]) -> u64 {
    unsafe {
        let len = input.len().min(64);
        if len == 0 {
            return 0;
        }

        let result = if len == 64 {
            let data = _mm512_loadu_si512(input.as_ptr() as *const __m512i);
            classify_cjk_lead_avx512(data)
        } else {
            let load_mask: __mmask64 = if len >= 64 { !0u64 } else { (1u64 << len) - 1 };
            let data = _mm512_maskz_loadu_epi8(load_mask, input.as_ptr() as *const i8);
            classify_cjk_lead_avx512(data) & load_mask
        };

        let mut fixup = result;
        let mut out = result;
        while fixup != 0 {
            let bit = fixup.trailing_zeros() as usize;
            fixup &= fixup - 1;
            if bit < input.len()
                && input[bit] == 0xE4
                && (bit + 1 >= input.len() || input[bit + 1] < 0xB8)
            {
                out &= !(1u64 << bit);
            }
        }

        out
    }
}

#[target_feature(enable = "avx512bw")]
#[inline]
unsafe fn classify_cjk_lead_avx512(data: __m512i) -> u64 {
    let lo = _mm512_set1_epi8(0xE4u8 as i8);
    let hi = _mm512_set1_epi8(0xE9u8 as i8);

    let ge_lo = _mm512_cmpge_epu8_mask(data, lo);
    let le_hi = _mm512_cmple_epu8_mask(data, hi);
    ge_lo & le_hi
}

#[target_feature(enable = "avx512bw,avx512f")]
pub unsafe fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    unsafe {
        debug_assert!(table.len() >= scalar::CJK_TABLE_LEN);
        debug_assert!(output.len() >= codepoints.len());

        let len = codepoints.len();
        let mut offset = 0;

        let base_v = _mm512_set1_epi32(scalar::CJK_BASE as i32);
        let range_v = _mm512_set1_epi32((scalar::CJK_LAST - scalar::CJK_BASE) as i32);
        let zero_v = _mm512_setzero_si512();
        let table_ptr = table.as_ptr() as *const i32;

        while offset + 16 <= len {
            let cp_v = _mm512_loadu_si512(codepoints.as_ptr().add(offset) as *const __m512i);
            let idx_v = _mm512_sub_epi32(cp_v, base_v);
            let in_range = _mm512_cmple_epu32_mask(idx_v, range_v);

            let gathered = _mm512_mask_i32gather_epi32::<4>(zero_v, in_range, idx_v, table_ptr);

            _mm512_storeu_si512(output.as_mut_ptr().add(offset) as *mut __m512i, gathered);

            offset += 16;
        }

        scalar::bulk_map(&codepoints[offset..], table, &mut output[offset..]);
    }
}

#[target_feature(enable = "avx512bw,avx512f")]
#[allow(clippy::needless_range_loop)]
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

        let base_v = _mm512_set1_epi32(scalar::CJK_BASE as i32);
        let range_v = _mm512_set1_epi32((scalar::CJK_LAST - scalar::CJK_BASE) as i32);
        let zero_256 = _mm256_setzero_si256();

        while offset + 16 <= len {
            // Load 16 codepoints as __m512i
            let cp_v = _mm512_loadu_si512(codepoints.as_ptr().add(offset) as *const __m512i);

            // index = codepoint - CJK_BASE (wraps for out-of-range)
            let idx_v = _mm512_sub_epi32(cp_v, base_v);

            // Range check: native AVX-512 mask compare, returns __mmask16
            let in_range: __mmask16 = _mm512_cmple_epu32_mask(idx_v, range_v);

            if in_range == 0 {
                // Fast-zero: all 16 codepoints are out-of-range
                // 16 u16 = 32 bytes = 256 bits
                _mm256_storeu_si256(output.as_mut_ptr().add(offset) as *mut __m256i, zero_256);
            } else {
                // Extract indices to a stack array, then scalar-load each u16 from table
                let mut indices = [0i32; 16];
                _mm512_storeu_si512(indices.as_mut_ptr() as *mut __m512i, idx_v);

                for lane in 0..16 {
                    if in_range & (1 << lane) != 0 {
                        *output.get_unchecked_mut(offset + lane) =
                            *table.get_unchecked(indices[lane] as usize);
                    } else {
                        *output.get_unchecked_mut(offset + lane) = 0;
                    }
                }
            }

            offset += 16;
        }

        // Tail (< 16 remaining): delegate to scalar
        if offset < len {
            scalar::pinyin_gather(&codepoints[offset..], table, &mut output[offset..]);
        }
    }
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    use crate::simd::scalar;

    macro_rules! require_avx512bw {
        () => {
            if !is_x86_feature_detected!("avx512bw") {
                eprintln!("skipping test: AVX-512BW not available");
                return;
            }
        };
    }

    #[test]
    fn avx512bw_ascii_skip_matches_scalar() {
        require_avx512bw!();
        for input in [
            b"" as &[u8],
            &[b'A'; 128],
            "Hello \u{6211}\u{4EEC} World".as_bytes(),
        ] {
            assert_eq!(scalar::ascii_skip(input), unsafe { ascii_skip(input) });
        }
    }

    #[test]
    fn avx512bw_cjk_classify_matches_scalar() {
        require_avx512bw!();
        for input in [
            b"" as &[u8],
            "\u{4E2D}\u{56FD}\u{4EBA}\u{6C11}\u{5171}\u{548C}\u{56FD}".as_bytes(),
            "Hi\u{6211}ok".as_bytes(),
            &[b'X'; 64],
        ] {
            assert_eq!(scalar::cjk_classify(input), unsafe { cjk_classify(input) });
        }
    }

    #[test]
    fn avx512bw_pinyin_gather_matches_scalar() {
        require_avx512bw!();
        let table: Vec<u16> = (0..scalar::CJK_TABLE_LEN as u16).collect();
        // 20 elements: 1 full SIMD iteration (16) + scalar tail (4)
        let cps: Vec<u32> = (0..20)
            .map(|i| {
                if i % 2 == 0 {
                    scalar::CJK_BASE + i
                } else {
                    0x41 + i
                }
            })
            .collect();
        let mut out_scalar = vec![0u16; cps.len()];
        let mut out_avx512 = vec![0u16; cps.len()];
        scalar::pinyin_gather(&cps, &table, &mut out_scalar);
        unsafe { pinyin_gather(&cps, &table, &mut out_avx512) };
        assert_eq!(out_scalar, out_avx512);
    }
}
