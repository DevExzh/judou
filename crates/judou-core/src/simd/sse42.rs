//! SSE4.2 (128-bit) implementations of the four scanner primitives.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::scalar;

#[target_feature(enable = "sse4.2")]
pub unsafe fn ascii_skip(input: &[u8]) -> usize {
    unsafe {
        let len = input.len();
        let ptr = input.as_ptr();
        let mut offset: usize = 0;

        while offset + 16 <= len {
            let chunk = _mm_loadu_si128(ptr.add(offset) as *const __m128i);
            let mask = _mm_movemask_epi8(chunk) as u32;
            if mask != 0 {
                return offset + mask.trailing_zeros() as usize;
            }
            offset += 16;
        }

        offset + scalar::ascii_skip(&input[offset..])
    }
}

#[target_feature(enable = "sse4.2")]
pub unsafe fn cjk_classify(input: &[u8]) -> u64 {
    unsafe {
        let len = input.len().min(64);
        if len == 0 {
            return 0;
        }

        let ptr = input.as_ptr();
        let mut result: u64 = 0;

        let full_chunks = len / 16;
        for chunk_idx in 0..full_chunks {
            let base = chunk_idx * 16;
            let data = _mm_loadu_si128(ptr.add(base) as *const __m128i);
            let chunk_mask = classify_cjk_lead_sse(data) as u64;
            result |= chunk_mask << base;
        }

        let tail_start = full_chunks * 16;
        if tail_start < len {
            let tail_mask = scalar::cjk_classify(&input[tail_start..len]);
            result |= tail_mask << tail_start;
        }

        let mut fixup = result;
        while fixup != 0 {
            let bit = fixup.trailing_zeros() as usize;
            fixup &= fixup - 1;
            if bit < input.len()
                && input[bit] == 0xE4
                && (bit + 1 >= input.len() || input[bit + 1] < 0xB8)
            {
                result &= !(1u64 << bit);
            }
        }

        result
    }
}

#[target_feature(enable = "sse4.2")]
#[inline]
unsafe fn classify_cjk_lead_sse(data: __m128i) -> u32 {
    let base = _mm_set1_epi8(0xE4u8 as i8);
    let limit = _mm_set1_epi8(5i8);

    let adjusted = _mm_subs_epu8(data, base);
    let clamped = _mm_min_epu8(adjusted, limit);
    let in_range = _mm_cmpeq_epi8(clamped, adjusted);
    let ge_base = _mm_cmpeq_epi8(_mm_max_epu8(data, base), data);
    let combined = _mm_and_si128(in_range, ge_base);
    (_mm_movemask_epi8(combined) as u16) as u32
}

#[target_feature(enable = "sse4.2")]
pub unsafe fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    scalar::bulk_map(codepoints, table, output);
}

#[target_feature(enable = "sse4.2")]
pub unsafe fn pinyin_gather(codepoints: &[u32], table: &[u16], output: &mut [u16]) {
    scalar::pinyin_gather(codepoints, table, output);
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    use crate::simd::scalar;

    macro_rules! require_sse42 {
        () => {
            if !is_x86_feature_detected!("sse4.2") {
                eprintln!("skipping test: SSE4.2 not available");
                return;
            }
        };
    }

    #[test]
    fn sse42_ascii_skip_matches_scalar() {
        require_sse42!();
        for input in [
            b"" as &[u8],
            b"short",
            &[b'A'; 64],
            "Hello \u{6211}\u{4EEC} World".as_bytes(),
        ] {
            assert_eq!(scalar::ascii_skip(input), unsafe { ascii_skip(input) });
        }
    }

    #[test]
    fn sse42_cjk_classify_matches_scalar() {
        require_sse42!();
        for input in [
            b"" as &[u8],
            b"ASCII only",
            "\u{4E2D}\u{56FD}\u{4EBA}".as_bytes(),
            "Hi\u{6211}ok".as_bytes(),
        ] {
            assert_eq!(scalar::cjk_classify(input), unsafe { cjk_classify(input) });
        }
    }
}
