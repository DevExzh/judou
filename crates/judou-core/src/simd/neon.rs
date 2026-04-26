//! NEON (128-bit) implementations for AArch64.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

use super::scalar;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn ascii_skip(input: &[u8]) -> usize {
    unsafe {
        let len = input.len();
        let ptr = input.as_ptr();
        let mut offset: usize = 0;

        let high_bit = vdupq_n_u8(0x80);

        while offset + 16 <= len {
            let chunk = vld1q_u8(ptr.add(offset));
            let masked = vandq_u8(chunk, high_bit);
            if vmaxvq_u8(masked) != 0 {
                for (j, &b) in input.iter().enumerate().skip(offset).take(16) {
                    if b >= 0x80 {
                        return j;
                    }
                }
            }
            offset += 16;
        }

        offset + scalar::ascii_skip(&input[offset..])
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn cjk_classify(input: &[u8]) -> u64 {
    unsafe {
        let len = input.len().min(64);
        if len == 0 {
            return 0;
        }

        let ptr = input.as_ptr();
        let mut result: u64 = 0;
        let lo = vdupq_n_u8(0xE4);
        let hi = vdupq_n_u8(0xE9);

        let full_chunks = len / 16;
        for chunk_idx in 0..full_chunks {
            let base = chunk_idx * 16;
            let data = vld1q_u8(ptr.add(base));

            let ge_lo = vcgeq_u8(data, lo);
            let le_hi = vcleq_u8(data, hi);
            let in_range = vandq_u8(ge_lo, le_hi);

            let narrowed = vshrn_n_u16(vreinterpretq_u16_u8(in_range), 4);
            let packed = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
            let mut chunk_mask = 0u64;
            for j in 0..16 {
                if (packed >> (j * 4)) & 0xF != 0 {
                    chunk_mask |= 1u64 << j;
                }
            }
            result |= chunk_mask << base;
        }

        let tail_start = full_chunks * 16;
        if tail_start < len {
            result |= scalar::cjk_classify(&input[tail_start..len]) << tail_start;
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    scalar::bulk_map(codepoints, table, output);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn pinyin_gather(codepoints: &[u32], table: &[u16], output: &mut [u16]) {
    scalar::pinyin_gather(codepoints, table, output);
}

// Stubs for non-aarch64 targets (compiled but unused on other architectures).
#[allow(dead_code)]
#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn ascii_skip(input: &[u8]) -> usize {
    scalar::ascii_skip(input)
}

#[allow(dead_code)]
#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn cjk_classify(input: &[u8]) -> u64 {
    scalar::cjk_classify(input)
}

#[allow(dead_code)]
#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    scalar::bulk_map(codepoints, table, output);
}

#[allow(dead_code)]
#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn pinyin_gather(codepoints: &[u32], table: &[u16], output: &mut [u16]) {
    scalar::pinyin_gather(codepoints, table, output);
}
