//! wasm32 simd128 (128-bit) implementations of the four scanner primitives.

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

use super::scalar;

#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
pub unsafe fn ascii_skip(input: &[u8]) -> usize {
    unsafe {
        let len = input.len();
        let ptr = input.as_ptr();
        let mut offset: usize = 0;

        while offset + 16 <= len {
            let chunk = v128_load(ptr.add(offset) as *const v128);
            let high_bits = v128_and(chunk, u8x16_splat(0x80));
            if v128_any_true(high_bits) {
                for j in offset..offset + 16 {
                    if input[j] >= 0x80 {
                        return j;
                    }
                }
            }
            offset += 16;
        }

        offset + scalar::ascii_skip(&input[offset..])
    }
}

#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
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
            let data = v128_load(ptr.add(base) as *const v128);
            let lo = u8x16_splat(0xE4);
            let hi = u8x16_splat(0xE9);

            let ge_lo = u8x16_ge(data, lo);
            let le_hi = u8x16_le(data, hi);
            let in_range = v128_and(ge_lo, le_hi);

            let bitmask = u8x16_bitmask(in_range) as u64;
            result |= bitmask << base;
        }

        let tail_start = full_chunks * 16;
        if tail_start < len {
            result |= scalar::cjk_classify(&input[tail_start..len]) << tail_start;
        }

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

#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
pub unsafe fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    scalar::bulk_map(codepoints, table, output);
}

#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
pub unsafe fn pinyin_gather(codepoints: &[u32], table: &[u16], output: &mut [u16]) {
    scalar::pinyin_gather(codepoints, table, output);
}

// Stubs for non-wasm targets (compiled but unused on other architectures).
#[allow(dead_code)]
#[cfg(not(target_arch = "wasm32"))]
pub unsafe fn ascii_skip(input: &[u8]) -> usize {
    scalar::ascii_skip(input)
}

#[allow(dead_code)]
#[cfg(not(target_arch = "wasm32"))]
pub unsafe fn cjk_classify(input: &[u8]) -> u64 {
    scalar::cjk_classify(input)
}

#[allow(dead_code)]
#[cfg(not(target_arch = "wasm32"))]
pub unsafe fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    scalar::bulk_map(codepoints, table, output);
}

#[allow(dead_code)]
#[cfg(not(target_arch = "wasm32"))]
pub unsafe fn pinyin_gather(codepoints: &[u32], table: &[u16], output: &mut [u16]) {
    scalar::pinyin_gather(codepoints, table, output);
}
