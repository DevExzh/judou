// crates/judou-core/src/convert/kernel.rs

//! SIMD kernels for long runs of 3-byte UTF-8 characters.
//!
//! A kernel converts whole blocks of [`BLOCK_CHARS`] 3-byte characters whose
//! pre-encoded table entries are "fast" 3-byte outputs (see `EncodedTable`),
//! writing the outputs back to back. It returns at the first block that is
//! not made of 3-byte characters only (consuming nothing of it), or at the
//! first character with a slow entry or a 4-byte output (consuming the
//! characters before it). The scalar loop in `Tables::convert_into` handles
//! everything else, so a kernel stopping early only costs speed.

#[cfg(target_arch = "x86_64")]
use super::CJK_BASE;
use super::TABLE_LEN;

/// Kernel signature: `(src, dst, max_chars, entries) -> (consumed, written)`.
///
/// # Safety
///
/// Callers must guarantee `max_chars <= src.len() / 3` and that `dst` is
/// valid for writes of `4 * max_chars` bytes. The kernel converts `k <=
/// max_chars` characters, consumes `3 * k` input bytes, and writes exactly
/// the returned number of bytes at `dst[..written]` (whole UTF-8 characters);
/// it may also clobber `dst[written..4 * max_chars]`.
pub(super) type KernelFn = unsafe fn(&[u8], *mut u8, usize, &[u32; TABLE_LEN]) -> (usize, usize);

/// Characters per SIMD block; also the minimum output room (in characters)
/// the scalar loop keeps.
pub(super) const BLOCK_CHARS: usize = 16;

/// Pick the SIMD kernel for this CPU, if there is one.
pub(super) fn select() -> Option<KernelFn> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return Some(avx512vbmi_entry);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return Some(avx2_entry);
        }
    }
    None
}

/// Safe-to-store wrapper: installed by [`select`] only after detecting
/// AVX-512 F/BW/VBMI.
///
/// # Safety
///
/// See [`KernelFn`]; additionally the CPU must support AVX-512 F/BW/VBMI.
#[cfg(target_arch = "x86_64")]
unsafe fn avx512vbmi_entry(
    src: &[u8],
    dst: *mut u8,
    max_chars: usize,
    enc: &[u32; TABLE_LEN],
) -> (usize, usize) {
    // SAFETY: `select` installs this only when the features are present; the
    // buffer contract is forwarded unchanged.
    unsafe { avx512vbmi(src, dst, max_chars, enc) }
}

/// Safe-to-store wrapper: installed by [`select`] only after detecting AVX2.
///
/// # Safety
///
/// See [`KernelFn`]; additionally the CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
unsafe fn avx2_entry(
    src: &[u8],
    dst: *mut u8,
    max_chars: usize,
    enc: &[u32; TABLE_LEN],
) -> (usize, usize) {
    // SAFETY: `select` installs this only when AVX2 is present; the buffer
    // contract is forwarded unchanged.
    unsafe { avx2(src, dst, max_chars, enc) }
}

/// `SPREAD[4j + k] = 3j + k` (k < 3): byte-permutation that moves the
/// 3-byte character `j` of a 48-byte block into dword lane `j`.
#[cfg(target_arch = "x86_64")]
const SPREAD: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let (j, k) = (i / 4, i % 4);
        t[i] = if k < 3 { (3 * j + k) as u8 } else { 0 };
        i += 1;
    }
    t
};

/// `COMPACT[3j + k] = 4j + k`: the inverse of [`SPREAD`], packing the low
/// 3 bytes of each dword lane back to back (48 bytes).
#[cfg(target_arch = "x86_64")]
const COMPACT: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 48 {
        t[i] = (4 * (i / 3) + i % 3) as u8;
        i += 1;
    }
    t
};

/// AVX-512 VBMI kernel: 16 characters (48 bytes) per step.
///
/// Moves 16 three-byte sequences into dword lanes with `vpermb`, decodes
/// them, gathers their packed entries (codepoints outside the table keep
/// their own bytes), and packs the 3-byte outputs back with a second
/// `vpermb`.
///
/// # Safety
///
/// See [`KernelFn`]; additionally the CPU must support AVX-512 F/BW/VBMI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) unsafe fn avx512vbmi(
    src: &[u8],
    dst: *mut u8,
    max_chars: usize,
    enc: &[u32; TABLE_LEN],
) -> (usize, usize) {
    use core::arch::x86_64::*;

    const BLOCK_BYTES: u64 = (1u64 << (3 * BLOCK_CHARS)) - 1;

    let mut chars = 0usize;
    // SAFETY (whole block): every load reads `src[3 * chars..3 * chars + 48]`
    // (masked to 48 bytes), in bounds because `chars + 16 <= max_chars <=
    // src.len() / 3`. Every store writes at most 48 bytes at `dst + 3 * chars`
    // (all outputs so far were 3 bytes), and `3 * chars + 48 <= 4 * (chars +
    // 16) <= 4 * max_chars`, inside the room the caller guaranteed. The
    // gather reads `enc[idx]` only for lanes with `idx < TABLE_LEN`.
    unsafe {
        let spread = _mm512_loadu_si512(SPREAD.as_ptr().cast());
        let compact = _mm512_loadu_si512(COMPACT.as_ptr().cast());
        let low3 = _mm512_set1_epi32(0x00FF_FFFF);
        let lead_hi = _mm512_set1_epi32(0xF0);
        let lead_3b = _mm512_set1_epi32(0xE0);
        let m0f = _mm512_set1_epi32(0x0F);
        let m3f = _mm512_set1_epi32(0x3F);
        let base = _mm512_set1_epi32(CJK_BASE as i32);
        let limit = _mm512_set1_epi32(TABLE_LEN as i32);
        let zero = _mm512_setzero_si512();
        let fast_bit = _mm512_set1_epi32(0x80);

        while chars + BLOCK_CHARS <= max_chars {
            let p = src.as_ptr().add(3 * chars);
            let v = _mm512_maskz_loadu_epi8(BLOCK_BYTES, p.cast());
            let d = _mm512_and_si512(_mm512_permutexvar_epi8(spread, v), low3);

            // All 16 lanes must be 3-byte characters (lane j is only aligned
            // to a character if lanes 0..j are).
            let lead_ok = _mm512_cmpeq_epi32_mask(_mm512_and_si512(d, lead_hi), lead_3b);
            if lead_ok != 0xFFFF {
                break;
            }
            let cp = _mm512_or_si512(
                _mm512_or_si512(
                    _mm512_slli_epi32::<12>(_mm512_and_si512(d, m0f)),
                    _mm512_slli_epi32::<6>(_mm512_and_si512(_mm512_srli_epi32::<8>(d), m3f)),
                ),
                _mm512_and_si512(_mm512_srli_epi32::<16>(d), m3f),
            );
            let idx = _mm512_sub_epi32(cp, base);
            let in_table = _mm512_cmplt_epu32_mask(idx, limit);
            let packed =
                _mm512_mask_i32gather_epi32::<4>(d, in_table, idx, enc.as_ptr().cast::<i32>());

            // Stop at a slow entry (bit 7 clear) or a 4-byte output (sign
            // bit set: byte 3 is a continuation byte).
            let stop =
                _mm512_testn_epi32_mask(packed, fast_bit) | _mm512_cmplt_epi32_mask(packed, zero);
            let out = _mm512_permutexvar_epi8(compact, packed);
            if stop == 0 {
                _mm512_mask_storeu_epi8(dst.add(3 * chars).cast(), BLOCK_BYTES, out);
                chars += BLOCK_CHARS;
                continue;
            }
            let n = stop.trailing_zeros() as usize;
            _mm512_mask_storeu_epi8(dst.add(3 * chars).cast(), (1u64 << (3 * n)) - 1, out);
            chars += n;
            break;
        }
        (3 * chars, 3 * chars)
    }
}

/// AVX2 kernel: 16 characters per step, as two 8-character halves.
///
/// Each half loads bytes `0..16` and `8..24` of its 24-byte block into the
/// two 128-bit lanes, `vpshufb` moves characters 0-3 / 4-7 into dword lanes,
/// then decode, gather and pack back as in the AVX-512 kernel. Only whole
/// 16-character blocks are taken (like the AVX-512 kernel) so the scalar
/// loop's block-room bookkeeping is shared.
///
/// # Safety
///
/// See [`KernelFn`]; additionally the CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2(
    src: &[u8],
    dst: *mut u8,
    max_chars: usize,
    enc: &[u32; TABLE_LEN],
) -> (usize, usize) {
    use core::arch::x86_64::*;

    // Lane 0 holds src[0..16] (chars 0-3 at bytes 0..12), lane 1 holds
    // src[8..24] (chars 4-7 at bytes 4..16).
    const SPREAD2: [i8; 32] = [
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, //
        4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1,
    ];
    const COMPACT2: [i8; 32] = [
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, //
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
    ];

    let mut chars = 0usize;
    // SAFETY (whole block): each half reads `src[o..o + 16]` and
    // `src[o + 8..o + 24]` with `o + 24 <= 3 * (chars + 16) <= src.len()`.
    // Each half stores 16 bytes at `dst + w` and `dst + w + 12` with
    // `w <= 3 * chars + 24`, so the last byte written is below
    // `3 * chars + 52 <= 4 * (chars + 16) <= 4 * max_chars`. The gather reads
    // `enc[idx]` only for lanes with `0 <= idx < TABLE_LEN`.
    unsafe {
        let spread = _mm256_loadu_si256(SPREAD2.as_ptr().cast());
        let compact = _mm256_loadu_si256(COMPACT2.as_ptr().cast());
        let lead_hi = _mm256_set1_epi32(0xF0);
        let lead_3b = _mm256_set1_epi32(0xE0);
        let m0f = _mm256_set1_epi32(0x0F);
        let m3f = _mm256_set1_epi32(0x3F);
        let base = _mm256_set1_epi32(CJK_BASE as i32);
        let max_idx = _mm256_set1_epi32(TABLE_LEN as i32 - 1);
        let fast_bit = _mm256_set1_epi32(0x80);
        let zero = _mm256_setzero_si256();

        // Decode and look up 8 characters at `p`; returns the packed entries
        // and the lane mask of 3-byte lead bytes.
        let half = |p: *const u8| -> (__m256i, i32) {
            let v = _mm256_set_m128i(_mm_loadu_si128(p.add(8).cast()), _mm_loadu_si128(p.cast()));
            let d = _mm256_shuffle_epi8(v, spread);
            let lead_ok = _mm256_cmpeq_epi32(_mm256_and_si256(d, lead_hi), lead_3b);
            let cp = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_slli_epi32::<12>(_mm256_and_si256(d, m0f)),
                    _mm256_slli_epi32::<6>(_mm256_and_si256(_mm256_srli_epi32::<8>(d), m3f)),
                ),
                _mm256_and_si256(_mm256_srli_epi32::<16>(d), m3f),
            );
            let idx = _mm256_sub_epi32(cp, base);
            // Unsigned idx <= TABLE_LEN - 1.
            let in_table = _mm256_cmpeq_epi32(_mm256_min_epu32(idx, max_idx), idx);
            let packed = _mm256_mask_i32gather_epi32::<4>(
                d,
                enc.as_ptr().cast::<i32>(),
                idx,
                _mm256_and_si256(in_table, lead_ok),
            );
            (packed, _mm256_movemask_ps(_mm256_castsi256_ps(lead_ok)))
        };
        let stop_mask = |packed: __m256i| -> u32 {
            let slow = _mm256_cmpeq_epi32(_mm256_and_si256(packed, fast_bit), zero);
            let four = _mm256_cmpgt_epi32(zero, packed);
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(slow, four))) as u32
        };
        let store = |w: usize, packed: __m256i| {
            let out = _mm256_shuffle_epi8(packed, compact);
            _mm_storeu_si128(dst.add(w).cast(), _mm256_castsi256_si128(out));
            _mm_storeu_si128(dst.add(w + 12).cast(), _mm256_extracti128_si256::<1>(out));
        };

        while chars + BLOCK_CHARS <= max_chars {
            let p = src.as_ptr().add(3 * chars);
            let (a, lead_a) = half(p);
            let (b, lead_b) = half(p.add(24));
            if lead_a & lead_b != 0xFF {
                break;
            }
            let stop = stop_mask(a) | (stop_mask(b) << 8);
            // Lanes past a stop may be garbage: the contract allows it.
            store(3 * chars, a);
            store(3 * chars + 24, b);
            if stop == 0 {
                chars += BLOCK_CHARS;
                continue;
            }
            chars += stop.trailing_zeros() as usize;
            break;
        }
        (3 * chars, 3 * chars)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::{ConvertDirection, Tables};
    use crate::dict::DictData;

    /// Reference model of the kernel contract: whole blocks of 3-byte
    /// characters only, stopping at a slow entry or a 4-byte output.
    fn model(src: &[u8], max_chars: usize, enc: &[u32; TABLE_LEN]) -> (usize, Vec<u8>) {
        let mut out = Vec::new();
        let mut chars = 0;
        while chars + BLOCK_CHARS <= max_chars {
            let block = &src[3 * chars..3 * (chars + BLOCK_CHARS)];
            if block.as_chunks::<3>().0.iter().any(|c| c[0] & 0xF0 != 0xE0) {
                break;
            }
            for c in block.as_chunks::<3>().0 {
                let cp = ((c[0] as u32 & 0x0F) << 12)
                    | ((c[1] as u32 & 0x3F) << 6)
                    | (c[2] as u32 & 0x3F);
                let idx = cp.wrapping_sub(0x4E00) as usize;
                let packed = if idx < TABLE_LEN {
                    enc[idx]
                } else {
                    u32::from_le_bytes([c[0], c[1], c[2], 0])
                };
                if packed & 0x80 == 0 || packed >> 31 != 0 {
                    return (3 * chars, out);
                }
                out.extend_from_slice(&packed.to_le_bytes()[..3]);
                chars += 1;
            }
        }
        (3 * chars, out)
    }

    #[test]
    fn simd_kernel_matches_model() {
        #[allow(unused_mut)]
        let mut kernels: Vec<(&str, KernelFn)> = Vec::new();
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                kernels.push(("avx512vbmi", avx512vbmi_entry));
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                kernels.push(("avx2", avx2_entry));
            }
        }
        if kernels.is_empty() {
            eprintln!("no SIMD kernel on this CPU; skipping");
            return;
        }
        let dd = DictData::global();
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for direction in [
            ConvertDirection::ToSimplified,
            ConvertDirection::ToTraditional,
        ] {
            let tables = Tables::for_direction(dd, direction);
            let enc = tables.encoded.entries();
            // Characters of every class: fast, slow, 4-byte output, outside
            // the table (3-byte punctuation and U+4000..U+4DFF), non-3-byte.
            let slow: Vec<char> = (0..TABLE_LEN)
                .filter(|&i| enc[i] & 0x80 == 0)
                .map(|i| char::from_u32(0x4E00 + i as u32).unwrap())
                .collect();
            let four: Vec<char> = (0..TABLE_LEN)
                .filter(|&i| enc[i] & 0x80 != 0 && enc[i] >> 31 != 0)
                .map(|i| char::from_u32(0x4E00 + i as u32).unwrap())
                .collect();
            for iter in 0..3000 {
                let mut s = String::new();
                let n = (next() % 200) as usize;
                let rare = 1 + (iter % 64) as u64; // vary the density of stops
                for _ in 0..n {
                    let r = next();
                    let ch = match r % (rare * 8) {
                        0 if !slow.is_empty() => slow[(r >> 16) as usize % slow.len()],
                        1 if !four.is_empty() => four[(r >> 16) as usize % four.len()],
                        2 => ['，', '。', '\u{4DB5}', '\u{4000}', '\u{FFFD}', 'ア']
                            [(r >> 16) as usize % 6],
                        3 if r & 0x100 == 0 => ['a', 'é', '😀'][(r >> 16) as usize % 3],
                        _ => {
                            char::from_u32(0x4E00 + ((r >> 16) % TABLE_LEN as u64) as u32).unwrap()
                        },
                    };
                    s.push(ch);
                }
                let src = s.as_bytes();
                for max_chars in [
                    src.len() / 3,
                    (src.len() / 3).min(17),
                    (src.len() / 3).saturating_sub(5),
                ] {
                    let (want_consumed, want) = model(src, max_chars, enc);
                    for &(name, kernel) in &kernels {
                        let mut dst = vec![0u8; 4 * max_chars];
                        // SAFETY: `max_chars <= src.len() / 3` and `dst` holds
                        // `4 * max_chars` bytes; the CPU features were checked.
                        let (consumed, written) =
                            unsafe { kernel(src, dst.as_mut_ptr(), max_chars, enc) };
                        assert_eq!(
                            (consumed, &dst[..written]),
                            (want_consumed, &want[..]),
                            "{name} {direction:?} input={s:?} max_chars={max_chars}"
                        );
                    }
                }
            }
        }
    }
}
