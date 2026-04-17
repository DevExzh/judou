//! Pure-Rust scalar implementations of the four SIMD scanner primitives.

/// Returns the byte offset of the first non-ASCII byte in `input`,
/// or `input.len()` if every byte satisfies `b < 0x80`.
#[inline]
#[allow(clippy::needless_range_loop)]
pub fn ascii_skip(input: &[u8]) -> usize {
    let mut i = 0;
    let chunks = input.len() / 8;
    for _ in 0..chunks {
        let block = u64::from_le_bytes(input[i..i + 8].try_into().unwrap());
        if block & 0x8080_8080_8080_8080 != 0 {
            for j in i..i + 8 {
                if input[j] >= 0x80 {
                    return j;
                }
            }
        }
        i += 8;
    }
    while i < input.len() {
        if input[i] >= 0x80 {
            return i;
        }
        i += 1;
    }
    input.len()
}

const CJK_LEAD_MIN: u8 = 0xE4;
const CJK_LEAD_MAX: u8 = 0xE9;

/// Returns a bitmask where bit N is set if `input[N]` is a UTF-8 lead byte
/// for a CJK Unified Ideograph (U+4E00..=U+9FFF).
/// Only first min(input.len(), 64) bytes examined.
/// For lead byte 0xE4, checks byte2 >= 0xB8 to exclude U+4000..U+4DFF.
#[inline]
pub fn cjk_classify(input: &[u8]) -> u64 {
    let len = input.len().min(64);
    let mut mask: u64 = 0;
    let mut i = 0;

    // SWAR (SIMD Within A Register) constants for word-at-a-time processing.
    //
    // We use the Hacker's Delight `hasbetween` technique to detect bytes in
    // [0xE4, 0xE9] (CJK lead bytes) across 8 bytes simultaneously.
    //
    // Step 1: XOR with 0x80 to map [0xE4, 0xE9] → [0x64, 0x69] (unsigned
    //         range within [0, 127]).
    // Step 2: Apply hasbetween(t, 0x64, 0x69) using the classic formulas:
    //         hasless(t, 0x6A) = (t - ONE*0x6A) & ~t & MASK_80
    //         hasmore(t, 0x63) = (t + ONE*0x3C) | t) & MASK_80
    //         candidates = hasless & hasmore
    //
    // This may produce rare false positives at byte boundaries (per Hacker's
    // Delight), so each candidate is validated byte-by-byte.
    const ONE: u64 = 0x0101_0101_0101_0101;
    const MASK_80: u64 = 0x8080_8080_8080_8080;
    const XOR_80: u64 = MASK_80; // 0x80 broadcast
    const SUB_6A: u64 = 0x6A * ONE; // broadcast(0x6A) for hasless
    const ADD_3C: u64 = 0x3C * ONE; // broadcast(127 - 0x63) for hasmore

    // Process 8 bytes at a time using SWAR
    while i + 8 <= len {
        let word = u64::from_le_bytes(input[i..i + 8].try_into().unwrap());

        // Map to signed-comparison space: [0xE4, 0xE9] → [0x64, 0x69]
        let t = word ^ XOR_80;

        // hasless(t, 0x6A): detects bytes < 0x6A (i.e. <= 0x69 = hi)
        let less = t.wrapping_sub(SUB_6A) & !t & MASK_80;
        // hasmore(t, 0x63): detects bytes > 0x63 (i.e. >= 0x64 = lo)
        let more = (t.wrapping_add(ADD_3C) | t) & MASK_80;
        // Intersection: bytes likely in [0x64, 0x69] (original [0xE4, 0xE9])
        let candidates = less & more;

        if candidates != 0 {
            // Validate each candidate byte and apply the 0xE4 boundary fixup.
            let mut bits = candidates;
            while bits != 0 {
                let bit_pos = bits.trailing_zeros() as usize;
                let byte_idx = i + bit_pos / 8;
                let b = input[byte_idx];
                if (CJK_LEAD_MIN..=CJK_LEAD_MAX).contains(&b) {
                    if b == CJK_LEAD_MIN {
                        if byte_idx + 1 < input.len() && input[byte_idx + 1] >= 0xB8 {
                            mask |= 1u64 << byte_idx;
                        }
                    } else {
                        mask |= 1u64 << byte_idx;
                    }
                }
                bits &= bits - 1; // clear lowest set bit
            }
        }

        i += 8;
    }

    // Process remaining tail bytes individually (0-7 bytes)
    while i < len {
        let b = input[i];
        if (CJK_LEAD_MIN..=CJK_LEAD_MAX).contains(&b) {
            if b == CJK_LEAD_MIN {
                if i + 1 < input.len() && input[i + 1] >= 0xB8 {
                    mask |= 1u64 << i;
                }
            } else {
                mask |= 1u64 << i;
            }
        }
        i += 1;
    }

    mask
}

pub const CJK_TABLE_LEN: usize = 0x5200;
pub const CJK_BASE: u32 = 0x4E00;
pub const CJK_LAST: u32 = 0x9FFF;

/// For each codepoint in `codepoints`:
///  - if in range U+4E00..=U+9FFF, write `table[codepoint - 0x4E00]` to `output`.
///  - otherwise, write `0`.
#[inline]
pub fn bulk_map(codepoints: &[u32], table: &[u32], output: &mut [u32]) {
    assert!(
        table.len() >= CJK_TABLE_LEN,
        "table must have at least {CJK_TABLE_LEN} entries"
    );
    assert!(
        output.len() >= codepoints.len(),
        "output buffer too small: need {}, got {}",
        codepoints.len(),
        output.len()
    );
    for (i, &cp) in codepoints.iter().enumerate() {
        if (CJK_BASE..=CJK_LAST).contains(&cp) {
            output[i] = table[(cp - CJK_BASE) as usize];
        } else {
            output[i] = 0;
        }
    }
}

/// Same as bulk_map but with u16 values for pinyin syllable indices.
#[inline]
pub fn pinyin_gather(codepoints: &[u32], table: &[u16], output: &mut [u16]) {
    assert!(
        table.len() >= CJK_TABLE_LEN,
        "table must have at least {CJK_TABLE_LEN} entries"
    );
    assert!(
        output.len() >= codepoints.len(),
        "output buffer too small: need {}, got {}",
        codepoints.len(),
        output.len()
    );
    for (i, &cp) in codepoints.iter().enumerate() {
        if (CJK_BASE..=CJK_LAST).contains(&cp) {
            output[i] = table[(cp - CJK_BASE) as usize];
        } else {
            output[i] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ─── ascii_skip tests ───────────────────────────────────────────────

    #[test]
    fn ascii_skip_empty() {
        assert_eq!(ascii_skip(b""), 0);
    }

    #[test]
    fn ascii_skip_all_ascii() {
        assert_eq!(ascii_skip(b"Hello, world!"), 13);
    }

    #[test]
    fn ascii_skip_starts_non_ascii() {
        let input = "我".as_bytes();
        assert_eq!(ascii_skip(input), 0);
    }

    #[test]
    fn ascii_skip_mixed() {
        // "Hello 我" — 6 ASCII bytes then 3-byte CJK
        let input = "Hello \u{6211}".as_bytes();
        assert_eq!(ascii_skip(input), 6);
    }

    #[test]
    fn ascii_skip_long_ascii_then_cjk() {
        // 64 'A's then "中"
        let mut v = vec![b'A'; 64];
        v.extend_from_slice("中".as_bytes());
        assert_eq!(ascii_skip(&v), 64);
    }

    #[test]
    fn ascii_skip_boundary_0x7f() {
        // 0x7F is still ASCII
        assert_eq!(ascii_skip(&[0x7F]), 1);
    }

    #[test]
    fn ascii_skip_boundary_0x80() {
        // 0x80 is NOT ASCII
        assert_eq!(ascii_skip(&[0x80]), 0);
    }

    #[test]
    fn ascii_skip_two_byte_utf8() {
        // "café" — c(63) a(61) f(66) then é = C3 A9
        let input = "café".as_bytes();
        assert_eq!(ascii_skip(input), 3);
    }

    #[test]
    fn ascii_skip_four_byte_utf8() {
        // "Hi😀" — H(48) i(69) then F0 9F 98 80
        let input = "Hi😀".as_bytes();
        assert_eq!(ascii_skip(input), 2);
    }

    #[test]
    fn ascii_skip_exactly_8_bytes() {
        assert_eq!(ascii_skip(b"abcdefgh"), 8);
    }

    #[test]
    fn ascii_skip_9_bytes_last_non_ascii() {
        let mut v = vec![b'a'; 8];
        v.push(0x80);
        assert_eq!(ascii_skip(&v), 8);
    }

    // ─── cjk_classify tests ────────────────────────────────────────────

    #[test]
    fn cjk_classify_empty() {
        assert_eq!(cjk_classify(b""), 0);
    }

    #[test]
    fn cjk_classify_all_ascii() {
        assert_eq!(cjk_classify(b"Hello"), 0);
    }

    #[test]
    fn cjk_classify_single_cjk() {
        // "中" = E4 B8 AD → bit 0 set
        let input = "中".as_bytes();
        assert_eq!(cjk_classify(input) & 1, 1);
    }

    #[test]
    fn cjk_classify_first_cjk_codepoint() {
        // U+4E00 "一" = E4 B8 80
        let input = "\u{4E00}".as_bytes();
        assert_eq!(cjk_classify(input) & 1, 1);
    }

    #[test]
    fn cjk_classify_last_cjk_codepoint() {
        // U+9FFF = E9 BF BF
        let input = "\u{9FFF}".as_bytes();
        assert_eq!(cjk_classify(input) & 1, 1);
    }

    #[test]
    fn cjk_classify_just_below_cjk() {
        // U+4DFF = E4 B7 BF — lead byte 0xE4 but byte2 = 0xB7 < 0xB8
        let input = "\u{4DFF}".as_bytes();
        assert_eq!(cjk_classify(input), 0);
    }

    #[test]
    fn cjk_classify_just_above_cjk() {
        // U+A000 = EA 80 80 — lead byte 0xEA > CJK_LEAD_MAX (0xE9)
        let input = "\u{A000}".as_bytes();
        assert_eq!(cjk_classify(input), 0);
    }

    #[test]
    fn cjk_classify_mixed_content() {
        // "Hi我们ok"
        // H(48) i(69) 我(E4 B8 91) 们(E4 BB AC) o(6F) k(6B)
        // bytes: [48, 69, E4, B8, 91, E4, BB, AC, 6F, 6B]
        // CJK lead at index 2 (E4, byte2=B8>=B8 → set) and index 5 (E4, byte2=BB>=B8 → set)
        let input = "Hi我们ok".as_bytes();
        let mask = cjk_classify(input);
        assert_ne!(mask & (1 << 2), 0, "bit 2 should be set for 我");
        assert_ne!(mask & (1 << 5), 0, "bit 5 should be set for 们");
        // ASCII positions should NOT be set
        assert_eq!(mask & (1 << 0), 0);
        assert_eq!(mask & (1 << 1), 0);
    }

    #[test]
    fn cjk_classify_all_cjk() {
        // "中国人" = 3 CJK chars, each 3 bytes → 9 bytes total
        // indices 0, 3, 6 are lead bytes
        let input = "中国人".as_bytes();
        let mask = cjk_classify(input);
        assert_ne!(mask & (1 << 0), 0);
        assert_ne!(mask & (1 << 3), 0);
        assert_ne!(mask & (1 << 6), 0);
    }

    #[test]
    fn cjk_classify_two_byte_non_cjk() {
        // "é" = C3 A9 — not a 3-byte lead in CJK range
        let input = "é".as_bytes();
        assert_eq!(cjk_classify(input), 0);
    }

    #[test]
    fn cjk_classify_four_byte_non_cjk() {
        // U+20000 = F0 A0 80 80 — 4-byte sequence, not CJK lead range
        let input = "\u{20000}".as_bytes();
        assert_eq!(cjk_classify(input), 0);
    }

    #[test]
    fn cjk_classify_truncated_at_64() {
        // Build input with CJK char starting at byte 63 — lead byte at 63 is within
        // the 64-byte window, but a char at byte 64 should be ignored.
        let mut v = vec![b'A'; 63];
        v.extend_from_slice("中".as_bytes()); // bytes 63, 64, 65
        let mask = cjk_classify(&v);
        // Byte 63 is within window → bit 63 should be set
        assert_ne!(mask & (1u64 << 63), 0);
    }

    #[test]
    fn cjk_classify_e4_boundary_byte2() {
        // E4 B7 xx → byte2 = 0xB7 < 0xB8 → NOT CJK
        let below = b"\xE4\xB7\xBF";
        assert_eq!(cjk_classify(below), 0);

        // E4 B8 xx → byte2 = 0xB8 >= 0xB8 → IS CJK
        let at = b"\xE4\xB8\x80";
        assert_ne!(cjk_classify(at) & 1, 0);
    }

    // ─── bulk_map tests ────────────────────────────────────────────────

    fn make_test_table_u32() -> Vec<u32> {
        (0..CJK_TABLE_LEN)
            .map(|i| CJK_BASE + i as u32 + 1)
            .collect()
    }

    #[test]
    fn bulk_map_empty() {
        let table = make_test_table_u32();
        let mut output = [];
        bulk_map(&[], &table, &mut output);
        // No panic, no output to check
    }

    #[test]
    fn bulk_map_in_range() {
        let table = make_test_table_u32();
        let codepoints = [0x4E00u32, 0x4E01, 0x9FFF];
        let mut output = [0u32; 3];
        bulk_map(&codepoints, &table, &mut output);
        assert_eq!(output[0], table[0]);
        assert_eq!(output[1], table[1]);
        assert_eq!(output[2], table[(0x9FFF - CJK_BASE) as usize]);
    }

    #[test]
    fn bulk_map_out_of_range() {
        let table = make_test_table_u32();
        let codepoints = [0x0041u32, 0x00E9, 0xA000, 0x20000];
        let mut output = [0xFFu32; 4];
        bulk_map(&codepoints, &table, &mut output);
        assert_eq!(output, [0, 0, 0, 0]);
    }

    #[test]
    fn bulk_map_mixed() {
        let table = make_test_table_u32();
        let codepoints = [0x0041u32, 0x4E00, 0x00E9, 0x9FFF];
        let mut output = [0u32; 4];
        bulk_map(&codepoints, &table, &mut output);
        assert_eq!(output[0], 0);
        assert_eq!(output[1], table[0]);
        assert_eq!(output[2], 0);
        assert_eq!(output[3], table[(0x9FFF - CJK_BASE) as usize]);
    }

    #[test]
    fn bulk_map_boundary_codepoints() {
        let table = make_test_table_u32();
        // Just below, first, last, just above
        let codepoints = [0x4DFFu32, 0x4E00, 0x9FFF, 0xA000];
        let mut output = [0u32; 4];
        bulk_map(&codepoints, &table, &mut output);
        assert_eq!(output[0], 0);
        assert_eq!(output[1], table[0]);
        assert_eq!(output[2], table[(0x9FFF - CJK_BASE) as usize]);
        assert_eq!(output[3], 0);
    }

    // ─── pinyin_gather tests ───────────────────────────────────────────

    fn make_test_table_u16() -> Vec<u16> {
        (0..CJK_TABLE_LEN as u16).collect()
    }

    #[test]
    fn pinyin_gather_empty() {
        let table = make_test_table_u16();
        let mut output = [];
        pinyin_gather(&[], &table, &mut output);
    }

    #[test]
    fn pinyin_gather_in_range() {
        let table = make_test_table_u16();
        let codepoints = [0x4E00u32, 0x4E01, 0x9FFF];
        let mut output = [0u16; 3];
        pinyin_gather(&codepoints, &table, &mut output);
        assert_eq!(output[0], table[0]);
        assert_eq!(output[1], table[1]);
        assert_eq!(output[2], table[(0x9FFF - CJK_BASE) as usize]);
    }

    #[test]
    fn pinyin_gather_out_of_range() {
        let table = make_test_table_u16();
        let codepoints = [0x0041u32, 0xA000];
        let mut output = [0xFFu16; 2];
        pinyin_gather(&codepoints, &table, &mut output);
        assert_eq!(output, [0, 0]);
    }

    #[test]
    fn pinyin_gather_boundary_codepoints() {
        let table = make_test_table_u16();
        let codepoints = [0x4DFFu32, 0x4E00, 0x9FFF, 0xA000];
        let mut output = [0u16; 4];
        pinyin_gather(&codepoints, &table, &mut output);
        assert_eq!(output[0], 0);
        assert_eq!(output[1], table[0]);
        assert_eq!(output[2], table[(0x9FFF - CJK_BASE) as usize]);
        assert_eq!(output[3], 0);
    }
}
