// crates/judou-core/src/convert/kernel.rs

//! Bulk conversion kernels for runs of 3-byte UTF-8 characters.
//!
//! A kernel converts the longest prefix of its input made of 3-byte
//! characters whose pre-encoded table entry is "fast" (see
//! `EncodedTable`), writing the packed outputs back to back. It stops at the
//! first character that is not 3 bytes long, or whose entry is 0 (slow path),
//! and the caller handles that character. SIMD kernels may additionally stop
//! early at any character (for example a 4-byte output); the caller treats
//! every stop the same way, so stopping early only costs speed.

use super::{CJK_BASE, TABLE_LEN};

/// Kernel signature: `(src, dst, max_chars, entries) -> (consumed, written)`.
///
/// # Safety
///
/// Callers must guarantee `max_chars <= src.len() / 3` and that `dst` is
/// valid for writes of `4 * max_chars` bytes. The kernel converts at most
/// `max_chars` characters, consumes `3 * k` input bytes for some
/// `k <= max_chars`, and writes exactly the returned number of bytes at
/// `dst[..written]` (whole UTF-8 characters); it may also clobber
/// `dst[written..4 * max_chars]`.
pub(super) type KernelFn = unsafe fn(&[u8], *mut u8, usize, &[u32; TABLE_LEN]) -> (usize, usize);

/// Below this many characters of spare output room the caller grows the
/// buffer before calling a kernel.
pub(super) const KERNEL_MIN_CHARS: usize = 16;

/// Pick the best kernel for this CPU (detected once per process).
pub(super) fn select() -> KernelFn {
    scalar
}

/// Portable kernel.
///
/// # Safety
///
/// See [`KernelFn`].
pub(super) unsafe fn scalar(
    src: &[u8],
    dst: *mut u8,
    max_chars: usize,
    enc: &[u32; TABLE_LEN],
) -> (usize, usize) {
    let mut written = 0usize;
    let mut chars = 0usize;
    for c in src[..3 * max_chars].chunks_exact(3) {
        let (b0, b1, b2) = (c[0], c[1], c[2]);
        if b0 & 0xF0 != 0xE0 {
            break;
        }
        let cp = ((b0 as u32 & 0x0F) << 12) | ((b1 as u32 & 0x3F) << 6) | (b2 as u32 & 0x3F);
        let idx = cp.wrapping_sub(CJK_BASE) as usize;
        let packed = if idx < TABLE_LEN {
            enc[idx]
        } else {
            u32::from_le_bytes([b0, b1, b2, 0])
        };
        if packed == 0 {
            break;
        }
        // SAFETY: `chars < max_chars` and every character so far wrote at
        // most 4 bytes, so `written + 4 <= 4 * max_chars`: inside the room
        // the caller guaranteed.
        unsafe {
            dst.add(written)
                .cast::<[u8; 4]>()
                .write_unaligned(packed.to_le_bytes());
        }
        written += 3 + (packed >> 31) as usize;
        chars += 1;
    }
    (3 * chars, written)
}
