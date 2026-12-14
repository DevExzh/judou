//! Pinyin phrase keys, shared between build.rs and runtime.
pub(crate) const PHRASE_BYTES: usize = 1 << 17;

/// One bit per hashed pair of leading CJK scalars. Hash collisions only
/// cost a trie probe. A full trie match is required to accept a reading.
#[inline]
pub(crate) fn bit(a: u32, b: u32) -> usize {
    let pair = (a << 16) | b;
    (pair.wrapping_mul(0x9e37_79b9) >> (32 - (PHRASE_BYTES * 8).ilog2())) as usize
}

#[inline]
pub(crate) fn fold(table: &[u8], cp: u32) -> u32 {
    let off = cp.wrapping_sub(super::CJK_BASE) as usize;
    table
        .as_chunks::<2>()
        .0
        .get(off)
        .map_or(cp, |&bytes| u16::from_le_bytes(bytes) as u32)
}
