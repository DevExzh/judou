//! On-disk constants shared by the build script and the library.

/// Judou trie magic, stored little-endian.
pub const MAGIC: u32 = 0x4A44_4F55;
/// Packed transitions. The reader also accepts version 1.
pub const VERSION: u16 = 2;
/// Magic, version, flags, number of slots and number of values.
pub const HEADER_SIZE: usize = 16;

// Each v2 cell contains two little-endian words. The low 16 bits of
// the first word identify the incoming edge. Bits 16..21 encode the
// shift for this node's child table. The second word is the base of
// that table, or the four value bytes themselves for a leaf.
pub const CELL_SIZE: usize = 8;
pub const TERMINAL: u32 = 1 << 31;
pub const MORE: u32 = 1 << 30; // a colliding edge was placed further right
pub const BYTE: u32 = 1 << 29; // this row must consume individual bytes
pub const LEAF: u32 = 1 << 28;
pub const SHIFT: u32 = 16;
pub const FREE_LABEL: u32 = 0xffff;

// Labels 0..256 represent individual bytes. Reserve a disjoint range
// for U+4000..=U+9FFF (lead bytes E4..E9), including all common CJK.
pub const LABEL_COUNT: usize = 256 + 6 * 4096;

#[inline]
pub fn cjk_label(a: u8, b: u8, c: u8) -> u32 {
    (u32::from(a - 0xe4) << 12) + 256 + (u32::from(b & 63) << 6) + u32::from(c & 63)
}

/// Large rows (typically just the root) index directly by label.
/// Smaller power-of-two rows use low label bits and linear probing.
#[inline]
pub fn bucket(label: u32, meta: u32) -> usize {
    (label & (0xffff >> ((meta >> SHIFT) & 31))) as usize
}
