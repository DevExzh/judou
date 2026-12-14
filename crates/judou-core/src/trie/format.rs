//! Judou trie binary format
//!
//! All integers are little-endian. The 16-byte header holds the magic
//! (u32), version (u16), reserved flags (u16), slot count (u32) and
//! value count (u32). Version 1 stores separate base and check arrays.
//! Version 2 stores eight bytes per slot in the following layout.
//!
//! A nonempty trie starts at cell 0. The first word holds the incoming
//! label in bits 0..16, the child row shift in bits 16..21 and four flags
//! in bits 28..32. The second word holds the child row's base cell index,
//! or four value bytes for a leaf. A leaf has both LEAF and TERMINAL set.
//! An internal terminal sets TERMINAL and stores its value in a separate
//! cell at base - 1 with label 0 and LEAF | TERMINAL. This represents
//! the v1 virtual NUL edge for exact and common-prefix walks. Longest
//! prefix stops before NUL.
//!
//! Labels must be below FREE_LABEL, which marks empty cells. Labels
//! 0..=255 denote bytes. Labels 256..LABEL_COUNT encode U+4000..=U+9FFF
//! in code point order. BYTE disables folding for an entire row if any
//! of its E4..E9 paths is incomplete or has invalid continuation bytes.
//!
//! Each parent owns a separate row. For n < 1024 children the initial
//! width is the next power of two at least n + floor(n / 2), minimum 1.
//! Larger rows have LABEL_COUNT slots and index directly by label.
//! The stored shift is 16 - ceil(log2(width)), so the first probe is
//! base + (label & (0xffff >> shift)). Collisions spill right without
//! wrapping. Insertion sets MORE on every occupied slot it passes and
//! extends the row as needed. A probe succeeds on a matching label and
//! advances on a mismatch only if MORE is set. An empty slot or the
//! final occupied slot in a chain therefore terminates a miss.
//!
//! Both versions end with the original value region, including four
//! bytes per value in builder order, then any dictionary payload.
//! Version 2 duplicates those four bytes in cells so walks avoid an
//! extra load. Dropping the table (about 1.4 MB for segmentation) would
//! change the public vals() and get_value(index) results and invalidate
//! pinyin payload offsets measured from the start of this region.

/// Judou trie magic, stored little-endian.
pub const MAGIC: u32 = 0x4A44_4F55;
/// Packed transitions. The reader also accepts version 1.
pub const VERSION: u16 = 2;
/// Magic, version, flags, number of slots and number of values.
pub const HEADER_SIZE: usize = 16;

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
