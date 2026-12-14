//! Zero-copy trie lookup.
//!
//! [`VERSION`] changed from 1 (split base and check arrays) to 2 (packed
//! cells with inline values). [`DATrie::from_bytes`] accepts both formats.
//! In version 2 a matched value borrows from the cells. [`DATrie::vals`]
//! still exposes the original indexed table and any appended payload.

use core::fmt;

// -- Binary format constants --------------------------------------------------

use super::format::CELL_SIZE;
pub use super::format::{HEADER_SIZE, MAGIC, VERSION};

// -- Error type ---------------------------------------------------------------

/// Errors that can occur when loading a trie from binary data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrieError {
    /// The data is shorter than the minimum header size.
    TooShort,
    /// The magic number does not match `MAGIC`.
    BadMagic,
    /// The version field is not supported.
    UnsupportedVersion,
    /// The base/check slice pointer is not 4-byte aligned.
    UnalignedData,
    /// The declared sizes exceed the available data.
    Truncated,
}

impl fmt::Display for TrieError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => write!(f, "data too short for trie header"),
            Self::BadMagic => write!(f, "invalid magic number"),
            Self::UnsupportedVersion => write!(f, "unsupported trie version"),
            Self::UnalignedData => write!(f, "data not 4-byte aligned"),
            Self::Truncated => write!(f, "data truncated: declared size exceeds buffer"),
        }
    }
}

impl std::error::Error for TrieError {}

// -- DATrie -------------------------------------------------------------------

/// The split arrays in v1 and the interleaved cells in v2 are both
/// borrowed directly from the caller's blob.
#[derive(Debug)]
enum States<'a> {
    Legacy(Legacy<'a>),
    Packed(&'a [Cell]),
}

/// Version 1 uses one transition per byte. The two arrays have equal length.
#[derive(Debug)]
struct Legacy<'a> {
    base: &'a [i32],
    check: &'a [u32],
}

impl Legacy<'_> {
    fn step(&self, state: usize, byte: u8) -> Option<usize> {
        let next = (self.base[state] as usize).wrapping_add(byte as usize);
        (self.check.get(next) == Some(&(state as u32))).then_some(next)
    }

    fn value_index(&self, state: usize) -> Option<usize> {
        let mut leaf = self.base[state];
        if leaf >= 0 {
            // Internal terminal via a virtual NUL child.
            leaf = self.base[self.step(state, 0)?];
        }
        (leaf < 0).then_some(!leaf as usize)
    }

    #[inline(never)]
    fn exact(&self, key: &[u8]) -> Option<usize> {
        if self.base.is_empty() {
            return None;
        }
        let mut state = 0;
        for &byte in key {
            state = self.step(state, byte)?;
        }
        self.value_index(state)
    }

    #[inline(never)]
    fn longest(&self, input: &[u8]) -> Option<(usize, usize)> {
        if self.base.is_empty() {
            return None;
        }
        let mut state = 0;
        let mut last = self.value_index(state).map(|index| (0, index));
        for (pos, &byte) in input.iter().enumerate() {
            if byte == 0 || self.base[state] < 0 {
                break;
            }
            let Some(next) = self.step(state, byte) else {
                break;
            };
            state = next;
            if let Some(index) = self.value_index(state) {
                last = Some((pos + 1, index));
            }
        }
        last
    }

    // Pass the cursor by value so the inlined packed path need not
    // spill the entire iterator for the out-of-line legacy call.
    #[inline(never)]
    fn next_legacy(
        &self,
        mut state: usize,
        pos: usize,
        input: &[u8],
    ) -> Option<(usize, usize, usize)> {
        for (i, &byte) in input[pos..].iter().enumerate() {
            state = self.step(state, byte)?;
            if let Some(index) = self.value_index(state) {
                return Some((state, pos + i + 1, index));
            }
        }
        None
    }
}

/// A zero-copy trie backed by a binary blob from
/// [`serialize_trie`](super::build::serialize_trie). Version 2 packs
/// each transition and its terminal flag in a single cell. Leaf values
/// are inline and internal values precede their child tables. Version 1
/// double-array dictionaries remain readable.
#[derive(Debug)]
pub struct DATrie<'a> {
    states: States<'a>,
    vals: &'a [u8],
}

impl<'a> DATrie<'a> {
    // -- Constructors ---------------------------------------------------------

    /// Create an empty trie that matches nothing.
    ///
    /// Useful as a placeholder in tests or when a dictionary is
    /// not available.
    pub fn empty() -> Self {
        Self {
            states: States::Legacy(Legacy {
                base: &[],
                check: &[],
            }),
            vals: &[],
        }
    }

    /// Deserialize a `DATrie` from a binary blob, zero-copy.
    ///
    /// A nonempty blob must be 4-byte aligned. Both versions use a
    /// 16-byte little-endian header (magic, version, flags, state and
    /// value counts), then the states, then the original value region.
    /// Version 1 has two arrays of 32-bit words. Version 2 stores
    /// 8-byte cells (label and flags, child offset or inline value).
    pub fn from_bytes(data: &'a [u8]) -> Result<Self, TrieError> {
        if data.len() < HEADER_SIZE {
            return Err(TrieError::TooShort);
        }

        // -- Parse header -----------------------------------------------------
        let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if magic != MAGIC {
            return Err(TrieError::BadMagic);
        }

        let version = u16::from_le_bytes([data[4], data[5]]);
        if version == VERSION {
            let len = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
            let end = len
                .checked_mul(CELL_SIZE)
                .and_then(|n| HEADER_SIZE.checked_add(n))
                .ok_or(TrieError::Truncated)?;
            let cells = data.get(HEADER_SIZE..end).ok_or(TrieError::Truncated)?;
            if !cells.is_empty() && !(cells.as_ptr() as usize).is_multiple_of(4) {
                return Err(TrieError::UnalignedData);
            }
            return Ok(Self {
                states: States::Packed(cells.as_chunks::<CELL_SIZE>().0),
                vals: &data[end..],
            });
        }
        if version != 1 {
            return Err(TrieError::UnsupportedVersion);
        }

        // flags at [6..8] -- reserved, ignored for now.

        let num_states = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        // Bytes [12..16] hold `num_values` in the on-disk format; the
        // runtime no longer reads it (value-region layout is derived
        // from `vals.len()` and the per-call decoder).

        // -- Compute slice boundaries -----------------------------------------
        let base_offset = HEADER_SIZE;
        if num_states > (data.len() - HEADER_SIZE) / 8 {
            return Err(TrieError::Truncated);
        }
        let base_size = num_states * 4;
        let check_offset = base_offset + base_size;
        let check_size = num_states * 4;
        let vals_offset = check_offset + check_size;

        if vals_offset > data.len() {
            return Err(TrieError::Truncated);
        }

        // When num_states is 0, there are no slices to cast, so skip
        // alignment checks and pointer casts entirely.
        if num_states == 0 {
            return Ok(Self {
                vals: &data[vals_offset..],
                ..Self::empty()
            });
        }

        // -- Alignment check --------------------------------------------------
        // The header is 16 bytes, so base_offset (16) is always
        // 4-byte aligned. check_offset = 16 + 4*N is also aligned.
        // We still verify at runtime to be safe.
        let base_ptr = data[base_offset..].as_ptr();
        if !(base_ptr as usize).is_multiple_of(4) {
            return Err(TrieError::UnalignedData);
        }
        let check_ptr = data[check_offset..].as_ptr();
        if !(check_ptr as usize).is_multiple_of(4) {
            return Err(TrieError::UnalignedData);
        }

        // -- Cast aligned slices ----------------------------------------------
        // SAFETY: we verified alignment and bounds above. The
        // binary format guarantees these regions contain valid
        // little-endian i32/u32 values.
        let base: &[i32] =
            unsafe { core::slice::from_raw_parts(base_ptr as *const i32, num_states) };
        let check: &[u32] =
            unsafe { core::slice::from_raw_parts(check_ptr as *const u32, num_states) };
        Ok(Self {
            states: States::Legacy(Legacy { base, check }),
            vals: &data[vals_offset..],
        })
    }

    // -- Core operations ------------------------------------------------------

    /// Exact-match lookup: is `key` present in the trie?
    ///
    /// Returns the associated value bytes if the key is found, or
    /// `None` otherwise. The returned slice borrows from the binary
    /// blob and its interpretation is dictionary-specific
    /// (e.g., 4 bytes for a `u32` frequency, 2 bytes for a `u16`
    /// syllable index).
    #[inline(always)]
    pub fn exact_match(&self, key: &[u8]) -> Option<&'a [u8]> {
        match &self.states {
            States::Packed([]) => None,
            States::Packed(cells) => Nodes(cells).exact(key),
            States::Legacy(legacy) => legacy.exact(key).map(|i| self.value_bytes(i)),
        }
    }

    /// Return an iterator that yields every prefix of `input` that
    /// is a key in the trie.
    ///
    /// Each item is `(end_byte_offset, value_bytes)` where
    /// `end_byte_offset` is the exclusive byte position in `input`
    /// where the matched prefix ends.
    ///
    /// This is the workhorse for DAG construction (segmentation)
    /// and pinyin phrase matching.
    #[inline]
    pub fn common_prefix_iter<'b>(&'b self, input: &'b [u8]) -> CommonPrefixIter<'a, 'b>
    where
        'a: 'b,
    {
        CommonPrefixIter {
            trie: self,
            input,
            state: 0,
            pos: 0,
            done: self.num_states() == 0,
        }
    }

    /// Find the longest prefix of `input` that is a key in the trie.
    ///
    /// Returns `Some((matched_byte_len, value_bytes))` for the
    /// longest match, or `None` if no prefix matches.
    ///
    /// Used by max-match segmentation and T/S conversion.
    #[inline(always)]
    pub fn longest_prefix_match(&self, input: &[u8]) -> Option<(usize, &'a [u8])> {
        match &self.states {
            States::Packed([]) => None,
            States::Packed(cells) => Nodes(cells).longest(input),
            States::Legacy(legacy) => legacy
                .longest(input)
                .map(|(end, i)| (end, self.value_bytes(i))),
        }
    }

    /// Longest match in a baked, CJK-only packed trie. Consumes decoded
    /// scalars directly and counts characters instead of UTF-8 bytes.
    #[inline(always)]
    pub(crate) fn longest_cjk_prefix(
        &self,
        cps: impl Iterator<Item = u32>,
    ) -> Option<(usize, &'a [u8])> {
        match &self.states {
            States::Packed(cells) if !cells.is_empty() => Nodes(cells).longest_cjk(cps),
            _ => None,
        }
    }

    // -- Value access helpers -------------------------------------------------

    /// Extract value bytes for a given value index.
    ///
    /// The value region uses a simple 4-byte-per-value layout for
    /// fixed-size dictionaries (seg, pinyin char), and a
    /// length-prefixed variable-length layout for string-valued
    /// dictionaries (T/S phrases, pinyin phrases).
    ///
    /// For fixed-size values (the common case), this returns a
    /// 4-byte slice at `index * 4`. The caller reinterprets as
    /// `u32`, `u16`, etc.
    ///
    /// For variable-length values, a separate offset table is
    /// prepended to `vals`. The first `num_values * 4` bytes of
    /// `vals` are a `[u32; num_values]` offset table, followed by
    /// the raw value data. `offsets[i]` gives the start byte of
    /// value `i` within the data portion; the length extends to
    /// `offsets[i+1]` (or end of vals for the last entry).
    fn value_bytes(&self, index: usize) -> &'a [u8] {
        // Fixed-size 4-byte values (simple case).
        // Variable-length decoding is deferred to dict-specific
        // wrapper methods (get_string, get_phrase_pinyin, etc.)
        // which reinterpret the raw bytes.
        self.vals.as_chunks::<4>().0.get(index).map_or(&[], |v| v)
    }

    /// Read a `u32` value at the given value index.
    ///
    /// Used by the segmentation DAG to read word frequencies.
    pub fn get_value(&self, index: u32) -> u32 {
        let bytes = self.value_bytes(index as usize);
        if bytes.len() >= 4 {
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        } else {
            0
        }
    }

    /// Read a NUL-terminated or length-prefixed replacement string
    /// from the value region at the given byte offset.
    ///
    /// The offset points into `vals` past the fixed-value area.
    /// Used by T/S conversion to retrieve phrase replacement strings.
    pub fn get_string(&self, value_bytes: &[u8]) -> &'a str {
        // The value bytes encode a u32 offset into the vals region.
        if value_bytes.len() < 4 {
            return "";
        }
        let offset = u32::from_le_bytes([
            value_bytes[0],
            value_bytes[1],
            value_bytes[2],
            value_bytes[3],
        ]) as usize;

        // String table entries are length-prefixed:
        //   [len: u16][utf8_bytes: [u8; len]]
        if offset + 2 > self.vals.len() {
            return "";
        }
        let str_len = u16::from_le_bytes([self.vals[offset], self.vals[offset + 1]]) as usize;
        let str_start = offset + 2;
        let str_end = str_start + str_len;
        if str_end > self.vals.len() {
            return "";
        }
        // SAFETY: the build step guarantees valid UTF-8.
        core::str::from_utf8(&self.vals[str_start..str_end]).unwrap_or("")
    }

    /// Decode per-character pinyin syllable indices from a phrase
    /// trie value.
    ///
    /// The value at `value_bytes` encodes:
    ///   [char_count: u8][idx0: u16][idx1: u16]...[idxN: u16]
    ///
    /// Returns the syllable strings by indexing into `syllables`.
    pub fn get_phrase_pinyin(&self, value_bytes: &[u8], syllables: &[&str]) -> Vec<String> {
        // value_bytes is typically 4 bytes encoding an offset.
        if value_bytes.len() < 4 {
            return Vec::new();
        }
        let offset = u32::from_le_bytes([
            value_bytes[0],
            value_bytes[1],
            value_bytes[2],
            value_bytes[3],
        ]) as usize;

        if offset >= self.vals.len() {
            return Vec::new();
        }
        let char_count = self.vals[offset] as usize;
        let mut result = Vec::with_capacity(char_count);
        let mut pos = offset + 1;
        for _ in 0..char_count {
            if pos + 2 > self.vals.len() {
                break;
            }
            let idx = u16::from_le_bytes([self.vals[pos], self.vals[pos + 1]]) as usize;
            if idx < syllables.len() {
                result.push(syllables[idx].to_owned());
            }
            pos += 2;
        }
        result
    }

    /// Get the first syllable index from a phrase pinyin entry.
    pub fn get_first_pinyin_index(&self, value_bytes: &[u8]) -> Option<u16> {
        if value_bytes.len() < 4 {
            return None;
        }
        let offset = u32::from_le_bytes([
            value_bytes[0],
            value_bytes[1],
            value_bytes[2],
            value_bytes[3],
        ]) as usize;

        if offset >= self.vals.len() {
            return None;
        }
        let char_count = self.vals[offset] as usize;
        if char_count == 0 {
            return None;
        }
        let pos = offset + 1;
        if pos + 2 > self.vals.len() {
            return None;
        }
        Some(u16::from_le_bytes([self.vals[pos], self.vals[pos + 1]]))
    }

    /// Borrow the raw LE-`u16` byte slice holding the syllable indices
    /// for a phrase entry, without allocating.
    ///
    /// Returns `Some(slice)` where `slice.len() == count * 2` (each
    /// syllable index is two little-endian bytes inside `self.vals`),
    /// or `None` if `value_bytes` or the decoded offset is malformed.
    /// The returned slice borrows from the trie's value region, whose
    /// lifetime is tied to `&self` and ultimately to `DictData::global()`
    /// (i.e. `'static` for the production converter).
    ///
    /// Used by the Stage-2 `convert_plain_borrowed_scalar` hot path to avoid
    /// the per-match `Vec<u16>` allocation that
    /// [`Self::get_phrase_pinyin_indices`] incurs; callers are expected
    /// to iterate the slice two bytes at a time with
    /// `u16::from_le_bytes`.
    #[inline]
    pub fn phrase_pinyin_indices_bytes(
        &self,
        value_bytes: &[u8],
        expected_count: usize,
    ) -> Option<&'a [u8]> {
        if value_bytes.len() < 4 {
            return None;
        }
        let offset = u32::from_le_bytes([
            value_bytes[0],
            value_bytes[1],
            value_bytes[2],
            value_bytes[3],
        ]) as usize;

        if offset >= self.vals.len() {
            return None;
        }
        let char_count = self.vals[offset] as usize;
        let count = char_count.min(expected_count);
        let start = offset + 1;
        let end = start + count * 2;
        if end > self.vals.len() {
            return None;
        }
        Some(&self.vals[start..end])
    }

    /// Get syllable indices for a phrase entry.
    ///
    /// Thin shim over [`Self::phrase_pinyin_indices_bytes`]: decodes the
    /// borrowed LE-`u16` byte slice into an owned `Vec<u16>`. Returns an
    /// empty `Vec` when the value region is malformed or truncated — the
    /// same fall-through the zero-alloc reader uses, so Plain /
    /// tone-mark / heteronym lanes all agree on truncation semantics
    /// (treat a truncated value region as empty rather than returning a
    /// partial prefix). In practice the baked blob's build-time
    /// invariants make the malformed case unreachable; this keeps the
    /// two readers consistent on defensive behaviour.
    pub fn get_phrase_pinyin_indices(&self, value_bytes: &[u8], expected_count: usize) -> Vec<u16> {
        let Some(slice) = self.phrase_pinyin_indices_bytes(value_bytes, expected_count) else {
            return Vec::new();
        };
        let (pairs, _) = slice.as_chunks::<2>();
        pairs.iter().map(|&c| u16::from_le_bytes(c)).collect()
    }

    /// Get the default pinyin reading index for a single character.
    ///
    /// Looks up the character as a single-char key in this phrase
    /// trie. Returns the syllable index if found.
    pub fn default_reading(&self, ch: char) -> Option<u16> {
        let mut buf = [0u8; 4];
        let key = ch.encode_utf8(&mut buf);
        let val = self.exact_match(key.as_bytes())?;
        self.get_first_pinyin_index(val)
    }

    /// Return all known readings for a polyphonic character.
    ///
    /// This searches for a special heteronym entry keyed by the
    /// character. The entry contains all syllable indices.
    pub fn all_readings_for_char(&self, ch: char, syllables: &[&str]) -> Option<Vec<String>> {
        let mut buf = [0u8; 4];
        let key = ch.encode_utf8(&mut buf);
        let val = self.exact_match(key.as_bytes())?;
        let readings = self.get_phrase_pinyin(val, syllables);
        if readings.is_empty() {
            None
        } else {
            Some(readings)
        }
    }

    /// Number of storage slots, including any unused transition slots.
    pub fn num_states(&self) -> usize {
        match &self.states {
            States::Packed(cells) => cells.len(),
            States::Legacy(legacy) => legacy.base.len(),
        }
    }

    /// Storage and byte stride for trie matches. Values occupy the last
    /// four bytes of each slot (the second word of a packed cell, or the
    /// entire slot in the legacy value table).
    pub(crate) fn value_storage(&self) -> (&'a [u8], usize) {
        match self.states {
            States::Packed(cells) => (cells.as_flattened(), CELL_SIZE),
            States::Legacy(_) => (self.vals, 4),
        }
    }

    /// Raw access to the value byte region (for dict-specific
    /// deserialization).
    pub fn vals(&self) -> &'a [u8] {
        self.vals
    }
}

#[path = "nodes.rs"]
mod nodes;
use nodes::{Cell, Nodes};

// -- CommonPrefixIter ---------------------------------------------------------

/// Iterator that yields all prefixes of `input` present in the trie.
///
/// Each item is `(end_byte_offset, value_bytes)`.
pub struct CommonPrefixIter<'a, 'b> {
    trie: &'b DATrie<'a>,
    input: &'b [u8],
    state: usize,
    pos: usize,
    done: bool,
}

impl<'a, 'b> Iterator for CommonPrefixIter<'a, 'b>
where
    'a: 'b,
{
    type Item = (usize, &'a [u8]);

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        match &self.trie.states {
            States::Packed(cells) => Nodes(cells).next(self),
            States::Legacy(legacy) => {
                if self.done {
                    return None;
                }
                let Some((next, end, index)) = legacy.next_legacy(self.state, self.pos, self.input)
                else {
                    self.done = true;
                    return None;
                };
                self.state = next;
                self.pos = end;
                self.done = legacy.base[next] < 0;
                Some((end, self.trie.value_bytes(index)))
            },
        }
    }
}

// -- Test helpers (cfg(test) only) -------------------------------------------

#[cfg(test)]
impl DATrie<'static> {
    /// Build a trie from `(key, freq)` entries for unit testing.
    ///
    /// Each key is a `&str` (UTF-8) and each value is a `u32` frequency stored
    /// as 4 little-endian bytes. The returned `DATrie` owns a leaked `Vec<u8>`
    /// so it lives for `'static` — acceptable in tests.
    pub fn from_test_entries(entries: &[(&str, u32)]) -> Self {
        Self::from_test_entries_with_freq(entries)
    }

    /// Same as [`from_test_entries`] — provided for name clarity.
    pub fn from_test_entries_with_freq(entries: &[(&str, u32)]) -> Self {
        use super::build::{build_datrie, serialize_trie};

        let mut sorted: Vec<(Vec<u8>, Vec<u8>)> = entries
            .iter()
            .map(|(k, v)| (k.as_bytes().to_vec(), v.to_le_bytes().to_vec()))
            .collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));

        let trie_data = build_datrie(&sorted);
        let blob = serialize_trie(&trie_data);

        // Leak the blob so we can hand out a `DATrie<'static>`.
        let leaked: &'static [u8] = Box::leak(blob.into_boxed_slice());
        DATrie::from_bytes(leaked).expect("test trie blob should be valid")
    }
}

// -- Tests --------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- TrieError ------------------------------------------------------------

    #[test]
    fn error_variants_exist_and_display() {
        let errors = [
            TrieError::TooShort,
            TrieError::BadMagic,
            TrieError::UnsupportedVersion,
            TrieError::UnalignedData,
            TrieError::Truncated,
        ];
        for e in &errors {
            let msg = format!("{}", e);
            assert!(!msg.is_empty(), "{:?} should have a display message", e);
        }
    }

    #[test]
    fn error_debug() {
        let e = TrieError::BadMagic;
        let dbg = format!("{:?}", e);
        assert!(dbg.contains("BadMagic"));
    }

    #[test]
    fn error_eq() {
        assert_eq!(TrieError::TooShort, TrieError::TooShort);
        assert_ne!(TrieError::TooShort, TrieError::BadMagic);
    }

    // -- DATrie::empty() ------------------------------------------------------

    #[test]
    fn empty_trie_exact_match_returns_none() {
        let trie = DATrie::empty();
        assert!(trie.exact_match(b"hello").is_none());
        assert!(trie.exact_match(b"").is_none());
    }

    #[test]
    fn empty_trie_common_prefix_iter_is_empty() {
        let trie = DATrie::empty();
        let results: Vec<_> = trie.common_prefix_iter(b"hello").collect();
        assert!(results.is_empty());
    }

    #[test]
    fn empty_trie_longest_prefix_match_returns_none() {
        let trie = DATrie::empty();
        assert!(trie.longest_prefix_match(b"hello").is_none());
    }

    #[test]
    fn empty_trie_num_states_is_zero() {
        let trie = DATrie::empty();
        assert_eq!(trie.num_states(), 0);
    }

    // -- from_bytes: header validation ----------------------------------------

    #[test]
    fn from_bytes_too_short() {
        let data = [0u8; 10]; // less than 16 bytes
        let err = DATrie::from_bytes(&data).unwrap_err();
        assert_eq!(err, TrieError::TooShort);
    }

    #[test]
    fn from_bytes_bad_magic() {
        let mut data = [0u8; 16];
        // Write wrong magic.
        data[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        data[4..6].copy_from_slice(&VERSION.to_le_bytes());
        let err = DATrie::from_bytes(&data).unwrap_err();
        assert_eq!(err, TrieError::BadMagic);
    }

    #[test]
    fn from_bytes_unsupported_version() {
        let mut data = [0u8; 16];
        data[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        data[4..6].copy_from_slice(&99u16.to_le_bytes()); // bad version
        let err = DATrie::from_bytes(&data).unwrap_err();
        assert_eq!(err, TrieError::UnsupportedVersion);
    }

    #[test]
    fn from_bytes_truncated() {
        let mut data = [0u8; 16];
        data[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        data[4..6].copy_from_slice(&VERSION.to_le_bytes());
        // num_states = 100, but no room for base/check arrays.
        data[8..12].copy_from_slice(&100u32.to_le_bytes());
        data[12..16].copy_from_slice(&0u32.to_le_bytes());
        let err = DATrie::from_bytes(&data).unwrap_err();
        assert_eq!(err, TrieError::Truncated);
    }

    #[test]
    fn from_bytes_empty_trie_valid() {
        // num_states = 0, num_values = 0. Just a header.
        let mut data = [0u8; 16];
        data[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        data[4..6].copy_from_slice(&VERSION.to_le_bytes());
        // flags = 0
        data[8..12].copy_from_slice(&0u32.to_le_bytes()); // num_states
        data[12..16].copy_from_slice(&0u32.to_le_bytes()); // num_values

        let trie = DATrie::from_bytes(&data).unwrap();
        assert_eq!(trie.num_states(), 0);
        assert!(trie.exact_match(b"anything").is_none());
    }

    // -- from_bytes + exact_match with a hand-crafted blob --------------------

    /// Build a minimal binary blob encoding one key: "a" -> value 42u32.
    ///
    /// Trie structure (2 states):
    ///   state 0 (root): base[0] = -96 so that base[0] + 'a'(97) = 1 => state 1.
    ///   check[1] = 0 (parent is state 0).
    ///   state 1 is terminal: base[1] = -1 (value index 0).
    ///   Value 0 = 42u32 in little-endian.
    fn build_single_key_blob() -> Vec<u8> {
        // Key "a" (byte 97) -> value 42u32.
        //
        // With base[0] = 0, transition on 'a' goes to state 0 + 97 = 97.
        // So we need 98 states (indices 0..97).
        // base[97] = -1 (terminal, value index 0).
        // check[97] = 0 (parent is state 0).
        // All other check entries are u32::MAX (unused).
        let num_states: u32 = 98;
        let num_values: u32 = 1;

        let mut blob = Vec::new();

        // Header (16 bytes)
        blob.extend_from_slice(&MAGIC.to_le_bytes());
        blob.extend_from_slice(&1u16.to_le_bytes());
        blob.extend_from_slice(&0u16.to_le_bytes()); // flags
        blob.extend_from_slice(&num_states.to_le_bytes());
        blob.extend_from_slice(&num_values.to_le_bytes());

        // base array: 98 entries
        // base[0] = 0 (root base for transitions)
        // base[1..96] = 0 (unused, irrelevant)
        // base[97] = -1 (terminal, value index 0)
        for i in 0..num_states {
            let val: i32 = if i == 97 { -1 } else { 0 };
            blob.extend_from_slice(&val.to_le_bytes());
        }

        // check array: 98 entries
        // check[97] = 0 (parent is root)
        // All others = u32::MAX (unused sentinel)
        for i in 0..num_states {
            let val: u32 = if i == 97 { 0 } else { u32::MAX };
            blob.extend_from_slice(&val.to_le_bytes());
        }

        // values: one u32 = 42
        blob.extend_from_slice(&42u32.to_le_bytes());

        blob
    }

    #[test]
    fn from_bytes_single_key_exact_match() {
        let blob = build_single_key_blob();
        let trie = DATrie::from_bytes(&blob).unwrap();

        // "a" should match and return 42.
        let val = trie.exact_match(b"a").expect("key 'a' should be found");
        let num = u32::from_le_bytes([val[0], val[1], val[2], val[3]]);
        assert_eq!(num, 42);

        // "b" should not match.
        assert!(trie.exact_match(b"b").is_none());

        // "" should not match (root is not terminal).
        assert!(trie.exact_match(b"").is_none());

        // "aa" should not match (state 1 is a leaf).
        assert!(trie.exact_match(b"aa").is_none());
    }

    #[test]
    fn from_bytes_single_key_longest_prefix() {
        let blob = build_single_key_blob();
        let trie = DATrie::from_bytes(&blob).unwrap();

        // Input "abc": longest prefix match should be "a" (1 byte).
        let (len, val) = trie.longest_prefix_match(b"abc").unwrap();
        assert_eq!(len, 1);
        let num = u32::from_le_bytes([val[0], val[1], val[2], val[3]]);
        assert_eq!(num, 42);

        // Input "b": no prefix matches.
        assert!(trie.longest_prefix_match(b"b").is_none());
    }

    #[test]
    fn from_bytes_single_key_common_prefix_iter() {
        let blob = build_single_key_blob();
        let trie = DATrie::from_bytes(&blob).unwrap();

        // Input "abc": should yield exactly one prefix "a".
        let matches: Vec<_> = trie.common_prefix_iter(b"abc").collect();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].0, 1); // end offset
        let num = u32::from_le_bytes([
            matches[0].1[0],
            matches[0].1[1],
            matches[0].1[2],
            matches[0].1[3],
        ]);
        assert_eq!(num, 42);
    }

    #[test]
    fn byte_walk_can_end_inside_a_character() {
        use crate::trie::build::{build_datrie, serialize_trie};

        let entries = [(vec![0xe4], vec![1]), ("中".as_bytes().to_vec(), vec![2])];
        let blob = serialize_trie(&build_datrie(&entries));
        let trie = DATrie::from_bytes(&blob).unwrap();
        let lengths: Vec<_> = trie
            .common_prefix_iter("中".as_bytes())
            .map(|m| m.0)
            .collect();
        assert_eq!(lengths, [1, 3]);
        assert_eq!(trie.longest_prefix_match(&[0xe4, 0x80]).unwrap().0, 1);
    }

    // -- get_value ------------------------------------------------------------

    #[test]
    fn get_value_reads_le_u32() {
        let blob = build_single_key_blob();
        let trie = DATrie::from_bytes(&blob).unwrap();
        assert_eq!(trie.get_value(0), 42);
    }

    #[test]
    fn get_value_out_of_range_returns_zero() {
        let trie = DATrie::empty();
        assert_eq!(trie.get_value(999), 0);
    }

    // -- get_string -----------------------------------------------------------

    #[test]
    fn get_string_empty_vals() {
        let trie = DATrie::empty();
        assert_eq!(trie.get_string(&[0, 0, 0, 0]), "");
    }

    // -- default_reading / all_readings_for_char ------------------------------

    #[test]
    fn default_reading_empty_trie() {
        let trie = DATrie::empty();
        assert!(trie.default_reading('\u{4E2D}').is_none()); // U+4E2D = '中'
    }

    #[test]
    fn all_readings_empty_trie() {
        let trie = DATrie::empty();
        let syllables: &[&str] = &["zhong1"];
        assert!(trie.all_readings_for_char('\u{4E2D}', syllables).is_none());
    }
}
