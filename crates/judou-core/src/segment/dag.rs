// crates/judou-core/src/segment/dag.rs

//! DAG (Directed Acyclic Graph) construction and dynamic-programming route
//! selection for jieba-style Chinese text segmentation.
//!
//! At every byte position that starts a UTF-8 character, the dictionary trie
//! yields all words beginning there via `common_prefix_iter`; each is an edge
//! weighted `ln(freq / total)`. A right-to-left DP pass finds the highest
//! log-probability route.
//!
//! Two implementations with identical results exist:
//! * [`best_route`] (used by `Segmenter`) walks positions right to left and
//!   consumes each position's edges immediately, so no edge list or
//!   byte-to-char map is built; edge weights come from [`EdgeWeights`].
//! * The public [`build_dag`] + [`dp_route`] pair materialises the edges as
//!   packed `u64`s in a flat [`Dag`], then runs the DP over it.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::trie::DATrie;

// ---------------------------------------------------------------------------
// Pack / unpack helpers
// ---------------------------------------------------------------------------

/// Pack an `(end_byte_offset, freq)` pair into a single `u64`.
///
/// Layout: `[end_offset: u32 (low)] [freq: u32 (high)]`
#[inline]
pub fn pack_entry(end_offset: u32, freq: u32) -> u64 {
    (end_offset as u64) | ((freq as u64) << 32)
}

/// Unpack a packed `u64` entry into `(end_byte_offset, freq)`.
#[inline]
pub fn unpack_entry(e: u64) -> (u32, u32) {
    let end_offset = e as u32;
    let freq = (e >> 32) as u32;
    (end_offset, freq)
}

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------

/// Return the byte length of the UTF-8 character whose leading byte is `b`.
///
/// Returns 1 for ASCII, 2..4 for multi-byte sequences. If `b` is a
/// continuation byte (0x80..0xBF) this returns 1 as a fallback so the
/// caller always advances.
#[inline]
pub fn utf8_char_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b < 0xC0 {
        // Continuation byte — shouldn't be a leading byte.
        1
    } else if b < 0xE0 {
        2
    } else if b < 0xF0 {
        3
    } else {
        4
    }
}

/// Build a mapping from byte offset to character index for a UTF-8 slice.
///
/// Returns a `Vec<u32>` of length `input.len() + 1`. For each byte position
/// `i` that is the start of a character, `map[i]` is the zero-based character
/// index. Positions that fall inside a multi-byte character hold the *same*
/// index as the preceding character start. The sentinel `map[input.len()]`
/// holds the total character count.
pub fn build_byte_offsets(input: &[u8]) -> Vec<u32> {
    let mut map = Vec::new();
    fill_byte_offsets(input, &mut map);
    map
}

/// [`build_byte_offsets`] into an existing buffer, reusing its capacity.
fn fill_byte_offsets(input: &[u8], map: &mut Vec<u32>) {
    map.clear();
    map.reserve(input.len() + 1);
    let mut char_idx: u32 = 0;
    let mut pos = 0;
    while pos < input.len() {
        let clen = utf8_char_len(input[pos]);
        for _ in 0..clen.min(input.len() - pos) {
            map.push(char_idx);
        }
        char_idx += 1;
        pos += clen;
    }
    // Sentinel: total number of characters.
    map.push(char_idx);
}

/// Convert a byte offset to a character index using the precomputed map.
#[inline]
pub fn byte_offset_to_char_index(byte_to_char: &[u32], byte_offset: usize) -> u32 {
    byte_to_char[byte_offset]
}

// ---------------------------------------------------------------------------
// Dag struct
// ---------------------------------------------------------------------------

/// A DAG over character positions in a UTF-8 input string.
///
/// Each character position may have zero or more outgoing edges, each
/// corresponding to a dictionary word starting at that position.
/// Edges are stored as packed `u64` entries in a flat vec, with a
/// per-character index into that vec.
///
/// `index[i]` is the start offset into `entries` for character `i`.
/// The edges for character `i` are `entries[index[i]..index[i+1]]`.
pub struct Dag {
    /// Packed `(end_byte_offset, freq)` edges.
    pub entries: Vec<u64>,
    /// Per-character start index into `entries`. Length = num_chars + 1.
    pub index: Vec<u32>,
    /// Byte-offset to character-index map. Length = input_byte_len + 1.
    /// Computed once in `build_dag` and reused by `dp_route` and callers.
    pub byte_to_char: Vec<u32>,
}

impl Default for Dag {
    fn default() -> Self {
        Self::new()
    }
}

impl Dag {
    /// Create an empty DAG.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: vec![0],
            byte_to_char: Vec::new(),
        }
    }

    /// Clear the DAG, preserving allocated capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
        self.index.push(0);
        self.byte_to_char.clear();
    }

    /// Number of character positions in this DAG.
    #[inline]
    pub fn num_chars(&self) -> usize {
        // index has num_chars + 1 entries (last is sentinel).
        if self.index.is_empty() {
            0
        } else {
            self.index.len() - 1
        }
    }

    /// Return the slice of packed entries for character position `char_idx`.
    #[inline]
    pub fn edges(&self, char_idx: usize) -> &[u64] {
        let start = self.index[char_idx] as usize;
        let end = self.index[char_idx + 1] as usize;
        &self.entries[start..end]
    }
}

// ---------------------------------------------------------------------------
// build_dag
// ---------------------------------------------------------------------------

/// Build a DAG from UTF-8 input bytes using the provided trie.
///
/// For each character position, `common_prefix_iter` on `trie` yields all
/// dictionary words starting there. Each match produces a packed edge
/// `(absolute_end_byte_offset, freq)`. If no dictionary word starts at a
/// position, a single-character fallback edge with `freq = 0` is inserted.
pub fn build_dag(input: &[u8], trie: &DATrie<'_>, dag: &mut Dag) {
    dag.clear();

    if input.is_empty() {
        return;
    }

    // Reuse the map's allocation across calls.
    let mut byte_to_char = core::mem::take(&mut dag.byte_to_char);
    fill_byte_offsets(input, &mut byte_to_char);
    let num_chars = byte_to_char[input.len()] as usize;

    // Reserve approximate space.
    dag.index.reserve(num_chars + 1);
    // Overwrite the initial `[0]` pushed by clear().
    dag.index.clear();

    let mut pos: usize = 0;
    let mut char_count: usize = 0;

    while pos < input.len() {
        let start_entry_idx = dag.entries.len() as u32;
        dag.index.push(start_entry_idx);

        let clen = utf8_char_len(input[pos]);
        let mut found_any = false;

        for (end_rel, value_bytes) in trie.common_prefix_iter(&input[pos..]) {
            let abs_end = pos + end_rel;
            let freq = if value_bytes.len() >= 4 {
                u32::from_le_bytes([
                    value_bytes[0],
                    value_bytes[1],
                    value_bytes[2],
                    value_bytes[3],
                ])
            } else {
                0
            };
            dag.entries.push(pack_entry(abs_end as u32, freq));
            found_any = true;
        }

        // If no dictionary word starts here, add a single-character fallback.
        if !found_any {
            let single_end = (pos + clen).min(input.len());
            dag.entries.push(pack_entry(single_end as u32, 0));
        }

        pos += clen;
        char_count += 1;
    }

    // Sentinel: end of last character's edges.
    dag.index.push(dag.entries.len() as u32);

    debug_assert_eq!(char_count, num_chars);

    // Store the byte-to-char map so callers don't have to recompute it.
    dag.byte_to_char = byte_to_char;
}

// ---------------------------------------------------------------------------
// dp_route
// ---------------------------------------------------------------------------

/// Run right-to-left dynamic programming to find the highest log-probability
/// route through the DAG.
///
/// `route` is filled with `(end_byte_offset, cumulative_log_prob)` for each
/// character position, plus one sentinel at position `num_chars`.
///
/// The caller can reconstruct the segmentation by walking `route` from
/// position 0: `route[0].0` gives the end byte offset of the first word,
/// then convert that to a character index and repeat.
///
/// `total_freq` should be the sum of all dictionary frequencies (as `f64`).
pub fn dp_route(dag: &Dag, total_freq: f64, route: &mut Vec<(u32, f64)>) {
    route.clear();

    let num_chars = dag.num_chars();
    if num_chars == 0 {
        return;
    }

    let byte_to_char = &dag.byte_to_char;
    // input byte length is byte_to_char.len() - 1 (the sentinel at the end
    // holds the total character count).
    let input_len = byte_to_char.len() - 1;
    let ln_total = total_freq.ln();

    // route[i] = (best_end_byte_offset, best_cumulative_log_prob) for char i.
    // route[num_chars] = sentinel (end of string, prob 0.0).
    route.resize(num_chars + 1, (0, 0.0));
    route[num_chars] = (input_len as u32, 0.0);

    // Right-to-left sweep.
    for ci in (0..num_chars).rev() {
        let mut best_end: u32 = 0;
        let mut best_prob: f64 = f64::NEG_INFINITY;

        for &packed in dag.edges(ci) {
            let (end_offset, freq) = unpack_entry(packed);

            // Edge weight: log(freq / total_freq).
            // For unknown chars (freq == 0): use -ln(total_freq) as penalty.
            let edge_weight = if freq > 0 {
                (freq as f64).ln() - ln_total
            } else {
                -ln_total
            };

            // The character index at end_offset.
            let end_char = byte_to_char[end_offset as usize] as usize;

            let total_prob = edge_weight + route[end_char].1;
            if total_prob > best_prob {
                best_prob = total_prob;
                best_end = end_offset;
            }
        }

        route[ci] = (best_end, best_prob);
    }
}

// ---------------------------------------------------------------------------
// Fused DAG + DP (used by `Segmenter`)
// ---------------------------------------------------------------------------

/// Best route through the DAG of a UTF-8 string, computed by
/// [`best_route`]. Buffers keep their capacity across calls.
#[derive(Default)]
pub(crate) struct Route {
    /// Byte offset of each character start, plus a sentinel `input.len()`.
    pub starts: Vec<u32>,
    /// `next[ci]` is the character index one past the best word that starts
    /// at character `ci`.
    pub next: Vec<u32>,
    /// Cumulative log-probability of the best route from each character to
    /// the end. Length `num_chars + 1` (sentinel `0.0`).
    pub prob: Vec<f64>,
}

impl Route {
    /// Number of characters in the last routed input.
    #[inline]
    pub fn num_chars(&self) -> usize {
        self.next.len()
    }
}

/// Edge weights `ln(freq) - ln(total)` per trie value address, computed on
/// first use and cached.
///
/// Replaces both the frequency load from the trie's value region and the
/// `ln()` call per DAG edge. Cached values are produced by exactly the same
/// expression as the uncached path, so they are bit-identical. The cache of
/// the global dictionary is shared by all its `Segmenter`s (other
/// dictionaries get one per `Segmenter`), hence the relaxed atomics: a racing
/// reader either sees `0` (not yet cached) and recomputes the same value, or
/// sees the complete value.
pub(crate) struct EdgeWeights {
    ln_total: f64,
    /// Address of the first value word, skipping the packed cell's metadata.
    vals_base: usize,
    /// Log2 of the byte stride between value words (3 for v2, 2 for v1).
    stride_shift: u32,
    /// `f64::to_bits` of the weight, or `0` when not yet computed.
    cache: Box<[AtomicU64]>,
}

impl EdgeWeights {
    /// Create an empty cache for `trie` (whose values are `u32` frequencies)
    /// and the dictionary's total frequency.
    pub fn new(trie: &DATrie<'_>, total_freq: f64) -> Self {
        let (storage, stride) = trie.value_storage();
        debug_assert!(stride.is_power_of_two());
        Self {
            ln_total: total_freq.ln(),
            vals_base: storage.as_ptr().wrapping_add(stride - 4) as usize,
            stride_shift: stride.trailing_zeros(),
            cache: zeroed_atomic_slice(storage.len() / stride),
        }
    }

    /// Weight of a single-character fallback edge (`freq = 0`).
    #[inline]
    pub fn unknown(&self) -> f64 {
        -self.ln_total
    }

    /// The uncached edge weight, exactly as `dp_route` computes it.
    #[inline]
    fn compute(&self, value_bytes: &[u8]) -> f64 {
        let freq = if value_bytes.len() >= 4 {
            u32::from_le_bytes([
                value_bytes[0],
                value_bytes[1],
                value_bytes[2],
                value_bytes[3],
            ])
        } else {
            0
        };
        if freq > 0 {
            (freq as f64).ln() - self.ln_total
        } else {
            -self.ln_total
        }
    }

    /// Edge weight for a match whose value bytes were returned by the trie
    /// this cache was created for.
    #[inline]
    pub fn get(&self, value_bytes: &[u8]) -> f64 {
        // Only a complete value at the expected offset can use a slot.
        // In particular, a packed cell's metadata must never alias a value.
        let offset = (value_bytes.as_ptr() as usize).wrapping_sub(self.vals_base);
        let mask = (1 << self.stride_shift) - 1;
        match self.cache.get(offset >> self.stride_shift) {
            Some(slot) if offset & mask == 0 && value_bytes.len() >= 4 => {
                let bits = slot.load(Ordering::Relaxed);
                if bits != 0 {
                    return f64::from_bits(bits);
                }
                let w = self.compute(value_bytes);
                // A weight of +0.0 has bit pattern 0, the "not cached"
                // sentinel, so it is recomputed on every use: still correct,
                // and unreachable in practice (it needs freq == total).
                slot.store(w.to_bits(), Ordering::Relaxed);
                w
            },
            _ => self.compute(value_bytes),
        }
    }
}

/// A zero-initialised `[AtomicU64]` of length `n`, allocated with
/// `alloc_zeroed` so untouched pages are never faulted in (the edge-weight
/// cache is a few MB but only its hot part is ever used).
fn zeroed_atomic_slice(n: usize) -> Box<[AtomicU64]> {
    use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
    if n == 0 {
        return Box::new([]);
    }
    let layout = Layout::array::<AtomicU64>(n).expect("edge-weight cache size overflows");
    // SAFETY: `layout` has non-zero size (n > 0).
    let ptr = unsafe { alloc_zeroed(layout) }.cast::<AtomicU64>();
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    // SAFETY: `ptr` is a live, global-allocator allocation of exactly
    // `Layout::array::<AtomicU64>(n)`, which is the layout `Box<[AtomicU64]>`
    // frees with. Every element is initialised: `AtomicU64` has the same
    // in-memory representation as `u64`, for which all-zero bytes is `0`.
    unsafe { Box::from_raw(core::ptr::slice_from_raw_parts_mut(ptr, n)) }
}

/// Is `b` the first byte of a UTF-8 sequence (not a continuation byte)?
#[inline(always)]
pub(crate) fn is_char_boundary_byte(b: u8) -> bool {
    (b as i8) >= -0x40
}

/// Build the DAG and run the right-to-left DP in a single pass.
///
/// Byte offsets are stored as `u32`, the same limit as [`Dag`] (whose packed
/// edges hold `u32` end offsets): inputs must be shorter than 4 GiB.
///
/// Equivalent to [`build_dag`] followed by [`dp_route`] on valid UTF-8 input
/// (bit-identical log-probabilities, so identical tie-breaking): edges are
/// visited in the same order with the same weights and the same strict `>`
/// comparison. Because the DP runs right to left, each position's trie walk
/// can be consumed immediately, so no edge list or byte-to-char map is
/// materialised.
///
/// `weight(value_bytes)` must return the edge weight for a dictionary match
/// (`ln(freq) - ln(total)`, or `-ln(total)` when `freq == 0`);
/// `unknown_weight` (`-ln(total)`) is used for single-character fallback
/// edges.
pub(crate) fn best_route<W>(
    input: &str,
    trie: &DATrie<'_>,
    weight: W,
    unknown_weight: f64,
    route: &mut Route,
) where
    W: Fn(&[u8]) -> f64,
{
    let bytes = input.as_bytes();
    debug_assert!(u32::try_from(bytes.len()).is_ok(), "input must be < 4 GiB");
    let num_chars = input.chars().count();

    route.starts.clear();
    route.starts.resize(num_chars + 1, 0);
    route.next.clear();
    route.next.resize(num_chars, 0);
    route.prob.clear();
    route.prob.resize(num_chars + 1, 0.0);

    let starts = &mut route.starts[..];
    let next = &mut route.next[..];
    let prob = &mut route.prob[..];
    starts[num_chars] = bytes.len() as u32;

    let mut pos = bytes.len();
    for ci in (0..num_chars).rev() {
        // Step back to the start of character `ci`.
        pos -= 1;
        while !is_char_boundary_byte(bytes[pos]) {
            pos -= 1;
        }
        starts[ci] = pos as u32;

        let mut best_prob = f64::NEG_INFINITY;
        let mut best_next = ci + 1;
        let mut found_any = false;

        // Count characters from `pos` up to each match end. This relies on
        // dictionary keys being valid UTF-8: a match equals a key, so on
        // (valid UTF-8) `&str` input it spans whole characters and ends on a
        // character boundary, making `end_char` exact.
        let mut scan = pos;
        let mut end_char = ci;
        for (end_rel, value_bytes) in trie.common_prefix_iter(&bytes[pos..]) {
            let end = pos + end_rel;
            for &b in &bytes[scan..end] {
                end_char += is_char_boundary_byte(b) as usize;
            }
            scan = end;
            found_any = true;

            let total = weight(value_bytes) + prob[end_char];
            if total > best_prob {
                best_prob = total;
                best_next = end_char;
            }
        }

        if !found_any {
            // Single-character fallback edge (freq = 0).
            best_prob = unknown_weight + prob[ci + 1];
            best_next = ci + 1;
        }

        prob[ci] = best_prob;
        next[ci] = best_next as u32;
    }
    debug_assert_eq!(pos, 0);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trie::DATrie;

    // -- Pack / unpack --------------------------------------------------------

    #[test]
    fn pack_unpack_round_trip() {
        let cases: &[(u32, u32)] = &[
            (0, 0),
            (1, 1),
            (42, 1000),
            (u32::MAX, u32::MAX),
            (0, u32::MAX),
            (u32::MAX, 0),
            (300, 56789),
        ];
        for &(end, freq) in cases {
            let packed = pack_entry(end, freq);
            let (e, f) = unpack_entry(packed);
            assert_eq!(e, end, "end_offset mismatch for ({}, {})", end, freq);
            assert_eq!(f, freq, "freq mismatch for ({}, {})", end, freq);
        }
    }

    // -- UTF-8 helpers --------------------------------------------------------

    #[test]
    fn utf8_char_len_ascii() {
        for b in 0u8..0x80 {
            assert_eq!(utf8_char_len(b), 1, "byte {:#04x}", b);
        }
    }

    #[test]
    fn utf8_char_len_multibyte() {
        // 2-byte: 0xC0..0xDF
        assert_eq!(utf8_char_len(0xC2), 2);
        // 3-byte: 0xE0..0xEF
        assert_eq!(utf8_char_len(0xE4), 3);
        // 4-byte: 0xF0..0xF7
        assert_eq!(utf8_char_len(0xF0), 4);
    }

    #[test]
    fn build_byte_offsets_ascii() {
        let input = b"hello";
        let map = build_byte_offsets(input);
        assert_eq!(map.len(), input.len() + 1);
        // Each byte is one character.
        for (i, &ci) in map.iter().enumerate().take(input.len()) {
            assert_eq!(ci, i as u32, "byte {} => char {}", i, ci);
        }
        assert_eq!(*map.last().unwrap(), 5); // 5 chars total
    }

    #[test]
    fn build_byte_offsets_cjk() {
        // "我们" = 2 characters, 6 bytes.
        let input = "我们".as_bytes();
        assert_eq!(input.len(), 6);
        let map = build_byte_offsets(input);
        assert_eq!(map.len(), 7);
        // char 0 at bytes 0,1,2
        assert_eq!(map[0], 0);
        assert_eq!(map[1], 0);
        assert_eq!(map[2], 0);
        // char 1 at bytes 3,4,5
        assert_eq!(map[3], 1);
        assert_eq!(map[4], 1);
        assert_eq!(map[5], 1);
        // sentinel
        assert_eq!(map[6], 2);
    }

    #[test]
    fn build_byte_offsets_mixed() {
        // "a中b" = 3 characters, 5 bytes (1 + 3 + 1).
        let input = "a中b".as_bytes();
        assert_eq!(input.len(), 5);
        let map = build_byte_offsets(input);
        assert_eq!(map.len(), 6);
        assert_eq!(map[0], 0); // 'a'
        assert_eq!(map[1], 1); // '中' byte 0
        assert_eq!(map[2], 1); // '中' byte 1
        assert_eq!(map[3], 1); // '中' byte 2
        assert_eq!(map[4], 2); // 'b'
        assert_eq!(map[5], 3); // sentinel
    }

    #[test]
    fn byte_offset_to_char_index_basic() {
        let input = "我们好".as_bytes();
        let map = build_byte_offsets(input);
        assert_eq!(byte_offset_to_char_index(&map, 0), 0);
        assert_eq!(byte_offset_to_char_index(&map, 3), 1);
        assert_eq!(byte_offset_to_char_index(&map, 6), 2);
        assert_eq!(byte_offset_to_char_index(&map, 9), 3); // sentinel
    }

    // -- Dag struct -----------------------------------------------------------

    #[test]
    fn dag_new_is_empty() {
        let dag = Dag::new();
        assert_eq!(dag.num_chars(), 0);
        assert!(dag.entries.is_empty());
        assert_eq!(dag.index.len(), 1);
    }

    #[test]
    fn dag_clear_preserves_capacity() {
        let mut dag = Dag::new();
        dag.entries.reserve(100);
        dag.index.reserve(50);
        let entries_cap = dag.entries.capacity();
        let index_cap = dag.index.capacity();

        dag.clear();

        assert!(dag.entries.capacity() >= entries_cap);
        assert!(dag.index.capacity() >= index_cap);
        assert_eq!(dag.num_chars(), 0);
    }

    // -- build_dag with empty trie -------------------------------------------

    #[test]
    fn build_dag_empty_input() {
        let trie = DATrie::empty();
        let mut dag = Dag::new();
        build_dag(b"", &trie, &mut dag);
        assert_eq!(dag.num_chars(), 0);
    }

    #[test]
    fn build_dag_no_matches_ascii() {
        let trie = DATrie::empty();
        let mut dag = Dag::new();
        let input = b"abc";
        build_dag(input, &trie, &mut dag);

        assert_eq!(dag.num_chars(), 3);

        // Each character should have exactly one fallback edge (freq=0).
        for ci in 0..3 {
            let edges = dag.edges(ci);
            assert_eq!(edges.len(), 1, "char {} should have 1 fallback edge", ci);
            let (end, freq) = unpack_entry(edges[0]);
            assert_eq!(freq, 0, "fallback freq should be 0");
            assert_eq!(end, (ci + 1) as u32, "fallback end should be next byte");
        }
    }

    #[test]
    fn build_dag_no_matches_cjk() {
        let trie = DATrie::empty();
        let mut dag = Dag::new();
        let input = "我们".as_bytes();
        build_dag(input, &trie, &mut dag);

        assert_eq!(dag.num_chars(), 2);

        let edges0 = dag.edges(0);
        assert_eq!(edges0.len(), 1);
        let (end0, freq0) = unpack_entry(edges0[0]);
        assert_eq!(end0, 3); // 我 is 3 bytes
        assert_eq!(freq0, 0);

        let edges1 = dag.edges(1);
        assert_eq!(edges1.len(), 1);
        let (end1, freq1) = unpack_entry(edges1[0]);
        assert_eq!(end1, 6); // 们 is 3 bytes, starting at byte 3
        assert_eq!(freq1, 0);
    }

    // -- build_dag with test trie --------------------------------------------

    #[test]
    fn build_dag_with_single_word() {
        // Trie contains "我" with freq 100.
        let trie = DATrie::from_test_entries(&[("我", 100)]);
        let mut dag = Dag::new();
        let input = "我们".as_bytes(); // 6 bytes, 2 chars
        build_dag(input, &trie, &mut dag);

        assert_eq!(dag.num_chars(), 2);

        // Char 0 ("我"): should have one edge from the trie.
        let edges0 = dag.edges(0);
        assert_eq!(edges0.len(), 1);
        let (end0, freq0) = unpack_entry(edges0[0]);
        assert_eq!(end0, 3); // "我" ends at byte 3
        assert_eq!(freq0, 100);

        // Char 1 ("们"): not in trie, fallback.
        let edges1 = dag.edges(1);
        assert_eq!(edges1.len(), 1);
        let (end1, freq1) = unpack_entry(edges1[0]);
        assert_eq!(end1, 6);
        assert_eq!(freq1, 0);
    }

    #[test]
    fn build_dag_with_overlapping_words() {
        // "我" (freq=100), "我们" (freq=200)
        let trie = DATrie::from_test_entries(&[("我", 100), ("我们", 200)]);
        let mut dag = Dag::new();
        let input = "我们好".as_bytes(); // 9 bytes, 3 chars
        build_dag(input, &trie, &mut dag);

        assert_eq!(dag.num_chars(), 3);

        // Char 0: "我" and "我们" both start here => 2 edges.
        let edges0 = dag.edges(0);
        assert_eq!(edges0.len(), 2);

        let (e0_end, e0_freq) = unpack_entry(edges0[0]);
        assert_eq!(e0_end, 3); // "我" => byte 3
        assert_eq!(e0_freq, 100);

        let (e1_end, e1_freq) = unpack_entry(edges0[1]);
        assert_eq!(e1_end, 6); // "我们" => byte 6
        assert_eq!(e1_freq, 200);

        // Char 1 ("们"): not a word start, fallback.
        let edges1 = dag.edges(1);
        assert_eq!(edges1.len(), 1);
        let (_, f1) = unpack_entry(edges1[0]);
        assert_eq!(f1, 0);

        // Char 2 ("好"): not in trie, fallback.
        let edges2 = dag.edges(2);
        assert_eq!(edges2.len(), 1);
        let (_, f2) = unpack_entry(edges2[0]);
        assert_eq!(f2, 0);
    }

    // -- dp_route tests -------------------------------------------------------

    #[test]
    fn dp_route_empty_input() {
        let dag = Dag::new();
        let mut route = Vec::new();
        dp_route(&dag, 1.0, &mut route);
        assert!(route.is_empty());
    }

    #[test]
    fn dp_route_single_char_no_dict() {
        let trie = DATrie::empty();
        let mut dag = Dag::new();
        let input = "我".as_bytes();
        build_dag(input, &trie, &mut dag);

        let mut route = Vec::new();
        dp_route(&dag, 60000.0, &mut route);

        // 1 char + 1 sentinel = 2 entries.
        assert_eq!(route.len(), 2);
        // route[0].0 should be 3 (end of the single character).
        assert_eq!(route[0].0, 3);
        // route[1] is the sentinel.
        assert_eq!(route[1].0, 3);
        assert_eq!(route[1].1, 0.0);
    }

    #[test]
    fn dp_route_prefers_higher_freq() {
        // "我" (freq=50), "我们" (freq=200), "们" not in dict.
        let trie = DATrie::from_test_entries(&[("我", 50), ("我们", 200)]);
        let mut dag = Dag::new();
        let input = "我们".as_bytes(); // 6 bytes, 2 chars
        build_dag(input, &trie, &mut dag);

        let total_freq = 1000.0;
        let mut route = Vec::new();
        dp_route(&dag, total_freq, &mut route);

        // route should have 3 entries: char 0, char 1, sentinel.
        assert_eq!(route.len(), 3);

        // At char 0, we have two choices:
        //   1) "我" (end=3, freq=50), then char 1 "们" (unknown, penalty=-ln(1000))
        //      total = ln(50) - ln(1000) + (-ln(1000))
        //   2) "我们" (end=6, freq=200), then sentinel
        //      total = ln(200) - ln(1000)
        //
        // Option 2 should win because ln(200)-ln(1000) > ln(50)-2*ln(1000).
        assert_eq!(
            route[0].0, 6,
            "DP should prefer '我们' (end=6) over '我'+'们'"
        );
    }

    #[test]
    fn dp_route_walks_correctly() {
        // "北" (freq=10), "北京" (freq=500), "烤鸭" (freq=300)
        let trie = DATrie::from_test_entries(&[("北", 10), ("北京", 500), ("烤鸭", 300)]);
        let mut dag = Dag::new();
        let input = "北京烤鸭".as_bytes(); // 12 bytes, 4 chars
        build_dag(input, &trie, &mut dag);

        let total_freq = 10000.0;
        let mut route = Vec::new();
        dp_route(&dag, total_freq, &mut route);

        // 4 chars + 1 sentinel = 5 entries.
        assert_eq!(route.len(), 5);

        // Walk the route: starting at char 0.
        let byte_to_char = build_byte_offsets(input);

        let mut segments: Vec<&str> = Vec::new();
        let mut byte_pos: usize = 0;
        let mut char_pos: usize = 0;
        while char_pos < dag.num_chars() {
            let end_byte = route[char_pos].0 as usize;
            let segment = std::str::from_utf8(&input[byte_pos..end_byte]).unwrap();
            segments.push(segment);
            char_pos = byte_to_char[end_byte] as usize;
            byte_pos = end_byte;
        }

        // We expect: "北京" + "烤鸭" (both are in the dict and have higher freq
        // than char-by-char with unknown penalties).
        assert_eq!(segments, vec!["北京", "烤鸭"]);
    }

    #[test]
    fn dp_route_all_unknown() {
        // Empty trie: every character is unknown.
        let trie = DATrie::empty();
        let mut dag = Dag::new();
        let input = "你好世界".as_bytes(); // 12 bytes, 4 chars
        build_dag(input, &trie, &mut dag);

        let total_freq = 10000.0;
        let mut route = Vec::new();
        dp_route(&dag, total_freq, &mut route);

        assert_eq!(route.len(), 5);

        // Walk: each char should be its own segment.
        let byte_to_char = build_byte_offsets(input);
        let mut segments: Vec<&str> = Vec::new();
        let mut byte_pos: usize = 0;
        let mut char_pos: usize = 0;
        while char_pos < dag.num_chars() {
            let end_byte = route[char_pos].0 as usize;
            let segment = std::str::from_utf8(&input[byte_pos..end_byte]).unwrap();
            segments.push(segment);
            char_pos = byte_to_char[end_byte] as usize;
            byte_pos = end_byte;
        }

        assert_eq!(segments, vec!["你", "好", "世", "界"]);
    }

    #[test]
    fn dp_route_reuse_vec() {
        // Verify that calling dp_route multiple times reuses the vec.
        let trie = DATrie::empty();
        let mut dag = Dag::new();
        let mut route = Vec::new();

        let input1 = "AB".as_bytes();
        build_dag(input1, &trie, &mut dag);
        dp_route(&dag, 100.0, &mut route);
        assert_eq!(route.len(), 3);

        let input2 = "ABCD".as_bytes();
        build_dag(input2, &trie, &mut dag);
        dp_route(&dag, 100.0, &mut route);
        assert_eq!(route.len(), 5);
    }

    // -- Integration test with global dictionary (if available) ----------------

    #[test]
    fn build_dag_with_global_dict() {
        use crate::dict::DictData;

        let dd = DictData::global();
        let trie = dd.seg_trie();
        let total_freq = dd.total_freq() as f64;

        let mut dag = Dag::new();
        let input = "我们的生活".as_bytes();
        build_dag(input, trie, &mut dag);

        // 5 CJK characters.
        assert_eq!(dag.num_chars(), 5);

        // Run DP.
        let mut route = Vec::new();
        dp_route(&dag, total_freq, &mut route);
        assert_eq!(route.len(), 6); // 5 chars + sentinel

        // Walk the route and verify we get valid UTF-8 segments.
        let byte_to_char = build_byte_offsets(input);
        let mut byte_pos: usize = 0;
        let mut char_pos: usize = 0;
        let mut total_bytes = 0usize;
        while char_pos < dag.num_chars() {
            let end_byte = route[char_pos].0 as usize;
            assert!(end_byte > byte_pos, "route must advance");
            let seg = std::str::from_utf8(&input[byte_pos..end_byte]);
            assert!(seg.is_ok(), "segment must be valid UTF-8");
            total_bytes += end_byte - byte_pos;
            char_pos = byte_to_char[end_byte] as usize;
            byte_pos = end_byte;
        }
        assert_eq!(total_bytes, input.len());
    }

    // -- EdgeWeights -----------------------------------------------------------

    #[test]
    fn global_dictionary_has_one_weight_slot_per_cell() {
        let dict = crate::dict::DictData::global();
        let trie = dict.seg_trie();
        let weights = EdgeWeights::new(trie, dict.total_freq() as f64);
        assert_eq!(weights.cache.len(), trie.num_states());
    }

    #[test]
    fn legacy_weight_cache_keeps_adjacent_values_distinct() {
        use crate::trie::build::{build_datrie, serialize_trie};

        let entries = b"abc".map(|key| (vec![key], vec![key]));
        let mut data = build_datrie(&entries);
        data.values.pop(); // A truncated final value forces v1 serialization.
        let blob = serialize_trie(&data);
        let trie = DATrie::from_bytes(&blob).unwrap();
        let weights = EdgeWeights::new(&trie, 200.0);
        assert_eq!(weights.cache.len(), 2);
        for (index, key) in [b"a", b"b"].into_iter().enumerate() {
            let value = trie.exact_match(key).unwrap();
            let expected = weights.compute(value).to_bits();
            assert_eq!(weights.get(value).to_bits(), expected);
            assert_eq!(weights.cache[index].load(Ordering::Relaxed), expected);
        }
    }

    #[test]
    fn global_dictionary_matches_populate_weight_cache() {
        let dict = crate::dict::DictData::global();
        let trie = dict.seg_trie();
        let weights = EdgeWeights::new(trie, dict.total_freq() as f64);
        let value = trie.exact_match("我们".as_bytes()).unwrap();
        let weight = weights.get(value);
        let (cells, _) = trie.value_storage();
        let offset = (value.as_ptr() as usize)
            .checked_sub(cells.as_ptr() as usize)
            .unwrap();
        assert_eq!(offset % 8, 4);
        let bits = weights.cache[offset / 8].load(Ordering::Relaxed);
        assert_ne!(bits, 0);
        assert_eq!(bits, weight.to_bits());
    }

    #[test]
    fn edge_weights_cached_equal_computed() {
        use crate::dict::DictData;
        let dd = DictData::global();
        let trie = dd.seg_trie();
        let w = EdgeWeights::new(trie, dd.total_freq() as f64);
        let input = "中华人民共和国的长江大桥我们喜欢北京烤鸭AT&T";
        for _ in 0..2 {
            for (pos, _) in input.char_indices() {
                for (_, v) in trie.common_prefix_iter(&input.as_bytes()[pos..]) {
                    assert_eq!(w.get(v).to_bits(), w.compute(v).to_bits());
                }
            }
        }
        // Slices that are not 4-byte values of the trie bypass the cache.
        let (vals, _) = trie.value_storage();
        let foreign = 7u32.to_le_bytes();
        assert_eq!(w.get(&foreign).to_bits(), w.compute(&foreign).to_bits());
        // The next cell's metadata is four bytes past the first value.
        let metadata = &vals[8..12];
        assert_eq!(w.get(metadata).to_bits(), w.compute(metadata).to_bits());
        assert_eq!(w.cache[0].load(Ordering::Relaxed), 0);
        assert_eq!(w.get(&[]).to_bits(), w.unknown().to_bits());
        assert_eq!(
            w.get(&vals[1..5]).to_bits(),
            w.compute(&vals[1..5]).to_bits()
        );
    }
}
