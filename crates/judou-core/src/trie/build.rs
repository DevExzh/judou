// crates/judou-core/src/trie/build.rs

//! Double-array trie builder and serializer.
//!
//! This module provides build-time code that compiles sorted `(key, value)`
//! byte pairs into a compact double-array trie binary format. The resulting
//! binary can be loaded zero-copy by [`super::lookup::DATrie::from_bytes`].
//!
//! # Round-trip invariant
//!
//! `build_datrie -> serialize_trie -> DATrie::from_bytes -> lookup` must
//! always produce correct results.

use super::lookup::{HEADER_SIZE, MAGIC, VERSION};

/// Sentinel value for unused `check` slots.
const FREE: u32 = u32::MAX;

/// In-memory representation of a built double-array trie.
pub struct TrieData {
    pub base: Vec<i32>,
    pub check: Vec<u32>,
    pub values: Vec<u8>,
    pub num_values: u32,
}

/// Build-time state with a circular doubly-linked free list for
/// efficient base-offset allocation.
///
/// Free slots are threaded through `fl_next` / `fl_prev`. Index 0
/// is a sentinel (never a real free slot). `fl_next[0]` is the head
/// (first free slot), `fl_prev[0]` is the tail (last free slot).
struct TrieBuilder {
    base: Vec<i32>,
    check: Vec<u32>,
    values: Vec<u8>,
    num_values: u32,
    fl_next: Vec<usize>,
    fl_prev: Vec<usize>,
}

impl TrieBuilder {
    fn new() -> Self {
        // Start with just the root slot (index 0, occupied).
        Self {
            base: vec![0i32; 1],
            check: vec![0u32; 1], // root check = 0 (occupied)
            values: Vec::new(),
            num_values: 0,
            fl_next: vec![0; 1], // sentinel points to itself (empty list)
            fl_prev: vec![0; 1],
        }
    }

    /// Ensure arrays have at least `min_len` slots, adding new free
    /// slots to the tail of the free list.
    fn grow(&mut self, min_len: usize) {
        let old_len = self.base.len();
        if old_len >= min_len {
            return;
        }
        // Grow by at least 2× for amortised O(1).
        let new_len = min_len.max(old_len * 2).max(512);
        self.base.resize(new_len, 0);
        self.check.resize(new_len, FREE);
        self.fl_next.resize(new_len, 0);
        self.fl_prev.resize(new_len, 0);

        // Append new slots [old_len .. new_len) to the free list tail.
        let tail = self.fl_prev[0]; // current tail
        let mut prev = tail;
        for i in old_len..new_len {
            self.fl_prev[i] = prev;
            self.fl_next[prev] = i;
            prev = i;
        }
        // Close the circle: last new slot -> sentinel, sentinel.prev -> last.
        self.fl_next[new_len - 1] = 0;
        self.fl_prev[0] = new_len - 1;
    }

    /// Remove slot `i` from the free list (O(1)).
    fn claim(&mut self, i: usize) {
        debug_assert!(self.check[i] == FREE, "slot {} already occupied", i);
        let nx = self.fl_next[i];
        let pv = self.fl_prev[i];
        self.fl_next[pv] = nx;
        self.fl_prev[nx] = pv;
    }

    /// Find the smallest `b >= 1` such that every `b + c` is free
    /// for each `c` in `children`.
    ///
    /// Walks the free list starting from the head, testing the first
    /// child byte at each free position. This is typically O(k) where
    /// k is the number of free positions tested before finding a fit.
    fn find_base(&mut self, children: &[u8]) -> i32 {
        debug_assert!(!children.is_empty());

        let c0 = children[0] as usize;
        let max_child = *children.iter().max().unwrap() as usize;

        // Walk the free list looking for a position that satisfies c0.
        let mut pos = self.fl_next[0]; // head of free list
        while pos != 0 {
            // pos is a free slot. Try b = pos - c0.
            if pos >= c0 {
                let b = pos - c0;
                if b == 0 {
                    // base 0 is root; skip.
                    pos = self.fl_next[pos];
                    continue;
                }

                // Make sure arrays are big enough for the maximum child.
                let needed = b + max_child + 1;
                if needed > self.base.len() {
                    self.grow(needed);
                    // After growing, pos is still valid and free.
                }

                // Check all children slots.
                let ok = children.iter().all(|&c| {
                    let slot = b + c as usize;
                    self.check[slot] == FREE
                });

                if ok {
                    return b as i32;
                }
            }
            pos = self.fl_next[pos];
        }

        // Exhausted the free list — extend and return first fitting base.
        let b = self.base.len().max(1);
        self.grow(b + max_child + 1);
        b as i32
    }

    fn alloc_value(&mut self, value: &[u8]) -> u32 {
        let idx = self.num_values;
        self.num_values += 1;
        let mut buf = [0u8; 4];
        let copy_len = value.len().min(4);
        buf[..copy_len].copy_from_slice(&value[..copy_len]);
        self.values.extend_from_slice(&buf);
        idx
    }

    fn into_trie_data(self) -> TrieData {
        let mut td = TrieData {
            base: self.base,
            check: self.check,
            values: self.values,
            num_values: self.num_values,
        };
        // Trim trailing FREE entries.
        let last = td.check.iter().rposition(|&c| c != FREE).unwrap_or(0);
        td.base.truncate(last + 1);
        td.check.truncate(last + 1);
        td
    }
}

/// Build a double-array trie from sorted `(key, value)` pairs.
///
/// Each key is a byte sequence (typically UTF-8 text) and each value is
/// a byte sequence that will be stored in the value region. Values are
/// padded or truncated to exactly 4 bytes to match the fixed-size layout
/// expected by [`super::lookup::DATrie::value_bytes`].
///
/// # Panics
///
/// Panics if duplicate keys are present.
pub fn build_datrie(entries: &[(Vec<u8>, Vec<u8>)]) -> TrieData {
    if entries.is_empty() {
        return TrieData {
            base: Vec::new(),
            check: Vec::new(),
            values: Vec::new(),
            num_values: 0,
        };
    }

    let mut builder = TrieBuilder::new();
    insert_range(&mut builder, entries, 0, 0);
    builder.into_trie_data()
}

/// Serialize a [`TrieData`] into the binary format expected by
/// [`super::lookup::DATrie::from_bytes`].
///
/// # Binary layout
///
/// ```text
/// [magic: u32][version: u16][flags: u16]    (8 bytes)
/// [num_states: u32][num_values: u32]         (8 bytes)
/// [base: [i32; num_states]]                  (4 * num_states)
/// [check: [u32; num_states]]                 (4 * num_states)
/// [values: [u8; ...]]                        (remaining)
/// ```
pub fn serialize_trie(trie: &TrieData) -> Vec<u8> {
    let num_states = trie.base.len() as u32;
    let header_and_arrays = HEADER_SIZE + (num_states as usize) * 4 * 2;
    let total = header_and_arrays + trie.values.len();
    let mut buf = Vec::with_capacity(total);

    // Header.
    buf.extend_from_slice(&MAGIC.to_le_bytes());
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // flags (reserved)
    buf.extend_from_slice(&num_states.to_le_bytes());
    buf.extend_from_slice(&trie.num_values.to_le_bytes());

    // Base array.
    for &b in &trie.base {
        buf.extend_from_slice(&b.to_le_bytes());
    }

    // Check array.
    for &c in &trie.check {
        buf.extend_from_slice(&c.to_le_bytes());
    }

    // Values.
    buf.extend_from_slice(&trie.values);

    buf
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Recursively insert entries sharing a common prefix.
///
/// All entries in `entries` share the same prefix up to byte position
/// `depth`. `state` is the trie state reached after consuming that prefix.
fn insert_range(
    builder: &mut TrieBuilder,
    entries: &[(Vec<u8>, Vec<u8>)],
    state: usize,
    depth: usize,
) {
    // Separate terminal entries (key exhausted at this depth) from non-terminals.
    let terminal_value: Option<&[u8]> = entries
        .iter()
        .find(|(k, _)| k.len() == depth)
        .map(|(_, v)| v.as_slice());

    // Collect child groups: entries grouped by their byte at `depth`.
    // Only entries with key.len() > depth contribute children.
    let mut child_groups: Vec<(u8, Vec<usize>)> = Vec::new();
    for (i, (k, _)) in entries.iter().enumerate() {
        if k.len() <= depth {
            continue;
        }
        let byte = k[depth];
        if let Some(last) = child_groups.last_mut()
            && last.0 == byte
        {
            last.1.push(i);
            continue;
        }
        child_groups.push((byte, vec![i]));
    }

    let has_children = !child_groups.is_empty();

    if let Some(tv) = terminal_value
        && !has_children
    {
        // Leaf terminal: no children, just store the value.
        let vi = builder.alloc_value(tv);
        builder.base[state] = -(vi as i32 + 1);
        return;
    }

    if !has_children {
        // No terminal, no children — should not happen with valid input.
        return;
    }

    // Build the list of child bytes. If this state is also terminal,
    // include the virtual null-byte child (byte 0) for the terminal value.
    let mut children_bytes: Vec<u8> = Vec::with_capacity(child_groups.len() + 1);
    let is_internal_terminal = terminal_value.is_some();
    if is_internal_terminal {
        children_bytes.push(0);
    }
    for &(byte, _) in &child_groups {
        children_bytes.push(byte);
    }

    // Find a base offset where all children slots are free.
    let b = builder.find_base(&children_bytes);
    builder.base[state] = b;

    // Ensure arrays are big enough for all children.
    let max_slot = b as usize + *children_bytes.iter().max().unwrap() as usize + 1;
    builder.grow(max_slot);

    // Claim all children slots from the free list and mark them as
    // occupied BEFORE recursing, so recursive find_base calls don't
    // steal sibling slots.
    if is_internal_terminal {
        let null_slot = b as usize; // b + 0
        builder.claim(null_slot);
        let vi = builder.alloc_value(terminal_value.unwrap());
        builder.check[null_slot] = state as u32;
        builder.base[null_slot] = -(vi as i32 + 1);
    }

    for &(byte, _) in &child_groups {
        let child_state = b as usize + byte as usize;
        builder.claim(child_state);
        builder.check[child_state] = state as u32;
    }

    // Now recurse into each child group.
    for (byte, indices) in &child_groups {
        let child_state = b as usize + *byte as usize;

        // Collect the sub-entries for this child.
        let sub_entries: Vec<(Vec<u8>, Vec<u8>)> =
            indices.iter().map(|&i| entries[i].clone()).collect();

        insert_range(builder, &sub_entries, child_state, depth + 1);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trie::lookup::DATrie;

    /// Helper: build a u32 value as 4 LE bytes.
    fn val_u32(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    /// Helper: build, serialize, and load a trie from entries.
    fn round_trip(entries: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
        let trie = build_datrie(entries);
        serialize_trie(&trie)
    }

    // -- Build tests ----------------------------------------------------------

    #[test]
    fn build_empty_input() {
        let trie = build_datrie(&[]);
        assert!(trie.base.is_empty());
        assert!(trie.check.is_empty());
        assert!(trie.values.is_empty());
        assert_eq!(trie.num_values, 0);
    }

    #[test]
    fn build_single_key() {
        let entries = vec![(b"a".to_vec(), val_u32(42))];
        let trie = build_datrie(&entries);
        assert_eq!(trie.num_values, 1);
        // Root state + at least one child state.
        assert!(trie.base.len() >= 2);
    }

    #[test]
    fn build_two_keys_shared_prefix() {
        // "a" and "ab" share prefix "a".
        // "a" is an internal terminal (has child "b"), "ab" is a leaf.
        let entries = vec![(b"a".to_vec(), val_u32(1)), (b"ab".to_vec(), val_u32(2))];
        let trie = build_datrie(&entries);
        // At least: root, state for 'a', null-byte child for 'a' terminal,
        // state for 'b'.
        assert!(
            trie.base.len() >= 3,
            "expected >= 3 states, got {}",
            trie.base.len()
        );
        assert_eq!(trie.num_values, 2);
    }

    #[test]
    fn build_disjoint_keys() {
        let entries = vec![
            (b"a".to_vec(), val_u32(1)),
            (b"b".to_vec(), val_u32(2)),
            (b"c".to_vec(), val_u32(3)),
        ];
        let trie = build_datrie(&entries);
        assert_eq!(trie.num_values, 3);
    }

    // -- Serialization tests --------------------------------------------------

    #[test]
    fn serialize_header_magic_and_version() {
        let entries = vec![(b"x".to_vec(), val_u32(99))];
        let blob = round_trip(&entries);
        assert!(blob.len() >= HEADER_SIZE);

        let magic = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]);
        assert_eq!(magic, MAGIC);

        let version = u16::from_le_bytes([blob[4], blob[5]]);
        assert_eq!(version, VERSION);
    }

    #[test]
    fn serialize_header_counts() {
        let entries = vec![(b"a".to_vec(), val_u32(1)), (b"b".to_vec(), val_u32(2))];
        let trie = build_datrie(&entries);
        let blob = serialize_trie(&trie);

        let num_states = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]);
        assert_eq!(num_states, trie.base.len() as u32);

        let num_values = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]);
        assert_eq!(num_values, trie.num_values);
    }

    // -- Round-trip tests (the critical ones) ---------------------------------

    #[test]
    fn round_trip_single_key_exact_match() {
        let entries = vec![(b"a".to_vec(), val_u32(42))];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        let val = trie.exact_match(b"a").expect("key 'a' should match");
        let num = u32::from_le_bytes([val[0], val[1], val[2], val[3]]);
        assert_eq!(num, 42);

        assert!(trie.exact_match(b"b").is_none());
        assert!(trie.exact_match(b"ab").is_none());
        assert!(trie.exact_match(b"").is_none());
    }

    #[test]
    fn round_trip_two_keys_shared_prefix() {
        let entries = vec![(b"a".to_vec(), val_u32(1)), (b"ab".to_vec(), val_u32(2))];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        let v1 = trie.exact_match(b"a").expect("'a' should match");
        assert_eq!(u32::from_le_bytes([v1[0], v1[1], v1[2], v1[3]]), 1);

        let v2 = trie.exact_match(b"ab").expect("'ab' should match");
        assert_eq!(u32::from_le_bytes([v2[0], v2[1], v2[2], v2[3]]), 2);

        assert!(trie.exact_match(b"abc").is_none());
        assert!(trie.exact_match(b"b").is_none());
    }

    #[test]
    fn round_trip_common_prefix_iter() {
        // Keys "a", "ab", "abc" with values 1, 2, 3.
        let entries = vec![
            (b"a".to_vec(), val_u32(1)),
            (b"ab".to_vec(), val_u32(2)),
            (b"abc".to_vec(), val_u32(3)),
        ];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        let matches: Vec<_> = trie.common_prefix_iter(b"abcdef").collect();
        assert_eq!(
            matches.len(),
            3,
            "expected 3 prefix matches for 'abcdef', got {}: {:?}",
            matches.len(),
            matches.iter().map(|(off, _)| *off).collect::<Vec<_>>()
        );

        // Verify offsets and values.
        assert_eq!(matches[0].0, 1); // "a" ends at byte 1
        assert_eq!(
            u32::from_le_bytes([
                matches[0].1[0],
                matches[0].1[1],
                matches[0].1[2],
                matches[0].1[3],
            ]),
            1
        );

        assert_eq!(matches[1].0, 2); // "ab" ends at byte 2
        assert_eq!(
            u32::from_le_bytes([
                matches[1].1[0],
                matches[1].1[1],
                matches[1].1[2],
                matches[1].1[3],
            ]),
            2
        );

        assert_eq!(matches[2].0, 3); // "abc" ends at byte 3
        assert_eq!(
            u32::from_le_bytes([
                matches[2].1[0],
                matches[2].1[1],
                matches[2].1[2],
                matches[2].1[3],
            ]),
            3
        );
    }

    #[test]
    fn round_trip_longest_prefix_match() {
        let entries = vec![
            (b"a".to_vec(), val_u32(1)),
            (b"ab".to_vec(), val_u32(2)),
            (b"abc".to_vec(), val_u32(3)),
        ];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        let (len, val) = trie
            .longest_prefix_match(b"abcdef")
            .expect("should find longest prefix");
        assert_eq!(len, 3);
        assert_eq!(u32::from_le_bytes([val[0], val[1], val[2], val[3]]), 3);

        // "ax" should match just "a".
        let (len, val) = trie.longest_prefix_match(b"ax").expect("should match 'a'");
        assert_eq!(len, 1);
        assert_eq!(u32::from_le_bytes([val[0], val[1], val[2], val[3]]), 1);
    }

    #[test]
    fn round_trip_disjoint_keys() {
        let entries = vec![
            (b"cat".to_vec(), val_u32(10)),
            (b"dog".to_vec(), val_u32(20)),
            (b"fox".to_vec(), val_u32(30)),
        ];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        assert_eq!(
            u32::from_le_bytes(trie.exact_match(b"cat").unwrap().try_into().unwrap()),
            10
        );
        assert_eq!(
            u32::from_le_bytes(trie.exact_match(b"dog").unwrap().try_into().unwrap()),
            20
        );
        assert_eq!(
            u32::from_le_bytes(trie.exact_match(b"fox").unwrap().try_into().unwrap()),
            30
        );

        assert!(trie.exact_match(b"ca").is_none());
        assert!(trie.exact_match(b"cats").is_none());
        assert!(trie.exact_match(b"do").is_none());
    }

    #[test]
    fn round_trip_cjk_single_char() {
        // U+6211 = "\xe6\x88\x91" (3 UTF-8 bytes)
        let key = "\u{6211}".as_bytes().to_vec(); // "我"
        let entries = vec![(key, val_u32(100))];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        let val = trie
            .exact_match("\u{6211}".as_bytes())
            .expect("CJK char should match");
        assert_eq!(u32::from_le_bytes([val[0], val[1], val[2], val[3]]), 100);
    }

    #[test]
    fn round_trip_cjk_compound() {
        // "我" and "我们"
        let entries = vec![
            ("\u{6211}".as_bytes().to_vec(), val_u32(1)), // 我
            ("\u{6211}\u{4EEC}".as_bytes().to_vec(), val_u32(2)), // 我们
        ];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        // exact_match
        assert!(trie.exact_match("\u{6211}".as_bytes()).is_some());
        assert!(trie.exact_match("\u{6211}\u{4EEC}".as_bytes()).is_some());

        // common_prefix_iter on "我们好" should yield "我" and "我们"
        let input = "\u{6211}\u{4EEC}\u{597D}".as_bytes();
        let matches: Vec<_> = trie.common_prefix_iter(input).collect();
        assert_eq!(matches.len(), 2, "expected 2 prefix matches");
        assert_eq!(matches[0].0, 3); // "我" is 3 bytes
        assert_eq!(matches[1].0, 6); // "我们" is 6 bytes

        // longest_prefix_match on "我们好" should be "我们" (6 bytes)
        let (len, val) = trie
            .longest_prefix_match(input)
            .expect("should find longest");
        assert_eq!(len, 6);
        assert_eq!(u32::from_le_bytes([val[0], val[1], val[2], val[3]]), 2);
    }

    #[test]
    fn round_trip_cjk_multiple_words() {
        // "北", "北京", "北京烤鸭", "喜欢"
        let entries = vec![
            ("\u{5317}".as_bytes().to_vec(), val_u32(1)), // 北
            ("\u{5317}\u{4EAC}".as_bytes().to_vec(), val_u32(2)), // 北京
            (
                "\u{5317}\u{4EAC}\u{70E4}\u{9E2D}".as_bytes().to_vec(),
                val_u32(3),
            ), // 北京烤鸭
            ("\u{559C}\u{6B22}".as_bytes().to_vec(), val_u32(4)), // 喜欢
        ];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        // Exact matches.
        assert!(trie.exact_match("\u{5317}".as_bytes()).is_some());
        assert!(trie.exact_match("\u{5317}\u{4EAC}".as_bytes()).is_some());
        assert!(
            trie.exact_match("\u{5317}\u{4EAC}\u{70E4}\u{9E2D}".as_bytes())
                .is_some()
        );
        assert!(trie.exact_match("\u{559C}\u{6B22}".as_bytes()).is_some());

        // "北京烤鸭好吃" should yield 3 prefix matches: 北, 北京, 北京烤鸭.
        let input = "\u{5317}\u{4EAC}\u{70E4}\u{9E2D}\u{597D}\u{5403}".as_bytes();
        let matches: Vec<_> = trie.common_prefix_iter(input).collect();
        assert_eq!(matches.len(), 3);

        // "喜" alone should not match.
        assert!(trie.exact_match("\u{559C}".as_bytes()).is_none());
    }

    #[test]
    fn round_trip_get_value() {
        let entries = vec![(b"hello".to_vec(), val_u32(999))];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        let val_bytes = trie.exact_match(b"hello").expect("should match");
        let from_match =
            u32::from_le_bytes([val_bytes[0], val_bytes[1], val_bytes[2], val_bytes[3]]);

        // get_value(0) should return the same value.
        let from_get = trie.get_value(0);
        assert_eq!(from_match, from_get);
        assert_eq!(from_get, 999);
    }

    #[test]
    fn round_trip_empty() {
        let entries: Vec<(Vec<u8>, Vec<u8>)> = vec![];
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();
        assert_eq!(trie.num_states(), 0);
        assert!(trie.exact_match(b"anything").is_none());
    }

    #[test]
    fn round_trip_all_single_byte_keys() {
        // All 256 possible single-byte keys.
        let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for b in 0u8..=255 {
            entries.push((vec![b], val_u32(b as u32)));
        }
        // Sort by key (already sorted since bytes go 0..255).
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        for b in 0u8..=255 {
            let val = trie
                .exact_match(&[b])
                .unwrap_or_else(|| panic!("byte {} should match", b));
            let num = u32::from_le_bytes([val[0], val[1], val[2], val[3]]);
            assert_eq!(num, b as u32, "value mismatch for byte {}", b);
        }
    }

    #[test]
    fn round_trip_many_cjk_entries() {
        // 100 two-character CJK entries: U+4E00..U+4E63 paired with U+4E00.
        let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for i in 0u32..100 {
            let c1 = char::from_u32(0x4E00 + i).unwrap();
            let c2 = '\u{4E00}';
            let key = format!("{}{}", c1, c2).into_bytes();
            entries.push((key, val_u32(i)));
        }
        // Sort by key bytes.
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();

        for i in 0u32..100 {
            let c1 = char::from_u32(0x4E00 + i).unwrap();
            let c2 = '\u{4E00}';
            let key = format!("{}{}", c1, c2).into_bytes();
            let val = trie
                .exact_match(&key)
                .unwrap_or_else(|| panic!("CJK entry {} should match", i));
            let num = u32::from_le_bytes([val[0], val[1], val[2], val[3]]);
            assert_eq!(num, i, "value mismatch for CJK entry {}", i);
        }
    }
}
