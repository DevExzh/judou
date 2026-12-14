// crates/judou-core/src/trie/build.rs

//! Double-array trie builder and serializer.
//!
//! This module provides build-time code that compiles sorted `(key, value)`
//! byte pairs into a packed trie via a double-array intermediate. The resulting
//! binary can be loaded zero-copy by [`super::lookup::DATrie::from_bytes`].
//!
//! # Round-trip invariant
//!
//! `build_datrie -> serialize_trie -> DATrie::from_bytes -> lookup` must
//! always produce correct results.

use super::format::*;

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
/// Entries must be in nondecreasing lexicographic order by key bytes.
/// This keeps a prefix before its extensions and equal prefixes contiguous.
/// Each key is a byte sequence (typically UTF-8 text) and each value is
/// a byte sequence that will be stored in the value region. Values are
/// padded or truncated to exactly 4 bytes. For duplicate keys the first
/// value wins. Byte zero is reserved for internal terminal values.
pub fn build_datrie(entries: &[(Vec<u8>, Vec<u8>)]) -> TrieData {
    debug_assert!(entries.iter().is_sorted_by_key(|(key, _)| key));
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

/// Serialize a [`TrieData`] into the packed format read by
/// [`super::lookup::DATrie::from_bytes`].
///
/// Pack at serialization time so users of the byte builder can still
/// patch value offsets and append dictionary-specific data. In particular,
/// the pinyin tables adjust every offset after assigning value indices.
///
/// If a caller has truncated the value table, write version 1 so a match
/// with a missing value still returns an empty slice. Every version 2
/// terminal must contain a complete four-byte value.
pub fn serialize_trie(trie: &TrieData) -> Vec<u8> {
    let mut pack = Pack::new(trie);
    if !trie.base.is_empty() {
        pack.cells.push([0; 2]);
        if pack.emit(0, 0).is_none() {
            return legacy_blob(trie);
        }
    }
    let mut buf =
        Vec::with_capacity(HEADER_SIZE + pack.cells.len() * CELL_SIZE + trie.values.len());
    buf.extend_from_slice(&MAGIC.to_le_bytes());
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&u32::try_from(pack.cells.len()).unwrap().to_le_bytes());
    buf.extend_from_slice(&trie.num_values.to_le_bytes());
    for cell in pack.cells {
        for word in cell {
            buf.extend_from_slice(&word.to_le_bytes());
        }
    }
    buf.extend_from_slice(&trie.values);
    buf
}

/// Write the original format directly from the public byte builder.
fn legacy_blob(trie: &TrieData) -> Vec<u8> {
    let mut blob = MAGIC.to_le_bytes().to_vec();
    blob.extend_from_slice(&1u16.to_le_bytes());
    blob.extend_from_slice(&0u16.to_le_bytes());
    blob.extend_from_slice(&(trie.base.len() as u32).to_le_bytes());
    blob.extend_from_slice(&trie.num_values.to_le_bytes());
    for &base in &trie.base {
        blob.extend_from_slice(&base.to_le_bytes());
    }
    for &check in &trie.check {
        blob.extend_from_slice(&check.to_le_bytes());
    }
    blob.extend_from_slice(&trie.values);
    blob
}

struct Pack<'a> {
    trie: &'a TrieData,
    offsets: Vec<usize>,
    edges: Vec<u8>,
    cells: Vec<[u32; 2]>,
}

impl<'a> Pack<'a> {
    fn new(trie: &'a TrieData) -> Self {
        // Gather each state's occupied child bytes contiguously. Avoid
        // allocating a Vec for every intermediate byte of every key.
        let mut offsets = vec![0; trie.base.len() + 1];
        let occupied = || {
            trie.check
                .iter()
                .enumerate()
                .skip(1)
                .filter(|&(_, &parent)| parent != FREE)
        };
        for (_, &parent) in occupied() {
            offsets[parent as usize] += 1;
        }
        let mut count = 0;
        for offset in &mut offsets {
            count += *offset;
            *offset = count;
        }
        let mut edges = vec![0; count];
        // Fill backwards to turn end offsets into starts and retain
        // ascending byte order, including the virtual NUL child first.
        for (child, &parent) in occupied().rev() {
            let parent = parent as usize;
            offsets[parent] -= 1;
            edges[offsets[parent]] = (child - trie.base[parent] as usize) as u8;
        }
        Self {
            trie,
            offsets,
            edges,
            cells: Vec::new(),
        }
    }

    fn row(&self, state: usize) -> &[u8] {
        &self.edges[self.offsets[state]..self.offsets[state + 1]]
    }

    fn children(&self, state: usize) -> impl Iterator<Item = (u8, usize)> + '_ {
        self.row(state)
            .iter()
            .map(move |&byte| (byte, self.trie.base[state] as usize + byte as usize))
    }

    // Fold three-byte paths only when *every* such path in this row
    // is complete. A binary key may end midway (leaf or NUL child),
    // or have an arbitrary byte instead of a continuation.
    fn labels(&self, state: usize) -> Option<Vec<(u32, usize)>> {
        let mut row = Vec::new();
        for (a, child) in self.children(state) {
            if !(0xe4..=0xe9).contains(&a) {
                row.push((a as u32, child));
                continue;
            }
            if self.row(child).is_empty() {
                return None;
            }
            for (b, middle) in self.children(child) {
                if b & 0xc0 != 0x80 || self.row(middle).is_empty() {
                    return None;
                }
                for (c, end) in self.children(middle) {
                    if c & 0xc0 != 0x80 {
                        return None;
                    }
                    row.push((cjk_label(a, b, c), end));
                }
            }
        }
        Some(row)
    }

    fn value(&self, leaf: i32) -> Option<u32> {
        let bytes = self.trie.values.as_chunks::<4>().0.get(!leaf as usize)?;
        Some(u32::from_le_bytes(*bytes))
    }

    // A missing four-byte value cannot be encoded inline.
    fn emit(&mut self, state: usize, slot: usize) -> Option<()> {
        let base = self.trie.base[state];
        if base < 0 {
            self.cells[slot][0] |= LEAF | TERMINAL;
            self.cells[slot][1] = self.value(base)?;
            return Some(());
        }

        let mut row = self.labels(state).unwrap_or_else(|| {
            self.cells[slot][0] |= BYTE;
            self.children(state)
                .map(|(label, id)| (label as u32, id))
                .collect()
        });
        // A v1 virtual NUL child holds an internal terminal's value.
        // Move it immediately before the child table so label zero need
        // not participate in collisions, but remains reachable by exact
        // and common-prefix lookups. Longest-prefix stops before NUL.
        if self.row(state).first() == Some(&0) && self.trie.base[base as usize] < 0 {
            row.remove(0);
            self.cells[slot][0] |= TERMINAL;
            self.cells
                .push([LEAF | TERMINAL, self.value(self.trie.base[base as usize])?]);
        }
        // At 1024 children use a direct table for the entire alphabet.
        // Otherwise leave space for collisions, with one cell for a
        // single child. No two rows share a slot.
        let width = if row.len() >= 1024 {
            LABEL_COUNT
        } else {
            (row.len() + row.len() / 2).next_power_of_two()
        };
        debug_assert!(width >= row.len() && width <= LABEL_COUNT);
        debug_assert!(width == LABEL_COUNT || width.is_power_of_two());
        let shift = 16 - width.next_power_of_two().trailing_zeros();
        debug_assert!(shift <= 16);
        let meta = shift << SHIFT;
        let start = self.cells.len();
        self.cells[slot][0] |= meta;
        self.cells[slot][1] = u32::try_from(start).unwrap();
        self.cells.resize(start + width, [FREE_LABEL, 0]);
        // Claim all siblings before recursion. Reuse the label column to
        // remember each child's final slot after resolving collisions.
        for (label, _) in &mut row {
            debug_assert!(*label < FREE_LABEL && (*label as usize) < LABEL_COUNT);
            let offset = bucket(*label, meta);
            debug_assert!(offset < width);
            let mut idx = start + offset;
            while self.cells[idx][0] != FREE_LABEL {
                self.cells[idx][0] |= MORE;
                idx += 1;
                if idx == self.cells.len() {
                    self.cells.push([FREE_LABEL, 0]);
                }
            }
            self.cells[idx][0] = *label;
            *label = u32::try_from(idx).unwrap();
        }
        for (idx, child) in row {
            self.emit(child, idx as usize)?;
        }
        Some(())
    }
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
    // Sorted entries with a shared prefix form a contiguous subslice.
    // Keep the first duplicate, as in the original byte builder.
    let split = entries.partition_point(|(key, _)| key.len() == depth);
    let (terminals, longer) = entries.split_at(split);
    let terminal = terminals.first().map(|(_, v)| builder.alloc_value(v));
    if longer.is_empty() {
        builder.base[state] = !(terminal.unwrap() as i32);
        return;
    }

    let groups = || longer.chunk_by(|a, b| a.0[depth] == b.0[depth]);
    let children: Vec<u8> = terminal
        .iter()
        .map(|_| 0)
        .chain(groups().map(|group| group[0].0[depth]))
        .collect();
    let base = builder.find_base(&children);
    builder.base[state] = base;
    let base = base as usize;

    // Claim every sibling before recursion can reuse its slot.
    for byte in children {
        let slot = base + byte as usize;
        builder.claim(slot);
        builder.check[slot] = state as u32;
    }
    if let Some(index) = terminal {
        builder.base[base] = !(index as i32);
    }
    for group in groups() {
        insert_range(builder, group, base + group[0].0[depth] as usize, depth + 1);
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

    #[test]
    fn packed_matches_legacy_on_binary_and_text_prefixes() {
        let mut keys = vec![
            b"".to_vec(),
            b"a".to_vec(),
            b"ab".to_vec(),
            b"b\0z".to_vec(),
            vec![b'c', 0xe4],
            vec![b'c', 0xe4, 0xb8],
            "c中".as_bytes().to_vec(),
            "é𠀀".as_bytes().to_vec(),
            "中国".as_bytes().to_vec(),
            "中国人".as_bytes().to_vec(),
            "中国人😀".as_bytes().to_vec(),
        ];
        // All these labels collide at the last bucket under 'x'. Some
        // of the displaced siblings also have their own child tables.
        for i in 0..8 {
            let ch = char::from_u32(0x4e0f + 16 * i).unwrap();
            keys.push(format!("x{ch}").into_bytes());
            keys.push(format!("x{ch}字").into_bytes());
        }
        keys.sort();
        let entries: Vec<_> = keys
            .iter()
            .enumerate()
            .map(|(i, key)| (key.clone(), val_u32(u32::MAX - i as u32)))
            .collect();
        let mut data = build_datrie(&entries);
        data.values.extend_from_slice(b"extra");
        let old = legacy_blob(&data);
        let new = serialize_trie(&data);
        assert_eq!(new, serialize_trie(&data));
        let legacy = DATrie::from_bytes(&old).unwrap();
        let packed = DATrie::from_bytes(&new).unwrap();
        assert_eq!(legacy.vals(), packed.vals());
        for key in keys {
            for end in 0..=key.len() {
                for suffix in [b"".as_slice(), b"\0", b"\x80", b"\xe4\x38\xad", b"!"] {
                    let query = [&key[..end], suffix].concat();
                    assert_eq!(
                        packed.exact_match(&query),
                        legacy.exact_match(&query),
                        "{query:?}"
                    );
                    assert_eq!(
                        packed.longest_prefix_match(&query),
                        legacy.longest_prefix_match(&query),
                        "{query:?}"
                    );
                    assert!(
                        packed
                            .common_prefix_iter(&query)
                            .eq(legacy.common_prefix_iter(&query)),
                        "{query:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn direct_root_covers_both_ends_of_folded_range() {
        let mut entries: Vec<_> = (0x4000..0x4400)
            .chain([0x9fff])
            .map(|cp| {
                (
                    char::from_u32(cp).unwrap().to_string().into_bytes(),
                    val_u32(cp),
                )
            })
            .collect();
        entries.push(("𠀀".as_bytes().to_vec(), val_u32(0x20000)));
        entries.insert(0, (b"ab".to_vec(), val_u32(1)));
        let blob = round_trip(&entries);
        let trie = DATrie::from_bytes(&blob).unwrap();
        for (key, value) in entries {
            assert_eq!(trie.exact_match(&key), Some(value.as_slice()));
            assert!(
                trie.common_prefix_iter(&key)
                    .eq([(key.len(), value.as_slice())])
            );
        }
        for miss in [b"xab".as_slice(), b"\xe4", b"\xe4ab", "字".as_bytes()] {
            let mut iter = trie.common_prefix_iter(miss);
            assert_eq!(iter.next(), None);
            assert_eq!(iter.next(), None);
        }
        assert!(trie.exact_match("字".as_bytes()).is_none());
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
    fn truncated_values_preserve_empty_matches() {
        let entries = [(b"a".to_vec(), val_u32(1)), (b"ab".to_vec(), val_u32(2))];
        for len in 0..8 {
            let mut data = build_datrie(&entries);
            data.values.truncate(len);
            let blob = serialize_trie(&data);
            let trie = DATrie::from_bytes(&blob).unwrap();
            let first = data.values.get(..4).unwrap_or_default();
            assert_eq!(trie.vals(), data.values);
            assert_eq!(trie.exact_match(b"a"), Some(first));
            assert_eq!(trie.exact_match(b"ab"), Some(&[][..]));
            assert_eq!(trie.longest_prefix_match(b"abc"), Some((2, &[][..])));
            assert!(
                trie.common_prefix_iter(b"abc")
                    .eq([(1, first), (2, &[][..])])
            );
        }
    }

    #[test]
    fn serialize_header_counts() {
        let entries = vec![(b"a".to_vec(), val_u32(1)), (b"b".to_vec(), val_u32(2))];
        let trie = build_datrie(&entries);
        let blob = serialize_trie(&trie);

        let num_states = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
        assert_eq!(num_states, DATrie::from_bytes(&blob).unwrap().num_states());
        assert_eq!(
            blob.len(),
            HEADER_SIZE + CELL_SIZE * num_states + trie.values.len()
        );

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
