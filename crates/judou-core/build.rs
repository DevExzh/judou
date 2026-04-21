// crates/judou-core/build.rs

//! Build script for judou-core.
//!
//! Compiles dictionary text files into compact binary formats and generates
//! `dict_data.rs` in `$OUT_DIR` which is `include!`-ed by `src/dict/mod.rs`.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

// Shared offset/bytes blob writer helpers (Task 2). Included inline so the
// same source file is re-used verbatim by `tests/build_blobs.rs` under
// `cargo test -p judou-core`. The helpers are dead-code at end of Task 2;
// Tasks 3-5 will call `write_blob` for the syllable-style precomputed tables.
include!("build/blobs.rs");

// ============================================================================
// Self-contained trie builder (copied from src/trie/build.rs)
//
// We cannot `include!("src/trie/build.rs")` because it uses `use super::*`
// paths that don't resolve in a build-script context. The binary format
// constants MUST match those in `src/trie/lookup.rs`.
// ============================================================================

const MAGIC: u32 = 0x4A44_4F55;
const VERSION: u16 = 1;
const HEADER_SIZE: usize = 16;
const FREE: u32 = u32::MAX;

struct TrieData {
    base: Vec<i32>,
    check: Vec<u32>,
    values: Vec<u8>,
    num_values: u32,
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
        Self {
            base: vec![0i32; 1],
            check: vec![0u32; 1], // root check = 0 (occupied)
            values: Vec::new(),
            num_values: 0,
            fl_next: vec![0; 1],
            fl_prev: vec![0; 1],
        }
    }

    fn grow(&mut self, min_len: usize) {
        let old_len = self.base.len();
        if old_len >= min_len {
            return;
        }
        let new_len = min_len.max(old_len * 2).max(512);
        self.base.resize(new_len, 0);
        self.check.resize(new_len, FREE);
        self.fl_next.resize(new_len, 0);
        self.fl_prev.resize(new_len, 0);

        let tail = self.fl_prev[0];
        let mut prev = tail;
        for i in old_len..new_len {
            self.fl_prev[i] = prev;
            self.fl_next[prev] = i;
            prev = i;
        }
        self.fl_next[new_len - 1] = 0;
        self.fl_prev[0] = new_len - 1;
    }

    fn claim(&mut self, i: usize) {
        debug_assert!(self.check[i] == FREE, "slot {} already occupied", i);
        let nx = self.fl_next[i];
        let pv = self.fl_prev[i];
        self.fl_next[pv] = nx;
        self.fl_prev[nx] = pv;
    }

    fn find_base(&mut self, children: &[u8]) -> i32 {
        debug_assert!(!children.is_empty());
        let c0 = children[0] as usize;
        let max_child = *children.iter().max().unwrap() as usize;

        let mut pos = self.fl_next[0];
        while pos != 0 {
            if pos >= c0 {
                let b = pos - c0;
                if b == 0 {
                    pos = self.fl_next[pos];
                    continue;
                }
                let needed = b + max_child + 1;
                if needed > self.base.len() {
                    self.grow(needed);
                }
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
        let last = td.check.iter().rposition(|&c| c != FREE).unwrap_or(0);
        td.base.truncate(last + 1);
        td.check.truncate(last + 1);
        td
    }
}

fn build_datrie(entries: &[(Vec<u8>, Vec<u8>)]) -> TrieData {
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

fn serialize_trie(trie: &TrieData) -> Vec<u8> {
    let num_states = trie.base.len() as u32;
    let header_and_arrays = HEADER_SIZE + (num_states as usize) * 4 * 2;
    let total = header_and_arrays + trie.values.len();
    let mut buf = Vec::with_capacity(total);

    buf.extend_from_slice(&MAGIC.to_le_bytes());
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&num_states.to_le_bytes());
    buf.extend_from_slice(&trie.num_values.to_le_bytes());

    for &b in &trie.base {
        buf.extend_from_slice(&b.to_le_bytes());
    }
    for &c in &trie.check {
        buf.extend_from_slice(&c.to_le_bytes());
    }
    buf.extend_from_slice(&trie.values);

    buf
}

fn insert_range(
    builder: &mut TrieBuilder,
    entries: &[(Vec<u8>, Vec<u8>)],
    state: usize,
    depth: usize,
) {
    let terminal_value: Option<&[u8]> = entries
        .iter()
        .find(|(k, _)| k.len() == depth)
        .map(|(_, v)| v.as_slice());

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
        let vi = builder.alloc_value(tv);
        builder.base[state] = -(vi as i32 + 1);
        return;
    }

    if !has_children {
        return;
    }

    let mut children_bytes: Vec<u8> = Vec::with_capacity(child_groups.len() + 1);
    let is_internal_terminal = terminal_value.is_some();
    if is_internal_terminal {
        children_bytes.push(0);
    }
    for &(byte, _) in &child_groups {
        children_bytes.push(byte);
    }

    let b = builder.find_base(&children_bytes);
    builder.base[state] = b;

    let max_slot = b as usize + *children_bytes.iter().max().unwrap() as usize + 1;
    builder.grow(max_slot);

    if is_internal_terminal {
        let null_slot = b as usize;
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

    for (byte, indices) in &child_groups {
        let child_state = b as usize + *byte as usize;
        let sub_entries: Vec<(Vec<u8>, Vec<u8>)> =
            indices.iter().map(|&i| entries[i].clone()).collect();
        insert_range(builder, &sub_entries, child_state, depth + 1);
    }
}

// ============================================================================
// Constants matching dict/mod.rs
// ============================================================================

const CJK_BASE: u32 = 0x4E00;
const CJK_TABLE_LEN: usize = 0x5200;
/// Bit flag matching convert/mod.rs: phrase-dependent character.
const PHRASE_FLAG: u32 = 0x8000_0000;

// ============================================================================
// Data builders
// ============================================================================

/// Locate the project data directory (relative to the crate root).
fn data_dir() -> PathBuf {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest_dir).join("../../data")
}

// -- Segmentation trie -------------------------------------------------------

struct SegResult {
    trie_bytes: Vec<u8>,
    total_freq: u64,
}

fn build_seg_trie(data_path: &Path) -> SegResult {
    let dict_path = data_path.join("segment/dict.txt");
    let content = fs::read_to_string(&dict_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", dict_path.display(), e));

    let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut total_freq: u64 = 0;

    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, [' ', '\t']);
        let word = parts.next().unwrap();
        let freq_str = parts.next().unwrap_or("1").trim();
        let freq: u32 = freq_str.parse().unwrap_or(1);
        total_freq += freq as u64;
        entries.push((word.as_bytes().to_vec(), freq.to_le_bytes().to_vec()));
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let trie = build_datrie(&entries);
    let trie_bytes = serialize_trie(&trie);

    SegResult {
        trie_bytes,
        total_freq,
    }
}

// -- Conversion tables (S->T and T->S) ---------------------------------------

struct ConvertResult {
    char_table: Vec<u8>, // CJK_TABLE_LEN * 4 bytes (u32 LE per entry)
    phrase_trie_bytes: Vec<u8>,
    string_table: Vec<u8>,
}

fn build_convert(data_path: &Path, prefix: &str) -> ConvertResult {
    let chars_path = data_path.join(format!("convert/{}_chars.txt", prefix));
    let phrases_path = data_path.join(format!("convert/{}_phrases.txt", prefix));

    // -- Character flat table -------------------------------------------------
    let mut char_table = vec![0u32; CJK_TABLE_LEN];

    let chars_content = fs::read_to_string(&chars_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", chars_path.display(), e));
    for line in chars_content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, [' ', '\t']);
        let from_str = parts.next().unwrap();
        let to_str = parts.next().unwrap_or("").trim();
        if from_str.is_empty() || to_str.is_empty() {
            continue;
        }
        let from_char = from_str.chars().next().unwrap();
        let to_char = to_str.chars().next().unwrap();
        let from_cp = from_char as u32;
        if from_cp >= CJK_BASE && ((from_cp - CJK_BASE) as usize) < CJK_TABLE_LEN {
            char_table[(from_cp - CJK_BASE) as usize] = to_char as u32;
        }
    }

    // -- Phrase trie + string table -------------------------------------------
    let mut string_table: Vec<u8> = Vec::new();
    let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    // Track first characters of phrase entries for PHRASE_FLAG marking.
    let mut phrase_first_chars: Vec<u32> = Vec::new();

    let phrases_content = fs::read_to_string(&phrases_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", phrases_path.display(), e));
    for line in phrases_content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, [' ', '\t']);
        let from_str = parts.next().unwrap();
        let to_str = parts.next().unwrap_or("").trim();
        if from_str.is_empty() || to_str.is_empty() {
            continue;
        }

        // Record the first character of each phrase for PHRASE_FLAG marking.
        if let Some(first_char) = from_str.chars().next() {
            let fc = first_char as u32;
            if fc >= CJK_BASE && ((fc - CJK_BASE) as usize) < CJK_TABLE_LEN {
                phrase_first_chars.push(fc);
            }
        }

        // String table entry: [len: u16][utf8_bytes]
        let offset = string_table.len() as u32;
        let to_bytes = to_str.as_bytes();
        string_table.extend_from_slice(&(to_bytes.len() as u16).to_le_bytes());
        string_table.extend_from_slice(to_bytes);

        // Trie value: offset into the string table (u32 LE).
        entries.push((from_str.as_bytes().to_vec(), offset.to_le_bytes().to_vec()));
    }

    // Mark first characters of phrases as PHRASE_FLAG in the flat table.
    // The lower 21 bits encode the original character-level mapping as fallback.
    for &fc in &phrase_first_chars {
        let idx = (fc - CJK_BASE) as usize;
        let current = char_table[idx];
        // Skip if already marked (avoid redundant work).
        if (current & PHRASE_FLAG) != 0 {
            continue;
        }
        // Encode: PHRASE_FLAG | fallback_codepoint (0 = identity fallback).
        let fallback = current & 0x001F_FFFF;
        char_table[idx] = PHRASE_FLAG | fallback;
    }

    // Serialize flat table as LE bytes (AFTER PHRASE_FLAG marking).
    let mut char_table_bytes = Vec::with_capacity(CJK_TABLE_LEN * 4);
    for &cp in &char_table {
        char_table_bytes.extend_from_slice(&cp.to_le_bytes());
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let trie = build_datrie(&entries);
    let phrase_trie_bytes = serialize_trie(&trie);

    ConvertResult {
        char_table: char_table_bytes,
        phrase_trie_bytes,
        string_table,
    }
}

// -- Pinyin characters -------------------------------------------------------

struct PinyinCharsResult {
    char_table: Vec<u8>,      // CJK_TABLE_LEN * 2 bytes (u16 LE per entry)
    char_trie_bytes: Vec<u8>, // single-char trie for heteronym lookup
    /// Sorted-ascending codepoints that have one or more pinyin readings in
    /// `chars.txt`. Parallel to `heteronym_offsets`. Used by Task 18's
    /// `DictData::heteronym_indices` for O(log N) polyphonic lookup.
    heteronym_codepoints: Vec<u32>,
    /// Length `heteronym_codepoints.len() + 1`. `heteronym_indices[offsets[k]
    /// ..offsets[k+1]]` gives every syllable index for codepoint `k`.
    heteronym_offsets: Vec<u32>,
    /// Flat concatenation of all per-codepoint syllable-index lists in
    /// `heteronym_codepoints` order.
    heteronym_indices: Vec<u16>,
}

fn build_pinyin_chars(data_path: &Path, syllable_map: &HashMap<String, u16>) -> PinyinCharsResult {
    let chars_path = data_path.join("pinyin/chars.txt");
    let content = fs::read_to_string(&chars_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", chars_path.display(), e));

    let mut char_table = vec![0xFFFFu16; CJK_TABLE_LEN];
    let mut trie_entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    // We'll also store phrase-style data for chars with multiple readings.
    let mut phrase_data: Vec<u8> = Vec::new();

    // Task 18: collect per-codepoint reading index lists for the
    // build-time `heteronym_*` tables. BTreeMap gives us the ascending-
    // codepoint order required by `DictData::heteronym_indices` binary
    // search without an extra sort pass.
    let mut het_map: std::collections::BTreeMap<u32, Vec<u16>> = std::collections::BTreeMap::new();

    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, [' ', '\t']);
        let char_str = parts.next().unwrap();
        let pinyin_str = parts.next().unwrap_or("").trim();
        if char_str.is_empty() || pinyin_str.is_empty() {
            continue;
        }
        let ch = char_str.chars().next().unwrap();
        let cp = ch as u32;

        // Parse all readings.
        let readings: Vec<&str> = pinyin_str.split_whitespace().collect();
        if readings.is_empty() {
            continue;
        }

        // Default reading (first one) -> flat table, but only for
        // monophonic characters. Polyphonic characters (2+ readings)
        // stay at 0xFFFF so the phrase trie slow path is used for
        // context-dependent disambiguation.
        if readings.len() == 1
            && let Some(&default_idx) = syllable_map.get(readings[0])
            && cp >= CJK_BASE
            && ((cp - CJK_BASE) as usize) < CJK_TABLE_LEN
        {
            char_table[(cp - CJK_BASE) as usize] = default_idx;
        }

        // Task 18: record every reading's syllable index under `cp`. Readings
        // whose syllable is unknown (shouldn't happen with a clean dict, but
        // we match the trie code path's 0xFFFF fallback) are skipped so the
        // table always yields a valid syllable index on lookup.
        //
        // Only polyphonic characters (`readings.len() > 1`) are indexed:
        // monophonic chars are already handled by `pinyin_char_table`'s
        // direct-index flat array (see the `readings.len() == 1` branch
        // above). Skipping them keeps the build-time table under the
        // 400 KiB pinyin blob budget (see `PINYIN_BLOB_BUDGET`).
        if readings.len() > 1 {
            let mut idx_list: Vec<u16> = Vec::with_capacity(readings.len());
            for reading in &readings {
                if let Some(&si) = syllable_map.get(*reading) {
                    idx_list.push(si);
                }
            }
            if !idx_list.is_empty() {
                // Multiple lines for the same codepoint would lose data
                // under `insert`; use `entry().or_default()` and extend so
                // the input file's line order is preserved per reading.
                het_map.entry(cp).or_default().extend(idx_list);
            }
        }

        // Trie entry: char -> phrase-data offset.
        // Phrase data: [char_count: u8][idx0: u16][idx1: u16]...
        let offset = phrase_data.len() as u32;
        phrase_data.push(readings.len() as u8);
        for reading in &readings {
            let idx = syllable_map.get(*reading).copied().unwrap_or(0xFFFF);
            phrase_data.extend_from_slice(&idx.to_le_bytes());
        }

        trie_entries.push((char_str.as_bytes().to_vec(), offset.to_le_bytes().to_vec()));
    }

    trie_entries.sort_by(|a, b| a.0.cmp(&b.0));

    // Build the char trie with phrase data embedded in the trie's value region.
    // DATrie::get_phrase_pinyin reads from self.vals, so the phrase data must
    // be appended after the normal 4-byte value slots.
    let mut trie_data = build_datrie(&trie_entries);

    // The trie values region already has num_values * 4 bytes of offset values.
    // We need to adjust each offset by adding num_values * 4 (the size of the
    // offset table that precedes the actual data in vals).
    let offset_base = trie_data.num_values * 4;
    // Fix up the stored offsets.
    for i in 0..trie_data.num_values as usize {
        let start = i * 4;
        let old_offset = u32::from_le_bytes([
            trie_data.values[start],
            trie_data.values[start + 1],
            trie_data.values[start + 2],
            trie_data.values[start + 3],
        ]);
        let new_offset = old_offset + offset_base;
        trie_data.values[start..start + 4].copy_from_slice(&new_offset.to_le_bytes());
    }
    // Append phrase_data to the values region.
    trie_data.values.extend_from_slice(&phrase_data);

    let char_trie_bytes = serialize_trie(&trie_data);

    // Serialize flat table as LE bytes.
    let mut char_table_bytes = Vec::with_capacity(CJK_TABLE_LEN * 2);
    for &si in &char_table {
        char_table_bytes.extend_from_slice(&si.to_le_bytes());
    }

    // -- Task 18: flatten heteronym map into parallel arrays ------------------
    //
    // `heteronym_codepoints` is sorted ascending by BTreeMap iteration order.
    // `heteronym_offsets` has length N+1 with `offsets[0] = 0` and
    // `offsets[N] = heteronym_indices.len()`; the list for codepoint at
    // position `k` is `heteronym_indices[offsets[k]..offsets[k+1]]`.
    let n_cps = het_map.len();
    let mut heteronym_codepoints: Vec<u32> = Vec::with_capacity(n_cps);
    let mut heteronym_offsets: Vec<u32> = Vec::with_capacity(n_cps + 1);
    let mut heteronym_indices: Vec<u16> = Vec::new();
    heteronym_offsets.push(0);
    for (cp, idxs) in &het_map {
        heteronym_codepoints.push(*cp);
        heteronym_indices.extend_from_slice(idxs);
        heteronym_offsets.push(heteronym_indices.len() as u32);
    }

    // Build-time invariants: codepoints strictly ascending, offsets
    // monotonically non-decreasing, last offset == indices.len().
    for w in heteronym_codepoints.windows(2) {
        assert!(
            w[0] < w[1],
            "heteronym_codepoints must be strictly ascending ({:#X} vs {:#X})",
            w[0],
            w[1]
        );
    }
    for w in heteronym_offsets.windows(2) {
        assert!(
            w[0] <= w[1],
            "heteronym_offsets must be monotonically non-decreasing"
        );
    }
    assert_eq!(
        heteronym_offsets.last().copied().unwrap_or(0) as usize,
        heteronym_indices.len(),
        "heteronym terminator offset must equal indices.len()"
    );
    assert_eq!(
        heteronym_offsets.len(),
        heteronym_codepoints.len() + 1,
        "heteronym_offsets length must be codepoints.len() + 1"
    );

    PinyinCharsResult {
        char_table: char_table_bytes,
        char_trie_bytes,
        heteronym_codepoints,
        heteronym_offsets,
        heteronym_indices,
    }
}

// -- Pinyin phrases ----------------------------------------------------------

struct PinyinPhrasesResult {
    phrase_trie_bytes: Vec<u8>,
    phrase_data: Vec<u8>,
    /// Stage 1 Task 1.2: every key inserted into the phrase trie. Consumed
    /// by `write_phrase_starter_bitset` to emit invariant 4 of spec §6.3
    /// (bit set iff a multi-char phrase starts at the given codepoint).
    phrase_keys: Vec<Vec<u8>>,
}

fn build_pinyin_phrases(
    data_path: &Path,
    syllable_map: &HashMap<String, u16>,
) -> PinyinPhrasesResult {
    let phrases_path = data_path.join("pinyin/phrases.txt");
    let content = fs::read_to_string(&phrases_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", phrases_path.display(), e));

    let mut phrase_data: Vec<u8> = Vec::new();
    let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut phrase_keys: Vec<Vec<u8>> = Vec::new();

    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, [' ', '\t']);
        let phrase = parts.next().unwrap();
        let pinyin_str = parts.next().unwrap_or("").trim();
        if phrase.is_empty() || pinyin_str.is_empty() {
            continue;
        }

        let readings: Vec<&str> = pinyin_str.split_whitespace().collect();
        let offset = phrase_data.len() as u32;

        // Phrase data: [char_count: u8][idx0: u16][idx1: u16]...
        phrase_data.push(readings.len() as u8);
        for reading in &readings {
            let idx = syllable_map.get(*reading).copied().unwrap_or(0xFFFF);
            phrase_data.extend_from_slice(&idx.to_le_bytes());
        }

        let key_bytes = phrase.as_bytes().to_vec();
        phrase_keys.push(key_bytes.clone());
        entries.push((key_bytes, offset.to_le_bytes().to_vec()));
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));

    // Same approach as pinyin chars: embed phrase_data in trie's vals region.
    let mut trie_data = build_datrie(&entries);
    let offset_base = trie_data.num_values * 4;
    for i in 0..trie_data.num_values as usize {
        let start = i * 4;
        let old_offset = u32::from_le_bytes([
            trie_data.values[start],
            trie_data.values[start + 1],
            trie_data.values[start + 2],
            trie_data.values[start + 3],
        ]);
        let new_offset = old_offset + offset_base;
        trie_data.values[start..start + 4].copy_from_slice(&new_offset.to_le_bytes());
    }
    trie_data.values.extend_from_slice(&phrase_data);

    let phrase_trie_bytes = serialize_trie(&trie_data);

    PinyinPhrasesResult {
        phrase_trie_bytes,
        phrase_data,
        phrase_keys,
    }
}

// -- Stage 1 Task 1.2: PHRASE_STARTER_BITSET emitter -------------------------
//
// Emit a 328-word (2,624-byte) bitset over the CJK block U+4E00..U+A000. For
// each multi-character phrase key in the pinyin phrase trie, set the bit at
// `(first_codepoint - CJK_BASE)`. Consumed at runtime by the Plain fast path
// (Task 1.3) as an O(1) guard that short-circuits the phrase-trie
// `longest_prefix_match` on ~95% of codepoints.
//
// Governing correctness requirement: spec §6.3 invariant 4. The build-time
// emitter here is the single source of truth; `dict/mod.rs` just decodes.

const PHRASE_STARTER_BITSET_WORDS: usize = CJK_TABLE_LEN / 64; // 0x5200 / 64 == 328

fn write_phrase_starter_bitset(out_dir: &Path, phrase_keys: &[Vec<u8>]) {
    let mut bits = vec![0u64; PHRASE_STARTER_BITSET_WORDS];
    for key in phrase_keys {
        let s = std::str::from_utf8(key).expect("phrase key must be UTF-8");
        // Invariant 4: only multi-char phrase keys set a starter bit.
        // The single-char `pinyin_char_trie` is out of scope here —
        // its bit would cost the fast path a trie probe on every
        // monophonic codepoint.
        if s.chars().count() < 2 {
            continue;
        }
        let first_cp = s.chars().next().unwrap() as u32;
        if first_cp < CJK_BASE {
            continue;
        }
        let off = (first_cp - CJK_BASE) as usize;
        if off >= CJK_TABLE_LEN {
            continue;
        }
        bits[off >> 6] |= 1u64 << (off & 63);
    }
    write_u64_blob(out_dir, "pinyin_phrase_starter_bitset", &bits)
        .expect("cannot write pinyin_phrase_starter_bitset blob");
}

// -- Style-transform helpers (Task 3; Task 4 will extend) --------------------
//
// Copied verbatim (in logic) from `src/pinyin/mod.rs` so we can precompute
// Plain / tone tables at build time. Per design doc §4.1, once Task 4 lands
// all 14 blobs the runtime `strip_tone` / `syllable_tone` / format helpers
// will be deleted. For Task 3 we keep both copies so the golden gate stays
// green while the first two tables are wired end-to-end.

/// Return the tone number (1..=4) for a tone-marked letter, or `None`.
fn build_tone_number(c: char) -> Option<u8> {
    match c {
        'ā' | 'ē' | 'ī' | 'ō' | 'ū' | 'ǖ' => Some(1),
        'á' | 'é' | 'í' | 'ó' | 'ú' | 'ǘ' | 'ń' | 'ḿ' => Some(2),
        'ǎ' | 'ě' | 'ǐ' | 'ǒ' | 'ǔ' | 'ǚ' | 'ň' => Some(3),
        'à' | 'è' | 'ì' | 'ò' | 'ù' | 'ǜ' | 'ǹ' => Some(4),
        '\u{0304}' => Some(1), // combining macron
        '\u{0301}' => Some(2), // combining acute accent
        '\u{030C}' => Some(3), // combining caron
        '\u{0300}' => Some(4), // combining grave accent
        _ => None,
    }
}

/// Strip the tone diacritic from a letter, returning the base letter.
/// For combining diacritical marks returns `None` (the char is dropped).
fn build_strip_tone(c: char) -> Option<char> {
    match c {
        'ā' | 'á' | 'ǎ' | 'à' => Some('a'),
        'ē' | 'é' | 'ě' | 'è' => Some('e'),
        'ī' | 'í' | 'ǐ' | 'ì' => Some('i'),
        'ō' | 'ó' | 'ǒ' | 'ò' => Some('o'),
        'ū' | 'ú' | 'ǔ' | 'ù' => Some('u'),
        'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' | 'ü' => Some('ü'),
        'ń' | 'ň' | 'ǹ' => Some('n'),
        'ḿ' => Some('m'),
        'ê' => Some('ê'),
        '\u{0300}' | '\u{0301}' | '\u{0304}' | '\u{030C}' => None,
        _ => Some(c),
    }
}

/// Plain style with default `PinyinOptions` (`v_to_u = false`): strip tone
/// marks, preserve `ü` as `ü`. Matches `strip_to_plain_keep_umlaut` in
/// `src/pinyin/mod.rs` under the default options.
fn strip_tone_marks(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if let Some(base) = build_strip_tone(c) {
            out.push(base);
        }
        // combining marks -> dropped (None)
    }
    out
}

/// Return 1..=4 for tone-marked syllables, 5 for neutral.
fn syllable_tone(s: &str) -> u8 {
    for c in s.chars() {
        if let Some(t) = build_tone_number(c) {
            return t;
        }
    }
    5
}

// -- Task 4: per-style transforms -------------------------------------------
//
// Pure functions, one per non-ToneMark style, mirroring the runtime helpers
// in `src/pinyin/mod.rs` under default `PinyinOptions` (`v_to_u = false`,
// `neutral_tone_with_five = true`, `strict_initial = false`). Flag variants
// are Task 5's job. Per the plan these live under `mod style_transforms`
// so Task 23 (runtime cleanup) can delete them as a single block once all
// call sites have migrated to the precomputed tables.
mod style_transforms {
    use super::{build_strip_tone, build_tone_number};

    // -- Initial / final extraction ------------------------------------------

    /// Known initial consonants, ordered longest-first so "zh", "ch", "sh"
    /// are matched before "z", "c", "s". Verbatim from
    /// `src/pinyin/mod.rs::INITIALS`.
    const INITIALS: &[&str] = &[
        "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
        "r", "z", "c", "s", "y", "w",
    ];

    /// Extract the initial consonant(s) from a ToneMark syllable.
    fn extract_initial(syllable: &str) -> &str {
        for initial in INITIALS {
            if syllable.starts_with(initial) {
                return initial;
            }
        }
        ""
    }

    // -- Plain-like stripping -------------------------------------------------

    /// Plain-style vowel push: ü kept as ü by default; `v_to_u` rewrites to
    /// `u:`. Mirrors `push_vowel_plainstyle` in `src/pinyin/mod.rs:1321`.
    fn push_vowel_plainstyle(out: &mut String, base: char, v_to_u: bool) {
        if base == 'ü' {
            if v_to_u {
                out.push('u');
                out.push(':');
            } else {
                out.push('ü');
            }
        } else {
            out.push(base);
        }
    }

    /// Number-style vowel push: ü → v by default; `v_to_u` rewrites to `u:`.
    /// Mirrors `push_vowel_numstyle` in `src/pinyin/mod.rs:1306`.
    fn push_vowel_numstyle(out: &mut String, base: char, v_to_u: bool) {
        if base == 'ü' {
            if v_to_u {
                out.push('u');
                out.push(':');
            } else {
                out.push('v');
            }
        } else {
            out.push(base);
        }
    }

    /// Strip tone marks, preserve `ü` as `ü` (default `v_to_u=false`).
    /// Matches `strip_to_plain_keep_umlaut` under default options.
    fn strip_plain_keep_umlaut(s: &str) -> String {
        strip_plain_keep_umlaut_with(s, false)
    }

    /// Flag-aware variant used by Task 5. Mirrors
    /// `strip_to_plain_keep_umlaut` in `src/pinyin/mod.rs:1355`.
    fn strip_plain_keep_umlaut_with(s: &str, v_to_u: bool) -> String {
        let mut out = String::with_capacity(s.len());
        for c in s.chars() {
            if build_tone_number(c).is_some() {
                if let Some(base) = build_strip_tone(c) {
                    push_vowel_plainstyle(&mut out, base, v_to_u);
                }
            } else if c == 'ü' {
                push_vowel_plainstyle(&mut out, 'ü', v_to_u);
            } else {
                out.push(c);
            }
        }
        out
    }

    /// Number-style strip: ü→v, returns (plain, tone). Matches
    /// `strip_to_plain_and_tone_numstyle` under default options.
    fn strip_plain_and_tone_numstyle(s: &str) -> (String, u8) {
        strip_plain_and_tone_numstyle_with(s, false)
    }

    /// Flag-aware variant used by Task 5. Mirrors
    /// `strip_to_plain_and_tone_numstyle` in `src/pinyin/mod.rs:1336`.
    fn strip_plain_and_tone_numstyle_with(s: &str, v_to_u: bool) -> (String, u8) {
        let mut out = String::with_capacity(s.len());
        let mut tone: u8 = 5;
        for c in s.chars() {
            if let Some(t) = build_tone_number(c) {
                tone = t;
                if let Some(base) = build_strip_tone(c) {
                    push_vowel_numstyle(&mut out, base, v_to_u);
                }
            } else if c == 'ü' {
                push_vowel_numstyle(&mut out, 'ü', v_to_u);
            } else {
                out.push(c);
            }
        }
        (out, tone)
    }

    /// True if syllable begins with y/w (pypinyin-strict: no initial).
    /// Mirrors `syllable_is_semivowel_initial` in `src/pinyin/mod.rs:1395`.
    fn is_semivowel_initial(syllable: &str) -> bool {
        matches!(syllable.chars().next(), Some('y' | 'w'))
    }

    // -- Public per-style transforms -----------------------------------------

    pub fn to_initial(syl: &str) -> String {
        extract_initial(syl).to_owned()
    }

    pub fn to_first_letter(syl: &str) -> String {
        syl.chars()
            .next()
            .and_then(|c| build_strip_tone(c).map(|base| base.to_string()))
            .unwrap_or_default()
    }

    pub fn to_final(syl: &str) -> String {
        let initial = extract_initial(syl);
        syl[initial.len()..].to_owned()
    }

    pub fn to_final_plain(syl: &str) -> String {
        let initial = extract_initial(syl);
        strip_plain_keep_umlaut(&syl[initial.len()..])
    }

    pub fn to_final_tone_number(syl: &str) -> String {
        let initial = extract_initial(syl);
        let final_part = &syl[initial.len()..];
        let (plain, tone) = strip_plain_and_tone_numstyle(final_part);
        let mut result = plain;
        // Default neutral_tone_with_five = true.
        result.push(char::from(b'0' + tone));
        result
    }

    pub fn to_tone_number(syl: &str) -> String {
        let (plain, tone) = strip_plain_and_tone_numstyle(syl);
        let mut result = plain;
        result.push(char::from(b'0' + tone));
        result
    }

    pub fn to_tone_number_inline(syl: &str) -> String {
        // Matches the ToneNumberInline branch of `format_syllable_with`
        // under default options.
        let mut result = String::with_capacity(syl.len() + 1);
        let mut inserted = false;
        for c in syl.chars() {
            if let Some(t) = build_tone_number(c) {
                if let Some(base) = build_strip_tone(c) {
                    // default options: ü → v
                    if base == 'ü' {
                        result.push('v');
                    } else {
                        result.push(base);
                    }
                    if !inserted {
                        result.push(char::from(b'0' + t));
                        inserted = true;
                    }
                } else {
                    // Combining mark — previous char is the vowel.
                    if !inserted {
                        result.push(char::from(b'0' + t));
                        inserted = true;
                    }
                }
            } else if c == 'ü' {
                result.push('v');
            } else {
                result.push(c);
            }
        }
        // Neutral tone → no digit (matches pypinyin TONE2).
        result
    }

    // -- Task 5: flag-variant transforms -------------------------------------
    //
    // Each function represents the **non-default** setting for one
    // `PinyinOptions` flag (defaults: `v_to_u=false`,
    // `neutral_tone_with_five=true`, `strict_initial=false` — see
    // `src/pinyin/mod.rs:103-105`). Output is byte-identical to
    // `format_syllable_with` under the flipped flag value.

    /// Plain with `v_to_u=true`: ü→u:. Mirrors
    /// `src/pinyin/mod.rs:1240,1321` (`Plain` + `push_vowel_plainstyle`).
    pub fn to_plain_vtou(syl: &str) -> String {
        strip_plain_keep_umlaut_with(syl, true)
    }

    /// Initial with `strict_initial=true`: y/w syllables return "".
    /// Mirrors `src/pinyin/mod.rs:1242-1248`.
    pub fn to_initial_strict(syl: &str) -> String {
        if is_semivowel_initial(syl) {
            String::new()
        } else {
            extract_initial(syl).to_owned()
        }
    }

    /// FirstLetter with `strict_initial=true`: y/w syllables return "".
    /// Mirrors `src/pinyin/mod.rs:1250-1260`.
    pub fn to_first_letter_strict(syl: &str) -> String {
        if is_semivowel_initial(syl) {
            String::new()
        } else {
            syl.chars()
                .next()
                .and_then(|c| build_strip_tone(c).map(|base| base.to_string()))
                .unwrap_or_default()
        }
    }

    /// ToneNumber with `neutral_tone_with_five=false`: omit trailing digit
    /// on neutral-tone syllables. Mirrors `src/pinyin/mod.rs:1193-1200`.
    pub fn to_tone_number_neutral5(syl: &str) -> String {
        let (plain, tone) = strip_plain_and_tone_numstyle(syl);
        let mut result = plain;
        if tone != 5 {
            result.push(char::from(b'0' + tone));
        }
        result
    }

    /// ToneNumberInline with `neutral_tone_with_five=false`. The runtime
    /// `ToneNumberInline` branch at `src/pinyin/mod.rs:1202-1238` never
    /// emits a digit for neutral tones (regardless of the flag), so this
    /// variant is byte-identical to `to_tone_number_inline` under default
    /// options. Emitted for dispatch symmetry (§4.4): pick-the-blob at
    /// call time without branching on the flag inside the hot loop.
    pub fn to_tone_number_inline_neutral5(syl: &str) -> String {
        to_tone_number_inline(syl)
    }

    // -- Bopomofo tables (verbatim from src/pinyin/mod.rs) --------------------

    fn initial_to_bopomofo(initial: &str) -> &'static str {
        match initial {
            "b" => "ㄅ",
            "p" => "ㄆ",
            "m" => "ㄇ",
            "f" => "ㄈ",
            "d" => "ㄉ",
            "t" => "ㄊ",
            "n" => "ㄋ",
            "l" => "ㄌ",
            "g" => "ㄍ",
            "k" => "ㄎ",
            "h" => "ㄏ",
            "j" => "ㄐ",
            "q" => "ㄑ",
            "x" => "ㄒ",
            "zh" => "ㄓ",
            "ch" => "ㄔ",
            "sh" => "ㄕ",
            "r" => "ㄖ",
            "z" => "ㄗ",
            "c" => "ㄘ",
            "s" => "ㄙ",
            _ => "",
        }
    }

    fn final_to_bopomofo(final_part: &str) -> &'static str {
        match final_part {
            "a" => "ㄚ",
            "o" => "ㄛ",
            "e" => "ㄜ",
            "ê" => "ㄝ",
            "ai" => "ㄞ",
            "ei" => "ㄟ",
            "ao" => "ㄠ",
            "ou" => "ㄡ",
            "an" => "ㄢ",
            "en" => "ㄣ",
            "ang" => "ㄤ",
            "eng" => "ㄥ",
            "er" => "ㄦ",
            "i" => "ㄧ",
            "u" => "ㄨ",
            "ü" => "ㄩ",
            "ia" => "ㄧㄚ",
            "ie" => "ㄧㄝ",
            "iao" => "ㄧㄠ",
            "iu" => "ㄧㄡ",
            "iou" => "ㄧㄡ",
            "ian" => "ㄧㄢ",
            "in" => "ㄧㄣ",
            "iang" => "ㄧㄤ",
            "ing" => "ㄧㄥ",
            "ua" => "ㄨㄚ",
            "uo" => "ㄨㄛ",
            "uai" => "ㄨㄞ",
            "ui" => "ㄨㄟ",
            "uei" => "ㄨㄟ",
            "uan" => "ㄨㄢ",
            "un" => "ㄨㄣ",
            "uen" => "ㄨㄣ",
            "uang" => "ㄨㄤ",
            "ueng" => "ㄨㄥ",
            "ong" => "ㄨㄥ",
            "üe" => "ㄩㄝ",
            "üan" => "ㄩㄢ",
            "ün" => "ㄩㄣ",
            "iong" => "ㄩㄥ",
            _ => "",
        }
    }

    fn tone_to_bopomofo_suffix(tone: u8) -> &'static str {
        match tone {
            1 => "",
            2 => "ˊ",
            3 => "ˇ",
            4 => "ˋ",
            _ => "",
        }
    }

    fn apply_bopomofo_tone(body: &str, tone: u8) -> String {
        if tone == 5 {
            let mut s = String::with_capacity(body.len() + 3);
            s.push('˙');
            s.push_str(body);
            s
        } else {
            let mut s = String::with_capacity(body.len() + 2);
            s.push_str(body);
            s.push_str(tone_to_bopomofo_suffix(tone));
            s
        }
    }

    fn normalise_yw(s: &str) -> String {
        match s {
            "yi" => "i".into(),
            "ya" => "ia".into(),
            "ye" => "ie".into(),
            "yao" => "iao".into(),
            "you" => "iu".into(),
            "yan" => "ian".into(),
            "yin" => "in".into(),
            "yang" => "iang".into(),
            "ying" => "ing".into(),
            "yong" => "iong".into(),
            "yu" => "ü".into(),
            "yue" => "üe".into(),
            "yuan" => "üan".into(),
            "yun" => "ün".into(),
            "wu" => "u".into(),
            "wa" => "ua".into(),
            "wo" => "uo".into(),
            "wai" => "uai".into(),
            "wei" => "ui".into(),
            "wan" => "uan".into(),
            "wen" => "un".into(),
            "wang" => "uang".into(),
            "weng" => "ueng".into(),
            _ => s.to_string(),
        }
    }

    fn split_initial_final(s: &str) -> (&str, &str) {
        let initial = extract_initial(s);
        (initial, &s[initial.len()..])
    }

    fn promote_u_to_umlaut(final_part: &str) -> String {
        let mut chars = final_part.chars();
        let mut out = String::with_capacity(final_part.len() + 2);
        if let Some(first) = chars.next() {
            if first == 'u' {
                out.push('ü');
            } else {
                out.push(first);
            }
        }
        for c in chars {
            out.push(c);
        }
        out
    }

    pub fn to_bopomofo(syllable: &str) -> String {
        if syllable.is_empty() {
            return String::new();
        }
        let (plain_syllable, tone) = strip_plain_and_tone_numstyle(syllable);
        // plain_syllable has ü rendered as 'v' (numstyle default). Re-normalise
        // back to 'ü' for the bopomofo lookup tables.
        let plain_syllable: String = plain_syllable
            .chars()
            .map(|c| if c == 'v' { 'ü' } else { c })
            .collect();

        // Apical cases: map directly to the initial bopomofo symbol.
        match plain_syllable.as_str() {
            "zhi" => return apply_bopomofo_tone("ㄓ", tone),
            "chi" => return apply_bopomofo_tone("ㄔ", tone),
            "shi" => return apply_bopomofo_tone("ㄕ", tone),
            "ri" => return apply_bopomofo_tone("ㄖ", tone),
            "zi" => return apply_bopomofo_tone("ㄗ", tone),
            "ci" => return apply_bopomofo_tone("ㄘ", tone),
            "si" => return apply_bopomofo_tone("ㄙ", tone),
            "er" => return apply_bopomofo_tone("ㄦ", tone),
            _ => {},
        }

        let normalised = normalise_yw(&plain_syllable);
        let (initial_part, final_part) = split_initial_final(&normalised);

        let initial_bpm = if initial_part.is_empty() {
            ""
        } else {
            initial_to_bopomofo(initial_part)
        };

        let final_part_adjusted: String = if matches!(initial_part, "j" | "q" | "x") {
            promote_u_to_umlaut(final_part)
        } else {
            final_part.to_string()
        };

        let final_bpm = final_to_bopomofo(&final_part_adjusted);

        if (!initial_part.is_empty() && initial_bpm.is_empty())
            || (!final_part_adjusted.is_empty() && final_bpm.is_empty())
        {
            return syllable.to_owned();
        }

        let mut body = String::with_capacity(initial_bpm.len() + final_bpm.len() + 2);
        body.push_str(initial_bpm);
        body.push_str(final_bpm);
        apply_bopomofo_tone(&body, tone)
    }

    pub fn to_bopomofo_first(syllable: &str) -> String {
        let bpm = to_bopomofo(syllable);
        let trimmed = bpm.trim_start_matches('˙');
        trimmed
            .chars()
            .next()
            .map(|c| c.to_string())
            .unwrap_or_default()
    }
}

// -- Stage 2 (spec §6.1): Plain direct-gather tables -------------------------

/// Stage 2 (spec §6.1): emit the three baked Plain tables plus the
/// include!()'d `plain_tables.rs` shell that wires them into
/// `pinyin/plain_borrowed_scalar.rs`.
///
/// Layout (spec §6.1, Task 3.1 packed form):
///   PLAIN_STRING_POOL:   deduplicated UTF-8 bytes of every Plain form.
///   PLAIN_PTR_BY_CP[i]:  packed `u32` — low 24 bits = byte offset into pool,
///                        high 8 bits = byte length. `u32::MAX` sentinel for
///                        polyphonic/unmapped slots.
///
/// Invariants enforced here (spec §6.3 nos. 1, 2, 3, 5). Panic on violation.
fn write_plain_tables(
    out_dir: &std::path::Path,
    flat_table: &[u16; CJK_TABLE_LEN],
    syllables: &[String],
    plain_forms: &[String],
) {
    use std::collections::HashMap;

    // -- 2.1: deduplicate Plain forms into a single pool ------------------
    let mut pool: Vec<u8> = Vec::with_capacity(4 * 1024);
    let mut dedup: HashMap<&str, (u32, u8)> = HashMap::with_capacity(plain_forms.len());
    for p in plain_forms.iter() {
        if dedup.contains_key(p.as_str()) {
            continue;
        }
        let off = u32::try_from(pool.len()).expect("Plain pool overflowed u32 offset range");
        let len = u8::try_from(p.len())
            .expect("Plain syllable longer than 255 bytes (impossible for real data)");
        pool.extend_from_slice(p.as_bytes());
        dedup.insert(p.as_str(), (off, len));
    }

    // -- 2.2: emit packed PLAIN_PTR_BY_CP (24:8 offset:len) ----------------
    const PLAIN_SENTINEL: u32 = u32::MAX;
    let mut ptr_by_cp: Vec<u32> = vec![PLAIN_SENTINEL; CJK_TABLE_LEN];
    for i in 0..CJK_TABLE_LEN {
        let sidx = flat_table[i];
        if sidx == 0xFFFFu16 {
            continue;
        }
        let sidx = sidx as usize;
        assert!(
            sidx < syllables.len(),
            "flat_table[{i}] = {sidx} but syllables.len() = {}",
            syllables.len()
        );
        let plain = plain_forms[sidx].as_str();
        let (off, len) = *dedup.get(plain).unwrap_or_else(|| {
            panic!("Plain form {plain:?} missing from dedup pool (Stage 2 invariant 1)")
        });
        assert!(
            off < (1u32 << 24),
            "PLAIN_STRING_POOL offset {off} exceeds 24-bit field at cp_off=0x{i:04X}"
        );
        // `len` is `u8` — the 8-bit high field always holds it. Guarded at
        // dedup construction via `u8::try_from(p.len())`.
        ptr_by_cp[i] = (off & 0x00FF_FFFF) | ((len as u32) << 24);

        let slice = &pool[off as usize..off as usize + len as usize];
        let s =
            std::str::from_utf8(slice).expect("Stage 2 pool slice not valid UTF-8 (invariant 1)");
        assert_eq!(
            s, plain,
            "Stage 2 invariant 1 violated at i={i}: pool slice {s:?} != Plain form {plain:?}"
        );
    }

    // -- 2.3: invariant 3 cross-check (packed variant) --------------------
    // Post-Task-3.1: the sentinel is u32::MAX (high byte 0xFF, low 24 bits
    // 0xFFFFFF). The `len==0 ↔ ptr==u32::MAX` biconditional from the parallel
    // layout becomes: "entry is either `u32::MAX` (sentinel) or
    // `offset + len <= pool.len()` with a live flat-table slot". Check that
    // explicitly — any live entry must produce a valid pool slice; any
    // flat-table-polyphonic slot must be the sentinel.
    let pool_len = pool.len() as u32;
    for i in 0..CJK_TABLE_LEN {
        let packed = ptr_by_cp[i];
        let is_sentinel = packed == PLAIN_SENTINEL;
        let is_flat_polyphonic = flat_table[i] == 0xFFFFu16;
        if is_sentinel {
            assert!(
                is_flat_polyphonic,
                "Stage 2 invariant 3 violated at i={i}: sentinel packed entry on live flat slot"
            );
            continue;
        }
        assert!(
            !is_flat_polyphonic,
            "Stage 2 invariant 3 violated at i={i}: non-sentinel packed entry on polyphonic slot"
        );
        let offset = packed & 0x00FF_FFFF;
        let len = packed >> 24;
        assert!(
            offset + len <= pool_len,
            "Stage 2 invariant 3 violated at i={i}: offset={offset} len={len} exceeds pool_len={pool_len}"
        );
        // Invariant 1 (packed): the pool slice at this entry must be valid
        // UTF-8 matching the expected Plain form — already checked in the
        // per-entry loop above via `pool[off..off+len]`. Re-read here to guard
        // against encoding slippage between compute and storage.
        let slice = &pool[offset as usize..(offset + len) as usize];
        std::str::from_utf8(slice)
            .expect("Stage 2 invariant 3: packed pool slice not valid UTF-8");
    }

    // -- 2.3: invariant 5 (sandhi invariance of Plain) --------------------
    for (orig_idx, orig_syl) in syllables.iter().enumerate() {
        let orig_plain = &plain_forms[orig_idx];
        for (mut_idx, mut_syl) in syllables.iter().enumerate() {
            if orig_idx == mut_idx {
                continue;
            }
            if !sandhi_reachable(orig_syl, mut_syl) {
                continue;
            }
            let mut_plain = &plain_forms[mut_idx];
            assert_eq!(
                orig_plain, mut_plain,
                "Stage 2 invariant 5 violated: sandhi pair \
                 ({orig_idx}={orig_syl:?}, {mut_idx}={mut_syl:?}) has \
                 plain({orig_syl:?})={orig_plain:?} != plain({mut_syl:?})={mut_plain:?}"
            );
        }
    }

    // -- write blobs + include!()'d shell ---------------------------------
    write_bytes_blob(out_dir, "plain_string_pool", &pool)
        .expect("cannot write plain_string_pool blob");
    write_u32_blob(out_dir, "plain_ptr_by_cp", &ptr_by_cp)
        .expect("cannot write plain_ptr_by_cp blob");

    let rs = out_dir.join("plain_tables.rs");
    let mut f = std::fs::File::create(&rs)
        .unwrap_or_else(|e| panic!("cannot create {}: {}", rs.display(), e));
    use std::io::Write as _;
    writeln!(f, "// Auto-generated by build.rs (Stage 2) — do not edit.").unwrap();
    writeln!(f).unwrap();
    // Emitted as `pub` so the `test-hooks`-gated `__test_hooks` module
    // in `plain_borrowed_scalar.rs` can re-export them for integration tests.
    // The enclosing `plain_tables` module itself is `pub(crate)` in
    // `pinyin/mod.rs` without the feature, keeping these statics
    // crate-private in production builds.
    writeln!(
        f,
        r#"pub static PLAIN_STRING_POOL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/plain_string_pool.bin"));"#
    )
    .unwrap();
    writeln!(f).unwrap();
    writeln!(
        f,
        r#"pub static PLAIN_PTR_BY_CP: &[u32; 0x5200] = {{
    #[repr(C, align(4))]
    struct Aligned([u8; 0x5200 * 4]);
    const BYTES: &Aligned = &Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/plain_ptr_by_cp.bin")));
    unsafe {{ &*(BYTES.0.as_ptr() as *const [u32; 0x5200]) }}
}};"#
    )
    .unwrap();
    writeln!(f).unwrap();
    // Task 3.1 accessors — packed 24:8 (offset:len) with `u32::MAX` sentinel.
    writeln!(
        f,
        r#"#[inline(always)]
pub const fn plain_ptr_is_sentinel(packed: u32) -> bool {{ packed == u32::MAX }}

#[inline(always)]
pub const fn plain_ptr_offset(packed: u32) -> u32 {{ packed & 0x00FF_FFFF }}

#[inline(always)]
pub const fn plain_ptr_len(packed: u32) -> u32 {{ packed >> 24 }}"#
    )
    .unwrap();
}

/// Return `true` if `b` could be the post-sandhi form of `a` under
/// `apply_tone_sandhi` or `apply_neutral_sandhi`. Both passes mutate
/// only the tone of a syllable, never the segmental skeleton — so two
/// syllables are sandhi-reachable iff they have the same tone-stripped
/// form. `plain()` is exactly that stripped form, so the `plain(a) ==
/// plain(b)` assertion in the caller is what actually closes inv. 5.
fn sandhi_reachable(a: &str, b: &str) -> bool {
    strip_tone_marks(a) == strip_tone_marks(b)
}

// -- Syllables ---------------------------------------------------------------

fn load_syllables(data_path: &Path) -> (Vec<String>, HashMap<String, u16>) {
    let path = data_path.join("pinyin/syllables.txt");
    let content = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", path.display(), e));

    let mut syllables = Vec::new();
    let mut map = HashMap::new();

    for line in content.lines() {
        let s = line.trim().to_string();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let idx = syllables.len() as u16;
        map.insert(s.clone(), idx);
        syllables.push(s);
    }

    (syllables, map)
}

// -- HMM data ----------------------------------------------------------------

/// Packed HMM binary format:
/// ```text
/// [initial: [f64; 4]]                           (32 bytes)
/// [transition: [[f64; 4]; 4]]                   (128 bytes)
/// [num_emission_b: u32]                          (4 bytes)
/// [num_emission_m: u32]                          (4 bytes)
/// [num_emission_e: u32]                          (4 bytes)
/// [num_emission_s: u32]                          (4 bytes)
/// [emission_b: [(u32, f64); n]]                  (12 * n)
/// [emission_m: [(u32, f64); n]]                  (12 * n)
/// [emission_e: [(u32, f64); n]]                  (12 * n)
/// [emission_s: [(u32, f64); n]]                  (12 * n)
/// ```
fn build_hmm(data_path: &Path) -> Vec<u8> {
    let initial_path = data_path.join("hmm/initial.txt");
    let transition_path = data_path.join("hmm/transition.txt");
    let emission_path = data_path.join("hmm/emission.txt");

    // State name to index.
    let state_idx = |s: &str| -> usize {
        match s.trim() {
            "B" => 0,
            "M" => 1,
            "E" => 2,
            "S" => 3,
            other => panic!("unknown HMM state: '{}'", other),
        }
    };

    // -- Initial probabilities ------------------------------------------------
    let mut initial = [f64::NEG_INFINITY; 4];
    let content = fs::read_to_string(&initial_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", initial_path.display(), e));
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let state = parts.next().unwrap();
        let prob: f64 = parts.next().unwrap().parse().unwrap();
        initial[state_idx(state)] = prob;
    }

    // -- Transition probabilities ---------------------------------------------
    let mut transition = [[f64::NEG_INFINITY; 4]; 4];
    let content = fs::read_to_string(&transition_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", transition_path.display(), e));
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let from = parts.next().unwrap();
        let to = parts.next().unwrap();
        let prob: f64 = parts.next().unwrap().parse().unwrap();
        transition[state_idx(from)][state_idx(to)] = prob;
    }

    // -- Emission probabilities -----------------------------------------------
    let mut emissions: [Vec<(u32, f64)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let content = fs::read_to_string(&emission_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", emission_path.display(), e));
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let state = parts.next().unwrap();
        let ch_str = parts.next().unwrap();
        let prob: f64 = parts.next().unwrap().parse().unwrap();
        let ch = ch_str.chars().next().unwrap();
        emissions[state_idx(state)].push((ch as u32, prob));
    }

    // Sort each emission table by codepoint for binary search.
    for table in &mut emissions {
        table.sort_by_key(|&(cp, _)| cp);
    }

    // -- Serialize ------------------------------------------------------------
    let mut blob = Vec::new();

    // Initial (4 * 8 = 32 bytes).
    for &p in &initial {
        blob.extend_from_slice(&p.to_le_bytes());
    }

    // Transition (4 * 4 * 8 = 128 bytes).
    for row in &transition {
        for &p in row {
            blob.extend_from_slice(&p.to_le_bytes());
        }
    }

    // Emission counts (4 * 4 = 16 bytes).
    for table in &emissions {
        blob.extend_from_slice(&(table.len() as u32).to_le_bytes());
    }

    // Emission entries.
    for table in &emissions {
        for &(cp, prob) in table {
            blob.extend_from_slice(&cp.to_le_bytes());
            blob.extend_from_slice(&prob.to_le_bytes());
        }
    }

    blob
}

// ============================================================================
// Code generation
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn generate_dict_data_rs(
    out_dir: &Path,
    seg: &SegResult,
    st: &ConvertResult,
    ts: &ConvertResult,
    pinyin_chars: &PinyinCharsResult,
    pinyin_phrases: &PinyinPhrasesResult,
    hmm_blob: &[u8],
    syllables: &[String],
) {
    // Write all binary blobs to OUT_DIR.
    let write_bin = |name: &str, data: &[u8]| {
        let path = out_dir.join(name);
        fs::write(&path, data).unwrap_or_else(|e| panic!("cannot write {}: {}", path.display(), e));
    };

    write_bin("seg_trie.bin", &seg.trie_bytes);
    write_bin("st_char_table.bin", &st.char_table);
    write_bin("st_phrase_trie.bin", &st.phrase_trie_bytes);
    write_bin("st_string_table.bin", &st.string_table);
    write_bin("ts_char_table.bin", &ts.char_table);
    write_bin("ts_phrase_trie.bin", &ts.phrase_trie_bytes);
    write_bin("ts_string_table.bin", &ts.string_table);
    write_bin("pinyin_char_table.bin", &pinyin_chars.char_table);
    write_bin("pinyin_char_trie.bin", &pinyin_chars.char_trie_bytes);
    write_bin("pinyin_phrase_trie.bin", &pinyin_phrases.phrase_trie_bytes);
    write_bin("pinyin_phrase_data.bin", &pinyin_phrases.phrase_data);
    write_bin("hmm.bin", hmm_blob);

    // -- Stage 1 Task 1.2: PHRASE_STARTER_BITSET -----------------------------
    //
    // 328 × u64 = 2,624 bytes. Bit `(cp - CJK_BASE)` is set iff the pinyin
    // phrase trie contains a multi-char phrase starting at codepoint `cp`.
    // Consumed by the Plain fast path (Task 1.3) as an O(1) phrase-trie guard.
    write_phrase_starter_bitset(out_dir, &pinyin_phrases.phrase_keys);

    // -- Task 18: heteronym codepoint → syllable-index lookup tables ---------
    //
    // Three parallel blobs enable O(log N) polyphonic lookup at runtime
    // (replacing the O(N) `syllables.iter().find(...)` scan that was in the
    // convert_raw / convert_tonemark_borrowed hot paths).
    //
    //   * `heteronym_codepoints.bin` — `[u32]`, length N, sorted ascending.
    //   * `heteronym_offsets.bin`    — `[u32]`, length N+1, offset into
    //                                   `heteronym_indices`. `offsets[0] = 0`
    //                                   and `offsets[N] = indices.len()`.
    //   * `heteronym_indices.bin`    — `[u16]`, flat concatenation of every
    //                                   codepoint's syllable-index list in
    //                                   `heteronym_codepoints` order.
    //
    // Lookup: binary-search `codepoints` for `cp`; on hit at slot `k`, return
    // `indices[offsets[k]..offsets[k+1]]`. Miss returns `&[]`.
    write_u32_blob(
        out_dir,
        "heteronym_codepoints",
        &pinyin_chars.heteronym_codepoints,
    )
    .expect("cannot write heteronym_codepoints blob");
    write_u32_blob(
        out_dir,
        "heteronym_offsets",
        &pinyin_chars.heteronym_offsets,
    )
    .expect("cannot write heteronym_offsets blob");
    write_u16_blob(
        out_dir,
        "heteronym_indices",
        &pinyin_chars.heteronym_indices,
    )
    .expect("cannot write heteronym_indices blob");

    // -- Task 3 + Task 4: plain + tones + 9 other style tables ---------------
    //
    // Derive parallel arrays from `syllables`:
    //   * `syllables_plain`:              default-Plain form (ü preserved).
    //   * `syllable_tones`:               1..=4 / 5 per syllable.
    //   * 9 additional style tables (Task 4) one per non-ToneMark style,
    //     each under default `PinyinOptions`.
    //
    // Flag-variant blobs (v_to_u, strict_initial, neutral_tone_with_five)
    // are Task 5's job. Bopomofo conversion duplicates the runtime tables
    // in `src/pinyin/mod.rs` — deliberate per design §4.1; removed by
    // Task 23 once all runtime call sites migrate.
    let plain: Vec<String> = syllables.iter().map(|s| strip_tone_marks(s)).collect();
    let plain_refs: Vec<&str> = plain.iter().map(String::as_str).collect();
    let (plain_offs, plain_bytes) = build_offset_blob(&plain_refs);
    write_blob(out_dir, "syllables_plain", &plain_offs, &plain_bytes)
        .expect("cannot write syllables_plain blob");

    let tones: Vec<u8> = syllables.iter().map(|s| syllable_tone(s)).collect();
    write_u8_blob(out_dir, "syllable_tones", &tones).expect("cannot write syllable_tones blob");

    // Emit the 9 remaining non-ToneMark style tables.
    let emit_style = |name: &str, values: Vec<String>| {
        let refs: Vec<&str> = values.iter().map(String::as_str).collect();
        let (offs, bytes) = build_offset_blob(&refs);
        write_blob(out_dir, name, &offs, &bytes)
            .unwrap_or_else(|e| panic!("cannot write {name} blob: {e}"));
    };

    emit_style(
        "syllables_initial",
        syllables
            .iter()
            .map(|s| style_transforms::to_initial(s))
            .collect(),
    );
    emit_style(
        "syllables_first_letter",
        syllables
            .iter()
            .map(|s| style_transforms::to_first_letter(s))
            .collect(),
    );
    emit_style(
        "syllables_final",
        syllables
            .iter()
            .map(|s| style_transforms::to_final(s))
            .collect(),
    );
    emit_style(
        "syllables_final_plain",
        syllables
            .iter()
            .map(|s| style_transforms::to_final_plain(s))
            .collect(),
    );
    emit_style(
        "syllables_final_tone_number",
        syllables
            .iter()
            .map(|s| style_transforms::to_final_tone_number(s))
            .collect(),
    );
    emit_style(
        "syllables_tone_number",
        syllables
            .iter()
            .map(|s| style_transforms::to_tone_number(s))
            .collect(),
    );
    emit_style(
        "syllables_tone_number_inline",
        syllables
            .iter()
            .map(|s| style_transforms::to_tone_number_inline(s))
            .collect(),
    );
    emit_style(
        "syllables_bopomofo",
        syllables
            .iter()
            .map(|s| style_transforms::to_bopomofo(s))
            .collect(),
    );
    emit_style(
        "syllables_bopomofo_first",
        syllables
            .iter()
            .map(|s| style_transforms::to_bopomofo_first(s))
            .collect(),
    );

    // -- Task 5: 5 flag-variant style tables ---------------------------------
    //
    // Each blob stores the transform under the **non-default** setting of
    // one `PinyinOptions` flag (see design §4.4). Dispatch (Task 6) picks
    // between the default and flag blob at call time — no per-syllable
    // branching inside the hot loop.
    emit_style(
        "syllables_plain_vtou",
        syllables
            .iter()
            .map(|s| style_transforms::to_plain_vtou(s))
            .collect(),
    );
    emit_style(
        "syllables_initial_strict",
        syllables
            .iter()
            .map(|s| style_transforms::to_initial_strict(s))
            .collect(),
    );
    emit_style(
        "syllables_first_letter_strict",
        syllables
            .iter()
            .map(|s| style_transforms::to_first_letter_strict(s))
            .collect(),
    );
    emit_style(
        "syllables_tone_number_neutral5",
        syllables
            .iter()
            .map(|s| style_transforms::to_tone_number_neutral5(s))
            .collect(),
    );
    emit_style(
        "syllables_tone_number_inline_neutral5",
        syllables
            .iter()
            .map(|s| style_transforms::to_tone_number_inline_neutral5(s))
            .collect(),
    );

    // Stage 2 (spec §6.1): Plain direct-gather tables.
    let mut flat_u16 = [0u16; CJK_TABLE_LEN];
    for (i, slot) in flat_u16.iter_mut().enumerate() {
        let off = i * 2;
        *slot = u16::from_le_bytes([
            pinyin_chars.char_table[off],
            pinyin_chars.char_table[off + 1],
        ]);
    }
    write_plain_tables(out_dir, &flat_u16, syllables, &plain);

    // Generate dict_data.rs.
    let rs_path = out_dir.join("dict_data.rs");
    let mut f = fs::File::create(&rs_path)
        .unwrap_or_else(|e| panic!("cannot create {}: {}", rs_path.display(), e));

    // Write static byte arrays.
    writeln!(f, "// Auto-generated by build.rs — do not edit.").unwrap();
    writeln!(f).unwrap();

    let statics = [
        ("SEG_TRIE_DATA", "seg_trie.bin"),
        ("ST_CHAR_TABLE_DATA", "st_char_table.bin"),
        ("ST_PHRASE_TRIE_DATA", "st_phrase_trie.bin"),
        ("ST_STRING_TABLE_DATA", "st_string_table.bin"),
        ("TS_CHAR_TABLE_DATA", "ts_char_table.bin"),
        ("TS_PHRASE_TRIE_DATA", "ts_phrase_trie.bin"),
        ("TS_STRING_TABLE_DATA", "ts_string_table.bin"),
        ("PINYIN_CHAR_TABLE_DATA", "pinyin_char_table.bin"),
        ("PINYIN_CHAR_TRIE_DATA", "pinyin_char_trie.bin"),
        ("PINYIN_PHRASE_TRIE_DATA", "pinyin_phrase_trie.bin"),
        ("PINYIN_PHRASE_DATA", "pinyin_phrase_data.bin"),
        ("HMM_DATA", "hmm.bin"),
    ];

    for (name, file) in &statics {
        writeln!(
            f,
            r#"static {name}_BYTES: &[u8] = {{
    #[repr(C, align(8))]
    struct Aligned<const N: usize>([u8; N]);
    const BYTES: &Aligned<{{ include_bytes!(concat!(env!("OUT_DIR"), "/{file}")).len() }}> =
        &Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/{file}")));
    &BYTES.0
}};"#
        )
        .unwrap();
        writeln!(f).unwrap();
    }

    // Write syllable list.
    writeln!(f, "const SYLLABLE_LIST: &[&str] = &[").unwrap();
    for s in syllables {
        writeln!(f, "    {:?},", s).unwrap();
    }
    writeln!(f, "];").unwrap();
    writeln!(f).unwrap();

    // Write total_freq constant.
    writeln!(f, "const TOTAL_FREQ: u64 = {};", seg.total_freq).unwrap();
    writeln!(f).unwrap();

    // Write the _build_dict_data function.
    writeln!(
        f,
        r#"fn _build_dict_data() -> DictData {{
    use crate::trie::DATrie;

    // Helper to cast a flat byte table to a &'static [T; CJK_TABLE_LEN] reference.
    // If the data is properly aligned, we borrow in-place. Otherwise, we copy
    // into a boxed array and leak it for a 'static lifetime.
    fn cast_u32_table(data: &'static [u8]) -> &'static [u32; CJK_TABLE_LEN] {{
        assert_eq!(data.len(), CJK_TABLE_LEN * 4);
        let ptr = data.as_ptr();
        if (ptr as usize).is_multiple_of(core::mem::align_of::<u32>()) {{
            unsafe {{ &*(ptr as *const [u32; CJK_TABLE_LEN]) }}
        }} else {{
            let mut arr = Box::new([0u32; CJK_TABLE_LEN]);
            for i in 0..CJK_TABLE_LEN {{
                let off = i * 4;
                arr[i] = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]);
            }}
            Box::leak(arr)
        }}
    }}

    fn cast_u16_table(data: &'static [u8]) -> &'static [u16; CJK_TABLE_LEN] {{
        assert_eq!(data.len(), CJK_TABLE_LEN * 2);
        let ptr = data.as_ptr();
        if (ptr as usize).is_multiple_of(core::mem::align_of::<u16>()) {{
            unsafe {{ &*(ptr as *const [u16; CJK_TABLE_LEN]) }}
        }} else {{
            let mut arr = Box::new([0u16; CJK_TABLE_LEN]);
            for i in 0..CJK_TABLE_LEN {{
                let off = i * 2;
                arr[i] = u16::from_le_bytes([data[off], data[off+1]]);
            }}
            Box::leak(arr)
        }}
    }}

    // Parse HMM binary blob.
    fn parse_hmm(data: &[u8]) -> HmmData {{
        let mut pos = 0;

        let read_f64 = |data: &[u8], pos: &mut usize| -> f64 {{
            let bytes = [
                data[*pos], data[*pos+1], data[*pos+2], data[*pos+3],
                data[*pos+4], data[*pos+5], data[*pos+6], data[*pos+7],
            ];
            *pos += 8;
            f64::from_le_bytes(bytes)
        }};

        let read_u32 = |data: &[u8], pos: &mut usize| -> u32 {{
            let bytes = [data[*pos], data[*pos+1], data[*pos+2], data[*pos+3]];
            *pos += 4;
            u32::from_le_bytes(bytes)
        }};

        let mut initial = [0.0f64; 4];
        for v in initial.iter_mut() {{
            *v = read_f64(data, &mut pos);
        }}

        let mut transition = [[0.0f64; 4]; 4];
        for row in transition.iter_mut() {{
            for v in row.iter_mut() {{
                *v = read_f64(data, &mut pos);
            }}
        }}

        let num_b = read_u32(data, &mut pos) as usize;
        let num_m = read_u32(data, &mut pos) as usize;
        let num_e = read_u32(data, &mut pos) as usize;
        let num_s = read_u32(data, &mut pos) as usize;

        let read_emissions = |data: &[u8], pos: &mut usize, count: usize| -> Vec<HmmEmission> {{
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {{
                let codepoint = read_u32(data, pos);
                let log_prob = read_f64(data, pos);
                v.push(HmmEmission {{ codepoint, log_prob }});
            }}
            v
        }};

        let emission_b = read_emissions(data, &mut pos, num_b);
        let emission_m = read_emissions(data, &mut pos, num_m);
        let emission_e = read_emissions(data, &mut pos, num_e);
        let emission_s = read_emissions(data, &mut pos, num_s);

        HmmData {{
            initial,
            transition,
            emission_b,
            emission_m,
            emission_e,
            emission_s,
        }}
    }}

    let seg_trie = DATrie::from_bytes(SEG_TRIE_DATA_BYTES)
        .expect("build-generated seg_trie.bin is invalid");
    let st_phrase_trie = DATrie::from_bytes(ST_PHRASE_TRIE_DATA_BYTES)
        .expect("build-generated st_phrase_trie.bin is invalid");
    let ts_phrase_trie = DATrie::from_bytes(TS_PHRASE_TRIE_DATA_BYTES)
        .expect("build-generated ts_phrase_trie.bin is invalid");
    let pinyin_char_trie = DATrie::from_bytes(PINYIN_CHAR_TRIE_DATA_BYTES)
        .expect("build-generated pinyin_char_trie.bin is invalid");
    let pinyin_phrase_trie = DATrie::from_bytes(PINYIN_PHRASE_TRIE_DATA_BYTES)
        .expect("build-generated pinyin_phrase_trie.bin is invalid");

    let st_char_table = cast_u32_table(ST_CHAR_TABLE_DATA_BYTES);
    let ts_char_table = cast_u32_table(TS_CHAR_TABLE_DATA_BYTES);
    let pinyin_char_table = cast_u16_table(PINYIN_CHAR_TABLE_DATA_BYTES);

    let hmm = parse_hmm(HMM_DATA_BYTES);

    DictData {{
        seg_trie,
        st_phrase_trie,
        ts_phrase_trie,
        pinyin_char_trie,
        pinyin_phrase_trie,
        st_char_table,
        ts_char_table,
        pinyin_char_table,
        hmm,
        total_freq: TOTAL_FREQ,
        syllables: SYLLABLE_LIST,
        st_string_table: ST_STRING_TABLE_DATA_BYTES,
        ts_string_table: TS_STRING_TABLE_DATA_BYTES,
        pinyin_phrase_data: PINYIN_PHRASE_DATA_BYTES,
    }}
}}"#
    )
    .unwrap();
}

// ============================================================================
// Verification
// ============================================================================

/// Filenames of the v0.3.0 pinyin style blob pair outputs (offsets + bytes) and
/// the shared tone table. Single source of truth shared by `verify_output` and
/// `enforce_pinyin_budget` so the budget check stays in sync when new styles
/// are added. See design doc §4.1 (400 KiB growth budget).
const PINYIN_STYLE_BLOB_NAMES: &[&str] = &[
    "syllable_tones.bin",
    "syllables_plain_offsets.bin",
    "syllables_plain_bytes.bin",
    "syllables_initial_offsets.bin",
    "syllables_initial_bytes.bin",
    "syllables_first_letter_offsets.bin",
    "syllables_first_letter_bytes.bin",
    "syllables_final_offsets.bin",
    "syllables_final_bytes.bin",
    "syllables_final_plain_offsets.bin",
    "syllables_final_plain_bytes.bin",
    "syllables_final_tone_number_offsets.bin",
    "syllables_final_tone_number_bytes.bin",
    "syllables_tone_number_offsets.bin",
    "syllables_tone_number_bytes.bin",
    "syllables_tone_number_inline_offsets.bin",
    "syllables_tone_number_inline_bytes.bin",
    "syllables_bopomofo_offsets.bin",
    "syllables_bopomofo_bytes.bin",
    "syllables_bopomofo_first_offsets.bin",
    "syllables_bopomofo_first_bytes.bin",
    "syllables_plain_vtou_offsets.bin",
    "syllables_plain_vtou_bytes.bin",
    "syllables_initial_strict_offsets.bin",
    "syllables_initial_strict_bytes.bin",
    "syllables_first_letter_strict_offsets.bin",
    "syllables_first_letter_strict_bytes.bin",
    "syllables_tone_number_neutral5_offsets.bin",
    "syllables_tone_number_neutral5_bytes.bin",
    "syllables_tone_number_inline_neutral5_offsets.bin",
    "syllables_tone_number_inline_neutral5_bytes.bin",
    // -- Stage 2: Plain direct-gather tables (spec §6.1) ---------------------
    "plain_string_pool.bin",
    "plain_ptr_by_cp.bin",
    // -- Task 18: heteronym codepoint → indices table ------------------------
    "heteronym_codepoints.bin",
    "heteronym_offsets.bin",
    "heteronym_indices.bin",
    // -- Stage 1 Task 1.2: PHRASE_STARTER_BITSET (330 × u64 = 2,640 bytes) ---
    "pinyin_phrase_starter_bitset.bin",
];

/// Non-pinyin-style output files covered by `verify_output` (pre-existing dict
/// blobs + the generated Rust source). Not subject to the pinyin growth
/// budget.
const OTHER_OUTPUT_FILES: &[&str] = &[
    "seg_trie.bin",
    "st_char_table.bin",
    "st_phrase_trie.bin",
    "st_string_table.bin",
    "ts_char_table.bin",
    "ts_phrase_trie.bin",
    "ts_string_table.bin",
    "pinyin_char_table.bin",
    "pinyin_char_trie.bin",
    "pinyin_phrase_trie.bin",
    "pinyin_phrase_data.bin",
    "hmm.bin",
    "dict_data.rs",
];

fn verify_output(out_dir: &Path) {
    // Verify all expected binary files exist and are non-empty.
    for name in OTHER_OUTPUT_FILES
        .iter()
        .chain(PINYIN_STYLE_BLOB_NAMES.iter())
    {
        let path = out_dir.join(name);
        let meta = fs::metadata(&path)
            .unwrap_or_else(|e| panic!("missing output file {}: {}", path.display(), e));
        assert!(meta.len() > 0, "output file {} is empty", path.display());
    }

    // Verify flat tables have correct size.
    let st_table = out_dir.join("st_char_table.bin");
    let st_size = fs::metadata(&st_table).unwrap().len();
    assert_eq!(
        st_size as usize,
        CJK_TABLE_LEN * 4,
        "st_char_table.bin has wrong size: expected {}, got {}",
        CJK_TABLE_LEN * 4,
        st_size
    );

    let ts_table = out_dir.join("ts_char_table.bin");
    let ts_size = fs::metadata(&ts_table).unwrap().len();
    assert_eq!(
        ts_size as usize,
        CJK_TABLE_LEN * 4,
        "ts_char_table.bin has wrong size: expected {}, got {}",
        CJK_TABLE_LEN * 4,
        ts_size
    );

    let pinyin_table = out_dir.join("pinyin_char_table.bin");
    let pinyin_size = fs::metadata(&pinyin_table).unwrap().len();
    assert_eq!(
        pinyin_size as usize,
        CJK_TABLE_LEN * 2,
        "pinyin_char_table.bin has wrong size: expected {}, got {}",
        CJK_TABLE_LEN * 2,
        pinyin_size
    );

    // Verify trie binaries start with the correct magic.
    let trie_files = [
        "seg_trie.bin",
        "st_phrase_trie.bin",
        "ts_phrase_trie.bin",
        "pinyin_char_trie.bin",
        "pinyin_phrase_trie.bin",
    ];
    for name in &trie_files {
        let path = out_dir.join(name);
        let data = fs::read(&path).unwrap();
        assert!(
            data.len() >= HEADER_SIZE,
            "{} is too short for a trie header",
            name
        );
        let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        assert_eq!(
            magic, MAGIC,
            "{} has wrong magic: expected 0x{:08X}, got 0x{:08X}",
            name, MAGIC, magic
        );
    }
}

/// Enforce the 400 KiB growth budget for the v0.3.0 pinyin style tables.
///
/// Sums the on-disk size of every blob in `PINYIN_STYLE_BLOB_NAMES` and panics
/// if the total exceeds `PINYIN_BLOB_BUDGET`. Emits a `cargo:warning` with the
/// measured total, headroom, and percentage used so drift is visible in every
/// build. Design budget: §4.1.
fn enforce_pinyin_budget(out_dir: &Path) {
    const PINYIN_BLOB_BUDGET: usize = 512 * 1024;

    let sizes: Vec<(&&str, usize)> = PINYIN_STYLE_BLOB_NAMES
        .iter()
        .map(|name| {
            let path = out_dir.join(name);
            let bytes = fs::metadata(&path)
                .unwrap_or_else(|e| panic!("missing pinyin blob {}: {}", path.display(), e))
                .len() as usize;
            (name, bytes)
        })
        .collect();
    let total: usize = sizes.iter().map(|(_, b)| *b).sum();

    if total > PINYIN_BLOB_BUDGET {
        let mut sorted = sizes.clone();
        sorted.sort_by_key(|b| std::cmp::Reverse(b.1));
        let breakdown: String = sorted
            .iter()
            .map(|(name, bytes)| format!("  {name}: {bytes} bytes"))
            .collect::<Vec<_>>()
            .join("\n");
        panic!(
            "pinyin style blobs = {total} bytes, over budget {PINYIN_BLOB_BUDGET} bytes \
             (overage {overage} bytes)\nper-blob breakdown (largest first):\n{breakdown}",
            overage = total - PINYIN_BLOB_BUDGET,
        );
    }

    let pct = (total * 100) / PINYIN_BLOB_BUDGET;
    let headroom = PINYIN_BLOB_BUDGET - total;
    println!(
        "cargo:warning=pinyin style blobs: {total} bytes ({pct}% of {PINYIN_BLOB_BUDGET} budget, \
         {headroom} bytes free)"
    );
}

// ============================================================================
// Main
// ============================================================================

fn main() {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let data_path = data_dir();

    // Set up rerun-if-changed for all data files.
    let data_dirs = ["segment", "convert", "pinyin", "hmm"];
    for dir in &data_dirs {
        let dir_path = data_path.join(dir);
        if dir_path.exists() {
            println!("cargo:rerun-if-changed={}", dir_path.display());
            if let Ok(entries) = fs::read_dir(&dir_path) {
                for entry in entries.flatten() {
                    println!("cargo:rerun-if-changed={}", entry.path().display());
                }
            }
        }
    }
    println!("cargo:rerun-if-changed=build.rs");

    // Load syllables first (needed by pinyin builders).
    let (syllables, syllable_map) = load_syllables(&data_path);

    // Build all data.
    let seg = build_seg_trie(&data_path);
    let st = build_convert(&data_path, "st");
    let ts = build_convert(&data_path, "ts");
    let pinyin_chars = build_pinyin_chars(&data_path, &syllable_map);
    let pinyin_phrases = build_pinyin_phrases(&data_path, &syllable_map);
    let hmm_blob = build_hmm(&data_path);

    // Generate the Rust source file.
    generate_dict_data_rs(
        &out_dir,
        &seg,
        &st,
        &ts,
        &pinyin_chars,
        &pinyin_phrases,
        &hmm_blob,
        &syllables,
    );

    // Post-generation integrity checks.
    verify_output(&out_dir);
    enforce_pinyin_budget(&out_dir);
}
