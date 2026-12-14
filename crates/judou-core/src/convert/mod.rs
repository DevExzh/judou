// crates/judou-core/src/convert/mod.rs

pub mod chain;
mod encode;
mod kernel;
mod phrase_filter;

use encode::SLOW_PHRASE;
#[cfg(test)]
use encode::{SLOW_PLAIN, pack_char};
use kernel::{BLOCK_CHARS, KernelFn};
use phrase_filter::PhraseFilter;

/// Consecutive fast characters before the scalar loop hands over to the
/// SIMD kernel. Short runs (mixed text, or dense phrase characters in S->T)
/// stay scalar, where the kernel's setup and gather latency do not pay off.
const SIMD_STREAK: usize = 6;

use std::sync::OnceLock;

use crate::dict::DictData;
use crate::trie::DATrie;

/// Sentinel: character has no conversion (identity mapping).
#[cfg(test)]
const IDENTITY: u32 = 0;
/// Bit flag: character is phrase-dependent, needs trie slow path.
/// Lower 21 bits encode the fallback codepoint (the character-level mapping
/// to use when no phrase matches). 0 in the lower bits = identity fallback.
#[cfg(test)]
const PHRASE_FLAG: u32 = 0x8000_0000;
/// First codepoint in the CJK Unified Ideographs block.
const CJK_BASE: u32 = 0x4E00;
/// Number of entries in the flat tables (U+4E00..U+9FFF).
const TABLE_LEN: usize = 0x5200;

/// Check whether a flat-table value is phrase-dependent.
#[cfg(test)]
#[inline]
fn is_phrase_dependent(mapped: u32) -> bool {
    (mapped & PHRASE_FLAG) != 0
}

/// Extract the fallback codepoint from a phrase-dependent value.
/// Returns 0 for identity (no character-level mapping).
#[cfg(test)]
#[inline]
fn phrase_fallback_cp(mapped: u32) -> u32 {
    mapped & 0x001F_FFFF
}

/// Direction of Traditional/Simplified conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertDirection {
    ToSimplified,
    ToTraditional,
}

// ---------------------------------------------------------------------------
// Pre-encoded flat table
// ---------------------------------------------------------------------------

/// The flat character table with every output pre-encoded as UTF-8.
///
/// Entry `i` describes the input character `U+4E00 + i`:
/// * fast entry (bit 7 set): the UTF-8 bytes of the 3- or 4-byte output
///   character (the input character itself for identity entries), packed
///   little-endian and zero-padded. The low byte is a lead byte `0xE0..=0xF4`,
///   hence bit 7. Byte 3 is a continuation byte (top bit set) exactly for
///   4-byte outputs, so the length is `3 + (packed >> 31)`.
/// * slow entry (bit 7 clear): `kind | k << 8`, where `kind` is
///   [`SLOW_PHRASE`] (phrase-dependent: try the phrase trie first) or
///   [`SLOW_PLAIN`](encode::SLOW_PLAIN) (a 1- or 2-byte mapping target, never in the shipped
///   data), and `slow_out[k]` is the packed output to emit when no phrase
///   applies (0 meaning "the input character itself").
///
/// This lets the hot loop emit any fast character with one table load and
/// one fixed-width 4-byte store, without a branch on identity/mapped. The
/// slow outputs live in a small dense side table rather than a second
/// sparse 0x5200-entry table.
struct EncodedTable {
    entries: Box<[u32; TABLE_LEN]>,
    slow_out: Box<[u32]>,
}

/// Whether a packed entry is a fast (3/4-byte output) entry.
#[inline(always)]
fn is_fast(packed: u32) -> bool {
    packed & 0x80 != 0
}

impl EncodedTable {
    fn build(raw: &[u32; TABLE_LEN]) -> Self {
        let (entries, slow_out) = encode::encode_table(raw);
        Self {
            entries: entries
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!("table has TABLE_LEN entries")),
            slow_out: slow_out.into_boxed_slice(),
        }
    }
}

/// UTF-8 length of a packed entry, derived from its lead byte (the low byte).
///
/// Nibble `k` of the constant is the sequence length for a lead byte whose
/// high nibble is `k` (0x0-0x7: 1, 0xC-0xD: 2, 0xE: 3, 0xF: 4; continuation
/// nibbles 0x8-0xB never occur as a lead byte).
#[inline(always)]
fn packed_len(packed: u32) -> usize {
    const LEN_BY_HIGH_NIBBLE: u64 = 0x4322_0000_1111_1111;
    ((LEN_BY_HIGH_NIBBLE >> (((packed as u8) >> 4) * 4)) & 0xF) as usize
}

/// Process-wide cache of encoded tables for `'static` flat tables (the
/// global dictionary's T->S and S->T tables), keyed by table address. A
/// `'static` table can never be freed, so its address is a stable key.
static ENCODED_CACHE: [OnceLock<(usize, EncodedTable)>; 4] = [const { OnceLock::new() }; 4];

/// An encoded table: shared for the process (baked at build time, or built
/// once and cached), or owned by caller-supplied tables.
enum Encoded {
    Shared {
        entries: &'static [u32; TABLE_LEN],
        slow_out: &'static [u32],
    },
    Owned(EncodedTable),
}

impl Encoded {
    /// Encoded table for a `'static` flat table, built once per process.
    fn for_static(raw: &'static [u32; TABLE_LEN]) -> Self {
        let key = raw.as_ptr() as usize;
        for slot in &ENCODED_CACHE {
            let (k, table) = slot.get_or_init(|| (key, EncodedTable::build(raw)));
            if *k == key {
                return Encoded::Shared {
                    entries: &table.entries,
                    slow_out: &table.slow_out,
                };
            }
        }
        Encoded::Owned(EncodedTable::build(raw))
    }

    #[inline]
    fn entries(&self) -> &[u32; TABLE_LEN] {
        match self {
            Encoded::Shared { entries, .. } => entries,
            Encoded::Owned(t) => &t.entries,
        }
    }

    #[inline]
    fn slow_out(&self) -> &[u32] {
        match self {
            Encoded::Shared { slow_out, .. } => slow_out,
            Encoded::Owned(t) => &t.slow_out,
        }
    }
}

/// What the global dictionary's conversion needs beyond the dictionary
/// itself, resolved once per process and direction: the encoded table (baked
/// by `build.rs` under the `convert-accel` feature, else built here) and the
/// validated phrase-walk filter (baked, `convert-accel` only).
struct GlobalDirection {
    entries: &'static [u32; TABLE_LEN],
    slow_out: &'static [u32],
    filter: Option<PhraseFilter<'static>>,
}

/// Index 0: T->S, index 1: S->T.
static GLOBAL_DIRECTIONS: [OnceLock<GlobalDirection>; 2] = [const { OnceLock::new() }; 2];

impl GlobalDirection {
    /// `dict` must be the global dictionary.
    fn get(dict: &'static DictData, direction: ConvertDirection) -> &'static Self {
        let to_traditional = direction == ConvertDirection::ToTraditional;
        let (slot, raw) = if to_traditional {
            (&GLOBAL_DIRECTIONS[1], dict.st_char_table)
        } else {
            (&GLOBAL_DIRECTIONS[0], dict.ts_char_table)
        };
        slot.get_or_init(|| {
            let baked = dict.baked_convert(to_traditional);
            let filter = baked.and_then(|b| PhraseFilter::new(b.phrase_filter));
            let (entries, slow_out) = baked
                .and_then(|b| baked_encoded(b.entries, b.slow_out))
                .unwrap_or_else(|| match Encoded::for_static(raw) {
                    Encoded::Shared { entries, slow_out } => (entries, slow_out),
                    // Only if the address cache is full: keep this one table
                    // for the process lifetime, like the cache would.
                    Encoded::Owned(t) => {
                        let t: &'static EncodedTable = Box::leak(Box::new(t));
                        (&*t.entries, &*t.slow_out)
                    },
                });
            GlobalDirection {
                entries,
                slow_out,
                filter,
            }
        })
    }
}

/// View baked little-endian `u32` blobs as tables, without copying.
///
/// `None` (the caller then builds the table at runtime) on big-endian
/// targets, or if a blob is misaligned or has the wrong size.
///
/// The table stays in the binary's read-only data: this costs about 3% of
/// steady-state T->S throughput (more TLB misses than a heap copy), accepted
/// for a first conversion with no construction work.
fn baked_encoded(
    entries: &'static [u8],
    slow_out: &'static [u8],
) -> Option<(&'static [u32; TABLE_LEN], &'static [u32])> {
    fn as_u32s(bytes: &'static [u8]) -> Option<&'static [u32]> {
        if cfg!(target_endian = "big")
            || !bytes.len().is_multiple_of(4)
            || bytes.as_ptr().align_offset(core::mem::align_of::<u32>()) != 0
        {
            return None;
        }
        // SAFETY: the pointer is aligned for u32 (checked above), the length
        // is a whole number of u32s, every bit pattern is a valid u32, and
        // the bytes are 'static and never mutated. On a little-endian target
        // each value reads back as the little-endian value build.rs stored.
        Some(unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<u32>(), bytes.len() / 4) })
    }
    let entries: &'static [u32; TABLE_LEN] = as_u32s(entries)?.try_into().ok()?;
    Some((entries, as_u32s(slow_out)?))
}

// ---------------------------------------------------------------------------
// Conversion core shared by `Converter` and `chain::ConvertStep`
// ---------------------------------------------------------------------------

/// All tables for one conversion direction.
struct Tables<'a> {
    /// The raw table; the hot loop reads only `encoded` (kept for tests).
    #[cfg_attr(not(test), allow(dead_code))]
    flat_table: &'a [u32; TABLE_LEN],
    encoded: Encoded,
    phrase_trie: &'a DATrie<'static>,
    string_table: &'a [u8],
    /// SIMD kernel for long runs of fast 3-byte characters, if supported.
    simd: Option<KernelFn>,
    /// Exact pre-filter that skips trie walks no phrase key can satisfy.
    /// Only available for the baked tries of the global dictionary.
    filter: Option<PhraseFilter<'static>>,
}

impl<'a> Tables<'a> {
    /// Tables backed by the global (or any `'static`) dictionary: the encoded
    /// table comes from the process-wide cache.
    fn for_static(
        flat_table: &'static [u32; TABLE_LEN],
        phrase_trie: &'a DATrie<'static>,
        string_table: &'a [u8],
    ) -> Self {
        Self {
            flat_table,
            encoded: Encoded::for_static(flat_table),
            phrase_trie,
            string_table,
            simd: kernel::select(),
            filter: None,
        }
    }

    /// Tables over caller-provided data: the encoded table is built here.
    fn new(
        flat_table: &'a [u32; TABLE_LEN],
        phrase_trie: &'a DATrie<'static>,
        string_table: &'a [u8],
    ) -> Self {
        Self {
            flat_table,
            encoded: Encoded::Owned(EncodedTable::build(flat_table)),
            phrase_trie,
            string_table,
            simd: kernel::select(),
            filter: None,
        }
    }

    fn for_direction(dict: &'a DictData, direction: ConvertDirection) -> Self {
        let (flat_table, phrase_trie, string_table) = match direction {
            ConvertDirection::ToSimplified => (
                dict.ts_char_table,
                &dict.ts_phrase_trie,
                dict.ts_string_table,
            ),
            ConvertDirection::ToTraditional => (
                dict.st_char_table,
                &dict.st_phrase_trie,
                dict.st_string_table,
            ),
        };
        let Some(global) = dict.as_global() else {
            return Self::for_static(flat_table, phrase_trie, string_table);
        };
        // The baked tables and filter describe exactly the global dictionary;
        // resolved once per process, so this path does no construction work.
        let g = GlobalDirection::get(global, direction);
        Self {
            flat_table,
            encoded: Encoded::Shared {
                entries: g.entries,
                slow_out: g.slow_out,
            },
            phrase_trie,
            string_table,
            simd: kernel::select(),
            filter: g.filter,
        }
    }

    /// Convert `input`, appending to `output`.
    ///
    /// With `PHRASES = true` this is the full conversion: a phrase-dependent
    /// character starts a longest-prefix match in the phrase trie. With
    /// `PHRASES = false` phrase-dependent characters are copied unchanged
    /// and the return value tells whether none were seen.
    fn convert_into<const PHRASES: bool>(&self, input: &str, output: &mut String) -> bool {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let enc = self.encoded.entries();
        let mut all_resolved = true;

        // SAFETY: `output` stays valid UTF-8 at every point where it is
        // observable (including on unwind). Invariant: `pos` is always a
        // char boundary of `input`. It starts at 0 and only advances by
        // (a) the length of an ASCII run, (b) the UTF-8 length of the
        // character at `pos`, derived from its lead byte (valid because `pos`
        // is a boundary), (c) whole 3-byte characters (scalar loop and SIMD
        // kernels, which check every lead byte), or (d) a phrase match
        // length, which `match_phrase` only accepts when it ends on a char
        // boundary (a caller-supplied trie may hold keys that end mid-char).
        // Given the invariant, we only ever append whole characters: bytes
        // copied from `input` between boundaries, packed characters (table
        // entries built with `char::encode_utf8`, or the input's own 3
        // bytes) advanced by exactly their UTF-8 length, and replacements
        // from the string table, which `read_string_table` validates with
        // `str::from_utf8`. Bytes written past `len()` into spare capacity
        // (the padding of a 4-byte store, SIMD scratch) are not part of the
        // string.
        let out = unsafe { output.as_mut_vec() };
        // Tight upper bound for typical text; growth beyond this (4-byte
        // outputs, longer phrase replacements) is handled below.
        out.reserve(len + 4);

        let mut pos = 0usize;
        while pos < len {
            debug_assert!(input.is_char_boundary(pos));
            let b0 = bytes[pos];
            if b0 < 0x80 {
                let n = ascii_run(&bytes[pos..]);
                out.extend_from_slice(&bytes[pos..pos + n]);
                pos += n;
                continue;
            }
            if b0 & 0xF0 != 0xE0 {
                // 2- or 4-byte character: never inside the table range, so
                // copied unchanged.
                let n = if b0 >= 0xF0 { 4 } else { 2 };
                out.extend_from_slice(&bytes[pos..pos + n]);
                pos += n;
                continue;
            }

            // Run of 3-byte characters (CJK ideographs, CJK punctuation, kana,
            // fullwidth forms, ...). Ideographs go through the table, every
            // other 3-byte character is copied unchanged.
            let mut olen = out.len();
            'run: loop {
                debug_assert!(input.is_char_boundary(pos));
                // Room for `limit` more 3-byte characters, in input and output
                // (each writes at most 4 bytes): no per-character checks.
                let mut spare = out.capacity() - olen;
                if spare < 4 * BLOCK_CHARS {
                    // SAFETY: `olen` bytes are initialised whole characters.
                    unsafe { out.set_len(olen) };
                    out.reserve((len - pos) + 4 * BLOCK_CHARS);
                    spare = out.capacity() - olen;
                }
                let mut limit = ((len - pos) / 3).min(spare / 4);
                let mut streak = 0usize;
                let mut hot = false;
                // Invariant: pos + 3 * limit <= len, olen + 4 * limit <= capacity.
                while limit > 0 {
                    // SAFETY: `limit >= 1`, so `pos + 3 <= len`.
                    let [b0, b1, b2] = unsafe { *bytes.as_ptr().add(pos).cast::<[u8; 3]>() };
                    if b0 & 0xF0 != 0xE0 {
                        break 'run;
                    }
                    let cp =
                        ((b0 as u32 & 0x0F) << 12) | ((b1 as u32 & 0x3F) << 6) | (b2 as u32 & 0x3F);
                    let idx = cp.wrapping_sub(CJK_BASE) as usize;
                    let identity = u32::from_le_bytes([b0, b1, b2, 0]);
                    let packed = if idx < TABLE_LEN { enc[idx] } else { identity };
                    if is_fast(packed) {
                        // SAFETY: `olen + 4 <= capacity` by the invariant.
                        unsafe {
                            out.as_mut_ptr()
                                .add(olen)
                                .cast::<[u8; 4]>()
                                .write_unaligned(packed.to_le_bytes());
                        }
                        olen += 3 + (packed >> 31) as usize;
                        pos += 3;
                        limit -= 1;
                        streak += 1;
                        // Cheap probe before the kernel: the last and a middle
                        // character of the next block must be 3-byte too.
                        if streak >= SIMD_STREAK
                            && limit >= BLOCK_CHARS
                            && bytes[pos + 3 * (BLOCK_CHARS - 1)] & 0xF0 == 0xE0
                            && bytes[pos + 3 * (BLOCK_CHARS / 2)] & 0xF0 == 0xE0
                            && let Some(simd) = self.simd
                        {
                            // SAFETY: the invariant gives exactly the kernel's
                            // input and output room contract.
                            let (consumed, written) = unsafe {
                                simd(&bytes[pos..], out.as_mut_ptr().add(olen), limit, enc)
                            };
                            pos += consumed;
                            olen += written;
                            limit -= consumed / 3;
                            streak = 0;
                            hot = consumed > 0;
                        }
                        continue;
                    }

                    // Slow entry: a phrase-dependent ideograph, or a mapping to
                    // a 1- or 2-byte character (only table entries are slow).
                    // If the kernel just stopped here inside a long run, let
                    // the next fast character go straight back to it.
                    streak = if hot { SIMD_STREAK - 1 } else { 0 };
                    hot = false;
                    let phrase = packed & 0xFF == SLOW_PHRASE;
                    if phrase
                        && PHRASES
                        && self.filter.is_none_or(|f| f.may_match(idx, &bytes[pos..]))
                        && let Some((matched_len, replacement)) = self.match_phrase(&bytes[pos..])
                    {
                        // SAFETY: `olen` bytes are initialised whole characters.
                        unsafe { out.set_len(olen) };
                        append_short(out, replacement.as_bytes());
                        olen = out.len();
                        pos += matched_len;
                        continue 'run; // re-establish the invariant
                    }
                    let packed = if phrase && !PHRASES {
                        all_resolved = false;
                        identity
                    } else {
                        // The character-level output, 0 meaning the input.
                        let fallback = self.encoded.slow_out()[(packed >> 8) as usize];
                        if fallback != 0 { fallback } else { identity }
                    };
                    // SAFETY: `olen + 4 <= capacity` by the invariant.
                    unsafe {
                        out.as_mut_ptr()
                            .add(olen)
                            .cast::<[u8; 4]>()
                            .write_unaligned(packed.to_le_bytes());
                    }
                    olen += packed_len(packed);
                    pos += 3;
                    limit -= 1;
                }
                if len - pos < 3 {
                    break; // at most an ASCII tail is left
                }
            }
            // SAFETY: `olen` bytes are initialised whole characters.
            unsafe { out.set_len(olen) };
        }
        all_resolved
    }

    /// Longest phrase match at the start of `tail` (which starts on a char
    /// boundary): the matched byte length and its replacement, or `None`
    /// when no phrase applies.
    ///
    /// A match must end on a char boundary: a caller-supplied trie may hold
    /// a key that ends inside a character, and accepting it would leave the
    /// input cursor mid-character. Such matches are ignored, so the
    /// character-level fallback applies (main panicked here instead).
    #[inline]
    fn match_phrase(&self, tail: &[u8]) -> Option<(usize, &'a str)> {
        let (matched_len, value_bytes) = self.phrase_trie.longest_prefix_match(tail)?;
        // `matched_len <= tail.len()` holds for a correct trie; checked anyway
        // because the cursor arithmetic relies on it.
        let on_boundary =
            matched_len <= tail.len() && tail.get(matched_len).is_none_or(|&b| (b as i8) >= -0x40);
        let replacement = read_string_table(self.string_table, value_bytes);
        (matched_len > 0 && on_boundary && !replacement.is_empty())
            .then_some((matched_len, replacement))
    }
}

/// Append a short byte string; replacement phrases are a few characters, so
/// this avoids a `memcpy` call for the common 4..=16 byte case.
#[inline(always)]
fn append_short(out: &mut Vec<u8>, src: &[u8]) {
    let n = src.len();
    if !(4..=16).contains(&n) {
        out.extend_from_slice(src);
        return;
    }
    out.reserve(n);
    let len = out.len();
    // SAFETY: `reserve(n)` guarantees `len + n <= capacity`. Each copy below
    // reads inside `src` (4 <= n <= 16) and writes inside `len..len + n`; the
    // two (possibly overlapping) halves together cover all `n` bytes, so
    // `set_len(len + n)` exposes only initialised bytes, which are a copy of
    // `src` (whole UTF-8 characters when `src` is a `&str`).
    unsafe {
        let s = src.as_ptr();
        let d = out.as_mut_ptr().add(len);
        if n >= 8 {
            let head = s.cast::<u64>().read_unaligned();
            let tail = s.add(n - 8).cast::<u64>().read_unaligned();
            d.cast::<u64>().write_unaligned(head);
            d.add(n - 8).cast::<u64>().write_unaligned(tail);
        } else {
            let head = s.cast::<u32>().read_unaligned();
            let tail = s.add(n - 4).cast::<u32>().read_unaligned();
            d.cast::<u32>().write_unaligned(head);
            d.add(n - 4).cast::<u32>().write_unaligned(tail);
        }
        out.set_len(len + n);
    }
}

/// Length of the ASCII run at the start of `bytes` (`bytes[0]` is ASCII).
///
/// Short runs (spaces, digits, punctuation between CJK text) are common, so
/// check a few bytes inline before paying for the dispatched SIMD scan.
#[inline]
fn ascii_run(bytes: &[u8]) -> usize {
    const INLINE: usize = 16;
    let mut n = 0;
    while n < INLINE && n < bytes.len() {
        if bytes[n] >= 0x80 {
            return n;
        }
        n += 1;
    }
    n + crate::simd::ascii_skip(&bytes[n..])
}

/// Decode a replacement string from the string table given the raw trie
/// value bytes (a u32 LE offset into the string table).
///
/// String table entries are length-prefixed: `[len: u16][utf8: [u8; len]]`.
fn read_string_table<'b>(string_table: &'b [u8], value_bytes: &[u8]) -> &'b str {
    let Some(&[a, b, c, d]) = value_bytes.get(..4) else {
        return "";
    };
    let offset = u32::from_le_bytes([a, b, c, d]) as usize;
    let Some(&[l0, l1]) = string_table.get(offset..offset.saturating_add(2)) else {
        return "";
    };
    let str_len = u16::from_le_bytes([l0, l1]) as usize;
    let start = offset + 2;
    match string_table.get(start..start + str_len) {
        Some(s) => core::str::from_utf8(s).unwrap_or(""),
        None => "",
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Performs Traditional/Simplified Chinese conversion.
///
/// Holds references to the flat lookup table (fast path) and the phrase
/// trie (slow path). The struct is cheap to construct: it borrows static
/// data, and the UTF-8 pre-encoded form of the flat table is built on first
/// use (once per process and direction) and shared.
pub struct Converter<'a> {
    tables: Tables<'a>,
}

impl<'a> Converter<'a> {
    /// Create a converter for the given direction.
    pub fn new(dict: &'a DictData, direction: ConvertDirection) -> Self {
        Self {
            tables: Tables::for_direction(dict, direction),
        }
    }

    /// Fast-path-only conversion. Handles all characters whose flat-table
    /// entry is not phrase-dependent and copies phrase-dependent characters
    /// unchanged. Returns `true` if every character resolved on the fast
    /// path. For full phrase-aware conversion use [`Self::convert`] or
    /// [`Self::convert_into`].
    pub fn convert_fast_path(&self, input: &str, output: &mut String) -> bool {
        self.tables.convert_into::<false>(input, output)
    }

    /// Full conversion: fast path for 1:1 mappings, trie slow path for
    /// phrase-dependent characters.
    pub fn convert(&self, input: &str) -> String {
        let mut output = String::new();
        self.convert_into(input, &mut output);
        output
    }

    /// Like `convert`, but appends into a caller-provided buffer.
    pub fn convert_into(&self, input: &str, output: &mut String) {
        self.tables.convert_into::<true>(input, output);
    }
}

/// Convert Traditional Chinese text to Simplified Chinese.
pub fn to_simplified(dict: &DictData, input: &str) -> String {
    Converter::new(dict, ConvertDirection::ToSimplified).convert(input)
}

/// Convert Simplified Chinese text to Traditional Chinese.
pub fn to_traditional(dict: &DictData, input: &str) -> String {
    Converter::new(dict, ConvertDirection::ToTraditional).convert(input)
}

impl<'a> chain::ConvertStep<'a> {
    /// Build a step for the given direction against the provided `DictData`.
    pub fn for_direction(dict: &'a DictData, direction: ConvertDirection) -> Self {
        Self::from_tables(Tables::for_direction(dict, direction))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fast-path-only conversion over a bare flat table.
    fn convert_fast_path(input: &str, table: &[u32; 0x5200], output: &mut String) -> bool {
        let trie = DATrie::empty();
        Tables::new(table, &trie, &[]).convert_into::<false>(input, output)
    }

    /// Build a minimal flat table for testing.
    fn make_test_table(mappings: &[(char, u32)]) -> [u32; 0x5200] {
        let mut table = [IDENTITY; 0x5200];
        for &(ch, val) in mappings {
            let idx = (ch as u32 - CJK_BASE) as usize;
            table[idx] = val;
        }
        table
    }

    #[test]
    fn fast_path_identity_copies_unchanged() {
        let table = make_test_table(&[]);
        let mut out = String::new();
        let resolved = convert_fast_path("中国人民", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "中国人民");
    }

    #[test]
    fn fast_path_direct_1to1_mapping() {
        let table = make_test_table(&[('國', '国' as u32)]);
        let mut out = String::new();
        let resolved = convert_fast_path("中國人民", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "中国人民");
    }

    #[test]
    fn fast_path_ascii_passthrough() {
        let table = make_test_table(&[('國', '国' as u32)]);
        let mut out = String::new();
        let resolved = convert_fast_path("Hello, 中國人民! Welcome.", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "Hello, 中国人民! Welcome.");
    }

    #[test]
    fn fast_path_phrase_dependent_returns_false() {
        let table = make_test_table(&[('乾', PHRASE_FLAG)]);
        let mut out = String::new();
        let resolved = convert_fast_path("乾淨", &table, &mut out);
        assert!(!resolved);
        assert_eq!(out, "乾淨");
    }

    #[test]
    fn fast_path_mixed_identity_and_mapping() {
        let table = make_test_table(&[
            ('記', '记' as u32),
            ('憶', '忆' as u32),
            ('體', '体' as u32),
        ]);
        let mut out = String::new();
        let resolved = convert_fast_path("記憶體容量", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "记忆体容量");
    }

    #[test]
    fn fast_path_empty_input() {
        let table = make_test_table(&[]);
        let mut out = String::new();
        let resolved = convert_fast_path("", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "");
    }

    #[test]
    fn fast_path_pure_ascii() {
        let table = make_test_table(&[]);
        let mut out = String::new();
        let resolved = convert_fast_path("Hello, World! 123 ABC", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "Hello, World! 123 ABC");
    }

    #[test]
    fn fast_path_non_cjk_unicode_passthrough() {
        let table = make_test_table(&[]);
        let mut out = String::new();
        let resolved = convert_fast_path("こんにちは、世界！", &table, &mut out);
        assert!(resolved);
        assert_eq!(out, "こんにちは、世界！");
    }

    // -- Converter struct tests --

    #[test]
    fn converter_new_does_not_panic() {
        let dd = DictData::global();
        let _c = Converter::new(dd, ConvertDirection::ToSimplified);
        let _c = Converter::new(dd, ConvertDirection::ToTraditional);
    }

    #[test]
    fn converter_t2s_basic() {
        let dd = DictData::global();
        let conv = Converter::new(dd, ConvertDirection::ToSimplified);
        let mut out = String::new();
        // 國 (U+570B) should map to 国 (U+56FD) in the T→S table
        conv.convert_fast_path("國", &mut out);
        // We can't assert the exact output without knowing the dictionary,
        // but we can assert it doesn't panic and produces valid UTF-8.
        assert!(!out.is_empty());
    }

    #[test]
    fn converter_direction_eq() {
        assert_eq!(
            ConvertDirection::ToSimplified,
            ConvertDirection::ToSimplified
        );
        assert_ne!(
            ConvertDirection::ToSimplified,
            ConvertDirection::ToTraditional
        );
    }

    #[test]
    fn converter_direction_debug() {
        let s = format!("{:?}", ConvertDirection::ToSimplified);
        assert!(s.contains("ToSimplified"));
    }

    // -- Helper: build test phrase data ----------------------------------------

    /// Build a string table and a phrase trie from `(from, to)` pairs.
    fn build_test_phrase_data(pairs: &[(&str, &str)]) -> (DATrie<'static>, Vec<u8>) {
        use crate::trie::build::{build_datrie, serialize_trie};

        let mut string_table: Vec<u8> = Vec::new();
        let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        for &(from, to) in pairs {
            let offset = string_table.len() as u32;
            let to_bytes = to.as_bytes();
            string_table.extend_from_slice(&(to_bytes.len() as u16).to_le_bytes());
            string_table.extend_from_slice(to_bytes);
            entries.push((from.as_bytes().to_vec(), offset.to_le_bytes().to_vec()));
        }

        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let trie_data = build_datrie(&entries);
        let blob = serialize_trie(&trie_data);
        let leaked: &'static [u8] = Box::leak(blob.into_boxed_slice());
        let trie = DATrie::from_bytes(leaked).expect("test trie blob should be valid");

        (trie, string_table)
    }

    /// Construct a `Converter` from custom test data (table + phrase trie + string table).
    struct TestConverter {
        table: [u32; 0x5200],
        trie: DATrie<'static>,
        string_table: Vec<u8>,
    }

    impl TestConverter {
        fn new(char_mappings: &[(char, u32)], phrase_pairs: &[(&str, &str)]) -> Self {
            let table = make_test_table(char_mappings);
            let (trie, string_table) = if phrase_pairs.is_empty() {
                (DATrie::empty(), Vec::new())
            } else {
                build_test_phrase_data(phrase_pairs)
            };
            Self {
                table,
                trie,
                string_table,
            }
        }

        fn converter(&self) -> Converter<'_> {
            Converter {
                tables: Tables::new(&self.table, &self.trie, &self.string_table),
            }
        }
    }

    // -- convert() and convert_into() tests ------------------------------------

    #[test]
    fn convert_identity_copies_unchanged() {
        let tc = TestConverter::new(&[], &[]);
        assert_eq!(tc.converter().convert("中国人民"), "中国人民");
    }

    #[test]
    fn convert_direct_1to1_mapping() {
        let tc = TestConverter::new(&[('國', '国' as u32)], &[]);
        assert_eq!(tc.converter().convert("中國人民"), "中国人民");
    }

    #[test]
    fn convert_empty_input() {
        let tc = TestConverter::new(&[], &[]);
        assert_eq!(tc.converter().convert(""), "");
    }

    #[test]
    fn convert_pure_ascii() {
        let tc = TestConverter::new(&[], &[]);
        assert_eq!(tc.converter().convert("Hello, World!"), "Hello, World!");
    }

    #[test]
    fn convert_phrase_match() {
        let tc = TestConverter::new(
            &[
                ('記', PHRASE_FLAG),
                ('憶', PHRASE_FLAG),
                ('體', PHRASE_FLAG),
            ],
            &[("記憶體", "内存")],
        );
        assert_eq!(tc.converter().convert("記憶體"), "内存");
    }

    #[test]
    fn convert_phrase_fallback_no_match() {
        // Mark a char as PHRASE_FLAG but provide no matching phrase
        let tc = TestConverter::new(&[('記', PHRASE_FLAG)], &[]);
        // Should fall back to pushing the char unchanged
        assert_eq!(tc.converter().convert("記錄"), "記錄");
    }

    #[test]
    fn convert_mixed_phrase_and_char() {
        let tc = TestConverter::new(
            &[
                ('記', PHRASE_FLAG),
                ('憶', PHRASE_FLAG),
                ('體', PHRASE_FLAG),
                ('國', '国' as u32),
            ],
            &[("記憶體", "内存")],
        );
        assert_eq!(tc.converter().convert("中國的記憶體"), "中国的内存");
    }

    #[test]
    fn convert_phrase_partial_match_falls_back() {
        // The trie has "記憶體" but input is just "記憶" (incomplete phrase)
        let tc = TestConverter::new(
            &[('記', PHRASE_FLAG), ('憶', PHRASE_FLAG)],
            &[("記憶體", "内存")],
        );
        // "記憶" doesn't match the trie entry "記憶體", so both chars
        // should be pushed unchanged
        assert_eq!(tc.converter().convert("記憶"), "記憶");
    }

    #[test]
    fn convert_multiple_phrases() {
        let tc = TestConverter::new(
            &[
                ('記', PHRASE_FLAG),
                ('憶', PHRASE_FLAG),
                ('體', PHRASE_FLAG),
                ('軟', PHRASE_FLAG),
            ],
            &[("記憶體", "内存"), ("軟體", "软件")],
        );
        assert_eq!(tc.converter().convert("記憶體和軟體"), "内存和软件");
    }

    #[test]
    fn convert_into_appends_to_existing_buffer() {
        let tc = TestConverter::new(&[('國', '国' as u32)], &[]);
        let mut buf = String::from("prefix:");
        tc.converter().convert_into("國", &mut buf);
        assert_eq!(buf, "prefix:国");
    }

    // -- to_simplified / to_traditional convenience tests ----------------------

    #[test]
    fn to_simplified_basic() {
        let dd = DictData::global();
        let result = to_simplified(dd, "國");
        // The T->S table should map 國→国
        assert_eq!(result, "国");
    }

    #[test]
    fn to_traditional_basic() {
        let dd = DictData::global();
        // The S->T table should have at least some mappings.
        // Since our test data has 國→国 in both st_chars and ts_chars,
        // 國 may also map via the S->T table.
        let result = to_traditional(dd, "国");
        assert!(!result.is_empty());
    }

    #[test]
    fn to_simplified_empty() {
        let dd = DictData::global();
        assert_eq!(to_simplified(dd, ""), "");
    }

    #[test]
    fn to_traditional_empty() {
        let dd = DictData::global();
        assert_eq!(to_traditional(dd, ""), "");
    }

    #[test]
    fn to_simplified_ascii_passthrough() {
        let dd = DictData::global();
        assert_eq!(to_simplified(dd, "Hello!"), "Hello!");
    }

    #[test]
    fn convert_with_global_dict_t2s() {
        let dd = DictData::global();
        let conv = Converter::new(dd, ConvertDirection::ToSimplified);
        let result = conv.convert("中國人民");
        // At minimum, 國 should be mapped to 国
        assert!(result.contains('国'));
    }

    // -- ConvertStep::for_direction tests --------------------------------------

    #[test]
    fn convert_step_for_direction_t2s() {
        use crate::convert::chain::{ConvertChain, ConvertStep};

        let dd = DictData::global();
        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::for_direction(
            dd,
            ConvertDirection::ToSimplified,
        ));
        assert_eq!(chain.convert("國"), "国");
    }

    #[test]
    fn convert_step_for_direction_s2t() {
        use crate::convert::chain::{ConvertChain, ConvertStep};

        let dd = DictData::global();
        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::for_direction(
            dd,
            ConvertDirection::ToTraditional,
        ));
        let result = chain.convert("国");
        // The S->T table should produce a non-empty conversion for 国.
        assert!(!result.is_empty());
    }
}

/// Differential tests: the optimised loop against a straightforward
/// per-character reference of the original algorithm.
#[cfg(test)]
mod reference_parity {
    use super::*;

    /// The original per-character algorithm (decode, flat-table lookup,
    /// trie longest-prefix match at phrase-dependent characters).
    fn reference(tables: &Tables<'_>, input: &str, phrases: bool) -> (String, bool) {
        let mut out = String::new();
        let mut all_resolved = true;
        let mut pos = 0;
        while pos < input.len() {
            let ch = input[pos..].chars().next().unwrap();
            let cp = ch as u32;
            if !(CJK_BASE..CJK_BASE + TABLE_LEN as u32).contains(&cp) {
                out.push(ch);
                pos += ch.len_utf8();
                continue;
            }
            let mapped = tables.flat_table[(cp - CJK_BASE) as usize];
            if mapped == IDENTITY {
                out.push(ch);
            } else if is_phrase_dependent(mapped) {
                if !phrases {
                    all_resolved = false;
                    out.push(ch);
                    pos += ch.len_utf8();
                    continue;
                }
                if let Some((n, v)) = tables
                    .phrase_trie
                    .longest_prefix_match(&input.as_bytes()[pos..])
                {
                    let r = read_string_table(tables.string_table, v);
                    if n > 0 && !r.is_empty() {
                        out.push_str(r);
                        pos += n;
                        continue;
                    }
                }
                let fb = phrase_fallback_cp(mapped);
                out.push(if fb != 0 {
                    char::from_u32(fb).unwrap()
                } else {
                    ch
                });
            } else {
                out.push(char::from_u32(mapped).unwrap_or(ch));
            }
            pos += ch.len_utf8();
        }
        (out, all_resolved)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn phrase_keys(text: &'static str) -> Vec<&'static str> {
        text.lines()
            .filter_map(|l| l.split([' ', '\t']).next())
            .filter(|k| !k.is_empty())
            .collect()
    }

    /// Random text built from phrase keys, phrase prefixes, table characters
    /// of every class and assorted non-CJK characters.
    fn random_text(
        rng: &mut Rng,
        keys: &[&str],
        table: &[u32; TABLE_LEN],
        max_pieces: usize,
    ) -> String {
        const OTHER: &[&str] = &[
            "a",
            "Z",
            " ",
            "\n",
            "\0",
            "12",
            "é",
            "ß",
            "，",
            "。",
            "、",
            "「",
            "」",
            "ア",
            "ん",
            "\u{3000}",
            "\u{4DFF}",
            "\u{4000}",
            "\u{A000}",
            "\u{FFFD}",
            "\u{FF01}",
            "😀",
            "\u{20000}",
            "\u{2A6D6}",
            "\u{0800}",
            "\u{07FF}",
        ];
        let mut s = String::new();
        let pieces = rng.below(max_pieces) + 1;
        for _ in 0..pieces {
            match rng.below(9) {
                8 => {
                    // A long run of ideographs, mostly fast entries, so the
                    // SIMD kernel gets whole blocks (and stops inside them).
                    for _ in 0..rng.below(80) + 16 {
                        let i = rng.below(TABLE_LEN);
                        if is_phrase_dependent(table[i]) && rng.below(8) != 0 {
                            continue;
                        }
                        s.push(char::from_u32(CJK_BASE + i as u32).unwrap());
                    }
                },
                0 | 1 => s.push_str(keys[rng.below(keys.len())]),
                2 => {
                    let k = keys[rng.below(keys.len())];
                    let cut = k.char_indices().nth(1).map_or(k.len(), |(i, _)| i);
                    s.push_str(&k[..cut]);
                },
                3 => s.push_str(OTHER[rng.below(OTHER.len())]),
                4 => {
                    // A character whose table entry is phrase-dependent / mapped.
                    let want_phrase = rng.below(2) == 0;
                    for _ in 0..64 {
                        let i = rng.below(TABLE_LEN);
                        if (table[i] != IDENTITY) && (is_phrase_dependent(table[i]) == want_phrase)
                        {
                            s.push(char::from_u32(CJK_BASE + i as u32).unwrap());
                            break;
                        }
                    }
                },
                _ => s.push(char::from_u32(CJK_BASE + rng.below(TABLE_LEN) as u32).unwrap()),
            }
        }
        s
    }

    fn check_direction(direction: ConvertDirection, phrases_txt: &'static str, seed: u64) {
        let dd = DictData::global();
        let tables = Tables::for_direction(dd, direction);
        let owned = Tables::new(tables.flat_table, tables.phrase_trie, tables.string_table);
        let mut scalar_only =
            Tables::new(tables.flat_table, tables.phrase_trie, tables.string_table);
        scalar_only.simd = None;
        let keys = phrase_keys(phrases_txt);
        let mut rng = Rng(seed);
        for iter in 0..4000 {
            let max = if iter % 100 == 0 { 2000 } else { 24 };
            let text = random_text(&mut rng, &keys, tables.flat_table, max);
            for phrases in [true, false] {
                let (want, want_ok) = reference(&tables, &text, phrases);
                for t in [&tables, &owned, &scalar_only] {
                    // Also exercise appending to a non-empty buffer.
                    let mut got = String::from("前缀");
                    let ok = if phrases {
                        t.convert_into::<true>(&text, &mut got)
                    } else {
                        t.convert_into::<false>(&text, &mut got)
                    };
                    assert_eq!(
                        &got["前缀".len()..],
                        want,
                        "{direction:?} phrases={phrases} input={text:?}"
                    );
                    assert_eq!(ok, want_ok, "{direction:?} input={text:?}");
                }
            }
        }
    }

    #[test]
    fn t2s_matches_reference() {
        check_direction(
            ConvertDirection::ToSimplified,
            include_str!("../../../../data/convert/ts_phrases.txt"),
            0x1234_5678_9ABC_DEF1,
        );
    }

    #[test]
    fn s2t_matches_reference() {
        check_direction(
            ConvertDirection::ToTraditional,
            include_str!("../../../../data/convert/st_phrases.txt"),
            0x0FED_CBA9_8765_4321,
        );
    }

    #[test]
    fn packed_len_matches_utf8_len() {
        for ch in [
            'a',
            '\u{7F}',
            'é',
            '\u{7FF}',
            '\u{800}',
            '中',
            '\u{FFFF}',
            '\u{10000}',
            '😀',
            '\u{10FFFF}',
        ] {
            assert_eq!(packed_len(pack_char(ch)), ch.len_utf8(), "{ch:?}");
        }
    }

    #[test]
    fn encoded_table_matches_definition() {
        let dd = DictData::global();
        for raw in [dd.ts_char_table, dd.st_char_table] {
            let t = EncodedTable::build(raw);
            for (i, &mapped) in raw.iter().enumerate() {
                let input = char::from_u32(CJK_BASE + i as u32).unwrap();
                let e = t.entries[i];
                if is_phrase_dependent(mapped) {
                    let fb = phrase_fallback_cp(mapped);
                    let want = if fb == 0 {
                        0
                    } else {
                        char::from_u32(fb).map_or(0, pack_char)
                    };
                    assert_eq!(e & 0xFF, SLOW_PHRASE, "{input:?}");
                    assert_eq!(t.slow_out[(e >> 8) as usize], want, "{input:?}");
                    continue;
                }
                let out = if mapped == IDENTITY {
                    input
                } else {
                    char::from_u32(mapped).unwrap_or(input)
                };
                if out.len_utf8() >= 3 {
                    assert!(is_fast(e), "{input:?}");
                    assert_eq!(e, pack_char(out), "{input:?}");
                    assert_eq!(3 + (e >> 31) as usize, out.len_utf8(), "{input:?}");
                } else {
                    assert_eq!(e & 0xFF, SLOW_PLAIN, "{input:?}");
                    assert_eq!(t.slow_out[(e >> 8) as usize], pack_char(out), "{input:?}");
                }
            }
        }
    }

    #[test]
    fn short_mapping_targets_use_the_slow_path() {
        // 1- and 2-byte targets never occur in the shipped data.
        let mut table = [IDENTITY; TABLE_LEN];
        for (ch, to) in [('國', 'g'), ('體', 'é'), ('中', '\u{20000}')] {
            table[(ch as u32 - CJK_BASE) as usize] = to as u32;
        }
        let trie = DATrie::empty();
        let conv = Converter {
            tables: Tables::new(&table, &trie, &[]),
        };
        let long = "國體中".repeat(40);
        assert_eq!(conv.convert(&long), "gé\u{20000}".repeat(40));
        let mut out = String::new();
        assert!(conv.convert_fast_path(&long, &mut out));
        assert_eq!(out, "gé\u{20000}".repeat(40));
    }

    /// The tables the global path uses (baked by build.rs under
    /// `convert-accel`) are identical to the runtime builder's output.
    #[test]
    fn global_encoded_tables_match_runtime_build() {
        let dd = DictData::global();
        for (direction, raw) in [
            (ConvertDirection::ToSimplified, dd.ts_char_table),
            (ConvertDirection::ToTraditional, dd.st_char_table),
        ] {
            let g = GlobalDirection::get(dd, direction);
            let built = EncodedTable::build(raw);
            assert_eq!(&g.entries[..], &built.entries[..], "{direction:?}");
            assert_eq!(g.slow_out, &built.slow_out[..], "{direction:?}");
            assert_eq!(
                g.filter.is_some(),
                cfg!(feature = "convert-accel"),
                "{direction:?}"
            );
            if cfg!(all(feature = "convert-accel", target_endian = "little")) {
                // Baked: borrowed from the binary, not from the runtime cache.
                assert!(
                    dd.baked_convert(direction == ConvertDirection::ToTraditional)
                        .is_some()
                );
                assert_eq!(
                    g.entries.as_ptr().cast::<u8>(),
                    dd.baked_convert(direction == ConvertDirection::ToTraditional)
                        .unwrap()
                        .entries
                        .as_ptr()
                );
            }
        }
    }

    #[test]
    fn baked_encoded_rejects_bad_blobs() {
        // 8-byte aligned backing store with room to offset into.
        let n = 4 * TABLE_LEN;
        let words: &'static [u64] = Box::leak(vec![0u64; n / 8 + 4].into_boxed_slice());
        // SAFETY: viewing initialised u64s as bytes; leaked, so 'static.
        let bytes: &'static [u8] =
            unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) };
        let slow = &bytes[8..24];
        let good = &bytes[..n];
        if cfg!(target_endian = "little") {
            assert!(baked_encoded(good, slow).is_some());
        }
        for off in [1, 2] {
            assert!(
                baked_encoded(&bytes[off..off + n], slow).is_none(),
                "offset {off}"
            );
        }
        assert!(
            baked_encoded(good, &bytes[9..25]).is_none(),
            "misaligned side table"
        );
        assert!(baked_encoded(&bytes[..n - 4], slow).is_none(), "size -4");
        assert!(baked_encoded(&bytes[..n + 4], slow).is_none(), "size +4");
        assert!(baked_encoded(&[], slow).is_none(), "empty");
        assert!(baked_encoded(&[], &[]).is_none(), "empty");
    }

    #[test]
    fn encoded_cache_is_shared() {
        let dd = DictData::global();
        let a = Tables::for_direction(dd, ConvertDirection::ToSimplified);
        let b = Tables::for_direction(dd, ConvertDirection::ToSimplified);
        assert!(std::ptr::eq(a.encoded.entries(), b.encoded.entries()));
        let c = Tables::for_direction(dd, ConvertDirection::ToTraditional);
        assert!(!std::ptr::eq(a.encoded.entries(), c.encoded.entries()));
    }
}
