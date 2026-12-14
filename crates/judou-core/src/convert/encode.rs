// crates/judou-core/src/convert/encode.rs

//! Builder for the UTF-8 pre-encoded flat table (see `EncodedTable` in
//! `convert/mod.rs` for the entry format).
//!
//! Shared verbatim with `build.rs` (via `#[path]`), which bakes the tables of
//! the global dictionary so the global conversion path does no construction
//! work at runtime. Uses only `core`/`alloc` items.

/// First codepoint covered by the flat tables (U+4E00).
const ENC_CJK_BASE: u32 = 0x4E00;
/// Raw-table bit: the character is phrase-dependent; the low 21 bits hold
/// the character-level fallback (0 = identity).
const ENC_PHRASE_FLAG: u32 = 0x8000_0000;

/// Slow entry kind: phrase-dependent character.
pub(crate) const SLOW_PHRASE: u32 = 0x01;
/// Slow entry kind: character-level mapping only the scalar path can emit.
pub(crate) const SLOW_PLAIN: u32 = 0x02;

/// Pack the UTF-8 encoding of `ch` little-endian into a `u32`.
#[inline]
pub(crate) fn pack_char(ch: char) -> u32 {
    let mut buf = [0u8; 4];
    ch.encode_utf8(&mut buf);
    u32::from_le_bytes(buf)
}

/// Encode a raw flat table (one entry per codepoint from U+4E00) into
/// `(entries, slow_out)`.
pub(crate) fn encode_table(raw: &[u32]) -> (Vec<u32>, Vec<u32>) {
    // One pass; most entries are identity, packed arithmetically (every
    // codepoint in U+4E00..U+9FFF is a 3-byte character).
    let mut entries = vec![0u32; raw.len()];
    let mut slow_out = Vec::new();
    for (i, (&mapped, entry)) in raw.iter().zip(entries.iter_mut()).enumerate() {
        let cp = ENC_CJK_BASE + i as u32;
        let identity =
            (0xE0 | (cp >> 12)) | ((0x80 | ((cp >> 6) & 0x3F)) << 8) | ((0x80 | (cp & 0x3F)) << 16);
        let mut slow = |kind: u32, out: u32| {
            let k = slow_out.len() as u32;
            slow_out.push(out);
            kind | (k << 8)
        };
        *entry = if mapped & ENC_PHRASE_FLAG != 0 {
            // 0 or an invalid fallback means "the input character".
            let fb_cp = mapped & 0x001F_FFFF;
            let fb = if fb_cp == 0 {
                0
            } else {
                char::from_u32(fb_cp).map_or(0, pack_char)
            };
            slow(SLOW_PHRASE, fb)
        } else {
            // An invalid mapping target falls back to the input character,
            // exactly like the original `char::from_u32(mapped)` check.
            match char::from_u32(mapped) {
                Some(out) if mapped != 0 => {
                    // The fast path only handles 3- and 4-byte outputs.
                    if out.len_utf8() >= 3 {
                        pack_char(out)
                    } else {
                        slow(SLOW_PLAIN, pack_char(out))
                    }
                },
                _ => identity,
            }
        };
    }
    (entries, slow_out)
}
