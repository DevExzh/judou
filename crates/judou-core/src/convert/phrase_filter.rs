// crates/judou-core/src/convert/phrase_filter.rs

//! Exact pre-filter for the T/S phrase-trie walk.
//!
//! In S->T about 91% of real-text characters start some phrase, but only
//! about 7% of those walks find a match: the trie walk is wasted unless the
//! *next* character continues a phrase too. The filter answers "can any
//! phrase key match at this position?" from the first 6 bytes of the input
//! there, with no false negatives:
//!
//! * a key of 6 bytes or more can only match input that starts with the
//!   key's first 6 bytes, so the set of those 6-byte prefixes is stored in a
//!   hashed bitset (false positives only cost a walk);
//! * a key shorter than 6 bytes (a 1-character key, or a first character
//!   followed by ASCII) sets an "always walk" bit for its first character.
//!
//! The blob is built by `build.rs` from the same key list as the phrase trie
//! and shipped with the global dictionary. This file is also compiled into
//! `build.rs` (via `#[path]`), so it uses only `core`/`alloc` items.
//!
//! Blob layout: `[log2_bits: u8][0u8; 7][always: TABLE_LEN / 8 bytes]
//! [prefix bits: 2^log2_bits / 8 bytes]`, bit `i` of a bitset being bit
//! `i % 8` of byte `i / 8`.

/// First codepoint covered by the flat tables (U+4E00).
const FILTER_CJK_BASE: u32 = 0x4E00;
/// Number of first characters covered (U+4E00..U+9FFF).
const FILTER_TABLE_LEN: usize = 0x5200;
const HEADER_BYTES: usize = 8;
const ALWAYS_BYTES: usize = FILTER_TABLE_LEN / 8;
/// Bytes of input the prefix bitset is keyed on.
pub(crate) const PREFIX_LEN: usize = 6;

/// Bit index of a 6-byte prefix in a bitset of `2^log2_bits` bits.
#[inline(always)]
fn prefix_bit(prefix: &[u8; PREFIX_LEN], log2_bits: u32) -> usize {
    let mut w = [0u8; 8];
    w[..PREFIX_LEN].copy_from_slice(prefix);
    (u64::from_le_bytes(w).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - log2_bits)) as usize
}

/// Build the filter blob for a phrase-key list (the phrase trie's keys).
///
/// The bitset gets at least 16 bits per distinct prefix (false-positive
/// rate around 6%), between 2^10 and 2^20 bits.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_blob<'k>(keys: impl Iterator<Item = &'k [u8]> + Clone) -> Vec<u8> {
    let mut prefixes: Vec<[u8; PREFIX_LEN]> = keys
        .clone()
        .filter_map(|k| k.get(..PREFIX_LEN)?.try_into().ok())
        .collect();
    prefixes.sort_unstable();
    prefixes.dedup();
    let wanted = (prefixes.len() * 16).max(1);
    let log2_bits = (usize::BITS - (wanted - 1).leading_zeros()).clamp(10, 20);

    let mut blob = vec![0u8; HEADER_BYTES + ALWAYS_BYTES + (1usize << log2_bits) / 8];
    blob[0] = log2_bits as u8;
    for key in keys {
        if key.len() >= PREFIX_LEN {
            let bit = prefix_bit(key[..PREFIX_LEN].try_into().unwrap(), log2_bits);
            blob[HEADER_BYTES + ALWAYS_BYTES + bit / 8] |= 1 << (bit % 8);
        } else if let Some(idx) = first_char_index(key) {
            blob[HEADER_BYTES + idx / 8] |= 1 << (idx % 8);
        }
        // Keys whose first character is outside U+4E00..U+9FFF are never
        // walked (only flat-table characters start a walk).
    }
    blob
}

/// Table index of the first character of `key`, if it is a 3-byte
/// character in U+4E00..U+9FFF.
pub(crate) fn first_char_index(key: &[u8]) -> Option<usize> {
    let [b0, b1, b2, ..] = *key else { return None };
    if b0 & 0xF0 != 0xE0 || b1 & 0xC0 != 0x80 || b2 & 0xC0 != 0x80 {
        return None;
    }
    let cp = ((b0 as u32 & 0x0F) << 12) | ((b1 as u32 & 0x3F) << 6) | (b2 as u32 & 0x3F);
    let idx = cp.wrapping_sub(FILTER_CJK_BASE) as usize;
    (idx < FILTER_TABLE_LEN).then_some(idx)
}

/// A validated view of a filter blob.
#[derive(Clone, Copy)]
pub(crate) struct PhraseFilter<'a> {
    always: &'a [u8],
    prefixes: &'a [u8],
    log2_bits: u32,
}

impl<'a> PhraseFilter<'a> {
    /// Parse a blob; `None` if it is malformed.
    pub(crate) fn new(blob: &'a [u8]) -> Option<Self> {
        let log2_bits = u32::from(*blob.first()?);
        if !(3..=30).contains(&log2_bits) {
            return None;
        }
        let rest = blob.get(HEADER_BYTES..)?;
        let (always, prefixes) = rest.split_at_checked(ALWAYS_BYTES)?;
        (prefixes.len() == (1usize << log2_bits) / 8).then_some(Self {
            always,
            prefixes,
            log2_bits,
        })
    }

    /// Whether some phrase key may match at the start of `tail`, whose first
    /// character has table index `idx`. `false` means no key can match.
    #[inline]
    pub(crate) fn may_match(&self, idx: usize, tail: &[u8]) -> bool {
        if self.always[idx / 8] >> (idx % 8) & 1 != 0 {
            return true;
        }
        // Without a short key for this first character, only keys of at
        // least PREFIX_LEN bytes remain, and they need that much input.
        let Some(prefix) = tail.first_chunk::<PREFIX_LEN>() else {
            return false;
        };
        let bit = prefix_bit(prefix, self.log2_bits);
        self.prefixes[bit / 8] >> (bit % 8) & 1 != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::DictData;

    /// Phrase keys exactly as `build.rs` reads them into the trie.
    fn keys(text: &'static str) -> Vec<&'static [u8]> {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .filter_map(|l| {
                let mut parts = l.splitn(2, [' ', '\t']);
                let from = parts.next()?;
                let to = parts.next().unwrap_or("").trim();
                (!from.is_empty() && !to.is_empty()).then_some(from.as_bytes())
            })
            .collect()
    }

    /// No false negatives: every phrase key of both shipped directions passes
    /// the baked filter, alone and followed by more text.
    /// Filter blobs for both shipped directions: the baked ones (feature
    /// `convert-accel`), else built here from the same key lists.
    fn shipped_filters() -> [(Vec<u8>, &'static str); 2] {
        let st_text = include_str!("../../../../data/convert/st_phrases.txt");
        let ts_text = include_str!("../../../../data/convert/ts_phrases.txt");
        let blob = |to_traditional: bool, text: &'static str| match DictData::global()
            .baked_convert(to_traditional)
        {
            Some(b) => b.phrase_filter.to_vec(),
            None => build_blob(keys(text).into_iter()),
        };
        [
            (blob(true, st_text), st_text),
            (blob(false, ts_text), ts_text),
        ]
    }

    #[test]
    fn every_shipped_phrase_key_passes_the_baked_filter() {
        for (blob, text) in shipped_filters() {
            let filter = PhraseFilter::new(&blob).expect("baked blob parses");
            let keys = keys(text);
            assert!(keys.len() > 200);
            let mut checked = 0;
            for key in keys {
                let Some(idx) = first_char_index(key) else {
                    continue;
                };
                let mut longer = key.to_vec();
                longer.extend_from_slice("後綴abc".as_bytes());
                assert!(filter.may_match(idx, key), "{:?}", std::str::from_utf8(key));
                assert!(
                    filter.may_match(idx, &longer),
                    "{:?}",
                    std::str::from_utf8(key)
                );
                checked += 1;
            }
            assert!(checked > 200);
        }
    }

    /// The filter actually filters: most random continuations are rejected.
    #[test]
    fn baked_s2t_filter_rejects_most_non_phrases() {
        let [(st, _), _] = shipped_filters();
        let filter = PhraseFilter::new(&st).unwrap();
        let mut rejected = 0;
        let total = 20_000u32;
        for i in 0..total {
            let s: String = [
                0x4E00 + (i * 7919) % 0x5200,
                0x4E00 + (i * 104_729) % 0x5200,
            ]
            .iter()
            .map(|&c| char::from_u32(c).unwrap())
            .collect();
            let idx = first_char_index(s.as_bytes()).unwrap();
            rejected += u32::from(!filter.may_match(idx, s.as_bytes()));
        }
        assert!(rejected > total * 8 / 10, "rejected {rejected} of {total}");
    }

    /// The shipped data has no key shorter than the 6-byte prefix, so the
    /// "always walk" path is otherwise untested on real data: add such keys
    /// to the real key list and check that every key still passes.
    #[test]
    fn real_keys_plus_short_keys_all_pass() {
        let mut keys = keys(include_str!("../../../../data/convert/st_phrases.txt"));
        let extra = [
            "了".as_bytes(),
            "干a".as_bytes(),
            "发".as_bytes(),
            "後x".as_bytes(),
        ];
        keys.extend(extra);
        let blob = build_blob(keys.iter().copied());
        let f = PhraseFilter::new(&blob).unwrap();
        for key in &keys {
            // Keys starting outside U+4E00..U+9FFF never start a walk.
            let Some(idx) = first_char_index(key) else {
                continue;
            };
            assert!(f.may_match(idx, key), "{:?}", std::str::from_utf8(key));
        }
        // A short key makes its first character walk whatever follows.
        let idx = first_char_index("干".as_bytes()).unwrap();
        assert!(f.may_match(idx, "干".as_bytes()));
        assert!(f.may_match(idx, "干燥无比".as_bytes()));
    }

    #[test]
    fn short_keys_set_the_always_bit() {
        let short = "記a".as_bytes(); // 4 bytes: shorter than PREFIX_LEN
        let one = "國".as_bytes();
        let long = "記憶體".as_bytes();
        let blob = build_blob([short, one, long].into_iter());
        let f = PhraseFilter::new(&blob).unwrap();
        let idx = |s: &str| first_char_index(s.as_bytes()).unwrap();
        // First characters with a short key always walk, whatever follows.
        assert!(f.may_match(idx("記"), "記".as_bytes()));
        assert!(f.may_match(idx("記"), "記zzzz".as_bytes()));
        assert!(f.may_match(idx("國"), "國家".as_bytes()));
        // Others need their 6-byte prefix (or are rejected without input).
        assert!(!f.may_match(idx("憶"), "憶".as_bytes()));
        let blob = build_blob([long].into_iter());
        let f = PhraseFilter::new(&blob).unwrap();
        assert!(f.may_match(idx("記"), "記憶".as_bytes()));
        assert!(f.may_match(idx("記"), "記憶體".as_bytes()));
        assert!(!f.may_match(idx("記"), "記".as_bytes()));
    }

    #[test]
    fn malformed_blobs_are_rejected() {
        assert!(PhraseFilter::new(&[]).is_none());
        assert!(PhraseFilter::new(&[12, 0, 0]).is_none());
        let mut blob = build_blob(["記憶體".as_bytes()].into_iter());
        blob.pop();
        assert!(PhraseFilter::new(&blob).is_none());
    }
}
