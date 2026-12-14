//! The built-in phrase trie matches folded CJK scalars. Character readings,
//! tone sandhi and passthrough always use the original codepoints.

use super::prefix;
use crate::dict::DictData;
use crate::trie::DATrie;

const PHRASES: &[u8; prefix::PHRASE_BYTES] =
    include_bytes!(concat!(env!("OUT_DIR"), "/pinyin_phrase_filter.bin"));
const FOLD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pinyin_fold.bin"));

pub(super) struct Phrases<'a> {
    trie: &'a DATrie<'static>,
    bytes: &'a [u8],
    global: bool,
}

impl<'a> Phrases<'a> {
    pub(super) fn new(dict: &'a DictData, bytes: &'a [u8]) -> Self {
        Self {
            trie: &dict.pinyin_phrase_trie,
            bytes,
            global: dict.is_global(),
        }
    }

    /// Like DATrie::longest_prefix_match, return the original byte length.
    /// Every folded position is one three-byte CJK character on both sides.
    #[inline]
    pub(super) fn longest(
        &self,
        pos: usize,
        cps: impl Iterator<Item = u32> + Clone,
    ) -> Option<(usize, &'static [u8])> {
        // Caller-supplied tries can use different keys, conversion tables
        // and even a different trie version. Preserve the literal byte walk.
        if !self.global {
            return self.trie.longest_prefix_match(&self.bytes[pos..]);
        }
        let keys = cps.map(|cp| prefix::fold(FOLD, cp));
        let mut head = keys.clone();
        let bit = prefix::bit(head.next()?, head.next()?);
        if PHRASES[bit / 8] & (1 << (bit % 8)) == 0 {
            return None;
        }
        self.trie
            .longest_cjk_prefix(keys)
            .map(|(n, value)| (n * 3, value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_literal_keeps_its_value_and_survives_the_filter() {
        let dict = DictData::global();
        let source = include_str!("../../../../data/pinyin/phrases.txt");
        for line in source.lines() {
            let key = line.split_whitespace().next().unwrap();
            let bytes = key.as_bytes();
            let value = dict.pinyin_phrase_trie.exact_match(bytes).unwrap();
            assert_eq!(
                Phrases::new(dict, bytes).longest(0, key.chars().map(u32::from)),
                Some((key.len(), value)),
                "{key}"
            );
        }
    }
}
