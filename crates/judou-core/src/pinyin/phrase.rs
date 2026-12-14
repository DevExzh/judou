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

    /// Reconstruct the allowed *unfolded* spellings independently, using
    /// runtime conversion and the raw character dictionary. Each position
    /// is either the literal or its conversion in this exact phrase.
    #[test]
    fn every_generated_key_comes_from_a_real_conversion() {
        use std::collections::{HashMap, HashSet};
        let ju = crate::Judou::new();
        let dict = DictData::global();
        let trie = &dict.pinyin_phrase_trie;
        let phrases = include_str!("../../../../data/pinyin/phrases.txt");
        let alphabet: HashSet<_> = phrases
            .lines()
            .flat_map(|line| line.split_whitespace().next().unwrap().chars())
            .collect();
        let readings: HashMap<_, _> = include_str!("../../../../data/pinyin/chars.txt")
            .lines()
            .map(|line| {
                let (name, readings) = line.split_once(' ').unwrap();
                (name.chars().next().unwrap(), readings)
            })
            .collect();

        // Every runtime fold must have just one inverse, and the folded
        // character must be interchangeable in every source below.
        let mut inverse = HashMap::new();
        let fold = |ch| char::from_u32(prefix::fold(FOLD, ch as u32)).unwrap();
        for t in '一'..='\u{9fff}' {
            let s = fold(t);
            if s != t {
                assert!(alphabet.contains(&s) && !alphabet.contains(&t));
                assert!(inverse.insert(s, t).is_none());
            }
        }

        let mut allowed: HashMap<String, Vec<&[u8]>> = HashMap::new();
        let mut complete: HashMap<String, Vec<&[u8]>> = HashMap::new();
        for line in phrases.lines() {
            let mut words = line.split_whitespace();
            let source = words.next().unwrap();
            let value = trie.exact_match(source.as_bytes()).unwrap();
            let target = ju.to_traditional(source);
            assert_eq!(source.chars().count(), target.chars().count());
            let mut choices = Vec::new();
            for ((s, t), reading) in source.chars().zip(target.chars()).zip(words) {
                if let Some(&other) = inverse.get(&s) {
                    assert_eq!(other, t, "unsafe fold in {source} → {target}");
                }
                assert!(fold(t) == t || fold(t) == s, "{source} → {target}");
                let valid = s == t
                    || !alphabet.contains(&t)
                    || readings
                        .get(&t)
                        .is_some_and(|list| list.split_whitespace().any(|r| r == reading));
                choices.push((s, if valid { t } else { s }));
            }

            // Enumerate mixed forms even for pairs compressed by the builder.
            let changes = choices.iter().filter(|(s, t)| s != t).count();
            for mut mask in 0..1usize << changes {
                let key: String = choices
                    .iter()
                    .map(|&(s, t)| {
                        if s == t {
                            return s;
                        }
                        let keep = mask & 1 == 0;
                        mask >>= 1;
                        if keep { s } else { t }
                    })
                    .collect();
                // A literal or full conversion takes priority over a
                // mixed spelling. Equivalent literals have distinct offsets.
                if key == source || key == target {
                    complete.entry(key.clone()).or_default().push(value);
                }
                allowed.entry(key).or_default().push(value);
            }
        }

        let mut stored = 0;
        for (key, sources) in allowed {
            let bytes = key.as_bytes();
            let (len, value) = Phrases::new(dict, bytes)
                .longest(0, key.chars().map(u32::from))
                .unwrap_or_else(|| panic!("missing spelling {key}"));
            assert_eq!(len, key.len(), "short match for {key}");
            let eligible = complete.get(&key).unwrap_or(&sources);
            assert!(eligible.contains(&value), "wrong source for {key}");
            if let Some(exact) = trie.exact_match(bytes) {
                assert_eq!(exact, value, "unexpected override for {key}");
                stored += 1;
            }
        }
        // One four-byte offset per distinct trie key precedes the shared
        // payload. Accounting for *all* offsets catches extra keys, even
        // those that no source converts to and no runtime fold reaches.
        assert_eq!(
            stored * 4 + dict.pinyin_phrase_data.len(),
            trie.vals().len()
        );
    }
}
