//! Compile spellings for the built-in pinyin phrase dictionary.

use super::{CJK_BASE, CJK_TABLE_LEN, ConvertResult, PHRASE_FLAG, lookup::DATrie, prefix};
use std::collections::{BTreeMap, HashMap, HashSet};

type Literals<'a> = BTreeMap<&'a str, (u32, &'a str)>;
type Entries = Vec<(Vec<u8>, Vec<u8>)>;
type Spelling<'a> = (&'a str, String, u32);

/// Scalar build-time equivalent of to_traditional on CJK phrase keys.
/// Use the very same baked longest-prefix trie, replacements and fallbacks.
/// Even an identity phrase (e.g. 几案) consumes the entire match.
fn traditional(mut text: &str, st: &ConvertResult, trie: &DATrie<'_>) -> String {
    let table = st.char_table.as_chunks::<4>().0;
    let mut out = String::with_capacity(text.len());
    while let Some(ch) = text.chars().next() {
        let entry = u32::from_le_bytes(table[(ch as u32 - CJK_BASE) as usize]);
        if entry & PHRASE_FLAG != 0
            && let Some((n, value)) = trie.longest_prefix_match(text.as_bytes())
        {
            let offset = u32::from_le_bytes(value.try_into().unwrap()) as usize;
            let bytes = &st.string_table[offset..];
            let len = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
            out.push_str(std::str::from_utf8(&bytes[2..2 + len]).unwrap());
            text = &text[n..];
        } else {
            let mapped = entry & !PHRASE_FLAG;
            out.push(if mapped == 0 {
                ch
            } else {
                char::from_u32(mapped).unwrap()
            });
            text = &text[ch.len_utf8()..];
        }
    }
    out
}

pub(super) fn build(
    literals: &Literals<'_>,
    st: &ConvertResult,
    chars: &DATrie<'_>,
    syllables: &HashMap<String, u16>,
) -> (Entries, Vec<u8>) {
    let trie = DATrie::from_bytes(&st.phrase_trie_bytes).unwrap();
    let alphabet: HashSet<char> = literals.keys().flat_map(|key| key.chars()).collect();
    let mut spellings = Vec::new();
    for (&source, &(offset, reading)) in literals {
        let converted = traditional(source, st, &trie);
        // The scalar walk retains one three-byte position per original char.
        let aligned = converted.chars().count() == source.chars().count()
            && converted.chars().all(|c| ('一'..='\u{9fff}').contains(&c));
        let target = if aligned { &converted } else { source };
        let mut key = String::with_capacity(source.len());
        for ((s, t), syllable) in source
            .chars()
            .zip(target.chars())
            .zip(reading.split_whitespace())
        {
            // A spelling used in both scripts may have its own readings.
            // 干干 converts to 乾乾, but neither 乾 can be pronounced gàn.
            if s != t && alphabet.contains(&t) && !has_reading(chars, t, syllables[syllable]) {
                key.push(s);
            } else {
                key.push(t);
            }
        }
        assert_eq!(key.len(), source.len());
        spellings.push((source, key, offset));
    }

    let fold = fold_table(literals, &alphabet, &spellings);
    // Literals win, then complete conversions, then mixed spellings.
    // All spellings share the source's payload.
    let mut keys: BTreeMap<String, u32> = literals
        .iter()
        .map(|(&k, &(offset, _))| (k.to_owned(), offset))
        .collect();
    for (source, t, offset) in &mut spellings {
        if t != source {
            *t = fold_key(&fold, t);
            keys.entry(t.clone()).or_insert(*offset);
        }
    }
    for (source, target, offset) in spellings {
        if source != target {
            insert_mixed(&mut keys, source, &target, offset);
        }
    }
    let entries = keys
        .into_iter()
        .map(|(k, v)| (k.into_bytes(), v.to_le_bytes().to_vec()))
        .collect();
    (entries, fold)
}

fn fold_table(
    literals: &Literals<'_>,
    alphabet: &HashSet<char>,
    spellings: &[Spelling<'_>],
) -> Vec<u8> {
    let mut pairs: HashMap<char, HashSet<char>> = HashMap::new();
    for (source, target, _) in spellings {
        // Include identities: 干 -> 干 blocks folding even if there
        // were only one non-identity alternative.
        for (s, t) in source.chars().zip(target.chars()) {
            pairs.entry(s).or_default().insert(t);
            pairs.entry(t).or_default().insert(s);
        }
    }
    // Compress only pairs interchangeable at *every* dictionary position
    // in both directions. Never fold a character occurring in a literal.
    // E.g. 銀 can fold to 银, but 乾, 幹 and 幾 all stay distinct.
    let mut fold = Vec::with_capacity(CJK_TABLE_LEN * 2);
    for cp in CJK_BASE..CJK_BASE + CJK_TABLE_LEN as u32 {
        let t = char::from_u32(cp).unwrap();
        let mut target = t;
        if !alphabet.contains(&t)
            && let Some(sources) = pairs.get(&t)
            && sources.len() == 1
        {
            let s = *sources.iter().next().unwrap();
            if pairs[&s].len() == 1 {
                target = s;
            }
        }
        fold.extend_from_slice(&(target as u16).to_le_bytes());
    }
    // Keep 應徵 (from 应征) distinct from the literal 应徵, for example.
    for (source, t, _) in spellings {
        if let Some(&(_, reading)) = literals.get(fold_key(&fold, t).as_str())
            && reading != literals[source].1
        {
            for ch in t.chars() {
                let i = (ch as u32 - CJK_BASE) as usize;
                fold.as_chunks_mut::<2>().0[i] = (ch as u16).to_le_bytes();
            }
        }
    }

    fold
}

// Mixed-script input may retain any of the original characters. At each
// changed position the only alternative is its conversion in *this*
// phrase. Pairs handled by the runtime fold are already identical here.
fn insert_mixed(keys: &mut BTreeMap<String, u32>, source: &str, target: &str, offset: u32) {
    let mut mixed = vec![source.to_owned()];
    for ((i, s), t) in source.char_indices().zip(target.chars()) {
        if s != t {
            for j in 0..mixed.len() {
                let mut word = mixed[j].clone();
                word.replace_range(i..i + s.len_utf8(), t.encode_utf8(&mut [0; 4]));
                mixed.push(word);
            }
        }
    }
    for key in mixed {
        keys.entry(key).or_insert(offset);
    }
}

fn has_reading(chars: &DATrie<'_>, ch: char, reading: u16) -> bool {
    chars
        .exact_match(ch.encode_utf8(&mut [0; 4]).as_bytes())
        .is_some_and(|value| {
            chars
                .get_phrase_pinyin_indices(value, usize::MAX)
                .contains(&reading)
        })
}

fn fold_key(table: &[u8], text: &str) -> String {
    text.chars()
        .map(|c| char::from_u32(prefix::fold(table, c as u32)).unwrap())
        .collect()
}
