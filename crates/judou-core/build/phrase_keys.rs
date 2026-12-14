//! Compile spellings for the built-in pinyin phrase dictionary.

use super::{CJK_BASE, CJK_TABLE_LEN, ConvertResult, PHRASE_FLAG, prefix};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::{fs, path::Path};

type Entries = Vec<(Vec<u8>, Vec<u8>)>;

pub(super) fn build(
    path: &Path,
    literals: &BTreeMap<&str, u32>,
    ts: &ConvertResult,
) -> (Entries, Vec<u8>) {
    // Character-level T->S is usually enough. Where a conversion phrase says
    // otherwise (彷彿 -> 仿佛, 重覆 -> 重复), retain that exact spelling too.
    let mut aliases = Vec::new();
    for direction in ["ts", "st"] {
        let file = path.join(format!("convert/{direction}_phrases.txt"));
        let data = fs::read_to_string(file).unwrap();
        for line in data.lines() {
            let mut fields = line.split_whitespace();
            let (Some(from), Some(to)) = (fields.next(), fields.next()) else {
                continue;
            };
            let (s, t) = if direction == "ts" {
                (to, from)
            } else {
                (from, to)
            };
            if s != t
                && let Some(&offset) = literals.get(s)
                && s.chars().count() == t.chars().count()
            {
                aliases.push((s.to_owned(), t.to_owned(), offset));
            }
        }
    }

    // Do not collapse spellings distinguished by the source dictionary:
    // 兢兢乾乾 has its own reading, distinct from 兢兢干干.
    let mut distinct: HashSet<char> = literals.keys().flat_map(|key| key.chars()).collect();
    let mut mappings = Vec::new();
    let mut fold = Vec::with_capacity(CJK_TABLE_LEN * 2);
    for (i, &bytes) in ts.char_table.as_chunks::<4>().0.iter().enumerate() {
        let cp = i as u32 + CJK_BASE;
        let mapped = u32::from_le_bytes(bytes) & !PHRASE_FLAG;
        let mut target = cp;
        if (CJK_BASE..CJK_BASE + CJK_TABLE_LEN as u32).contains(&mapped) && mapped != cp {
            let ch = char::from_u32(cp).unwrap();
            mappings.push((i, ch, char::from_u32(mapped).unwrap()));
            if !distinct.contains(&ch) {
                target = mapped;
            }
        }
        fold.extend_from_slice(&(target as u16).to_le_bytes());
    }

    // Protect spellings that would fold to a different literal (彷彿 to
    // 彷佛 instead of 仿佛), or invent a Simplified key by applying the
    // wrong fallback (計畫 to 计画 instead of 计划).
    for (s, t, _) in &aliases {
        let key = fold_key(&fold, t);
        if &key != s && literals.contains_key(key.as_str()) {
            distinct.extend(t.chars());
        }
        for ((src, dst), mapped) in t.chars().zip(s.chars()).zip(key.chars()) {
            if mapped != dst && mapped != src {
                distinct.insert(src);
            }
        }
    }
    let mut variants: HashMap<char, Vec<char>> = HashMap::new();
    for (i, ch, target) in mappings {
        if distinct.contains(&ch) {
            fold[2 * i..2 * i + 2].copy_from_slice(&(ch as u16).to_le_bytes());
            variants.entry(target).or_default().push(ch);
        }
    }

    // First spelling wins: literal reading, explicit conversion, then
    // character alternatives. All spellings share the original payload.
    let mut keys: BTreeMap<String, u32> =
        literals.iter().map(|(&k, &v)| (k.to_owned(), v)).collect();
    for (_, t, offset) in aliases {
        keys.entry(fold_key(&fold, &t)).or_insert(offset);
    }
    for (&key, &offset) in literals {
        if key.chars().any(|ch| variants.contains_key(&ch)) {
            expand(&mut keys, &variants, &mut String::new(), key, offset);
        }
    }
    let entries = keys
        .into_iter()
        .map(|(k, v)| (k.into_bytes(), v.to_le_bytes().to_vec()))
        .collect();
    (entries, fold)
}

fn fold_key(table: &[u8], text: &str) -> String {
    text.chars()
        .map(|c| char::from_u32(prefix::fold(table, c as u32)).unwrap())
        .collect()
}

fn expand(
    keys: &mut BTreeMap<String, u32>,
    variants: &HashMap<char, Vec<char>>,
    prefix: &mut String,
    rest: &str,
    offset: u32,
) {
    let Some(c) = rest.chars().next() else {
        keys.entry(prefix.clone()).or_insert(offset);
        return;
    };
    for ch in std::iter::once(&c).chain(variants.get(&c).into_iter().flatten()) {
        prefix.push(*ch);
        expand(keys, variants, prefix, &rest[c.len_utf8()..], offset);
        prefix.pop();
    }
}
