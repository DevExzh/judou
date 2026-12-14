//! Expand each character independently, without tone sandhi.

use super::{
    CJK_BASE, CJK_LIMIT, POLYPHONIC, PinyinConverter, PinyinOptions,
    output::{ASCII, Formatter, Output, passthrough},
};

pub(super) fn convert<T: Output>(
    conv: &PinyinConverter<'_>,
    input: &str,
    opts: &PinyinOptions,
) -> Vec<Vec<T>> {
    let dict = conv.dict;
    let format = Formatter::new(opts, dict);
    let starters = conv.phrase_starters();
    let mut result = Vec::with_capacity(input.chars().count());
    let bytes = input.as_bytes();
    for (pos, ch) in input.char_indices() {
        if ch.is_ascii() {
            result.push(vec![T::from(ASCII[ch as usize])]);
            continue;
        }
        let cp = ch as u32;
        let cjk = (CJK_BASE..CJK_LIMIT).contains(&cp);
        let off = cp.wrapping_sub(CJK_BASE) as usize;
        if cjk && dict.pinyin_char_table[off] != POLYPHONIC {
            result.push(vec![format.reading(dict.pinyin_char_table[off])]);
            continue;
        }

        // The char trie stores all readings in dictionary order as the
        // same length-prefixed LE indices as a phrase. Borrow that slice
        // directly, avoiding both a binary search and an intermediate row.
        let tail = &bytes[pos..];
        if let Some(value) = dict.pinyin_char_trie.exact_match(&tail[..ch.len_utf8()])
            && let Some(indices) = dict
                .pinyin_char_trie
                .phrase_pinyin_indices_bytes(value, usize::MAX)
            && !indices.is_empty()
        {
            // Legacy heteronym formatting applies only to these ranges.
            // Private-use characters can have unformatted dictionary readings.
            let styled = cjk || matches!(cp, 0x3400..0x4DC0 | 0x20000..0x30000 | 0x3007);
            let row = indices
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| {
                    let idx = u16::from_le_bytes(pair);
                    if styled {
                        format.reading(idx)
                    } else {
                        T::from(dict.syllables.get(idx as usize).copied().unwrap_or("?"))
                    }
                })
                .collect();
            result.push(row);
        } else if cjk {
            // A phrase may supply a missing reading, but never consume
            // the following positions in heteronym mode.
            let reading = if starters[off / 64] & (1 << (off % 64)) != 0
                && let Some((_, value)) = dict.pinyin_phrase_trie.longest_prefix_match(tail)
                && let Some(idx) = dict.pinyin_phrase_trie.get_first_pinyin_index(value)
            {
                format.reading(idx)
            } else {
                format.unknown()
            };
            result.push(vec![reading]);
        } else if matches!(cp, 0x3400..0x4DC0 | 0x20000..0x30000 | 0x3007) {
            // Unknown extension characters were passed through the runtime
            // formatter by convert_heteronym_with.
            result.push(vec![T::from(super::format_syllable_with(
                &input[pos..pos + ch.len_utf8()],
                opts,
            ))]);
        } else {
            result.push(vec![passthrough(ch)]);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PinyinStyle;
    use crate::dict::DictData;
    use std::borrow::Cow;

    #[test]
    fn all_readings_borrow_in_dictionary_order() {
        let dict = DictData::global();
        let conv = PinyinConverter::new(dict);
        let opts = PinyinOptions::with_style(PinyinStyle::ToneNumber);
        let rows = conv.convert_heteronym_with("重㐤A，", &opts);
        assert!(rows.iter().flatten().all(|s| matches!(s, Cow::Borrowed(_))));
        for (row, ch) in rows.iter().zip(['重', '㐤']) {
            let expected: Vec<_> = dict
                .heteronym_indices(ch as u32)
                .iter()
                .map(|&idx| {
                    super::super::format_syllable_with(dict.syllables()[idx as usize], &opts)
                })
                .collect();
            assert_eq!(row, &expected);
        }
    }

    #[test]
    fn private_use_and_unmapped_extensions_keep_legacy_formatting() {
        let conv = PinyinConverter::new(DictData::global());
        let opts = PinyinOptions::with_style(PinyinStyle::ToneNumber);
        let rows = conv.convert_heteronym_with("\u{e816}𠀁", &opts);
        assert_eq!(rows[0], ["zuǒ", "yǒu"]);
        assert_eq!(rows[1], ["𠀁5"]);
    }
}
