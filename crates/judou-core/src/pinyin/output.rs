//! Build the requested output type directly from the final reading.

use super::{PinyinOptions, PinyinStyle, format_syllable_with, tables};

/// Both Cow and PinyinSyllable can borrow a dictionary entry or own a
/// runtime-formatted syllable.
pub(super) trait Output: From<&'static str> + From<String> {}
impl Output for std::borrow::Cow<'static, str> {}
impl Output for super::PinyinSyllable<'static> {}

pub(super) struct Formatter<'a> {
    opts: &'a PinyinOptions,
    table: Option<&'static [&'static str]>,
    syllables: &'static [&'static str],
}

impl<'a> Formatter<'a> {
    pub(super) fn new(opts: &'a PinyinOptions, dict: &crate::dict::DictData) -> Self {
        let syllables = dict.syllables();
        let table = if opts.style == PinyinStyle::ToneMark && !opts.v_to_u {
            Some(syllables)
        } else {
            // A custom dictionary can have a shorter syllable list.
            tables::pick_table_if_baked(dict, opts)
                .map(|table| &table[..table.len().min(syllables.len())])
        };
        Self {
            opts,
            table,
            syllables,
        }
    }

    #[inline]
    pub(super) fn reading<T: Output>(&self, idx: u16) -> T {
        #[cold]
        fn invalid_index<T: Output>() -> T {
            T::from("?")
        }

        let table = self.table.unwrap_or(self.syllables);
        let Some(&syllable) = table.get(idx as usize) else {
            return invalid_index();
        };
        if self.table.is_some() {
            T::from(syllable)
        } else {
            T::from(format_syllable_with(syllable, self.opts))
        }
    }

    /// Unmapped CJK ("?") is formatted as a reading in number, initial
    /// and final styles, unlike punctuation and other passthrough text.
    pub(super) fn unknown<T: Output>(&self) -> T {
        if matches!(self.opts.style, PinyinStyle::ToneMark | PinyinStyle::Plain)
            && !self.opts.v_to_u
        {
            return T::from("?");
        }
        T::from(format_syllable_with("?", self.opts))
    }
}

/// Each byte is a complete UTF-8 string, including NUL.
pub(super) static ASCII: [&str; 128] = {
    const BYTES: [u8; 128] = {
        let mut bytes = [0; 128];
        let mut i = 0;
        while i < bytes.len() {
            bytes[i] = i as u8;
            i += 1;
        }
        bytes
    };
    let mut out = [""; 128];
    let mut i = 0;
    while i < out.len() {
        let byte = BYTES.split_at(i).1.split_at(1).0;
        out[i] = match std::str::from_utf8(byte) {
            Ok(s) => s,
            Err(_) => unreachable!(),
        };
        i += 1;
    }
    out
};

/// Borrow common punctuation as well as ASCII. The public result has a
/// static lifetime, so arbitrary passthrough characters need owned storage.
pub(super) fn passthrough<T: Output>(ch: char) -> T {
    T::from(match ch {
        '\0'..='\x7f' => ASCII[ch as usize],
        '，' => "，",
        '。' => "。",
        '、' => "、",
        '；' => "；",
        '：' => "：",
        '！' => "！",
        '？' => "？",
        '“' => "“",
        '”' => "”",
        '（' => "（",
        '）' => "）",
        '《' => "《",
        '》' => "》",
        '…' => "…",
        '—' => "—",
        _ => return T::from(ch.to_string()),
    })
}
