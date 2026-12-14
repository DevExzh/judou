// crates/judou-core/src/pinyin/mod.rs

//! Pinyin conversion module.
//!
//! All styles resolve phrase readings before applying sandhi and formatting.
//! Heteronym conversion instead expands each character independently.

pub mod syllable;
pub use syllable::PinyinSyllable;

pub(crate) mod tables;

pub mod gather;

mod backend;

// Keep explicit backends available for cross-architecture parity tests.
#[cfg(all(target_arch = "x86_64", feature = "test-hooks"))]
pub mod plain_borrowed_avx2;
#[cfg(all(
    target_arch = "x86_64",
    feature = "plain-avx512",
    feature = "test-hooks"
))]
pub mod plain_borrowed_avx512;
#[cfg(feature = "test-hooks")]
pub mod plain_borrowed_scalar;
#[cfg(feature = "test-hooks")]
pub mod plain_tables;

pub(crate) mod format;
pub use format::{format_syllable, format_syllable_with};

pub(crate) mod heteronym;
mod output;

mod sandhi;

pub(crate) mod pool;

use std::borrow::Cow;
use std::cell::RefCell;

use crate::dict::DictData;

use gather::Scratch;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// First codepoint in the CJK Unified Ideographs block (U+4E00).
pub(super) const CJK_BASE: u32 = 0x4E00;

/// One past the last codepoint covered by the flat table.
pub(super) const CJK_LIMIT: u32 = CJK_BASE + 0x5200;

/// Sentinel value in the flat table indicating a polyphonic character.
pub(super) const POLYPHONIC: u16 = 0xFFFF;

/// Sentinel syllable index used in the cross-run sandhi buffer for
/// slots that carry no tone-marked syllable. Re-exported as a local
/// alias for [`sandhi::ASCII_SENTINEL`].
pub(super) const SANDHI_SENTINEL: u16 = sandhi::ASCII_SENTINEL;

// ---------------------------------------------------------------------------
// PinyinStyle
// ---------------------------------------------------------------------------

/// The output style for pinyin syllables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PinyinStyle {
    /// Unicode tone marks on vowels (e.g., "zhong1" -> "zhōng").
    ToneMark,
    /// Tone number suffix (e.g., "zhong1").
    ToneNumber,
    /// Tone number inline immediately after the toned vowel (pypinyin TONE2).
    /// E.g., "zhōng" -> "zho1ng", "yuán" -> "yua2n". Neutral tone: no digit.
    ToneNumberInline,
    /// No tone information (e.g., "zhong").
    Plain,
    /// Only the initial consonant (e.g., "zh").
    Initial,
    /// Only the first letter (e.g., "z").
    FirstLetter,
    /// Only the final (yunmu), i.e. syllable minus the initial (e.g., "ōng").
    Final,
    /// Final (yunmu) with no tone (pypinyin FINALS). E.g., "zhōng" -> "ong".
    FinalPlain,
    /// Final with tone number suffix (pypinyin FINALS_TONE3). E.g., "zhōng" -> "ong1".
    FinalToneNumber,
    /// Bopomofo (注音) with tone mark suffix. E.g., "zhōng" -> "ㄓㄨㄥ".
    Bopomofo,
    /// First bopomofo letter only. E.g., "zhōng" -> "ㄓ".
    BopomofoFirst,
}

// ---------------------------------------------------------------------------
// PinyinOptions
// ---------------------------------------------------------------------------

/// Configuration for pinyin conversion, controlling ü representation,
/// neutral-tone suffixing, strict initials (pypinyin-compat), and
/// heteronym expansion. See [`PinyinConverter::convert_with`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PinyinOptions {
    /// Output style for each syllable. Default: [`PinyinStyle::ToneMark`].
    pub style: PinyinStyle,
    /// If `true`, `ü` is emitted as `u:` (pypinyin compatibility mode).
    pub v_to_u: bool,
    /// If `true`, neutral-tone syllables carry a `5` suffix in number
    /// styles. Default: `true`.
    pub neutral_tone_with_five: bool,
    /// If `true` (pypinyin strict), `y` and `w` are NOT treated as
    /// initials. Default: `false` (pinyin-pro-like behaviour).
    pub strict_initial: bool,
    /// Reserved for future use; currently honoured only by
    /// [`PinyinConverter::convert_heteronym_with`]. Default: `false`.
    pub heteronym: bool,
}

impl Default for PinyinOptions {
    fn default() -> Self {
        Self {
            style: PinyinStyle::ToneMark,
            v_to_u: false,
            neutral_tone_with_five: true,
            strict_initial: false,
            heteronym: false,
        }
    }
}

impl PinyinOptions {
    /// Shortcut: build options with just a style, all other fields
    /// defaulted.
    pub fn with_style(style: PinyinStyle) -> Self {
        Self {
            style,
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// PinyinConverter
// ---------------------------------------------------------------------------

/// Converts Chinese text to pinyin readings.
///
/// Holds references to the flat lookup table (fast path) and the phrase
/// trie (slow path). The struct is cheap to construct — it borrows
/// static data and reuses scratch space across conversions.
pub struct PinyinConverter<'a> {
    dict: &'a DictData,
    pub(super) scratch: RefCell<Scratch>,
    backend: backend::Backend,
}

impl<'a> PinyinConverter<'a> {
    /// Create a pinyin converter from dictionary data.
    ///
    /// ToneMark reads from the supplied dictionary's syllable list.
    /// The precomputed style and sandhi tables use the built-in syllable
    /// indices, so custom tries should preserve that numbering.
    pub fn new(dict: &'a DictData) -> Self {
        Self {
            dict,
            scratch: RefCell::new(Scratch::default()),
            backend: backend::Backend::detect(),
        }
    }

    /// Only the built-in trie is covered by the generated bitset. Allow
    /// every CJK position when a caller supplies a different dictionary.
    fn phrase_starters(&self) -> &'static [u64; crate::dict::CJK_TABLE_LEN / 64] {
        if self.dict.is_global() {
            self.dict.pinyin_phrase_starter_bitset()
        } else {
            &[u64::MAX; crate::dict::CJK_TABLE_LEN / 64]
        }
    }

    /// Return the minimum capacity of the two scratch buffers.
    #[cfg(test)]
    pub(crate) fn scratch_capacity(&self) -> usize {
        let s = self.scratch.borrow();
        s.codepoints.capacity().min(s.indices.capacity())
    }

    /// Test-only helper: manually reserve capacity in both scratch buffers.
    #[cfg(test)]
    pub(crate) fn scratch_reserve_for_test(&self, n: usize) {
        let mut s = self.scratch.borrow_mut();
        s.codepoints.reserve(n);
        s.indices.reserve(n);
    }

    /// Convert input text to pinyin, returning one syllable string per
    /// CJK character and passing through non-CJK characters unchanged.
    ///
    /// Returns `Vec<Cow<'static, str>>`: CJK syllables borrow from the
    /// static dictionary blob. ASCII and common punctuation are also borrowed.
    pub fn convert(&self, input: &str, style: PinyinStyle) -> Vec<Cow<'static, str>> {
        gather::convert(self, input, &PinyinOptions::with_style(style))
    }

    /// Convert input text to pinyin using the given [`PinyinOptions`].
    ///
    /// Same return-type note as [`Self::convert`]: CJK syllables are
    /// `Cow::Borrowed` from the static blob.
    pub fn convert_with(&self, input: &str, opts: &PinyinOptions) -> Vec<Cow<'static, str>> {
        gather::convert(self, input, opts)
    }

    /// Convert input text to pinyin, returning all possible readings for
    /// each polyphonic character (heteronym mode).
    pub fn convert_heteronym(&self, input: &str) -> Vec<Vec<Cow<'static, str>>> {
        heteronym::convert(self, input, &PinyinOptions::default())
    }

    /// Heteronym mode honouring [`PinyinOptions`].
    pub fn convert_heteronym_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<Vec<Cow<'static, str>>> {
        heteronym::convert(self, input, opts)
    }

    // -----------------------------------------------------------------------
    // Borrowed (`PinyinSyllable`) conversion surface
    // -----------------------------------------------------------------------

    /// Convert input to pinyin as borrowed syllables.
    pub fn convert_ref(&self, input: &str, style: PinyinStyle) -> Vec<PinyinSyllable<'static>> {
        let opts = PinyinOptions {
            style,
            ..PinyinOptions::default()
        };
        self.convert_ref_with(input, &opts)
    }

    /// Convert input to pinyin as borrowed syllables, honouring options.
    pub fn convert_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<PinyinSyllable<'static>> {
        gather::convert(self, input, opts)
    }

    /// Heteronym mode returning borrowed syllables.
    pub fn convert_heteronym_ref(&self, input: &str) -> Vec<Vec<PinyinSyllable<'static>>> {
        heteronym::convert(self, input, &PinyinOptions::default())
    }

    /// Heteronym mode with options.
    pub fn convert_heteronym_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<Vec<PinyinSyllable<'static>>> {
        heteronym::convert(self, input, opts)
    }

    /// Convert using pre-scanned chunks (pipeline fusion path).
    pub(crate) fn convert_prescan(
        &self,
        input: &str,
        chunks: &[crate::pipeline::InputChunk],
        codepoints: &[u32],
        style: PinyinStyle,
        word_boundaries: Option<&[core::ops::Range<usize>]>,
    ) -> Vec<Cow<'static, str>> {
        gather::convert_prescan(self, input, chunks, codepoints, style, word_boundaries)
    }
}

// ---------------------------------------------------------------------------
// Convenience functions
// ---------------------------------------------------------------------------

/// Convert Chinese text to pinyin with tone marks.
pub fn to_pinyin(dict: &DictData, input: &str) -> Vec<Cow<'static, str>> {
    PinyinConverter::new(dict).convert(input, PinyinStyle::ToneMark)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinyin_style_enum_construction() {
        let styles = [
            PinyinStyle::ToneMark,
            PinyinStyle::ToneNumber,
            PinyinStyle::Plain,
            PinyinStyle::Initial,
            PinyinStyle::FirstLetter,
            PinyinStyle::Final,
        ];
        assert_eq!(styles.len(), 6);
    }

    #[test]
    fn cjk_constants_are_correct() {
        assert_eq!(CJK_BASE, 0x4E00);
        assert_eq!(CJK_LIMIT, 0x4E00 + 0x5200);
        assert_eq!(POLYPHONIC, 0xFFFF);
    }

    #[test]
    fn non_cjk_passthrough_ascii() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert("Hello", PinyinStyle::ToneMark);
        assert_eq!(result, vec!["H", "e", "l", "l", "o"]);
    }

    #[test]
    fn to_pinyin_convenience_function() {
        let result = to_pinyin(DictData::global(), "\u{4E2D}");
        assert_eq!(result.len(), 1);
        assert!(!result[0].is_empty() && result[0] != "?");
    }
}
