// crates/judou-core/src/pinyin/mod.rs

//! Pinyin conversion module.
//!
//! Converts CJK characters to their pinyin (romanized) readings. Two
//! code paths are used:
//!
//! 1. **Flat table fast path** (~85% of chars): a `[u16; 0x5200]` table
//!    maps `(codepoint - CJK_BASE)` to a syllable index. Non-polyphonic
//!    characters are resolved in O(1).
//!
//! 2. **Phrase trie slow path** (~15%): polyphonic characters (flat table
//!    value `0xFFFF`) are disambiguated by context using a longest-prefix
//!    match on the pinyin phrase trie.
//!
//! This module file is the top-level dispatcher. The conversion hot
//! loops live in [`gather`]; the runtime formatter lives in [`format`];
//! the (`不` / `一`) tone-sandhi pass lives in [`sandhi`]; the heteronym
//! hot loop lives in [`heteronym`]; the [`PinyinSyllable`] view lives in
//! [`syllable`]; the static-dispatch `(style, flags) -> &'static [...]`
//! lookup lives in [`tables`].

pub mod syllable;
pub use syllable::PinyinSyllable;

pub(crate) mod tables;

pub mod gather;

pub(crate) mod tonemark_borrowed;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod plain_borrowed_scalar;
#[cfg(feature = "test-hooks")]
pub mod plain_borrowed_scalar;

// Task 3.4: AVX2 variant of `convert_plain_borrowed`, defined standalone
// here. Task 3.6 wires the runtime dispatcher that selects between
// scalar / AVX2 / AVX-512 at `convert_with` entry.
#[cfg(all(target_arch = "x86_64", not(feature = "test-hooks")))]
pub(crate) mod plain_borrowed_avx2;
#[cfg(all(target_arch = "x86_64", feature = "test-hooks"))]
pub mod plain_borrowed_avx2;

// Task 3.5: AVX-512 widened (32 char/iter) variant. Feature-gated via
// `plain-avx512` (default OFF — AVX-512 adoption is uneven on consumer
// Zen, spec §5.1). Like plain_borrowed_avx2, the module is defined
// standalone here; Task 3.6's runtime dispatcher wires it in.
#[cfg(all(
    target_arch = "x86_64",
    feature = "plain-avx512",
    not(feature = "test-hooks")
))]
pub(crate) mod plain_borrowed_avx512;
#[cfg(all(
    target_arch = "x86_64",
    feature = "plain-avx512",
    feature = "test-hooks"
))]
pub mod plain_borrowed_avx512;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod plain_tables;
#[cfg(feature = "test-hooks")]
pub mod plain_tables;

pub(crate) mod format;
pub use format::{format_syllable, format_syllable_with};

pub(crate) mod heteronym;

mod sandhi;

pub(crate) mod plain_cow_writer;

pub(crate) mod plain_borrowed;

pub(crate) mod pool;

use std::borrow::Cow;
use std::cell::RefCell;

use crate::dict::DictData;
use crate::trie::DATrie;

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
/// static data and allocates only a small `Vec<&str>` for syllable
/// references.
pub struct PinyinConverter<'a> {
    pub(super) flat_table: &'a [u16; 0x5200],
    pub(super) phrase_trie: &'a DATrie<'static>,
    pub(super) char_trie: &'a DATrie<'static>,
    pub(super) syllables: &'static [&'static str],
    pub(super) syllable_refs: &'static [&'static str],
    #[allow(dead_code)]
    pub(super) scratch: RefCell<Scratch>,
    pub(super) plain_fn: plain_borrowed::PlainFn,
}

impl<'a> PinyinConverter<'a> {
    /// Create a pinyin converter from dictionary data.
    pub fn new(dict: &'a DictData) -> Self {
        let syllables = dict.syllables();
        // Force sandhi lookup tables off the hot path into construction.
        let _ = sandhi::sandhi_map();
        let _ = sandhi::sandhi_yi_tone23();
        Self {
            flat_table: dict.pinyin_char_table(),
            phrase_trie: dict.pinyin_phrase_trie(),
            char_trie: dict.pinyin_char_trie(),
            syllables,
            syllable_refs: syllables,
            scratch: RefCell::new(Scratch::default()),
            plain_fn: plain_borrowed::select_plain_fn(),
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
    /// static dictionary blob (zero per-syllable allocation); non-CJK
    /// passthrough characters are `Cow::Owned`.
    pub fn convert(&self, input: &str, style: PinyinStyle) -> Vec<Cow<'static, str>> {
        gather::convert(self, input, style)
    }

    /// Convert input text to pinyin using the given [`PinyinOptions`].
    ///
    /// Same return-type note as [`Self::convert`]: CJK syllables are
    /// `Cow::Borrowed` from the static blob.
    pub fn convert_with(&self, input: &str, opts: &PinyinOptions) -> Vec<Cow<'static, str>> {
        // Stage 2 (spec §5.2): scalar direct-gather for Plain under default flags.
        // All other style/flag combos stay on the Task-B/G tone-mark path below.
        if opts.style == PinyinStyle::Plain && !opts.v_to_u {
            return (self.plain_fn)(self, input);
        }
        let (tone_mark_result, has_pinyin, sandhi_indices) = gather::convert_raw(self, input);
        if opts.style == PinyinStyle::ToneMark && !opts.v_to_u {
            return tone_mark_result;
        }
        // Task G: wire `pick_table_if_baked` into the options-aware
        // owned path so every style (including Bopomofo/BopomofoFirst)
        // with a pre-baked blob hits a single `&'static [&'static str]`
        // lookup instead of the runtime `format_syllable_with`. For
        // option combinations that are not baked (e.g.
        // `ToneNumberInline + v_to_u=true`) we keep the runtime
        // formatter for correctness.
        if let Some(table) = tables::pick_table_if_baked(opts) {
            tone_mark_result
                .iter()
                .zip(has_pinyin.iter())
                .zip(sandhi_indices.iter())
                .map(|((s, &is_pinyin), &idx)| -> Cow<'static, str> {
                    if is_pinyin && idx != SANDHI_SENTINEL {
                        Cow::Borrowed(table[idx as usize])
                    } else if is_pinyin {
                        Cow::Owned(format_syllable_with(s, opts))
                    } else {
                        s.clone()
                    }
                })
                .collect()
        } else {
            tone_mark_result
                .iter()
                .zip(has_pinyin.iter())
                .map(|(s, &is_pinyin)| -> Cow<'static, str> {
                    if is_pinyin {
                        Cow::Owned(format_syllable_with(s, opts))
                    } else {
                        s.clone()
                    }
                })
                .collect()
        }
    }

    /// Convert input text to pinyin, returning all possible readings for
    /// each polyphonic character (heteronym mode).
    pub fn convert_heteronym(&self, input: &str) -> Vec<Vec<Cow<'static, str>>> {
        heteronym::convert_heteronym(self, input)
    }

    /// Heteronym mode honouring [`PinyinOptions`].
    pub fn convert_heteronym_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<Vec<Cow<'static, str>>> {
        heteronym::convert_heteronym_with(self, input, opts)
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
        if matches!(opts.style, PinyinStyle::ToneMark) && !opts.v_to_u {
            tonemark_borrowed::convert_tonemark_borrowed(self, input)
        } else if matches!(opts.style, PinyinStyle::Plain) && !opts.v_to_u {
            (self.plain_fn)(self, input)
                .into_iter()
                .map(|c| match c {
                    Cow::Borrowed(s) => PinyinSyllable::borrowed(s),
                    Cow::Owned(s) => PinyinSyllable::owned(s),
                })
                .collect()
        } else {
            self.convert_with(input, opts)
                .into_iter()
                .map(|c| match c {
                    Cow::Borrowed(s) => PinyinSyllable::borrowed(s),
                    Cow::Owned(s) => PinyinSyllable::owned(s),
                })
                .collect()
        }
    }

    /// Heteronym mode returning borrowed syllables.
    pub fn convert_heteronym_ref(&self, input: &str) -> Vec<Vec<PinyinSyllable<'static>>> {
        heteronym::convert_heteronym_tonemark_borrowed(self, input)
    }

    /// Heteronym mode with options.
    pub fn convert_heteronym_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<Vec<PinyinSyllable<'static>>> {
        if matches!(opts.style, PinyinStyle::ToneMark) && !opts.v_to_u {
            heteronym::convert_heteronym_tonemark_borrowed(self, input)
        } else {
            self.convert_heteronym_with(input, opts)
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|c| match c {
                            Cow::Borrowed(s) => PinyinSyllable::borrowed(s),
                            Cow::Owned(s) => PinyinSyllable::owned(s),
                        })
                        .collect()
                })
                .collect()
        }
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
