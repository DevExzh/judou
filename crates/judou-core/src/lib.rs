//! judou (句读) -- high-performance Chinese text processing.
//!
//! # Quick Start
//!
//! ```
//! use judou_core::{Judou, PinyinStyle, SegmentMode};
//!
//! let ju = Judou::new();
//!
//! let words = ju.segment("我们喜欢北京烤鸭", SegmentMode::Dag);
//! let simplified = ju.to_simplified("記憶體容量");
//! let pinyin = ju.pinyin("中国人", PinyinStyle::ToneMark);
//! ```

pub mod convert;
pub mod dict;
pub mod pinyin;
pub mod pipeline;
pub mod segment;
pub mod simd;
pub mod trie;

pub use convert::{
    ConvertDirection,
    chain::{ConvertChain, ConvertStep},
};
pub use pinyin::{PinyinOptions, PinyinStyle, PinyinSyllable};
pub use pipeline::{PipelineBuilder, PipelineResult};
pub use segment::{SegmentMode, SegmentOptions, Token};

use convert::Converter;
use dict::DictData;
use pinyin::PinyinConverter;
use segment::Segmenter;

use std::sync::Mutex;

/// Top-level handle for all judou operations.
///
/// `Judou` is cheaply constructible and holds only `&'static` references
/// to the embedded dictionary data plus a cached `Segmenter` behind a
/// `Mutex` to avoid per-call HMM allocation (~640 KB). It is `Send + Sync`
/// and can be shared freely across threads.
pub struct Judou {
    dict: &'static DictData,
    /// Cached segmenter to avoid re-allocating HMM flat emission tables
    /// (~640 KB) on every call. Wrapped in a Mutex for thread safety.
    segmenter: Mutex<Segmenter<'static>>,
}

// Judou is auto Send+Sync: &'static DictData is Sync (all fields are
// immutable slices/arrays), and Mutex<Segmenter<'static>> is Send+Sync
// when Segmenter is Send (it only contains Vecs and &'static refs).
// We static-assert this rather than using `unsafe impl`.
const _: () = {
    fn _assert_send_sync<T: Send + Sync>() {}
    fn _check() {
        _assert_send_sync::<Judou>();
    }
};

impl Judou {
    /// Creates a new `Judou` instance.
    pub fn new() -> Self {
        let dict = DictData::global();
        Self {
            dict,
            segmenter: Mutex::new(Segmenter::new(dict)),
        }
    }

    /// Segment `input` into words and return string slices.
    pub fn segment<'a>(&self, input: &'a str, mode: SegmentMode) -> Vec<&'a str> {
        let mut segmenter = self.segmenter.lock().unwrap_or_else(|e| e.into_inner());
        segmenter.segment_str(input, mode)
    }

    /// Segment `input` honouring the given [`SegmentOptions`], returning
    /// string slices into the original input.
    pub fn segment_with<'a>(&self, input: &'a str, opts: &SegmentOptions) -> Vec<&'a str> {
        let mut segmenter = self.segmenter.lock().unwrap_or_else(|e| e.into_inner());
        segmenter.segment_str_with(input, opts)
    }

    /// Segment `input` and return [`Token`]s with byte offsets into the
    /// original input.
    pub fn tokenize<'a>(&self, input: &'a str, mode: SegmentMode) -> Vec<Token<'a>> {
        let opts = SegmentOptions {
            mode,
            use_hmm: true,
        };
        self.tokenize_with(input, &opts)
    }

    /// Segment `input` honouring [`SegmentOptions`] and return [`Token`]s
    /// with byte offsets into the original input.
    pub fn tokenize_with<'a>(&self, input: &'a str, opts: &SegmentOptions) -> Vec<Token<'a>> {
        let mut segmenter = self.segmenter.lock().unwrap_or_else(|e| e.into_inner());
        segmenter
            .segment_with(input, opts)
            .iter()
            .map(|r| Token {
                text: &input[r.start..r.end],
                start: r.start,
                end: r.end,
            })
            .collect()
    }

    /// Convert Traditional Chinese text to Simplified Chinese.
    pub fn to_simplified(&self, input: &str) -> String {
        Converter::new(self.dict, ConvertDirection::ToSimplified).convert(input)
    }

    /// Convert Simplified Chinese text to Traditional Chinese.
    pub fn to_traditional(&self, input: &str) -> String {
        Converter::new(self.dict, ConvertDirection::ToTraditional).convert(input)
    }

    /// Convert Chinese text to pinyin with the given style.
    pub fn pinyin(&self, input: &str, style: PinyinStyle) -> Vec<String> {
        self.pinyin_ref(input, style)
            .into_iter()
            .map(PinyinSyllable::into_owned)
            .collect()
    }

    /// Convert Chinese text to pinyin using the given [`PinyinOptions`].
    pub fn pinyin_with(&self, input: &str, opts: &PinyinOptions) -> Vec<String> {
        self.pinyin_ref_with(input, opts)
            .into_iter()
            .map(PinyinSyllable::into_owned)
            .collect()
    }

    /// Convert Chinese text to pinyin, returning all possible readings
    /// for polyphonic characters. Always returns ToneMark-style readings;
    /// use [`Self::pinyin_heteronym_with`] to honour a [`PinyinOptions`].
    pub fn pinyin_heteronym(&self, input: &str) -> Vec<Vec<String>> {
        self.pinyin_heteronym_ref(input)
            .into_iter()
            .map(|row| row.into_iter().map(PinyinSyllable::into_owned).collect())
            .collect()
    }

    /// Heteronym mode honouring [`PinyinOptions`] (notably `opts.style`).
    pub fn pinyin_heteronym_with(&self, input: &str, opts: &PinyinOptions) -> Vec<Vec<String>> {
        self.pinyin_heteronym_ref_with(input, opts)
            .into_iter()
            .map(|row| row.into_iter().map(PinyinSyllable::into_owned).collect())
            .collect()
    }

    /// Convert Chinese text to pinyin, borrowing syllable strings from
    /// the embedded dictionary for `ToneMark` style (zero allocation
    /// per syllable in the common case).
    pub fn pinyin_ref(&self, input: &str, style: PinyinStyle) -> Vec<PinyinSyllable<'static>> {
        PinyinConverter::new(self.dict).convert_ref(input, style)
    }

    /// Convert Chinese text to pinyin honouring [`PinyinOptions`],
    /// borrowing from the embedded dictionary when possible.
    pub fn pinyin_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<PinyinSyllable<'static>> {
        PinyinConverter::new(self.dict).convert_ref_with(input, opts)
    }

    /// Heteronym mode returning borrowed syllables where possible.
    pub fn pinyin_heteronym_ref(&self, input: &str) -> Vec<Vec<PinyinSyllable<'static>>> {
        PinyinConverter::new(self.dict).convert_heteronym_ref(input)
    }

    /// Heteronym mode honouring [`PinyinOptions`], borrowing syllables
    /// from the embedded dictionary when possible.
    pub fn pinyin_heteronym_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<Vec<PinyinSyllable<'static>>> {
        PinyinConverter::new(self.dict).convert_heteronym_ref_with(input, opts)
    }

    /// Start building a fused pipeline.
    pub fn pipeline<'a>(&'a self, input: &'a str) -> PipelineBuilder<'a> {
        PipelineBuilder::new(self.dict, input).with_segmenter(&self.segmenter)
    }

    /// Build a fresh [`ConvertChain`] of conversion steps over the loaded
    /// dictionary. Callers push [`ConvertStep::for_direction`] values and
    /// then call `.convert(input)`.
    pub fn convert_chain(&self) -> ConvertChain<'_> {
        ConvertChain::new()
    }

    /// Build a single-step [`ConvertStep`] for the given direction over the
    /// loaded dictionary. Use this with [`Self::convert_chain`] to compose
    /// multi-step conversions.
    pub fn convert_step(&self, direction: ConvertDirection) -> ConvertStep<'_> {
        ConvertStep::for_direction(self.dict, direction)
    }
}

impl Default for Judou {
    fn default() -> Self {
        Self::new()
    }
}
