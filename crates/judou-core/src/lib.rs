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

pub use convert::ConvertDirection;
pub use pinyin::PinyinStyle;
pub use pipeline::{PipelineBuilder, PipelineResult};
pub use segment::SegmentMode;

use convert::Converter;
use dict::DictData;
use pinyin::PinyinConverter;
use segment::Segmenter;

/// Top-level handle for all judou operations.
///
/// `Judou` is cheaply constructible and holds only `&'static` references
/// to the embedded dictionary data. It is `Send + Sync` and can be shared
/// freely across threads.
pub struct Judou {
    dict: &'static DictData,
}

// SAFETY: Judou contains only &'static references.
unsafe impl Send for Judou {}
unsafe impl Sync for Judou {}

impl Judou {
    /// Creates a new `Judou` instance.
    pub fn new() -> Self {
        Self {
            dict: DictData::global(),
        }
    }

    /// Segment `input` into words and return string slices.
    pub fn segment<'a>(&self, input: &'a str, mode: SegmentMode) -> Vec<&'a str> {
        let mut segmenter = Segmenter::new(self.dict);
        segmenter.segment_str(input, mode)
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
        PinyinConverter::new(self.dict).convert(input, style)
    }

    /// Convert Chinese text to pinyin, returning all possible readings
    /// for polyphonic characters.
    pub fn pinyin_heteronym(&self, input: &str) -> Vec<Vec<String>> {
        PinyinConverter::new(self.dict).convert_heteronym(input)
    }

    /// Start building a fused pipeline.
    pub fn pipeline<'a>(&'a self, input: &'a str) -> PipelineBuilder<'a> {
        PipelineBuilder::new(self.dict, input)
    }
}

impl Default for Judou {
    fn default() -> Self {
        Self::new()
    }
}
