// crates/judou-core/src/pipeline.rs

//! Fused pipeline coordinator.
//!
//! Chains segmentation, T/S conversion, and pinyin lookup into a
//! single builder pattern. Each operation is optional.

use core::ops::Range;

use crate::convert::{ConvertDirection, Converter};
use crate::dict::DictData;
use crate::pinyin::{PinyinConverter, PinyinStyle};
use crate::segment::{SegmentMode, Segmenter};

/// Configuration for the pipeline builder.
#[derive(Clone, Debug)]
struct PipelineConfig {
    segment: Option<SegmentMode>,
    to_simplified: bool,
    to_traditional: bool,
    pinyin: Option<PinyinStyle>,
}

/// Builder for composing multiple operations into a single pipeline.
pub struct PipelineBuilder<'a> {
    dict: &'a DictData,
    input: &'a str,
    config: PipelineConfig,
}

impl<'a> PipelineBuilder<'a> {
    pub(crate) fn new(dict: &'a DictData, input: &'a str) -> Self {
        Self {
            dict,
            input,
            config: PipelineConfig {
                segment: None,
                to_simplified: false,
                to_traditional: false,
                pinyin: None,
            },
        }
    }

    /// Enable segmentation with the given mode.
    pub fn segment(mut self, mode: SegmentMode) -> Self {
        self.config.segment = Some(mode);
        self
    }

    /// Enable Traditional-to-Simplified conversion.
    pub fn to_simplified(mut self) -> Self {
        self.config.to_simplified = true;
        self
    }

    /// Enable Simplified-to-Traditional conversion.
    pub fn to_traditional(mut self) -> Self {
        self.config.to_traditional = true;
        self
    }

    /// Enable pinyin conversion with the given style.
    pub fn pinyin(mut self, style: PinyinStyle) -> Self {
        self.config.pinyin = Some(style);
        self
    }

    /// Execute all configured operations and return the result.
    pub fn run(self) -> PipelineResult<'a> {
        let input = self.input;
        let dict = self.dict;
        let config = &self.config;

        // Phase 1: Segmentation (optional).
        let segments: Option<Vec<Range<usize>>> = config.segment.map(|mode| {
            let mut segmenter = Segmenter::new(dict);
            segmenter.segment(input, mode).to_vec()
        });

        // Phase 2: Conversion (optional).
        let converted: Option<String> = if config.to_simplified {
            Some(Converter::new(dict, ConvertDirection::ToSimplified).convert(input))
        } else if config.to_traditional {
            Some(Converter::new(dict, ConvertDirection::ToTraditional).convert(input))
        } else {
            None
        };

        // Phase 3: Pinyin (optional).
        let pinyin: Option<Vec<String>> = config
            .pinyin
            .map(|style| PinyinConverter::new(dict).convert(input, style));

        PipelineResult {
            input,
            segments,
            converted,
            pinyin,
            pinyin_style: config.pinyin,
        }
    }
}

/// The result of a fused pipeline execution.
///
/// Each field is `Some` only if the corresponding operation was requested.
#[derive(Clone, Debug)]
pub struct PipelineResult<'a> {
    input: &'a str,
    segments: Option<Vec<Range<usize>>>,
    converted: Option<String>,
    pinyin: Option<Vec<String>>,
    pinyin_style: Option<PinyinStyle>,
}

impl<'a> PipelineResult<'a> {
    /// Returns word-boundary byte ranges if segmentation was requested.
    pub fn segments(&self) -> Option<&[Range<usize>]> {
        self.segments.as_deref()
    }

    /// Returns segment string slices derived from byte ranges.
    pub fn segment_strs(&self) -> Option<Vec<&str>> {
        self.segments
            .as_ref()
            .map(|ranges| ranges.iter().map(|r| &self.input[r.clone()]).collect())
    }

    /// Returns the converted text if conversion was requested.
    pub fn converted(&self) -> Option<&str> {
        self.converted.as_deref()
    }

    /// Returns pinyin strings if pinyin was requested.
    pub fn pinyin(&self) -> Option<&[String]> {
        self.pinyin.as_deref()
    }

    /// Returns the pinyin style used, if pinyin was requested.
    pub fn pinyin_style(&self) -> Option<PinyinStyle> {
        self.pinyin_style
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_matches_standalone_segment() {
        let dict = DictData::global();
        let input = "我们喜欢北京烤鸭";

        let mut seg = Segmenter::new(dict);
        let standalone: Vec<Range<usize>> = seg.segment(input, SegmentMode::Dag).to_vec();

        let result = PipelineBuilder::new(dict, input)
            .segment(SegmentMode::Dag)
            .run();

        assert_eq!(result.segments().unwrap(), &standalone[..]);
    }

    #[test]
    fn fused_matches_standalone_convert() {
        let dict = DictData::global();
        let input = "記憶體容量";

        let standalone = Converter::new(dict, ConvertDirection::ToSimplified).convert(input);

        let result = PipelineBuilder::new(dict, input).to_simplified().run();

        assert_eq!(result.converted().unwrap(), standalone.as_str());
    }

    #[test]
    fn fused_matches_standalone_pinyin() {
        let dict = DictData::global();
        let input = "中国人";

        let pc = PinyinConverter::new(dict);
        let standalone = pc.convert(input, PinyinStyle::ToneMark);

        let result = PipelineBuilder::new(dict, input)
            .pinyin(PinyinStyle::ToneMark)
            .run();

        assert_eq!(result.pinyin().unwrap(), &standalone[..]);
    }

    #[test]
    fn partial_pipeline_returns_none_for_unused() {
        let dict = DictData::global();
        let input = "测试文本";

        let result = PipelineBuilder::new(dict, input)
            .segment(SegmentMode::Dag)
            .run();

        assert!(result.segments().is_some());
        assert!(result.converted().is_none());
        assert!(result.pinyin().is_none());
    }

    #[test]
    fn full_pipeline_populates_all_fields() {
        let dict = DictData::global();
        let input = "我們喜歡聽音樂";

        let result = PipelineBuilder::new(dict, input)
            .segment(SegmentMode::Dag)
            .to_simplified()
            .pinyin(PinyinStyle::ToneMark)
            .run();

        assert!(result.segments().is_some());
        assert!(result.converted().is_some());
        assert!(result.pinyin().is_some());
    }

    #[test]
    fn empty_input_produces_empty_results() {
        let dict = DictData::global();

        let result = PipelineBuilder::new(dict, "")
            .segment(SegmentMode::Dag)
            .to_simplified()
            .pinyin(PinyinStyle::ToneMark)
            .run();

        assert_eq!(result.segments().unwrap().len(), 0);
        assert_eq!(result.converted().unwrap(), "");
        assert_eq!(result.pinyin().unwrap().len(), 0);
    }

    #[test]
    fn segment_strs_returns_correct_slices() {
        let dict = DictData::global();
        let input = "我们喜欢北京";

        let result = PipelineBuilder::new(dict, input)
            .segment(SegmentMode::Dag)
            .run();

        if let Some(strs) = result.segment_strs() {
            let joined: String = strs.into_iter().collect();
            assert_eq!(joined, input);
        }
    }

    #[test]
    fn pipeline_result_clone_and_debug() {
        let dict = DictData::global();
        let result = PipelineBuilder::new(dict, "测试")
            .segment(SegmentMode::Dag)
            .run();
        let cloned = result.clone();
        assert_eq!(result.segments(), cloned.segments());
        let debug = format!("{:?}", result);
        assert!(!debug.is_empty());
    }
}
