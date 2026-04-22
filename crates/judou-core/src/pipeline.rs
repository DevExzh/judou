// crates/judou-core/src/pipeline.rs

//! Fused pipeline coordinator.
//!
//! Chains segmentation, T/S conversion, and pinyin lookup into a
//! single builder pattern. Each operation is optional.

use core::ops::Range;
use std::borrow::Cow;

use crate::convert::{ConvertDirection, Converter};
use crate::dict::DictData;
use crate::pinyin::pool::PinyinConverterPool;
use crate::pinyin::{PinyinConverter, PinyinStyle};
use crate::segment::pool::SegmenterPool;
use crate::segment::{SegmentMode, Segmenter};

// ---------------------------------------------------------------------------
// Pre-scan types and function (pipeline fusion)
// ---------------------------------------------------------------------------

/// A chunk of the input, classified by content type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InputChunk {
    /// Contiguous ASCII bytes.
    Ascii { start: usize, end: usize },
    /// Contiguous CJK characters (3-byte UTF-8 with lead 0xE4..0xE9).
    /// `cp_offset` indexes into the shared codepoints buffer.
    Cjk {
        start: usize,
        end: usize,
        cp_offset: usize,
        count: usize,
    },
    /// Other UTF-8 (non-ASCII, non-CJK: Japanese, emoji, 2-byte, 4-byte, etc.)
    Other { start: usize, end: usize },
}

/// Pre-scanned input for pipeline fusion.
pub(crate) struct InputScan {
    pub chunks: Vec<InputChunk>,
    /// Pre-decoded CJK codepoints, shared across phases.
    pub codepoints: Vec<u32>,
}

/// Pre-scan the input into classified chunks with pre-decoded CJK codepoints.
///
/// Single pass: uses `ascii_skip` for ASCII runs, detects CJK lead bytes
/// (0xE4..=0xE9), and groups everything else as `Other`.
pub(crate) fn pre_scan(input: &str) -> InputScan {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;
    let mut chunks = Vec::with_capacity(input.len() / 16 + 1);
    let mut codepoints = Vec::with_capacity(input.len() / 3);

    while pos < len {
        // --- ASCII fast lane ---
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            chunks.push(InputChunk::Ascii {
                start: pos,
                end: pos + skip,
            });
            pos += skip;
            continue;
        }

        // --- CJK run detection ---
        if pos + 2 < len && (0xE4..=0xE9).contains(&bytes[pos]) {
            let cp_offset = codepoints.len();
            let start = pos;
            while pos + 2 < len && (0xE4..=0xE9).contains(&bytes[pos]) {
                let b0 = bytes[pos] as u32;
                let b1 = bytes[pos + 1] as u32;
                let b2 = bytes[pos + 2] as u32;
                let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
                codepoints.push(cp);
                pos += 3;
            }
            let count = codepoints.len() - cp_offset;
            chunks.push(InputChunk::Cjk {
                start,
                end: pos,
                cp_offset,
                count,
            });
            continue;
        }

        // --- Other UTF-8 characters ---
        let start = pos;
        // Consume one or more non-ASCII, non-CJK characters.
        while let Some(ch) = input[pos..].chars().next() {
            pos += ch.len_utf8();
            // Check if next character is ASCII or CJK; if so, stop merging.
            if pos >= len {
                break;
            }
            let next = bytes[pos];
            if next < 0x80 || (0xE4..=0xE9).contains(&next) {
                break;
            }
        }
        chunks.push(InputChunk::Other { start, end: pos });
    }

    InputScan { chunks, codepoints }
}

/// Configuration for the pipeline builder.
#[derive(Clone, Debug)]
struct PipelineConfig {
    segment: Option<SegmentMode>,
    to_simplified: bool,
    to_traditional: bool,
    pinyin: Option<PinyinStyle>,
}

/// Builder for composing multiple operations into a single pipeline.
#[must_use = "a PipelineBuilder does nothing until .run() is called"]
pub struct PipelineBuilder<'a> {
    dict: &'a DictData,
    input: &'a str,
    config: PipelineConfig,
    /// Optional cached segmenter pool from Judou to avoid 640 KB HMM
    /// allocation. When `None`, we fall back to constructing a fresh
    /// `Segmenter` (preserves standalone `PipelineBuilder::new` behaviour).
    cached_pool: Option<&'a SegmenterPool>,
    /// Optional cached pinyin-converter pool from Judou to avoid
    /// reconstructing scratch buffers / dispatcher state on every
    /// `.run()`. When `None`, falls back to `PinyinConverter::new(dict)`.
    cached_pinyin_pool: Option<&'a PinyinConverterPool>,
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
            cached_pool: None,
            cached_pinyin_pool: None,
        }
    }

    /// Attach a cached `SegmenterPool` so that the pipeline reuses a
    /// pooled segmenter instead of allocating a fresh one (~640 KB for
    /// HMM tables).
    pub(crate) fn with_pool(mut self, pool: &'a SegmenterPool) -> Self {
        self.cached_pool = Some(pool);
        self
    }

    /// Attach a cached `PinyinConverterPool` so that the pipeline
    /// reuses a pooled pinyin converter instead of constructing a
    /// fresh one per `.run()` (Approach E).
    pub(crate) fn with_pinyin_pool(mut self, pool: &'a PinyinConverterPool) -> Self {
        self.cached_pinyin_pool = Some(pool);
        self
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

        if input.is_empty() {
            // Return properly populated results for empty input so callers
            // that requested an operation still get `Some(empty)`.
            let segments: Option<Vec<Range<usize>>> = config.segment.map(|_| Vec::new());
            let converted: Option<String> = if config.to_simplified || config.to_traditional {
                Some(String::new())
            } else {
                None
            };
            let pinyin: Option<Vec<Cow<'static, str>>> = config.pinyin.map(|_| Vec::new());

            return PipelineResult {
                input,
                segments,
                converted,
                pinyin,
                pinyin_style: config.pinyin,
            };
        }

        // Phase 0: Pre-scan input (shared across convert and pinyin phases).
        let needs_prescan =
            config.to_simplified || config.to_traditional || config.pinyin.is_some();
        let scan = if needs_prescan {
            Some(pre_scan(input))
        } else {
            None
        };

        // Phase 1: Segmentation — reuse pooled Segmenter when available.
        let segments: Option<Vec<Range<usize>>> = config.segment.map(|mode| {
            if let Some(pool) = self.cached_pool {
                let mut seg = pool.acquire();
                seg.segment(input, mode).to_vec()
            } else {
                let mut seg = Segmenter::new(dict);
                seg.segment(input, mode).to_vec()
            }
        });

        // Phase 2: Conversion (using pre-scanned chunks).
        let converted: Option<String> = if config.to_simplified {
            let conv = Converter::new(dict, ConvertDirection::ToSimplified);
            let s = scan.as_ref().unwrap();
            let mut out = String::with_capacity(input.len());
            conv.convert_prescan(input, &s.chunks, &s.codepoints, &mut out);
            Some(out)
        } else if config.to_traditional {
            let conv = Converter::new(dict, ConvertDirection::ToTraditional);
            let s = scan.as_ref().unwrap();
            let mut out = String::with_capacity(input.len());
            conv.convert_prescan(input, &s.chunks, &s.codepoints, &mut out);
            Some(out)
        } else {
            None
        };

        // Phase 3: Pinyin (using pre-scanned chunks + optional word boundaries).
        let pinyin: Option<Vec<Cow<'static, str>>> = config.pinyin.map(|style| {
            let s = scan.as_ref().unwrap();
            if let Some(pool) = self.cached_pinyin_pool {
                let guard = pool.acquire();
                guard.convert_prescan(
                    input,
                    &s.chunks,
                    &s.codepoints,
                    style,
                    segments.as_deref(),
                )
            } else {
                PinyinConverter::new(dict).convert_prescan(
                    input,
                    &s.chunks,
                    &s.codepoints,
                    style,
                    segments.as_deref(),
                )
            }
        });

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
#[must_use = "PipelineResult contains the output; read it with .segments(), .converted(), or .pinyin()"]
pub struct PipelineResult<'a> {
    input: &'a str,
    segments: Option<Vec<Range<usize>>>,
    converted: Option<String>,
    pinyin: Option<Vec<Cow<'static, str>>>,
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

    /// Returns pinyin syllables if pinyin was requested. CJK syllables
    /// are `Cow::Borrowed` from the static dictionary blob; non-CJK
    /// passthrough characters are `Cow::Owned`.
    pub fn pinyin(&self) -> Option<&[Cow<'static, str>]> {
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

    // -- Pre-scan tests -------------------------------------------------------

    #[test]
    fn pre_scan_empty_input() {
        let scan = pre_scan("");
        assert!(scan.chunks.is_empty());
        assert!(scan.codepoints.is_empty());
    }

    #[test]
    fn pre_scan_pure_ascii() {
        let scan = pre_scan("Hello, World!");
        assert_eq!(scan.chunks.len(), 1);
        assert!(matches!(
            scan.chunks[0],
            InputChunk::Ascii { start: 0, end: 13 }
        ));
        assert!(scan.codepoints.is_empty());
    }

    #[test]
    fn pre_scan_pure_cjk() {
        let input = "中国人";
        let scan = pre_scan(input);
        assert_eq!(scan.chunks.len(), 1);
        match &scan.chunks[0] {
            InputChunk::Cjk {
                start,
                end,
                cp_offset,
                count,
            } => {
                assert_eq!(*start, 0);
                assert_eq!(*end, 9);
                assert_eq!(*cp_offset, 0);
                assert_eq!(*count, 3);
            },
            _ => panic!("expected Cjk chunk"),
        }
        assert_eq!(scan.codepoints.len(), 3);
        assert_eq!(scan.codepoints[0], '中' as u32);
        assert_eq!(scan.codepoints[1], '国' as u32);
        assert_eq!(scan.codepoints[2], '人' as u32);
    }

    #[test]
    fn pre_scan_mixed_ascii_cjk() {
        let input = "Hello中国World";
        let scan = pre_scan(input);
        assert_eq!(scan.chunks.len(), 3);
        assert!(matches!(scan.chunks[0], InputChunk::Ascii { .. }));
        assert!(matches!(scan.chunks[1], InputChunk::Cjk { .. }));
        assert!(matches!(scan.chunks[2], InputChunk::Ascii { .. }));
    }

    #[test]
    fn pre_scan_other_unicode() {
        // Japanese hiragana: lead bytes outside 0xE4..0xE9 range
        let input = "こんにちは";
        let scan = pre_scan(input);
        // All characters should be classified as Other
        for chunk in &scan.chunks {
            assert!(matches!(chunk, InputChunk::Other { .. }));
        }
        assert!(scan.codepoints.is_empty());
    }

    // -- Fusion correctness tests ---------------------------------------------

    #[test]
    fn fused_convert_pinyin_matches_standalone() {
        let dict = DictData::global();
        // Use a mix of traditional Chinese, ASCII, and punctuation.
        let input = "Hello, 記憶體容量! 中國人民共和國";

        // Standalone convert
        let standalone_conv = Converter::new(dict, ConvertDirection::ToSimplified).convert(input);

        // Standalone pinyin
        let pc = PinyinConverter::new(dict);
        let standalone_py = pc.convert(input, PinyinStyle::ToneMark);

        // Fused pipeline with both convert and pinyin
        let result = PipelineBuilder::new(dict, input)
            .to_simplified()
            .pinyin(PinyinStyle::ToneMark)
            .run();

        assert_eq!(
            result.converted().unwrap(),
            standalone_conv.as_str(),
            "fused convert must match standalone convert"
        );
        assert_eq!(
            result.pinyin().unwrap(),
            &standalone_py[..],
            "fused pinyin must match standalone pinyin"
        );
    }

    #[test]
    fn fused_all_three_matches_standalone() {
        let dict = DictData::global();
        let input = "我們喜歡北京烤鴨";

        let mut seg = Segmenter::new(dict);
        let standalone_seg: Vec<Range<usize>> = seg.segment(input, SegmentMode::Dag).to_vec();
        let standalone_conv = Converter::new(dict, ConvertDirection::ToSimplified).convert(input);
        let standalone_py = PinyinConverter::new(dict).convert(input, PinyinStyle::ToneNumber);

        let result = PipelineBuilder::new(dict, input)
            .segment(SegmentMode::Dag)
            .to_simplified()
            .pinyin(PinyinStyle::ToneNumber)
            .run();

        assert_eq!(result.segments().unwrap(), &standalone_seg[..]);
        assert_eq!(result.converted().unwrap(), standalone_conv.as_str());
        assert_eq!(result.pinyin().unwrap(), &standalone_py[..]);
    }

    #[test]
    fn fused_pinyin_applies_tone_sandhi() {
        // Regression: convert_prescan must apply tone sandhi for 一/不,
        // matching the standalone convert() path.
        let dict = DictData::global();
        let input = "不对";

        let standalone = PinyinConverter::new(dict).convert(input, PinyinStyle::ToneMark);

        let result = PipelineBuilder::new(dict, input)
            .pinyin(PinyinStyle::ToneMark)
            .run();

        assert_eq!(
            result.pinyin().unwrap(),
            &standalone[..],
            "fused pipeline must apply tone sandhi identically to standalone"
        );
        // 不 before 4th-tone 对 should become bú.
        assert_eq!(result.pinyin().unwrap()[0], "bú");
    }
}
