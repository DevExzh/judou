use judou_core::{
    Judou as JudouInner, PinyinStyle as PinyinStyleInner, SegmentMode as SegmentModeInner,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Judou {
    inner: JudouInner,
}

impl Default for Judou {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl Judou {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: JudouInner::new(),
        }
    }

    pub fn segment(&self, input: &str, mode: &str) -> Vec<String> {
        let mode = parse_segment_mode(mode);
        self.inner
            .segment(input, mode)
            .into_iter()
            .map(String::from)
            .collect()
    }

    #[wasm_bindgen(js_name = "toSimplified")]
    pub fn to_simplified(&self, input: &str) -> String {
        self.inner.to_simplified(input)
    }

    #[wasm_bindgen(js_name = "toTraditional")]
    pub fn to_traditional(&self, input: &str) -> String {
        self.inner.to_traditional(input)
    }

    pub fn pinyin(&self, input: &str, style: &str) -> Vec<String> {
        let style = parse_pinyin_style(style);
        self.inner
            .pinyin(input, style)
            .into_iter()
            .map(Into::into)
            .collect()
    }
}

fn parse_segment_mode(s: &str) -> SegmentModeInner {
    match s {
        "forward" => SegmentModeInner::Forward,
        "reverse" => SegmentModeInner::Reverse,
        "bidi" | "bidirectional" => SegmentModeInner::Bidirectional,
        _ => SegmentModeInner::Dag,
    }
}

fn parse_pinyin_style(s: &str) -> PinyinStyleInner {
    match s {
        "tone-number" => PinyinStyleInner::ToneNumber,
        "plain" => PinyinStyleInner::Plain,
        "initial" => PinyinStyleInner::Initial,
        "first-letter" => PinyinStyleInner::FirstLetter,
        _ => PinyinStyleInner::ToneMark,
    }
}
