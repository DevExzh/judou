// crates/judou-core/src/segment/mod.rs

//! Public segmentation interface.
//!
//! `Segmenter` orchestrates all segmentation strategies (DAG+DP+HMM,
//! forward/reverse/bidirectional max-match). It holds a reference to
//! `DictData` and pre-allocates reusable scratch buffers to avoid
//! per-call allocations.

pub mod dag;
pub mod hmm;
pub(crate) mod iter;
pub mod mmseg;
pub(crate) mod parallel;
pub(crate) mod pool;

use core::ops::Range;
use std::borrow::Cow;
use std::sync::OnceLock;

use crate::dict::{DictData, HmmData};
use dag::{EdgeWeights, Route, best_route, is_char_boundary_byte, utf8_char_len};
use hmm::{
    CJK_BASE, CJK_TABLE_LEN, EmitRow, FastHmm, NUM_STATES, UNSEEN_EMISSION_PENALTY, ViterbiScratch,
    viterbi_str,
};
use mmseg::{MatchTable, bidirectional_max_match_with, forward_max_match, reverse_max_match_with};

// ---------------------------------------------------------------------------
// SegmentMode
// ---------------------------------------------------------------------------

/// Selects the segmentation algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SegmentMode {
    /// DAG + dynamic programming + HMM for OOV runs (jieba-style).
    Dag,
    /// Forward (left-to-right) maximum match.
    Forward,
    /// Reverse (right-to-left) maximum match.
    Reverse,
    /// Bidirectional maximum match (picks the result with fewer singles).
    Bidirectional,
    /// DAG segmentation then sub-word extraction for search indexing.
    ///
    /// Like `Dag`, but for each word longer than 2 characters, all
    /// 2-char and 3-char dictionary substrings are emitted *before*
    /// the full word. Produces overlapping ranges, matching jieba's
    /// `cut_for_search` behavior.
    CutForSearch,
    /// Emits every dictionary word match at every start position (jieba cut_all mode).
    Full,
}

// ---------------------------------------------------------------------------
// SegmentOptions
// ---------------------------------------------------------------------------

/// Options for segmentation, honoured by [`Segmenter::segment_with`]
/// and [`crate::Judou::segment_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SegmentOptions {
    pub mode: SegmentMode,
    /// When `false`, skip the HMM OOV-merge pass in `Dag` / `CutForSearch`
    /// modes. Equivalent to jieba's `HMM=False`. Ignored by other modes.
    pub use_hmm: bool,
}

impl Default for SegmentOptions {
    fn default() -> Self {
        Self {
            mode: SegmentMode::Dag,
            use_hmm: true,
        }
    }
}

impl SegmentOptions {
    pub fn with_mode(mut self, mode: SegmentMode) -> Self {
        self.mode = mode;
        self
    }
    pub fn with_hmm(mut self, use_hmm: bool) -> Self {
        self.use_hmm = use_hmm;
        self
    }
}

// ---------------------------------------------------------------------------
// Token
// ---------------------------------------------------------------------------

/// A segmented token with its byte offsets into the original input.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Token<'a> {
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub text: Cow<'a, str>,
    pub start: usize,
    pub end: usize,
}

// ---------------------------------------------------------------------------
// Segmenter
// ---------------------------------------------------------------------------

/// Main segmentation struct. Holds dictionary data and reusable scratch
/// buffers so that repeated calls do not allocate fresh memory.
pub struct Segmenter<'a> {
    dict: &'a DictData,
    route: Route,
    ranges: Vec<Range<usize>>,
    /// Derived tables (HMM emission arrays, edge-weight cache), shared by all
    /// segmenters of the global dictionary.
    tables: TablesRef,
    // Reusable Viterbi scratch buffers (avoids per-call allocation).
    viterbi_scratch: ViterbiScratch,
    /// CutForSearch scratch: character positions of one word, and the
    /// recycled buffer of DAG ranges (also the bidirectional max-match
    /// reverse-result scratch).
    char_positions: Vec<usize>,
    search_scratch: Vec<Range<usize>>,
    /// Reverse / bidirectional max-match scratch.
    match_table: MatchTable,
}

/// Tables derived from a [`DictData`] that never change after construction.
struct SegTables {
    /// Flat emission table for O(1) CJK lookup: the four state
    /// log-probabilities of each codepoint in `CJK_BASE..CJK_BASE +
    /// CJK_TABLE_LEN`, adjacent so one lookup touches one cache line. Built
    /// on the first OOV run.
    hmm_flat: OnceLock<Box<[EmitRow]>>,
    /// Lazily filled DAG edge weights.
    weights: EdgeWeights,
}

impl SegTables {
    fn new(dict: &DictData) -> Self {
        Self {
            hmm_flat: OnceLock::new(),
            weights: EdgeWeights::new(dict.seg_trie(), dict.total_freq() as f64),
        }
    }

    /// The flat CJK emission table for `hmm` (the HMM of the dictionary these
    /// tables were created for).
    fn hmm_flat(&self, hmm: &HmmData) -> &[EmitRow] {
        self.hmm_flat.get_or_init(|| {
            let mut flat = vec![[UNSEEN_EMISSION_PENALTY; NUM_STATES]; CJK_TABLE_LEN];
            let emissions = [
                &hmm.emission_b,
                &hmm.emission_m,
                &hmm.emission_e,
                &hmm.emission_s,
            ];
            for (state, table) in emissions.iter().enumerate() {
                for e in table.iter() {
                    if let Some(row) = flat.get_mut(e.codepoint.wrapping_sub(CJK_BASE) as usize) {
                        row[state] = e.log_prob;
                    }
                }
            }
            flat.into_boxed_slice()
        })
    }
}

/// Tables of the global dictionary, built on first use.
static GLOBAL_TABLES: OnceLock<SegTables> = OnceLock::new();

/// Either the process-wide tables of [`DictData::global`] or tables owned by
/// a segmenter over some other dictionary.
enum TablesRef {
    Global(&'static SegTables),
    Owned(Box<SegTables>),
}

impl TablesRef {
    fn for_dict(dict: &DictData) -> Self {
        if dict.is_global() {
            Self::Global(GLOBAL_TABLES.get_or_init(|| SegTables::new(dict)))
        } else {
            Self::Owned(Box::new(SegTables::new(dict)))
        }
    }
}

impl core::ops::Deref for TablesRef {
    type Target = SegTables;
    #[inline]
    fn deref(&self) -> &SegTables {
        match self {
            Self::Global(t) => t,
            Self::Owned(t) => t,
        }
    }
}

impl<'a> Segmenter<'a> {
    /// Create a new `Segmenter` backed by the given dictionary data.
    ///
    /// The HMM emission arrays, flat CJK emission tables and edge-weight
    /// cache derived from the global dictionary are built once per process
    /// and shared; other dictionaries get their own copy.
    pub fn new(dict: &'a DictData) -> Self {
        Self {
            dict,
            route: Route::default(),
            ranges: Vec::new(),
            tables: TablesRef::for_dict(dict),
            viterbi_scratch: ViterbiScratch::new(),
            char_positions: Vec::new(),
            search_scratch: Vec::new(),
            match_table: MatchTable::default(),
        }
    }

    /// Segment `input` using the given `mode`, returning byte ranges
    /// into the original string.
    ///
    /// The returned slice is valid until the next call to `segment` or
    /// `segment_str`.
    pub fn segment(&mut self, input: &str, mode: SegmentMode) -> &[Range<usize>] {
        let opts = SegmentOptions {
            mode,
            use_hmm: true,
        };
        self.segment_with(input, &opts)
    }

    /// Segment `input` honouring `opts`, returning byte ranges into the
    /// original string. See [`SegmentOptions`].
    pub fn segment_with(&mut self, input: &str, opts: &SegmentOptions) -> &[Range<usize>] {
        self.ranges.clear();

        if input.is_empty() {
            return &self.ranges;
        }

        let bytes = input.as_bytes();

        match opts.mode {
            SegmentMode::Dag => self.segment_dag(input, bytes, opts.use_hmm),
            SegmentMode::CutForSearch => {
                self.segment_dag(input, bytes, opts.use_hmm);
                self.expand_for_search(bytes);
            },
            SegmentMode::Full => {
                self.segment_full(bytes);
            },
            SegmentMode::Forward => {
                forward_max_match(bytes, self.dict.seg_trie(), &mut self.ranges);
            },
            SegmentMode::Reverse => {
                reverse_max_match_with(
                    bytes,
                    self.dict.seg_trie(),
                    &mut self.match_table,
                    &mut self.ranges,
                );
            },
            SegmentMode::Bidirectional => {
                bidirectional_max_match_with(
                    bytes,
                    self.dict.seg_trie(),
                    &mut self.match_table,
                    &mut self.search_scratch,
                    &mut self.ranges,
                );
            },
        }

        &self.ranges
    }

    /// Convenience wrapper: segment `input` and return string slices.
    pub fn segment_str<'s>(&mut self, input: &'s str, mode: SegmentMode) -> Vec<&'s str> {
        // We must collect ranges first because `self` is borrowed mutably.
        self.segment(input, mode);
        self.ranges.iter().map(|r| &input[r.start..r.end]).collect()
    }

    /// Convenience wrapper: segment `input` honouring `opts` and return
    /// string slices.
    pub fn segment_str_with<'s>(&mut self, input: &'s str, opts: &SegmentOptions) -> Vec<&'s str> {
        self.segment_with(input, opts);
        self.ranges.iter().map(|r| &input[r.start..r.end]).collect()
    }

    /// Move out the internal `ranges` buffer. The segmenter retains an
    /// empty `Vec` in its place. Called by streaming iterators.
    pub(crate) fn take_ranges(&mut self) -> Vec<core::ops::Range<usize>> {
        core::mem::take(&mut self.ranges)
    }

    // -- DAG + DP + HMM pipeline ---------------------------------------------

    fn segment_dag(&mut self, input: &str, bytes: &[u8], use_hmm: bool) {
        let trie = self.dict.seg_trie();
        let weights = &self.tables.weights;
        best_route(
            input,
            trie,
            |v| weights.get(v),
            weights.unknown(),
            &mut self.route,
        );

        let starts = &self.route.starts[..];
        let next = &self.route.next[..];
        let num_chars = self.route.num_chars();
        let word = |ci: usize| starts[ci] as usize..starts[next[ci] as usize] as usize;

        // Fast path: HMM disabled -> emit the route's words.
        if !use_hmm {
            let mut ci = 0;
            while ci < num_chars {
                self.ranges.push(word(ci));
                ci = next[ci] as usize;
            }
            return;
        }

        // HMM pass: runs of two or more consecutive single-CJK-character
        // words are re-segmented with Viterbi; everything else is emitted as
        // routed. The model (and its lazily built emission table) is only
        // set up once a run is found.
        let tables = &*self.tables;
        let hmm_data = self.dict.hmm();
        let mut model: Option<FastHmm<'_>> = None;
        let mut ci = 0;
        while ci < num_chars {
            let range = word(ci);
            ci = next[ci] as usize;
            if !is_single_unknown_cjk(bytes, &range) {
                self.ranges.push(range);
                continue;
            }
            // Start of a potential OOV run: extend it while the following
            // words are single CJK characters too.
            let oov_start = range.start;
            let mut oov_end = range.end;
            let mut run_len = 1;
            while ci < num_chars {
                let r = word(ci);
                if !is_single_unknown_cjk(bytes, &r) {
                    break;
                }
                oov_end = r.end;
                run_len += 1;
                ci = next[ci] as usize;
            }
            if run_len > 1 {
                let model = model.get_or_insert_with(|| FastHmm {
                    initial: &hmm_data.initial,
                    transition: &hmm_data.transition,
                    flat: tables.hmm_flat(hmm_data),
                    emission: [
                        &hmm_data.emission_b,
                        &hmm_data.emission_m,
                        &hmm_data.emission_e,
                        &hmm_data.emission_s,
                    ],
                });
                viterbi_str(
                    model,
                    &input[oov_start..oov_end],
                    oov_start,
                    &mut self.viterbi_scratch,
                    &mut self.ranges,
                );
            } else {
                self.ranges.push(range);
            }
        }
    }

    // -- cut_for_search expansion -----------------------------------------------

    /// Post-process DAG segments: for each word longer than 2 characters,
    /// emit in-dictionary 2-char and 3-char substrings before the full word.
    /// Produces overlapping ranges suitable for search indexing (jieba-style
    /// `cut_for_search`).
    fn expand_for_search(&mut self, bytes: &[u8]) {
        let trie = self.dict.seg_trie();

        // Swap the DAG ranges out so we can iterate them while building new
        // ones; both buffers keep their capacity across calls.
        let dag_ranges =
            core::mem::replace(&mut self.ranges, core::mem::take(&mut self.search_scratch));
        self.ranges.clear();
        self.ranges.reserve(dag_ranges.len() * 2);

        let char_positions = &mut self.char_positions;
        for range in &dag_ranges {
            let word = &bytes[range.start..range.end];
            // At most 2 characters: emitted unchanged (cheap byte-length check
            // first: a word of > 2 characters has at least 3 bytes).
            if word.len() >= 3 {
                // Absolute byte position of each character start, plus the end.
                char_positions.clear();
                char_positions.extend(
                    word.iter()
                        .enumerate()
                        .filter(|&(_, &b)| is_char_boundary_byte(b))
                        .map(|(i, _)| range.start + i),
                );
                let char_count = char_positions.len();
                char_positions.push(range.end);

                if char_count > 2 {
                    // Emit 2-char substrings found in the dictionary.
                    for w in char_positions.windows(3) {
                        if trie.exact_match(&bytes[w[0]..w[2]]).is_some() {
                            self.ranges.push(w[0]..w[2]);
                        }
                    }

                    // Emit 3-char substrings found in the dictionary (if word > 3 chars).
                    if char_count > 3 {
                        for w in char_positions.windows(4) {
                            if trie.exact_match(&bytes[w[0]..w[3]]).is_some() {
                                self.ranges.push(w[0]..w[3]);
                            }
                        }
                    }
                }
            }

            // Always emit the original word.
            self.ranges.push(range.clone());
        }
        self.search_scratch = dag_ranges;
    }

    // -- Full (cut_all) mode -------------------------------------------------

    /// Emit every DAG edge as a range, matching jieba's `cut_all=True`.
    ///
    /// For each character position, emits every dictionary match starting
    /// there. Positions with no dictionary match still emit their
    /// single-character fallback edge so every character is represented.
    fn segment_full(&mut self, bytes: &[u8]) {
        let trie = self.dict.seg_trie();
        let len = bytes.len();
        let mut pos: usize = 0;
        while pos < len {
            let clen = utf8_char_len(bytes[pos]);
            let before = self.ranges.len();
            for (end_rel, _value) in trie.common_prefix_iter(&bytes[pos..]) {
                self.ranges.push(pos..pos + end_rel);
            }
            if self.ranges.len() == before {
                // No dictionary word starts here: single-character fallback.
                self.ranges.push(pos..(pos + clen).min(len));
            }
            pos += clen;
        }
    }
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Check whether `range` covers exactly one CJK character that is NOT in
/// the dictionary (i.e., a single UTF-8 character in a CJK Unicode block).
///
/// This heuristic identifies OOV (out-of-vocabulary) single CJK characters
/// produced by the DAG fallback path. Covers:
/// - CJK Unified Ideographs (U+4E00-U+9FFF): 3-byte, lead 0xE4-0xE9
/// - CJK Extension A (U+3400-U+4DBF): 3-byte, lead 0xE3 (b1 >= 0x90) / 0xE4
/// - CJK Extension B+ (U+20000-U+2FA1F): 4-byte, lead 0xF0 (b1 >= 0xA0)
fn is_single_unknown_cjk(bytes: &[u8], range: &Range<usize>) -> bool {
    let len = range.end - range.start;
    let lead = bytes[range.start];
    match len {
        3 => {
            // Most CJK: lead byte 0xE4..=0xE9
            if (0xE4..=0xE9).contains(&lead) {
                return true;
            }
            // CJK Extension A lower range (U+3400-U+3FFF): lead 0xE3, b1 >= 0x90
            if lead == 0xE3 {
                return bytes[range.start + 1] >= 0x90;
            }
            false
        },
        4 => {
            // CJK Extension B+ (U+20000-U+2FFFF): lead 0xF0, b1 >= 0xA0
            lead == 0xF0 && bytes[range.start + 1] >= 0xA0
        },
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-element range vector, to check that results are appended.
    #[allow(clippy::single_range_in_vec_init)]
    fn sentinel_vec() -> Vec<Range<usize>> {
        vec![usize::MAX..usize::MAX]
    }
    use crate::dict::DictData;

    // -- SegmentMode trait tests -----------------------------------------------

    #[test]
    fn segment_mode_variants_exist() {
        let _ = SegmentMode::Dag;
        let _ = SegmentMode::Forward;
        let _ = SegmentMode::Reverse;
        let _ = SegmentMode::Bidirectional;
    }

    #[test]
    fn segment_mode_eq() {
        assert_eq!(SegmentMode::Dag, SegmentMode::Dag);
        assert_ne!(SegmentMode::Forward, SegmentMode::Reverse);
    }

    #[test]
    fn segment_mode_clone() {
        let m = SegmentMode::Bidirectional;
        let m2 = m;
        assert_eq!(m, m2);
    }

    #[test]
    fn segment_mode_debug() {
        let s = format!("{:?}", SegmentMode::Dag);
        assert!(s.contains("Dag"));
    }

    // -- is_single_unknown_cjk tests -------------------------------------------

    #[test]
    fn is_single_unknown_cjk_true_for_cjk() {
        // '我' = U+6211, UTF-8: E6 88 91 (lead byte 0xE6 is in 0xE4..=0xE9)
        let bytes = "我".as_bytes();
        assert!(is_single_unknown_cjk(bytes, &(0..3)));
    }

    #[test]
    fn is_single_unknown_cjk_false_for_ascii() {
        let bytes = b"abc";
        assert!(!is_single_unknown_cjk(bytes, &(0..1)));
    }

    #[test]
    fn is_single_unknown_cjk_false_for_multi_char() {
        // Two CJK chars = 6 bytes, not 3.
        let bytes = "我们".as_bytes();
        assert!(!is_single_unknown_cjk(bytes, &(0..6)));
    }

    #[test]
    fn is_single_unknown_cjk_false_for_non_cjk_3byte() {
        // U+0800 = UTF-8: E0 A0 80 (lead byte 0xE0, outside CJK range)
        let bytes = "\u{0800}".as_bytes();
        assert_eq!(bytes.len(), 3);
        assert!(!is_single_unknown_cjk(bytes, &(0..3)));
    }

    #[test]
    fn is_single_unknown_cjk_true_for_extension_a() {
        // U+3400 (CJK Extension A start) = UTF-8: E3 90 80
        let bytes = "\u{3400}".as_bytes();
        assert_eq!(bytes.len(), 3);
        assert!(is_single_unknown_cjk(bytes, &(0..3)));
    }

    #[test]
    fn is_single_unknown_cjk_false_for_hiragana() {
        // U+3042 (あ) = UTF-8: E3 81 82 (lead 0xE3, b1 < 0x90)
        let bytes = "\u{3042}".as_bytes();
        assert_eq!(bytes.len(), 3);
        assert_eq!(bytes[0], 0xE3);
        assert!(!is_single_unknown_cjk(bytes, &(0..3)));
    }

    #[test]
    fn is_single_unknown_cjk_true_for_extension_b() {
        // U+20000 (CJK Extension B start) = UTF-8: F0 A0 80 80 (4 bytes)
        let bytes = "\u{20000}".as_bytes();
        assert_eq!(bytes.len(), 4);
        assert!(is_single_unknown_cjk(bytes, &(0..4)));
    }

    #[test]
    fn is_single_unknown_cjk_false_for_emoji_4byte() {
        // U+1F600 (😀) = UTF-8: F0 9F 98 80 (4 bytes, b1=0x9F < 0xA0)
        let bytes = "\u{1F600}".as_bytes();
        assert_eq!(bytes.len(), 4);
        assert!(!is_single_unknown_cjk(bytes, &(0..4)));
    }

    // -- Segmenter construction ------------------------------------------------

    #[test]
    fn segmenter_new_does_not_panic() {
        let dd = DictData::global();
        let _seg = Segmenter::new(dd);
    }

    // -- Forward mode ----------------------------------------------------------

    #[test]
    fn segment_forward_empty_input() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let ranges = seg.segment("", SegmentMode::Forward);
        assert!(ranges.is_empty());
    }

    #[test]
    fn segment_forward_concatenation_equals_input() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我们的生活充满阳光";
        let ranges = seg.segment(input, SegmentMode::Forward);
        let reconstructed: String = ranges.iter().map(|r| &input[r.start..r.end]).collect();
        assert_eq!(reconstructed, input);
    }

    // -- Reverse mode ----------------------------------------------------------

    #[test]
    fn segment_reverse_concatenation_equals_input() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我们的生活充满阳光";
        let ranges = seg.segment(input, SegmentMode::Reverse);
        let reconstructed: String = ranges.iter().map(|r| &input[r.start..r.end]).collect();
        assert_eq!(reconstructed, input);
    }

    // -- Bidirectional mode ----------------------------------------------------

    #[test]
    fn segment_bidi_concatenation_equals_input() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我们的生活充满阳光";
        let ranges = seg.segment(input, SegmentMode::Bidirectional);
        let reconstructed: String = ranges.iter().map(|r| &input[r.start..r.end]).collect();
        assert_eq!(reconstructed, input);
    }

    // -- DAG mode --------------------------------------------------------------

    #[test]
    fn segment_dag_empty_input() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let ranges = seg.segment("", SegmentMode::Dag);
        assert!(ranges.is_empty());
    }

    #[test]
    fn segment_dag_concatenation_equals_input() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我们的生活充满阳光";
        let ranges = seg.segment(input, SegmentMode::Dag);
        let reconstructed: String = ranges.iter().map(|r| &input[r.start..r.end]).collect();
        assert_eq!(reconstructed, input);
    }

    // -- segment_str -----------------------------------------------------------

    #[test]
    fn segment_str_returns_slices() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我们的生活";
        let slices = seg.segment_str(input, SegmentMode::Dag);
        let reconstructed: String = slices.iter().copied().collect();
        assert_eq!(reconstructed, input);
        // Each slice must be non-empty.
        for s in &slices {
            assert!(!s.is_empty());
        }
    }

    // -- Buffer reuse ----------------------------------------------------------

    #[test]
    fn segmenter_buffer_reuse_across_calls() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);

        let input1 = "我们的生活";
        let r1 = seg.segment(input1, SegmentMode::Dag);
        assert!(!r1.is_empty());

        let input2 = "充满阳光";
        let r2 = seg.segment(input2, SegmentMode::Dag);
        assert!(!r2.is_empty());

        // Verify the second call still produces valid output.
        let reconstructed: String = r2.iter().map(|r| &input2[r.start..r.end]).collect();
        assert_eq!(reconstructed, input2);
    }

    #[test]
    fn segmenter_reuse_across_modes() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我们的生活充满阳光";

        for &mode in &[
            SegmentMode::Dag,
            SegmentMode::Forward,
            SegmentMode::Reverse,
            SegmentMode::Bidirectional,
        ] {
            let ranges = seg.segment(input, mode);
            let reconstructed: String = ranges.iter().map(|r| &input[r.start..r.end]).collect();
            assert_eq!(reconstructed, input, "mode {:?} failed concatenation", mode);
        }
    }

    // -- Edge cases ------------------------------------------------------------

    #[test]
    fn segment_pure_ascii() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "hello world";

        for &mode in &[
            SegmentMode::Dag,
            SegmentMode::Forward,
            SegmentMode::Reverse,
            SegmentMode::Bidirectional,
        ] {
            let ranges = seg.segment(input, mode);
            let reconstructed: String = ranges.iter().map(|r| &input[r.start..r.end]).collect();
            assert_eq!(reconstructed, input, "pure ASCII mode {:?}", mode);
        }
    }

    #[test]
    fn segment_mixed_ascii_cjk() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "hello我们world";

        for &mode in &[
            SegmentMode::Dag,
            SegmentMode::Forward,
            SegmentMode::Reverse,
            SegmentMode::Bidirectional,
        ] {
            let ranges = seg.segment(input, mode);
            let reconstructed: String = ranges.iter().map(|r| &input[r.start..r.end]).collect();
            assert_eq!(reconstructed, input, "mixed ASCII+CJK mode {:?}", mode);
        }
    }

    // -- CutForSearch mode --------------------------------------------------------

    #[test]
    fn cut_for_search_empty_input() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let ranges = seg.segment("", SegmentMode::CutForSearch);
        assert!(ranges.is_empty());
    }

    #[test]
    fn cut_for_search_contains_dag_segments() {
        // CutForSearch must include all DAG segments as a subset.
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我们喜欢北京烤鸭";

        let dag_ranges: Vec<Range<usize>> = seg.segment(input, SegmentMode::Dag).to_vec();
        let search_ranges: Vec<Range<usize>> =
            seg.segment(input, SegmentMode::CutForSearch).to_vec();

        // Every DAG segment must appear in the search results.
        for dr in &dag_ranges {
            assert!(
                search_ranges.contains(dr),
                "DAG segment {:?} ('{}') missing from CutForSearch",
                dr,
                &input[dr.start..dr.end]
            );
        }
    }

    #[test]
    fn cut_for_search_has_at_least_as_many_as_dag() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "中华人民共和国";

        let dag_count = seg.segment(input, SegmentMode::Dag).len();
        let search_count = seg.segment(input, SegmentMode::CutForSearch).len();

        // CutForSearch should produce at least as many segments (more if
        // sub-words are extracted from long words).
        assert!(
            search_count >= dag_count,
            "CutForSearch ({}) should have >= DAG ({})",
            search_count,
            dag_count
        );
    }

    #[test]
    fn cut_for_search_short_words_unchanged() {
        // For 1-2 character words, CutForSearch should be identical to DAG.
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我的"; // Short words, no sub-word extraction expected.

        let dag_ranges: Vec<Range<usize>> = seg.segment(input, SegmentMode::Dag).to_vec();
        let search_ranges: Vec<Range<usize>> =
            seg.segment(input, SegmentMode::CutForSearch).to_vec();

        assert_eq!(dag_ranges, search_ranges);
    }

    #[test]
    fn cut_for_search_all_segments_valid_utf8() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "中华人民共和国万岁";

        let ranges = seg.segment(input, SegmentMode::CutForSearch);
        for r in ranges {
            let slice = &input[r.start..r.end];
            assert!(!slice.is_empty(), "empty segment at {:?}", r);
            // Ensure valid UTF-8 (would panic on bad slice if not).
            let _ = slice.len();
        }
    }

    // -- Full (cut_all) mode ---------------------------------------------------

    #[test]
    fn segment_full_emits_overlaps() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "中国人民";

        let dag_count = seg.segment(input, SegmentMode::Dag).len();
        let full_ranges: Vec<Range<usize>> = seg.segment(input, SegmentMode::Full).to_vec();

        assert!(
            full_ranges.len() > dag_count,
            "Full mode ({}) should emit more ranges than Dag ({})",
            full_ranges.len(),
            dag_count
        );
        for r in &full_ranges {
            let slice = &input[r.start..r.end];
            assert!(!slice.is_empty(), "empty range {:?}", r);
            // valid UTF-8 by virtue of not panicking.
            let _ = slice.len();
        }
    }

    #[test]
    fn segment_full_every_range_valid() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "中华人民共和国";
        let ranges = seg.segment(input, SegmentMode::Full);
        for r in ranges {
            assert!(r.end > r.start, "non-empty range: {:?}", r);
            // Slicing must not panic; result must be valid UTF-8.
            let slice = &input[r.start..r.end];
            assert!(!slice.is_empty());
        }
    }

    // -- HMM toggle -----------------------------------------------------------

    #[test]
    fn segment_with_hmm_off_preserves_singletons() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);

        // Try several inputs where HMM merging may or may not produce
        // a different result. At minimum we require the invariant that
        // `use_hmm=false` never yields *more* ranges than `use_hmm=true`.
        let inputs = ["甲乙丙丁", "他叫小明", "李小明说", "韩冰冰去上海"];
        let mut saw_difference = false;
        for input in inputs {
            let with_hmm = seg
                .segment_with(
                    input,
                    &SegmentOptions {
                        mode: SegmentMode::Dag,
                        use_hmm: true,
                    },
                )
                .len();
            let without_hmm = seg
                .segment_with(
                    input,
                    &SegmentOptions {
                        mode: SegmentMode::Dag,
                        use_hmm: false,
                    },
                )
                .len();
            // Without HMM can never merge, so must never emit fewer ranges
            // than with HMM. i.e. without_hmm >= with_hmm.
            assert!(
                without_hmm >= with_hmm,
                "use_hmm=false produced fewer ranges than use_hmm=true on {:?}: {} < {}",
                input,
                without_hmm,
                with_hmm
            );
            if without_hmm != with_hmm {
                saw_difference = true;
            }
        }
        assert!(
            saw_difference,
            "expected at least one input to differ between HMM on and off"
        );
    }

    #[test]
    fn segment_options_default_equals_dag() {
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let input = "我们喜欢";

        let default_ranges: Vec<Range<usize>> =
            seg.segment_with(input, &SegmentOptions::default()).to_vec();
        let dag_ranges: Vec<Range<usize>> = seg.segment(input, SegmentMode::Dag).to_vec();

        assert_eq!(default_ranges, dag_ranges);
    }

    // -- Tokenize / byte offsets ----------------------------------------------

    #[test]
    fn tokenize_byte_offsets_consistent() {
        use crate::Judou;
        let ju = Judou::new();
        let input = "我们喜欢北京烤鸭";
        let tokens = ju.tokenize(input, SegmentMode::Dag);

        assert!(!tokens.is_empty());
        let mut last_start = 0usize;
        for t in &tokens {
            assert_eq!(&input[t.start..t.end], t.text);
            assert!(t.end > t.start, "token must be non-empty: {:?}", t);
            assert!(
                t.start >= last_start,
                "offsets must be non-decreasing: {} < {}",
                t.start,
                last_start
            );
            last_start = t.start;
        }
    }

    #[test]
    fn tokenize_with_honors_options() {
        use crate::Judou;
        let ju = Judou::new();
        let input = "我们喜欢北京烤鸭";

        let opts = SegmentOptions {
            mode: SegmentMode::CutForSearch,
            use_hmm: true,
        };

        let tokens = ju.tokenize_with(input, &opts);
        let words = ju.segment_with(input, &opts);

        assert_eq!(tokens.len(), words.len());
        for (t, w) in tokens.iter().zip(words.iter()) {
            assert_eq!(t.text, *w);
            assert_eq!(&input[t.start..t.end], *w);
        }
    }

    // -- Parity with the reference (pre-optimisation) pipeline -----------------

    /// Deterministic xorshift (no extra dev-dependency).
    fn rng(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Random strings mixing dictionary words, OOV CJK (incl. Extension A/B),
    /// ASCII, NUL, emoji and punctuation.
    fn random_inputs(count: usize) -> Vec<String> {
        let pieces = [
            "我们",
            "喜欢",
            "北京",
            "烤鸭",
            "研究",
            "生命",
            "的",
            "了",
            "中华人民共和国",
            "长江大桥",
            "\u{3400}",
            "\u{4DB5}",
            "\u{20000}",
            "\u{2A6D6}",
            "\u{9FA5}",
            "\u{9FFF}",
            "鑫",
            "龘",
            "a",
            "AT&T",
            "B超",
            "c#",
            "\0",
            "\u{1F600}",
            "，",
            "。",
            " ",
            "\n",
            "é",
            "ab\0c",
            "囧",
            "犇",
            "垚",
            "叒",
            "叕",
            "曌",
            "嫑",
        ];
        let mut st = 0x2545_F491_4F6C_DD1D_u64;
        (0..count)
            .map(|_| {
                let n = (rng(&mut st) % 40) as usize;
                let mut s = String::new();
                for _ in 0..n {
                    s.push_str(pieces[(rng(&mut st) % pieces.len() as u64) as usize]);
                }
                s
            })
            .collect()
    }

    /// The fused right-to-left DAG + DP must pick exactly the route of
    /// `build_dag` + `dp_route`, including bit-identical probabilities.
    #[test]
    fn best_route_matches_build_dag_dp_route() {
        use dag::{Dag, build_dag, dp_route};
        let dd = DictData::global();
        let trie = dd.seg_trie();
        let tables = SegTables::new(dd);
        let mut dag = Dag::new();
        let mut old_route = Vec::new();
        let mut route = Route::default();
        let mut inputs = random_inputs(3000);
        inputs.push("我们喜欢北京烤鸭和上海小笼包也喜欢广州早茶".repeat(50));
        for input in &inputs {
            build_dag(input.as_bytes(), trie, &mut dag);
            dp_route(&dag, dd.total_freq() as f64, &mut old_route);
            let w = &tables.weights;
            // Twice: the second pass reads cached weights.
            for _ in 0..2 {
                best_route(input, trie, |v| w.get(v), w.unknown(), &mut route);
                assert_eq!(route.num_chars(), dag.num_chars(), "{input:?}");
                for ci in 0..route.num_chars() {
                    let (old_end, old_prob) = old_route[ci];
                    let end = route.starts[route.next[ci] as usize];
                    assert_eq!(end, old_end, "end of char {ci} in {input:?}");
                    assert_eq!(
                        route.prob[ci].to_bits(),
                        old_prob.to_bits(),
                        "prob of char {ci} in {input:?}"
                    );
                    assert_eq!(dag.byte_to_char[route.starts[ci] as usize] as usize, ci);
                }
            }
        }
    }

    /// `viterbi_str` must reproduce `viterbi` on the same model.
    #[test]
    fn viterbi_str_matches_viterbi() {
        use hmm::{HmmModel, viterbi};
        let dd = DictData::global();
        use hmm::HmmEmission;
        let t = SegTables::new(dd);
        let hmm_data = dd.hmm();
        let tables = [
            &hmm_data.emission_b,
            &hmm_data.emission_m,
            &hmm_data.emission_e,
            &hmm_data.emission_s,
        ];
        let keys: Vec<Vec<u32>> = tables
            .iter()
            .map(|t| t.iter().map(|e| e.codepoint).collect())
            .collect();
        let values: Vec<Vec<f64>> = tables
            .iter()
            .map(|t| t.iter().map(|e| e.log_prob).collect())
            .collect();
        let emission = |state: usize| HmmEmission {
            keys: &keys[state],
            values: &values[state],
        };
        let emissions = [emission(0), emission(1), emission(2), emission(3)];
        let flat = t.hmm_flat(hmm_data);
        let mut flat_vecs: [Vec<f64>; NUM_STATES] = Default::default();
        for (state, v) in flat_vecs.iter_mut().enumerate() {
            *v = flat.iter().map(|row| row[state]).collect();
        }
        let old_model = HmmModel {
            initial: &hmm_data.initial,
            transition: &hmm_data.transition,
            emission: &emissions,
            flat_emit: Some(&flat_vecs),
        };
        let new_model = FastHmm {
            initial: &hmm_data.initial,
            transition: &hmm_data.transition,
            flat,
            emission: tables.map(|t| &t[..]),
        };
        let alphabet: Vec<char> = "我们喜欢北京烤鸭研究生命的了鑫龘囧犇垚叒叕曌嫑\u{3400}\u{4DB5}\u{20000}\u{2A6D6}\u{9FA5}\u{9FFF}a，"
            .chars()
            .collect();
        let mut st = 0x9E37_79B9_7F4A_7C15_u64;
        let mut s1 = ViterbiScratch::new();
        let mut s2 = ViterbiScratch::new();
        for _ in 0..5000 {
            let n = (rng(&mut st) % 30) as usize;
            let chars: Vec<char> = (0..n)
                .map(|_| alphabet[(rng(&mut st) % alphabet.len() as u64) as usize])
                .collect();
            let run: String = chars.iter().collect();
            let offset = (rng(&mut st) % 100) as usize;
            let mut expected = sentinel_vec();
            viterbi(&old_model, &chars, offset, &mut s1, &mut expected);
            let mut got = sentinel_vec();
            viterbi_str(&new_model, &run, offset, &mut s2, &mut got);
            assert_eq!(got, expected, "{run:?}");
        }
    }

    /// Full mode emits every DAG edge of `build_dag`, in order.
    #[test]
    fn segment_full_matches_dag_edges() {
        use dag::{Dag, build_dag, unpack_entry};
        let dd = DictData::global();
        let mut seg = Segmenter::new(dd);
        let mut dag = Dag::new();
        for input in random_inputs(1000) {
            build_dag(input.as_bytes(), dd.seg_trie(), &mut dag);
            let mut expected = Vec::new();
            let mut byte_pos = 0usize;
            for ci in 0..dag.num_chars() {
                for &packed in dag.edges(ci) {
                    expected.push(byte_pos..unpack_entry(packed).0 as usize);
                }
                let mut next_pos = byte_pos + 1;
                while next_pos < dag.byte_to_char.len() && dag.byte_to_char[next_pos] as usize == ci
                {
                    next_pos += 1;
                }
                byte_pos = next_pos;
            }
            assert_eq!(
                seg.segment(&input, SegmentMode::Full),
                &expected[..],
                "{input:?}"
            );
        }
    }

    /// Segmenters over the global dictionary share one set of tables.
    #[test]
    fn global_tables_are_shared() {
        let dd = DictData::global();
        let a = Segmenter::new(dd);
        let b = Segmenter::new(dd);
        assert!(matches!(a.tables, TablesRef::Global(_)));
        assert!(core::ptr::eq(&*a.tables, &*b.tables));
    }
}
