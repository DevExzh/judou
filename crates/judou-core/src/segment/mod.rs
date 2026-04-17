// crates/judou-core/src/segment/mod.rs

//! Public segmentation interface.
//!
//! `Segmenter` orchestrates all segmentation strategies (DAG+DP+HMM,
//! forward/reverse/bidirectional max-match). It holds a reference to
//! `DictData` and pre-allocates reusable scratch buffers to avoid
//! per-call allocations.

pub mod dag;
pub mod hmm;
pub mod mmseg;

use core::ops::Range;

use crate::dict::DictData;
use dag::{Dag, build_dag, dp_route};
use hmm::{
    CJK_BASE, CJK_TABLE_LEN, HmmEmission as HmmEmissionSeg, HmmModel, NUM_STATES,
    UNSEEN_EMISSION_PENALTY, ViterbiScratch, viterbi,
};
use mmseg::{bidirectional_max_match, forward_max_match, reverse_max_match};

// ---------------------------------------------------------------------------
// SegmentMode
// ---------------------------------------------------------------------------

/// Selects the segmentation algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
}

// ---------------------------------------------------------------------------
// Segmenter
// ---------------------------------------------------------------------------

/// Main segmentation struct. Holds dictionary data and reusable scratch
/// buffers so that repeated calls do not allocate fresh memory.
pub struct Segmenter<'a> {
    dict: &'a DictData,
    dag: Dag,
    route: Vec<(u32, f64)>,
    ranges: Vec<Range<usize>>,
    // Pre-computed HMM parallel arrays bridging HmmData -> HmmModel.
    hmm_keys: [Vec<u32>; NUM_STATES],
    hmm_values: [Vec<f64>; NUM_STATES],
    // Reusable Viterbi scratch buffers (avoids per-call allocation).
    viterbi_scratch: ViterbiScratch,
    // Flat emission tables for O(1) CJK lookup: one Vec<f64> of length
    // CJK_TABLE_LEN per HMM state.
    hmm_flat_emit: [Vec<f64>; NUM_STATES],
}

impl<'a> Segmenter<'a> {
    /// Create a new `Segmenter` backed by the given dictionary data.
    ///
    /// Pre-extracts the HMM emission parallel arrays from `HmmData` so
    /// that an `HmmModel` can be cheaply constructed on every call.
    /// Also pre-computes flat CJK emission tables for O(1) lookup.
    pub fn new(dict: &'a DictData) -> Self {
        let hmm_data = dict.hmm();

        let mut hmm_keys: [Vec<u32>; NUM_STATES] = [vec![], vec![], vec![], vec![]];
        let mut hmm_values: [Vec<f64>; NUM_STATES] = [vec![], vec![], vec![], vec![]];

        let emissions = [
            &hmm_data.emission_b,
            &hmm_data.emission_m,
            &hmm_data.emission_e,
            &hmm_data.emission_s,
        ];
        for (state, table) in emissions.iter().enumerate() {
            hmm_keys[state].reserve(table.len());
            hmm_values[state].reserve(table.len());
            for e in table.iter() {
                hmm_keys[state].push(e.codepoint);
                hmm_values[state].push(e.log_prob);
            }
        }

        // Build flat emission tables for O(1) CJK lookup.
        let mut hmm_flat_emit: [Vec<f64>; NUM_STATES] = [
            vec![UNSEEN_EMISSION_PENALTY; CJK_TABLE_LEN],
            vec![UNSEEN_EMISSION_PENALTY; CJK_TABLE_LEN],
            vec![UNSEEN_EMISSION_PENALTY; CJK_TABLE_LEN],
            vec![UNSEEN_EMISSION_PENALTY; CJK_TABLE_LEN],
        ];

        for state in 0..NUM_STATES {
            for (i, &key) in hmm_keys[state].iter().enumerate() {
                if key >= CJK_BASE && ((key - CJK_BASE) as usize) < CJK_TABLE_LEN {
                    hmm_flat_emit[state][(key - CJK_BASE) as usize] = hmm_values[state][i];
                }
            }
        }

        Self {
            dict,
            dag: Dag::new(),
            route: Vec::new(),
            ranges: Vec::new(),
            hmm_keys,
            hmm_values,
            viterbi_scratch: ViterbiScratch::new(),
            hmm_flat_emit,
        }
    }

    /// Segment `input` using the given `mode`, returning byte ranges
    /// into the original string.
    ///
    /// The returned slice is valid until the next call to `segment` or
    /// `segment_str`.
    pub fn segment(&mut self, input: &str, mode: SegmentMode) -> &[Range<usize>] {
        self.ranges.clear();

        if input.is_empty() {
            return &self.ranges;
        }

        let bytes = input.as_bytes();

        match mode {
            SegmentMode::Dag => self.segment_dag(input, bytes),
            SegmentMode::CutForSearch => {
                self.segment_dag(input, bytes);
                self.expand_for_search(input, bytes);
            },
            SegmentMode::Forward => {
                forward_max_match(bytes, self.dict.seg_trie(), &mut self.ranges);
            },
            SegmentMode::Reverse => {
                reverse_max_match(bytes, self.dict.seg_trie(), &mut self.ranges);
            },
            SegmentMode::Bidirectional => {
                bidirectional_max_match(bytes, self.dict.seg_trie(), &mut self.ranges);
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

    // -- DAG + DP + HMM pipeline ---------------------------------------------

    fn segment_dag(&mut self, input: &str, bytes: &[u8]) {
        let trie = self.dict.seg_trie();
        let total_freq = self.dict.total_freq() as f64;

        build_dag(bytes, trie, &mut self.dag);
        dp_route(&self.dag, total_freq, &mut self.route);

        let byte_to_char = &self.dag.byte_to_char;
        let num_chars = self.dag.num_chars();

        // Walk route to collect raw word ranges.
        let mut raw_ranges: Vec<Range<usize>> = Vec::new();
        let mut char_idx: usize = 0;
        let mut byte_pos: usize = 0;

        while char_idx < num_chars {
            let end_byte = self.route[char_idx].0 as usize;
            raw_ranges.push(byte_pos..end_byte);
            char_idx = byte_to_char[end_byte] as usize;
            byte_pos = end_byte;
        }

        // Build HMM model referencing pre-computed parallel arrays.
        let hmm_data = self.dict.hmm();
        let hmm_emissions: [HmmEmissionSeg; NUM_STATES] = [
            HmmEmissionSeg {
                keys: &self.hmm_keys[0],
                values: &self.hmm_values[0],
            },
            HmmEmissionSeg {
                keys: &self.hmm_keys[1],
                values: &self.hmm_values[1],
            },
            HmmEmissionSeg {
                keys: &self.hmm_keys[2],
                values: &self.hmm_values[2],
            },
            HmmEmissionSeg {
                keys: &self.hmm_keys[3],
                values: &self.hmm_values[3],
            },
        ];
        let hmm_model = HmmModel {
            initial: &hmm_data.initial,
            transition: &hmm_data.transition,
            emission: &hmm_emissions,
            flat_emit: Some(&self.hmm_flat_emit),
        };

        // HMM pass: merge consecutive single-unknown-CJK ranges.
        let mut i = 0;
        while i < raw_ranges.len() {
            let range = &raw_ranges[i];

            if is_single_unknown_cjk(bytes, range) {
                // Start of a potential OOV run.
                let run_start = i;
                let mut run_end = i + 1;
                while run_end < raw_ranges.len()
                    && is_single_unknown_cjk(bytes, &raw_ranges[run_end])
                {
                    run_end += 1;
                }
                if run_end - run_start > 1 {
                    // Multi-char OOV run: apply Viterbi.
                    let oov_start = raw_ranges[run_start].start;
                    let oov_end = raw_ranges[run_end - 1].end;
                    let oov_chars: Vec<char> = input[oov_start..oov_end].chars().collect();
                    viterbi(
                        &hmm_model,
                        &oov_chars,
                        oov_start,
                        &mut self.viterbi_scratch,
                        &mut self.ranges,
                    );
                    i = run_end;
                } else {
                    self.ranges.push(range.clone());
                    i += 1;
                }
            } else {
                self.ranges.push(range.clone());
                i += 1;
            }
        }
    }

    // -- cut_for_search expansion -----------------------------------------------

    /// Post-process DAG segments: for each word longer than 2 characters,
    /// emit in-dictionary 2-char and 3-char substrings before the full word.
    /// Produces overlapping ranges suitable for search indexing (jieba-style
    /// `cut_for_search`).
    fn expand_for_search(&mut self, input: &str, bytes: &[u8]) {
        let trie = self.dict.seg_trie();

        // Swap out the DAG ranges so we can iterate them while building new ones.
        let dag_ranges = core::mem::take(&mut self.ranges);
        self.ranges.reserve(dag_ranges.len() * 2);

        for range in &dag_ranges {
            let word = &input[range.start..range.end];
            let char_count = word.chars().count();

            if char_count > 2 {
                // Collect character byte positions (absolute) for this word.
                let char_positions: Vec<usize> = word
                    .char_indices()
                    .map(|(i, _)| range.start + i)
                    .chain(core::iter::once(range.end))
                    .collect();

                // Emit 2-char substrings found in the dictionary.
                for i in 0..char_count - 1 {
                    let start = char_positions[i];
                    let end = char_positions[i + 2];
                    if trie.exact_match(&bytes[start..end]).is_some() {
                        self.ranges.push(start..end);
                    }
                }

                // Emit 3-char substrings found in the dictionary (if word > 3 chars).
                if char_count > 3 {
                    for i in 0..char_count - 2 {
                        let start = char_positions[i];
                        let end = char_positions[i + 3];
                        if trie.exact_match(&bytes[start..end]).is_some() {
                            self.ranges.push(start..end);
                        }
                    }
                }
            }

            // Always emit the original word.
            self.ranges.push(range.clone());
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
}
