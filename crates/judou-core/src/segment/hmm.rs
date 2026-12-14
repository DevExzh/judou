// crates/judou-core/src/segment/hmm.rs

use core::ops::Range;

use crate::dict::HmmEmission as DictEmission;

/// HMM states for Chinese word segmentation.
/// B = Begin (first char of multi-char word)
/// M = Middle (interior char of multi-char word)
/// E = End (last char of multi-char word)
/// S = Single (single-char word)
pub const B: usize = 0;
pub const M: usize = 1;
pub const E: usize = 2;
pub const S: usize = 3;
pub const NUM_STATES: usize = 4;

/// Valid transitions: state -> list of successor states.
/// B -> {M, E}
/// M -> {M, E}
/// E -> {B, S}
/// S -> {B, S}
const TRANSITIONS: [[usize; 2]; NUM_STATES] = [
    [M, E], // from B
    [M, E], // from M
    [B, S], // from E
    [B, S], // from S
];

/// HMM model with references to pre-computed probability tables.
///
/// All probabilities are stored as `ln(prob)` (natural log).
pub struct HmmModel<'a> {
    /// Initial state log-probabilities. Length = NUM_STATES.
    pub initial: &'a [f64; NUM_STATES],
    /// Transition log-probabilities. `transition[from][to]`.
    /// Shape: `[NUM_STATES][NUM_STATES]`. Invalid transitions store `f64::NEG_INFINITY`.
    pub transition: &'a [[f64; NUM_STATES]; NUM_STATES],
    /// Per-state emission tables.
    pub emission: &'a [HmmEmission<'a>; NUM_STATES],
    /// Optional flat emission tables for O(1) CJK lookup.
    /// Each inner `Vec<f64>` has `CJK_TABLE_LEN` entries, indexed by
    /// `(codepoint - CJK_BASE)`. When `Some`, CJK codepoints bypass the
    /// binary-search path in `HmmEmission::get`.
    pub flat_emit: Option<&'a [Vec<f64>; NUM_STATES]>,
}

/// Emission probability table for a single HMM state.
///
/// Keys are Unicode codepoints stored as a sorted `u32` array.
/// Values are the corresponding `ln(prob)` entries.
/// Lookup is via binary search on `keys`.
pub struct HmmEmission<'a> {
    /// Sorted codepoint keys.
    pub keys: &'a [u32],
    /// Corresponding log-probability values. Same length as `keys`.
    pub values: &'a [f64],
}

impl<'a> HmmEmission<'a> {
    /// Look up the emission log-probability for `codepoint`.
    /// Returns a large negative value if the codepoint is not found.
    pub fn get(&self, codepoint: u32) -> f64 {
        match self.keys.binary_search(&codepoint) {
            Ok(idx) => self.values[idx],
            Err(_) => UNSEEN_EMISSION_PENALTY,
        }
    }
}

/// CJK Unified Ideographs range used for flat emission tables.
pub(crate) const CJK_BASE: u32 = 0x4E00;
pub(crate) const CJK_TABLE_LEN: usize = 0x5200;
/// Floor log-probability for unseen emission codepoints.
pub(crate) const UNSEEN_EMISSION_PENALTY: f64 = -20.0;

/// Reusable scratch buffers for the Viterbi algorithm.
///
/// Storing these in the `Segmenter` avoids fresh heap allocations on
/// every call to `viterbi()`. The buffers are resized in-place: when
/// the next input is shorter than a previous one, the existing capacity
/// is reused without re-allocating.
pub struct ViterbiScratch {
    prob: Vec<[f64; NUM_STATES]>,
    prev: Vec<[usize; NUM_STATES]>,
    states: Vec<usize>,
    /// Codepoints of the run being decoded (`viterbi_str`).
    cps: Vec<u32>,
    /// Back-pointers of `viterbi_str`, one byte per state.
    prev_u8: Vec<[u8; NUM_STATES]>,
}

impl Default for ViterbiScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl ViterbiScratch {
    /// Create an empty scratch space (no allocation until first use).
    pub fn new() -> Self {
        Self {
            prob: Vec::new(),
            prev: Vec::new(),
            states: Vec::new(),
            cps: Vec::new(),
            prev_u8: Vec::new(),
        }
    }
}

/// Look up emission log-probability for `state` and `codepoint`.
///
/// When flat emission tables are available, CJK codepoints in
/// `[CJK_BASE, CJK_BASE + CJK_TABLE_LEN)` use O(1) direct indexing.
/// All other codepoints (and the `None` case) fall back to the
/// binary-search `HmmEmission::get`.
#[inline]
fn emit_prob(model: &HmmModel, state: usize, cp: u32) -> f64 {
    if let Some(flat) = model.flat_emit
        && cp >= CJK_BASE
        && ((cp - CJK_BASE) as usize) < CJK_TABLE_LEN
    {
        return flat[state][(cp - CJK_BASE) as usize];
    }
    model.emission[state].get(cp)
}

/// Run the Viterbi algorithm on a sequence of characters and produce
/// word boundary byte ranges.
///
/// `chars` is the sequence of Unicode characters to segment.
/// `scratch` provides reusable buffers that are resized in-place.
/// `result` receives `Range<usize>` values representing byte ranges
/// in the original input. The caller must provide the byte offset of
/// the first character in `byte_offset_start` so that the ranges are
/// relative to the full input string.
///
/// The state sequence is converted to word boundaries:
/// - B starts a new word.
/// - M continues the current word.
/// - E ends the current word (the range is emitted).
/// - S is a single-character word (emitted immediately).
#[allow(clippy::needless_range_loop)]
pub fn viterbi(
    model: &HmmModel,
    chars: &[char],
    byte_offset_start: usize,
    scratch: &mut ViterbiScratch,
    result: &mut Vec<Range<usize>>,
) {
    let n = chars.len();
    if n == 0 {
        return;
    }

    // Resize scratch buffers in-place (reuses existing capacity).
    scratch.prob.clear();
    scratch.prob.resize(n, [f64::NEG_INFINITY; NUM_STATES]);
    scratch.prev.clear();
    scratch.prev.resize(n, [0_usize; NUM_STATES]);

    // Initialization (t = 0).
    let cp0 = chars[0] as u32;
    for s in 0..NUM_STATES {
        scratch.prob[0][s] = model.initial[s] + emit_prob(model, s, cp0);
    }

    // Recursion (t = 1..n-1).
    for t in 1..n {
        let cp = chars[t] as u32;
        for s in 0..NUM_STATES {
            let emit = emit_prob(model, s, cp);
            let mut best_prob = f64::NEG_INFINITY;
            let mut best_prev = 0_usize;

            // Only consider valid predecessors.
            // A state `p` can transition to `s` if `s` is in TRANSITIONS[p].
            for p in 0..NUM_STATES {
                if TRANSITIONS[p].contains(&s) {
                    let score = scratch.prob[t - 1][p] + model.transition[p][s] + emit;
                    if score > best_prob {
                        best_prob = score;
                        best_prev = p;
                    }
                }
            }

            scratch.prob[t][s] = best_prob;
            scratch.prev[t][s] = best_prev;
        }
    }

    // Termination: pick the best final state.
    // Valid final states are E and S (a word must end).
    let mut best_state = E;
    if scratch.prob[n - 1][S] > scratch.prob[n - 1][E] {
        best_state = S;
    }

    // Backtrace to recover the state sequence.
    scratch.states.clear();
    scratch.states.resize(n, 0_usize);
    scratch.states[n - 1] = best_state;
    for t in (0..n - 1).rev() {
        scratch.states[t] = scratch.prev[t + 1][scratch.states[t + 1]];
    }

    // Convert state sequence to byte ranges.
    states_to_ranges(chars, &scratch.states, byte_offset_start, result);
}

/// Emission log-probabilities of all four states for one codepoint.
pub(crate) type EmitRow = [f64; NUM_STATES];

/// HMM tables in the layout used by [`viterbi_str`].
pub(crate) struct FastHmm<'a> {
    pub initial: &'a [f64; NUM_STATES],
    pub transition: &'a [[f64; NUM_STATES]; NUM_STATES],
    /// `flat[cp - CJK_BASE]` holds the four emission log-probabilities of a
    /// CJK Unified Ideograph (length `CJK_TABLE_LEN`).
    pub flat: &'a [EmitRow],
    /// Per-state emission tables sorted by codepoint, binary-searched for
    /// codepoints outside the flat range.
    pub emission: [&'a [DictEmission]; NUM_STATES],
}

impl FastHmm<'_> {
    #[inline(always)]
    fn emit(&self, cp: u32) -> EmitRow {
        let idx = cp.wrapping_sub(CJK_BASE) as usize;
        if let Some(row) = self.flat.get(idx) {
            *row
        } else {
            // Same search as `HmmEmission::get` over the same sorted keys.
            let get =
                |table: &[DictEmission]| match table.binary_search_by_key(&cp, |e| e.codepoint) {
                    Ok(idx) => table[idx].log_prob,
                    Err(_) => UNSEEN_EMISSION_PENALTY,
                };
            [
                get(self.emission[B]),
                get(self.emission[M]),
                get(self.emission[E]),
                get(self.emission[S]),
            ]
        }
    }
}

/// Best of two predecessors with [`viterbi`]'s tie-breaking: candidates are
/// tried in ascending state order with a strict `>` against an initial
/// `(-inf, 0)`, so if neither beats `-inf` the back-pointer is `0`.
#[inline(always)]
fn best2(p0: usize, s0: f64, p1: usize, s1: f64) -> (f64, u8) {
    let mut best = f64::NEG_INFINITY;
    let mut prev = 0u8;
    if s0 > best {
        best = s0;
        prev = p0 as u8;
    }
    if s1 > best {
        best = s1;
        prev = p1 as u8;
    }
    (best, prev)
}

/// [`viterbi`] over the characters of `run`, without materialising a
/// `Vec<char>` and with one emission-table row per character.
///
/// Produces bit-identical scores (same additions in the same order) and
/// therefore the same state sequence and ranges as [`viterbi`] with the
/// equivalent [`HmmModel`].
pub(crate) fn viterbi_str(
    model: &FastHmm<'_>,
    run: &str,
    byte_offset_start: usize,
    scratch: &mut ViterbiScratch,
    result: &mut Vec<Range<usize>>,
) {
    scratch.cps.clear();
    scratch.cps.extend(run.chars().map(|c| c as u32));
    let cps = &scratch.cps[..];
    let n = cps.len();
    if n == 0 {
        return;
    }

    scratch.prev_u8.clear();
    scratch.prev_u8.resize(n, [0; NUM_STATES]);
    let prev = &mut scratch.prev_u8[..];
    let tr = model.transition;

    let e0 = model.emit(cps[0]);
    let mut p = [0.0f64; NUM_STATES];
    for st in 0..NUM_STATES {
        p[st] = model.initial[st] + e0[st];
    }

    for t in 1..n {
        let em = model.emit(cps[t]);
        // Legal predecessors, ascending: B <- {E, S}; M, E <- {B, M}; S <- {E, S}.
        let (pb, bb) = best2(E, p[E] + tr[E][B] + em[B], S, p[S] + tr[S][B] + em[B]);
        let (pm, bm) = best2(B, p[B] + tr[B][M] + em[M], M, p[M] + tr[M][M] + em[M]);
        let (pe, be) = best2(B, p[B] + tr[B][E] + em[E], M, p[M] + tr[M][E] + em[E]);
        let (ps, bs) = best2(E, p[E] + tr[E][S] + em[S], S, p[S] + tr[S][S] + em[S]);
        p = [pb, pm, pe, ps];
        prev[t] = [bb, bm, be, bs];
    }

    // Termination: valid final states are E and S.
    let mut state = if p[S] > p[E] { S } else { E };

    // Backtrace into `prev[t][0]` (no longer needed) to avoid another buffer.
    for t in (0..n).rev() {
        let before = prev[t][state] as usize;
        prev[t][0] = state as u8;
        state = before;
    }

    // Convert the state sequence to byte ranges (as `states_to_ranges`).
    let mut byte_pos = byte_offset_start;
    let mut word_start = byte_pos;
    let mut last = S;
    for (t, &cp) in cps.iter().enumerate() {
        let ch_len = utf8_len(cp);
        last = prev[t][0] as usize;
        match last {
            B => word_start = byte_pos,
            M => {},
            E => result.push(word_start..byte_pos + ch_len),
            _ => result.push(byte_pos..byte_pos + ch_len),
        }
        byte_pos += ch_len;
    }
    if last == B || last == M {
        result.push(word_start..byte_pos);
    }
}

/// UTF-8 length of a valid scalar value.
#[inline(always)]
fn utf8_len(cp: u32) -> usize {
    1 + (cp >= 0x80) as usize + (cp >= 0x800) as usize + (cp >= 0x1_0000) as usize
}

/// Convert a state sequence (B/M/E/S) into word-boundary byte ranges.
///
/// Rules:
/// - B: start a new word.
/// - M: continue the current word.
/// - E: end the current word, emit range.
/// - S: emit a single-character word.
fn states_to_ranges(
    chars: &[char],
    states: &[usize],
    byte_offset_start: usize,
    result: &mut Vec<Range<usize>>,
) {
    let mut byte_pos = byte_offset_start;
    let mut word_start = byte_pos;

    for (i, &state) in states.iter().enumerate() {
        let ch_len = chars[i].len_utf8();

        match state {
            B => {
                // Start a new word.
                word_start = byte_pos;
            },
            M => {
                // Continue current word (no action needed).
            },
            E => {
                // End current word.
                result.push(word_start..byte_pos + ch_len);
            },
            S => {
                // Single-character word.
                result.push(byte_pos..byte_pos + ch_len);
            },
            _ => {
                // Should not happen with 4 states.
                result.push(byte_pos..byte_pos + ch_len);
            },
        }

        byte_pos += ch_len;
    }

    // If the sequence ends in B or M (shouldn't happen with valid
    // constraints, but handle gracefully), emit the remaining range.
    if !states.is_empty() {
        let last = *states.last().unwrap();
        if last == B || last == M {
            result.push(word_start..byte_pos);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- HmmEmission binary search ----

    #[test]
    fn emission_get_found() {
        let keys: &[u32] = &[0x4E00, 0x4E01, 0x4E02];
        let values: &[f64] = &[-1.0, -2.0, -3.0];
        let emission = HmmEmission { keys, values };

        assert_eq!(emission.get(0x4E00), -1.0);
        assert_eq!(emission.get(0x4E01), -2.0);
        assert_eq!(emission.get(0x4E02), -3.0);
    }

    #[test]
    fn emission_get_not_found() {
        let keys: &[u32] = &[0x4E00, 0x4E02];
        let values: &[f64] = &[-1.0, -3.0];
        let emission = HmmEmission { keys, values };

        assert_eq!(emission.get(0x4E01), -20.0); // floor penalty
    }

    #[test]
    fn emission_get_empty() {
        let emission = HmmEmission {
            keys: &[],
            values: &[],
        };
        assert_eq!(emission.get(0x4E00), -20.0);
    }

    // ---- states_to_ranges ----

    #[test]
    fn states_to_ranges_single_char_s() {
        let chars = &['我']; // 3 bytes
        let states = &[S];
        let mut result = Vec::new();
        states_to_ranges(chars, states, 0, &mut result);
        assert_eq!(result, vec![0..3]);
    }

    #[test]
    fn states_to_ranges_two_char_word_be() {
        let chars = &['我', '们']; // 3 + 3 = 6 bytes
        let states = &[B, E];
        let mut result = Vec::new();
        states_to_ranges(chars, states, 0, &mut result);
        assert_eq!(result, vec![0..6]);
    }

    #[test]
    fn states_to_ranges_three_char_word_bme() {
        let chars = &['北', '京', '市']; // 3 + 3 + 3 = 9 bytes
        let states = &[B, M, E];
        let mut result = Vec::new();
        states_to_ranges(chars, states, 0, &mut result);
        assert_eq!(result, vec![0..9]);
    }

    #[test]
    fn states_to_ranges_mixed() {
        // "我们喜欢" -> "我们" (BE) + "喜欢" (BE)
        let chars = &['我', '们', '喜', '欢'];
        let states = &[B, E, B, E];
        let mut result = Vec::new();
        states_to_ranges(chars, states, 0, &mut result);
        assert_eq!(result, vec![0..6, 6..12]);
    }

    #[test]
    fn states_to_ranges_all_singles() {
        let chars = &['我', '是'];
        let states = &[S, S];
        let mut result = Vec::new();
        states_to_ranges(chars, states, 0, &mut result);
        assert_eq!(result, vec![0..3, 3..6]);
    }

    #[test]
    fn states_to_ranges_with_byte_offset() {
        // Start at byte offset 10 (e.g., after ASCII prefix).
        let chars = &['我'];
        let states = &[S];
        let mut result = Vec::new();
        states_to_ranges(chars, states, 10, &mut result);
        assert_eq!(result, vec![10..13]);
    }

    #[test]
    fn states_to_ranges_empty() {
        let mut result = Vec::new();
        states_to_ranges(&[], &[], 0, &mut result);
        assert!(result.is_empty());
    }

    // ---- viterbi with synthetic model ----

    /// Build a simple HMM model that strongly favors "S S" for two
    /// characters (i.e., each character is its own word).
    fn make_all_singles_model() -> (
        [f64; NUM_STATES],
        [[f64; NUM_STATES]; NUM_STATES],
        [HmmEmission<'static>; NUM_STATES],
    ) {
        // Initial: strongly favor S.
        let initial = [-10.0, -10.0, -10.0, -0.1]; // S is most likely

        // Transition: S -> S is strongly favored.
        let mut transition = [[f64::NEG_INFINITY; NUM_STATES]; NUM_STATES];
        // Valid transitions only:
        transition[B][M] = -10.0;
        transition[B][E] = -10.0;
        transition[M][M] = -10.0;
        transition[M][E] = -10.0;
        transition[E][B] = -10.0;
        transition[E][S] = -10.0;
        transition[S][B] = -10.0;
        transition[S][S] = -0.1; // strongly favor S -> S

        // Emission: all states emit all characters with equal probability,
        // but S has a bonus.
        static KEYS_B: [u32; 0] = [];
        static VALS_B: [f64; 0] = [];
        static KEYS_M: [u32; 0] = [];
        static VALS_M: [f64; 0] = [];
        static KEYS_E: [u32; 0] = [];
        static VALS_E: [f64; 0] = [];
        static KEYS_S: [u32; 0] = [];
        static VALS_S: [f64; 0] = [];

        let emission = [
            HmmEmission {
                keys: &KEYS_B,
                values: &VALS_B,
            }, // B
            HmmEmission {
                keys: &KEYS_M,
                values: &VALS_M,
            }, // M
            HmmEmission {
                keys: &KEYS_E,
                values: &VALS_E,
            }, // E
            HmmEmission {
                keys: &KEYS_S,
                values: &VALS_S,
            }, // S
        ];

        (initial, transition, emission)
    }

    #[test]
    fn viterbi_all_singles() {
        let (initial, transition, emission) = make_all_singles_model();
        let model = HmmModel {
            initial: &initial,
            transition: &transition,
            emission: &emission,
            flat_emit: None,
        };

        let chars: Vec<char> = "我们".chars().collect();
        let mut scratch = ViterbiScratch::new();
        let mut result = Vec::new();
        viterbi(&model, &chars, 0, &mut scratch, &mut result);

        // With the all-singles model, each character should be its own word.
        assert_eq!(result, vec![0..3, 3..6]);
    }

    /// Build a model that favors "B E" (two-char words).
    fn make_compound_model() -> (
        [f64; NUM_STATES],
        [[f64; NUM_STATES]; NUM_STATES],
        [HmmEmission<'static>; NUM_STATES],
    ) {
        // Initial: favor B.
        let initial = [-0.1, -10.0, -10.0, -10.0]; // B is most likely

        let mut transition = [[f64::NEG_INFINITY; NUM_STATES]; NUM_STATES];
        transition[B][M] = -10.0;
        transition[B][E] = -0.1; // B -> E strongly favored
        transition[M][M] = -10.0;
        transition[M][E] = -10.0;
        transition[E][B] = -0.1; // E -> B for next word
        transition[E][S] = -10.0;
        transition[S][B] = -10.0;
        transition[S][S] = -10.0;

        static KEYS: [u32; 0] = [];
        static VALS: [f64; 0] = [];

        let emission = [
            HmmEmission {
                keys: &KEYS,
                values: &VALS,
            },
            HmmEmission {
                keys: &KEYS,
                values: &VALS,
            },
            HmmEmission {
                keys: &KEYS,
                values: &VALS,
            },
            HmmEmission {
                keys: &KEYS,
                values: &VALS,
            },
        ];

        (initial, transition, emission)
    }

    #[test]
    fn viterbi_compound_words() {
        let (initial, transition, emission) = make_compound_model();
        let model = HmmModel {
            initial: &initial,
            transition: &transition,
            emission: &emission,
            flat_emit: None,
        };

        let chars: Vec<char> = "我们喜欢".chars().collect(); // 4 chars
        let mut scratch = ViterbiScratch::new();
        let mut result = Vec::new();
        viterbi(&model, &chars, 0, &mut scratch, &mut result);

        // Model favors B-E pairs, so we expect two two-char words.
        assert_eq!(result, vec![0..6, 6..12]);
    }

    #[test]
    fn viterbi_empty_input() {
        let (initial, transition, emission) = make_all_singles_model();
        let model = HmmModel {
            initial: &initial,
            transition: &transition,
            emission: &emission,
            flat_emit: None,
        };

        let mut scratch = ViterbiScratch::new();
        let mut result = Vec::new();
        viterbi(&model, &[], 0, &mut scratch, &mut result);

        assert!(result.is_empty());
    }

    #[test]
    fn viterbi_single_char() {
        let (initial, transition, emission) = make_all_singles_model();
        let model = HmmModel {
            initial: &initial,
            transition: &transition,
            emission: &emission,
            flat_emit: None,
        };

        let chars: Vec<char> = "我".chars().collect();
        let mut scratch = ViterbiScratch::new();
        let mut result = Vec::new();
        viterbi(&model, &chars, 0, &mut scratch, &mut result);

        // Single character should be labeled S.
        assert_eq!(result, vec![0..3]);
    }

    #[test]
    fn viterbi_with_byte_offset() {
        let (initial, transition, emission) = make_all_singles_model();
        let model = HmmModel {
            initial: &initial,
            transition: &transition,
            emission: &emission,
            flat_emit: None,
        };

        let chars: Vec<char> = "我".chars().collect();
        let mut scratch = ViterbiScratch::new();
        let mut result = Vec::new();
        viterbi(&model, &chars, 15, &mut scratch, &mut result);

        assert_eq!(result, vec![15..18]);
    }

    // ---- transition constraint validation ----

    #[test]
    fn valid_transitions_are_correct() {
        // B -> M, E
        assert_eq!(TRANSITIONS[B], [M, E]);
        // M -> M, E
        assert_eq!(TRANSITIONS[M], [M, E]);
        // E -> B, S
        assert_eq!(TRANSITIONS[E], [B, S]);
        // S -> B, S
        assert_eq!(TRANSITIONS[S], [B, S]);
    }
}
