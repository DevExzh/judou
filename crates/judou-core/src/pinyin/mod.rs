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

pub mod syllable;
pub use syllable::PinyinSyllable;

pub(crate) mod tables;

pub(crate) mod gather;

mod sandhi;

use std::cell::RefCell;

use crate::dict::DictData;
use crate::trie::DATrie;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// First codepoint in the CJK Unified Ideographs block (U+4E00).
const CJK_BASE: u32 = 0x4E00;

/// One past the last codepoint covered by the flat table.
const CJK_LIMIT: u32 = CJK_BASE + 0x5200;

/// Sentinel value in the flat table indicating a polyphonic character.
const POLYPHONIC: u16 = 0xFFFF;

/// Sentinel syllable index used in the cross-run sandhi buffer for
/// slots that carry no tone-marked syllable (ASCII passthrough,
/// punctuation, or a non-pinyin fallback). Re-exported as a local
/// alias for [`sandhi::ASCII_SENTINEL`] so cross-ASCII-gap patterns
/// (e.g. `"不 对"`) fire correctly.
const SANDHI_SENTINEL: u16 = sandhi::ASCII_SENTINEL;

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
    /// Takes precedence over [`Self::neutral_tone_with_five`] behaviour
    /// for ü and over the default `v` fallback in number/plain styles.
    /// Default: `false`.
    pub v_to_u: bool,
    /// If `true`, neutral-tone syllables carry a `5` suffix in number
    /// styles; if `false`, the suffix is omitted. Default: `true`
    /// (matches current judou behaviour).
    pub neutral_tone_with_five: bool,
    /// If `true` (pypinyin strict), `y` and `w` are NOT treated as
    /// initials: `yi`, `wu`, `yu` etc. yield an empty `Initial` /
    /// `FirstLetter`. Default: `false` (pinyin-pro-like behaviour).
    pub strict_initial: bool,
    /// Reserved for future use: when `true`, `convert` joins heteronym
    /// readings within a single syllable output. Currently honoured only
    /// by [`PinyinConverter::convert_heteronym_with`]. Default: `false`.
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

/// Reusable scratch buffers for CJK-run codepoint decoding and
/// SIMD-gather syllable indices. Owned by `PinyinConverter` and
/// reused across calls to keep zero allocations in the hot path.
///
/// Fields are not yet read in the hot path; Tasks 10/11/12 wire them
/// into `convert_raw`, `convert_tonemark_borrowed`, and the heteronym
/// gather path respectively.
#[derive(Default)]
#[allow(dead_code)]
pub(crate) struct Scratch {
    pub codepoints: Vec<u32>,
    pub indices: Vec<u16>,
}

/// Converts Chinese text to pinyin readings.
///
/// Holds references to the flat lookup table (fast path) and the phrase
/// trie (slow path). The struct is cheap to construct -- it borrows
/// static data and allocates only a small `Vec<&str>` for syllable
/// references.
pub struct PinyinConverter<'a> {
    flat_table: &'a [u16; 0x5200],
    phrase_trie: &'a DATrie<'static>,
    char_trie: &'a DATrie<'static>,
    syllables: &'a [String],
    syllable_refs: Vec<&'a str>,
    #[allow(dead_code)]
    scratch: RefCell<Scratch>,
}

impl<'a> PinyinConverter<'a> {
    /// Create a pinyin converter from dictionary data.
    pub fn new(dict: &'a DictData) -> Self {
        let syllables = dict.syllables();
        let syllable_refs: Vec<&'a str> = syllables.iter().map(|s| s.as_str()).collect();
        // Force sandhi lookup tables off the hot path into construction.
        let _ = sandhi::sandhi_map();
        let _ = sandhi::sandhi_yi_tone23();
        Self {
            flat_table: dict.pinyin_char_table(),
            phrase_trie: dict.pinyin_phrase_trie(),
            char_trie: dict.pinyin_char_trie(),
            syllables,
            syllable_refs,
            scratch: RefCell::new(Scratch::default()),
        }
    }

    /// Return the minimum capacity of the two scratch buffers.
    ///
    /// Used by tests to assert the scratch grows monotonically across
    /// calls. Taking the `min` of both capacities is a safe accessor for
    /// the "grows monotonically across both buffers" invariant.
    #[cfg(test)]
    pub(crate) fn scratch_capacity(&self) -> usize {
        let s = self.scratch.borrow();
        s.codepoints.capacity().min(s.indices.capacity())
    }

    /// Test-only helper: manually reserve capacity in both scratch
    /// buffers. Used to verify the accessor reflects manual reserves.
    #[cfg(test)]
    pub(crate) fn scratch_reserve_for_test(&self, n: usize) {
        let mut s = self.scratch.borrow_mut();
        s.codepoints.reserve(n);
        s.indices.reserve(n);
    }

    /// Convert input text to pinyin, returning one syllable string per
    /// CJK character and passing through non-CJK characters unchanged.
    ///
    /// # Arguments
    ///
    /// * `input` - UTF-8 input text.
    /// * `style` - The desired pinyin output style.
    ///
    /// # Returns
    ///
    /// A `Vec<String>` with one entry per character in the input. CJK
    /// characters are mapped to their pinyin reading; non-CJK characters
    /// are passed through as-is.
    pub fn convert(&self, input: &str, style: PinyinStyle) -> Vec<String> {
        let (tone_mark_result, has_pinyin) = self.convert_raw(input);

        // Format to the requested style. Only format entries with pinyin
        // readings; passthrough entries are kept as-is.
        if style == PinyinStyle::ToneMark {
            tone_mark_result
        } else {
            tone_mark_result
                .iter()
                .zip(has_pinyin.iter())
                .map(|(s, &is_pinyin)| {
                    if is_pinyin {
                        format_syllable(s, style)
                    } else {
                        s.clone()
                    }
                })
                .collect()
        }
    }

    /// Core conversion pass. Produces tone-mark syllables (with sandhi
    /// applied) plus a parallel `Vec<bool>` where `true` marks entries
    /// that came from a CJK pinyin reading and `false` marks passthrough
    /// characters. Used by both [`Self::convert`] and
    /// [`Self::convert_with`] to avoid a second O(n) scan for
    /// classification.
    fn convert_raw(&self, input: &str) -> (Vec<String>, Vec<bool>) {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos: usize = 0;

        // Collect tone-mark results first, then apply sandhi, then format.
        let mut tone_mark_result: Vec<String> = Vec::with_capacity(input.len() / 2);
        // Track the input character for each result entry (for sandhi context).
        let mut input_chars: Vec<char> = Vec::with_capacity(input.len() / 2);
        // Track which entries have pinyin readings (vs passthrough).
        let mut has_pinyin: Vec<bool> = Vec::with_capacity(input.len() / 2);
        // Parallel syllable indices for index-based sandhi. Passthrough
        // slots hold `SANDHI_SENTINEL` so cross-ASCII-gap rules (e.g.
        // 不 对) still fire.
        let mut sandhi_indices: Vec<u16> = Vec::with_capacity(input.len() / 2);

        // Per-run byte offsets within `input` for each codepoint collected
        // into the scratch buffer. Cleared & reused across runs. Lives
        // outside the loop so its allocation is amortized across the call.
        let mut run_byte_offsets: Vec<usize> = Vec::new();

        while pos < len {
            // --- ASCII fast lane ---
            let skip = crate::simd::ascii_skip(&bytes[pos..]);
            if skip > 0 {
                for i in 0..skip {
                    tone_mark_result.push(input[pos + i..pos + i + 1].to_owned());
                    input_chars.push(bytes[pos + i] as char);
                    has_pinyin.push(false);
                    sandhi_indices.push(SANDHI_SENTINEL);
                }
                pos += skip;
                continue;
            }

            // --- Collect a non-ASCII run into the scratch buffer and
            // SIMD-gather syllable indices in one batch. The run runs from
            // `pos` until the next ASCII byte (or end of input). Phrase-trie
            // lookahead and polyphonic disambiguation remain per-position.
            let run_start = pos;
            run_byte_offsets.clear();
            {
                let mut scratch = self.scratch.borrow_mut();
                let Scratch {
                    codepoints,
                    indices,
                } = &mut *scratch;
                codepoints.clear();
                let mut scan = pos;
                while scan < len {
                    let b = bytes[scan];
                    if b < 0x80 {
                        break;
                    }
                    // SAFETY: `input` is valid UTF-8, so any non-ASCII byte
                    // begins a valid multi-byte sequence.
                    let ch = input[scan..].chars().next().unwrap();
                    run_byte_offsets.push(scan);
                    codepoints.push(ch as u32);
                    scan += ch.len_utf8();
                }
                gather::gather_cjk_run(codepoints, &self.flat_table[..], indices);
            }

            // Walk the run. `i` indexes into the run (scratch buffers /
            // run_byte_offsets). `pos` tracks absolute byte offset so the
            // outer loop and phrase-trie lookahead stay in sync with the
            // input slice.
            let run_len = run_byte_offsets.len();
            let mut i = 0;
            while i < run_len {
                debug_assert_eq!(pos, run_byte_offsets[i]);
                let cp = {
                    let scratch = self.scratch.borrow();
                    scratch.codepoints[i]
                };
                // SAFETY: cp was decoded from valid UTF-8 above.
                let ch = unsafe { char::from_u32_unchecked(cp) };
                let ch_len = ch.len_utf8();

                if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                    // First try multi-char phrase match at this position.
                    // This handles phrases like 多重 where the first char
                    // is monophonic but the phrase has context-dependent
                    // readings. Phrase indices come from the phrase trie,
                    // NOT from the SIMD gather.
                    let tail = &bytes[pos..];
                    if let Some((matched_len, value_bytes)) =
                        self.phrase_trie.longest_prefix_match(tail)
                        && matched_len > ch_len
                    {
                        let char_count = input[pos..pos + matched_len].chars().count();
                        let indices = self
                            .phrase_trie
                            .get_phrase_pinyin_indices(value_bytes, char_count);
                        if !indices.is_empty() {
                            let consumed_chars: Vec<char> =
                                input[pos..pos + matched_len].chars().collect();
                            for (k, &idx) in indices.iter().enumerate() {
                                tone_mark_result.push(self.syllable_str(idx).to_owned());
                                input_chars.push(if k < consumed_chars.len() {
                                    consumed_chars[k]
                                } else {
                                    ch
                                });
                                has_pinyin.push(true);
                                sandhi_indices.push(idx);
                            }
                            pos += matched_len;
                            // Skip forward in the run by the number of
                            // codepoints the phrase consumed. If the phrase
                            // reached past the current run, break out so the
                            // outer loop re-enters at the new `pos`.
                            let new_i = run_byte_offsets[i..]
                                .iter()
                                .position(|&off| off >= pos)
                                .map(|rel| i + rel);
                            match new_i {
                                Some(n) => i = n,
                                None => {
                                    i = run_len;
                                }
                            }
                            continue;
                        }
                    }

                    // No multi-char phrase match — use the SIMD-gathered
                    // syllable index for the monophonic fast path.
                    let syllable_idx = {
                        let scratch = self.scratch.borrow();
                        scratch.indices[i]
                    };

                    if syllable_idx == POLYPHONIC {
                        let (idx_vec, consumed) = self.disambiguate_phrase_indexed(input, pos, ch);
                        let consumed_chars: Vec<char> =
                            input[pos..pos + consumed].chars().collect();
                        for (k, &idx) in idx_vec.iter().enumerate() {
                            let syl = if idx == SANDHI_SENTINEL {
                                "?".to_owned()
                            } else {
                                self.syllable_str(idx).to_owned()
                            };
                            tone_mark_result.push(syl);
                            input_chars.push(if k < consumed_chars.len() {
                                consumed_chars[k]
                            } else {
                                ch
                            });
                            has_pinyin.push(true);
                            sandhi_indices.push(idx);
                        }
                        pos += consumed;
                        let new_i = run_byte_offsets[i..]
                            .iter()
                            .position(|&off| off >= pos)
                            .map(|rel| i + rel);
                        match new_i {
                            Some(n) => i = n,
                            None => {
                                i = run_len;
                            },
                        }
                        continue;
                    } else {
                        let syllable = self.syllable_str(syllable_idx);
                        tone_mark_result.push(syllable.to_owned());
                        input_chars.push(ch);
                        has_pinyin.push(true);
                        sandhi_indices.push(syllable_idx);
                    }
                } else {
                    // Not in the flat table range — try char trie for CJK
                    // Extension A/B and special characters like 〇 (U+3007).
                    // The SIMD gather wrote 0 here (out-of-range sentinel).
                    if let Some(reading_idx) = self.char_trie.default_reading(ch) {
                        tone_mark_result.push(self.syllable_str(reading_idx).to_owned());
                        input_chars.push(ch);
                        has_pinyin.push(true);
                        sandhi_indices.push(reading_idx);
                    } else {
                        tone_mark_result.push(ch.to_string());
                        input_chars.push(ch);
                        has_pinyin.push(false);
                        sandhi_indices.push(SANDHI_SENTINEL);
                    }
                }

                pos += ch_len;
                i += 1;
            }

            // Sanity: the run must have advanced `pos` past `run_start`,
            // otherwise the outer loop would spin forever.
            debug_assert!(pos > run_start || run_len == 0);
            // If the run was empty (pos was already at EOF or produced no
            // codepoints), bail to avoid an infinite loop.
            if run_len == 0 {
                break;
            }
        }

        // Apply tone sandhi rules (不/一) over indices, then rewrite
        // any slot whose index changed. Cross-ASCII-gap patterns (e.g.
        // `不 对`) fire because the sentinel-padded indices run span
        // the full convert pass.
        debug_assert_eq!(tone_mark_result.len(), sandhi_indices.len());
        debug_assert_eq!(tone_mark_result.len(), input_chars.len());
        let indices_before = sandhi_indices.clone();
        sandhi::apply_tone_sandhi(
            &input_chars,
            &mut sandhi_indices,
            DictData::global().syllable_tones(),
        );
        for i in 0..sandhi_indices.len() {
            if sandhi_indices[i] != indices_before[i] {
                tone_mark_result[i] = self.syllable_str(sandhi_indices[i]).to_owned();
            }
        }
        // A不A / A一A neutral-tone rewrites aren't representable as
        // syllable-index targets ("bu"/"yi" aren't in the tone-marked
        // table), so they run as a string-level post-pass.
        sandhi::apply_neutral_sandhi_strings(&input_chars, &mut tone_mark_result);

        (tone_mark_result, has_pinyin)
    }

    /// Convert input text to pinyin using the given [`PinyinOptions`].
    ///
    /// Equivalent to [`Self::convert`] for default options plus a style,
    /// but honours `v_to_u`, `neutral_tone_with_five`, and
    /// `strict_initial` pypinyin-compat flags.
    pub fn convert_with(&self, input: &str, opts: &PinyinOptions) -> Vec<String> {
        // Single-pass: grab tone-mark syllables and the parallel
        // is-pinyin-reading flags directly from `convert_raw`, then
        // format per opts.
        let (tone_mark_result, has_pinyin) = self.convert_raw(input);
        if opts.style == PinyinStyle::ToneMark && !opts.v_to_u {
            return tone_mark_result;
        }
        tone_mark_result
            .iter()
            .zip(has_pinyin.iter())
            .map(|(s, &is_pinyin)| {
                if is_pinyin {
                    format_syllable_with(s, opts)
                } else {
                    s.clone()
                }
            })
            .collect()
    }

    /// Convert input text to pinyin, returning all possible readings for
    /// each polyphonic character (heteronym mode).
    ///
    /// Each element of the outer `Vec` corresponds to one character in
    /// the input. For non-polyphonic CJK characters and non-CJK
    /// characters, the inner `Vec` has exactly one element.
    pub fn convert_heteronym(&self, input: &str) -> Vec<Vec<String>> {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos: usize = 0;
        let mut result: Vec<Vec<String>> = Vec::with_capacity(input.len() / 2);

        while pos < len {
            // --- ASCII fast lane ---
            let skip = crate::simd::ascii_skip(&bytes[pos..]);
            if skip > 0 {
                // Slice from the input &str to avoid char→String overhead.
                for i in 0..skip {
                    result.push(vec![input[pos + i..pos + i + 1].to_owned()]);
                }
                pos += skip;
                continue;
            }

            // --- Decode one UTF-8 character ---
            let ch = match input[pos..].chars().next() {
                Some(c) => c,
                None => break,
            };
            let ch_len = ch.len_utf8();
            let cp = ch as u32;

            if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                let idx = (cp - CJK_BASE) as usize;
                let syllable_idx = self.flat_table[idx];

                if syllable_idx == POLYPHONIC {
                    // Try to get all readings from the char trie.
                    if let Some(readings) = self
                        .char_trie
                        .all_readings_for_char(ch, &self.syllable_refs)
                    {
                        result.push(readings);
                    } else {
                        // Fallback: use phrase trie disambiguation for a
                        // single best reading.
                        let resolved = self.disambiguate(input, pos, ch);
                        result.push(vec![resolved]);
                    }
                } else {
                    let syllable = self.syllable_str(syllable_idx);
                    result.push(vec![syllable.to_owned()]);
                }
            } else {
                // Not in flat table range — try char trie for CJK
                // Extension A/B and special characters like 〇 (U+3007).
                if let Some(readings) = self
                    .char_trie
                    .all_readings_for_char(ch, &self.syllable_refs)
                {
                    result.push(readings);
                } else if let Some(reading_idx) = self.char_trie.default_reading(ch) {
                    result.push(vec![self.syllable_str(reading_idx).to_owned()]);
                } else {
                    result.push(vec![ch.to_string()]);
                }
            }

            pos += ch_len;
        }

        result
    }

    /// Heteronym mode honouring [`PinyinOptions`]. All readings are
    /// formatted per `opts.style` (unlike [`Self::convert_heteronym`]
    /// which always returns ToneMark).
    pub fn convert_heteronym_with(&self, input: &str, opts: &PinyinOptions) -> Vec<Vec<String>> {
        let raw = self.convert_heteronym(input);
        // Build a per-entry "is_pinyin" classifier by walking the input
        // char-by-char (ASCII/non-CJK pass-through entries are 1:1 with
        // input chars; CJK and CJK-extension chars always have pinyin).
        let has_pinyin: Vec<bool> = {
            let mut flags: Vec<bool> = Vec::with_capacity(raw.len());
            let mut input_chars = input.chars();
            for group in &raw {
                match input_chars.next() {
                    Some(ch) => {
                        let cp = ch as u32;
                        let is_cjk = (CJK_BASE..CJK_LIMIT).contains(&cp);
                        // Non-CJK & non-ext: ASCII/punct — not pinyin.
                        let is_ext = (0x3400..0x4DC0).contains(&cp)
                            || (0x20000..0x30000).contains(&cp)
                            || cp == 0x3007;
                        let _ = group; // suppress unused
                        flags.push(is_cjk || is_ext);
                    },
                    None => flags.push(false),
                }
            }
            flags
        };
        raw.into_iter()
            .zip(has_pinyin)
            .map(|(group, is_pinyin)| {
                if is_pinyin {
                    group
                        .iter()
                        .map(|s| format_syllable_with(s, opts))
                        .collect()
                } else {
                    group
                }
            })
            .collect()
    }

    // -----------------------------------------------------------------------
    // Borrowed (`PinyinSyllable`) conversion surface
    //
    // These methods mirror `convert` / `convert_with` / `convert_heteronym*`
    // but return `Vec<PinyinSyllable<'static>>` instead of `Vec<String>`.
    // For `PinyinStyle::ToneMark` they borrow syllable strings directly from
    // the global dictionary (`DictData::global().syllables()`), giving a
    // zero-copy fast path for the common case. For every other style the
    // output is allocation-identical to the legacy path: we route through
    // the existing owned-String implementation and wrap in `Cow::Owned`.
    //
    // The `'static` return lifetime is sound because the syllable store
    // lives in `OnceLock`-cached, `include_bytes!`-backed memory for the
    // life of the process (see `DictData::global`). All `Judou` / pipeline
    // call sites construct `PinyinConverter` from that same global, so the
    // borrowed strings outlive any reasonable caller.
    // -----------------------------------------------------------------------

    /// Convert input to pinyin as borrowed syllables.
    ///
    /// For [`PinyinStyle::ToneMark`] the returned syllables borrow from the
    /// process-global syllable table and allocate nothing beyond the outer
    /// `Vec`. For all other styles the output is owned.
    pub fn convert_ref(&self, input: &str, style: PinyinStyle) -> Vec<PinyinSyllable<'static>> {
        let opts = PinyinOptions {
            style,
            ..PinyinOptions::default()
        };
        self.convert_ref_with(input, &opts)
    }

    /// Convert input to pinyin as borrowed syllables, honouring options.
    ///
    /// See [`Self::convert_ref`] for borrow-vs-own semantics.
    pub fn convert_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<PinyinSyllable<'static>> {
        if matches!(opts.style, PinyinStyle::ToneMark) && !opts.v_to_u {
            self.convert_tonemark_borrowed(input)
        } else {
            self.convert_with(input, opts)
                .into_iter()
                .map(PinyinSyllable::owned)
                .collect()
        }
    }

    /// Heteronym mode returning borrowed syllables. The implicit style is
    /// `ToneMark`, so this takes the borrowed fast path.
    pub fn convert_heteronym_ref(&self, input: &str) -> Vec<Vec<PinyinSyllable<'static>>> {
        self.convert_heteronym_tonemark_borrowed(input)
    }

    /// Heteronym mode with options. ToneMark takes the borrowed fast path;
    /// other styles are owned.
    pub fn convert_heteronym_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<Vec<PinyinSyllable<'static>>> {
        if matches!(opts.style, PinyinStyle::ToneMark) && !opts.v_to_u {
            self.convert_heteronym_tonemark_borrowed(input)
        } else {
            self.convert_heteronym_with(input, opts)
                .into_iter()
                .map(|row| row.into_iter().map(PinyinSyllable::owned).collect())
                .collect()
        }
    }

    /// ToneMark borrowed hot loop. Mirrors [`Self::convert_raw`] but emits
    /// `PinyinSyllable<'static>` borrowing from `DictData::global()` when
    /// the output slot is byte-identical to a stored syllable. Slots
    /// mutated by tone sandhi (不/一) are owned.
    fn convert_tonemark_borrowed(&self, input: &str) -> Vec<PinyinSyllable<'static>> {
        // Source of `'static` syllable strings.
        let static_syllables: &'static [String] = DictData::global().syllables();
        let syl_static = |idx: u16| -> &'static str {
            let i = idx as usize;
            debug_assert!(i < static_syllables.len(), "syllable idx OOB");
            static_syllables[i].as_str()
        };

        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos: usize = 0;

        // Parallel buffers: result (borrowed/owned Cow) and shadow (owned
        // String) to feed `apply_tone_sandhi`. We keep `natural_idx`
        // telling us the syllable index (if any) each slot was borrowed
        // from, so after sandhi we can detect which slots got mutated and
        // swap only those to owned.
        let mut result: Vec<PinyinSyllable<'static>> = Vec::with_capacity(input.len() / 2);
        let mut shadow: Vec<String> = Vec::with_capacity(input.len() / 2);
        let mut input_chars: Vec<char> = Vec::with_capacity(input.len() / 2);
        // Some(idx) = slot borrows syllable #idx from the global table;
        // None   = passthrough slot (never touched by sandhi, always owned).
        let mut natural_idx: Vec<Option<u16>> = Vec::with_capacity(input.len() / 2);

        // Per-run byte offsets within `input` for each codepoint collected
        // into the scratch buffer. Cleared & reused across runs. Lives
        // outside the loop so its allocation is amortized across the call.
        let mut run_byte_offsets: Vec<usize> = Vec::new();

        while pos < len {
            // --- ASCII fast lane ---
            let skip = crate::simd::ascii_skip(&bytes[pos..]);
            if skip > 0 {
                for i in 0..skip {
                    let s = &input[pos + i..pos + i + 1];
                    result.push(PinyinSyllable::owned(s.to_owned()));
                    shadow.push(s.to_owned());
                    input_chars.push(bytes[pos + i] as char);
                    natural_idx.push(None);
                }
                pos += skip;
                continue;
            }

            // --- Collect a non-ASCII run into the scratch buffer and
            // SIMD-gather syllable indices in one batch. The run runs from
            // `pos` until the next ASCII byte (or end of input). Phrase-trie
            // lookahead and polyphonic disambiguation remain per-position.
            let run_start = pos;
            run_byte_offsets.clear();
            {
                let mut scratch = self.scratch.borrow_mut();
                let Scratch {
                    codepoints,
                    indices,
                } = &mut *scratch;
                codepoints.clear();
                let mut scan = pos;
                while scan < len {
                    let b = bytes[scan];
                    if b < 0x80 {
                        break;
                    }
                    // SAFETY: `input` is valid UTF-8, so any non-ASCII byte
                    // begins a valid multi-byte sequence.
                    let ch = input[scan..].chars().next().unwrap();
                    run_byte_offsets.push(scan);
                    codepoints.push(ch as u32);
                    scan += ch.len_utf8();
                }
                gather::gather_cjk_run(codepoints, &self.flat_table[..], indices);
            }

            // Walk the run. `i` indexes into the run (scratch buffers /
            // run_byte_offsets). `pos` tracks absolute byte offset so the
            // outer loop and phrase-trie lookahead stay in sync with the
            // input slice.
            let run_len = run_byte_offsets.len();
            let mut i = 0;
            while i < run_len {
                debug_assert_eq!(pos, run_byte_offsets[i]);
                let cp = {
                    let scratch = self.scratch.borrow();
                    scratch.codepoints[i]
                };
                // SAFETY: cp was decoded from valid UTF-8 above.
                let ch = unsafe { char::from_u32_unchecked(cp) };
                let ch_len = ch.len_utf8();

                if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                    // Multi-char phrase match at this position.
                    let tail = &bytes[pos..];
                    if let Some((matched_len, value_bytes)) =
                        self.phrase_trie.longest_prefix_match(tail)
                        && matched_len > ch_len
                    {
                        let char_count = input[pos..pos + matched_len].chars().count();
                        let indices = self
                            .phrase_trie
                            .get_phrase_pinyin_indices(value_bytes, char_count);
                        if !indices.is_empty() {
                            let consumed_chars: Vec<char> =
                                input[pos..pos + matched_len].chars().collect();
                            for (k, &idx) in indices.iter().enumerate() {
                                let s_static = syl_static(idx);
                                result.push(PinyinSyllable::borrowed(s_static));
                                shadow.push(s_static.to_owned());
                                input_chars.push(if k < consumed_chars.len() {
                                    consumed_chars[k]
                                } else {
                                    ch
                                });
                                natural_idx.push(Some(idx));
                            }
                            pos += matched_len;
                            // Skip forward in the run by the number of
                            // codepoints the phrase consumed. If the phrase
                            // reached past the current run, break out so the
                            // outer loop re-enters at the new `pos`.
                            let new_i = run_byte_offsets[i..]
                                .iter()
                                .position(|&off| off >= pos)
                                .map(|rel| i + rel);
                            match new_i {
                                Some(n) => i = n,
                                None => {
                                    i = run_len;
                                }
                            }
                            continue;
                        }
                    }

                    // No multi-char phrase match — use the SIMD-gathered
                    // syllable index for the monophonic fast path.
                    let syllable_idx = {
                        let scratch = self.scratch.borrow();
                        scratch.indices[i]
                    };

                    if syllable_idx == POLYPHONIC {
                        let (syllables, consumed) = self.disambiguate_phrase(input, pos, ch);
                        let consumed_chars: Vec<char> =
                            input[pos..pos + consumed].chars().collect();
                        for (k, syl) in syllables.into_iter().enumerate() {
                            // `disambiguate_phrase` returns owned Strings
                            // carved from the syllable table. Try to re-find
                            // the source `&'static str` so we can borrow.
                            let found = static_syllables
                                .iter()
                                .enumerate()
                                .find(|(_, t)| t.as_str() == syl.as_str());
                            let (borrowed_view, idx_opt): (PinyinSyllable<'static>, Option<u16>) =
                                match found {
                                    Some((ti, t)) => {
                                        (PinyinSyllable::borrowed(t.as_str()), Some(ti as u16))
                                    },
                                    None => (PinyinSyllable::owned(syl.clone()), None),
                                };
                            result.push(borrowed_view);
                            shadow.push(syl);
                            input_chars.push(if k < consumed_chars.len() {
                                consumed_chars[k]
                            } else {
                                ch
                            });
                            natural_idx.push(idx_opt);
                        }
                        pos += consumed;
                        let new_i = run_byte_offsets[i..]
                            .iter()
                            .position(|&off| off >= pos)
                            .map(|rel| i + rel);
                        match new_i {
                            Some(n) => i = n,
                            None => {
                                i = run_len;
                            },
                        }
                        continue;
                    } else {
                        let s_static = syl_static(syllable_idx);
                        result.push(PinyinSyllable::borrowed(s_static));
                        shadow.push(s_static.to_owned());
                        input_chars.push(ch);
                        natural_idx.push(Some(syllable_idx));
                    }
                } else {
                    // CJK Extension A/B and special characters.
                    // The SIMD gather wrote 0 here (out-of-range sentinel).
                    if let Some(reading_idx) = self.char_trie.default_reading(ch) {
                        let s_static = syl_static(reading_idx);
                        result.push(PinyinSyllable::borrowed(s_static));
                        shadow.push(s_static.to_owned());
                        input_chars.push(ch);
                        natural_idx.push(Some(reading_idx));
                    } else {
                        let s = ch.to_string();
                        result.push(PinyinSyllable::owned(s.clone()));
                        shadow.push(s);
                        input_chars.push(ch);
                        natural_idx.push(None);
                    }
                }

                pos += ch_len;
                i += 1;
            }

            // Sanity: the run must have advanced `pos` past `run_start`,
            // otherwise the outer loop would spin forever.
            debug_assert!(pos > run_start || run_len == 0);
            // If the run was empty (pos was already at EOF or produced no
            // codepoints), bail to avoid an infinite loop.
            if run_len == 0 {
                break;
            }
        }

        // Apply index-based sandhi.
        //
        // `shadow` (owned Strings) is kept in parallel as a write-only
        // artefact of Task 11; Task 16 deletes it. We do NOT feed it
        // into `apply_tone_sandhi` any more — sandhi operates on a
        // purpose-built indices buffer that uses `SANDHI_SENTINEL` for
        // passthrough slots so cross-ASCII-gap rules still fire.
        debug_assert_eq!(result.len(), shadow.len());
        debug_assert_eq!(shadow.len(), natural_idx.len());

        let mut sandhi_indices: Vec<u16> = natural_idx
            .iter()
            .map(|o| o.unwrap_or(SANDHI_SENTINEL))
            .collect();
        let indices_before = sandhi_indices.clone();
        sandhi::apply_tone_sandhi(
            &input_chars,
            &mut sandhi_indices,
            DictData::global().syllable_tones(),
        );
        for i in 0..result.len() {
            if sandhi_indices[i] != indices_before[i] {
                // Sandhi rewrote this slot. The new index still points
                // into the static syllable table, so we can keep the
                // Borrowed variant.
                let s_static = syl_static(sandhi_indices[i]);
                result[i] = PinyinSyllable::borrowed(s_static);
                // Keep shadow consistent for Task 16's test matrix.
                shadow[i] = s_static.to_owned();
            }
        }
        // A不A / A一A neutral-tone rewrites: become owned.
        sandhi::apply_neutral_sandhi_syllables(&input_chars, &mut result);
        debug_assert_eq!(result.len(), shadow.len());
        debug_assert_eq!(shadow.len(), natural_idx.len());

        result
    }

    /// Heteronym borrowed hot loop. Mirrors [`Self::convert_heteronym`]
    /// but emits `PinyinSyllable<'static>` borrowed from the global
    /// syllable table. Heteronym mode doesn't run sandhi, so no shadow
    /// merge is needed.
    fn convert_heteronym_tonemark_borrowed(
        &self,
        input: &str,
    ) -> Vec<Vec<PinyinSyllable<'static>>> {
        let static_syllables: &'static [String] = DictData::global().syllables();
        let syl_static = |idx: u16| -> &'static str {
            let i = idx as usize;
            debug_assert!(i < static_syllables.len(), "syllable idx OOB");
            static_syllables[i].as_str()
        };

        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos: usize = 0;
        let mut result: Vec<Vec<PinyinSyllable<'static>>> = Vec::with_capacity(input.len() / 2);

        // Per-run byte offsets within `input` for each codepoint collected
        // into the scratch buffer. Cleared & reused across runs. Lives
        // outside the loop so its allocation is amortized across the call.
        let mut run_byte_offsets: Vec<usize> = Vec::new();

        while pos < len {
            // --- ASCII fast lane ---
            let skip = crate::simd::ascii_skip(&bytes[pos..]);
            if skip > 0 {
                for i in 0..skip {
                    let s = input[pos + i..pos + i + 1].to_owned();
                    result.push(vec![PinyinSyllable::owned(s)]);
                }
                pos += skip;
                continue;
            }

            // --- Collect a non-ASCII run and SIMD-gather syllable indices
            // in one batch. The run runs from `pos` until the next ASCII byte
            // (or end of input). Polyphonic resolution and out-of-range
            // fallback remain per-position.
            let run_start = pos;
            run_byte_offsets.clear();
            {
                let mut scratch = self.scratch.borrow_mut();
                let Scratch {
                    codepoints,
                    indices,
                } = &mut *scratch;
                codepoints.clear();
                let mut scan = pos;
                while scan < len {
                    let b = bytes[scan];
                    if b < 0x80 {
                        break;
                    }
                    // SAFETY: `input` is valid UTF-8, so any non-ASCII byte
                    // begins a valid multi-byte sequence.
                    let ch = input[scan..].chars().next().unwrap();
                    run_byte_offsets.push(scan);
                    codepoints.push(ch as u32);
                    scan += ch.len_utf8();
                }
                gather::gather_cjk_run(codepoints, &self.flat_table[..], indices);
            }

            let run_len = run_byte_offsets.len();
            let mut i = 0;
            while i < run_len {
                debug_assert_eq!(pos, run_byte_offsets[i]);
                let cp = {
                    let scratch = self.scratch.borrow();
                    scratch.codepoints[i]
                };
                // SAFETY: cp was decoded from valid UTF-8 above.
                let ch = unsafe { char::from_u32_unchecked(cp) };
                let ch_len = ch.len_utf8();

                if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                    // Use the SIMD-gathered syllable index for the monophonic
                    // fast path. Polyphonic path stays scalar (Task 19 will
                    // replace it with a precomputed heteronym index).
                    let syllable_idx = {
                        let scratch = self.scratch.borrow();
                        scratch.indices[i]
                    };

                    if syllable_idx == POLYPHONIC {
                        if let Some(readings) = self
                            .char_trie
                            .all_readings_for_char(ch, &self.syllable_refs)
                        {
                            // `readings` are owned Strings carved from the
                            // syllable table entries; we convert them by
                            // searching the static table. For the common case
                            // the strings ARE the table entries — attempt an
                            // O(N) linear match; fall back to owned.
                            let row: Vec<PinyinSyllable<'static>> = readings
                                .into_iter()
                                .map(|s| {
                                    static_syllables
                                        .iter()
                                        .find(|t| t.as_str() == s.as_str())
                                        .map(|t| PinyinSyllable::borrowed(t.as_str()))
                                        .unwrap_or_else(|| PinyinSyllable::owned(s))
                                })
                                .collect();
                            result.push(row);
                        } else {
                            let resolved = self.disambiguate(input, pos, ch);
                            // Try to borrow if it matches a stored syllable.
                            let sy = static_syllables
                                .iter()
                                .find(|t| t.as_str() == resolved.as_str())
                                .map(|t| PinyinSyllable::borrowed(t.as_str()))
                                .unwrap_or_else(|| PinyinSyllable::owned(resolved));
                            result.push(vec![sy]);
                        }
                    } else {
                        result.push(vec![PinyinSyllable::borrowed(syl_static(syllable_idx))]);
                    }
                } else {
                    // CJK Extension A/B and special characters. The SIMD
                    // gather wrote 0 here (out-of-range sentinel); fall back
                    // to the scalar non-CJK-range path.
                    if let Some(readings) = self
                        .char_trie
                        .all_readings_for_char(ch, &self.syllable_refs)
                    {
                        let row: Vec<PinyinSyllable<'static>> = readings
                            .into_iter()
                            .map(|s| {
                                static_syllables
                                    .iter()
                                    .find(|t| t.as_str() == s.as_str())
                                    .map(|t| PinyinSyllable::borrowed(t.as_str()))
                                    .unwrap_or_else(|| PinyinSyllable::owned(s))
                            })
                            .collect();
                        result.push(row);
                    } else if let Some(reading_idx) = self.char_trie.default_reading(ch) {
                        result.push(vec![PinyinSyllable::borrowed(syl_static(reading_idx))]);
                    } else {
                        result.push(vec![PinyinSyllable::owned(ch.to_string())]);
                    }
                }

                pos += ch_len;
                i += 1;
            }

            // Sanity: the run must have advanced `pos` past `run_start`,
            // otherwise the outer loop would spin forever.
            debug_assert!(pos > run_start || run_len == 0);
            // If the run was empty (pos was already at EOF or produced no
            // codepoints), bail to avoid an infinite loop.
            if run_len == 0 {
                break;
            }
        }

        result
    }

    /// Convert using pre-scanned chunks (pipeline fusion path).
    ///
    /// Avoids re-scanning for ASCII/CJK boundaries by consuming the
    /// pre-classified [`InputChunk`]s and shared codepoints buffer
    /// produced by `pre_scan`. An optional `word_boundaries` slice from
    /// segmentation can be provided for future disambiguation refinement.
    pub(crate) fn convert_prescan(
        &self,
        input: &str,
        chunks: &[crate::pipeline::InputChunk],
        codepoints: &[u32],
        style: PinyinStyle,
        _word_boundaries: Option<&[core::ops::Range<usize>]>,
    ) -> Vec<String> {
        let mut tone_mark_result: Vec<String> = Vec::with_capacity(input.len() / 2);
        let mut input_chars: Vec<char> = Vec::with_capacity(input.len() / 2);
        let mut has_pinyin: Vec<bool> = Vec::with_capacity(input.len() / 2);
        let mut sandhi_indices: Vec<u16> = Vec::with_capacity(input.len() / 2);
        let mut syl_buf: Vec<u16> = Vec::new();

        for chunk in chunks {
            match chunk {
                crate::pipeline::InputChunk::Ascii { start, end } => {
                    for i in *start..*end {
                        tone_mark_result.push(input[i..i + 1].to_owned());
                        input_chars.push(input.as_bytes()[i] as char);
                        has_pinyin.push(false);
                        sandhi_indices.push(SANDHI_SENTINEL);
                    }
                },
                crate::pipeline::InputChunk::Cjk {
                    start,
                    cp_offset,
                    count,
                    ..
                } => {
                    let cps = &codepoints[*cp_offset..*cp_offset + *count];

                    // Batch lookup via pinyin_gather (SIMD-accelerated).
                    syl_buf.clear();
                    syl_buf.resize(*count, 0);
                    crate::simd::pinyin_gather(cps, &self.flat_table[..], &mut syl_buf);

                    let mut i = 0;
                    while i < *count {
                        let cp = cps[i];
                        let syllable_idx = syl_buf[i];

                        // Characters outside the flat table range (e.g., CJK
                        // Extension A U+4000-U+4DFF) get syllable_idx=0 from
                        // pinyin_gather. Detect and handle via char_trie.
                        if !(CJK_BASE..CJK_LIMIT).contains(&cp) {
                            let ch = unsafe { char::from_u32_unchecked(cp) };
                            if let Some(reading_idx) = self.char_trie.default_reading(ch) {
                                tone_mark_result.push(self.syllable_str(reading_idx).to_owned());
                                input_chars.push(ch);
                                has_pinyin.push(true);
                                sandhi_indices.push(reading_idx);
                            } else {
                                tone_mark_result.push(ch.to_string());
                                input_chars.push(ch);
                                has_pinyin.push(false);
                                sandhi_indices.push(SANDHI_SENTINEL);
                            }
                            i += 1;
                            continue;
                        }

                        if syllable_idx == POLYPHONIC {
                            // Slow path: phrase-level disambiguation.
                            let char_pos = *start + i * 3;
                            // SAFETY: cps[i] was decoded from valid UTF-8 in pre_scan,
                            // so it is a valid Unicode scalar value.
                            let ch = unsafe { char::from_u32_unchecked(cp) };
                            let (idx_vec, consumed) =
                                self.disambiguate_phrase_indexed(input, char_pos, ch);
                            let consumed_chars: Vec<char> =
                                input[char_pos..char_pos + consumed].chars().collect();
                            for (j, &idx) in idx_vec.iter().enumerate() {
                                let syl = if idx == SANDHI_SENTINEL {
                                    "?".to_owned()
                                } else {
                                    self.syllable_str(idx).to_owned()
                                };
                                tone_mark_result.push(syl);
                                input_chars.push(if j < consumed_chars.len() {
                                    consumed_chars[j]
                                } else {
                                    ch
                                });
                                has_pinyin.push(true);
                                sandhi_indices.push(idx);
                            }
                            debug_assert_eq!(consumed % 3, 0);
                            let advance = consumed / 3;
                            if i + advance >= *count {
                                // Phrase consumed past the end of this CJK chunk.
                                break;
                            }
                            i += advance;
                            continue;
                        } else {
                            // Fast path: direct syllable lookup.
                            let syllable = self.syllable_str(syllable_idx);
                            let ch = unsafe { char::from_u32_unchecked(cp) };
                            tone_mark_result.push(syllable.to_owned());
                            input_chars.push(ch);
                            has_pinyin.push(true);
                            sandhi_indices.push(syllable_idx);
                        }
                        i += 1;
                    }
                },
                crate::pipeline::InputChunk::Other { start, end } => {
                    for ch in input[*start..*end].chars() {
                        tone_mark_result.push(ch.to_string());
                        input_chars.push(ch);
                        has_pinyin.push(false);
                        sandhi_indices.push(SANDHI_SENTINEL);
                    }
                },
            }
        }

        // Apply tone sandhi rules (不/一) over indices.
        debug_assert_eq!(tone_mark_result.len(), sandhi_indices.len());
        debug_assert_eq!(tone_mark_result.len(), input_chars.len());
        let indices_before = sandhi_indices.clone();
        sandhi::apply_tone_sandhi(
            &input_chars,
            &mut sandhi_indices,
            DictData::global().syllable_tones(),
        );
        for i in 0..sandhi_indices.len() {
            if sandhi_indices[i] != indices_before[i] {
                tone_mark_result[i] = self.syllable_str(sandhi_indices[i]).to_owned();
            }
        }
        sandhi::apply_neutral_sandhi_strings(&input_chars, &mut tone_mark_result);

        // Format to the requested style.
        if style == PinyinStyle::ToneMark {
            tone_mark_result
        } else {
            tone_mark_result
                .iter()
                .zip(has_pinyin.iter())
                .map(|(s, &is_pinyin)| {
                    if is_pinyin {
                        format_syllable(s, style)
                    } else {
                        s.clone()
                    }
                })
                .collect()
        }
    }

    // -- Internal helpers -----------------------------------------------------

    /// Disambiguate polyphonic characters starting at `byte_pos` using
    /// phrase-level trie matching.
    ///
    /// If a multi-character phrase matches, returns per-character syllable
    /// readings and the total bytes consumed. Otherwise falls back to
    /// single-character disambiguation.
    fn disambiguate_phrase(&self, input: &str, byte_pos: usize, ch: char) -> (Vec<String>, usize) {
        let (indices, consumed) = self.disambiguate_phrase_indexed(input, byte_pos, ch);
        let syllables: Vec<String> = indices
            .iter()
            .map(|&idx| {
                if idx == SANDHI_SENTINEL {
                    "?".to_owned()
                } else {
                    self.syllable_str(idx).to_owned()
                }
            })
            .collect();
        (syllables, consumed)
    }

    /// Like [`Self::disambiguate_phrase`] but returns syllable indices
    /// alongside the consumed byte count. For slots the phrase trie
    /// resolves directly, the index comes from
    /// [`DATrie::get_phrase_pinyin_indices`]. For the single-character
    /// fallback, the index is resolved via the char trie's default
    /// reading when possible; otherwise a [`SANDHI_SENTINEL`] is
    /// emitted so sandhi skips the slot (and the caller falls back to
    /// [`Self::disambiguate`] for the user-facing string, which
    /// ultimately emits "?").
    fn disambiguate_phrase_indexed(
        &self,
        input: &str,
        byte_pos: usize,
        ch: char,
    ) -> (Vec<u16>, usize) {
        let tail = &input.as_bytes()[byte_pos..];

        if let Some((matched_len, value_bytes)) = self.phrase_trie.longest_prefix_match(tail)
            && matched_len > 0
        {
            let char_count = input[byte_pos..byte_pos + matched_len].chars().count();
            let indices = self
                .phrase_trie
                .get_phrase_pinyin_indices(value_bytes, char_count);
            if !indices.is_empty() {
                return (indices.to_vec(), matched_len);
            }
        }

        // No phrase match — single-character fallback. Try phrase-trie
        // first-pinyin, then char-trie default, else sentinel.
        if let Some((_matched_len, value_bytes)) = self.phrase_trie.longest_prefix_match(tail)
            && let Some(idx) = self.phrase_trie.get_first_pinyin_index(value_bytes)
        {
            return (vec![idx], ch.len_utf8());
        }
        if let Some(idx) = self.char_trie.default_reading(ch) {
            return (vec![idx], ch.len_utf8());
        }
        (vec![SANDHI_SENTINEL], ch.len_utf8())
    }

    /// Disambiguate a polyphonic character using the phrase trie.
    ///
    /// Falls back to the char trie's `default_reading`, then to the
    /// syllable at index 0 (or "?" if the syllable table is empty).
    fn disambiguate(&self, input: &str, byte_pos: usize, ch: char) -> String {
        let tail = &input.as_bytes()[byte_pos..];

        // Try phrase-level match first.
        if let Some((_matched_len, value_bytes)) = self.phrase_trie.longest_prefix_match(tail)
            && let Some(idx) = self.phrase_trie.get_first_pinyin_index(value_bytes)
        {
            return self.syllable_str(idx).to_owned();
        }

        // Fall back to single-character default from the char trie.
        if let Some(idx) = self.char_trie.default_reading(ch) {
            return self.syllable_str(idx).to_owned();
        }

        // Last resort: return "?" as a placeholder.
        "?".to_owned()
    }

    /// Look up a syllable string by index, returning "?" if out of
    /// bounds.
    #[inline]
    fn syllable_str(&self, idx: u16) -> &str {
        let i = idx as usize;
        if i < self.syllables.len() {
            &self.syllables[i]
        } else {
            "?"
        }
    }
}

// ---------------------------------------------------------------------------
// Format helpers
// ---------------------------------------------------------------------------

/// Map a tone-marked letter to its tone number (1-4).
/// Returns `None` for letters without tone marks (neutral tone / tone 5).
/// Handles both precomposed diacritics and combining diacritical marks.
fn tone_number(c: char) -> Option<u8> {
    match c {
        'ā' => Some(1),
        'á' => Some(2),
        'ǎ' => Some(3),
        'à' => Some(4),
        'ē' => Some(1),
        'é' => Some(2),
        'ě' => Some(3),
        'è' => Some(4),
        'ī' => Some(1),
        'í' => Some(2),
        'ǐ' => Some(3),
        'ì' => Some(4),
        'ō' => Some(1),
        'ó' => Some(2),
        'ǒ' => Some(3),
        'ò' => Some(4),
        'ū' => Some(1),
        'ú' => Some(2),
        'ǔ' => Some(3),
        'ù' => Some(4),
        'ǖ' => Some(1),
        'ǘ' => Some(2),
        'ǚ' => Some(3),
        'ǜ' => Some(4),
        // Consonant tone marks (e.g., 嗯 → ń, ňg)
        'ń' | 'ḿ' => Some(2),
        'ň' => Some(3),
        'ǹ' => Some(4),
        // Combining diacritical marks (for sequences like ê̄, m̀, m̄)
        '\u{0304}' => Some(1), // combining macron
        '\u{0301}' => Some(2), // combining acute accent
        '\u{030C}' => Some(3), // combining caron
        '\u{0300}' => Some(4), // combining grave accent
        'ê' => None,
        _ => None,
    }
}

/// Strip the tone diacritic from a letter, returning the base letter.
/// For combining diacritical marks (U+0300-U+030C), returns `None` to
/// indicate the character should be dropped entirely.
fn strip_tone(c: char) -> Option<char> {
    match c {
        'ā' | 'á' | 'ǎ' | 'à' => Some('a'),
        'ē' | 'é' | 'ě' | 'è' => Some('e'),
        'ī' | 'í' | 'ǐ' | 'ì' => Some('i'),
        'ō' | 'ó' | 'ǒ' | 'ò' => Some('o'),
        'ū' | 'ú' | 'ǔ' | 'ù' => Some('u'),
        'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' | 'ü' => Some('ü'),
        'ń' | 'ň' | 'ǹ' => Some('n'),
        'ḿ' => Some('m'),
        'ê' => Some('ê'),
        // Combining diacritical marks: drop entirely
        '\u{0300}' | '\u{0301}' | '\u{0304}' | '\u{030C}' => None,
        _ => Some(c),
    }
}

/// Known initial consonants, ordered longest-first so "zh", "ch", "sh"
/// are matched before "z", "c", "s".
const INITIALS: &[&str] = &[
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r",
    "z", "c", "s", "y", "w",
];

/// Extract the initial consonant(s) from a ToneMark syllable.
fn extract_initial(syllable: &str) -> &str {
    for initial in INITIALS {
        if syllable.starts_with(initial) {
            return initial;
        }
    }
    ""
}

/// Format a syllable string according to the given `PinyinStyle`.
///
/// The input `syllable` is expected to be in tone-mark form (e.g., "zhōng").
/// Handles both precomposed diacritics and combining diacritical marks.
///
/// Empty input returns an empty string for every style.
pub fn format_syllable(syllable: &str, style: PinyinStyle) -> String {
    if syllable.is_empty() {
        return String::new();
    }
    let opts = PinyinOptions::with_style(style);
    format_syllable_with(syllable, &opts)
}

/// Format a syllable honouring a [`PinyinOptions`].
pub fn format_syllable_with(syllable: &str, opts: &PinyinOptions) -> String {
    if syllable.is_empty() {
        return String::new();
    }
    match opts.style {
        PinyinStyle::ToneMark => {
            if opts.v_to_u {
                // Replace ü/tone-marked-ü with u: (pypinyin v_to_u mode on ToneMark
                // keeps tone marks — but since u: has no tone mark representation,
                // pypinyin strips the tone. We match that behaviour by replacing
                // tone-marked ü with "u:" + retaining the tone mark separately
                // is not standard. We just swap ü→u: and tone-ü→u: (dropping ü-tone).
                replace_umlaut_with_colon(syllable)
            } else {
                syllable.to_owned()
            }
        },

        PinyinStyle::ToneNumber => {
            let (plain, tone) = strip_to_plain_and_tone_numstyle(syllable, opts);
            let mut result = plain;
            if tone != 5 || opts.neutral_tone_with_five {
                result.push(char::from(b'0' + tone));
            }
            result
        },

        PinyinStyle::ToneNumberInline => {
            // Build character-by-character; insert the tone digit right
            // after the vowel that carried the tone mark (precomposed or
            // combining). Neutral tone: no digit inserted.
            let mut result = String::with_capacity(syllable.len() + 1);
            let mut tone: u8 = 5;
            let mut inserted = false;
            for c in syllable.chars() {
                if let Some(t) = tone_number(c) {
                    tone = t;
                    if let Some(base) = strip_tone(c) {
                        push_vowel_numstyle(&mut result, base, opts);
                        // Precomposed tone vowel carries the tone; only
                        // emit the digit if we haven't already, guarding
                        // against malformed input that mixes a
                        // precomposed vowel with a stray combining mark.
                        if !inserted {
                            result.push(char::from(b'0' + t));
                            inserted = true;
                        }
                    } else {
                        // Combining mark — previous char is the vowel.
                        if !inserted {
                            result.push(char::from(b'0' + t));
                            inserted = true;
                        }
                    }
                } else if c == 'ü' {
                    push_vowel_numstyle(&mut result, 'ü', opts);
                } else {
                    result.push(c);
                }
            }
            // Neutral tone → no digit (matches pypinyin TONE2).
            let _ = tone;
            result
        },

        PinyinStyle::Plain => strip_to_plain_keep_umlaut(syllable, opts),

        PinyinStyle::Initial => {
            if opts.strict_initial && syllable_is_semivowel_initial(syllable) {
                String::new()
            } else {
                extract_initial(syllable).to_owned()
            }
        },

        PinyinStyle::FirstLetter => {
            if opts.strict_initial && syllable_is_semivowel_initial(syllable) {
                String::new()
            } else {
                syllable
                    .chars()
                    .next()
                    .and_then(|c| strip_tone(c).map(|base| base.to_string()))
                    .unwrap_or_default()
            }
        },

        PinyinStyle::Final => {
            let initial = extract_initial(syllable);
            syllable[initial.len()..].to_owned()
        },

        PinyinStyle::FinalPlain => {
            let initial = extract_initial(syllable);
            let final_part = &syllable[initial.len()..];
            strip_to_plain_keep_umlaut(final_part, opts)
        },

        PinyinStyle::FinalToneNumber => {
            let initial = extract_initial(syllable);
            let final_part = &syllable[initial.len()..];
            let (plain, tone) = strip_to_plain_and_tone_numstyle(final_part, opts);
            let mut result = plain;
            if tone != 5 || opts.neutral_tone_with_five {
                result.push(char::from(b'0' + tone));
            }
            result
        },

        PinyinStyle::Bopomofo => to_bopomofo(syllable),

        PinyinStyle::BopomofoFirst => {
            let bpm = to_bopomofo(syllable);
            // Take leading bopomofo char(s) — exactly one bopomofo symbol,
            // ignoring the leading neutral-tone marker "˙" if present.
            let trimmed = bpm.trim_start_matches('˙');
            trimmed
                .chars()
                .next()
                .map(|c| c.to_string())
                .unwrap_or_default()
        },
    }
}

// ---------------------------------------------------------------------------
// Format helper internals
// ---------------------------------------------------------------------------

/// Push a vowel respecting `v_to_u` / ü conventions for ToneNumber/
/// ToneNumberInline (number-style) output. Default: ü→v unless v_to_u.
fn push_vowel_numstyle(dst: &mut String, base: char, opts: &PinyinOptions) {
    if base == 'ü' {
        if opts.v_to_u {
            dst.push('u');
            dst.push(':');
        } else {
            dst.push('v');
        }
    } else {
        dst.push(base);
    }
}

/// Push a vowel for Plain-like styles (Plain, FinalPlain): ü is preserved
/// as ü by default; v_to_u rewrites to u:.
fn push_vowel_plainstyle(dst: &mut String, base: char, opts: &PinyinOptions) {
    if base == 'ü' {
        if opts.v_to_u {
            dst.push('u');
            dst.push(':');
        } else {
            dst.push('ü');
        }
    } else {
        dst.push(base);
    }
}

/// Strip tone marks from a syllable for number-style output, returning the
/// plain form (ü→v unless `v_to_u`) and the detected tone.
fn strip_to_plain_and_tone_numstyle(syllable: &str, opts: &PinyinOptions) -> (String, u8) {
    let mut result = String::with_capacity(syllable.len());
    let mut tone: u8 = 5;
    for c in syllable.chars() {
        if let Some(t) = tone_number(c) {
            tone = t;
            if let Some(base) = strip_tone(c) {
                push_vowel_numstyle(&mut result, base, opts);
            }
        } else if c == 'ü' {
            push_vowel_numstyle(&mut result, 'ü', opts);
        } else {
            result.push(c);
        }
    }
    (result, tone)
}

/// Strip tone marks for Plain-style output: ü kept as ü by default.
fn strip_to_plain_keep_umlaut(syllable: &str, opts: &PinyinOptions) -> String {
    let mut result = String::with_capacity(syllable.len());
    for c in syllable.chars() {
        if tone_number(c).is_some() {
            if let Some(base) = strip_tone(c) {
                push_vowel_plainstyle(&mut result, base, opts);
            }
        } else if c == 'ü' {
            push_vowel_plainstyle(&mut result, 'ü', opts);
        } else {
            result.push(c);
        }
    }
    result
}

/// Replace ü / ǖ / ǘ / ǚ / ǜ in a tone-mark syllable with `u:`.
/// Keeps other tone marks intact.
fn replace_umlaut_with_colon(syllable: &str) -> String {
    let mut out = String::with_capacity(syllable.len() + 2);
    for c in syllable.chars() {
        match c {
            'ü' => {
                out.push('u');
                out.push(':');
            },
            // Tone-marked ü: emit u: (dropping the tone-on-ü; pypinyin
            // does not have a way to mark tone on u:).
            'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' => {
                out.push('u');
                out.push(':');
            },
            _ => out.push(c),
        }
    }
    out
}

/// True if the syllable begins with y/w (semivowel initials that
/// pypinyin-strict treats as having no initial).
fn syllable_is_semivowel_initial(syllable: &str) -> bool {
    matches!(syllable.chars().next(), Some('y' | 'w'))
}

// ---------------------------------------------------------------------------
// Bopomofo (注音) mapping
// ---------------------------------------------------------------------------

/// Map a pinyin initial (already extracted) to its bopomofo symbol.
/// Returns "" for empty / unmapped initials.
fn initial_to_bopomofo(initial: &str) -> &'static str {
    match initial {
        "b" => "ㄅ",
        "p" => "ㄆ",
        "m" => "ㄇ",
        "f" => "ㄈ",
        "d" => "ㄉ",
        "t" => "ㄊ",
        "n" => "ㄋ",
        "l" => "ㄌ",
        "g" => "ㄍ",
        "k" => "ㄎ",
        "h" => "ㄏ",
        "j" => "ㄐ",
        "q" => "ㄑ",
        "x" => "ㄒ",
        "zh" => "ㄓ",
        "ch" => "ㄔ",
        "sh" => "ㄕ",
        "r" => "ㄖ",
        "z" => "ㄗ",
        "c" => "ㄘ",
        "s" => "ㄙ",
        // y, w are NOT bopomofo letters; handled in decomposition.
        _ => "",
    }
}

/// Map a pinyin final (plain, no tone, ü spelled as `ü`) to bopomofo.
/// Returns "" if the final is unrecognised.
fn final_to_bopomofo(final_part: &str) -> &'static str {
    match final_part {
        "a" => "ㄚ",
        "o" => "ㄛ",
        "e" => "ㄜ",
        "ê" => "ㄝ",
        "ai" => "ㄞ",
        "ei" => "ㄟ",
        "ao" => "ㄠ",
        "ou" => "ㄡ",
        "an" => "ㄢ",
        "en" => "ㄣ",
        "ang" => "ㄤ",
        "eng" => "ㄥ",
        "er" => "ㄦ",
        "i" => "ㄧ",
        "u" => "ㄨ",
        "ü" => "ㄩ",
        "ia" => "ㄧㄚ",
        "ie" => "ㄧㄝ",
        "iao" => "ㄧㄠ",
        "iu" => "ㄧㄡ",
        "iou" => "ㄧㄡ",
        "ian" => "ㄧㄢ",
        "in" => "ㄧㄣ",
        "iang" => "ㄧㄤ",
        "ing" => "ㄧㄥ",
        "ua" => "ㄨㄚ",
        "uo" => "ㄨㄛ",
        "uai" => "ㄨㄞ",
        "ui" => "ㄨㄟ",
        "uei" => "ㄨㄟ",
        "uan" => "ㄨㄢ",
        "un" => "ㄨㄣ",
        "uen" => "ㄨㄣ",
        "uang" => "ㄨㄤ",
        "ueng" => "ㄨㄥ",
        "ong" => "ㄨㄥ",
        "üe" => "ㄩㄝ",
        "üan" => "ㄩㄢ",
        "ün" => "ㄩㄣ",
        "iong" => "ㄩㄥ",
        _ => "",
    }
}

/// Pinyin tone digit (1..=5) to bopomofo tone suffix. Tone 1 is empty.
/// Tone 5 (neutral) returns the marker that is normally *prefixed* before
/// the syllable; the caller handles prefixing.
fn tone_to_bopomofo_suffix(tone: u8) -> &'static str {
    match tone {
        1 => "",
        2 => "ˊ",
        3 => "ˇ",
        4 => "ˋ",
        _ => "", // handled as prefix ˙
    }
}

/// Convert a single pinyin syllable (tone-mark form) to bopomofo.
/// Returns the syllable unchanged if any part fails to map.
fn to_bopomofo(syllable: &str) -> String {
    if syllable.is_empty() {
        return String::new();
    }
    // Handle apical/retroflex special cases: zhi/chi/shi/ri/zi/ci/si →
    // initial only, no vowel.
    let (plain_syllable, tone) = {
        let opts = PinyinOptions::default();
        strip_to_plain_and_tone_numstyle(syllable, &opts)
    };
    // plain_syllable has ü rendered as 'v' (numstyle default). Re-normalise
    // back to 'ü' for the bopomofo lookup tables.
    let plain_syllable: String = plain_syllable
        .chars()
        .map(|c| if c == 'v' { 'ü' } else { c })
        .collect();

    // Apical cases: these map to just the initial bopomofo symbol.
    match plain_syllable.as_str() {
        "zhi" => return apply_bopomofo_tone("ㄓ", tone),
        "chi" => return apply_bopomofo_tone("ㄔ", tone),
        "shi" => return apply_bopomofo_tone("ㄕ", tone),
        "ri" => return apply_bopomofo_tone("ㄖ", tone),
        "zi" => return apply_bopomofo_tone("ㄗ", tone),
        "ci" => return apply_bopomofo_tone("ㄘ", tone),
        "si" => return apply_bopomofo_tone("ㄙ", tone),
        "er" => return apply_bopomofo_tone("ㄦ", tone),
        _ => {},
    }

    // Normalise y-/w-prefixed syllables per Hanyu→Zhuyin conventions.
    // These produce an empty initial and a (possibly rewritten) final.
    let normalised = normalise_yw(&plain_syllable);
    let (initial_part, final_part) = split_initial_final(&normalised);

    let initial_bpm = if initial_part.is_empty() {
        ""
    } else {
        initial_to_bopomofo(initial_part)
    };

    // Post-initial-j/q/x: `u` in input actually denotes `ü`.
    let final_part_adjusted: String = if matches!(initial_part, "j" | "q" | "x") {
        promote_u_to_umlaut(final_part)
    } else {
        final_part.to_string()
    };

    let final_bpm = final_to_bopomofo(&final_part_adjusted);

    // If either maps to empty while the corresponding source part is
    // non-empty, bail out and return the original syllable (conservative
    // fallback; should not happen for valid Mandarin syllables).
    if (!initial_part.is_empty() && initial_bpm.is_empty())
        || (!final_part_adjusted.is_empty() && final_bpm.is_empty())
    {
        return syllable.to_owned();
    }

    let mut body = String::with_capacity(initial_bpm.len() + final_bpm.len() + 2);
    body.push_str(initial_bpm);
    body.push_str(final_bpm);
    apply_bopomofo_tone(&body, tone)
}

/// Apply the tone mark to a bopomofo body. Tone 5 (neutral) prepends ˙.
fn apply_bopomofo_tone(body: &str, tone: u8) -> String {
    if tone == 5 {
        let mut s = String::with_capacity(body.len() + 3);
        s.push('˙');
        s.push_str(body);
        s
    } else {
        let mut s = String::with_capacity(body.len() + 2);
        s.push_str(body);
        s.push_str(tone_to_bopomofo_suffix(tone));
        s
    }
}

/// Normalise y-/w- prefixed pinyin finals to their bopomofo-friendly form.
/// Per standard:
///   yi→i, ya→ia, ye→ie, yao→iao, you→iu, yan→ian, yin→in, yang→iang,
///   ying→ing, yong→iong
///   wu→u, wa→ua, wo→uo, wai→uai, wei→ui, wan→uan, wen→un, wang→uang,
///   weng→ong(ueng→ong in bopomofo)
///   yu→ü, yue→üe, yuan→üan, yun→ün
fn normalise_yw(s: &str) -> String {
    match s {
        // y- series
        "yi" => "i".into(),
        "ya" => "ia".into(),
        "ye" => "ie".into(),
        "yao" => "iao".into(),
        "you" => "iu".into(),
        "yan" => "ian".into(),
        "yin" => "in".into(),
        "yang" => "iang".into(),
        "ying" => "ing".into(),
        "yong" => "iong".into(),
        "yu" => "ü".into(),
        "yue" => "üe".into(),
        "yuan" => "üan".into(),
        "yun" => "ün".into(),
        // w- series
        "wu" => "u".into(),
        "wa" => "ua".into(),
        "wo" => "uo".into(),
        "wai" => "uai".into(),
        "wei" => "ui".into(),
        "wan" => "uan".into(),
        "wen" => "un".into(),
        "wang" => "uang".into(),
        "weng" => "ueng".into(),
        _ => s.to_string(),
    }
}

/// Split a syllable into (initial, final). The initial is any matched
/// [`INITIALS`] prefix.
fn split_initial_final(s: &str) -> (&str, &str) {
    let initial = extract_initial(s);
    (initial, &s[initial.len()..])
}

/// After j/q/x, the written `u` is phonetically `ü`. Promote all leading
/// `u`'s in the final to `ü` for bopomofo lookup.
fn promote_u_to_umlaut(final_part: &str) -> String {
    let mut chars = final_part.chars();
    let mut out = String::with_capacity(final_part.len() + 2);
    if let Some(first) = chars.next() {
        if first == 'u' {
            out.push('ü');
        } else {
            out.push(first);
        }
    }
    for c in chars {
        out.push(c);
    }
    out
}

// ---------------------------------------------------------------------------
// Convenience functions
// ---------------------------------------------------------------------------

/// Convert Chinese text to pinyin with tone marks.
///
/// This is a convenience wrapper around `PinyinConverter`.
pub fn to_pinyin(dict: &DictData, input: &str) -> Vec<String> {
    PinyinConverter::new(dict).convert(input, PinyinStyle::ToneMark)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod ref_tests {
    use super::*;
    use crate::dict::DictData;

    #[test]
    fn tonemark_is_borrowed_direct() {
        let conv = PinyinConverter::new(DictData::global());
        let out = conv.convert_ref("好", PinyinStyle::ToneMark);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_borrowed());
        assert_eq!(out[0].as_str(), "hǎo");
    }

    #[test]
    fn scratch_is_reused() {
        let c = PinyinConverter::new(DictData::global());
        // Drive convert_raw directly so the SIMD-gather path populates
        // scratch. convert_ref(..., ToneMark) uses convert_tonemark_borrowed,
        // which will route through scratch only after Task 11.
        let _ = c.convert("中国人", PinyinStyle::Plain);
        let cap1 = c.scratch_capacity();
        let _ = c.convert("你好世界", PinyinStyle::Plain);
        let cap2 = c.scratch_capacity();
        assert!(
            cap1 > 0 && cap2 >= cap1,
            "scratch must grow from zero and not shrink (cap1={cap1}, cap2={cap2})"
        );
    }

    #[test]
    fn scratch_accessor_exists_and_starts_empty() {
        let c = PinyinConverter::new(DictData::global());
        assert_eq!(c.scratch_capacity(), 0, "fresh converter has empty scratch");
    }

    #[test]
    fn scratch_capacity_reflects_manual_reserves() {
        let c = PinyinConverter::new(DictData::global());
        c.scratch_reserve_for_test(128);
        assert!(c.scratch_capacity() >= 128);
    }

    #[test]
    fn convert_ref_tonemark_borrows_from_dict() {
        let c = PinyinConverter::new(DictData::global());
        let syls = c.convert_ref("中国人", PinyinStyle::ToneMark);
        assert!(syls.iter().all(|s| s.is_borrowed()));
    }

    #[test]
    fn convert_raw_simd_parity() {
        let c = PinyinConverter::new(DictData::global());
        let got = c.convert("我们喜欢 Beijing 烤鸭", PinyinStyle::Plain);
        // `convert` emits one entry per *character* (ASCII is per-byte, CJK
        // is per-codepoint), so ASCII words like "Beijing" land as one entry
        // per letter. This test pins that full per-char layout as the
        // regression gate for the SIMD-gather rewrite of `convert_raw`.
        assert_eq!(got.join(" "), "wo men xi huan   B e i j i n g   kao ya");
    }

    #[test]
    fn heteronym_monophonic_matches_monomorphic() {
        let ju = crate::Judou::new();
        let mono = ju.pinyin("你好世界", PinyinStyle::ToneMark);
        let het: Vec<String> = ju
            .pinyin_heteronym_with(
                "你好世界",
                &PinyinOptions {
                    heteronym: true,
                    ..Default::default()
                },
            )
            .into_iter()
            .map(|row| row[0].clone())
            .collect();
        assert_eq!(mono, het);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- PinyinStyle tests ----------------------------------------------------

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
    fn pinyin_style_debug() {
        let s = format!("{:?}", PinyinStyle::ToneMark);
        assert!(s.contains("ToneMark"));
    }

    #[test]
    fn pinyin_style_eq() {
        assert_eq!(PinyinStyle::ToneMark, PinyinStyle::ToneMark);
        assert_ne!(PinyinStyle::ToneMark, PinyinStyle::Plain);
    }

    #[test]
    fn pinyin_style_clone() {
        let a = PinyinStyle::ToneMark;
        let b = a;
        assert_eq!(a, b);
    }

    #[test]
    fn pinyin_style_hash() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(PinyinStyle::ToneMark);
        set.insert(PinyinStyle::Plain);
        assert_eq!(set.len(), 2);
        assert!(set.contains(&PinyinStyle::ToneMark));
    }

    // -- Constants tests ------------------------------------------------------

    #[test]
    fn cjk_constants_are_correct() {
        assert_eq!(CJK_BASE, 0x4E00);
        assert_eq!(CJK_LIMIT, 0x4E00 + 0x5200);
        assert_eq!(POLYPHONIC, 0xFFFF);
    }

    // -- format_syllable tests ------------------------------------------------

    #[test]
    fn format_syllable_tone_mark_passthrough() {
        assert_eq!(format_syllable("zhong1", PinyinStyle::ToneMark), "zhong1");
        assert_eq!(format_syllable("", PinyinStyle::ToneMark), "");
    }

    // -- Char byte offset tests -----------------------------------------------

    #[test]
    fn char_byte_offsets_ascii() {
        let s = "Hello";
        let offsets: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        assert_eq!(offsets, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn char_byte_offsets_cjk() {
        let s = "\u{4E2D}\u{56FD}"; // 中国
        let offsets: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        // Each CJK char is 3 bytes in UTF-8.
        assert_eq!(offsets, vec![0, 3]);
    }

    #[test]
    fn char_byte_offsets_mixed() {
        let s = "A\u{4E2D}B"; // "A中B"
        let offsets: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        // 'A' at 0 (1 byte), '中' at 1 (3 bytes), 'B' at 4 (1 byte).
        assert_eq!(offsets, vec![0, 1, 4]);
    }

    // -- Non-CJK passthrough tests -------------------------------------------

    #[test]
    fn non_cjk_passthrough_ascii() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert("Hello", PinyinStyle::ToneMark);
        assert_eq!(result, vec!["H", "e", "l", "l", "o"]);
    }

    #[test]
    fn non_cjk_passthrough_empty() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert("", PinyinStyle::ToneMark);
        assert!(result.is_empty());
    }

    #[test]
    fn non_cjk_passthrough_punctuation() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert("!", PinyinStyle::ToneMark);
        assert_eq!(result, vec!["!"]);
    }

    #[test]
    fn non_cjk_passthrough_japanese() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        // Hiragana is outside CJK range, should pass through.
        let result = conv.convert("\u{3053}\u{3093}", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], "\u{3053}");
        assert_eq!(result[1], "\u{3093}");
    }

    // -- Converter creation tests ---------------------------------------------

    #[test]
    fn converter_new_does_not_panic() {
        let dd = DictData::global();
        let _conv = PinyinConverter::new(dd);
    }

    #[test]
    fn converter_syllable_refs_match_syllables() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        assert_eq!(conv.syllable_refs.len(), conv.syllables.len());
        for (owned, borrowed) in conv.syllables.iter().zip(conv.syllable_refs.iter()) {
            assert_eq!(owned.as_str(), *borrowed);
        }
    }

    // -- Basic pinyin lookup tests (with global dict) -------------------------

    #[test]
    fn basic_pinyin_lookup_known_char() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        // '中' (U+4E2D) should produce a non-empty pinyin reading.
        let result = conv.convert("\u{4E2D}", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 1, "expected 1 result for single CJK char");
        assert!(
            !result[0].is_empty() && result[0] != "?",
            "pinyin for '中' should not be empty or '?', got: {:?}",
            result[0]
        );
    }

    #[test]
    fn basic_pinyin_lookup_multiple_chars() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        // "中国" should produce 2 pinyin readings.
        let result = conv.convert("\u{4E2D}\u{56FD}", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 2);
        for (i, r) in result.iter().enumerate() {
            assert!(
                !r.is_empty() && r != "?",
                "pinyin for char {} should not be empty or '?', got: {:?}",
                i,
                r
            );
        }
    }

    #[test]
    fn pinyin_mixed_cjk_and_ascii() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert("A\u{4E2D}B", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], "A");
        assert_eq!(result[2], "B");
        // Middle element should be the pinyin for '中'.
        assert!(!result[1].is_empty() && result[1] != "?");
    }

    // -- convert_heteronym tests ----------------------------------------------

    #[test]
    fn convert_heteronym_non_cjk() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert_heteronym("AB");
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], vec!["A"]);
        assert_eq!(result[1], vec!["B"]);
    }

    #[test]
    fn convert_heteronym_known_char() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert_heteronym("\u{4E2D}");
        assert_eq!(result.len(), 1);
        assert!(!result[0].is_empty());
        // Each inner vec should have at least one reading.
        for reading in &result[0] {
            assert!(!reading.is_empty());
        }
    }

    #[test]
    fn convert_heteronym_empty() {
        let dd = DictData::global();
        let conv = PinyinConverter::new(dd);
        let result = conv.convert_heteronym("");
        assert!(result.is_empty());
    }

    // -- to_pinyin convenience function tests ---------------------------------

    #[test]
    fn to_pinyin_convenience_function() {
        let dd = DictData::global();
        let result = to_pinyin(dd, "\u{4E2D}");
        assert_eq!(result.len(), 1);
        assert!(!result[0].is_empty() && result[0] != "?");
    }

    // -- disambiguate helper tests (unit-level) -------------------------------

    #[test]
    fn disambiguate_falls_back_gracefully() {
        // With empty tries, disambiguate should return "?" for any char.
        let empty_phrase = DATrie::empty();
        let empty_char = DATrie::empty();
        let syllables: Vec<String> = vec!["zhong1".to_string()];
        let syllable_refs: Vec<&str> = syllables.iter().map(|s| s.as_str()).collect();
        let conv = PinyinConverter {
            flat_table: &[0u16; 0x5200],
            phrase_trie: &empty_phrase,
            char_trie: &empty_char,
            syllables: &syllables,
            syllable_refs,
            scratch: RefCell::new(Scratch::default()),
        };
        let result = conv.disambiguate("\u{4E2D}", 0, '\u{4E2D}');
        assert_eq!(result, "?");
    }

    // ── tone_number tests ────────────────────────────────────────

    #[test]
    fn tone_number_a_variants() {
        assert_eq!(tone_number('ā'), Some(1));
        assert_eq!(tone_number('á'), Some(2));
        assert_eq!(tone_number('ǎ'), Some(3));
        assert_eq!(tone_number('à'), Some(4));
        assert_eq!(tone_number('a'), None);
    }

    #[test]
    fn tone_number_u_umlaut_variants() {
        assert_eq!(tone_number('ǖ'), Some(1));
        assert_eq!(tone_number('ǘ'), Some(2));
        assert_eq!(tone_number('ǚ'), Some(3));
        assert_eq!(tone_number('ǜ'), Some(4));
    }

    #[test]
    fn tone_number_non_toned_returns_none() {
        assert_eq!(tone_number('z'), None);
        assert_eq!(tone_number('n'), None);
        assert_eq!(tone_number('ê'), None);
    }

    #[test]
    fn tone_number_combining_marks() {
        assert_eq!(tone_number('\u{0304}'), Some(1)); // combining macron
        assert_eq!(tone_number('\u{0301}'), Some(2)); // combining acute
        assert_eq!(tone_number('\u{030C}'), Some(3)); // combining caron
        assert_eq!(tone_number('\u{0300}'), Some(4)); // combining grave
    }

    // ── strip_tone tests ─────────────────────────────────────────

    #[test]
    fn strip_tone_a() {
        assert_eq!(strip_tone('ā'), Some('a'));
        assert_eq!(strip_tone('á'), Some('a'));
        assert_eq!(strip_tone('ǎ'), Some('a'));
        assert_eq!(strip_tone('à'), Some('a'));
        assert_eq!(strip_tone('a'), Some('a'));
    }

    #[test]
    fn strip_tone_u_umlaut() {
        assert_eq!(strip_tone('ǖ'), Some('ü'));
        assert_eq!(strip_tone('ǘ'), Some('ü'));
        assert_eq!(strip_tone('ǚ'), Some('ü'));
        assert_eq!(strip_tone('ǜ'), Some('ü'));
        assert_eq!(strip_tone('ü'), Some('ü'));
    }

    #[test]
    fn strip_tone_ascii_unchanged() {
        assert_eq!(strip_tone('z'), Some('z'));
        assert_eq!(strip_tone('h'), Some('h'));
    }

    #[test]
    fn strip_tone_combining_marks() {
        assert_eq!(strip_tone('\u{0300}'), None); // combining grave
        assert_eq!(strip_tone('\u{0301}'), None); // combining acute
        assert_eq!(strip_tone('\u{0304}'), None); // combining macron
        assert_eq!(strip_tone('\u{030C}'), None); // combining caron
    }

    // ── format_syllable tests ────────────────────────────────────

    #[test]
    fn format_tone_number() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::ToneNumber), "zhong1");
        assert_eq!(format_syllable("guó", PinyinStyle::ToneNumber), "guo2");
        assert_eq!(format_syllable("hǎo", PinyinStyle::ToneNumber), "hao3");
        assert_eq!(format_syllable("mà", PinyinStyle::ToneNumber), "ma4");
    }

    #[test]
    fn format_tone_number_neutral() {
        assert_eq!(format_syllable("ma", PinyinStyle::ToneNumber), "ma5");
        assert_eq!(format_syllable("de", PinyinStyle::ToneNumber), "de5");
    }

    #[test]
    fn format_plain() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::Plain), "zhong");
        assert_eq!(format_syllable("guó", PinyinStyle::Plain), "guo");
        assert_eq!(format_syllable("lǜ", PinyinStyle::Plain), "lü");
    }

    #[test]
    fn format_initial() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::Initial), "zh");
        assert_eq!(format_syllable("shì", PinyinStyle::Initial), "sh");
        assert_eq!(format_syllable("chī", PinyinStyle::Initial), "ch");
        assert_eq!(format_syllable("bā", PinyinStyle::Initial), "b");
        assert_eq!(format_syllable("rén", PinyinStyle::Initial), "r");
    }

    #[test]
    fn format_initial_vowel_syllable() {
        assert_eq!(format_syllable("ān", PinyinStyle::Initial), "");
        assert_eq!(format_syllable("ér", PinyinStyle::Initial), "");
    }

    #[test]
    fn format_first_letter() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::FirstLetter), "z");
        assert_eq!(format_syllable("guó", PinyinStyle::FirstLetter), "g");
        assert_eq!(format_syllable("rén", PinyinStyle::FirstLetter), "r");
    }

    #[test]
    fn format_first_letter_vowel_tone_marked() {
        // Regression: vowel-initial syllables with tone marks must strip
        // the diacritic, not return a raw UTF-8 lead byte.
        assert_eq!(format_syllable("ān", PinyinStyle::FirstLetter), "a");
        assert_eq!(format_syllable("ér", PinyinStyle::FirstLetter), "e");
        assert_eq!(format_syllable("ǐ", PinyinStyle::FirstLetter), "i");
        assert_eq!(format_syllable("ōu", PinyinStyle::FirstLetter), "o");
    }

    #[test]
    fn format_final_consonant_initial() {
        assert_eq!(format_syllable("zhōng", PinyinStyle::Final), "ōng");
        assert_eq!(format_syllable("shì", PinyinStyle::Final), "ì");
        assert_eq!(format_syllable("chī", PinyinStyle::Final), "ī");
        assert_eq!(format_syllable("bā", PinyinStyle::Final), "ā");
        assert_eq!(format_syllable("rén", PinyinStyle::Final), "én");
        assert_eq!(format_syllable("guó", PinyinStyle::Final), "uó");
    }

    #[test]
    fn format_final_vowel_initial() {
        // Vowel-initial syllables: initial is empty, so Final == full syllable.
        assert_eq!(format_syllable("ān", PinyinStyle::Final), "ān");
        assert_eq!(format_syllable("ér", PinyinStyle::Final), "ér");
    }

    #[test]
    fn format_u_umlaut_tone_number() {
        // In ToneNumber style, ü is conventionally written as v.
        assert_eq!(format_syllable("lǜ", PinyinStyle::ToneNumber), "lv4");
        assert_eq!(format_syllable("nǚ", PinyinStyle::ToneNumber), "nv3");
    }

    #[test]
    fn format_combining_marks_tone_number() {
        // ê̄ = ê + U+0304 (combining macron) → tone 1
        assert_eq!(format_syllable("ê\u{0304}", PinyinStyle::ToneNumber), "ê1");
        // m̀ = m + U+0300 (combining grave) → tone 4
        assert_eq!(format_syllable("m\u{0300}", PinyinStyle::ToneNumber), "m4");
        // m̄ = m + U+0304 (combining macron) → tone 1
        assert_eq!(format_syllable("m\u{0304}", PinyinStyle::ToneNumber), "m1");
    }

    #[test]
    fn format_combining_marks_plain() {
        // Combining marks should be stripped entirely in Plain style.
        assert_eq!(format_syllable("ê\u{0304}", PinyinStyle::Plain), "ê");
        assert_eq!(format_syllable("m\u{0300}", PinyinStyle::Plain), "m");
    }

    #[test]
    fn format_empty_syllable() {
        assert_eq!(format_syllable("", PinyinStyle::ToneMark), "");
        assert_eq!(format_syllable("", PinyinStyle::ToneNumber), "");
        assert_eq!(format_syllable("", PinyinStyle::Plain), "");
        assert_eq!(format_syllable("", PinyinStyle::Initial), "");
        assert_eq!(format_syllable("", PinyinStyle::FirstLetter), "");
        assert_eq!(format_syllable("", PinyinStyle::Final), "");
    }

    // ── sandhi cross-run / cross-ASCII-gap regression ───────────

    #[test]
    fn sandhi_across_ascii_gap_still_fires() {
        let c = PinyinConverter::new(DictData::global());
        let got = c.convert("不对", PinyinStyle::ToneMark).join(" ");
        assert_eq!(got, "bú duì");
        // `convert` emits the space as its own output slot, so
        // `join(" ")` produces three spaces total: one from the space
        // slot flanked by a join-space on each side.
        let got2 = c.convert("不 对", PinyinStyle::ToneMark).join(" ");
        assert_eq!(got2, "bú   duì");
    }

    // ── extract_initial tests ────────────────────────────────────

    #[test]
    fn extract_initial_two_letter() {
        assert_eq!(extract_initial("zhōng"), "zh");
        assert_eq!(extract_initial("chī"), "ch");
        assert_eq!(extract_initial("shì"), "sh");
    }

    #[test]
    fn extract_initial_single_letter() {
        assert_eq!(extract_initial("bā"), "b");
        assert_eq!(extract_initial("guó"), "g");
        assert_eq!(extract_initial("rén"), "r");
        assert_eq!(extract_initial("yī"), "y");
        assert_eq!(extract_initial("wǒ"), "w");
    }

    #[test]
    fn extract_initial_no_initial() {
        assert_eq!(extract_initial("ān"), "");
        assert_eq!(extract_initial("ér"), "");
    }
}
