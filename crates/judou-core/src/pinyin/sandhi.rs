//! Tone-sandhi lookup map and index-based rewrite pass.
//!
//! Exposes [`sandhi_map`], a lazily-initialised `HashMap<u16, u16>` that
//! maps a source tone-marked syllable index to its canonical sandhi
//! target, and [`apply_tone_sandhi`], an in-place rewrite over a slice
//! of syllable indices. Currently seeds the two "before 4th tone"
//! pairs from the static syllable list:
//!
//! * `bù` → `bú`
//! * `yī` → `yí`
//!
//! # Caveats
//!
//! * `yī` has a second target, `yì`, used before 1st/2nd/3rd tones. A
//!   `HashMap<u16, u16>` cannot express multiple outputs per key, so
//!   that alternate is resolved by [`apply_tone_sandhi`] consulting
//!   [`sandhi_yi_tone23`] — not via [`sandhi_map`].
//!
//! * The A不A / A一A neutral-tone patterns produce plain `"bu"` /
//!   `"yi"` strings which are not present in the tone-marked syllable
//!   table; they therefore cannot be represented as a `u16 -> u16`
//!   entry and are handled by the dedicated post-pass helpers
//!   [`apply_neutral_sandhi_cows`] /
//!   [`apply_neutral_sandhi_syllables`] in this module.
//!
//! * Callers may set `indices[i] == `[`ASCII_SENTINEL`] (i.e.
//!   `u16::MAX`) for output slots that carry no tone-marked syllable
//!   (ASCII passthrough, punctuation). [`apply_tone_sandhi`] skips
//!   such slots both as the source and as the "next" slot, so
//!   cross-gap sandhi (e.g. `"不 对"` → `"bú   duì"`) still fires.
//!
//! Introduced in Task 13 of the v0.3.0 pinyin rework; the
//! index-based [`apply_tone_sandhi`] was added in Task 14.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use crate::dict::DictData;
use crate::pinyin::syllable::PinyinSyllable;

/// Sentinel syllable index marking a non-tonal output slot (ASCII
/// passthrough, punctuation) in the sandhi indices buffer. Set by
/// callers so cross-gap rules can "see past" non-pinyin slots; the
/// `.get().copied().unwrap_or(0)` reads below also tolerate it as an
/// out-of-range fallback.
pub(crate) const ASCII_SENTINEL: u16 = u16::MAX;

/// Fast presence check: return `true` iff `input_chars` contains 不
/// (U+4E0D) or 一 (U+4E00).
///
/// Used as an early-exit gate by the sandhi entrypoints
/// ([`apply_tone_sandhi`], [`apply_neutral_sandhi_cows`],
/// [`apply_neutral_sandhi_syllables`]) — when neither character is
/// present the whole pass is provably a no-op, so we skip the main
/// loops (and the `sandhi_map()` lookup in the tone-sandhi case)
/// entirely.
///
/// Correctness: every code path in the sandhi pass that would mutate
/// state first requires `ch == '不'` or `ch == '一'` at some position,
/// so a negative result here is conservative. This is an O(n) scan
/// over a `&[char]` slice (4 bytes per element), which LLVM
/// auto-vectorises well.
#[inline]
fn has_bu_or_yi(input_chars: &[char]) -> bool {
    for &ch in input_chars {
        if ch == '不' || ch == '一' {
            return true;
        }
    }
    false
}

/// Return the sandhi map, building it on first call.
///
/// Keys are syllable indices into `DictData::global().syllables()`;
/// values are the corresponding sandhi-target syllable indices.
pub(super) fn sandhi_map() -> &'static HashMap<u16, u16> {
    static SANDHI_MAP: OnceLock<HashMap<u16, u16>> = OnceLock::new();
    SANDHI_MAP.get_or_init(build_sandhi_map)
}

fn build_sandhi_map() -> HashMap<u16, u16> {
    let syllables = DictData::global().syllables();

    let index_of = |target: &str| -> u16 {
        syllables
            .iter()
            .position(|s| *s == target)
            .unwrap_or_else(|| {
                panic!("sandhi seed syllable {target:?} missing from syllable table")
            }) as u16
    };

    let mut map = HashMap::with_capacity(2);
    map.insert(index_of("bù"), index_of("bú"));
    map.insert(index_of("yī"), index_of("yí"));
    map
}

/// Return the syllable index of `yì`, built on first call.
///
/// Used by [`apply_tone_sandhi`] to rewrite `yī` → `yì` before a
/// 1st/2nd/3rd-tone syllable. Not representable in [`sandhi_map`]
/// because `yī` already has a different sandhi target (`yí`) before
/// 4th-tone syllables.
pub(super) fn sandhi_yi_tone23() -> u16 {
    static YI_TONE23: OnceLock<u16> = OnceLock::new();
    *YI_TONE23.get_or_init(|| {
        DictData::global()
            .syllables()
            .iter()
            .position(|s| *s == "yì")
            .expect("sandhi target syllable \"yì\" missing from syllable table") as u16
    })
}

/// Apply index-based tone-sandhi rules for 不 and 一 in place.
///
/// Covers the following rules from the legacy string-based pass:
///
/// * `bù` → `bú` before a 4th-tone syllable.
/// * `yī` → `yí` before a 4th-tone syllable.
/// * `yī` → `yì` before a 1st/2nd/3rd-tone syllable.
/// * `yī` unchanged when followed by a counting / enumeration digit
///   (`二三四五六七八九十零`), detected via `input_chars`.
///
/// The A不A / A一A neutral-tone rewrites (`bù` → `bu`, `yī` → `yi`)
/// are intentionally *not* handled here: the plain `"bu"` / `"yi"`
/// targets are not present in the tone-marked syllable table and so
/// cannot be expressed as a syllable-index rewrite. Call
/// [`apply_neutral_sandhi_cows`] or
/// [`apply_neutral_sandhi_syllables`] on the Cow/syllable-typed
/// output after this pass to cover those.
///
/// `input_chars` and `indices` must have the same length (one entry
/// per logical output slot); `tones` is the parallel tone table from
/// `DictData::syllable_tones()`. An empty or single-element input is
/// a no-op.
pub(crate) fn apply_tone_sandhi(input_chars: &[char], indices: &mut [u16], tones: &'static [u8]) {
    debug_assert_eq!(input_chars.len(), indices.len());

    let n = indices.len();
    if n < 2 {
        return;
    }

    // Approach H: presence-check early-exit. If the input contains
    // neither 不 nor 一, no sandhi rule can possibly fire — skip the
    // O(n²)-worst-case main loop and the `sandhi_map()` lookups.
    if !has_bu_or_yi(input_chars) {
        return;
    }

    let map = sandhi_map();

    for i in 0..n - 1 {
        let this = indices[i];
        // Skip non-tonal slots (ASCII passthrough, punctuation): they
        // can never be a sandhi source.
        if this == ASCII_SENTINEL {
            continue;
        }
        let Some(&target_before_4) = map.get(&this) else {
            continue;
        };

        // Find the next tonal slot, skipping `ASCII_SENTINEL`s so
        // cross-gap patterns (e.g. `"不 对"`) still fire. If there is
        // no next tonal slot, both `next_idx` and `next_ch` stay at
        // their sentinel values and no rule triggers.
        let mut next_idx: u16 = ASCII_SENTINEL;
        let mut next_ch: char = '\0';
        for (j, &idx) in indices.iter().enumerate().skip(i + 1) {
            if idx != ASCII_SENTINEL {
                next_idx = idx;
                next_ch = input_chars.get(j).copied().unwrap_or('\0');
                break;
            }
        }

        // Defensive gets so an out-of-range next-slot index reads
        // tone 0, which triggers no rule.
        let ch = input_chars.get(i).copied().unwrap_or('\0');
        let next_tone = tones.get(next_idx as usize).copied().unwrap_or(0);

        if ch == '一' {
            // Skip sandhi when 一 is in an enumeration context (e.g.
            // 一二三四五).
            if is_counting_digit(next_ch) {
                continue;
            }
            if next_tone == 4 {
                indices[i] = target_before_4;
            } else if (1..=3).contains(&next_tone) {
                indices[i] = sandhi_yi_tone23();
            }
        } else if ch == '不' && next_tone == 4 {
            indices[i] = target_before_4;
        }
    }
}

/// Chinese counting digit characters (excluding 一 itself).
/// When 一 is followed by one of these, it is in an enumeration
/// context and tone sandhi does not apply.
fn is_counting_digit(ch: char) -> bool {
    matches!(
        ch,
        '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '零'
    )
}

/// Like [`apply_neutral_sandhi_cows`] but for a
/// `PinyinSyllable<'static>` slice; rewritten slots become owned.
pub(crate) fn apply_neutral_sandhi_syllables(
    input_chars: &[char],
    out: &mut [PinyinSyllable<'static>],
) {
    let n = out.len();
    if n < 3 {
        return;
    }
    // Approach H: presence-check early-exit. The main loop only
    // rewrites slots whose char is '不' or '一', so if the input
    // contains neither we skip the scan entirely.
    if !has_bu_or_yi(input_chars) {
        return;
    }
    for i in 1..n - 1 {
        let ch = input_chars[i];
        if ch != '不' && ch != '一' {
            continue;
        }
        if input_chars[i - 1] == input_chars[i + 1] {
            let s = if ch == '不' { "bu" } else { "yi" };
            out[i] = PinyinSyllable::owned(s.to_owned());
        }
    }
}

/// Like [`apply_neutral_sandhi_syllables`] but for a `Cow<'static, str>`
/// slice; rewritten slots become `Cow::Borrowed("bu")` / `Cow::Borrowed("yi")`
/// (no allocation — the two strings are interned into the static blob by
/// virtue of being string literals).
///
/// If `indices` is `Some`, the matching slot in the parallel sandhi-index
/// buffer is overwritten with [`ASCII_SENTINEL`] to signal to downstream
/// table-based formatters (e.g. `pick_table` in `convert_with`) that the
/// canonical dict-indexed syllable no longer matches the Cow string and
/// the runtime formatter must be invoked for that slot instead.
pub(crate) fn apply_neutral_sandhi_cows(
    input_chars: &[char],
    out: &mut [Cow<'static, str>],
    mut indices: Option<&mut [u16]>,
) {
    let n = out.len();
    if n < 3 {
        return;
    }
    // Approach H: presence-check early-exit. The main loop only
    // rewrites slots whose char is '不' or '一', so if the input
    // contains neither we skip the scan entirely.
    if !has_bu_or_yi(input_chars) {
        return;
    }
    for i in 1..n - 1 {
        let ch = input_chars[i];
        if ch != '不' && ch != '一' {
            continue;
        }
        if input_chars[i - 1] == input_chars[i + 1] {
            let s: &'static str = if ch == '不' { "bu" } else { "yi" };
            out[i] = Cow::Borrowed(s);
            if let Some(ref mut idx_buf) = indices {
                idx_buf[i] = ASCII_SENTINEL;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idx(s: &str) -> u16 {
        DictData::global()
            .syllables()
            .iter()
            .position(|x| *x == s)
            .unwrap_or_else(|| panic!("syllable {s:?} missing from table")) as u16
    }

    fn tones() -> &'static [u8] {
        DictData::global().syllable_tones()
    }

    #[test]
    fn bu_flips_to_bu2_before_4th_tone() {
        let map = sandhi_map();
        let d = DictData::global();
        let bu4 = d.syllables().iter().position(|s| *s == "bù").unwrap() as u16;
        let bu2 = d.syllables().iter().position(|s| *s == "bú").unwrap() as u16;
        assert_eq!(map.get(&bu4), Some(&bu2));
    }

    #[test]
    fn yi_flips_to_yi2_before_4th_tone() {
        let map = sandhi_map();
        let d = DictData::global();
        let yi1 = d.syllables().iter().position(|s| *s == "yī").unwrap() as u16;
        let yi2 = d.syllables().iter().position(|s| *s == "yí").unwrap() as u16;
        assert_eq!(map.get(&yi1), Some(&yi2));
    }

    #[test]
    fn sandhi_map_has_no_spurious_entries() {
        let map = sandhi_map();
        let d = DictData::global();
        let ma = d.syllables().iter().position(|s| *s == "ma").unwrap() as u16;
        assert_eq!(map.get(&ma), None);
    }

    // --- apply_tone_sandhi: 一 rules --------------------------------------

    #[test]
    fn yi_rule_before_fourth_tone() {
        // 一样 (yī yàng) → (yí yàng)
        let input = ['一', '样'];
        let mut indices = [idx("yī"), idx("yàng")];
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, [idx("yí"), idx("yàng")]);
    }

    #[test]
    fn yi_rule_before_first_tone() {
        // 一天 (yī tiān) → (yì tiān)
        let input = ['一', '天'];
        let mut indices = [idx("yī"), idx("tiān")];
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, [idx("yì"), idx("tiān")]);
    }

    #[test]
    fn yi_rule_before_second_tone() {
        // 一年 (yī nián) → (yì nián)
        let input = ['一', '年'];
        let mut indices = [idx("yī"), idx("nián")];
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, [idx("yì"), idx("nián")]);
    }

    #[test]
    fn yi_rule_before_third_tone() {
        // 一点 (yī diǎn) → (yì diǎn)
        let input = ['一', '点'];
        let mut indices = [idx("yī"), idx("diǎn")];
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, [idx("yì"), idx("diǎn")]);
    }

    #[test]
    fn yi_rule_before_neutral_tone() {
        // 一个 in a neutral-tone reading: rule only fires for tones 1..=4.
        let input = ['一', '个'];
        let mut indices = [idx("yī"), idx("ge")];
        let before = indices;
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, before);
    }

    #[test]
    fn yi_rule_skipped_for_counting_digit() {
        // 一二 in enumeration context: 一 must stay yī.
        let input = ['一', '二'];
        let mut indices = [idx("yī"), idx("èr")];
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, [idx("yī"), idx("èr")]);
    }

    // --- apply_tone_sandhi: 不 rules --------------------------------------

    #[test]
    fn bu_rule_before_fourth_tone() {
        // 不对 (bù duì) → (bú duì)
        let input = ['不', '对'];
        let mut indices = [idx("bù"), idx("duì")];
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, [idx("bú"), idx("duì")]);
    }

    #[test]
    fn bu_rule_before_non_fourth_tone() {
        // 不好 (bù hǎo): 3rd tone, 不 unchanged.
        let input = ['不', '好'];
        let mut indices = [idx("bù"), idx("hǎo")];
        let before = indices;
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, before);
    }

    // --- apply_tone_sandhi: short-input no-ops ----------------------------

    #[test]
    fn short_input_is_noop() {
        // Empty slice.
        let empty_chars: [char; 0] = [];
        let mut empty_indices: [u16; 0] = [];
        apply_tone_sandhi(&empty_chars, &mut empty_indices, tones());

        // Single element: must not attempt to read i+1.
        let single_chars = ['一'];
        let mut single_indices = [idx("yī")];
        let before = single_indices;
        apply_tone_sandhi(&single_chars, &mut single_indices, tones());
        assert_eq!(single_indices, before);
    }

    // --- Approach H: presence-check fast path ----------------------------

    #[test]
    fn presence_check_detects_bu_and_yi() {
        assert!(!has_bu_or_yi(&[]));
        assert!(!has_bu_or_yi(&['你', '好', '世', '界']));
        assert!(has_bu_or_yi(&['你', '不', '好']));
        assert!(has_bu_or_yi(&['一', '二', '三']));
        assert!(has_bu_or_yi(&['x', 'y', '不']));
        assert!(has_bu_or_yi(&['一']));
        assert!(has_bu_or_yi(&['不']));
        // Chars that share no prefix confusion with 不/一.
        assert!(!has_bu_or_yi(&['丁', '丂', '七', '丆', '丅']));
    }

    #[test]
    fn fast_path_skip_without_bu_or_yi_leaves_indices_unchanged() {
        // 你好 → no 不/一 present; the fast path must be a pure no-op
        // even when tone context would otherwise match.
        let input = ['你', '好'];
        let mut indices = [idx("nǐ"), idx("hǎo")];
        let before = indices;
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(indices, before);
    }

    #[test]
    fn fast_path_still_fires_when_bu_or_yi_present_mid_input() {
        // Presence check must not short-circuit when 不/一 appears
        // anywhere — here at position 2.
        let input = ['我', '说', '不', '对'];
        let mut indices = [idx("wǒ"), idx("shuō"), idx("bù"), idx("duì")];
        apply_tone_sandhi(&input, &mut indices, tones());
        assert_eq!(
            indices,
            [idx("wǒ"), idx("shuō"), idx("bú"), idx("duì")]
        );
    }
}
