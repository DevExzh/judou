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
//!   entry and remain outside this module. The caller (Task 15's
//!   `String`-output layer) is responsible for rewriting A不A / A一A
//!   at the string stage because those targets are not present in the
//!   index table.
//!
//! Introduced in Task 13 of the v0.3.0 pinyin rework; the
//! index-based [`apply_tone_sandhi`] was added in Task 14.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::dict::DictData;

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
            .position(|s| s == target)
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
            .position(|s| s == "yì")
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
/// cannot be expressed as a syllable-index rewrite. The caller is
/// responsible for applying those patterns at the `String`-output
/// layer (Task 15).
///
/// `input_chars` and `indices` must have the same length (one entry
/// per logical output slot); `tones` is the parallel tone table from
/// `DictData::syllable_tones()`. An empty or single-element input is
/// a no-op.
#[allow(dead_code)] // Task 15 wires this into the convert pipeline.
pub(crate) fn apply_tone_sandhi(input_chars: &[char], indices: &mut [u16], tones: &'static [u8]) {
    debug_assert_eq!(input_chars.len(), indices.len());

    let n = indices.len();
    if n < 2 {
        return;
    }

    let map = sandhi_map();

    for i in 0..n - 1 {
        let this = indices[i];
        let Some(&target_before_4) = map.get(&this) else {
            continue;
        };

        let ch = input_chars[i];
        let next_tone = tones[indices[i + 1] as usize];

        if ch == '一' {
            // Skip sandhi when 一 is in an enumeration context (e.g.
            // 一二三四五).
            if is_counting_digit(input_chars[i + 1]) {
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
#[allow(dead_code)] // Task 15 wires the caller that reaches this helper.
fn is_counting_digit(ch: char) -> bool {
    matches!(
        ch,
        '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '零'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idx(s: &str) -> u16 {
        DictData::global()
            .syllables()
            .iter()
            .position(|x| x == s)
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
}
