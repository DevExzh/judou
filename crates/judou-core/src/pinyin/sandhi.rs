//! Tone sandhi on dictionary indices, before style formatting.

use std::sync::OnceLock;

/// ASCII, punctuation and unknown readings have no tone.
pub(crate) const ASCII_SENTINEL: u16 = u16::MAX;

struct Readings {
    bu4: u16,
    bu2: u16,
    bu: u16,
    yi1: u16,
    yi2: u16,
    yi4: u16,
    yi: u16,
}

fn readings() -> &'static Readings {
    static READINGS: OnceLock<Readings> = OnceLock::new();
    READINGS.get_or_init(|| {
        let syllables = crate::dict::SYLLABLE_LIST;
        let index = |s: &str| {
            syllables
                .iter()
                .position(|&v| v == s)
                .unwrap_or_else(|| panic!("missing sandhi reading {s}")) as u16
        };
        Readings {
            bu4: index("bù"),
            bu2: index("bú"),
            bu: index("bu"),
            yi1: index("yī"),
            yi2: index("yí"),
            yi4: index("yì"),
            yi: index("yi"),
        }
    })
}

/// Rewrite left to right so each lookahead sees the original reading.
/// A不A / A一A use immediate neighbours, including passthrough characters.
/// Only the tone rules look across gaps such as the space in 不 对.
pub(super) fn apply_tone_sandhi(input_chars: &[u32], indices: &mut [u16], tones: &[u8]) {
    debug_assert_eq!(input_chars.len(), indices.len());
    let r = readings();
    for i in 0..indices.len().saturating_sub(1) {
        let ch = input_chars[i];
        if ch != '不' as u32 && ch != '一' as u32 {
            continue;
        }
        if i > 0 && input_chars[i - 1] == input_chars[i + 1] {
            indices[i] = if ch == '不' as u32 { r.bu } else { r.yi };
            continue;
        }
        let this = indices[i];
        if this != r.bu4 && this != r.yi1 {
            continue;
        }
        let mut j = i + 1;
        while j < indices.len() && indices[j] == ASCII_SENTINEL {
            j += 1;
        }
        if j == indices.len() {
            break;
        }
        if ch == '一' as u32 && is_counting_digit(char::from_u32(input_chars[j]).unwrap()) {
            continue;
        }
        match tones.get(indices[j] as usize) {
            Some(4) => indices[i] = if this == r.bu4 { r.bu2 } else { r.yi2 },
            Some(1..=3) if ch == '一' as u32 => indices[i] = r.yi4,
            _ => {},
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::DictData;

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
    fn neutral_sandhi_uses_adjacent_chars_even_when_not_tonal() {
        let input = ['A', '不', 'A', '看', '一', '看'];
        let mut indices = [
            ASCII_SENTINEL,
            idx("bù"),
            ASCII_SENTINEL,
            idx("kàn"),
            idx("yí"),
            idx("kàn"),
        ];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices[1], idx("bu"));
        assert_eq!(indices[4], idx("yi"));
    }

    #[test]
    fn homophones_and_already_changed_readings_stay_unchanged() {
        let input = ['衣', '对', '一', '天'];
        let mut indices = [idx("yī"), idx("duì"), idx("yí"), idx("tiān")];
        let before = indices;
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, before);
    }

    #[test]
    fn next_tone_uses_original_reading_across_gaps() {
        let input = ['一', ' ', '不', '对'];
        let mut indices = [idx("yī"), ASCII_SENTINEL, idx("bù"), idx("duì")];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, [idx("yí"), ASCII_SENTINEL, idx("bú"), idx("duì")]);
    }

    // --- apply_tone_sandhi: 一 rules --------------------------------------

    #[test]
    fn yi_rule_before_fourth_tone() {
        // 一样 (yī yàng) → (yí yàng)
        let input = ['一', '样'];
        let mut indices = [idx("yī"), idx("yàng")];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, [idx("yí"), idx("yàng")]);
    }

    #[test]
    fn yi_rule_before_first_tone() {
        // 一天 (yī tiān) → (yì tiān)
        let input = ['一', '天'];
        let mut indices = [idx("yī"), idx("tiān")];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, [idx("yì"), idx("tiān")]);
    }

    #[test]
    fn yi_rule_before_second_tone() {
        // 一年 (yī nián) → (yì nián)
        let input = ['一', '年'];
        let mut indices = [idx("yī"), idx("nián")];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, [idx("yì"), idx("nián")]);
    }

    #[test]
    fn yi_rule_before_third_tone() {
        // 一点 (yī diǎn) → (yì diǎn)
        let input = ['一', '点'];
        let mut indices = [idx("yī"), idx("diǎn")];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, [idx("yì"), idx("diǎn")]);
    }

    #[test]
    fn yi_rule_before_neutral_tone() {
        // 一个 in a neutral-tone reading: rule only fires for tones 1..=4.
        let input = ['一', '个'];
        let mut indices = [idx("yī"), idx("ge")];
        let before = indices;
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, before);
    }

    #[test]
    fn yi_rule_skipped_for_counting_digit() {
        // 一二 in enumeration context: 一 must stay yī.
        let input = ['一', '二'];
        let mut indices = [idx("yī"), idx("èr")];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, [idx("yī"), idx("èr")]);
    }

    // --- apply_tone_sandhi: 不 rules --------------------------------------

    #[test]
    fn bu_rule_before_fourth_tone() {
        // 不对 (bù duì) → (bú duì)
        let input = ['不', '对'];
        let mut indices = [idx("bù"), idx("duì")];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, [idx("bú"), idx("duì")]);
    }

    #[test]
    fn bu_rule_before_non_fourth_tone() {
        // 不好 (bù hǎo): 3rd tone, 不 unchanged.
        let input = ['不', '好'];
        let mut indices = [idx("bù"), idx("hǎo")];
        let before = indices;
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, before);
    }

    // --- apply_tone_sandhi: short-input no-ops ----------------------------

    #[test]
    fn short_input_is_noop() {
        // Empty slice.
        let empty_chars: [char; 0] = [];
        let mut empty_indices: [u16; 0] = [];
        apply_tone_sandhi(&empty_chars.map(u32::from), &mut empty_indices, tones());

        // Single element: must not attempt to read i+1.
        let single_chars = ['一'];
        let mut single_indices = [idx("yī")];
        let before = single_indices;
        apply_tone_sandhi(&single_chars.map(u32::from), &mut single_indices, tones());
        assert_eq!(single_indices, before);
    }

    #[test]
    fn fast_path_skip_without_bu_or_yi_leaves_indices_unchanged() {
        // 你好 → no 不/一 present; the fast path must be a pure no-op
        // even when tone context would otherwise match.
        let input = ['你', '好'];
        let mut indices = [idx("nǐ"), idx("hǎo")];
        let before = indices;
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, before);
    }

    #[test]
    fn fast_path_still_fires_when_bu_or_yi_present_mid_input() {
        // Presence check must not short-circuit when 不/一 appears
        // anywhere — here at position 2.
        let input = ['我', '说', '不', '对'];
        let mut indices = [idx("wǒ"), idx("shuō"), idx("bù"), idx("duì")];
        apply_tone_sandhi(&input.map(u32::from), &mut indices, tones());
        assert_eq!(indices, [idx("wǒ"), idx("shuō"), idx("bú"), idx("duì")]);
    }
}
