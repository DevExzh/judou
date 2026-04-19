//! Runtime formatter for pinyin styles that are not served by a baked
//! table.
//!
//! The hot paths of the converter resolve a syllable to a
//! `&'static str` via [`super::tables::pick_table`]: one dispatch-level
//! table lookup per style + flag combination, zero allocations per
//! syllable. That covers every non-[`PinyinStyle::ToneMark`] combo in
//! the baked matrix (Tasks 4/5).
//!
//! For every combination outside the baked matrix — notably
//! [`PinyinStyle::ToneMark`] + `v_to_u`, plus the owned-string
//! conversion surfaces that still format per-syllable — callers fall
//! back to [`syllable_with`]. This function is the single
//! runtime-formatting site: it takes a tone-marked syllable string
//! (the canonical form stored in [`crate::dict::DictData::syllables`])
//! and rewrites it per the [`PinyinOptions`] flags.
//!
//! Callers MUST only invoke [`syllable_with`] when
//! [`super::tables::pick_table`] cannot satisfy the requested options
//! (or when they have a tone-mark `&str` in hand and no syllable
//! index with which to index a baked table). A runtime allocation is
//! expected on every call; the zero-allocation route is through
//! `pick_table` in the SIMD-gather paths.

use crate::PinyinOptions;
use crate::PinyinStyle;

// -- Tone/initial helpers (moved from mod.rs during Task 23) ---------------

/// Map a tone-marked letter to its tone number (1-4).
/// Returns `None` for letters without tone marks (neutral tone / tone 5).
/// Handles both precomposed diacritics and combining diacritical marks.
pub(super) fn tone_number(c: char) -> Option<u8> {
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
pub(super) fn strip_tone(c: char) -> Option<char> {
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
pub(super) fn extract_initial(syllable: &str) -> &str {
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
///
/// Thin wrapper that forwards to [`syllable_with`]; the runtime
/// formatting logic lives in this module. Callers on the hot path should
/// route through [`super::tables::pick_table`] instead — this wrapper
/// (and [`syllable_with`]) is the fallback for tone-mark `&str` inputs
/// and for flag combinations outside the baked matrix.
pub fn format_syllable_with(syllable: &str, opts: &PinyinOptions) -> String {
    syllable_with(syllable, opts)
}

/// Format a tone-marked syllable per `opts`.
///
/// Invoked in two scenarios:
///
/// 1. When [`super::tables::pick_table`] cannot return a pre-baked
///    `&'static str` for the requested options — today that is the
///    [`PinyinStyle::ToneMark`] path (its canonical storage is
///    `DictData::syllables()`, a `&[String]`, so the tone-mark + `v_to_u`
///    combo and the ToneMark passthrough land here).
/// 2. From the owned conversion surfaces (`convert_with`,
///    `convert_heteronym_with`) that have a tone-mark `&str` per syllable
///    rather than a syllable index, and therefore cannot dispatch
///    through the baked-table index lookup.
///
/// Returns a freshly allocated [`String`]; the zero-allocation hot path
/// goes through `pick_table` in the SIMD-gather borrowed code path.
pub(crate) fn syllable_with(syllable: &str, opts: &PinyinOptions) -> String {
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
/// `super::INITIALS` prefix.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::DictData;
    use crate::pinyin::PinyinConverter;

    /// Parity test: the formatter's output for an exotic flag combination
    /// must match the pre-Task-17 runtime-formatter output byte-for-byte.
    /// The expected string was captured by running the pre-extract
    /// formatter (the logic this module now owns) on the probe input
    /// and pinning the result.
    ///
    /// The plan's hand-pasted `"ni3hao3 nü3shi4"` was unverified; the
    /// real v0.2 output is one entry per input character with `v_to_u=true`
    /// rewriting ü to `u:` and ToneNumberInline placing the tone digit
    /// directly after the vowel that carried the tone mark.
    #[test]
    fn format_fallback_matches_v02_for_exotic_combos() {
        let opts = PinyinOptions {
            style: PinyinStyle::ToneNumberInline,
            v_to_u: true,
            neutral_tone_with_five: true,
            ..Default::default()
        };
        let c = PinyinConverter::new(DictData::global());
        let got = c.convert_with("你好女士", &opts);
        assert_eq!(got.join(" "), "ni3 ha3o nu:3 shi4");
    }

    // -- format_syllable passthrough / empty ----------------------------------

    #[test]
    fn format_syllable_tone_mark_passthrough() {
        assert_eq!(format_syllable("zhong1", PinyinStyle::ToneMark), "zhong1");
        assert_eq!(format_syllable("", PinyinStyle::ToneMark), "");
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
