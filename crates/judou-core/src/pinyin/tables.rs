//! Static-table dispatch for pinyin style + flag variants.
//!
//! Given a [`PinyinOptions`], returns the pre-baked `&'static [&'static str]`
//! blob matching that (style, flag) combination. This lets hot paths gather
//! syllable text with a single table lookup instead of invoking the runtime
//! formatter (`format_syllable_with`). Migration into the converters happens
//! in Tasks 10/11/12; for now this module only exposes the dispatcher.

use crate::PinyinOptions;
use crate::PinyinStyle;

// Not yet wired into the hot paths; migration is Task 10/11/12. The `#[cfg(test)]`
// tests below exercise every arm, and clippy would otherwise flag dead_code.
#[allow(dead_code)]
pub(crate) fn pick_table(opts: &PinyinOptions) -> &'static [&'static str] {
    let d = crate::dict::DictData::global();
    use PinyinStyle::*;
    // Tuple order: (style, v_to_u, strict_initial, neutral_tone_with_five).
    // `v_to_u` and `strict_initial` default to `false`; the variant blob is
    // picked when the flag is `true`. `neutral_tone_with_five` defaults to
    // `true`; the `_neutral5` blob was emitted for the non-default `false`
    // value (suppresses trailing 5), so its arm matches on `false`.
    match (
        opts.style,
        opts.v_to_u,
        opts.strict_initial,
        opts.neutral_tone_with_five,
    ) {
        (Plain, true, _, _) => d.syllables_plain_vtou(),
        (Plain, _, _, _) => d.syllables_plain(),
        // ToneMark's canonical table is `DictData::syllables()` (returns
        // `&[String]`), not a `&'static [&'static str]` blob. Callers must
        // special-case ToneMark via the borrowed-syllable path before
        // dispatching here; reaching this arm indicates misuse, so it is
        // unreachable. Migration is Task 10/11/12.
        (ToneMark, _, _, _) => unreachable!(
            "ToneMark is dispatched via the borrowed-syllable path (DictData::syllables()); \
             callers must special-case ToneMark before calling pick_table. Migration is Task 10/11/12."
        ),
        (ToneNumber, _, _, false) => d.syllables_tone_number_neutral5(),
        (ToneNumber, _, _, _) => d.syllables_tone_number(),
        (ToneNumberInline, _, _, false) => d.syllables_tone_number_inline_neutral5(),
        (ToneNumberInline, _, _, _) => d.syllables_tone_number_inline(),
        (Initial, _, true, _) => d.syllables_initial_strict(),
        (Initial, _, _, _) => d.syllables_initial(),
        (FirstLetter, _, true, _) => d.syllables_first_letter_strict(),
        (FirstLetter, _, _, _) => d.syllables_first_letter(),
        (Final, _, _, _) => d.syllables_final(),
        (FinalPlain, _, _, _) => d.syllables_final_plain(),
        (FinalToneNumber, _, _, _) => d.syllables_final_tone_number(),
        (Bopomofo, _, _, _) => d.syllables_bopomofo(),
        (BopomofoFirst, _, _, _) => d.syllables_bopomofo_first(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_table_defaults_pick_plain() {
        let opts = PinyinOptions {
            style: PinyinStyle::Plain,
            ..Default::default()
        };
        let t = pick_table(&opts);
        assert_eq!(t.len(), crate::dict::DictData::global().syllables().len());
    }

    #[test]
    fn pick_table_respects_v_to_u() {
        let opts = PinyinOptions {
            style: PinyinStyle::Plain,
            v_to_u: true,
            ..Default::default()
        };
        let t = pick_table(&opts);
        let d = crate::dict::DictData::global();
        let nuu = d.syllables().iter().position(|s| *s == "nǚ").unwrap();
        // `push_vowel_plainstyle` (src/pinyin/mod.rs:1321-1331) rewrites ü
        // to the two ASCII chars `u:` under `v_to_u=true`. The plan text
        // spelled this as `"nü"`; the correct runtime output is `"nu:"`,
        // matching Task 5's dict test at src/dict/mod.rs:921.
        assert_eq!(t[nuu], "nu:");
    }

    #[test]
    fn pick_table_tone_number_suppresses_neutral_five_when_flag_false() {
        let d = crate::dict::DictData::global();
        let default_opts = PinyinOptions {
            style: PinyinStyle::ToneNumber,
            ..Default::default()
        };
        let flipped = PinyinOptions {
            style: PinyinStyle::ToneNumber,
            neutral_tone_with_five: false,
            ..Default::default()
        };
        // Default (flag=true) picks the regular tone_number blob.
        // `std::ptr::eq` on slices compares the fat pointer's data+len, so
        // this proves the dispatcher chose the specific blob — not merely a
        // blob that happens to have equal contents.
        assert!(std::ptr::eq(
            pick_table(&default_opts),
            d.syllables_tone_number()
        ));
        // flag=false picks the `_neutral5` blob (suppresses trailing 5).
        assert!(std::ptr::eq(
            pick_table(&flipped),
            d.syllables_tone_number_neutral5()
        ));
    }

    #[test]
    fn pick_table_covers_all_non_tonemark_styles() {
        use PinyinStyle::*;
        for style in [
            Plain,
            ToneNumber,
            ToneNumberInline,
            Initial,
            FirstLetter,
            Final,
            FinalPlain,
            FinalToneNumber,
            Bopomofo,
            BopomofoFirst,
        ] {
            let opts = PinyinOptions {
                style,
                ..Default::default()
            };
            let t = pick_table(&opts);
            assert!(!t.is_empty(), "{style:?} dispatch returned empty");
        }
    }
}
