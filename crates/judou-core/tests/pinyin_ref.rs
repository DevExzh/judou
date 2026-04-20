use judou_core::{Judou, PinyinStyle, PinyinSyllable};

#[test]
fn tonemark_syllables_are_borrowed() {
    let ju = Judou::new();
    let out: Vec<PinyinSyllable<'static>> = ju.pinyin_ref("中国人", PinyinStyle::ToneMark);
    assert_eq!(out.len(), 3);
    for s in &out {
        assert!(
            matches!(s.clone().into_cow(), std::borrow::Cow::Borrowed(_)),
            "ToneMark should borrow for {s}"
        );
    }
    let flat: Vec<String> = out.iter().map(|s| s.to_string()).collect();
    assert_eq!(flat, vec!["zhōng", "guó", "rén"]);
}

#[test]
#[ignore = "Stage 1 (Task 1.3) convert_raw_plain_fast_path returns Cow::Owned; \
            Stage 2 (Task 2.5) rewires the blob-pool lookup and restores the borrow — \
            the assertion is re-enabled there."]
fn plain_syllables_borrow_from_baked_table() {
    // Post-Task-G: the Plain style is covered by a pre-baked blob
    // (`syllables_plain`), so `pinyin_ref` for it can borrow from the
    // static dictionary instead of allocating. This reverses the
    // pre-Task-G invariant ("Plain must own (tone-stripped)") without
    // breaking any public-API contract: `PinyinSyllable::is_borrowed`
    // is documented as an opportunistic optimisation, not a guarantee.
    let ju = Judou::new();
    let out = ju.pinyin_ref("中国", PinyinStyle::Plain);
    for s in &out {
        assert!(
            matches!(s.clone().into_cow(), std::borrow::Cow::Borrowed(_)),
            "Plain should now borrow from the baked syllables_plain blob for {s}"
        );
    }
}

#[test]
fn pinyin_adapter_parity_for_every_style() {
    let ju = Judou::new();
    let input = "我们喜欢北京烤鸭";
    for style in [
        PinyinStyle::ToneMark,
        PinyinStyle::ToneNumber,
        PinyinStyle::ToneNumberInline,
        PinyinStyle::Plain,
        PinyinStyle::Initial,
        PinyinStyle::FirstLetter,
        PinyinStyle::Final,
        PinyinStyle::FinalPlain,
        PinyinStyle::FinalToneNumber,
        PinyinStyle::Bopomofo,
        PinyinStyle::BopomofoFirst,
    ] {
        let legacy: Vec<String> = ju
            .pinyin(input, style)
            .into_iter()
            .map(|c| c.into_owned())
            .collect();
        let fresh: Vec<String> = ju
            .pinyin_ref(input, style)
            .into_iter()
            .map(PinyinSyllable::into_owned)
            .collect();
        assert_eq!(legacy, fresh, "style {:?} disagrees", style);
    }
}
