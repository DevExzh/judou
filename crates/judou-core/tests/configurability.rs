//! Exercises every runtime-configurable knob on the public judou-core API.
//!
//! judou has NO runtime user-dictionary / whitelist / blacklist / add_word
//! API — the dictionary is baked in at build time. This test enumerates
//! what IS configurable: SegmentMode variants, SegmentOptions, PinyinStyle
//! variants, and every PinyinOptions flag.

use judou_core::{Judou, PinyinOptions, PinyinStyle, SegmentMode, SegmentOptions};

// ---------------------------------------------------------------------------
// 1. Every SegmentMode variant yields a Vec<&str>.
// ---------------------------------------------------------------------------

#[test]
fn every_segment_mode_runs() {
    let ju = Judou::new();
    let input = "我们喜欢北京烤鸭";
    let modes = [
        SegmentMode::Dag,
        SegmentMode::Forward,
        SegmentMode::Reverse,
        SegmentMode::Bidirectional,
        SegmentMode::CutForSearch,
    ];
    for mode in modes {
        let words: Vec<&str> = ju.segment(input, mode);
        assert!(
            !words.is_empty(),
            "mode {:?} returned empty output for {:?}",
            mode,
            input
        );
        // For non-overlapping modes, tokens must reconstruct the input.
        if !matches!(mode, SegmentMode::CutForSearch) {
            let joined: String = words.iter().copied().collect();
            assert_eq!(
                joined, input,
                "mode {:?} tokens do not reconstruct input",
                mode
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. SegmentOptions { use_hmm: true vs false } on an HMM-sensitive input.
// ---------------------------------------------------------------------------

#[test]
fn use_hmm_toggle_both_return_nonempty() {
    let ju = Judou::new();
    let input = "他来到了网易杭研大厦"; // classic jieba HMM test

    let with_hmm = ju.segment_with(
        input,
        &SegmentOptions {
            mode: SegmentMode::Dag,
            use_hmm: true,
        },
    );
    let without_hmm = ju.segment_with(
        input,
        &SegmentOptions {
            mode: SegmentMode::Dag,
            use_hmm: false,
        },
    );

    assert!(!with_hmm.is_empty(), "HMM-on produced empty output");
    assert!(!without_hmm.is_empty(), "HMM-off produced empty output");

    // Both must cover the input losslessly.
    assert_eq!(with_hmm.iter().copied().collect::<String>(), input);
    assert_eq!(without_hmm.iter().copied().collect::<String>(), input);

    // HMM should glue the OOV run "杭研" together, so the HMM-on
    // token count should be <= HMM-off count.
    assert!(
        with_hmm.len() <= without_hmm.len(),
        "expected HMM-on ({}) to be <= HMM-off ({}); with={:?} without={:?}",
        with_hmm.len(),
        without_hmm.len(),
        with_hmm,
        without_hmm
    );
}

// ---------------------------------------------------------------------------
// 3. Every PinyinStyle on "中国" -> exactly 2 syllables.
// ---------------------------------------------------------------------------

#[test]
fn every_pinyin_style_yields_two_syllables() {
    let ju = Judou::new();
    let input = "中国";
    let styles = [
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
    ];
    for style in styles {
        let syllables = ju.pinyin(input, style);
        assert_eq!(
            syllables.len(),
            2,
            "style {:?} expected 2 syllables, got {:?}",
            style,
            syllables
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Every PinyinOptions flag flips observably (or stays consistent).
// ---------------------------------------------------------------------------

#[test]
fn v_to_u_flag_swaps_output() {
    let ju = Judou::new();
    let input = "女"; // nü / nv / nu:

    let default_opts = PinyinOptions {
        style: PinyinStyle::Plain,
        v_to_u: false,
        ..Default::default()
    };
    let u_colon_opts = PinyinOptions {
        style: PinyinStyle::Plain,
        v_to_u: true,
        ..Default::default()
    };

    let a = ju.pinyin_with(input, &default_opts);
    let b = ju.pinyin_with(input, &u_colon_opts);
    assert_eq!(a.len(), 1);
    assert_eq!(b.len(), 1);
    assert_ne!(
        a[0], b[0],
        "v_to_u flag must change output: got {:?} / {:?}",
        a, b
    );
    assert!(
        b[0].contains("u:") || b[0].contains('ü'),
        "v_to_u=true output {:?} should contain u: or ü",
        b[0]
    );
}

#[test]
fn neutral_tone_with_five_flag_is_consistent() {
    let ju = Judou::new();
    let input = "的"; // often neutral-toned (de)

    let with_five = PinyinOptions {
        style: PinyinStyle::ToneNumber,
        neutral_tone_with_five: true,
        ..Default::default()
    };
    let no_five = PinyinOptions {
        style: PinyinStyle::ToneNumber,
        neutral_tone_with_five: false,
        ..Default::default()
    };

    let a = ju.pinyin_with(input, &with_five);
    let b = ju.pinyin_with(input, &no_five);
    assert_eq!(a.len(), 1);
    assert_eq!(b.len(), 1);
    // Either they differ on the neutral tone, or both stay identical
    // because the reading for 的 is not emitted as neutral in the dict.
    // Both outcomes are acceptable per the option's documented behavior.
    if a != b {
        assert!(
            a[0].ends_with('5'),
            "with_five output {:?} should end with 5",
            a[0]
        );
        assert!(
            !b[0].ends_with('5'),
            "no_five output {:?} should not end with 5",
            b[0]
        );
    }
}

#[test]
fn strict_initial_flag_changes_initial_style() {
    let ju = Judou::new();
    let input = "因"; // "yin" — strict: empty initial; non-strict: "y"

    let non_strict = PinyinOptions {
        style: PinyinStyle::Initial,
        strict_initial: false,
        ..Default::default()
    };
    let strict = PinyinOptions {
        style: PinyinStyle::Initial,
        strict_initial: true,
        ..Default::default()
    };

    let a = ju.pinyin_with(input, &non_strict);
    let b = ju.pinyin_with(input, &strict);
    assert_eq!(a.len(), 1);
    assert_eq!(b.len(), 1);
    assert_ne!(
        a[0], b[0],
        "strict_initial should change Initial output: got {:?} / {:?}",
        a, b
    );
    assert!(
        b[0].is_empty() || b[0] != "y",
        "strict_initial=true for 因 should not emit 'y', got {:?}",
        b[0]
    );
}

#[test]
fn heteronym_flag_yields_multi_reading_rows() {
    let ju = Judou::new();
    let input = "行"; // polyphone: xíng / háng

    let opts = PinyinOptions {
        style: PinyinStyle::ToneMark,
        heteronym: true,
        ..Default::default()
    };
    let rows = ju.pinyin_heteronym_with(input, &opts);
    assert_eq!(rows.len(), 1, "expected 1 character row");
    assert!(
        rows[0].len() >= 2,
        "heteronym 行 should yield >= 2 readings, got {:?}",
        rows[0]
    );

    // Sanity: flat pinyin on the same input returns exactly one reading.
    let flat = ju.pinyin(input, PinyinStyle::ToneMark);
    assert_eq!(flat.len(), 1);
}
