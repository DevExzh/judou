//! Property test: `Judou::pinyin` (owned) and `Judou::pinyin_ref` (borrowed)
//! must produce byte-identical textual output for every style on arbitrary
//! input. Task 24 already guards zero-alloc on `convert_ref_with`; this test
//! guards semantic parity.

use judou_core::{Judou, PinyinStyle};
use proptest::prelude::*;

proptest! {
    // 64 cases keeps CI under a few seconds in release mode while still
    // sampling ~1.5 MiB of arbitrary Unicode across 6 styles
    // (64 cases * up to 4096 chars * 6 styles). The plan floor is 64;
    // do not lower.
    #![proptest_config(ProptestConfig {
        cases: 64,
        .. ProptestConfig::default()
    })]

    #[test]
    fn convert_ref_equals_convert(input in ".{0,4096}") {
        let ju = Judou::new();
        for &style in &[
            PinyinStyle::Plain,
            PinyinStyle::ToneMark,
            PinyinStyle::ToneNumber,
            PinyinStyle::Initial,
            PinyinStyle::Final,
            PinyinStyle::Bopomofo,
        ] {
            let owned = ju.pinyin(&input, style).join("");
            let borrowed: String = ju
                .pinyin_ref(&input, style)
                .iter()
                .map(|s| s.as_str().to_owned())
                .collect::<Vec<_>>()
                .join("");
            prop_assert_eq!(owned, borrowed);
        }
    }
}
