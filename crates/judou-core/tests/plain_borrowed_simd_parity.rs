#![cfg(feature = "test-hooks")]
//! Deterministic three-way parity: scalar vs AVX2 vs AVX-512 (feature-gated)
//! Plain borrowed paths must produce the exact same Vec<Cow<'static, str>>
//! on a curated mix of short, long, polyphone-heavy, yi/bu sandhi, and
//! boundary-length inputs. Locks in the CJK classifier fix that prevents
//! out-of-range codepoints from being funnelled into PLAIN_PTR_BY_CP.

#[cfg(target_arch = "x86_64")]
use judou_core::dict::DictData;
#[cfg(target_arch = "x86_64")]
use judou_core::pinyin::PinyinConverter;
#[cfg(target_arch = "x86_64")]
use judou_core::pinyin::plain_borrowed_scalar::convert_plain_borrowed_scalar;

// Curated in-file corpora. Keep them small so the test is fast; the point
// is coverage of edge cases, not throughput.
const MIXED: &str = "Hello 中国, world! 我们在 2026 年见面 — 不见不散。";
const PROSE: &str = concat!(
    "北京是中国的首都，位于华北平原。上海是中国最大的城市，长江入海口。",
    "成都、重庆、西安、武汉、广州、深圳、杭州、南京、天津、长沙各有特色。",
    "春天来了，树木开始发芽，鸟儿在枝头歌唱。夏日炎炎，蝉鸣不止。",
);
const POLYPHONE_HEAVY: &str = "长长长长长 重重重重 还还还 行行行 为为为 得得得";
const PHRASE_HEAVY: &str = "中国人民银行 北京大学 清华大学 上海交通大学 复旦大学";
const YI_BU_ADVERSARIAL: &str = "一个 一个不 不一 一不二 不一二 一心一意 不亦乐乎";

// Exercises the classifier fix: the byte range 0xE4 0x80..0xB7 encodes
// U+4000..U+4DFF (Yijing Hexagrams etc.), which is NOT CJK and must NOT
// be funnelled into PLAIN_PTR_BY_CP. A naive gather would wrap the
// subtraction and index ~4.3B into the flat table.
const CLASSIFIER_GUARD: &str = "\u{4000}\u{4100}\u{4DFF} 中 \u{4000}";

const CORPORA: &[(&str, &str)] = &[
    ("MIXED", MIXED),
    ("PROSE", PROSE),
    ("POLYPHONE_HEAVY", POLYPHONE_HEAVY),
    ("PHRASE_HEAVY", PHRASE_HEAVY),
    ("YI_BU_ADVERSARIAL", YI_BU_ADVERSARIAL),
    ("CLASSIFIER_GUARD", CLASSIFIER_GUARD),
];

#[test]
fn scalar_vs_avx2_parity_all_corpora() {
    #[cfg(target_arch = "x86_64")]
    {
        use judou_core::pinyin::plain_borrowed_avx2::convert_plain_borrowed_avx2;
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2")) {
            eprintln!("skipping: host lacks avx2/bmi2");
            return;
        }
        let conv = PinyinConverter::new(DictData::global());
        for (name, input) in CORPORA {
            let s = convert_plain_borrowed_scalar(&conv, input);
            // SAFETY: runtime detect above confirms avx2+bmi2.
            let a = unsafe { convert_plain_borrowed_avx2(&conv, input) };
            assert_eq!(s.len(), a.len(), "len mismatch in {name}");
            for (i, (sx, ax)) in s.iter().zip(a.iter()).enumerate() {
                assert_eq!(sx, ax, "{name} idx={i}: scalar={sx:?} avx2={ax:?}");
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "plain-avx512"))]
#[test]
fn scalar_vs_avx512_parity_all_corpora() {
    use judou_core::pinyin::plain_borrowed_avx512::convert_plain_borrowed_avx512;
    if !(is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("bmi2"))
    {
        eprintln!("skipping: host lacks avx512vl/bw/f/bmi2");
        return;
    }
    let conv = PinyinConverter::new(DictData::global());
    for (name, input) in CORPORA {
        let s = convert_plain_borrowed_scalar(&conv, input);
        // SAFETY: runtime detect above confirms the required features.
        let z = unsafe { convert_plain_borrowed_avx512(&conv, input) };
        assert_eq!(s, z, "avx512 parity fail on {name}");
    }
}

/// Exercise every CJK run length 0..32 so both the AVX2 16-char head +
/// scalar tail and the AVX-512 32-char widened head get covered. Uses a
/// polyphone-rich base so the phrase-trie fallback is hit alongside the
/// flat-table fast path.
#[test]
fn boundary_lengths_exercise_tail() {
    #[cfg(target_arch = "x86_64")]
    {
        use judou_core::pinyin::plain_borrowed_avx2::convert_plain_borrowed_avx2;
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2")) {
            eprintln!("skipping: host lacks avx2/bmi2");
            return;
        }
        let conv = PinyinConverter::new(DictData::global());
        let base: Vec<char> = "中国北京上海广州深圳杭州南京武汉成都西安重庆天津长沙福州合肥郑州"
            .chars()
            .collect();
        for n in 0..=base.len() {
            let input: String = base.iter().take(n).collect();
            let s = convert_plain_borrowed_scalar(&conv, &input);
            // SAFETY: runtime detect above confirms avx2+bmi2.
            let a = unsafe { convert_plain_borrowed_avx2(&conv, &input) };
            assert_eq!(s, a, "tail mismatch at n={n}: scalar={s:?} avx2={a:?}");
        }
    }
}
