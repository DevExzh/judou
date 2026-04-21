#![no_main]

use judou_core::dict::DictData;
use judou_core::pinyin::PinyinConverter;
use judou_core::pinyin::plain_borrowed_scalar::convert_plain_borrowed_scalar;
#[cfg(target_arch = "x86_64")]
use judou_core::pinyin::plain_borrowed_avx2::convert_plain_borrowed_avx2;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Coerce arbitrary bytes into a valid UTF-8 prefix; drop the
    // unparseable tail so we fuzz valid-input behaviour (spec §11 limits
    // the SIMD path to UTF-8-valid substrings).
    let s: &str = match std::str::from_utf8(data) {
        Ok(s) => s,
        Err(e) => std::str::from_utf8(&data[..e.valid_up_to()]).unwrap(),
    };

    let conv = PinyinConverter::new(DictData::global());
    let scalar = convert_plain_borrowed_scalar(&conv, s);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2") {
            // SAFETY: runtime detect immediately above confirms the
            // target_feature contract of convert_plain_borrowed_avx2.
            let avx2 = unsafe { convert_plain_borrowed_avx2(&conv, s) };
            assert_eq!(
                scalar, avx2,
                "scalar vs AVX2 parity break on input: {s:?}"
            );
        }
    }

    // Retain the scalar result so LLVM doesn't DCE the call.
    std::hint::black_box(scalar);
});
