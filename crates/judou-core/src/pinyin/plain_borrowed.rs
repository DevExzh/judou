//! Runtime-dispatched borrowed Plain fast path. Entry points live in
//! `plain_borrowed_{scalar,avx2,avx512}.rs`; this module wires the
//! dispatcher.

use crate::pinyin::PinyinConverter;
use std::borrow::Cow;

/// Signature of every Plain variant.
pub(crate) type PlainFn = fn(&PinyinConverter<'_>, &str) -> Vec<Cow<'static, str>>;

/// Detect-once selector. Called exactly once from `PinyinConverter::new`.
pub(crate) fn select_plain_fn() -> PlainFn {
    #[cfg(all(target_arch = "x86_64", feature = "plain-avx512"))]
    {
        if is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512f")
        {
            // SAFETY: all required CPU features (avx512vl+bw+f+bmi2) are
            // detected at runtime. The trampoline's caller obligation is
            // discharged here; BMI2 is mandated by x86-64-v3 baseline so
            // we don't need a separate runtime detect for it (same
            // convention as the AVX2 branch).
            return |conv, input| unsafe {
                super::plain_borrowed_avx512::convert_plain_borrowed_avx512(conv, input)
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2") {
            // SAFETY: avx2+bmi2 detected at runtime, discharging the
            // trampoline's caller obligation.
            return |conv, input| unsafe {
                super::plain_borrowed_avx2::convert_plain_borrowed_avx2(conv, input)
            };
        }
    }
    super::plain_borrowed_scalar::convert_plain_borrowed_scalar
}

/// Convenience re-export preserving the Stage 2 public-within-crate name.
#[inline]
#[allow(dead_code)]
pub(crate) fn convert_plain_borrowed(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    (conv.plain_fn)(conv, input)
}
