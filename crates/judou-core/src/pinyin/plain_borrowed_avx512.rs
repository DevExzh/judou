//! Explicit SIMD entry point for parity tests.

use super::{PinyinConverter, PinyinOptions, PinyinStyle, backend::Backend, gather};
use std::borrow::Cow;

/// # Safety
/// The caller must verify that the CPU supports avx512bw,avx512f.
#[target_feature(enable = "avx512bw,avx512f")]
pub unsafe fn convert_plain_borrowed_avx512(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    gather::convert_with_backend(
        conv,
        input,
        &PinyinOptions::with_style(PinyinStyle::Plain),
        Backend::avx512().expect("avx512 support required"),
    )
}
