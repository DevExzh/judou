//! Explicit SIMD entry point for parity tests.

use super::{PinyinConverter, PinyinOptions, PinyinStyle, backend::Backend, gather};
use std::borrow::Cow;

/// # Safety
/// The caller must verify that the CPU supports avx2.
#[target_feature(enable = "avx2")]
pub unsafe fn convert_plain_borrowed_avx2(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    gather::convert_with_backend(
        conv,
        input,
        &PinyinOptions::with_style(PinyinStyle::Plain),
        Backend::avx2().expect("avx2 support required"),
    )
}
