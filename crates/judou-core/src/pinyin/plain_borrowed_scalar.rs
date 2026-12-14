//! Explicit scalar entry point for parity tests.

use super::{PinyinConverter, PinyinOptions, PinyinStyle, backend::Backend, gather};
use std::borrow::Cow;

pub fn convert_plain_borrowed_scalar(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    gather::convert_with_backend(
        conv,
        input,
        &PinyinOptions::with_style(PinyinStyle::Plain),
        Backend::SCALAR,
    )
}

pub mod __test_hooks {
    pub use crate::pinyin::plain_tables::{
        PLAIN_PTR_BY_CP, PLAIN_STRING_POOL, plain_ptr_is_sentinel, plain_ptr_len, plain_ptr_offset,
    };
}
