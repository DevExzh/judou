//! SIMD scanner layer — runtime dispatch and platform implementations.

pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;

#[cfg(target_arch = "x86_64")]
pub(crate) mod sse42;

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512bw;

pub(crate) mod neon;

pub(crate) mod wasm_simd;
