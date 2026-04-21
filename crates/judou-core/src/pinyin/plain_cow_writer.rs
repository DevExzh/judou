// crates/judou-core/src/pinyin/plain_cow_writer.rs

//! Centralised, audited `unsafe` writer for `Vec<Cow<'static, str>>` spare
//! capacity.
//!
//! Both the scalar direct-gather Plain path and the upcoming AVX2/AVX-512
//! Plain hot paths funnel their slot writes through this type so the
//! `ptr::write(slot, Cow::Borrowed(..))` call site is audited once. Spec
//! §11 forbids hand-rolling the `Cow` store layout (it is a non-repr(C)
//! enum), so every write goes through [`ptr::write`] with the real
//! [`Cow::Borrowed`] / [`Cow::Owned`] constructor and lets LLVM codegen
//! the discriminant.
//!
//! # Safety contract for SIMD / scalar callers
//!
//! * `idx` passed to [`PlainCowWriter::write_borrowed`] /
//!   [`PlainCowWriter::write_owned`] must be strictly less than
//!   [`PlainCowWriter::capacity`].
//! * Each slot must be written at most once before being committed
//!   (i.e. the slot must be uninitialized at the time of the write).
//! * After each batch of writes the caller must call
//!   [`PlainCowWriter::commit_up_to`] with a monotonically non-decreasing
//!   `new_len` so the drop-guard drops the correct initialized prefix on
//!   panic.

use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::ptr;

// Task 3.2 introduces this type standalone; Task 3.3 retrofits `plain_borrowed`
// to use it and Tasks 3.4/3.5 wire it into the AVX2 / AVX-512 Plain paths.
// Until then the type is unused outside its own panic-safety tests, so the
// dead-code lint must be silenced at the module level.
#[allow(dead_code)]
pub(crate) struct PlainCowWriter {
    vec: Vec<Cow<'static, str>>,
    /// Number of slots that hold an initialized Cow. The DropGuard bumps
    /// this as writes happen so a panic mid-loop drops only the prefix.
    high_water: usize,
}

#[allow(dead_code)]
impl PlainCowWriter {
    #[inline]
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self { vec: Vec::with_capacity(cap), high_water: 0 }
    }

    /// # Safety
    /// `idx` must be < `self.capacity()` and the slot must be uninitialized.
    /// The caller must bump `high_water` monotonically via `commit_up_to`
    /// after each batch of writes so the `DropGuard` drops the right prefix
    /// on panic.
    #[inline(always)]
    pub(crate) unsafe fn write_borrowed(&mut self, idx: usize, s: &'static str) {
        debug_assert!(idx < self.vec.capacity());
        let base = self.vec.as_mut_ptr() as *mut MaybeUninit<Cow<'static, str>>;
        // Spec §11: never hand-roll the Cow store. Let LLVM codegen it.
        unsafe { ptr::write(base.add(idx) as *mut Cow<'static, str>, Cow::Borrowed(s)); }
    }

    /// # Safety
    /// `idx` must be < `self.capacity()` and the slot must be uninitialized.
    #[inline(always)]
    pub(crate) unsafe fn write_owned(&mut self, idx: usize, s: String) {
        debug_assert!(idx < self.vec.capacity());
        let base = self.vec.as_mut_ptr() as *mut MaybeUninit<Cow<'static, str>>;
        unsafe { ptr::write(base.add(idx) as *mut Cow<'static, str>, Cow::Owned(s)); }
    }

    /// Mark all slots `[0, new_len)` as initialized. Must be called with
    /// monotonically increasing `new_len` after each batch.
    #[inline(always)]
    pub(crate) fn commit_up_to(&mut self, new_len: usize) {
        debug_assert!(new_len >= self.high_water);
        debug_assert!(new_len <= self.vec.capacity());
        self.high_water = new_len;
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize { self.vec.capacity() }

    /// Consume the writer, returning the `Vec` with `len = high_water`.
    #[inline]
    pub(crate) fn finish(mut self) -> Vec<Cow<'static, str>> {
        // SAFETY: high_water slots have been initialized via write_borrowed /
        // write_owned with a real Cow constructor.
        unsafe { self.vec.set_len(self.high_water); }
        let out = std::mem::take(&mut self.vec);
        self.high_water = 0;
        out
    }
}

impl Drop for PlainCowWriter {
    fn drop(&mut self) {
        // Runs only on panic (finish() empties self.vec). Drop the initialized
        // prefix by setting len and letting Vec's Drop do the rest.
        if self.high_water > 0 {
            unsafe { self.vec.set_len(self.high_water); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn dropguard_drops_prefix_on_panic() {
        let res = catch_unwind(AssertUnwindSafe(|| {
            let mut w = PlainCowWriter::with_capacity(8);
            unsafe {
                w.write_borrowed(0, "zhong");
                w.write_borrowed(1, "guo");
            }
            w.commit_up_to(2);
            panic!("mid-loop");
        }));
        assert!(res.is_err()); // no leak, no double-free
    }

    #[test]
    fn finish_produces_vec_with_correct_len() {
        let mut w = PlainCowWriter::with_capacity(4);
        unsafe {
            w.write_borrowed(0, "a");
            w.write_borrowed(1, "b");
            w.write_owned(2, String::from("c"));
        }
        w.commit_up_to(3);
        let v = w.finish();
        assert_eq!(v.len(), 3);
        assert_eq!(&*v[0], "a");
        assert_eq!(&*v[2], "c");
    }
}
