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
pub(crate) struct PlainCowWriter {
    vec: Vec<Cow<'static, str>>,
    /// Number of slots that hold an initialized Cow. The DropGuard bumps
    /// this as writes happen so a panic mid-loop drops only the prefix.
    high_water: usize,
}

impl PlainCowWriter {
    #[inline]
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            vec: Vec::with_capacity(cap),
            high_water: 0,
        }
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
        unsafe {
            ptr::write(base.add(idx) as *mut Cow<'static, str>, Cow::Borrowed(s));
        }
    }

    /// # Safety
    /// `idx` must be < `self.capacity()` and the slot must be uninitialized.
    #[inline]
    pub(crate) unsafe fn write_owned(&mut self, idx: usize, s: String) {
        debug_assert!(idx < self.vec.capacity());
        let base = self.vec.as_mut_ptr() as *mut MaybeUninit<Cow<'static, str>>;
        unsafe {
            ptr::write(base.add(idx) as *mut Cow<'static, str>, Cow::Owned(s));
        }
    }

    /// Mark all slots `[0, new_len)` as initialized. Must be called with
    /// monotonically increasing `new_len` after each batch.
    #[inline(always)]
    pub(crate) fn commit_up_to(&mut self, new_len: usize) {
        debug_assert!(new_len >= self.high_water);
        debug_assert!(new_len <= self.vec.capacity());
        self.high_water = new_len;
    }

    // `capacity` and `len` are not consumed by the scalar path (which
    // tracks `out_idx` locally) but will be consumed by the AVX2 / AVX-512
    // siblings (Tasks 3.4 / 3.5) where the SIMD-store base pointer needs
    // a capacity assertion and the tail cleanup needs the running length.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn capacity(&self) -> usize {
        self.vec.capacity()
    }

    /// Number of slots currently marked as initialized (monotonic via
    /// `commit_up_to`). Used by tests and Stage-3 SIMD lanes that want
    /// to know the running output length without consuming the writer.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.high_water
    }

    /// Consume the writer, returning the `Vec` with `len = high_water`.
    #[inline]
    pub(crate) fn finish(mut self) -> Vec<Cow<'static, str>> {
        // SAFETY: high_water slots have been initialized via write_borrowed /
        // write_owned with a real Cow constructor.
        unsafe {
            self.vec.set_len(self.high_water);
        }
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
            unsafe {
                self.vec.set_len(self.high_water);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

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

    /// After `finish()` the writer's internal `Vec` has been `mem::take`n
    /// and `high_water` reset to 0, so dropping the returned
    /// `PlainCowWriter` shell must not attempt to drop any `Cow`s (no
    /// double-drop, no UB). This is the post-success path counterpart to
    /// `dropguard_drops_prefix_on_panic`.
    #[test]
    fn finish_then_drop_is_noop() {
        let mut w = PlainCowWriter::with_capacity(3);
        unsafe {
            w.write_borrowed(0, "x");
            w.write_owned(1, String::from("y"));
        }
        w.commit_up_to(2);
        let v = w.finish();
        // `w` is consumed by `finish`; explicit drop of `v` here proves
        // ownership transferred cleanly and no double-free occurs when
        // both `v` and the residual `w`-shell went out of scope.
        assert_eq!(v.len(), 2);
        drop(v);
    }

    /// Stage-3 Task 3.9: drive the writer through the scalar Plain path
    /// under Miri. Covers ASCII passthrough, CJK mono (phrase-trie hit),
    /// CJK polyphone slow path (phrase-trie disambiguation), and the
    /// char-trie default lane (non-ASCII, non-CJK-Unified). Calls the
    /// scalar entry point directly — Miri cannot execute SIMD intrinsics
    /// and SIMD kernels are gated behind `#[target_feature]` elsewhere.
    #[cfg(miri)]
    #[test]
    fn miri_exercises_writer_and_scalar_plain() {
        use crate::dict::DictData;
        use crate::pinyin::PinyinConverter;
        use crate::pinyin::plain_borrowed_scalar::convert_plain_borrowed_scalar;
        let conv = PinyinConverter::new(DictData::global());
        // "カタカナ" adds non-CJK-Unified scalars that exercise the
        // char-trie default-reading branch in convert_plain_borrowed_scalar.
        let inputs = ["中国人", "长大后的重庆人", "Hello 世界 123", "カタカナ"];
        for s in inputs {
            let out = convert_plain_borrowed_scalar(&conv, s);
            assert!(!out.is_empty(), "empty output for input {s:?}");
            for cow in &out {
                // Read each slot so Miri validates the MaybeUninit write.
                let _ = cow.len();
            }
        }
    }
}
