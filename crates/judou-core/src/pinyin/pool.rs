// crates/judou-core/src/pinyin/pool.rs

//! Lock-free pool of [`PinyinConverter`] instances.
//!
//! Mirrors [`crate::segment::pool::SegmenterPool`]: a crossbeam
//! `ArrayQueue` is used to recycle converters across pipeline / pinyin
//! invocations so the per-call `PinyinConverter::new(dict)` cost
//! (syllable-ref slice setup, scratch `RefCell`, plain-fn dispatch) is
//! amortised. On `PooledPinyinConverter::drop` the instance is returned
//! to the pool; when the pool is full the instance is dropped normally.
//!
//! The internal `Scratch` (codepoints / indices / sandhi / decode
//! buffers) lives on the pooled `PinyinConverter` itself, so pooling a
//! converter also pools those buffers for free. This subsumes the
//! "pool pre_scan buffers" sub-idea from Approach E without adding a
//! separate scratch struct.

use core::mem::ManuallyDrop;
use core::ops::{Deref, DerefMut};

use crossbeam_queue::ArrayQueue;

use crate::dict::DictData;
use crate::pinyin::PinyinConverter;

pub(crate) struct PinyinConverterPool {
    queue: ArrayQueue<PinyinConverter<'static>>,
    dict: &'static DictData,
}

impl PinyinConverterPool {
    pub(crate) fn new(dict: &'static DictData) -> Self {
        let cap = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 32);
        Self {
            queue: ArrayQueue::new(cap),
            dict,
        }
    }

    pub(crate) fn acquire(&self) -> PooledPinyinConverter<'_> {
        let conv = self
            .queue
            .pop()
            .unwrap_or_else(|| PinyinConverter::new(self.dict));
        PooledPinyinConverter {
            inner: ManuallyDrop::new(conv),
            home: self,
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.queue.len()
    }
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.queue.capacity()
    }
}

pub(crate) struct PooledPinyinConverter<'a> {
    inner: ManuallyDrop<PinyinConverter<'static>>,
    home: &'a PinyinConverterPool,
}

impl<'a> Deref for PooledPinyinConverter<'a> {
    type Target = PinyinConverter<'static>;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<'a> DerefMut for PooledPinyinConverter<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<'a> Drop for PooledPinyinConverter<'a> {
    fn drop(&mut self) {
        // SAFETY: `self.inner` is a `ManuallyDrop<PinyinConverter<'static>>`:
        //   - Populated in `PinyinConverterPool::acquire` and never taken
        //     before drop, so the inner converter is always valid here.
        //   - `ManuallyDrop::take` moves out without running the wrapped
        //     destructor; we take ownership exactly once, inside this
        //     function, and the wrapper is never observed afterwards
        //     because the only code path after this call ends
        //     `Drop::drop`.
        //   - The `'static` lifetime on the inner `PinyinConverter` is
        //     honoured: it borrows only from `DictData::global()`, also
        //     `'static`, so re-queueing to the pool cannot dangle.
        let conv = unsafe { ManuallyDrop::take(&mut self.inner) };
        let _ = self.home.queue.push(conv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_fast_path_reuses_converter() {
        let pool = PinyinConverterPool::new(DictData::global());
        let cap = pool.capacity();
        assert!(cap >= 2);
        assert_eq!(pool.len(), 0);
        {
            let _g = pool.acquire();
            assert_eq!(pool.len(), 0);
        }
        assert_eq!(pool.len(), 1);
        {
            let _g = pool.acquire();
            assert_eq!(pool.len(), 0);
        }
        assert_eq!(pool.len(), 1);
    }

    #[test]
    fn pool_overflow_allocates_and_drops() {
        let pool = PinyinConverterPool::new(DictData::global());
        let cap = pool.capacity();
        let mut guards = Vec::new();
        for _ in 0..(cap + 2) {
            guards.push(pool.acquire());
        }
        assert_eq!(pool.len(), 0);
        drop(guards);
        assert_eq!(pool.len(), cap);
    }

    #[test]
    fn pool_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PinyinConverterPool>();
    }

    #[test]
    fn pooled_converter_functions_correctly() {
        use crate::pinyin::PinyinStyle;
        let pool = PinyinConverterPool::new(DictData::global());
        {
            let guard = pool.acquire();
            let out = guard.convert("中国人", PinyinStyle::ToneMark);
            assert_eq!(out.len(), 3);
        }
        // Reuse the same instance from pool
        {
            let guard = pool.acquire();
            let out = guard.convert("你好", PinyinStyle::ToneMark);
            assert_eq!(out.len(), 2);
        }
    }
}
