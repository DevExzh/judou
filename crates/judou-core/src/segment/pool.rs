// crates/judou-core/src/segment/pool.rs

use core::mem::ManuallyDrop;
use core::ops::{Deref, DerefMut};

use crossbeam_queue::ArrayQueue;

use crate::dict::DictData;
use crate::segment::Segmenter;

pub(crate) struct SegmenterPool {
    queue: ArrayQueue<Segmenter<'static>>,
    dict: &'static DictData,
}

impl SegmenterPool {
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

    pub(crate) fn acquire(&self) -> PooledSegmenter<'_> {
        let seg = self
            .queue
            .pop()
            .unwrap_or_else(|| Segmenter::new(self.dict));
        PooledSegmenter {
            inner: ManuallyDrop::new(seg),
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

pub(crate) struct PooledSegmenter<'a> {
    inner: ManuallyDrop<Segmenter<'static>>,
    home: &'a SegmenterPool,
}

impl<'a> Deref for PooledSegmenter<'a> {
    type Target = Segmenter<'static>;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<'a> DerefMut for PooledSegmenter<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<'a> Drop for PooledSegmenter<'a> {
    fn drop(&mut self) {
        // SAFETY: `self.inner` is a `ManuallyDrop<Segmenter<'static>>`:
        //   - Populated in `SegmenterPool::acquire` and never taken before
        //     drop, so the inner `Segmenter` is always valid here.
        //   - `ManuallyDrop::take` moves out without running the wrapped
        //     destructor; we take ownership once, inside this function,
        //     and the wrapper is never observed again because the only
        //     code path after this call ends `Drop::drop`.
        //   - The `'static` lifetime on the inner Segmenter is honoured:
        //     it holds references only to `DictData::global()`, also
        //     `'static`, so re-queueing to the pool cannot dangle.
        let seg = unsafe { ManuallyDrop::take(&mut self.inner) };
        let _ = self.home.queue.push(seg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_fast_path_reuses_segmenter() {
        let pool = SegmenterPool::new(DictData::global());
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
        let pool = SegmenterPool::new(DictData::global());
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
        assert_send_sync::<SegmenterPool>();
    }
}
