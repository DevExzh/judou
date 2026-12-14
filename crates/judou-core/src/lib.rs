//! judou (句读) -- high-performance Chinese text processing.
//!
//! # Quick Start
//!
//! ```
//! use judou_core::{Judou, PinyinStyle, SegmentMode};
//!
//! let ju = Judou::new();
//!
//! // Eager APIs (v0.1-compatible)
//! let words = ju.segment("我们喜欢北京烤鸭", SegmentMode::Dag);
//! let pinyin = ju.pinyin("中国人", PinyinStyle::ToneMark);
//!
//! // New in v0.2: streaming + zero-alloc pinyin
//! let first_two: Vec<&str> = ju
//!     .segment_iter("我们喜欢北京烤鸭", SegmentMode::Dag)
//!     .take(2)
//!     .collect();
//!
//! // ToneMark syllables borrow from the embedded dictionary.
//! let syls = ju.pinyin_ref("中国人", PinyinStyle::ToneMark);
//! assert_eq!(syls[0].as_str(), "zhōng");
//! ```

pub mod convert;
pub mod dict;
pub mod pinyin;
pub mod pipeline;
pub mod segment;
pub mod simd;
pub mod trie;

pub use convert::{
    ConvertDirection,
    chain::{ConvertChain, ConvertStep},
};
pub use pinyin::{PinyinOptions, PinyinStyle, PinyinSyllable};
pub use pipeline::{PipelineBuilder, PipelineResult};
pub use segment::{SegmentMode, SegmentOptions, Token};

use std::borrow::Cow;

use convert::Converter;
use dict::DictData;
use pinyin::pool::PinyinConverterPool;
use segment::pool::SegmenterPool;

/// Top-level handle for all judou operations.
///
/// `Judou` is cheaply constructible and holds only `&'static` references
/// to the embedded dictionary data plus a lock-free pool of `Segmenter`
/// instances to avoid per-call HMM allocation (~640 KB). It is `Send + Sync`
/// and can be shared freely across threads.
pub struct Judou {
    dict: &'static DictData,
    /// Lock-free pool of cached segmenters; scales segmentation
    /// near-linearly up to pool capacity.
    pool: SegmenterPool,
    /// Lock-free pool of cached pinyin converters; amortises the
    /// per-call `PinyinConverter::new(dict)` cost (scratch buffers,
    /// syllable-ref slice, plain-fn dispatch) across invocations of
    /// the pinyin APIs and the fused pipeline.
    pinyin_pool: PinyinConverterPool,
    /// Cap on the threads one call may use (`0` = all available cores).
    max_threads: usize,
}

// Judou is auto Send+Sync: &'static DictData is Sync, and SegmenterPool
// is Send+Sync (crossbeam ArrayQueue is Send+Sync when T: Send).
// We static-assert this rather than using `unsafe impl`.
const _: () = {
    fn _assert_send_sync<T: Send + Sync>() {}
    fn _check() {
        _assert_send_sync::<Judou>();
    }
};

impl Judou {
    /// Creates a new `Judou` instance.
    pub fn new() -> Self {
        let dict = DictData::global();
        Self {
            dict,
            pool: SegmenterPool::new(dict),
            pinyin_pool: PinyinConverterPool::new(dict),
            max_threads: 0,
        }
    }

    /// Cap the number of threads a single call ([`Self::segment`],
    /// [`Self::pipeline`]) may use on large inputs. `1` disables
    /// intra-call parallelism; `0` (the default) uses every available
    /// core. Values above the number of available cores are clamped to
    /// it. Output is identical for every setting.
    ///
    /// The process-wide default can be capped with the `JUDOU_MAX_THREADS`
    /// environment variable (read once, on first use). Worker threads are
    /// created lazily, on the first parallel call, and then stay parked for
    /// the life of the process; they are shared by all `Judou` instances,
    /// one call at a time (a call that finds them busy runs serially). A
    /// forked child never uses them. A dynamic library containing judou
    /// must not be unloaded once they exist; use `1` if it must be.
    ///
    /// Memory: each `Judou` caches up to `clamp(available threads, 2, 256)`
    /// idle segmenters (about 0.25 MiB each), created on demand as calls
    /// and worker threads use them. A parallel DAG call also keeps its
    /// working buffers (about 20 bytes per input byte of CJK text) for
    /// reuse by the next call, process-wide, while they total at most
    /// 32 MiB, i.e. after inputs up to roughly 1.5 MiB; larger inputs
    /// free them.
    #[must_use]
    pub fn with_max_threads(mut self, max_threads: usize) -> Self {
        self.max_threads = max_threads;
        self
    }

    /// Segment `input` into words and return string slices.
    ///
    /// For inputs above a size threshold (currently 32 KiB) and for
    /// any of the core modes ([`SegmentMode::Dag`], [`SegmentMode::Forward`],
    /// [`SegmentMode::Reverse`], [`SegmentMode::Bidirectional`]), this
    /// splits the input at positions no dictionary word crosses and
    /// segments the chunks in parallel on a shared worker pool (see
    /// [`Self::with_max_threads`]), producing byte-exact equivalent
    /// output to the serial path.
    pub fn segment<'a>(&self, input: &'a str, mode: SegmentMode) -> Vec<&'a str> {
        let params = segment::parallel::ParallelParams::for_threads(self.max_threads);
        if let Some(words) =
            segment::parallel::segment_parallel_strs(&self.pool, input, mode, params)
        {
            return words;
        }
        let mut seg = self.pool.acquire();
        seg.segment_str(input, mode)
    }

    /// Segment `input` honouring the given [`SegmentOptions`], returning
    /// string slices into the original input.
    pub fn segment_with<'a>(&self, input: &'a str, opts: &SegmentOptions) -> Vec<&'a str> {
        let mut seg = self.pool.acquire();
        seg.segment_str_with(input, opts)
    }

    /// Segment `input` and return [`Token`]s with byte offsets into the
    /// original input.
    pub fn tokenize<'a>(&self, input: &'a str, mode: SegmentMode) -> Vec<Token<'a>> {
        let opts = SegmentOptions {
            mode,
            use_hmm: true,
        };
        self.tokenize_with(input, &opts)
    }

    /// Segment `input` honouring [`SegmentOptions`] and return [`Token`]s
    /// with byte offsets into the original input.
    pub fn tokenize_with<'a>(&self, input: &'a str, opts: &SegmentOptions) -> Vec<Token<'a>> {
        let mut seg = self.pool.acquire();
        seg.segment_with(input, opts)
            .iter()
            .map(|r| Token {
                text: std::borrow::Cow::Borrowed(&input[r.start..r.end]),
                start: r.start,
                end: r.end,
            })
            .collect()
    }

    /// Segment `input` lazily, returning a streaming iterator of string
    /// slices. The iterator holds a pooled segmenter guard which is
    /// returned to the pool when the iterator is dropped. Supports
    /// early termination via `.take(n)`.
    pub fn segment_iter<'a>(
        &'a self,
        input: &'a str,
        mode: SegmentMode,
    ) -> crate::segment::iter::SegmentIter<'a> {
        let mut guard = self.pool.acquire();
        let opts = SegmentOptions {
            mode,
            ..Default::default()
        };
        guard.segment_with(input, &opts);
        let ranges = guard.take_ranges();
        crate::segment::iter::SegmentIter::new(guard, input, ranges)
    }

    /// Like [`Self::segment_iter`] but honours a full [`SegmentOptions`].
    pub fn segment_iter_with<'a>(
        &'a self,
        input: &'a str,
        opts: &SegmentOptions,
    ) -> crate::segment::iter::SegmentIter<'a> {
        let mut guard = self.pool.acquire();
        guard.segment_with(input, opts);
        let ranges = guard.take_ranges();
        crate::segment::iter::SegmentIter::new(guard, input, ranges)
    }

    /// Tokenize `input` lazily, returning a streaming iterator of
    /// [`Token`]s with byte offsets. The iterator holds a pooled
    /// segmenter guard which is returned to the pool when the iterator
    /// is dropped. Supports early termination via `.take(n)`.
    pub fn tokenize_iter<'a>(
        &'a self,
        input: &'a str,
        mode: SegmentMode,
    ) -> crate::segment::iter::TokenIter<'a> {
        let mut guard = self.pool.acquire();
        let opts = SegmentOptions {
            mode,
            ..Default::default()
        };
        guard.segment_with(input, &opts);
        let ranges = guard.take_ranges();
        crate::segment::iter::TokenIter::new(guard, input, ranges)
    }

    /// Like [`Self::tokenize_iter`] but honours a full [`SegmentOptions`].
    pub fn tokenize_iter_with<'a>(
        &'a self,
        input: &'a str,
        opts: &SegmentOptions,
    ) -> crate::segment::iter::TokenIter<'a> {
        let mut guard = self.pool.acquire();
        guard.segment_with(input, opts);
        let ranges = guard.take_ranges();
        crate::segment::iter::TokenIter::new(guard, input, ranges)
    }

    /// Convert Traditional Chinese text to Simplified Chinese.
    pub fn to_simplified(&self, input: &str) -> String {
        Converter::new(self.dict, ConvertDirection::ToSimplified).convert(input)
    }

    /// Convert Simplified Chinese text to Traditional Chinese.
    pub fn to_traditional(&self, input: &str) -> String {
        Converter::new(self.dict, ConvertDirection::ToTraditional).convert(input)
    }

    /// Convert Chinese text to pinyin with the given style.
    ///
    /// Returns `Vec<Cow<'static, str>>`: CJK syllables borrow from the
    /// embedded dictionary blob (zero per-syllable allocation on the
    /// hot path); non-CJK passthrough characters are `Cow::Owned`.
    pub fn pinyin(&self, input: &str, style: PinyinStyle) -> Vec<Cow<'static, str>> {
        self.pinyin_ref(input, style)
            .into_iter()
            .map(PinyinSyllable::into_cow)
            .collect()
    }

    /// Convert Chinese text to pinyin using the given [`PinyinOptions`].
    ///
    /// Same return-type note as [`Self::pinyin`].
    pub fn pinyin_with(&self, input: &str, opts: &PinyinOptions) -> Vec<Cow<'static, str>> {
        self.pinyin_ref_with(input, opts)
            .into_iter()
            .map(PinyinSyllable::into_cow)
            .collect()
    }

    /// Convert Chinese text to pinyin, returning all possible readings
    /// for polyphonic characters. The `style` argument selects the
    /// output format for every reading; use [`Self::pinyin_heteronym_with`]
    /// when you need extra [`PinyinOptions`] flags (e.g. `v_to_u`).
    ///
    /// Breaking change in v0.3.0: this method previously took only
    /// `&self, input` and always emitted ToneMark readings. Pass
    /// [`PinyinStyle::ToneMark`] for the old behaviour. The return
    /// type also flipped from `Vec<Vec<String>>` to nested `Cow`.
    pub fn pinyin_heteronym(&self, input: &str, style: PinyinStyle) -> Vec<Vec<Cow<'static, str>>> {
        self.pinyin_heteronym_with(
            input,
            &PinyinOptions {
                style,
                heteronym: true,
                ..Default::default()
            },
        )
    }

    /// Heteronym mode honouring [`PinyinOptions`] (notably `opts.style`).
    pub fn pinyin_heteronym_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<Vec<Cow<'static, str>>> {
        self.pinyin_heteronym_ref_with(input, opts)
            .into_iter()
            .map(|row| row.into_iter().map(PinyinSyllable::into_cow).collect())
            .collect()
    }

    /// Convert Chinese text to pinyin, borrowing syllable strings from
    /// the embedded dictionary for `ToneMark` style (zero allocation
    /// per syllable in the common case).
    pub fn pinyin_ref(&self, input: &str, style: PinyinStyle) -> Vec<PinyinSyllable<'static>> {
        self.pinyin_pool.acquire().convert_ref(input, style)
    }

    /// Convert Chinese text to pinyin honouring [`PinyinOptions`],
    /// borrowing from the embedded dictionary when possible.
    pub fn pinyin_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<PinyinSyllable<'static>> {
        self.pinyin_pool.acquire().convert_ref_with(input, opts)
    }

    /// Heteronym mode returning borrowed syllables where possible.
    pub fn pinyin_heteronym_ref(&self, input: &str) -> Vec<Vec<PinyinSyllable<'static>>> {
        self.pinyin_pool.acquire().convert_heteronym_ref(input)
    }

    /// Heteronym mode honouring [`PinyinOptions`], borrowing syllables
    /// from the embedded dictionary when possible.
    pub fn pinyin_heteronym_ref_with(
        &self,
        input: &str,
        opts: &PinyinOptions,
    ) -> Vec<Vec<PinyinSyllable<'static>>> {
        self.pinyin_pool
            .acquire()
            .convert_heteronym_ref_with(input, opts)
    }

    /// Start building a fused pipeline.
    pub fn pipeline<'a>(&'a self, input: &'a str) -> PipelineBuilder<'a> {
        PipelineBuilder::new(self.dict, input)
            .with_pool(&self.pool)
            .with_pinyin_pool(&self.pinyin_pool)
            .with_max_threads(self.max_threads)
    }

    /// Build a fresh [`ConvertChain`] of conversion steps over the loaded
    /// dictionary. Callers push [`ConvertStep::for_direction`] values and
    /// then call `.convert(input)`.
    pub fn convert_chain(&self) -> ConvertChain<'_> {
        ConvertChain::new()
    }

    /// Build a single-step [`ConvertStep`] for the given direction over the
    /// loaded dictionary. Use this with [`Self::convert_chain`] to compose
    /// multi-step conversions.
    pub fn convert_step(&self, direction: ConvertDirection) -> ConvertStep<'_> {
        ConvertStep::for_direction(self.dict, direction)
    }
}

/// Test-only access to the parallel segmentation driver with an explicit
/// chunk layout (enabled by the `test-hooks` feature). Not a stable API.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod __parallel_test_hooks {
    use crate::SegmentMode;
    use crate::segment::parallel::{ParallelParams, segment_parallel};
    use crate::segment::pool::SegmenterPool;

    /// Segment `input` in parallel on up to `threads` threads with chunks
    /// of at least `min_chunk_bytes` (`chunks_per_thread` per thread), or
    /// `None` if the driver declines (see `segment_parallel`).
    pub fn segment_parallel_with(
        input: &str,
        mode: SegmentMode,
        threads: usize,
        min_chunk_bytes: usize,
        chunks_per_thread: usize,
    ) -> Option<Vec<core::ops::Range<usize>>> {
        let pool = SegmenterPool::new(crate::dict::DictData::global());
        let params = ParallelParams {
            threads,
            min_input_bytes: 0,
            min_chunk_bytes,
            chunks_per_thread,
        };
        segment_parallel(&pool, input, mode, params)
    }
}

impl Default for Judou {
    fn default() -> Self {
        Self::new()
    }
}
