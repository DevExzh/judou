// crates/judou-core/src/segment/parallel.rs
//
// Parallel segmentation for large inputs.
//
// Strategy: split the input at positions where the serial segmenter is
// guaranteed to place a token boundary, segment each chunk on a
// persistent worker pool, then write every chunk's tokens (with offsets
// made absolute) straight into the final output buffer.
//
// # When is a split position safe?
//
// Call a char boundary `p` *forced* when no dictionary word crosses it:
// for every char start `i < p`, every trie match starting at `i` ends at
// or before `p`. Words are at most `MAX_WORD_BYTES` long, so only the
// starts in `p - MAX_WORD_BYTES < i < p` need checking.
//
// * Forward max-match: from any position before `p` the longest match
//   ends at or before `p`, so the token walk cannot jump over `p`; it
//   lands on `p` and continues exactly as a fresh walk starting at `p`.
//   The matches it sees before `p` are the same whether or not the input
//   is truncated at `p`.
// * Reverse max-match: a candidate span crossing `p` would have to be a
//   dictionary word crossing `p`, and the single-char fallback never
//   crosses a char boundary, so the right-to-left walk lands on `p` too.
// * Bidirectional: both walks are split-invariant, and the single-char
//   counts are summed over chunks before the global forward/reverse
//   decision (forward wins ties, as in `bidirectional_max_match`).
// * DAG: every DAG edge is a trie match or a single-char fallback, so
//   every path through the DAG visits `p`, and the best path is the best
//   path of `[.., p)` followed by the best path of `[p, ..)`. The HMM pass
//   then merges runs of single-CJK-char tokens; such a run crosses `p`
//   only if the raw (pre-HMM) tokens on both sides of `p` are single CJK
//   chars. That can only happen if the chars on both sides of `p` are
//   CJK, and in that case we check it explicitly: the raw tokens next to
//   `p` are those of the raw segmentation of the window between the
//   neighbouring forced points `q' < p < q`, because every path visits
//   `q'`, `p` and `q` too.
//
// Floating-point caveat (DAG only): `dp_route` accumulates log
// probabilities right to left, so a chunk computes `w + 0.0` where the
// whole-input run computes `w + route[p]`. In exact arithmetic the
// argmax decisions are identical; in `f64` an exact tie between two
// paths could in principle round differently. This caveat applies
// equally to the original punctuation-only splitting. The equivalence
// tests (and the campaign golden file) found no difference on any input.

use core::mem::MaybeUninit;
use core::num::NonZeroUsize;
use core::ops::Range;
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::dict::DictData;
use crate::segment::mmseg::{forward_max_match, reverse_max_match};
use crate::segment::pool::SegmenterPool;
use crate::segment::{SegmentMode, SegmentOptions};
use crate::trie::DATrie;

/// Minimum input size at which we consider going parallel.
///
/// Below this a single pooled segmenter is always faster: waking the
/// worker pool and stitching costs tens of microseconds.
pub(crate) const PARALLEL_THRESHOLD_BYTES: usize = 32 * 1024;

/// Minimum chunk size. The number of chunks is
/// `min(threads * CHUNKS_PER_THREAD, input_len / MIN_CHUNK_BYTES)`, so
/// small inputs use few workers and big inputs use every core.
const MIN_CHUNK_BYTES: usize = 8 * 1024;

/// Chunks per worker thread. Workers claim chunks dynamically, so a
/// worker that is descheduled (a busy machine) or gets a slow chunk
/// delays the job by one small chunk rather than by 1/threads of it.
const CHUNKS_PER_THREAD: usize = 4;

/// Longest key, in bytes, in the segmentation dictionary
/// (`data/segment/dict.txt`). A test re-checks this against the file.
const MAX_WORD_BYTES: usize = 48;

/// How far past each target offset we look for a safe split before
/// giving up on that split (the chunk just becomes bigger).
const SPLIT_SEARCH_BYTES: usize = 4 * 1024;

/// How far before each target offset the forced-point scan starts, so
/// that the forced point preceding a candidate is usually known (needed
/// by the DAG HMM check). Must be at least `MAX_WORD_BYTES`.
const SPLIT_BACKSCAN_BYTES: usize = 2 * MAX_WORD_BYTES;

/// Outputs smaller than this are stitched on the calling thread; larger
/// ones are copied into the final buffer by the workers in parallel.
const PARALLEL_FILL_MIN_ITEMS: usize = 32 * 1024;

// ---------------------------------------------------------------------------
// Parallelism degree
// ---------------------------------------------------------------------------

/// Number of hardware threads available to this process, computed once.
///
/// `std::thread::available_parallelism` walks cgroup files on Linux
/// (about 15 syscalls), so it must not run per call. Platforms that
/// cannot report it (e.g. `wasm32-unknown-unknown`, which also cannot
/// spawn threads) get 1, which disables intra-call parallelism.
pub(crate) fn available_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, NonZeroUsize::get))
}

/// Resolve a user thread cap (`0` = automatic) into a thread count:
/// at least 1 and at most the available hardware threads.
pub(crate) fn resolve_threads(max_threads: usize) -> usize {
    let available = available_threads();
    if max_threads == 0 {
        available
    } else {
        max_threads.min(available)
    }
}

// ---------------------------------------------------------------------------
// Persistent worker pool
// ---------------------------------------------------------------------------

/// A process-wide pool of parked worker threads.
///
/// Spawning a thread costs about 15-20 µs on Linux and thread creation
/// serialises in the kernel, so spawning 32 scoped threads per call costs
/// about 0.5 ms, as much as segmenting 1 MiB on 32 cores. Pool threads are
/// created lazily, on the first call that needs them, and then park on a
/// condition variable between jobs.
pub(crate) mod workers {
    use std::any::Any;
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};

    /// A job body: called once for each task index.
    pub(crate) type Task<'a> = dyn Fn(usize) + Sync + 'a;

    type Panic = Box<dyn Any + Send + 'static>;

    struct State {
        /// Bumped for every published job.
        generation: u64,
        /// The current job; `Some` only while `run` is executing it.
        job: Option<&'static Task<'static>>,
        n_tasks: usize,
        /// How many more workers may join the current job.
        wanted: usize,
        /// Workers that joined the current job and have not left it.
        active: usize,
        /// Worker threads spawned so far.
        spawned: usize,
        /// First panic raised by a task run on a worker.
        panic: Option<Panic>,
    }

    struct Pool {
        state: Mutex<State>,
        /// Signalled when a job is published.
        work: Condvar,
        /// Signalled when the last active worker leaves a job.
        done: Condvar,
        /// Next unclaimed task index of the current job.
        next: AtomicUsize,
        /// Held by the thread that owns the pool for one job.
        busy: Mutex<()>,
    }

    impl Pool {
        fn lock(&self) -> MutexGuard<'_, State> {
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        POOL.get_or_init(|| Pool {
            state: Mutex::new(State {
                generation: 0,
                job: None,
                n_tasks: 0,
                wanted: 0,
                active: 0,
                spawned: 0,
                panic: None,
            }),
            work: Condvar::new(),
            done: Condvar::new(),
            next: AtomicUsize::new(0),
            busy: Mutex::new(()),
        })
    }

    /// Claim and run tasks from `next` until none are left. Panics are
    /// caught so that the caller can always finish its bookkeeping; the
    /// first one is returned.
    fn claim_loop(next: &AtomicUsize, n_tasks: usize, task: &Task<'_>) -> Option<Panic> {
        let mut first_panic = None;
        loop {
            // Relaxed is enough: the atomic RMW hands out each index once,
            // and the task results are published through a mutex.
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n_tasks {
                return first_panic;
            }
            if let Err(p) = panic::catch_unwind(AssertUnwindSafe(|| task(i))) {
                first_panic.get_or_insert(p);
            }
        }
    }

    fn worker_main(pool: &'static Pool, mut seen: u64) {
        loop {
            let (job, n_tasks) = {
                let mut st = pool.lock();
                loop {
                    if st.generation != seen {
                        seen = st.generation;
                        if st.wanted > 0
                            && let Some(job) = st.job
                        {
                            st.wanted -= 1;
                            st.active += 1;
                            break (job, st.n_tasks);
                        }
                    }
                    st = pool.work.wait(st).unwrap_or_else(PoisonError::into_inner);
                }
            };
            let task_panic = claim_loop(&pool.next, n_tasks, job);
            let mut st = pool.lock();
            if let Some(p) = task_panic {
                st.panic.get_or_insert(p);
            }
            st.active -= 1;
            if st.active == 0 {
                pool.done.notify_one();
            }
        }
    }

    /// Spawn worker threads until `want` exist (or spawning fails).
    fn ensure_spawned(pool: &'static Pool, st: &mut State, want: usize) {
        while st.spawned < want {
            let seen = st.generation;
            let spawned = std::thread::Builder::new()
                .name("judou-worker".into())
                .spawn(move || worker_main(pool, seen));
            if spawned.is_err() {
                break;
            }
            st.spawned += 1;
        }
    }

    /// Run `task(i)` for every `i in 0..n_tasks` on the calling thread
    /// plus up to `helpers` pool threads, and return once every call has
    /// returned. A panic in any task is re-raised here after all tasks
    /// have finished.
    ///
    /// The pool runs one job at a time. If another thread owns it (a
    /// concurrent caller, or a nested call from inside a task), the job
    /// runs on freshly spawned scoped threads instead.
    pub(crate) fn run(n_tasks: usize, helpers: usize, task: &Task<'_>) {
        let helpers = helpers.min(n_tasks.saturating_sub(1));
        if helpers == 0 {
            (0..n_tasks).for_each(task);
            return;
        }
        let pool = pool();
        let _busy = match pool.busy.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return run_scoped(n_tasks, helpers, task),
        };

        // SAFETY: only the lifetime is changed (same fat-pointer layout).
        // The `'static` reference is stored in `State::job`, and workers
        // only copy it out while holding the state lock, at which point
        // they also increment `active`. Below, before returning, `run`
        // waits (under the same lock) until `active == 0` and then clears
        // `job`, so no worker can call or hold `job` once `run` returns.
        // Nothing between publishing and clearing can unwind: task panics
        // are caught by `claim_loop`, and lock poisoning is ignored.
        let job: &'static Task<'static> =
            unsafe { core::mem::transmute::<&Task<'_>, &'static Task<'static>>(task) };
        {
            let mut st = pool.lock();
            ensure_spawned(pool, &mut st, helpers);
            let helpers = helpers.min(st.spawned);
            st.generation = st.generation.wrapping_add(1);
            st.job = Some(job);
            st.n_tasks = n_tasks;
            st.wanted = helpers;
            pool.next.store(0, Ordering::Relaxed);
            for _ in 0..helpers {
                pool.work.notify_one();
            }
        }

        let own_panic = claim_loop(&pool.next, n_tasks, task);

        let mut st = pool.lock();
        while st.active > 0 {
            st = pool.done.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        st.job = None;
        st.wanted = 0;
        let worker_panic = st.panic.take();
        drop(st);
        if let Some(p) = own_panic.or(worker_panic) {
            panic::resume_unwind(p);
        }
    }

    /// Fallback for `run` when the pool is owned by another job.
    fn run_scoped(n_tasks: usize, helpers: usize, task: &Task<'_>) {
        let next = AtomicUsize::new(0);
        let mut first_panic = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(helpers);
            for _ in 0..helpers {
                let spawned = std::thread::Builder::new()
                    .spawn_scoped(s, || claim_loop(&next, n_tasks, task));
                match spawned {
                    Ok(h) => handles.push(h),
                    Err(_) => break,
                }
            }
            first_panic = claim_loop(&next, n_tasks, task);
            for h in handles {
                // `claim_loop` catches task panics, so `join` only fails
                // if the thread itself died; keep the first panic.
                let p = match h.join() {
                    Ok(p) => p,
                    Err(p) => Some(p),
                };
                if first_panic.is_none() {
                    first_panic = p;
                }
            }
        });
        if let Some(p) = first_panic {
            panic::resume_unwind(p);
        }
    }
}

// ---------------------------------------------------------------------------
// Split-point search
// ---------------------------------------------------------------------------

#[inline]
fn utf8_char_len(lead: u8) -> usize {
    if lead < 0xC0 {
        // ASCII, or a continuation byte (never a char start in valid
        // UTF-8; treated as 1 defensively).
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else {
        4
    }
}

/// Byte-pattern test from `segment::is_single_unknown_cjk`: does
/// `bytes[start..start + len]`, one UTF-8 char, count as a single
/// unknown CJK char for the HMM pass? Must stay identical to it.
#[inline]
fn is_cjk_pattern(bytes: &[u8], start: usize, len: usize) -> bool {
    let lead = bytes[start];
    match len {
        3 => (0xE4..=0xE9).contains(&lead) || (lead == 0xE3 && bytes[start + 1] >= 0x90),
        4 => lead == 0xF0 && bytes[start + 1] >= 0xA0,
        _ => false,
    }
}

/// Start of the char that ends right before char boundary `p > 0`.
#[inline]
fn prev_char_start(bytes: &[u8], p: usize) -> usize {
    let mut i = p - 1;
    while i > 0 && (bytes[i] & 0xC0) == 0x80 {
        i -= 1;
    }
    i
}

/// Byte length of the longest dictionary word starting at `bytes[i..]`,
/// as seen by both trie entry points the segmenters use
/// (`common_prefix_iter` for the DAG, `longest_prefix_match` for
/// max-match). Taking the max of both keeps the forced-point test valid
/// whichever one a mode uses.
#[inline]
fn longest_word_at(trie: &DATrie<'_>, tail: &[u8]) -> usize {
    let lpm = trie.longest_prefix_match(tail).map_or(0, |(len, _)| len);
    let cpi = trie
        .common_prefix_iter(tail)
        .last()
        .map_or(0, |(end, _)| end);
    lpm.max(cpi)
}

/// Finds split points that are safe for one segmentation mode.
struct SplitFinder<'a, 'p> {
    input: &'a str,
    trie: &'a DATrie<'static>,
    /// DAG with HMM: CJK|CJK splits need the raw-token check.
    hmm_check: bool,
    pool: &'p SegmenterPool,
    seg: Option<crate::segment::pool::PooledSegmenter<'p>>,
}

impl<'a, 'p> SplitFinder<'a, 'p> {
    fn new(input: &'a str, mode: SegmentMode, pool: &'p SegmenterPool) -> Self {
        Self {
            input,
            trie: DictData::global().seg_trie(),
            hmm_check: mode == SegmentMode::Dag,
            pool,
            seg: None,
        }
    }

    /// Does a split at forced point `p` need the raw HMM check, i.e. are
    /// the chars on both sides of `p` CJK by the HMM byte test?
    fn needs_raw_check(&self, p: usize) -> bool {
        if !self.hmm_check {
            return false;
        }
        let bytes = self.input.as_bytes();
        let before = prev_char_start(bytes, p);
        let after_len = utf8_char_len(bytes[p]);
        is_cjk_pattern(bytes, before, p - before)
            && p + after_len <= bytes.len()
            && is_cjk_pattern(bytes, p, after_len)
    }

    /// For forced points `qp < p < q`: true unless the raw (pre-HMM) DAG
    /// tokens on both sides of `p` are single CJK chars, which would let
    /// the HMM pass merge across `p`.
    fn raw_check_ok(&mut self, qp: usize, p: usize, q: usize) -> bool {
        let pool = self.pool;
        let seg = self.seg.get_or_insert_with(|| pool.acquire());
        let opts = SegmentOptions {
            mode: SegmentMode::Dag,
            use_hmm: false,
        };
        let bytes = self.input.as_bytes();
        let left_single = seg
            .segment_with(&self.input[qp..p], &opts)
            .last()
            .is_some_and(|r| is_cjk_pattern(bytes, qp + r.start, r.end - r.start));
        if !left_single {
            return true;
        }
        let right_single = seg
            .segment_with(&self.input[p..q], &opts)
            .first()
            .is_some_and(|r| is_cjk_pattern(bytes, p + r.start, r.end - r.start));
        !right_single
    }

    /// Find a safe split `p` with `lo <= p < hi` (`0 < lo`, `hi <= len`),
    /// preferring the smallest. Returns `None` if there is none.
    fn find(&mut self, lo: usize, hi: usize) -> Option<usize> {
        let bytes = self.input.as_bytes();
        let len = bytes.len();
        debug_assert!(lo > 0 && hi <= len);

        // Start early enough that (a) words starting before `scan_start`
        // cannot reach `lo` and (b) we usually see a forced point before
        // `lo` for the HMM check.
        let mut pos = lo.saturating_sub(SPLIT_BACKSCAN_BYTES);
        while !self.input.is_char_boundary(pos) {
            pos += 1;
        }
        // A word starting before `pos` ends before `trusted_from`.
        let trusted_from = if pos == 0 { 0 } else { pos + MAX_WORD_BYTES };
        // Pending candidate awaiting the next forced point: (q', p).
        let mut pending: Option<(usize, usize)> = None;
        let mut prev_forced: Option<usize> = None;
        // Max end of any word starting in [scan start, pos).
        let mut reach = 0usize;

        // The scan may run past `hi` only to resolve a pending candidate.
        while pos <= len {
            if pos >= trusted_from && reach <= pos {
                // `pos` is a forced point (`len` always is).
                if let Some((qp, p)) = pending.take()
                    && self.raw_check_ok(qp, p, pos)
                {
                    return Some(p);
                }
                if pos >= hi {
                    return None;
                }
                if pos >= lo && pos > 0 {
                    if !self.needs_raw_check(pos) {
                        return Some(pos);
                    }
                    if let Some(qp) = prev_forced {
                        pending = Some((qp, pos));
                    }
                }
                prev_forced = Some(pos);
            } else if pos >= hi && (pending.is_none() || pos >= hi + SPLIT_SEARCH_BYTES) {
                // Out of range, or the forced point needed to validate the
                // pending candidate is too far away.
                return None;
            }
            if pos == len {
                break;
            }
            reach = reach.max(pos + longest_word_at(self.trie, &bytes[pos..]));
            pos += utf8_char_len(bytes[pos]);
        }
        None
    }
}

/// Split `input` into at most `n_chunks` chunks at safe split points.
/// Returns `[0, s1, ..., len]`.
fn find_split_points(
    input: &str,
    n_chunks: usize,
    mode: SegmentMode,
    pool: &SegmenterPool,
) -> Vec<usize> {
    let len = input.len();
    let mut splits = Vec::with_capacity(n_chunks + 1);
    splits.push(0);
    if n_chunks > 1 {
        let mut finder = SplitFinder::new(input, mode, pool);
        let target = len / n_chunks;
        let mut last = 0;
        for k in 1..n_chunks {
            let lo = (k * target).max(last + 1);
            let hi = (lo + SPLIT_SEARCH_BYTES).min(len);
            if lo >= hi {
                break;
            }
            if let Some(p) = finder.find(lo, hi) {
                splits.push(p);
                last = p;
            }
        }
    }
    splits.push(len);
    splits
}

// ---------------------------------------------------------------------------
// Parallel drivers
// ---------------------------------------------------------------------------

/// Per-chunk result, with ranges relative to the chunk start.
#[derive(Default)]
struct ChunkOut {
    /// DAG / Forward / Reverse ranges, or Bidirectional forward ranges.
    primary: Vec<Range<usize>>,
    /// Bidirectional reverse ranges.
    reverse: Vec<Range<usize>>,
    /// Bidirectional single-char counts (forward, reverse).
    singles: (usize, usize),
}

/// Count the segments that span exactly one UTF-8 character
/// (same logic as the private `mmseg::count_single_char_words`).
#[inline]
fn count_single_char_words(input: &[u8], segments: &[Range<usize>]) -> usize {
    segments
        .iter()
        .filter(|r| r.end - r.start == utf8_char_len(input[r.start]))
        .count()
}

/// Range-count estimate used to pre-size max-match outputs.
#[inline]
fn estimate_chunk_ranges(chunk_bytes: usize) -> usize {
    chunk_bytes / 2 + 4
}

fn segment_chunk(pool: &SegmenterPool, chunk: &str, mode: SegmentMode) -> ChunkOut {
    let trie = DictData::global().seg_trie();
    let bytes = chunk.as_bytes();
    match mode {
        SegmentMode::Dag => {
            let mut seg = pool.acquire();
            seg.segment(chunk, SegmentMode::Dag);
            ChunkOut {
                primary: seg.take_ranges(),
                ..ChunkOut::default()
            }
        },
        SegmentMode::Forward => {
            let mut primary = Vec::with_capacity(estimate_chunk_ranges(bytes.len()));
            forward_max_match(bytes, trie, &mut primary);
            ChunkOut {
                primary,
                ..ChunkOut::default()
            }
        },
        SegmentMode::Reverse => {
            let mut primary = Vec::with_capacity(estimate_chunk_ranges(bytes.len()));
            reverse_max_match(bytes, trie, &mut primary);
            ChunkOut {
                primary,
                ..ChunkOut::default()
            }
        },
        SegmentMode::Bidirectional => {
            let mut primary = Vec::with_capacity(estimate_chunk_ranges(bytes.len()));
            forward_max_match(bytes, trie, &mut primary);
            let mut reverse = Vec::with_capacity(estimate_chunk_ranges(bytes.len()));
            reverse_max_match(bytes, trie, &mut reverse);
            let singles = (
                count_single_char_words(bytes, &primary),
                count_single_char_words(bytes, &reverse),
            );
            ChunkOut {
                primary,
                reverse,
                singles,
            }
        },
        SegmentMode::Full | SegmentMode::CutForSearch => {
            unreachable!("only the four core modes are segmented in parallel")
        },
    }
}

/// Tuning knobs, exposed so tests can force many chunk layouts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ParallelParams {
    /// Upper bound on worker threads (>= 1), including the caller.
    pub threads: usize,
    /// Inputs shorter than this are not split.
    pub min_input_bytes: usize,
    /// Minimum chunk size.
    pub min_chunk_bytes: usize,
    /// Target number of chunks per thread.
    pub chunks_per_thread: usize,
}

impl ParallelParams {
    /// Production parameters for a thread cap (`0` = automatic).
    pub(crate) fn for_threads(max_threads: usize) -> Self {
        Self {
            threads: resolve_threads(max_threads),
            min_input_bytes: PARALLEL_THRESHOLD_BYTES,
            min_chunk_bytes: MIN_CHUNK_BYTES,
            chunks_per_thread: CHUNKS_PER_THREAD,
        }
    }
}

/// Segment `input` in parallel and map every token's absolute byte range
/// through `map`. Returns `None` when the serial path should be used:
/// the mode is not one of the four core modes, the input is small, only
/// one thread is allowed, or no safe split point exists.
///
/// The output is identical to the serial segmenter's.
pub(crate) fn segment_parallel_map<T, F>(
    pool: &SegmenterPool,
    input: &str,
    mode: SegmentMode,
    params: ParallelParams,
    map: F,
) -> Option<Vec<T>>
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
{
    // Full (cut_all) and CutForSearch emit overlapping ranges and are
    // not split.
    match mode {
        SegmentMode::Dag
        | SegmentMode::Forward
        | SegmentMode::Reverse
        | SegmentMode::Bidirectional => {},
        SegmentMode::Full | SegmentMode::CutForSearch => return None,
    }
    if input.len() < params.min_input_bytes || params.threads < 2 {
        return None;
    }
    let mut threads = params.threads;
    if mode == SegmentMode::Dag {
        // Each running DAG chunk holds a pooled `Segmenter`; going past
        // the pool capacity would allocate fresh ones on every call.
        threads = threads.min(pool.capacity());
    }
    let n_chunks = (input.len() / params.min_chunk_bytes.max(1))
        .min(threads.saturating_mul(params.chunks_per_thread.max(1)));
    if n_chunks < 2 {
        return None;
    }

    let splits = find_split_points(input, n_chunks, mode, pool);
    let n_chunks = splits.len() - 1;
    if n_chunks < 2 {
        return None;
    }
    let helpers = (threads - 1).min(n_chunks - 1);

    // Phase 1: segment every chunk.
    let outs: Vec<OnceLock<ChunkOut>> = (0..n_chunks).map(|_| OnceLock::new()).collect();
    workers::run(n_chunks, helpers, &|i| {
        let out = segment_chunk(pool, &input[splits[i]..splits[i + 1]], mode);
        let _ = outs[i].set(out);
    });
    let outs: Vec<ChunkOut> = outs
        .into_iter()
        .map(|o| o.into_inner().expect("every chunk task ran"))
        .collect();

    // Bidirectional: global decision over the summed single-char counts
    // (reverse wins only if strictly fewer; forward wins ties).
    let pick_reverse = mode == SegmentMode::Bidirectional && {
        let fwd: usize = outs.iter().map(|o| o.singles.0).sum();
        let rev: usize = outs.iter().map(|o| o.singles.1).sum();
        rev < fwd
    };
    let ranges_of = |i: usize| -> &[Range<usize>] {
        if pick_reverse {
            &outs[i].reverse
        } else {
            &outs[i].primary
        }
    };

    // Phase 2: write every chunk straight into the final buffer.
    let total: usize = (0..n_chunks).map(|i| ranges_of(i).len()).sum();
    let mut out: Vec<T> = Vec::with_capacity(total);
    if total < PARALLEL_FILL_MIN_ITEMS {
        for (i, &off) in splits[..n_chunks].iter().enumerate() {
            out.extend(ranges_of(i).iter().map(|r| map(r.start + off, r.end + off)));
        }
        return Some(out);
    }

    {
        let mut rest: &mut [MaybeUninit<T>] = &mut out.spare_capacity_mut()[..total];
        let mut slots: Vec<Mutex<&mut [MaybeUninit<T>]>> = Vec::with_capacity(n_chunks);
        for i in 0..n_chunks {
            let (head, tail) = rest.split_at_mut(ranges_of(i).len());
            slots.push(Mutex::new(head));
            rest = tail;
        }
        workers::run(n_chunks, helpers, &|i| {
            let off = splits[i];
            let mut slot = slots[i].lock().unwrap_or_else(PoisonError::into_inner);
            for (dst, r) in slot.iter_mut().zip(ranges_of(i)) {
                dst.write(map(r.start + off, r.end + off));
            }
        });
    }
    // SAFETY: `out` has capacity >= `total`. The first `total` slots were
    // split into consecutive, disjoint sub-slices, one per chunk, whose
    // lengths are exactly the chunk range counts, and each chunk task
    // wrote every element of its sub-slice (`zip` over two slices of
    // equal length). `workers::run` returns only after every task has
    // finished (it re-raises a task panic instead of returning, in which
    // case `set_len` is never reached and `out` is dropped with len 0).
    unsafe { out.set_len(total) };
    Some(out)
}

/// Segment `input` in parallel, returning absolute byte ranges.
/// See [`segment_parallel_map`].
pub(crate) fn segment_parallel(
    pool: &SegmenterPool,
    input: &str,
    mode: SegmentMode,
    params: ParallelParams,
) -> Option<Vec<Range<usize>>> {
    segment_parallel_map(pool, input, mode, params, |s, e| s..e)
}

/// Segment `input` in parallel, returning string slices.
/// See [`segment_parallel_map`].
pub(crate) fn segment_parallel_strs<'a>(
    pool: &SegmenterPool,
    input: &'a str,
    mode: SegmentMode,
    params: ParallelParams,
) -> Option<Vec<&'a str>> {
    segment_parallel_map(pool, input, mode, params, |s, e| &input[s..e])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Judou;
    use crate::segment::Segmenter;

    const MODES: [SegmentMode; 4] = [
        SegmentMode::Dag,
        SegmentMode::Forward,
        SegmentMode::Reverse,
        SegmentMode::Bidirectional,
    ];

    /// Deterministic xorshift64 generator.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn dict_words() -> Vec<(String, u64)> {
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/segment/dict.txt"
        ))
        .expect("data/segment/dict.txt");
        text.lines()
            .filter_map(|l| {
                let mut it = l.split_whitespace();
                let w = it.next()?;
                let f = it.next().and_then(|f| f.parse().ok()).unwrap_or(1);
                Some((w.to_owned(), f))
            })
            .collect()
    }

    /// Non-periodic text: dictionary words sampled by frequency, with
    /// optional punctuation/newlines, sprinkled with rare characters
    /// (HMM runs), ASCII dictionary words and other edge cases.
    fn sampled_text(seed: u64, target: usize, punct: bool) -> String {
        let words = dict_words();
        let mut cum = Vec::with_capacity(words.len());
        let mut total = 0u64;
        for (_, f) in &words {
            total += f;
            cum.push(total);
        }
        let mut rng = Rng(seed);
        let extras = [
            "C++",
            "T恤",
            "AT&T",
            "卡拉OK",
            "abc ",
            "123",
            "\r\n",
            "😀",
            "\u{3400}",
            "\u{20000}",
            "〇",
            "一不",
            "看一看",
            "不不",
            "\0",
            "é",
            "ｱ",
            " ",
        ];
        let puncts = ["，", "。", "；", "！", "？", "、", ".", "\n", "!"];
        let mut s = String::with_capacity(target + 64);
        while s.len() < target {
            match rng.below(40) {
                0 => s.push_str(extras[rng.below(extras.len())]),
                1..=3 => {
                    // A run of random CJK characters: mostly OOV singles.
                    for _ in 0..rng.below(12) + 1 {
                        let cp = 0x4E00 + rng.below(0x9FA5 - 0x4E00) as u32;
                        s.push(char::from_u32(cp).unwrap());
                    }
                },
                4 if punct => s.push_str(puncts[rng.below(puncts.len())]),
                _ => {
                    let r = rng.next() % total;
                    let i = cum.partition_point(|&c| c <= r);
                    s.push_str(&words[i].0);
                },
            }
        }
        s
    }

    fn serial(input: &str, mode: SegmentMode) -> Vec<Range<usize>> {
        Segmenter::new(DictData::global())
            .segment(input, mode)
            .to_vec()
    }

    fn params(threads: usize, min_chunk_bytes: usize, chunks_per_thread: usize) -> ParallelParams {
        ParallelParams {
            threads,
            min_input_bytes: 0,
            min_chunk_bytes,
            chunks_per_thread,
        }
    }

    /// Compare against serial for one input over a grid of layouts.
    fn check_equivalence(name: &str, input: &str, grid: &[(usize, usize, usize)]) {
        let pool = SegmenterPool::new(DictData::global());
        for mode in MODES {
            let expected = serial(input, mode);
            for &(threads, min_chunk, cpt) in grid {
                let got = segment_parallel(&pool, input, mode, params(threads, min_chunk, cpt));
                if let Some(got) = got {
                    assert!(
                        got == expected,
                        "{name}: {mode:?} threads={threads} min_chunk={min_chunk} cpt={cpt} \
                         differs from serial (first diff at token {:?})",
                        got.iter().zip(&expected).position(|(a, b)| a != b)
                    );
                }
            }
        }
    }

    const GRID: [(usize, usize, usize); 7] = [
        (2, 16 * 1024, 1),
        (3, 4096, 1),
        (4, 1024, 4),
        (7, 257, 2),
        (8, 64, 4),
        (16, 100, 8),
        (64, 32, 64),
    ];

    #[test]
    fn equivalence_punctuated_text() {
        check_equivalence("punct", &sampled_text(1, 160 * 1024, true), &GRID);
    }

    #[test]
    fn equivalence_unpunctuated_text() {
        // No break characters at all: every split is a CJK|CJK split.
        check_equivalence("nopunct", &sampled_text(2, 160 * 1024, false), &GRID);
    }

    #[test]
    fn equivalence_periodic_and_ascii() {
        let rep = "我们喜欢北京烤鸭和上海小笼包也喜欢广州早茶".repeat(2000);
        check_equivalence("rep", &rep, &GRID);
        let ascii = "The quick brown fox jumps over the lazy dog. C++ AT&T ".repeat(1500);
        check_equivalence("ascii", &ascii, &GRID);
        let mixed = "Hello世界test测试foo你好bar数据baz中文".repeat(2000);
        check_equivalence("mixed", &mixed, &GRID);
    }

    #[test]
    fn equivalence_oov_heavy() {
        // Random CJK characters only: long single-char runs that the HMM
        // pass merges, so most CJK|CJK candidates must be rejected.
        let mut rng = Rng(7);
        let s: String = (0..40_000)
            .map(|_| char::from_u32(0x4E00 + rng.below(0x9FA5 - 0x4E00) as u32).unwrap())
            .collect();
        check_equivalence("oov", &s, &GRID);
    }

    #[test]
    fn equivalence_many_seeds_small() {
        for seed in 10..30 {
            let punct = seed % 2 == 0;
            let s = sampled_text(seed, 8 * 1024 + (seed as usize) * 997, punct);
            check_equivalence("seeds", &s, &[(3, 64, 4), (8, 200, 2), (32, 16, 16)]);
        }
    }

    #[test]
    fn judou_segment_is_identical_for_every_thread_cap() {
        let input = sampled_text(3, 300 * 1024, true);
        let serial_words = Judou::new()
            .with_max_threads(1)
            .segment(&input, SegmentMode::Dag);
        for threads in [0, 2, 3, 5, 8, 33] {
            let ju = Judou::new().with_max_threads(threads);
            for mode in MODES {
                let got = ju.segment(&input, mode);
                let expected: Vec<&str> = serial(&input, mode)
                    .into_iter()
                    .map(|r| &input[r])
                    .collect();
                assert_eq!(got, expected, "{mode:?} threads={threads}");
            }
            assert_eq!(ju.segment(&input, SegmentMode::Dag), serial_words);
        }
    }

    #[test]
    fn parallel_path_engages() {
        let input = sampled_text(4, 200 * 1024, false);
        let pool = SegmenterPool::new(DictData::global());
        for mode in MODES {
            assert!(
                segment_parallel(&pool, &input, mode, params(4, 16 * 1024, 1)).is_some(),
                "{mode:?} should split unpunctuated text"
            );
        }
    }

    #[test]
    fn small_inputs_and_other_modes_stay_serial() {
        let pool = SegmenterPool::new(DictData::global());
        let small = sampled_text(5, 1024, true);
        let big = sampled_text(6, 200 * 1024, true);
        let prod = ParallelParams::for_threads(8);
        for mode in MODES {
            assert!(segment_parallel(&pool, &small, mode, prod).is_none());
            assert!(segment_parallel(&pool, &big, mode, params(1, 1024, 4)).is_none());
        }
        assert!(segment_parallel(&pool, &big, SegmentMode::Full, prod).is_none());
        assert!(segment_parallel(&pool, &big, SegmentMode::CutForSearch, prod).is_none());
    }

    #[test]
    fn max_word_bytes_covers_dictionary() {
        let longest = dict_words().iter().map(|(w, _)| w.len()).max().unwrap();
        assert!(
            longest <= MAX_WORD_BYTES,
            "dictionary word of {longest} bytes exceeds MAX_WORD_BYTES"
        );
    }

    #[test]
    fn split_points_are_valid_and_forced() {
        let input = sampled_text(8, 100 * 1024, false);
        let pool = SegmenterPool::new(DictData::global());
        let trie = DictData::global().seg_trie();
        let bytes = input.as_bytes();
        for mode in MODES {
            let splits = find_split_points(&input, 64, mode, &pool);
            assert_eq!(splits.first(), Some(&0));
            assert_eq!(splits.last(), Some(&input.len()));
            assert!(
                splits.len() > 32,
                "{mode:?}: too few splits ({})",
                splits.len()
            );
            for w in splits.windows(2) {
                assert!(w[0] < w[1]);
            }
            for &p in &splits[1..splits.len() - 1] {
                assert!(input.is_char_boundary(p));
                // No dictionary word crosses p (brute force).
                for i in
                    (p.saturating_sub(MAX_WORD_BYTES) + 1..p).filter(|&i| input.is_char_boundary(i))
                {
                    assert!(
                        longest_word_at(trie, &bytes[i..]) <= p - i,
                        "word crosses {p}"
                    );
                }
            }
        }
    }

    #[test]
    fn no_split_inside_long_hmm_run() {
        // A single run of OOV characters admits no DAG split at all
        // except where the raw tokens are not both singles.
        let mut rng = Rng(9);
        let s: String = (0..2_000)
            .map(|_| char::from_u32(0x4E00 + rng.below(0x9FA5 - 0x4E00) as u32).unwrap())
            .collect();
        let pool = SegmenterPool::new(DictData::global());
        let got = segment_parallel(&pool, &s, SegmentMode::Dag, params(8, 64, 4));
        if let Some(got) = got {
            assert_eq!(got, serial(&s, SegmentMode::Dag));
        }
    }

    #[test]
    fn worker_pool_runs_every_task_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for n in [1, 2, 5, 64, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            workers::run(n, 7, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn worker_pool_propagates_panics_and_recovers() {
        let r = std::panic::catch_unwind(|| {
            workers::run(16, 4, &|i| {
                if i == 11 {
                    panic!("task 11");
                }
            });
        });
        assert!(r.is_err());
        // The pool is still usable afterwards.
        let input = sampled_text(11, 100 * 1024, true);
        let pool = SegmenterPool::new(DictData::global());
        let got = segment_parallel(&pool, &input, SegmentMode::Forward, params(4, 1024, 2));
        assert_eq!(got.unwrap(), serial(&input, SegmentMode::Forward));
    }

    #[test]
    fn concurrent_callers_get_correct_results() {
        // Several threads segment at once: one owns the pool, the others
        // take the scoped-thread fallback.
        let input = sampled_text(12, 120 * 1024, true);
        let expected = serial(&input, SegmentMode::Dag);
        let pool = SegmenterPool::new(DictData::global());
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..3 {
                        let got =
                            segment_parallel(&pool, &input, SegmentMode::Dag, params(4, 2048, 2));
                        assert_eq!(got.as_ref(), Some(&expected));
                    }
                });
            }
        });
    }
}
