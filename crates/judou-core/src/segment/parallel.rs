// crates/judou-core/src/segment/parallel.rs
//
// Parallel segmentation for large inputs. The output is bit-for-bit the
// serial `Segmenter`'s, for every thread count and chunk layout.
//
// # DAG mode: exact parallel pipeline
//
// The serial DAG route (`dag::best_route`) is a right-to-left DP whose
// `f64` sums depend on everything to their right, so segmenting chunks
// independently is *not* exact: a chunk computes `w1 + w2` where the
// whole-input DP computes `w1 + (w2 + R)`, and exact ties (common with
// reduplicated words such as 宝宝宝宝宝) can then resolve differently.
// We therefore split only the expensive part:
//
// 1. Gather (parallel, chunks cut at any char boundary): for every
//    character, the trie matches starting there, as compact SoA
//    (u8 char delta, cached f64 edge weight) pairs, in trie order. Matches
//    read past the chunk end, so the edge lists are exactly those
//    `best_route` sees.
// 2. Sweep (serial, overlapped with 1): one task runs the add-and-compare
//    DP over the whole input, right to left, with exactly `best_route`'s
//    operations and order, so the route is bit-identical. Chunks are
//    gathered last-first, and the sweep consumes each one as soon as it
//    is ready, so only the sweep's own cost is serial.
// 3. Index (parallel): global char starts, `next` by char index and the
//    longest edge per char. Part boundaries are then found near each
//    chunk start: the route must visit a *forced* char (no edge crosses
//    it), and from there we step along the route past any run of
//    single-CJK words (an HMM run must not be split).
// 4. Emit (parallel): route words plus the HMM pass for each part,
//    mirroring `Segmenter::segment_dag`.
//
// The buffers are kept across calls (up to 32 MiB) to avoid page faults.
//
// Speedup is capped by the serial sweep (Amdahl): it costs about 1.5-2 ms
// per MiB of input, so beyond 8-16 threads more cores barely help. On
// 1 MiB of real text with 16-32 threads DAG mode reaches about 250 MB/s
// (about 40 MB/s single-threaded), which is 1.4-2x the previous inexact
// chunk-local version on real text.
//
// # Max-match modes: split at forced points
//
// Call a char boundary `p` *forced* when no dictionary word crosses it:
// for every char start `i < p`, every trie match starting at `i` ends at
// or before `p` (only `p - SEG_MAX_KEY_BYTES < i < p` can matter).
// * Forward: the longest match from any position before `p` ends at or
//   before `p`, so the walk lands on `p` and continues as a fresh walk
//   from `p`, seeing the same matches as on the truncated input.
// * Reverse: a candidate span crossing `p` would be a dictionary word
//   crossing `p`, and the single-char fallback never crosses a char
//   boundary, so the right-to-left walk lands on `p` too.
// * Bidirectional: both walks are split-invariant, and the single-char
//   counts are summed over chunks before the global forward/reverse
//   decision (forward wins ties). All integer arithmetic: exact.

use core::mem::MaybeUninit;
use core::num::NonZeroUsize;
use core::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::dict::SEG_MAX_KEY_BYTES;
use crate::segment::dag::{EdgeWeights, is_char_boundary_byte};
use crate::segment::hmm::{FastHmm, viterbi_str};
use crate::segment::mmseg::{forward_max_match, reverse_max_match_with};
use crate::segment::pool::SegmenterPool;
use crate::segment::{SegmentMode, is_single_unknown_cjk};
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

/// How far past each target offset we look for a forced point before
/// giving up on that split (the chunk just becomes bigger).
const SPLIT_SEARCH_BYTES: usize = 4 * 1024;

/// Outputs smaller than this are stitched on the calling thread; larger
/// ones are copied into the final buffer by the workers in parallel.
const PARALLEL_FILL_MIN_ITEMS: usize = 32 * 1024;

// ---------------------------------------------------------------------------
// Parallelism degree
// ---------------------------------------------------------------------------

/// Number of threads one call may use by default, computed once.
///
/// This is `std::thread::available_parallelism()` (which walks cgroup
/// files on Linux, about 15 syscalls, so it must not run per call),
/// capped by the `JUDOU_MAX_THREADS` environment variable if that is set
/// to a positive integer when this is first called. Platforms that cannot
/// report it (e.g. `wasm32-unknown-unknown`, which cannot spawn threads
/// either) get 1, which disables intra-call parallelism.
///
/// It is also the upper bound for explicit `with_max_threads` values (see
/// [`resolve_threads`]) and sizes each `Judou`'s segmenter pool.
pub(crate) fn available_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let hw = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let env_cap = std::env::var("JUDOU_MAX_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1);
        env_cap.map_or(hw, |n| n.min(hw))
    })
}

/// Resolve a user thread cap (`0` = automatic) into a thread count:
/// at least 1 and at most [`available_threads`].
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
///
/// Process-level behaviour:
/// * Up to `available_threads() - 1` threads named `judou-worker` stay
///   parked (no CPU use) for the rest of the process once created. A
///   thread cap of 1 (`Judou::with_max_threads(1)`, `JUDOU_MAX_THREADS=1`,
///   `judou_new_with_threads(1)` over FFI) never creates them.
/// * One job runs at a time. A call that finds the pool busy (another
///   thread's job, or a nested call from inside a task) runs serially
///   instead of spawning threads, so concurrent callers never
///   oversubscribe the machine.
/// * `fork()`: the child has no worker threads. The pool records the pid
///   it was created in and is never used from another process, so a
///   child (even one forked while a worker held a pool lock) simply runs
///   serially.
/// * The worker threads execute this library's code, so a dynamic library
///   containing judou must not be unloaded (`dlclose`) after the pool has
///   been created. Callers that need to unload it should cap threads at 1.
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
        /// The current job; `Some` only while `Team::run` is executing it.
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
        /// Process the pool was created in (see the fork note above).
        pid: u32,
        state: Mutex<State>,
        /// Signalled when a job is published.
        work: Condvar,
        /// Signalled when the last active worker leaves a job.
        done: Condvar,
        /// Next unclaimed task index of the current job.
        next: AtomicUsize,
        /// Held by the `Team` that owns the pool.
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
            pid: std::process::id(),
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
    /// caught so that bookkeeping always completes; the first one is
    /// returned.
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

    /// Ends the current job when dropped: waits until every worker that
    /// joined it has left, then unpublishes it. Runs on unwind too.
    struct JobGuard {
        pool: &'static Pool,
    }

    impl Drop for JobGuard {
        fn drop(&mut self) {
            let mut st = self.pool.lock();
            while st.active > 0 {
                st = self
                    .pool
                    .done
                    .wait(st)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            st.job = None;
            st.wanted = 0;
        }
    }

    /// Exclusive use of the worker pool for the lifetime of the value.
    pub(crate) struct Team {
        pool: &'static Pool,
        _busy: MutexGuard<'static, ()>,
    }

    impl Team {
        /// Take the pool, or `None` if another job owns it or we are in a
        /// forked child; callers then run serially.
        pub(crate) fn acquire() -> Option<Team> {
            let pool = pool();
            if pool.pid != std::process::id() {
                return None;
            }
            let busy = match pool.busy.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => {
                    #[cfg(test)]
                    if WAIT_FOR_POOL.get() {
                        return Some(Team {
                            pool,
                            _busy: pool.busy.lock().unwrap_or_else(PoisonError::into_inner),
                        });
                    }
                    return None;
                },
            };
            Some(Team { pool, _busy: busy })
        }

        /// Run `task(i)` for every `i in 0..n_tasks` on the calling thread
        /// plus up to `helpers` pool threads, and return once every call
        /// has returned. A panic in any task is re-raised here after all
        /// tasks have finished.
        pub(crate) fn run(&self, n_tasks: usize, helpers: usize, task: &Task<'_>) {
            let helpers = helpers.min(n_tasks.saturating_sub(1));
            if helpers == 0 {
                (0..n_tasks).for_each(task);
                return;
            }
            let pool = self.pool;

            // SAFETY: only the lifetime is changed (same fat-pointer
            // layout). The `'static` reference is stored in `State::job`,
            // and workers only copy it out while holding the state lock,
            // at which point they also increment `active`; they stop using
            // it before decrementing `active` under the lock. `guard`
            // below is created right after publishing, and its `Drop`
            // (which runs on return *and* on unwind) waits under the same
            // lock until `active == 0` and then clears `job`. So no worker
            // can use `job` after this function exits, while `task` is
            // borrowed for all of it. Publishing itself cannot unwind
            // (lock poisoning is ignored, spawn errors are handled).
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
            let guard = JobGuard { pool };

            let own_panic = claim_loop(&pool.next, n_tasks, task);
            drop(guard);
            let worker_panic = pool.lock().panic.take();
            if let Some(p) = own_panic.or(worker_panic) {
                panic::resume_unwind(p);
            }
        }
    }

    #[cfg(test)]
    thread_local! {
        /// Test-only: make `Team::acquire` wait for a busy pool instead of
        /// returning `None`, so concurrently running tests that need the
        /// parallel path do not silently fall back to serial.
        pub(crate) static WAIT_FOR_POOL: core::cell::Cell<bool> =
            const { core::cell::Cell::new(false) };
    }

    /// Run a job on the pool if it is free, else serially on the caller.
    #[cfg(test)]
    pub(crate) fn run(n_tasks: usize, helpers: usize, task: &Task<'_>) {
        match Team::acquire() {
            Some(team) => team.run(n_tasks, helpers, task),
            None => (0..n_tasks).for_each(task),
        }
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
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

/// `n` chunk boundaries `[0, b1, ..., len]` at char boundaries, evenly
/// spaced by bytes (duplicates removed).
fn even_char_splits(input: &str, n: usize) -> Vec<usize> {
    let len = input.len();
    let mut splits = Vec::with_capacity(n + 1);
    splits.push(0);
    for k in 1..n {
        let mut p = k * len / n;
        while !input.is_char_boundary(p) {
            p += 1;
        }
        if p > *splits.last().unwrap() && p < len {
            splits.push(p);
        }
    }
    splits.push(len);
    splits
}

/// Concatenate per-chunk results into one `Vec<T>`, mapping every range
/// (`offsets[i]` is added to chunk `i`'s ranges). Large outputs are
/// written by the workers in parallel, straight into the final buffer.
fn fill<T, F>(
    team: &workers::Team,
    helpers: usize,
    parts: &[&[Range<usize>]],
    offsets: &[usize],
    map: &F,
) -> Vec<T>
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
{
    let n = parts.len();
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<T> = Vec::with_capacity(total);
    if total < PARALLEL_FILL_MIN_ITEMS {
        for (part, &off) in parts.iter().zip(offsets) {
            out.extend(part.iter().map(|r| map(r.start + off, r.end + off)));
        }
        return out;
    }
    {
        let mut rest: &mut [MaybeUninit<T>] = &mut out.spare_capacity_mut()[..total];
        let mut slots: Vec<Mutex<&mut [MaybeUninit<T>]>> = Vec::with_capacity(n);
        for part in parts {
            let (head, tail) = rest.split_at_mut(part.len());
            slots.push(Mutex::new(head));
            rest = tail;
        }
        team.run(n, helpers, &|i| {
            let off = offsets[i];
            let mut slot = slots[i].lock().unwrap_or_else(PoisonError::into_inner);
            for (dst, r) in slot.iter_mut().zip(parts[i]) {
                dst.write(map(r.start + off, r.end + off));
            }
        });
    }
    // SAFETY: `out` has capacity >= `total`. The first `total` slots were
    // split into consecutive, disjoint sub-slices, one per part, whose
    // lengths are exactly the part lengths, and each task wrote every
    // element of its sub-slice (`zip` over two slices of equal length).
    // `Team::run` returns only after every task has finished (it re-raises
    // a task panic instead of returning, in which case `set_len` is never
    // reached and `out` is dropped with len 0).
    unsafe { out.set_len(total) };
    out
}

// ---------------------------------------------------------------------------
// DAG mode
// ---------------------------------------------------------------------------

/// Phase-1 output for one chunk: the DAG edges of its characters.
#[derive(Default)]
struct DagChunk {
    /// Byte offset of each character start.
    starts: Vec<u32>,
    /// Number of trie matches starting at each character (0: fallback).
    counts: Vec<u8>,
    /// Per match, in trie order: characters spanned.
    delta: Vec<u8>,
    /// Per match: cached edge weight.
    weight: Vec<f64>,
}

/// Phase 1: gather into `c` the DAG edges of the characters in
/// `bytes[lo..hi]`, exactly as `best_route` enumerates them (it reads past
/// `hi`).
fn gather_edges(
    c: &mut DagChunk,
    bytes: &[u8],
    lo: usize,
    hi: usize,
    trie: &DATrie<'_>,
    w: &EdgeWeights,
) {
    c.starts.clear();
    c.counts.clear();
    c.delta.clear();
    c.weight.clear();
    let mut pos = lo;
    while pos < hi {
        c.starts.push(pos as u32);
        let mut count = 0u8;
        let mut scan = pos;
        let mut delta = 0usize;
        for (end_rel, value_bytes) in trie.common_prefix_iter(&bytes[pos..]) {
            let end = pos + end_rel;
            for &b in &bytes[scan..end] {
                delta += is_char_boundary_byte(b) as usize;
            }
            scan = end;
            // Keys are at most `SEG_MAX_KEY_BYTES` (< 256) bytes, so both
            // fit in a u8.
            c.delta.push(delta as u8);
            c.weight.push(w.get(value_bytes));
            count += 1;
        }
        c.counts.push(count);
        pos += utf8_char_len(bytes[pos]);
    }
}

const _: () = assert!(
    SEG_MAX_KEY_BYTES < 256,
    "DAG edge deltas/counts are stored as u8"
);

/// Right-to-left DP state, indexed by `r = num_chars - ci` (distance from
/// the end) so the sweep can start on the last chunk before the total
/// character count is known.
#[derive(Default)]
struct Sweep {
    /// `prob_rev[r]`: best cumulative log-probability from char
    /// `num_chars - r` to the end (`prob_rev[0] = 0.0`, the sentinel).
    prob_rev: Vec<f64>,
    /// `next_rev[r - 1]`: `r` index of the end of the best word starting
    /// at char `num_chars - r`.
    next_rev: Vec<u32>,
    /// `prob_rev[r]` of the last processed char, kept in a register: most
    /// characters read it (fallback and single-char edges), and reloading
    /// a value just stored would add store-forwarding latency to the
    /// serial dependency chain.
    p1: f64,
}

impl Sweep {
    fn reset(&mut self) {
        self.prob_rev.clear();
        self.prob_rev.push(0.0);
        self.next_rev.clear();
        self.p1 = 0.0;
    }

    /// Process one chunk's characters, right to left, with exactly the
    /// operations, order and tie-breaking of `best_route` (bit-identical
    /// sums). Chunks must be fed from last to first.
    fn chunk(&mut self, c: &DagChunk, unknown_weight: f64) {
        let mut e = c.delta.len();
        let mut p1 = self.p1;
        for &count in c.counts.iter().rev() {
            let r = self.prob_rev.len();
            if count == 0 {
                // Single-character fallback edge (freq = 0): the same
                // operation as `unknown_weight + prob[ci + 1]` (IEEE
                // addition is commutative).
                p1 += unknown_weight;
                self.prob_rev.push(p1);
                self.next_rev.push((r - 1) as u32);
                continue;
            }
            let s = e - count as usize;
            let mut best_prob = f64::NEG_INFINITY;
            let mut best_end = r - 1;
            for (&d, &w) in c.delta[s..e].iter().zip(&c.weight[s..e]) {
                let end = r - d as usize;
                let p = if d == 1 { p1 } else { self.prob_rev[end] };
                let total = w + p;
                if total > best_prob {
                    best_prob = total;
                    best_end = end;
                }
            }
            e = s;
            self.prob_rev.push(best_prob);
            self.next_rev.push(best_end as u32);
            p1 = best_prob;
        }
        self.p1 = p1;
    }
}

/// Gather state of one chunk in the overlapped gather + sweep phase.
const UNCLAIMED: u8 = 0;
const GATHERING: u8 = 1;
const GATHERED: u8 = 2;
const FAILED: u8 = 3;

/// Phase 4 for one part: emit the route words starting at characters
/// `from..to` with the HMM pass, mirroring `Segmenter::segment_dag`.
/// `from` and `to` are word starts that do not split a single-CJK run.
fn emit_words(
    out: &mut Vec<Range<usize>>,
    pool: &SegmenterPool,
    input: &str,
    starts: &[u32],
    next: &[u32],
    from: usize,
    to: usize,
) {
    let bytes = input.as_bytes();
    let word = |ci: usize| starts[ci] as usize..starts[next[ci] as usize] as usize;
    let mut seg = pool.acquire();
    let seg = &mut *seg;
    let tables = &*seg.tables;
    let hmm_data = seg.dict.hmm();
    out.clear();
    let mut model: Option<FastHmm<'_>> = None;
    let mut ci = from;
    while ci < to {
        let range = word(ci);
        ci = next[ci] as usize;
        if !is_single_unknown_cjk(bytes, &range) {
            out.push(range);
            continue;
        }
        let oov_start = range.start;
        let mut oov_end = range.end;
        let mut run_len = 1;
        while ci < to {
            let r = word(ci);
            if !is_single_unknown_cjk(bytes, &r) {
                break;
            }
            oov_end = r.end;
            run_len += 1;
            ci = next[ci] as usize;
        }
        if run_len > 1 {
            let model = model.get_or_insert_with(|| FastHmm {
                initial: &hmm_data.initial,
                transition: &hmm_data.transition,
                flat: tables.hmm_flat(hmm_data),
                emission: [
                    &hmm_data.emission_b,
                    &hmm_data.emission_m,
                    &hmm_data.emission_e,
                    &hmm_data.emission_s,
                ],
            });
            viterbi_str(
                model,
                &input[oov_start..oov_end],
                oov_start,
                &mut seg.viterbi_scratch,
                out,
            );
        } else {
            out.push(range);
        }
    }
}

/// Buffers of the DAG driver, kept across calls so that big inputs do not
/// page-fault fresh memory every time. Only the `Team` owner uses them.
#[derive(Default)]
struct DagScratch {
    chunks: Vec<DagChunk>,
    sweep: Sweep,
    starts: Vec<u32>,
    next: Vec<u32>,
    reach: Vec<u8>,
    parts: Vec<Vec<Range<usize>>>,
}

/// Scratch holding more than this many bytes is released after the call.
///
/// Reuse avoids page-faulting fresh buffers on every call: on 1 MiB inputs
/// (about 21-27 MiB of scratch) back-to-back calls run 1.2x (real text) to
/// 2.1x (repetitive text) faster with reuse. Kept scratch stays resident
/// for the process lifetime, so the cap bounds that RSS cost.
const DAG_SCRATCH_KEEP_BYTES: usize = 32 << 20;

impl DagScratch {
    fn heap_bytes(&self) -> usize {
        let chunks: usize = self
            .chunks
            .iter()
            .map(|c| {
                c.starts.capacity() * 4
                    + c.counts.capacity()
                    + c.delta.capacity()
                    + c.weight.capacity() * 8
            })
            .sum();
        let parts: usize = self.parts.iter().map(|p| p.capacity() * 16).sum();
        chunks
            + parts
            + self.sweep.prob_rev.capacity() * 8
            + self.sweep.next_rev.capacity() * 4
            + (self.next.capacity() + self.starts.capacity()) * 4
            + self.reach.capacity()
    }
}

static DAG_SCRATCH: Mutex<Option<DagScratch>> = Mutex::new(None);

/// Marks a chunk `FAILED` if its gather unwinds, so the sweeper waiting
/// for it panics instead of spinning forever.
struct GatherGuard<'a>(&'a AtomicU8);

impl Drop for GatherGuard<'_> {
    fn drop(&mut self) {
        if self.0.load(Ordering::Relaxed) == GATHERING {
            self.0.store(FAILED, Ordering::Release);
        }
    }
}

/// A word-start boundary near char `target` that is on the route and not
/// inside a run of single-CJK words, or `None`. `reach[i]` is the number
/// of chars spanned by the longest DAG edge from char `i`.
fn route_boundary(
    bytes: &[u8],
    starts: &[u32],
    next: &[u32],
    reach: &[u8],
    target: usize,
) -> Option<usize> {
    let n = next.len();
    let single = |ci: usize| {
        is_single_unknown_cjk(
            bytes,
            &(starts[ci] as usize..starts[next[ci] as usize] as usize),
        )
    };
    // Find forced points (no edge crosses them; every route visits them):
    // the first one `p >= target`, and the last one `q < p`. Edges are at
    // most `SEG_MAX_KEY_BYTES` chars long, so edges from before `scan`
    // cannot reach `scan + SEG_MAX_KEY_BYTES`.
    let scan = target.saturating_sub(4 * SEG_MAX_KEY_BYTES);
    let trusted = if scan == 0 {
        0
    } else {
        scan + SEG_MAX_KEY_BYTES
    };
    let limit = (target + SPLIT_SEARCH_BYTES).min(n);
    let mut max_end = 0usize;
    let mut q = None;
    let mut p = None;
    let mut i = scan;
    while i < limit {
        if i >= trusted && max_end <= i {
            if i >= target {
                p = Some(i);
                break;
            }
            q = Some(i);
        }
        max_end = max_end.max(i + reach[i] as usize);
        i += 1;
    }
    let (q, p) = (q?, p?);
    // The route word that ends at `p`: walk the route from `q`.
    let mut pred = q;
    while (next[pred] as usize) < p {
        pred = next[pred] as usize;
    }
    debug_assert_eq!(next[pred] as usize, p);
    // Move forward along the route while `p` would split an HMM run.
    let mut cur = p;
    while cur < n && single(pred) && single(cur) {
        pred = cur;
        cur = next[cur] as usize;
    }
    (cur > 0 && cur < n).then_some(cur)
}

fn dag_parallel<T, F>(
    team: &workers::Team,
    pool: &SegmenterPool,
    input: &str,
    n_chunks: usize,
    helpers: usize,
    map: &F,
) -> Option<Vec<T>>
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
{
    let bytes = input.as_bytes();
    let splits = even_char_splits(input, n_chunks);
    let n_chunks = splits.len() - 1;
    if n_chunks < 2 {
        return None;
    }
    let mut scratch_slot = DAG_SCRATCH.lock().unwrap_or_else(PoisonError::into_inner);
    let mut scratch = scratch_slot.take().unwrap_or_default();
    if scratch.chunks.len() < n_chunks {
        scratch.chunks.resize_with(n_chunks, DagChunk::default);
    }

    // Any segmenter of this pool shares the dictionary's weight cache.
    let weights_owner = pool.acquire();
    let trie = weights_owner.dict.seg_trie();
    let weights = &weights_owner.tables.weights;
    let unknown = weights.unknown();

    // Phase 1+2: gather edges per chunk in parallel (last chunk first)
    // while one task sweeps the DP from the end, consuming each chunk as
    // soon as it is gathered.
    let slots: Vec<Mutex<DagChunk>> = scratch.chunks[..n_chunks]
        .iter_mut()
        .map(|c| Mutex::new(core::mem::take(c)))
        .collect();
    let state: Vec<AtomicU8> = (0..n_chunks).map(|_| AtomicU8::new(UNCLAIMED)).collect();
    let sweep = Mutex::new(core::mem::take(&mut scratch.sweep));
    let gather = |j: usize| -> bool {
        if state[j]
            .compare_exchange(UNCLAIMED, GATHERING, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        let guard = GatherGuard(&state[j]);
        let mut slot = slots[j].lock().unwrap_or_else(PoisonError::into_inner);
        // Fill a local value: neighbouring slots share cache lines, and
        // the Vec lengths change on every push (false sharing).
        let mut c = core::mem::take(&mut *slot);
        gather_edges(&mut c, bytes, splits[j], splits[j + 1], trie, weights);
        *slot = c;
        drop(slot);
        state[j].store(GATHERED, Ordering::Release);
        drop(guard);
        true
    };
    team.run(n_chunks + 1, helpers, &|i| {
        if i > 0 {
            gather(n_chunks - i);
            return;
        }
        let mut sw = sweep.lock().unwrap_or_else(PoisonError::into_inner);
        sw.reset();
        for j in (0..n_chunks).rev() {
            // Gather it ourselves if no worker has started it yet.
            if !gather(j) {
                let mut spins = 0u32;
                loop {
                    match state[j].load(Ordering::Acquire) {
                        GATHERED => break,
                        FAILED => panic!("DAG edge gathering failed"),
                        _ => {},
                    }
                    spins += 1;
                    if spins < 1 << 10 {
                        core::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
            let c = slots[j].lock().unwrap_or_else(PoisonError::into_inner);
            sw.chunk(&c, unknown);
        }
    });
    drop(weights_owner);
    for (dst, slot) in scratch.chunks.iter_mut().zip(slots) {
        *dst = slot.into_inner().unwrap_or_else(PoisonError::into_inner);
    }
    scratch.sweep = sweep.into_inner().unwrap_or_else(PoisonError::into_inner);

    // Phase 3: global char starts, `next` by char index, and the longest
    // edge per char, per chunk in parallel.
    let chunks = &scratch.chunks[..n_chunks];
    let num_chars = scratch.sweep.next_rev.len();
    let mut first_char = Vec::with_capacity(n_chunks + 1);
    let mut acc = 0;
    for c in chunks {
        first_char.push(acc);
        acc += c.counts.len();
    }
    first_char.push(acc);
    debug_assert_eq!(acc, num_chars);
    scratch.starts.resize(num_chars + 1, 0);
    scratch.starts.truncate(num_chars + 1);
    scratch.starts[num_chars] = bytes.len() as u32;
    scratch.next.resize(num_chars, 0);
    scratch.next.truncate(num_chars);
    scratch.reach.resize(num_chars, 0);
    scratch.reach.truncate(num_chars);
    {
        let next_rev = &scratch.sweep.next_rev[..];
        let mut slots = Vec::with_capacity(n_chunks);
        let (mut starts, mut next, mut reach) = (
            &mut scratch.starts[..num_chars],
            &mut scratch.next[..],
            &mut scratch.reach[..],
        );
        for c in chunks {
            let len = c.counts.len();
            let (s0, s1) = starts.split_at_mut(len);
            let (n0, n1) = next.split_at_mut(len);
            let (r0, r1) = reach.split_at_mut(len);
            slots.push(Mutex::new((s0, n0, r0)));
            (starts, next, reach) = (s1, n1, r1);
        }
        team.run(n_chunks, helpers, &|k| {
            let mut slot = slots[k].lock().unwrap_or_else(PoisonError::into_inner);
            let (s, nx, rc) = &mut *slot;
            let c = &chunks[k];
            s.copy_from_slice(&c.starts);
            let base = first_char[k];
            for (off, dst) in nx.iter_mut().enumerate() {
                let r = num_chars - (base + off);
                *dst = (num_chars - next_rev[r - 1] as usize) as u32;
            }
            let mut e = 0;
            for (dst, &count) in rc.iter_mut().zip(&c.counts) {
                let count = count as usize;
                *dst = c.delta[e..e + count].iter().copied().max().unwrap_or(1);
                e += count;
            }
        });
    }
    let starts = &scratch.starts[..];
    let next = &scratch.next[..];

    // Part boundaries (serial, a few hundred chars each).
    let mut bounds = Vec::with_capacity(n_chunks + 1);
    bounds.push(0usize);
    for &target in &first_char[1..n_chunks] {
        if target <= *bounds.last().unwrap() {
            continue;
        }
        if let Some(b) = route_boundary(bytes, starts, next, &scratch.reach, target)
            && b > *bounds.last().unwrap()
        {
            bounds.push(b);
        }
    }
    bounds.push(num_chars);
    let n_parts = bounds.len() - 1;

    // Phase 4: emit words with the HMM pass per part.
    if scratch.parts.len() < n_parts {
        scratch.parts.resize_with(n_parts, Vec::new);
    }
    let part_slots: Vec<Mutex<Vec<Range<usize>>>> = scratch.parts[..n_parts]
        .iter_mut()
        .map(|p| Mutex::new(core::mem::take(p)))
        .collect();
    team.run(n_parts, helpers, &|i| {
        let mut slot = part_slots[i].lock().unwrap_or_else(PoisonError::into_inner);
        let mut out = core::mem::take(&mut *slot);
        emit_words(
            &mut out,
            pool,
            input,
            starts,
            next,
            bounds[i],
            bounds[i + 1],
        );
        *slot = out;
    });
    let parts: Vec<Vec<Range<usize>>> = part_slots
        .into_iter()
        .map(|p| p.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect();
    let refs: Vec<&[Range<usize>]> = parts.iter().map(Vec::as_slice).collect();
    let out = fill(team, helpers, &refs, &vec![0; n_parts], map);
    drop(refs);

    for (dst, p) in scratch.parts.iter_mut().zip(parts) {
        *dst = p;
    }
    if scratch.heap_bytes() <= DAG_SCRATCH_KEEP_BYTES {
        *scratch_slot = Some(scratch);
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Max-match modes: forced-point splits
// ---------------------------------------------------------------------------

/// Byte length of the longest dictionary word starting at `tail`, as seen
/// by both trie entry points (`common_prefix_iter`, `longest_prefix_match`),
/// so the forced-point test holds whichever one a mode uses.
#[inline]
fn longest_word_at(trie: &DATrie<'_>, tail: &[u8]) -> usize {
    let lpm = trie.longest_prefix_match(tail).map_or(0, |(len, _)| len);
    let cpi = trie
        .common_prefix_iter(tail)
        .last()
        .map_or(0, |(end, _)| end);
    lpm.max(cpi)
}

/// First forced point `p` with `lo <= p < hi` (`0 < lo`, `hi <= len`).
fn find_forced_point(input: &str, trie: &DATrie<'_>, lo: usize, hi: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    debug_assert!(lo > 0 && hi <= bytes.len());
    // Words starting before `pos` cannot reach `lo`.
    let mut pos = lo.saturating_sub(SEG_MAX_KEY_BYTES);
    while !input.is_char_boundary(pos) {
        pos += 1;
    }
    // Max end of any word starting in [scan start, pos).
    let mut reach = 0usize;
    while pos < hi {
        if pos >= lo && reach <= pos {
            return Some(pos);
        }
        reach = reach.max(pos + longest_word_at(trie, &bytes[pos..]));
        pos += utf8_char_len(bytes[pos]);
    }
    None
}

/// Split `input` into at most `n_chunks` chunks at forced points.
/// Returns `[0, s1, ..., len]`.
fn find_split_points(input: &str, n_chunks: usize, trie: &DATrie<'_>) -> Vec<usize> {
    let len = input.len();
    let mut splits = Vec::with_capacity(n_chunks + 1);
    splits.push(0);
    let target = len / n_chunks.max(1);
    let mut last = 0;
    for k in 1..n_chunks {
        let lo = (k * target).max(last + 1);
        let hi = (lo + SPLIT_SEARCH_BYTES).min(len);
        if lo >= hi {
            break;
        }
        if let Some(p) = find_forced_point(input, trie, lo, hi) {
            splits.push(p);
            last = p;
        }
    }
    splits.push(len);
    splits
}

/// Per-chunk max-match result, with ranges relative to the chunk start.
#[derive(Default)]
struct MmChunk {
    /// Forward / Reverse ranges, or Bidirectional forward ranges.
    primary: Vec<Range<usize>>,
    /// Bidirectional reverse ranges.
    reverse: Vec<Range<usize>>,
    /// Bidirectional single-char counts (forward, reverse).
    singles: (usize, usize),
}

/// Count the segments that span exactly one UTF-8 character
/// (same logic as `mmseg::count_single_char_words`).
#[inline]
fn count_single_char_words(input: &[u8], segments: &[Range<usize>]) -> usize {
    segments
        .iter()
        .filter(|r| r.end - r.start == utf8_char_len(input[r.start]))
        .count()
}

fn segment_mm_chunk(pool: &SegmenterPool, chunk: &str, mode: SegmentMode) -> MmChunk {
    let bytes = chunk.as_bytes();
    let mut seg = pool.acquire();
    match mode {
        SegmentMode::Forward | SegmentMode::Reverse => {
            seg.segment(chunk, mode);
            MmChunk {
                primary: seg.take_ranges(),
                ..MmChunk::default()
            }
        },
        _ => {
            let seg = &mut *seg;
            let trie = seg.dict.seg_trie();
            let mut primary = Vec::with_capacity(bytes.len() / 2 + 4);
            forward_max_match(bytes, trie, &mut primary);
            let mut reverse = Vec::with_capacity(primary.len());
            reverse_max_match_with(bytes, trie, &mut seg.match_table, &mut reverse);
            let singles = (
                count_single_char_words(bytes, &primary),
                count_single_char_words(bytes, &reverse),
            );
            MmChunk {
                primary,
                reverse,
                singles,
            }
        },
    }
}

fn mm_parallel<T, F>(
    team: &workers::Team,
    pool: &SegmenterPool,
    input: &str,
    mode: SegmentMode,
    n_chunks: usize,
    helpers: usize,
    map: &F,
) -> Option<Vec<T>>
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
{
    let splits = find_split_points(input, n_chunks, pool.acquire().dict.seg_trie());
    let n_chunks = splits.len() - 1;
    if n_chunks < 2 {
        return None;
    }
    let outs: Vec<OnceLock<MmChunk>> = (0..n_chunks).map(|_| OnceLock::new()).collect();
    team.run(n_chunks, helpers, &|i| {
        let _ = outs[i].set(segment_mm_chunk(
            pool,
            &input[splits[i]..splits[i + 1]],
            mode,
        ));
    });
    let outs: Vec<MmChunk> = outs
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
    let parts: Vec<&[Range<usize>]> = outs
        .iter()
        .map(|o| {
            if pick_reverse {
                &o.reverse[..]
            } else {
                &o.primary[..]
            }
        })
        .collect();
    Some(fill(team, helpers, &parts, &splits[..n_chunks], map))
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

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
/// one thread is allowed, the worker pool is busy, or (max-match modes)
/// no safe split point exists.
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
    let n_chunks = (input.len() / params.min_chunk_bytes.max(1)).min(
        params
            .threads
            .saturating_mul(params.chunks_per_thread.max(1)),
    );
    if n_chunks < 2 {
        return None;
    }
    let team = workers::Team::acquire()?;
    let helpers = params.threads - 1;
    match mode {
        SegmentMode::Dag => dag_parallel(&team, pool, input, n_chunks, helpers, &map),
        _ => mm_parallel(&team, pool, input, mode, n_chunks, helpers, &map),
    }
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
    use crate::dict::DictData;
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

    /// Makes this test thread wait for the (process-global) worker pool
    /// instead of falling back to serial when another test is using it.
    struct PoolWait;
    impl Drop for PoolWait {
        fn drop(&mut self) {
            workers::WAIT_FOR_POOL.set(false);
        }
    }
    fn pool_lock() -> PoolWait {
        workers::WAIT_FOR_POOL.set(true);
        PoolWait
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
        let _lock = pool_lock();
        let pool = SegmenterPool::new(DictData::global());
        for mode in MODES {
            let expected = serial(input, mode);
            for &(threads, min_chunk, cpt) in grid {
                let got = segment_parallel(&pool, input, mode, params(threads, min_chunk, cpt));
                if mode == SegmentMode::Dag {
                    assert!(got.is_some(), "{name}: DAG must take the parallel path");
                }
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
        let _wait = pool_lock();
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
        let _wait = pool_lock();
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
    fn split_points_are_valid_and_forced() {
        let input = sampled_text(8, 100 * 1024, false);
        let trie = DictData::global().seg_trie();
        let bytes = input.as_bytes();
        let splits = find_split_points(&input, 64, trie);
        assert_eq!(splits.first(), Some(&0));
        assert_eq!(splits.last(), Some(&input.len()));
        assert!(splits.len() > 32, "too few splits ({})", splits.len());
        for w in splits.windows(2) {
            assert!(w[0] < w[1]);
        }
        for &p in &splits[1..splits.len() - 1] {
            assert!(input.is_char_boundary(p));
            // No dictionary word crosses p (brute force).
            for i in
                (p.saturating_sub(SEG_MAX_KEY_BYTES) + 1..p).filter(|&i| input.is_char_boundary(i))
            {
                assert!(
                    longest_word_at(trie, &bytes[i..]) <= p - i,
                    "word crosses {p}"
                );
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
        let _wait = pool_lock();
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
        let _wait = pool_lock();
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
        // fall back to serial (`None`). Every result must be correct.
        let input = sampled_text(12, 120 * 1024, true);
        let expected = serial(&input, SegmentMode::Dag);
        let pool = SegmenterPool::new(DictData::global());
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..3 {
                        let got =
                            segment_parallel(&pool, &input, SegmentMode::Dag, params(4, 2048, 2));
                        if let Some(got) = got {
                            assert_eq!(got, expected);
                        }
                    }
                });
            }
        });
    }

    /// Reviewer repro: reduplicated words create exact `f64` ties in the
    /// DP, which a per-chunk DP resolved differently from the serial one.
    fn reduplication_text(seed: u64, target: usize) -> String {
        let mut rng = Rng(seed);
        let tails = ["很多很多很多", "宝宝宝宝宝", "亲亲亲亲亲", "哈哈哈哈哈"];
        let mut s = String::with_capacity(target + 64);
        while s.len() < target {
            s.push_str("我们");
            for _ in 0..rng.below(5) {
                s.push('的');
            }
            s.push_str(tails[rng.below(tails.len())]);
        }
        s
    }

    /// Random text over an alphabet of reduplicating characters and words
    /// (lots of exact ties), plus OOV characters and punctuation.
    fn tie_heavy_text(seed: u64, target: usize) -> String {
        let mut rng = Rng(seed);
        let atoms = [
            "宝",
            "亲",
            "哈",
            "很多",
            "我们",
            "的",
            "谢谢",
            "看",
            "一",
            "不",
            "天天",
            "人人",
            "试试",
            "妈妈",
            "爸爸",
            "宝宝",
            "哥哥",
            "姐姐",
            "家家户户",
            "高高兴兴",
            "，",
            "\n",
            "a",
        ];
        let mut s = String::with_capacity(target + 64);
        while s.len() < target {
            let a = atoms[rng.below(atoms.len())];
            for _ in 0..rng.below(4) + 1 {
                s.push_str(a);
            }
        }
        s
    }

    #[test]
    fn dag_reduplication_ties_match_serial_for_every_layout() {
        let input = reduplication_text(1, 64 * 1024);
        check_equivalence("redup", &input, &GRID);
        // Every chunk count from 2 to 64.
        let _lock = pool_lock();
        let pool = SegmenterPool::new(DictData::global());
        let expected = serial(&input, SegmentMode::Dag);
        for n in 2..=64 {
            let p = ParallelParams {
                threads: 8,
                min_input_bytes: 0,
                min_chunk_bytes: input.len() / n,
                chunks_per_thread: 8,
            };
            let got = segment_parallel(&pool, &input, SegmentMode::Dag, p).unwrap();
            assert!(got == expected, "redup: {n} chunks differ from serial");
        }
    }

    #[test]
    fn dag_tie_heavy_random_inputs_match_serial() {
        for seed in 0..40 {
            let input = tie_heavy_text(seed, 4 * 1024 + (seed as usize) * 1531);
            check_equivalence("ties", &input, &[(2, 512, 1), (5, 97, 3), (16, 31, 16)]);
            let input = reduplication_text(seed + 100, 2 * 1024 + (seed as usize) * 701);
            check_equivalence("redup-small", &input, &[(3, 64, 4), (64, 17, 64)]);
        }
    }

    #[test]
    fn judou_reduplication_identical_for_every_thread_cap() {
        let _lock = pool_lock();
        let input = reduplication_text(2, 96 * 1024);
        let expected = Judou::new()
            .with_max_threads(1)
            .segment(&input, SegmentMode::Dag);
        for threads in [0, 2, 3, 4, 8, 16] {
            let got = Judou::new()
                .with_max_threads(threads)
                .segment(&input, SegmentMode::Dag);
            assert!(got == expected, "threads={threads}");
        }
    }

    #[test]
    fn busy_pool_falls_back_to_serial() {
        let _lock = pool_lock();
        let input = sampled_text(13, 100 * 1024, true);
        let pool = SegmenterPool::new(DictData::global());
        let team = workers::Team::acquire().expect("waits for the pool");
        workers::WAIT_FOR_POOL.set(false);
        for mode in MODES {
            assert!(segment_parallel(&pool, &input, mode, params(4, 1024, 2)).is_none());
        }
        drop(team);
        workers::WAIT_FOR_POOL.set(true);
        assert!(segment_parallel(&pool, &input, SegmentMode::Dag, params(4, 1024, 2)).is_some());
    }
}
