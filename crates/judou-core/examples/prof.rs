//! Profiling driver for `judou-core`: runs one workload in a tight loop so
//! it can be timed or wrapped in `perf stat` / `perf record`, and prints
//! output fingerprints for byte-exact regression checks.
//!
//! This is a maintainer tool, not a usage example.
//!
//! ```text
//! prof <workload> [iters=10] [input=rep]
//! prof golden            # fingerprints of every public output API
//! prof init | first      # cold-start timings (dictionary load, first call)
//! ```
//!
//! Inputs (each about 1 MiB):
//!
//! * `rep`   - the criterion `cjk` seed repeated (periodic, cache-friendly)
//! * `punct` - the criterion `cjk_punct` seed repeated (splittable)
//! * `mixed` - the criterion `mixed` seed repeated
//! * `ascii` - the criterion `ascii` seed repeated
//! * `real`  - non-repetitive text sampled from the segmentation dictionary
//!   (`benches/support/corpus.rs`); what running text actually costs
//! * `trad`  - `real` converted to Traditional Chinese (input for `t2s`)
//!
//! Workloads:
//!
//! * `dag`, `fwd`, `rev`, `bidi` - `Judou::segment` (parallel for large
//!   splittable input)
//! * `dag_serial`, `fwd_serial`, `rev_serial`, `bidi_serial`, `cut_search`,
//!   `full` - one `Segmenter`, single-threaded
//! * `dag_nohmm` - serial Dag with the HMM disabled
//! * `t2s`, `s2t` - `to_simplified`, `to_traditional`
//! * `py_<Style>` - `pinyin` in the given style, e.g. `py_ToneMark`
//! * `pyref_tonemark` - `pinyin_ref` in ToneMark style
//! * `pipeline` - Dag + to_simplified + ToneMark pinyin
//!
//! Each workload runs once to warm up, then `iters` times, and prints
//! ms/iter and MB/s (1e6 bytes per second). With `PROF_COUNT=1` it also
//! counts allocations per iteration (off by default so the counter's atomics
//! do not skew perf profiles).
//!
//! Build with symbols for profiling:
//!
//! ```sh
//! CARGO_TARGET_DIR=target-prof CARGO_PROFILE_RELEASE_STRIP=none \
//!   CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
//!   cargo build --release -p judou-core --example prof
//! taskset -c 2 target-prof/release/examples/prof dag_serial 20 real
//! ```
//!
//! `golden` prints the fingerprints of `benches/support/golden.rs`: first
//! `golden_lines` over nine inputs (the five 1 MiB inputs above minus
//! `ascii`, a sandhi-heavy seed, the pinyin golden fixture, and two PGO
//! training files), then `golden_lines_ext` over those nine plus three more
//! (`long_phrases`, `sandhi_extra`, `real_mixed`; the all-styles pipeline
//! sweep runs on six of them). Diff its output between
//! two builds: any difference is a behaviour change. The format, the inputs
//! and the line order are frozen, and new lines are only ever appended, so
//! an old reference file stays a prefix of the current output
//! (`head -n $(wc -l < old.tsv)` compares the shared part).

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use judou_core::dict::DictData;
use judou_core::segment::{SegmentOptions, Segmenter};
use judou_core::{Judou, PinyinStyle, SegmentMode};

#[path = "../benches/support/corpus.rs"]
mod corpus;
#[path = "../benches/support/golden.rs"]
mod golden;

// ---------------------------------------------------------------------------
//  Allocation counter
// ---------------------------------------------------------------------------

/// System allocator wrapper that counts allocations while [`COUNT`] is set.
struct Counting;

static COUNT: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static REALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over; the counters have no
// effect on the returned memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT.load(Relaxed) {
            ALLOCS.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size() as u64, Relaxed);
        }
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT.load(Relaxed) {
            ALLOCS.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size() as u64, Relaxed);
        }
        // SAFETY: the caller upholds `GlobalAlloc::alloc_zeroed`'s contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated by `System` with `layout` (all our
        // allocations forward to it).
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT.load(Relaxed) {
            REALLOCS.fetch_add(1, Relaxed);
            BYTES.fetch_add(new_size.saturating_sub(layout.size()) as u64, Relaxed);
        }
        // SAFETY: `ptr` was allocated by `System` with `layout`; the caller
        // upholds the rest of `GlobalAlloc::realloc`'s contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Snapshot of the allocation counters.
#[derive(Clone, Copy)]
struct Allocs {
    allocs: u64,
    reallocs: u64,
    bytes: u64,
}

impl Allocs {
    fn now() -> Self {
        Self {
            allocs: ALLOCS.load(Relaxed),
            reallocs: REALLOCS.load(Relaxed),
            bytes: BYTES.load(Relaxed),
        }
    }

    fn since(self, start: Self) -> Self {
        Self {
            allocs: self.allocs - start.allocs,
            reallocs: self.reallocs - start.reallocs,
            bytes: self.bytes - start.bytes,
        }
    }
}

// ---------------------------------------------------------------------------
//  Inputs
// ---------------------------------------------------------------------------

const SEED_CJK: &str = "我们喜欢北京烤鸭和上海小笼包也喜欢广州早茶";
const SEED_PUNCT: &str = "我们喜欢北京烤鸭和上海小笼包。也喜欢广州早茶！\
     这是一段测试数据，用于评估分词器在长文本上的表现。\
     北京大学位于北京市海淀区。中国科学院是中国最高学术机构？";
const SEED_MIXED: &str = "Hello世界test测试foo你好bar数据baz中文";
const SEED_ASCII: &str = "The quick brown fox jumps over the lazy dog. ";
const SEED_SANDHI: &str = "不对一样不同一个不是一天不好一年不会一定不要一起";

/// Repeats `seed` to just over 1 MiB, like the criterion inputs.
fn rep(seed: &str) -> String {
    seed.repeat(corpus::TARGET_BYTES / seed.len() + 1)
}

fn input(kind: &str, ju: &Judou) -> String {
    match kind {
        "rep" => rep(SEED_CJK),
        "punct" => rep(SEED_PUNCT),
        "mixed" => rep(SEED_MIXED),
        "ascii" => rep(SEED_ASCII),
        "real" => corpus::real_text(corpus::TARGET_BYTES),
        "trad" => ju.to_traditional(&corpus::real_text(corpus::TARGET_BYTES)),
        _ => panic!("unknown input {kind:?} (rep|punct|mixed|ascii|real|trad)"),
    }
}

fn style(name: &str) -> PinyinStyle {
    golden::STYLES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, s)| s)
        .unwrap_or_else(|| panic!("unknown pinyin style {name:?}"))
}

// ---------------------------------------------------------------------------
//  Modes
// ---------------------------------------------------------------------------

/// Prints the golden fingerprints. Input names, order and sizes are frozen.
fn golden() {
    let ju = Judou::new();
    let real = corpus::real_text(corpus::TARGET_BYTES);
    let mut inputs: Vec<(&str, String)> = vec![
        ("rep", rep(SEED_CJK)),
        ("punct", rep(SEED_PUNCT)),
        ("mixed", rep(SEED_MIXED)),
        ("sandhi", rep(SEED_SANDHI)),
        (
            "golden_fixture",
            include_str!("../tests/fixtures/pinyin_golden_input.txt").replace("\r\n", "\n"),
        ),
        (
            "polyphone",
            include_str!("../benches/pgo_training/polyphone_heavy.txt").to_owned(),
        ),
        (
            "pgo_mixed",
            include_str!("../benches/pgo_training/mixed.txt").to_owned(),
        ),
        ("trad", ju.to_traditional(&real)),
        ("real", real),
    ];
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in golden::golden_lines(&ju, &inputs) {
        writeln!(out, "{line}").expect("write golden line");
    }
    // Appended later; never reorder the lines above.
    inputs.push(("long_phrases", golden::LONG_PHRASES.to_owned()));
    inputs.push(("sandhi_extra", golden::SANDHI_EXTRA.to_owned()));
    inputs.push(("real_mixed", corpus::real_mixed_text(corpus::TARGET_BYTES)));
    let pipeline_style_inputs = [
        "sandhi",
        "golden_fixture",
        "polyphone",
        "trad",
        "real",
        "long_phrases",
    ];
    for line in golden::golden_lines_ext(&ju, &inputs, &pipeline_style_inputs) {
        writeln!(out, "{line}").expect("write golden line");
    }
}

/// Times one call of `f`, then a second one, and prints both.
fn first_call(name: &str, f: &mut dyn FnMut()) {
    let a = Allocs::now();
    let t = Instant::now();
    f();
    let first = t.elapsed();
    let first_allocs = Allocs::now().since(a);
    let t = Instant::now();
    f();
    let second = t.elapsed();
    println!(
        "first {name}: {first:?} (allocs {} bytes {}), second: {second:?}",
        first_allocs.allocs, first_allocs.bytes
    );
}

/// Cold-start measurements. Must run before anything else touches the
/// dictionary in this process.
fn cold_start(with_first_calls: bool) {
    let a0 = Allocs::now();
    let t = Instant::now();
    black_box(DictData::global());
    let t_dict = t.elapsed();
    let a1 = Allocs::now();
    let t = Instant::now();
    let ju = Judou::new();
    let t_new = t.elapsed();
    let a2 = Allocs::now();
    let dict = a1.since(a0);
    let new = a2.since(a1);
    println!(
        "DictData::global: {t_dict:?} allocs={} bytes={}",
        dict.allocs, dict.bytes
    );
    println!(
        "Judou::new (after dict): {t_new:?} allocs={} bytes={}",
        new.allocs, new.bytes
    );
    if !with_first_calls {
        return;
    }

    let s = "我们喜欢北京烤鸭，中华人民共和国。";
    first_call("segment Dag", &mut || {
        black_box(ju.segment(s, SegmentMode::Dag));
    });
    first_call("to_simplified", &mut || {
        black_box(ju.to_simplified(s));
    });
    first_call("to_traditional", &mut || {
        black_box(ju.to_traditional(s));
    });
    for (name, st) in [
        ("pinyin ToneMark", PinyinStyle::ToneMark),
        ("pinyin Plain", PinyinStyle::Plain),
        ("pinyin Bopomofo", PinyinStyle::Bopomofo),
    ] {
        first_call(name, &mut || {
            black_box(ju.pinyin(s, st));
        });
    }
    first_call("pipeline", &mut || {
        let result = ju
            .pipeline(s)
            .segment(SegmentMode::Dag)
            .to_simplified()
            .pinyin(PinyinStyle::ToneMark)
            .run();
        black_box(&result);
    });

    let t = Instant::now();
    let ju2 = Judou::new();
    println!("second Judou::new: {:?}", t.elapsed());
    let t = Instant::now();
    black_box(ju2.segment(s, SegmentMode::Dag));
    println!("segment on fresh Judou (pool empty): {:?}", t.elapsed());
}

fn segment_mode(workload: &str) -> SegmentMode {
    match workload.trim_end_matches("_serial") {
        "fwd" => SegmentMode::Forward,
        "rev" => SegmentMode::Reverse,
        "bidi" => SegmentMode::Bidirectional,
        "cut_search" => SegmentMode::CutForSearch,
        "full" => SegmentMode::Full,
        _ => SegmentMode::Dag,
    }
}

/// Runs `workload` on `kind` input `iters` times and prints its throughput.
fn throughput(workload: &str, iters: usize, kind: &str) {
    let ju = &Judou::new();
    let text = input(kind, ju);
    let input = text.as_str();
    let mut seg = Segmenter::new(DictData::global());

    // Each closure returns an output size so the work cannot be elided.
    let mut f: Box<dyn FnMut() -> usize + '_> = match workload {
        "dag" | "fwd" | "rev" | "bidi" => {
            let mode = segment_mode(workload);
            Box::new(move || ju.segment(input, mode).len())
        },
        "dag_serial" | "fwd_serial" | "rev_serial" | "bidi_serial" | "cut_search" | "full" => {
            let mode = segment_mode(workload);
            Box::new(move || seg.segment(input, mode).len())
        },
        "dag_nohmm" => {
            let opts = SegmentOptions {
                mode: SegmentMode::Dag,
                use_hmm: false,
            };
            Box::new(move || seg.segment_with(input, &opts).len())
        },
        "t2s" => Box::new(move || ju.to_simplified(input).len()),
        "s2t" => Box::new(move || ju.to_traditional(input).len()),
        "pyref_tonemark" => Box::new(move || ju.pinyin_ref(input, PinyinStyle::ToneMark).len()),
        "pipeline" => Box::new(move || {
            let r = ju
                .pipeline(input)
                .segment(SegmentMode::Dag)
                .to_simplified()
                .pinyin(PinyinStyle::ToneMark)
                .run();
            black_box(&r);
            1
        }),
        w => match w.strip_prefix("py_") {
            Some(name) => {
                let st = style(name);
                Box::new(move || ju.pinyin(input, st).len())
            },
            None => panic!("unknown workload {w:?}"),
        },
    };

    let out = f(); // warm-up
    let a = Allocs::now();
    let t = Instant::now();
    for _ in 0..iters {
        black_box(f());
    }
    let elapsed = t.elapsed();
    let allocs = Allocs::now().since(a);
    drop(f);
    report(workload, kind, input.len(), out, iters, elapsed, allocs);
}

fn report(
    workload: &str,
    kind: &str,
    bytes: usize,
    out: usize,
    iters: usize,
    elapsed: Duration,
    allocs: Allocs,
) {
    let per = elapsed.as_secs_f64() / iters as f64;
    let n = iters as u64;
    println!(
        "{workload} [{kind}] bytes={bytes} out={out} {:.3} ms/iter {:.1} MB/s \
         | per-iter allocs={} reallocs={} alloc_bytes={}",
        per * 1e3,
        bytes as f64 / per / 1e6,
        allocs.allocs / n,
        allocs.reallocs / n,
        allocs.bytes / n
    );
}

fn main() {
    COUNT.store(
        std::env::var_os("PROF_COUNT").is_some_and(|v| v == "1"),
        Relaxed,
    );
    let args: Vec<String> = std::env::args().collect();
    let workload = args.get(1).map_or("dag", String::as_str);
    let iters: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10)
        .max(1);
    let kind = args.get(3).map_or("rep", String::as_str);

    match workload {
        "golden" => golden(),
        "init" => cold_start(false),
        "first" => cold_start(true),
        _ => throughput(workload, iters, kind),
    }
}
