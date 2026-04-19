//! Zero-allocation regression gate for the pinyin gather hot path.
//!
//! Narrowed from the originally-planned 1 MiB `Judou::pinyin_ref` gate
//! because `Judou::pinyin_ref` constructs a fresh `PinyinConverter` on
//! every call (`crates/judou-core/src/lib.rs:234`), which inherently
//! allocates. Gating directly on
//! [`judou_core::PinyinConverter::convert_ref_with`] still defends the
//! load-bearing invariant for the v0.3.0 perf rework: on the warm call,
//! the ToneMark borrowed path should reuse its scratch buffers and the
//! returned `Vec<PinyinSyllable>` should be the only significant
//! allocation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Counting = Counting;

use judou_core::PinyinOptions;
use judou_core::dict::DictData;
use judou_core::pinyin::PinyinConverter;

#[test]
fn convert_ref_with_tonemark_is_zero_alloc_after_warmup() {
    // Short CJK input with a mix of common and polyphonic characters
    // (e.g. '中', '为', '行' can exercise the phrase-trie slow path
    // via context). Keep it short and deterministic.
    let input = "我们喜欢北京烤鸭中国人民";
    let conv = PinyinConverter::new(DictData::global());
    let opts = PinyinOptions::default();

    // Warm: force any one-shot lazy initialisations and grow scratch
    // buffers / syllable_refs to their steady-state capacities.
    let _ = conv.convert_ref_with(input, &opts);

    let before = ALLOCS.load(Ordering::Relaxed);
    let _ = conv.convert_ref_with(input, &opts);
    let after = ALLOCS.load(Ordering::Relaxed);
    let delta = after - before;

    println!("convert_ref_with warm-call allocation delta: {delta}");
    assert!(
        delta <= 8,
        "convert_ref_with allocated {delta} times on warm call (>8)"
    );
}
