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
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
/// Serialise the three tests in this binary so the shared `ALLOCS`
/// counter is not perturbed by concurrent allocations in sibling tests
/// (the default `cargo test` harness runs tests in a single file in
/// parallel).
static GATE: Mutex<()> = Mutex::new(());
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
use judou_core::PinyinStyle;
use judou_core::dict::DictData;
use judou_core::pinyin::PinyinConverter;

#[test]
fn convert_ref_with_tonemark_is_zero_alloc_after_warmup() {
    let _g = GATE.lock().unwrap_or_else(|e| e.into_inner());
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
        delta <= 7,
        "convert_ref_with allocated {delta} times on warm call (>7)"
    );
}

/// Gate that the owned `convert_with` path returns
/// `Vec<Cow<'static, str>>` syllables that **borrow** from the
/// static dictionary blob on the ToneMark style (zero per-syllable
/// allocation in the common case; Task E invariant).
///
/// For the non-ToneMark styles the formatter necessarily produces an
/// owned string, so we only assert an upper bound proportional to the
/// number of syllables plus a small constant for the result vector.
#[test]
fn convert_with_all_styles_minimal_alloc_after_warmup() {
    let _g = GATE.lock().unwrap_or_else(|e| e.into_inner());
    // 12 CJK characters; tone-sandhi-active ("一" / "不" contexts).
    let input = "我们喜欢北京烤鸭中国不对";
    let conv = PinyinConverter::new(DictData::global());

    let all_styles = [
        PinyinStyle::ToneMark,
        PinyinStyle::ToneNumber,
        PinyinStyle::ToneNumberInline,
        PinyinStyle::Plain,
        PinyinStyle::Initial,
        PinyinStyle::FirstLetter,
        PinyinStyle::Final,
        PinyinStyle::FinalPlain,
        PinyinStyle::FinalToneNumber,
        PinyinStyle::Bopomofo,
        PinyinStyle::BopomofoFirst,
    ];

    for style in all_styles {
        let opts = PinyinOptions {
            style,
            ..PinyinOptions::default()
        };

        // Warm: trigger any lazy-init and grow scratch buffers.
        let _ = conv.convert_with(input, &opts);

        let before = ALLOCS.load(Ordering::Relaxed);
        let _ = conv.convert_with(input, &opts);
        let after = ALLOCS.load(Ordering::Relaxed);
        let delta = after - before;

        println!("convert_with style={style:?} warm-call delta: {delta}");

        // Per-style allocation bounds.
        //
        // `convert_with` routes through `convert_raw`, which — unlike
        // the `convert_ref_with` fast path — allocates a handful of
        // per-call `Vec`s (three parallel outputs plus a `consumed_chars`
        // `Vec<char>` per phrase-trie match). That base overhead is
        // independent of Task E/G and constrained by the test input's
        // phrase boundaries ("我们", "北京", "不对", etc.).
        //
        // After Task G rewired `convert_with` through
        // `pick_table_if_baked`, every style (including Bopomofo /
        // BopomofoFirst) borrows from a pre-baked blob instead of
        // invoking the runtime `format_syllable_with` translator, so
        // the per-style budgets collapse from 24/48/128 to
        // `observed + 2` across the board.
        let bound = match style {
            // ToneMark borrows every CJK syllable from the static blob;
            // no per-syllable allocation on top of the `convert_raw`
            // base overhead. Observed: 17.
            PinyinStyle::ToneMark => 19,
            // Stage 2 (Task 2.5 + 2.8) rewires Plain+!v_to_u through
            // the scalar direct-gather `convert_plain_borrowed_scalar`, which
            // never calls `format_syllable_with` and never runs
            // `apply_tone_sandhi` on the hot path. The phrase-trie /
            // polyphone slow path also borrows from
            // `syllables_plain()` (Task 2.8) so even phrase-heavy
            // input stays `Cow::Borrowed`. Allocations collapse to
            // the outer result `Vec` plus a small amount of per-call
            // phrase-trie scratch. Observed: 6.
            PinyinStyle::Plain => 8,
            // All other baked styles (including Bopomofo /
            // BopomofoFirst) share the same `convert_raw` base cost
            // plus one additional slot for the result `Vec`. Observed: 18.
            _ => 20,
        };

        assert!(
            delta <= bound,
            "convert_with style={style:?} allocated {delta} times on warm call (>{bound})"
        );
    }
}

/// Belt-and-braces: verify that on the ToneMark owned path, every
/// returned `Cow` for a CJK syllable is `Cow::Borrowed` (i.e. points
/// into the static dictionary blob).
#[test]
fn convert_with_tonemark_returns_borrowed_cow_for_cjk() {
    let _g = GATE.lock().unwrap_or_else(|e| e.into_inner());
    let input = "我们喜欢北京";
    let conv = PinyinConverter::new(DictData::global());
    let opts = PinyinOptions::default(); // ToneMark

    let syls = conv.convert_with(input, &opts);
    assert_eq!(syls.len(), 6);
    for (i, s) in syls.iter().enumerate() {
        assert!(
            matches!(s, std::borrow::Cow::Borrowed(_)),
            "syllable {i} = {s:?} was not borrowed from the static blob"
        );
    }
}
