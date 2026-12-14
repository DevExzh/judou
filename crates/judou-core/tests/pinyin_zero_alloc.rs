//! Once scratch buffers and style tables are warm, conversions of known
//! readings, ASCII and common punctuation allocate only the output Vec.

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;

use judou_core::dict::DictData;
use judou_core::pinyin::PinyinConverter;
use judou_core::{PinyinOptions, PinyinStyle};

thread_local! {
    // Conversion is synchronous. Count only this thread so the test harness
    // and other tests can allocate concurrently without affecting the bound.
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;
struct Counting;

// SAFETY: All requests are forwarded to System with their original arguments.
// The counter uses const-initialized thread-local storage and cannot unwind.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|count| count.set(count.get().wrapping_add(1)));
        // SAFETY: The caller supplies a valid allocation layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The pointer and layout came from the same System allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn warm_call<T>(style: PinyinStyle, convert: impl Fn() -> Vec<T>) -> Vec<T> {
    drop(convert());
    ALLOCS.set(0);
    let output = convert();
    let count = ALLOCS.get();
    assert!(count <= 1, "{style:?} allocated {count} times after warmup");
    output
}

#[test]
fn all_styles_allocate_only_the_result_vec_after_warmup() {
    use PinyinStyle::*;

    let conv = PinyinConverter::new(DictData::global());
    // Exercise phrase overrides, polyphones, sandhi, and borrowed passthrough.
    let input = "A银行行长，重庆不对看一看。銀行音樂，重慶頭发，乾燥彷彿。".repeat(128);
    let len = input.chars().count();
    for style in [
        ToneMark,
        ToneNumber,
        ToneNumberInline,
        Plain,
        Initial,
        FirstLetter,
        Final,
        FinalPlain,
        FinalToneNumber,
        Bopomofo,
        BopomofoFirst,
    ] {
        let opts = PinyinOptions::with_style(style);
        let owned = warm_call(style, || conv.convert_with(&input, &opts));
        assert_eq!(owned.len(), len);
        assert!(
            owned.iter().all(|s| matches!(s, Cow::Borrowed(_))),
            "{style:?}"
        );

        let borrowed = warm_call(style, || conv.convert_ref_with(&input, &opts));
        assert_eq!(borrowed.len(), len);
        assert!(
            borrowed
                .into_iter()
                .all(|s| matches!(s.into_cow(), Cow::Borrowed(_))),
            "{style:?}"
        );
    }
}
