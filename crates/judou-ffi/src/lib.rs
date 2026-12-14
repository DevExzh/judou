//! C FFI bindings for the judou Chinese text processing library.
//!
//! This crate exposes `judou-core` functionality as a C dynamic library
//! (`cdylib`). All public functions use `extern "C"` ABI and are marked
//! `#[unsafe(no_mangle)]` per Rust 2024 edition syntax.
//!
//! # Memory Ownership
//!
//! Every `*mut` pointer returned by a `judou_*` function **must** be freed
//! through the matching `judou_*_free` function. Failing to do so will leak
//! memory. Passing a pointer to the wrong free function is undefined
//! behaviour.

use std::ffi::{CStr, CString, c_char};
use std::panic::catch_unwind;
use std::ptr;

use judou_core::{Judou, PinyinStyle, SegmentMode};

// ---------------------------------------------------------------------------
// Opaque result types
// ---------------------------------------------------------------------------

/// Opaque handle holding segmentation results.
pub struct JudouSegments {
    words: Vec<CString>,
}

/// Opaque handle holding pinyin results.
pub struct JudouPinyin {
    syllables: Vec<CString>,
}

/// Opaque handle holding pinyin heteronym results (all readings per character).
pub struct JudouPinyinHeteronym {
    readings: Vec<Vec<CString>>,
}

// ---------------------------------------------------------------------------
// Enum conversion helpers
// ---------------------------------------------------------------------------

fn segment_mode_from_u32(mode: u32) -> Option<SegmentMode> {
    match mode {
        0 => Some(SegmentMode::Dag),
        1 => Some(SegmentMode::Forward),
        2 => Some(SegmentMode::Reverse),
        3 => Some(SegmentMode::Bidirectional),
        4 => Some(SegmentMode::CutForSearch),
        _ => None,
    }
}

fn pinyin_style_from_u32(style: u32) -> Option<PinyinStyle> {
    match style {
        0 => Some(PinyinStyle::ToneMark),
        1 => Some(PinyinStyle::ToneNumber),
        2 => Some(PinyinStyle::Plain),
        3 => Some(PinyinStyle::Initial),
        4 => Some(PinyinStyle::FirstLetter),
        5 => Some(PinyinStyle::Final),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

/// Create a new `Judou` instance. Returns a non-null pointer on success.
///
/// The caller owns the returned pointer and **must** free it with
/// `judou_free`.
#[unsafe(no_mangle)]
pub extern "C" fn judou_new() -> *mut Judou {
    match catch_unwind(|| Box::new(Judou::new())) {
        Ok(boxed) => Box::into_raw(boxed),
        Err(_) => ptr::null_mut(),
    }
}

/// Create a new `Judou` instance whose calls use at most `max_threads`
/// threads on large inputs. `1` disables intra-call parallelism (no worker
/// threads are ever created); `0` means every available core, like
/// [`judou_new`]. Values above the number of available cores are clamped.
/// The process-wide default can also be capped with the
/// `JUDOU_MAX_THREADS` environment variable (read once). Output is
/// identical for every setting.
///
/// Worker threads, once created, stay parked for the life of the process
/// and run this library's code: do not unload (`dlclose`) the library
/// after using more than one thread.
///
/// The caller owns the returned pointer and **must** free it with
/// `judou_free`. Returns null on failure.
#[unsafe(no_mangle)]
pub extern "C" fn judou_new_with_threads(max_threads: u32) -> *mut Judou {
    match catch_unwind(|| Box::new(Judou::new().with_max_threads(max_threads as usize))) {
        Ok(boxed) => Box::into_raw(boxed),
        Err(_) => ptr::null_mut(),
    }
}

/// Free a `Judou` instance previously created with `judou_new`.
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
///
/// `ptr` must be a pointer returned by [`judou_new`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_free(ptr: *mut Judou) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(|| {
        drop(unsafe { Box::from_raw(ptr) });
    });
}

// ---------------------------------------------------------------------------
// Segmentation
// ---------------------------------------------------------------------------

/// Segment `input` using the given `mode`.
///
/// `mode` mapping: 0 = Dag, 1 = Forward, 2 = Reverse, 3 = Bidirectional.
///
/// Returns null if any argument is null, the input is not valid UTF-8, or
/// `mode` is out of range. The caller owns the returned pointer and
/// **must** free it with `judou_segments_free`.
///
/// # Safety
///
/// - `ju` must be a valid pointer returned by [`judou_new`], or null.
/// - `input` must be a valid null-terminated C string, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_segment(
    ju: *const Judou,
    input: *const c_char,
    mode: u32,
) -> *mut JudouSegments {
    if ju.is_null() || input.is_null() {
        return ptr::null_mut();
    }
    let result = catch_unwind(|| {
        let ju = unsafe { &*ju };
        let c_str = unsafe { CStr::from_ptr(input) };
        let input_str = c_str.to_str().ok()?;
        let seg_mode = segment_mode_from_u32(mode)?;
        let words: Vec<CString> = ju
            .segment(input_str, seg_mode)
            .into_iter()
            .filter_map(|w| CString::new(w).ok())
            .collect();
        Some(Box::new(JudouSegments { words }))
    });
    match result {
        Ok(Some(boxed)) => Box::into_raw(boxed),
        _ => ptr::null_mut(),
    }
}

/// Return the number of segments.
///
/// # Safety
///
/// `segs` must be a valid pointer returned by [`judou_segment`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_segments_len(segs: *const JudouSegments) -> usize {
    if segs.is_null() {
        return 0;
    }
    catch_unwind(|| unsafe { (*segs).words.len() }).unwrap_or_default()
}

/// Return a pointer to the segment at `index`.
///
/// The returned `*const c_char` is valid until `judou_segments_free` is
/// called. Returns null if `segs` is null or `index` is out of bounds.
///
/// # Safety
///
/// - `segs` must be a valid pointer returned by [`judou_segment`], or null.
/// - The returned pointer is only valid while `segs` is alive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_segments_get(
    segs: *const JudouSegments,
    index: usize,
) -> *const c_char {
    if segs.is_null() {
        return ptr::null();
    }
    match catch_unwind(|| {
        let segs = unsafe { &*segs };
        segs.words.get(index).map(|cs| cs.as_ptr())
    }) {
        Ok(Some(p)) => p,
        _ => ptr::null(),
    }
}

/// Free a `JudouSegments` handle.
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
///
/// `segs` must be a pointer returned by [`judou_segment`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_segments_free(segs: *mut JudouSegments) {
    if segs.is_null() {
        return;
    }
    let _ = catch_unwind(|| {
        drop(unsafe { Box::from_raw(segs) });
    });
}

// ---------------------------------------------------------------------------
// Simplified / Traditional conversion
// ---------------------------------------------------------------------------

/// Convert Traditional Chinese text to Simplified Chinese.
///
/// Returns a newly allocated C string that the caller must free with
/// `judou_free_string`. Returns null on error.
///
/// # Safety
///
/// - `ju` must be a valid pointer returned by [`judou_new`], or null.
/// - `input` must be a valid null-terminated C string, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_to_simplified(
    ju: *const Judou,
    input: *const c_char,
) -> *mut c_char {
    if ju.is_null() || input.is_null() {
        return ptr::null_mut();
    }
    let result = catch_unwind(|| {
        let ju = unsafe { &*ju };
        let c_str = unsafe { CStr::from_ptr(input) };
        let input_str = c_str.to_str().ok()?;
        let simplified = ju.to_simplified(input_str);
        CString::new(simplified).ok()
    });
    match result {
        Ok(Some(cs)) => cs.into_raw(),
        _ => ptr::null_mut(),
    }
}

/// Convert Simplified Chinese text to Traditional Chinese.
///
/// Returns a newly allocated C string that the caller must free with
/// `judou_free_string`. Returns null on error.
///
/// # Safety
///
/// - `ju` must be a valid pointer returned by [`judou_new`], or null.
/// - `input` must be a valid null-terminated C string, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_to_traditional(
    ju: *const Judou,
    input: *const c_char,
) -> *mut c_char {
    if ju.is_null() || input.is_null() {
        return ptr::null_mut();
    }
    let result = catch_unwind(|| {
        let ju = unsafe { &*ju };
        let c_str = unsafe { CStr::from_ptr(input) };
        let input_str = c_str.to_str().ok()?;
        let traditional = ju.to_traditional(input_str);
        CString::new(traditional).ok()
    });
    match result {
        Ok(Some(cs)) => cs.into_raw(),
        _ => ptr::null_mut(),
    }
}

// ---------------------------------------------------------------------------
// Pinyin
// ---------------------------------------------------------------------------

/// Convert Chinese text to pinyin with the given `style`.
///
/// `style` mapping: 0 = ToneMark, 1 = ToneNumber, 2 = Plain,
/// 3 = Initial, 4 = FirstLetter, 5 = Final.
///
/// Returns null if any argument is null, the input is not valid UTF-8, or
/// `style` is out of range. The caller owns the returned pointer and
/// **must** free it with `judou_pinyin_free`.
///
/// # Safety
///
/// - `ju` must be a valid pointer returned by [`judou_new`], or null.
/// - `input` must be a valid null-terminated C string, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin(
    ju: *const Judou,
    input: *const c_char,
    style: u32,
) -> *mut JudouPinyin {
    if ju.is_null() || input.is_null() {
        return ptr::null_mut();
    }
    let result = catch_unwind(|| {
        let ju = unsafe { &*ju };
        let c_str = unsafe { CStr::from_ptr(input) };
        let input_str = c_str.to_str().ok()?;
        let py_style = pinyin_style_from_u32(style)?;
        let syllables: Vec<CString> = ju
            .pinyin(input_str, py_style)
            .into_iter()
            .filter_map(|s| CString::new(s.into_owned()).ok())
            .collect();
        Some(Box::new(JudouPinyin { syllables }))
    });
    match result {
        Ok(Some(boxed)) => Box::into_raw(boxed),
        _ => ptr::null_mut(),
    }
}

/// Return the number of pinyin syllables.
///
/// # Safety
///
/// `py` must be a valid pointer returned by [`judou_pinyin`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin_len(py: *const JudouPinyin) -> usize {
    if py.is_null() {
        return 0;
    }
    catch_unwind(|| unsafe { (*py).syllables.len() }).unwrap_or_default()
}

/// Return a pointer to the pinyin syllable at `index`.
///
/// The returned `*const c_char` is valid until `judou_pinyin_free` is
/// called. Returns null if `py` is null or `index` is out of bounds.
///
/// # Safety
///
/// - `py` must be a valid pointer returned by [`judou_pinyin`], or null.
/// - The returned pointer is only valid while `py` is alive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin_get(py: *const JudouPinyin, index: usize) -> *const c_char {
    if py.is_null() {
        return ptr::null();
    }
    match catch_unwind(|| {
        let py = unsafe { &*py };
        py.syllables.get(index).map(|cs| cs.as_ptr())
    }) {
        Ok(Some(p)) => p,
        _ => ptr::null(),
    }
}

/// Free a `JudouPinyin` handle.
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
///
/// `py` must be a pointer returned by [`judou_pinyin`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin_free(py: *mut JudouPinyin) {
    if py.is_null() {
        return;
    }
    let _ = catch_unwind(|| {
        drop(unsafe { Box::from_raw(py) });
    });
}

// ---------------------------------------------------------------------------
// Pinyin heteronym
// ---------------------------------------------------------------------------

/// Return all possible pinyin readings for each character in `input`.
///
/// Returns null if any argument is null or the input is not valid UTF-8.
/// The caller owns the returned pointer and **must** free it with
/// `judou_pinyin_heteronym_free`.
///
/// # Safety
///
/// - `ju` must be a valid pointer returned by [`judou_new`], or null.
/// - `input` must be a valid null-terminated C string, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin_heteronym(
    ju: *const Judou,
    input: *const c_char,
) -> *mut JudouPinyinHeteronym {
    if ju.is_null() || input.is_null() {
        return ptr::null_mut();
    }
    let result = catch_unwind(|| {
        let ju = unsafe { &*ju };
        let c_str = unsafe { CStr::from_ptr(input) };
        let input_str = c_str.to_str().ok()?;
        let readings: Vec<Vec<CString>> = ju
            .pinyin_heteronym(input_str, judou_core::PinyinStyle::ToneMark)
            .into_iter()
            .map(|alts| {
                alts.into_iter()
                    .filter_map(|s| CString::new(s.into_owned()).ok())
                    .collect()
            })
            .collect();
        Some(Box::new(JudouPinyinHeteronym { readings }))
    });
    match result {
        Ok(Some(boxed)) => Box::into_raw(boxed),
        _ => ptr::null_mut(),
    }
}

/// Return the number of characters (outer dimension).
///
/// # Safety
///
/// `het` must be a valid pointer returned by [`judou_pinyin_heteronym`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin_heteronym_len(het: *const JudouPinyinHeteronym) -> usize {
    if het.is_null() {
        return 0;
    }
    catch_unwind(|| unsafe { (*het).readings.len() }).unwrap_or_default()
}

/// Return the number of readings for the character at `index`.
///
/// Returns 0 if `het` is null or `index` is out of bounds.
///
/// # Safety
///
/// `het` must be a valid pointer returned by [`judou_pinyin_heteronym`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin_heteronym_readings_len(
    het: *const JudouPinyinHeteronym,
    index: usize,
) -> usize {
    if het.is_null() {
        return 0;
    }
    match catch_unwind(|| {
        let het = unsafe { &*het };
        het.readings.get(index).map(|v| v.len())
    }) {
        Ok(Some(n)) => n,
        _ => 0,
    }
}

/// Return a pointer to the reading at `(char_index, reading_index)`.
///
/// The returned `*const c_char` is valid until `judou_pinyin_heteronym_free`
/// is called. Returns null if `het` is null or either index is out of bounds.
///
/// # Safety
///
/// - `het` must be a valid pointer returned by [`judou_pinyin_heteronym`], or null.
/// - The returned pointer is only valid while `het` is alive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin_heteronym_get(
    het: *const JudouPinyinHeteronym,
    char_index: usize,
    reading_index: usize,
) -> *const c_char {
    if het.is_null() {
        return ptr::null();
    }
    match catch_unwind(|| {
        let het = unsafe { &*het };
        het.readings
            .get(char_index)
            .and_then(|alts| alts.get(reading_index))
            .map(|cs| cs.as_ptr())
    }) {
        Ok(Some(p)) => p,
        _ => ptr::null(),
    }
}

/// Free a `JudouPinyinHeteronym` handle.
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
///
/// `het` must be a pointer returned by [`judou_pinyin_heteronym`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_pinyin_heteronym_free(het: *mut JudouPinyinHeteronym) {
    if het.is_null() {
        return;
    }
    let _ = catch_unwind(|| {
        drop(unsafe { Box::from_raw(het) });
    });
}

// ---------------------------------------------------------------------------
// String deallocation
// ---------------------------------------------------------------------------

/// Free a C string previously returned by `judou_to_simplified` or
/// `judou_to_traditional`.
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
///
/// `ptr` must be a pointer returned by [`judou_to_simplified`] or
/// [`judou_to_traditional`], or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn judou_free_string(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(|| {
        drop(unsafe { CString::from_raw(ptr) });
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_new_free() {
        let ju = judou_new();
        assert!(!ju.is_null());
        unsafe {
            judou_free(ju);
        }
    }

    #[test]
    fn with_threads_matches_default() {
        // Large enough to take the parallel path when threads > 1.
        let text = "我们喜欢北京烤鸭，宝宝宝宝宝很多很多。".repeat(3000);
        let input = std::ffi::CString::new(text).unwrap();
        let collect = |ju: *mut Judou| unsafe {
            let segs = judou_segment(ju, input.as_ptr(), 0);
            assert!(!segs.is_null());
            let out: Vec<String> = (0..judou_segments_len(segs))
                .map(|i| {
                    std::ffi::CStr::from_ptr(judou_segments_get(segs, i))
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            judou_segments_free(segs);
            judou_free(ju);
            out
        };
        let expected = collect(judou_new_with_threads(1));
        for threads in [0, 2, 4] {
            let ju = judou_new_with_threads(threads);
            assert!(!ju.is_null());
            assert_eq!(collect(ju), expected, "threads={threads}");
        }
    }

    #[test]
    fn free_null_is_safe() {
        unsafe {
            judou_free(ptr::null_mut());
            judou_segments_free(ptr::null_mut());
            judou_pinyin_free(ptr::null_mut());
            judou_free_string(ptr::null_mut());
        }
    }

    #[test]
    fn segment_round_trip() {
        let ju = judou_new();
        assert!(!ju.is_null());

        let input = CString::new("我们喜欢北京烤鸭").unwrap();
        let segs = unsafe { judou_segment(ju, input.as_ptr(), 0) };
        assert!(!segs.is_null());

        let len = unsafe { judou_segments_len(segs) };
        assert!(len > 0, "expected at least one segment");

        for i in 0..len {
            let word_ptr = unsafe { judou_segments_get(segs, i) };
            assert!(!word_ptr.is_null(), "segment {i} should not be null");
            let word = unsafe { CStr::from_ptr(word_ptr) };
            assert!(
                !word.to_bytes().is_empty(),
                "segment {i} should not be empty"
            );
        }

        // Out-of-bounds access returns null.
        let oob = unsafe { judou_segments_get(segs, len) };
        assert!(oob.is_null());

        unsafe {
            judou_segments_free(segs);
            judou_free(ju);
        }
    }

    #[test]
    fn to_simplified_round_trip() {
        let ju = judou_new();
        assert!(!ju.is_null());

        let input = CString::new("記憶體容量").unwrap();
        let result = unsafe { judou_to_simplified(ju, input.as_ptr()) };
        assert!(!result.is_null());

        let result_str = unsafe { CStr::from_ptr(result) }.to_str().unwrap();
        assert!(
            !result_str.is_empty(),
            "simplified result should not be empty"
        );
        // The simplified form should contain "记" (simplified of "記").
        assert!(
            result_str.contains('记'),
            "expected simplified '记' in result, got: {result_str}"
        );

        unsafe {
            judou_free_string(result);
            judou_free(ju);
        }
    }

    #[test]
    fn to_traditional_round_trip() {
        let ju = judou_new();
        assert!(!ju.is_null());

        let input = CString::new("记忆体容量").unwrap();
        let result = unsafe { judou_to_traditional(ju, input.as_ptr()) };
        assert!(!result.is_null());

        let result_str = unsafe { CStr::from_ptr(result) }.to_str().unwrap();
        assert!(
            !result_str.is_empty(),
            "traditional result should not be empty"
        );

        unsafe {
            judou_free_string(result);
            judou_free(ju);
        }
    }

    #[test]
    fn pinyin_round_trip() {
        let ju = judou_new();
        assert!(!ju.is_null());

        let input = CString::new("中国人").unwrap();
        let py = unsafe { judou_pinyin(ju, input.as_ptr(), 0) };
        assert!(!py.is_null());

        let len = unsafe { judou_pinyin_len(py) };
        assert_eq!(len, 3, "expected 3 pinyin syllables for '中国人'");

        for i in 0..len {
            let syl_ptr = unsafe { judou_pinyin_get(py, i) };
            assert!(!syl_ptr.is_null(), "syllable {i} should not be null");
            let syl = unsafe { CStr::from_ptr(syl_ptr) };
            assert!(
                !syl.to_bytes().is_empty(),
                "syllable {i} should not be empty"
            );
        }

        unsafe {
            judou_pinyin_free(py);
            judou_free(ju);
        }
    }

    #[test]
    fn invalid_mode_returns_null() {
        let ju = judou_new();
        assert!(!ju.is_null());

        let input = CString::new("测试").unwrap();
        let segs = unsafe { judou_segment(ju, input.as_ptr(), 99) };
        assert!(segs.is_null());

        unsafe {
            judou_free(ju);
        }
    }

    #[test]
    fn invalid_style_returns_null() {
        let ju = judou_new();
        assert!(!ju.is_null());

        let input = CString::new("测试").unwrap();
        let py = unsafe { judou_pinyin(ju, input.as_ptr(), 99) };
        assert!(py.is_null());

        unsafe {
            judou_free(ju);
        }
    }

    #[test]
    fn pinyin_heteronym_round_trip() {
        let ju = judou_new();
        assert!(!ju.is_null());

        let input = CString::new("行").unwrap();
        let het = unsafe { judou_pinyin_heteronym(ju, input.as_ptr()) };
        assert!(!het.is_null());

        // "行" is a single character, so len should be 1.
        let len = unsafe { judou_pinyin_heteronym_len(het) };
        assert_eq!(len, 1, "expected 1 character entry for '行'");

        // It is polyphonic, so there should be at least 1 reading.
        let readings_len = unsafe { judou_pinyin_heteronym_readings_len(het, 0) };
        assert!(
            readings_len >= 1,
            "expected at least 1 reading for '行', got {readings_len}"
        );

        // The first reading should be non-null and non-empty.
        let first = unsafe { judou_pinyin_heteronym_get(het, 0, 0) };
        assert!(!first.is_null(), "first reading should not be null");
        let first_str = unsafe { CStr::from_ptr(first) };
        assert!(
            !first_str.to_bytes().is_empty(),
            "first reading should not be empty"
        );

        // Out-of-bounds access returns null.
        let oob = unsafe { judou_pinyin_heteronym_get(het, 0, readings_len) };
        assert!(oob.is_null());
        let oob2 = unsafe { judou_pinyin_heteronym_get(het, len, 0) };
        assert!(oob2.is_null());

        unsafe {
            judou_pinyin_heteronym_free(het);
            judou_free(ju);
        }
    }
}
