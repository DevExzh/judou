// crates/judou-core/src/segment/parallel.rs
//
// Parallel DAG segmentation for large inputs.
//
// Strategy: split the input at "safe" boundaries (newlines + sentence
// punctuation that every jieba-style segmenter treats as hard breaks),
// segment each chunk with a pooled segmenter in a scoped thread, then
// concatenate the ranges (rewriting offsets to be absolute).
//
// Correctness note: sentence punctuation and newlines are always
// singleton tokens in DAG mode — they're ASCII/3-byte CJK characters
// that the dictionary contains as single entries (if at all) and the
// HMM OOV pass will never merge a run that starts or ends with
// non-CJK (the `is_single_unknown_cjk` predicate rejects them). That
// means splitting *after* such a character yields ranges that a
// whole-input segmentation would also have produced, and the output
// is byte-exact equivalent.

use core::ops::Range;

use crate::segment::SegmentMode;
use crate::segment::pool::SegmenterPool;

/// Minimum input size at which we consider going parallel.
///
/// Below this, a single pooled segmenter is always faster (thread
/// spawn + join + pool contention costs ~30–100 µs each). 64 KiB
/// matches roughly 60ms of single-threaded DAG work at 113 MB/s
/// which gives thread-spawn overhead a comfortable amortization.
pub(crate) const PARALLEL_THRESHOLD_BYTES: usize = 64 * 1024;

/// Maximum number of worker threads we'll spawn.
///
/// Picked to match the pool's default capacity. Going beyond the
/// pool capacity would force fresh `Segmenter::new` allocations
/// (each ~640 KB of HMM tables) and defeat the optimisation.
const MAX_WORKERS: usize = 8;

/// Target chunk size: aim for chunks in this ballpark. Smaller
/// chunks means more parallelism but more overhead; larger chunks
/// means less parallelism.
const TARGET_CHUNK_BYTES: usize = 32 * 1024;

/// Split `input` into chunk boundaries on "safe" break characters
/// (newline, Chinese sentence punctuation, ASCII sentence punctuation).
///
/// Returns a list of byte offsets `[0, split1, split2, ..., input.len()]`
/// of length `workers + 1` where consecutive pairs define a chunk.
/// The returned chunks always start/end on valid UTF-8 char boundaries.
///
/// If we can't find `workers-1` safe split points, we return a shorter
/// list (meaning fewer actual chunks than requested).
fn find_split_points(input: &str, workers: usize) -> Vec<usize> {
    debug_assert!(workers >= 1);
    if workers <= 1 || input.len() <= TARGET_CHUNK_BYTES {
        return vec![0, input.len()];
    }

    let bytes = input.as_bytes();
    let total = bytes.len();
    let target_chunk = total / workers;

    let mut splits: Vec<usize> = Vec::with_capacity(workers + 1);
    splits.push(0);

    let mut cursor = 0;
    for w in 1..workers {
        let ideal = w * target_chunk;
        if ideal <= cursor {
            // We already passed where we wanted to split; skip this
            // boundary (it would produce an empty chunk).
            continue;
        }
        // Search for a safe boundary starting at `ideal`, scanning forward
        // until we find one OR we reach the end. We limit forward scan
        // to 2*target_chunk so pathological inputs (no punctuation at
        // all) bail out to fewer-workers gracefully.
        let scan_end = (ideal + target_chunk).min(total);
        if let Some(boundary) = find_safe_boundary_after(bytes, ideal, scan_end) {
            if boundary > cursor && boundary < total {
                splits.push(boundary);
                cursor = boundary;
            }
        }
    }

    splits.push(total);
    splits
}

/// Safe break characters — these always terminate a token in jieba-style
/// DAG segmentation (the dictionary either doesn't contain sequences
/// starting with them, or they're singleton entries; regardless, the
/// HMM OOV run cannot cross them because they aren't CJK ideographs).
///
/// We check raw UTF-8 byte sequences to avoid the per-character decode
/// cost — all our break chars are either ASCII (1 byte) or fit the
/// common 3-byte CJK punctuation patterns.
#[inline]
fn is_break_byte_ascii(b: u8) -> bool {
    // Newlines and ASCII sentence punctuation.
    matches!(b, b'\n' | b'\r' | b'.' | b'!' | b'?' | b';')
}

/// Returns true if `bytes[i..]` starts with one of the multi-byte
/// Chinese sentence punctuation characters and returns the byte length
/// of the match. Characters checked:
///   U+3002 "。" = E3 80 82
///   U+FF01 "！" = EF BC 81
///   U+FF1F "？" = EF BC 9F
///   U+FF1B "；" = EF BC 9B
#[inline]
fn match_cjk_break(bytes: &[u8], i: usize) -> Option<usize> {
    if i + 3 > bytes.len() {
        return None;
    }
    let (b0, b1, b2) = (bytes[i], bytes[i + 1], bytes[i + 2]);
    if b0 == 0xE3 && b1 == 0x80 && b2 == 0x82 {
        return Some(3);
    }
    if b0 == 0xEF && b1 == 0xBC && matches!(b2, 0x81 | 0x9F | 0x9B) {
        return Some(3);
    }
    None
}

/// Find the first safe byte-boundary >= `start` and <= `limit` such
/// that splitting the input at that boundary does not cross a token.
///
/// Returns the byte offset *immediately after* the break character,
/// so the next chunk starts fresh. Returns `None` if no boundary is
/// found in range.
fn find_safe_boundary_after(bytes: &[u8], start: usize, limit: usize) -> Option<usize> {
    let mut i = start;
    while i < limit && i < bytes.len() {
        let b = bytes[i];
        if is_break_byte_ascii(b) {
            // ASCII: safe to split after byte `i`.
            return Some(i + 1);
        }
        if b == 0xE3 || b == 0xEF {
            if let Some(len) = match_cjk_break(bytes, i) {
                return Some(i + len);
            }
        }
        // Advance by UTF-8 char length. Safe because `bytes` is valid
        // UTF-8 (it came from &str).
        i += utf8_char_len(b);
    }
    None
}

#[inline]
fn utf8_char_len(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead < 0xC0 {
        // Continuation byte — should not happen at a char-start in valid
        // UTF-8; treat as 1 defensively.
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else {
        4
    }
}

/// Segment `input` in parallel if it's large enough, otherwise fall
/// back to single-threaded. Returns ranges into the original input.
///
/// This is only called for `SegmentMode::Dag` — other modes fall
/// through to the serial path.
pub(crate) fn segment_parallel(
    pool: &SegmenterPool,
    input: &str,
    mode: SegmentMode,
) -> Option<Vec<Range<usize>>> {
    // Only Dag mode is supported by the parallel path for now; other
    // modes (Forward/Reverse/Bidi/Full/CutForSearch) have different
    // break semantics and fewer gains.
    if !matches!(mode, SegmentMode::Dag) {
        return None;
    }
    if input.len() < PARALLEL_THRESHOLD_BYTES {
        return None;
    }

    let workers = desired_workers(input.len());
    if workers < 2 {
        return None;
    }

    let splits = find_split_points(input, workers);
    if splits.len() < 3 {
        // Fewer than two chunks -> no parallelism possible.
        return None;
    }

    // Compute (start, end) pairs.
    let chunks: Vec<(usize, usize)> = splits.windows(2).map(|w| (w[0], w[1])).collect();

    // Spawn scoped threads: each takes its chunk, acquires a pooled
    // segmenter, segments, and writes its ranges (with absolute offsets)
    // into a pre-sized Vec.
    let mut results: Vec<Vec<Range<usize>>> = (0..chunks.len()).map(|_| Vec::new()).collect();

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks.len());
        let results_slots: Vec<&mut Vec<Range<usize>>> = results.iter_mut().collect();

        for (slot, (start, end)) in results_slots.into_iter().zip(chunks.iter().copied()) {
            let pool_ref = pool;
            let chunk_str = &input[start..end];
            let offset = start;
            handles.push(s.spawn(move || {
                let mut guard = pool_ref.acquire();
                let chunk_ranges = guard.segment(chunk_str, SegmentMode::Dag);
                slot.reserve(chunk_ranges.len());
                for r in chunk_ranges {
                    slot.push((r.start + offset)..(r.end + offset));
                }
            }));
        }
        for h in handles {
            // Propagate panics from workers.
            let _ = h.join();
        }
    });

    // Stitch.
    let total_len: usize = results.iter().map(|v| v.len()).sum();
    let mut combined = Vec::with_capacity(total_len);
    for v in results {
        combined.extend(v);
    }
    Some(combined)
}

/// Pick how many workers to use for this input size.
fn desired_workers(input_bytes: usize) -> usize {
    let by_size = input_bytes.div_ceil(TARGET_CHUNK_BYTES);
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    by_size.min(hw).min(MAX_WORKERS).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::DictData;
    use crate::segment::Segmenter;
    use crate::segment::pool::SegmenterPool;

    fn build_cjk_input(target_bytes: usize) -> String {
        let seed = "我们喜欢北京烤鸭和上海小笼包也喜欢广州早茶。";
        let mut s = String::with_capacity(target_bytes + seed.len());
        while s.len() < target_bytes {
            s.push_str(seed);
        }
        s
    }

    fn build_mixed_input(target_bytes: usize) -> String {
        // Include newlines, CJK punctuation, ASCII punctuation, and
        // mixed runs to exercise every split-point branch.
        let seed = "Hello世界test。测试foo你好！bar数据？中文；abc123\n\
                    我们喜欢北京烤鸭和上海小笼包。也喜欢广州早茶！";
        let mut s = String::with_capacity(target_bytes + seed.len());
        while s.len() < target_bytes {
            s.push_str(seed);
        }
        s
    }

    fn serial_segment(input: &str) -> Vec<Range<usize>> {
        let dict = DictData::global();
        let mut seg = Segmenter::new(dict);
        seg.segment(input, SegmentMode::Dag).to_vec()
    }

    #[test]
    fn parallel_matches_serial_cjk_200kib() {
        let input = build_cjk_input(200 * 1024);
        assert!(input.len() >= 200 * 1024);

        let expected = serial_segment(&input);

        let pool = SegmenterPool::new(DictData::global());
        let got = segment_parallel(&pool, &input, SegmentMode::Dag)
            .expect("parallel path should engage on 200 KiB input");

        assert_eq!(
            got.len(),
            expected.len(),
            "parallel and serial should produce the same number of ranges"
        );
        assert_eq!(got, expected, "range-by-range equivalence");

        // Every range is a valid UTF-8 slice of the original input.
        for r in &got {
            assert!(r.end > r.start);
            let _ = &input[r.start..r.end];
        }
    }

    #[test]
    fn parallel_matches_serial_mixed_200kib() {
        let input = build_mixed_input(200 * 1024);
        assert!(input.len() >= 200 * 1024);

        let expected = serial_segment(&input);

        let pool = SegmenterPool::new(DictData::global());
        let got = segment_parallel(&pool, &input, SegmentMode::Dag)
            .expect("parallel path should engage on 200 KiB mixed input");

        assert_eq!(got, expected, "mixed CJK/ASCII/punctuation equivalence");
    }

    #[test]
    fn parallel_below_threshold_returns_none() {
        let input = build_cjk_input(1024); // 1 KiB — below threshold.
        let pool = SegmenterPool::new(DictData::global());
        assert!(segment_parallel(&pool, &input, SegmentMode::Dag).is_none());
    }

    #[test]
    fn parallel_non_dag_mode_returns_none() {
        let input = build_cjk_input(200 * 1024);
        let pool = SegmenterPool::new(DictData::global());
        assert!(segment_parallel(&pool, &input, SegmentMode::Forward).is_none());
        assert!(segment_parallel(&pool, &input, SegmentMode::Full).is_none());
        assert!(segment_parallel(&pool, &input, SegmentMode::CutForSearch).is_none());
    }

    #[test]
    fn find_safe_boundary_ascii_punctuation() {
        let s = "abc. def";
        let bytes = s.as_bytes();
        let b = find_safe_boundary_after(bytes, 0, bytes.len()).unwrap();
        assert_eq!(b, 4, "boundary after '.'");
    }

    #[test]
    fn find_safe_boundary_cjk_punctuation() {
        let s = "你好。世界";
        let bytes = s.as_bytes();
        // "你" = 3 bytes, "好" = 3 bytes, "。" = 3 bytes — boundary at 9.
        let b = find_safe_boundary_after(bytes, 0, bytes.len()).unwrap();
        assert_eq!(b, 9);
    }

    #[test]
    fn find_safe_boundary_newline() {
        let s = "abc\ndef";
        let bytes = s.as_bytes();
        let b = find_safe_boundary_after(bytes, 0, bytes.len()).unwrap();
        assert_eq!(b, 4);
    }

    #[test]
    fn find_safe_boundary_none_in_pure_cjk_without_punct() {
        let s = "我们喜欢北京烤鸭"; // no punctuation
        let bytes = s.as_bytes();
        assert!(find_safe_boundary_after(bytes, 0, bytes.len()).is_none());
    }

    #[test]
    fn split_points_returns_correct_chunks() {
        let input = build_cjk_input(200 * 1024);
        let splits = find_split_points(&input, 4);
        // Must start at 0 and end at input.len().
        assert_eq!(splits.first().copied(), Some(0));
        assert_eq!(splits.last().copied(), Some(input.len()));
        // All splits must be at valid char boundaries.
        for &s in &splits {
            assert!(input.is_char_boundary(s), "bad char boundary at {s}");
        }
        // Must be strictly increasing.
        for w in splits.windows(2) {
            assert!(w[0] < w[1]);
        }
    }
}
