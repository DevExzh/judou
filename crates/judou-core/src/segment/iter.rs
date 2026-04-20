//! Streaming segmentation iterators.
//!
//! `SegmentIter` and `TokenIter` hold a `PooledSegmenter` guard plus an
//! owned `Vec<Range>` taken from the segmenter's internal scratch buffer.
//! This lets callers consume segmentation results lazily (e.g. with
//! `.take(n)`) while still returning the segmenter to the pool on drop.

use core::ops::Range;

use crate::segment::Token;
use crate::segment::pool::PooledSegmenter;

/// Lazy iterator over segmented word slices.
///
/// Yields `&'a str` slices into the original `input`. When dropped, the
/// held `PooledSegmenter` guard returns the segmenter to the pool.
pub struct SegmentIter<'a> {
    _guard: PooledSegmenter<'a>,
    input: &'a str,
    ranges: Vec<Range<usize>>,
    idx: usize,
}

impl<'a> SegmentIter<'a> {
    pub(crate) fn new(
        guard: PooledSegmenter<'a>,
        input: &'a str,
        ranges: Vec<Range<usize>>,
    ) -> Self {
        Self {
            _guard: guard,
            input,
            ranges,
            idx: 0,
        }
    }
}

impl<'a> Iterator for SegmentIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.idx >= self.ranges.len() {
            return None;
        }
        let r = &self.ranges[self.idx];
        self.idx += 1;
        Some(&self.input[r.start..r.end])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.ranges.len() - self.idx;
        (remaining, Some(remaining))
    }
}

impl<'a> ExactSizeIterator for SegmentIter<'a> {}

/// Lazy iterator over segmented [`Token`]s with byte offsets.
///
/// Yields `Token<'a>` values whose `text` borrows from the original
/// `input`. When dropped, the held `PooledSegmenter` guard returns the
/// segmenter to the pool.
pub struct TokenIter<'a> {
    _guard: PooledSegmenter<'a>,
    input: &'a str,
    ranges: Vec<Range<usize>>,
    idx: usize,
}

impl<'a> TokenIter<'a> {
    pub(crate) fn new(
        guard: PooledSegmenter<'a>,
        input: &'a str,
        ranges: Vec<Range<usize>>,
    ) -> Self {
        Self {
            _guard: guard,
            input,
            ranges,
            idx: 0,
        }
    }
}

impl<'a> Iterator for TokenIter<'a> {
    type Item = Token<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.idx >= self.ranges.len() {
            return None;
        }
        let r = &self.ranges[self.idx];
        self.idx += 1;
        Some(Token {
            text: std::borrow::Cow::Borrowed(&self.input[r.start..r.end]),
            start: r.start,
            end: r.end,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.ranges.len() - self.idx;
        (remaining, Some(remaining))
    }
}

impl<'a> ExactSizeIterator for TokenIter<'a> {}
