// crates/judou-core/src/segment/mmseg.rs

use core::ops::Range;

use crate::trie::DATrie;

/// Forward maximum match segmentation.
///
/// At each byte position, attempts `trie.longest_prefix_match()`.
/// On match: emits the matched span and advances by the matched length.
/// No match: emits one UTF-8 character and advances.
///
/// Results are appended to `result` as byte ranges.
pub fn forward_max_match(input: &[u8], trie: &DATrie, result: &mut Vec<Range<usize>>) {
    let len = input.len();
    let mut pos: usize = 0;

    while pos < len {
        if let Some((matched_len, _value)) = trie.longest_prefix_match(&input[pos..]) {
            result.push(pos..pos + matched_len);
            pos += matched_len;
        } else {
            // No match: emit one UTF-8 character.
            let ch_len = utf8_char_len(input[pos]);
            result.push(pos..pos + ch_len);
            pos += ch_len;
        }
    }
}

/// Maximum number of characters a reverse max-match candidate may span.
const MAX_WORD_CHARS: usize = 20;

/// Sentinel for "no dictionary word ends here" in [`MatchTable::best_start`].
const NO_START: u32 = u32::MAX;

/// Dictionary matches discovered by one forward trie walk per character
/// start, shared by reverse and bidirectional max-match.
struct MatchTable {
    /// Byte offset of each character start, plus a sentinel `input.len()`.
    /// Characters are delimited with [`utf8_char_len`] stepping, exactly as
    /// the per-character scans of the original algorithm.
    starts: Vec<u32>,
    /// `best_start[e]` (for `e` in `1..=num_chars`) is the smallest start
    /// character index `s` with `e - s <= MAX_WORD_CHARS` such that
    /// `input[starts[s]..starts[e]]` is a dictionary key, or [`NO_START`].
    best_start: Vec<u32>,
    /// `fwd_end[s]` is the end character index of the longest dictionary key
    /// starting at character `s` (no length bound), or `0` if none. Only
    /// filled when requested.
    fwd_end: Vec<u32>,
}

impl MatchTable {
    /// Walk the trie once from every character start.
    ///
    /// A key counts only if the walk does not consume a NUL byte (matching
    /// [`DATrie::longest_prefix_match`], which stops before 0x00) and it ends
    /// on a character boundary. Under those rules a span is reported here iff
    /// `longest_prefix_match(span)` returns `span.len()`, which is the
    /// exact-match test the reverse scan used to perform per candidate.
    fn build(input: &[u8], trie: &DATrie, want_forward: bool) -> Self {
        let len = input.len();
        let mut starts = Vec::with_capacity(len / 3 + 2);
        let mut pos = 0;
        while pos < len {
            starts.push(pos as u32);
            pos += utf8_char_len(input[pos]);
        }
        let num_chars = starts.len();
        starts.push(len as u32);

        let mut best_start = vec![NO_START; num_chars + 1];
        let mut fwd_end = if want_forward {
            vec![0u32; num_chars]
        } else {
            Vec::new()
        };

        // Byte offset of the next NUL at or after the current start.
        let mut next_nul = memchr_nul(input, 0);
        for s in 0..num_chars {
            let start = starts[s] as usize;
            if next_nul < start {
                next_nul = memchr_nul(input, start);
            }
            // Without forward matches the walk never needs to look past
            // MAX_WORD_CHARS characters.
            let mut limit = next_nul;
            if !want_forward {
                let window_end = starts[(s + MAX_WORD_CHARS).min(num_chars)] as usize;
                limit = limit.min(window_end);
            }
            let mut k = s;
            for (end_rel, _value) in trie.common_prefix_iter(&input[start..limit]) {
                let end = (start + end_rel) as u32;
                while starts[k] < end {
                    k += 1;
                }
                if starts[k] != end {
                    // Ends inside a character: never a candidate span.
                    continue;
                }
                if k - s <= MAX_WORD_CHARS && best_start[k] == NO_START {
                    best_start[k] = s as u32;
                }
                if want_forward {
                    fwd_end[s] = k as u32;
                }
            }
        }

        Self {
            starts,
            best_start,
            fwd_end,
        }
    }

    /// Right-to-left greedy pick over the precomputed matches.
    fn reverse(&self, input: &[u8], out: &mut Vec<Range<usize>>) {
        let first = out.len();
        let mut e = self.starts.len() - 1;
        while e > 0 {
            let s = self.best_start[e];
            if s != NO_START {
                let s = s as usize;
                out.push(self.starts[s] as usize..self.starts[e] as usize);
                e = s;
            } else {
                let start_byte = self.starts[e - 1] as usize;
                out.push(start_byte..start_byte + utf8_char_len(input[start_byte]));
                e -= 1;
            }
        }
        out[first..].reverse();
    }

    /// Left-to-right greedy pick; identical to [`forward_max_match`] (a
    /// forward match always ends on a character boundary, so the forward
    /// scan only ever visits entries of `starts`).
    fn forward(&self, input: &[u8], out: &mut Vec<Range<usize>>) {
        let num_chars = self.starts.len() - 1;
        let mut s = 0;
        while s < num_chars {
            let start_byte = self.starts[s] as usize;
            let e = self.fwd_end[s] as usize;
            if e != 0 {
                out.push(start_byte..self.starts[e] as usize);
                s = e;
            } else {
                out.push(start_byte..start_byte + utf8_char_len(input[start_byte]));
                s += 1;
            }
        }
    }
}

/// Byte offset of the first NUL in `input[from..]`, or `input.len()`.
#[inline]
fn memchr_nul(input: &[u8], from: usize) -> usize {
    input[from..]
        .iter()
        .position(|&b| b == 0)
        .map_or(input.len(), |p| from + p)
}

/// Reverse maximum match segmentation.
///
/// Scans the input right-to-left, at each end position picking the longest
/// dictionary word (of at most 20 characters) that ends there, or a single
/// character when none does.
///
/// Matches are discovered with one forward trie walk per character start
/// (see [`MatchTable`]), then the greedy pick runs right to left.
///
/// Results are appended to `result` in left-to-right order.
pub fn reverse_max_match(input: &[u8], trie: &DATrie, result: &mut Vec<Range<usize>>) {
    if input.is_empty() {
        return;
    }
    MatchTable::build(input, trie, false).reverse(input, result);
}

/// Bidirectional maximum match segmentation.
///
/// Runs both forward and reverse max-match, then picks the result
/// with fewer single-character words. On tie, picks the forward result.
/// Both directions share one set of trie walks.
pub fn bidirectional_max_match(input: &[u8], trie: &DATrie, result: &mut Vec<Range<usize>>) {
    if input.is_empty() {
        return;
    }
    let table = MatchTable::build(input, trie, true);

    let first = result.len();
    table.forward(input, result);
    let forward_singles = count_single_char_words(input, &result[first..]);

    let mut reverse_result = Vec::new();
    table.reverse(input, &mut reverse_result);
    let reverse_singles = count_single_char_words(input, &reverse_result);

    if reverse_singles < forward_singles {
        result.truncate(first);
        result.extend(reverse_result);
    }
    // Forward wins on tie (already in `result`).
}

/// Count the number of segments that span exactly one UTF-8 character.
fn count_single_char_words(input: &[u8], segments: &[Range<usize>]) -> usize {
    segments
        .iter()
        .filter(|r| {
            let span = &input[r.start..r.end];
            // A single UTF-8 character has length equal to its lead byte's encoding.
            span.len() == utf8_char_len(span[0])
        })
        .count()
}

/// Determine the byte length of a UTF-8 character from its lead byte.
#[inline]
fn utf8_char_len(lead: u8) -> usize {
    match lead {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-element range vector, to check that results are appended.
    #[allow(clippy::single_range_in_vec_init)]
    fn sentinel_vec() -> Vec<Range<usize>> {
        vec![usize::MAX..usize::MAX]
    }

    // ---- forward_max_match ----

    #[test]
    fn forward_empty_input() {
        let trie = DATrie::empty();
        let mut result = Vec::new();
        forward_max_match(b"", &trie, &mut result);
        assert!(result.is_empty());
    }

    #[test]
    fn forward_no_matches_emits_single_chars() {
        let trie = DATrie::empty();
        let input = "我们".as_bytes();
        let mut result = Vec::new();
        forward_max_match(input, &trie, &mut result);

        // Two CJK characters, each 3 bytes.
        assert_eq!(result, vec![0..3, 3..6]);
    }

    #[test]
    fn forward_exact_matches() {
        // Trie has "我们" (6 bytes) and "喜欢" (6 bytes).
        let trie = DATrie::from_test_entries(&[("我们", 0), ("喜欢", 1)]);
        let input = "我们喜欢".as_bytes(); // 12 bytes
        let mut result = Vec::new();
        forward_max_match(input, &trie, &mut result);

        assert_eq!(result, vec![0..6, 6..12]);
    }

    #[test]
    fn forward_prefers_longest_match() {
        // Trie has "北" (3 bytes), "北京" (6 bytes), "北京烤鸭" (12 bytes).
        let trie = DATrie::from_test_entries(&[("北", 0), ("北京", 1), ("北京烤鸭", 2)]);
        let input = "北京烤鸭".as_bytes(); // 12 bytes
        let mut result = Vec::new();
        forward_max_match(input, &trie, &mut result);

        // Should greedily match "北京烤鸭" as one word.
        assert_eq!(result, vec![0..12]);
    }

    #[test]
    fn forward_mixed_matches_and_singles() {
        // Trie has "我们" but not "喜" or "欢".
        let trie = DATrie::from_test_entries(&[("我们", 0)]);
        let input = "我们喜欢".as_bytes();
        let mut result = Vec::new();
        forward_max_match(input, &trie, &mut result);

        // "我们" matches, then "喜" and "欢" are singles.
        assert_eq!(result, vec![0..6, 6..9, 9..12]);
    }

    #[test]
    fn forward_ascii_input() {
        let trie = DATrie::empty();
        let input = b"abc";
        let mut result = Vec::new();
        forward_max_match(input, &trie, &mut result);

        assert_eq!(result, vec![0..1, 1..2, 2..3]);
    }

    // ---- reverse_max_match ----

    #[test]
    fn reverse_empty_input() {
        let trie = DATrie::empty();
        let mut result = Vec::new();
        reverse_max_match(b"", &trie, &mut result);
        assert!(result.is_empty());
    }

    #[test]
    fn reverse_no_matches_emits_single_chars() {
        let trie = DATrie::empty();
        let input = "我们".as_bytes();
        let mut result = Vec::new();
        reverse_max_match(input, &trie, &mut result);

        assert_eq!(result, vec![0..3, 3..6]);
    }

    #[test]
    fn reverse_exact_matches() {
        let trie = DATrie::from_test_entries(&[("我们", 0), ("喜欢", 1)]);
        let input = "我们喜欢".as_bytes();
        let mut result = Vec::new();
        reverse_max_match(input, &trie, &mut result);

        assert_eq!(result, vec![0..6, 6..12]);
    }

    #[test]
    fn reverse_differs_from_forward() {
        // Classic example where forward and reverse disagree:
        // Trie: "研究", "研究生", "生命", "命"
        //
        // Forward: "研究生" + "命"    (greedy from left)
        // Reverse: "研究" + "生命"    (greedy from right)
        let trie = DATrie::from_test_entries(&[("研究", 0), ("研究生", 1), ("生命", 2), ("命", 3)]);
        let input = "研究生命".as_bytes(); // 12 bytes

        let mut fwd = Vec::new();
        forward_max_match(input, &trie, &mut fwd);
        // Forward: "研究生" (0..9) + "命" (9..12)
        assert_eq!(fwd, vec![0..9, 9..12]);

        let mut rev = Vec::new();
        reverse_max_match(input, &trie, &mut rev);
        // Reverse: "研究" (0..6) + "生命" (6..12)
        assert_eq!(rev, vec![0..6, 6..12]);
    }

    // ---- bidirectional_max_match ----

    #[test]
    fn bidi_empty_input() {
        let trie = DATrie::empty();
        let mut result = Vec::new();
        bidirectional_max_match(b"", &trie, &mut result);
        assert!(result.is_empty());
    }

    #[test]
    fn bidi_picks_fewer_singles() {
        // "研究生命": forward = "研究生" + "命" (1 single),
        //            reverse = "研究" + "生命" (0 singles).
        // Bidi should pick reverse.
        let trie = DATrie::from_test_entries(&[("研究", 0), ("研究生", 1), ("生命", 2), ("命", 3)]);
        let input = "研究生命".as_bytes();

        let mut result = Vec::new();
        bidirectional_max_match(input, &trie, &mut result);

        // Reverse has 0 singles vs forward's 1 single.
        assert_eq!(result, vec![0..6, 6..12]);
    }

    #[test]
    fn bidi_forward_wins_on_tie() {
        // When both directions produce the same number of singles,
        // forward is preferred.
        let trie = DATrie::from_test_entries(&[("我们", 0)]);
        let input = "我们".as_bytes();

        let mut result = Vec::new();
        bidirectional_max_match(input, &trie, &mut result);

        // Both forward and reverse produce "我们" -- no singles, tie.
        // Forward wins on tie.
        assert_eq!(result, vec![0..6]);
    }

    // ---- count_single_char_words ----

    #[test]
    fn count_singles_all_multi() {
        let input = "我们喜欢".as_bytes();
        let segments = vec![0..6, 6..12];
        assert_eq!(count_single_char_words(input, &segments), 0);
    }

    #[test]
    fn count_singles_all_single() {
        let input = "我们".as_bytes();
        let segments = vec![0..3, 3..6];
        assert_eq!(count_single_char_words(input, &segments), 2);
    }

    #[test]
    fn count_singles_mixed() {
        let input = "我们喜".as_bytes();
        let segments = vec![0..6, 6..9]; // "我们" (multi) + "喜" (single)
        assert_eq!(count_single_char_words(input, &segments), 1);
    }

    #[test]
    fn count_singles_ascii() {
        let input = b"abc";
        let segments = vec![0..1, 1..2, 2..3];
        assert_eq!(count_single_char_words(input, &segments), 3);
    }

    // ---- reference implementations (pre-optimisation algorithms) ----

    /// Collect the byte offset of each character start position in `input`.
    fn char_start_positions(input: &[u8]) -> Vec<usize> {
        let mut positions = Vec::with_capacity(input.len() / 3 + 1);
        let mut pos = 0;
        while pos < input.len() {
            positions.push(pos);
            pos += utf8_char_len(input[pos]);
        }
        positions
    }

    /// The original reverse max-match: up to 20 `longest_prefix_match` walks
    /// per output word. Kept as the oracle for the single-walk rewrite.
    fn reverse_reference(input: &[u8], trie: &DATrie, result: &mut Vec<Range<usize>>) {
        let len = input.len();
        if len == 0 {
            return;
        }
        let char_starts = char_start_positions(input);
        let num_chars = char_starts.len();
        let mut segments: Vec<Range<usize>> = Vec::new();
        let mut end_char_idx = num_chars;
        while end_char_idx > 0 {
            let end_byte = if end_char_idx < num_chars {
                char_starts[end_char_idx]
            } else {
                len
            };
            let mut best_start_char_idx = end_char_idx - 1;
            let mut best_len = 0;
            let lookback = end_char_idx.saturating_sub(20);
            for start_char_idx in (lookback..end_char_idx).rev() {
                let start_byte = char_starts[start_char_idx];
                let candidate = &input[start_byte..end_byte];
                if let Some((matched_len, _)) = trie.longest_prefix_match(candidate)
                    && matched_len == candidate.len()
                    && matched_len > best_len
                {
                    best_len = matched_len;
                    best_start_char_idx = start_char_idx;
                }
            }
            if best_len > 0 {
                let start_byte = char_starts[best_start_char_idx];
                segments.push(start_byte..start_byte + best_len);
                end_char_idx = best_start_char_idx;
            } else {
                let start_byte = char_starts[end_char_idx - 1];
                segments.push(start_byte..start_byte + utf8_char_len(input[start_byte]));
                end_char_idx -= 1;
            }
        }
        segments.reverse();
        result.extend(segments);
    }

    fn bidi_reference(input: &[u8], trie: &DATrie) -> Vec<Range<usize>> {
        let mut f = Vec::new();
        forward_max_match(input, trie, &mut f);
        let mut r = Vec::new();
        reverse_reference(input, trie, &mut r);
        if count_single_char_words(input, &r) < count_single_char_words(input, &f) {
            r
        } else {
            f
        }
    }

    /// Deterministic xorshift so the test needs no extra dependency.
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

    /// Random inputs over a tiny alphabet against a trie with overlapping,
    /// nested, NUL-adjacent and over-long (> 20 char) keys: the single-walk
    /// reverse and bidirectional results must equal the original algorithms.
    #[test]
    fn reverse_and_bidi_match_reference_randomized() {
        let alphabet = ["研", "究", "生", "命", "a", "b", "\0", "é", "𠀀"];
        let long_a: String = "a".repeat(21);
        let long_b: String = "ab".repeat(12);
        let twenty: String = "b".repeat(20);
        let keys: Vec<&str> = vec![
            "研究",
            "研究生",
            "生命",
            "命",
            "究生命",
            "研究生命",
            "a",
            "ab",
            "aba",
            "b",
            "é研",
            "𠀀a",
            &long_a,
            &long_b,
            &twenty,
            "生",
        ];
        let entries: Vec<(&str, u32)> = keys.iter().map(|&k| (k, 1)).collect();
        let trie = DATrie::from_test_entries(&entries);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..4000 {
            let n = rng.below(60);
            let mut s = String::new();
            for _ in 0..n {
                // Bias towards long runs of 'a'/'b' to exercise the window.
                let pick = if rng.below(4) == 0 {
                    rng.below(alphabet.len())
                } else {
                    4 + rng.below(2)
                };
                s.push_str(alphabet[pick]);
            }
            let input = s.as_bytes();

            let mut expected = Vec::new();
            reverse_reference(input, &trie, &mut expected);
            let mut got = sentinel_vec(); // results must be appended
            reverse_max_match(input, &trie, &mut got);
            assert_eq!(&got[1..], &expected[..], "reverse mismatch on {s:?}");

            let expected = bidi_reference(input, &trie);
            let mut got = sentinel_vec();
            bidirectional_max_match(input, &trie, &mut got);
            assert_eq!(&got[1..], &expected[..], "bidi mismatch on {s:?}");
        }
    }

    #[test]
    fn reverse_window_is_twenty_chars() {
        let key20 = "b".repeat(20);
        let key21 = "b".repeat(21);
        let trie = DATrie::from_test_entries(&[(&key20, 1), (&key21, 1)]);
        let input = "b".repeat(21);
        let mut got = Vec::new();
        reverse_max_match(input.as_bytes(), &trie, &mut got);
        // The 21-char key is outside the lookback window.
        assert_eq!(got, vec![0..1, 1..21]);
        let mut got = Vec::new();
        forward_max_match(input.as_bytes(), &trie, &mut got);
        assert_eq!(got, vec![0..21]);
    }

    // ---- char_start_positions ----

    #[test]
    fn char_starts_cjk() {
        let input = "我们".as_bytes();
        let starts = char_start_positions(input);
        assert_eq!(starts, vec![0, 3]);
    }

    #[test]
    fn char_starts_ascii() {
        let starts = char_start_positions(b"abc");
        assert_eq!(starts, vec![0, 1, 2]);
    }

    #[test]
    fn char_starts_empty() {
        let starts = char_start_positions(b"");
        assert!(starts.is_empty());
    }

    #[test]
    fn char_starts_mixed() {
        let input = "a中b".as_bytes(); // 1 + 3 + 1
        let starts = char_start_positions(input);
        assert_eq!(starts, vec![0, 1, 4]);
    }

    // ---- utf8_char_len ----

    #[test]
    fn utf8_len_ascii() {
        assert_eq!(utf8_char_len(b'A'), 1);
    }

    #[test]
    fn utf8_len_two_byte() {
        assert_eq!(utf8_char_len(0xC3), 2);
    }

    #[test]
    fn utf8_len_three_byte() {
        assert_eq!(utf8_char_len(0xE4), 3);
    }

    #[test]
    fn utf8_len_four_byte() {
        assert_eq!(utf8_char_len(0xF0), 4);
    }
}
