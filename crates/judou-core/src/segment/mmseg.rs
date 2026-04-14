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
pub fn forward_max_match(
    input: &[u8],
    trie: &DATrie,
    result: &mut Vec<Range<usize>>,
) {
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

/// Reverse maximum match segmentation.
///
/// Scans the input right-to-left, greedily matching the longest
/// suffix that starts a dictionary word. Since the trie is keyed on
/// forward byte sequences, we try `longest_prefix_match` at each
/// candidate start position, working backwards.
///
/// Results are produced in left-to-right order (reversed after scan).
pub fn reverse_max_match(
    input: &[u8],
    trie: &DATrie,
    result: &mut Vec<Range<usize>>,
) {
    let len = input.len();
    if len == 0 {
        return;
    }

    // Collect character start positions.
    let char_starts = char_start_positions(input);
    let num_chars = char_starts.len();

    // Work backwards through character positions.
    let mut segments: Vec<Range<usize>> = Vec::new();
    let mut end_char_idx = num_chars; // exclusive

    while end_char_idx > 0 {
        let end_byte = if end_char_idx < num_chars {
            char_starts[end_char_idx]
        } else {
            len
        };

        let mut best_start_char_idx = end_char_idx - 1;
        let mut best_len = 0;

        // Try starting at progressively earlier positions.
        for start_char_idx in (0..end_char_idx).rev() {
            let start_byte = char_starts[start_char_idx];
            let candidate = &input[start_byte..end_byte];

            if let Some((matched_len, _value)) = trie.longest_prefix_match(candidate) {
                if matched_len == candidate.len() {
                    // Full match of this candidate span.
                    if matched_len > best_len {
                        best_len = matched_len;
                        best_start_char_idx = start_char_idx;
                    }
                }
            }
        }

        if best_len > 0 {
            let start_byte = char_starts[best_start_char_idx];
            segments.push(start_byte..start_byte + best_len);
            end_char_idx = best_start_char_idx;
        } else {
            // No match: emit one character at end_char_idx - 1.
            let start_byte = char_starts[end_char_idx - 1];
            let ch_len = utf8_char_len(input[start_byte]);
            segments.push(start_byte..start_byte + ch_len);
            end_char_idx -= 1;
        }
    }

    // Reverse to get left-to-right order.
    segments.reverse();
    result.extend(segments);
}

/// Bidirectional maximum match segmentation.
///
/// Runs both forward and reverse max-match, then picks the result
/// with fewer single-character words. On tie, picks the forward result.
pub fn bidirectional_max_match(
    input: &[u8],
    trie: &DATrie,
    result: &mut Vec<Range<usize>>,
) {
    let mut forward_result = Vec::new();
    forward_max_match(input, trie, &mut forward_result);

    let mut reverse_result = Vec::new();
    reverse_max_match(input, trie, &mut reverse_result);

    let forward_singles = count_single_char_words(input, &forward_result);
    let reverse_singles = count_single_char_words(input, &reverse_result);

    if reverse_singles < forward_singles {
        result.extend(reverse_result);
    } else {
        // Forward wins on tie.
        result.extend(forward_result);
    }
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
        let trie = DATrie::from_test_entries(&[
            ("我们", 0),
            ("喜欢", 1),
        ]);
        let input = "我们喜欢".as_bytes(); // 12 bytes
        let mut result = Vec::new();
        forward_max_match(input, &trie, &mut result);

        assert_eq!(result, vec![0..6, 6..12]);
    }

    #[test]
    fn forward_prefers_longest_match() {
        // Trie has "北" (3 bytes), "北京" (6 bytes), "北京烤鸭" (12 bytes).
        let trie = DATrie::from_test_entries(&[
            ("北", 0),
            ("北京", 1),
            ("北京烤鸭", 2),
        ]);
        let input = "北京烤鸭".as_bytes(); // 12 bytes
        let mut result = Vec::new();
        forward_max_match(input, &trie, &mut result);

        // Should greedily match "北京烤鸭" as one word.
        assert_eq!(result, vec![0..12]);
    }

    #[test]
    fn forward_mixed_matches_and_singles() {
        // Trie has "我们" but not "喜" or "欢".
        let trie = DATrie::from_test_entries(&[
            ("我们", 0),
        ]);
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
        let trie = DATrie::from_test_entries(&[
            ("我们", 0),
            ("喜欢", 1),
        ]);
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
        let trie = DATrie::from_test_entries(&[
            ("研究", 0),
            ("研究生", 1),
            ("生命", 2),
            ("命", 3),
        ]);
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
        let trie = DATrie::from_test_entries(&[
            ("研究", 0),
            ("研究生", 1),
            ("生命", 2),
            ("命", 3),
        ]);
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
        let trie = DATrie::from_test_entries(&[
            ("我们", 0),
        ]);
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
