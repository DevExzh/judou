//! Sanity checks for the shared bench/test corpus generator
//! (`benches/support/corpus.rs`).

#[path = "../benches/support/corpus.rs"]
mod corpus;

use std::collections::HashSet;

const SIZE: usize = 64 * 1024;

#[test]
fn real_text_is_deterministic_and_prefix_stable() {
    let a = corpus::real_text(SIZE);
    assert!(a.len() >= SIZE && a.len() < SIZE + 64, "len {}", a.len());
    assert_eq!(a, corpus::real_text(SIZE));
    let small = corpus::real_text(SIZE / 4);
    assert!(a.starts_with(&small), "smaller target must yield a prefix");
}

#[test]
fn real_text_is_cjk_only_and_not_periodic() {
    let text = corpus::real_text(SIZE);
    assert!(
        text.chars()
            .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || "，。；！？、\n".contains(c)),
        "real_text must contain only CJK ideographs, CJK punctuation and newlines"
    );
    // A periodic input repeats its lines; running text does not.
    let lines: Vec<&str> = text.lines().collect();
    let distinct: HashSet<&str> = lines.iter().copied().collect();
    assert!(lines.len() > 10);
    assert_eq!(distinct.len(), lines.len());
    // Many distinct characters (the repeated bench seed has 19).
    let chars: HashSet<char> = text.chars().collect();
    assert!(chars.len() > 2000, "only {} distinct chars", chars.len());
}

#[test]
fn real_mixed_text_mixes_ascii() {
    let text = corpus::real_mixed_text(SIZE);
    assert!(text.len() >= SIZE);
    assert_eq!(text, corpus::real_mixed_text(SIZE));
    let ascii = text.bytes().filter(u8::is_ascii_alphanumeric).count();
    assert!(
        ascii * 50 > text.len(),
        "too little ASCII: {ascii} of {}",
        text.len()
    );
    assert!(text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)));
}
