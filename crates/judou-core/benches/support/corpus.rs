//! Deterministic, non-repetitive "real text" corpus shared by the
//! benches, integration tests and examples of `judou-core`.
//!
//! The classic bench inputs repeat a 20-150 byte seed up to 1 MiB, so every
//! trie node they touch stays resident in L1/L2 and the measured throughput
//! is 2.5-4x higher than on running text. This module produces text whose
//! word distribution follows the segmentation dictionary instead:
//!
//! * words are drawn by frequency (unigram model) from
//!   `data/segment/dict.txt`, restricted to entries made only of CJK
//!   Unified Ideographs (U+4E00..=U+9FFF);
//! * a CJK punctuation mark follows roughly one word in twelve, and a
//!   newline follows every 400th word;
//! * the PRNG is a fixed-seed xorshift64, so the output is byte-for-byte
//!   reproducible on every platform.
//!
//! [`real_text`] is the canonical corpus. Its 1 MiB output is the `real`
//! input of the criterion benches and the profiling driver
//! (`examples/prof.rs`), and a shorter prefix of it is the `real` input of
//! `tests/golden_outputs.rs`, so **do not change the algorithm** (or the
//! seed) without regenerating the golden fixture and the saved criterion
//! baselines.
//!
//! [`real_mixed_text`] draws from the same model with a different seed and
//! additionally mixes in ASCII words, numbers, identifiers and URLs.
//!
//! Smaller targets yield a prefix of the larger output (generation stops
//! after the first word that reaches the target), so a test can use a
//! 32 KiB slice of exactly the text the benches run on.
//!
//! Include it with
//! `#[path = "<relative path to>/benches/support/corpus.rs"] mod corpus;`.
//! The file lives under `benches/support/`, which Cargo does not
//! auto-discover as a bench target.

// Each includer uses a different subset of the helpers.
#![allow(dead_code)]

use std::sync::OnceLock;

/// Size of the standard bench corpus: 1 MiB.
pub const TARGET_BYTES: usize = 1 << 20;

/// Path of the segmentation dictionary the words are sampled from.
const DICT_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/segment/dict.txt");

/// Path of the OpenCC-derived Simplified-to-Traditional character table.
const ST_CHARS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/convert/st_chars.txt"
);

/// Seed of the canonical [`real_text`] stream.
const REAL_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// Seed of the [`real_mixed_text`] stream.
const MIXED_SEED: u64 = 0xD1B5_4A32_D192_ED03;

/// CJK punctuation; `，` is listed twice so it is the most frequent mark.
const PUNCT: [&str; 7] = ["，", "。", "，", "；", "！", "？", "、"];

/// ASCII tokens mixed into [`real_mixed_text`]: English words, numbers,
/// versions, identifiers, a URL and an email address.
const ASCII_TOKENS: [&str; 16] = [
    "the",
    "Rust",
    "API",
    "HTTP/2",
    "2024",
    "3.14",
    "100%",
    "v0.3.1",
    "C++",
    "iPhone",
    "GPU",
    "snake_case",
    "OpenCC",
    "https://example.com/a?b=1",
    "user@example.org",
    "COVID-19",
];

/// Frequency-weighted word list parsed from the dictionary.
struct Lexicon {
    words: Vec<String>,
    /// `cumulative[i]` is the sum of the frequencies of `words[..=i]`.
    cumulative: Vec<u64>,
    total: u64,
}

impl Lexicon {
    fn global() -> &'static Self {
        static LEXICON: OnceLock<Lexicon> = OnceLock::new();
        LEXICON.get_or_init(Self::load)
    }

    fn load() -> Self {
        let dict = std::fs::read_to_string(DICT_PATH)
            .unwrap_or_else(|e| panic!("cannot read {DICT_PATH}: {e}"));
        let mut words = Vec::new();
        let mut cumulative = Vec::new();
        let mut total = 0u64;
        for line in dict.lines() {
            let mut fields = line.split_whitespace();
            let (Some(word), Some(freq)) = (fields.next(), fields.next()) else {
                continue;
            };
            if !word.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
                continue;
            }
            total += freq.parse::<u64>().unwrap_or(1);
            words.push(word.to_owned());
            cumulative.push(total);
        }
        assert!(total > 0, "{DICT_PATH} contains no CJK words");
        Self {
            words,
            cumulative,
            total,
        }
    }

    /// Picks a word with probability proportional to its frequency.
    fn sample(&self, rng: &mut XorShift64) -> &str {
        let r = rng.next_u64() % self.total;
        let i = self.cumulative.partition_point(|&c| c <= r);
        &self.words[i]
    }
}

/// Marsaglia xorshift64 (13, 7, 17). Not for anything but test data.
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Canonical non-repetitive Simplified Chinese text of at least
/// `min_bytes` bytes (CJK words, CJK punctuation and newlines only).
///
/// `real_text(TARGET_BYTES)` is the `real` corpus of the benches, the
/// profiling driver and the golden-output test.
pub fn real_text(min_bytes: usize) -> String {
    let lexicon = Lexicon::global();
    let mut rng = XorShift64(REAL_SEED);
    let mut out = String::with_capacity(min_bytes + 64);
    let mut words = 0usize;
    // The draw order (word, punctuation coin, punctuation choice) is part
    // of the corpus definition; keep it.
    while out.len() < min_bytes {
        out.push_str(lexicon.sample(&mut rng));
        words += 1;
        if rng.next_u64().is_multiple_of(12) {
            out.push_str(PUNCT[rng.below(PUNCT.len())]);
        }
        if words.is_multiple_of(400) {
            out.push('\n');
        }
    }
    out
}

/// Like [`real_text`] (different seed) but with ASCII mixed in: about one
/// token in eight is an ASCII word, number, identifier or URL, separated
/// from its CJK neighbours by a space half of the time, and some sentences
/// end in ASCII punctuation.
pub fn real_mixed_text(min_bytes: usize) -> String {
    let lexicon = Lexicon::global();
    let mut rng = XorShift64(MIXED_SEED);
    let mut out = String::with_capacity(min_bytes + 64);
    let mut words = 0usize;
    while out.len() < min_bytes {
        if rng.next_u64().is_multiple_of(8) {
            let spaced = rng.next_u64().is_multiple_of(2);
            if spaced {
                out.push(' ');
            }
            out.push_str(ASCII_TOKENS[rng.below(ASCII_TOKENS.len())]);
            if spaced {
                out.push(' ');
            }
        } else {
            out.push_str(lexicon.sample(&mut rng));
        }
        words += 1;
        match rng.next_u64() % 24 {
            0 | 1 => out.push_str(PUNCT[rng.below(PUNCT.len())]),
            2 => out.push_str(". "),
            3 => out.push_str(", "),
            _ => {},
        }
        if words.is_multiple_of(400) {
            out.push('\n');
        }
    }
    out
}

/// Traditional-script version of `text` built without the library: every
/// character with an entry in `data/convert/st_chars.txt` is replaced by
/// its first listed Traditional form (no phrase table). The result is
/// plausible Traditional text whose generation cannot drift with
/// `to_traditional`, used as T->S test input.
pub fn naive_traditional(text: &str) -> String {
    static TABLE: OnceLock<std::collections::HashMap<char, String>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let data = std::fs::read_to_string(ST_CHARS_PATH)
            .unwrap_or_else(|e| panic!("cannot read {ST_CHARS_PATH}: {e}"));
        data.lines()
            .filter_map(|line| {
                let mut fields = line.split_whitespace();
                let mut from = fields.next()?.chars();
                let (Some(c), None) = (from.next(), from.next()) else {
                    return None;
                };
                Some((c, fields.next()?.to_owned()))
            })
            .collect()
    });
    let mut out = String::with_capacity(text.len() + text.len() / 8);
    for c in text.chars() {
        match table.get(&c) {
            Some(t) => out.push_str(t),
            None => out.push(c),
        }
    }
    out
}
