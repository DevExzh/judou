// crates/judou-core/src/convert/chain.rs

//! `ConvertChain`: stack multiple conversion steps in sequence.
//!
//! Each step is a `(flat_table, phrase_trie, string_table)` tuple. The
//! output of step N becomes the input of step N+1. Ping-pong buffers
//! avoid redundant allocations.

use crate::trie::DATrie;

use super::Tables;

/// A single conversion step: flat table + phrase trie + string table.
pub struct ConvertStep<'a> {
    tables: Tables<'a>,
}

impl<'a> ConvertStep<'a> {
    /// Create a new conversion step.
    ///
    /// This pre-encodes `flat_table` to UTF-8 (one 84 KB allocation and a
    /// pass over the table, tens of microseconds), so build a step once and
    /// reuse it. [`ConvertStep::for_direction`] over a `'static` dictionary
    /// shares a process-wide encoded table instead.
    pub fn new(
        flat_table: &'a [u32; 0x5200],
        phrase_trie: &'a DATrie<'static>,
        string_table: &'a [u8],
    ) -> Self {
        Self::from_tables(Tables::new(flat_table, phrase_trie, string_table))
    }

    pub(super) fn from_tables(tables: Tables<'a>) -> Self {
        Self { tables }
    }

    /// Run this step: read from `input`, write into `output`.
    fn apply(&self, input: &str, output: &mut String) {
        self.tables.convert_into::<true>(input, output);
    }
}

/// A chain of conversion steps executed sequentially.
///
/// The output of each step becomes the input of the next. Uses ping-pong
/// buffers to avoid extra allocations.
pub struct ConvertChain<'a> {
    steps: Vec<ConvertStep<'a>>,
}

impl<'a> ConvertChain<'a> {
    /// Create a new empty chain.
    pub fn new() -> Self {
        Self { steps: Vec::new() }
    }

    /// Add a conversion step to the chain.
    pub fn push(&mut self, step: ConvertStep<'a>) {
        self.steps.push(step);
    }

    /// Run all steps in sequence. Returns the final converted string.
    pub fn convert(&self, input: &str) -> String {
        if self.steps.is_empty() {
            return input.to_owned();
        }

        if self.steps.len() == 1 {
            let mut output = String::with_capacity(input.len());
            self.steps[0].apply(input, &mut output);
            return output;
        }

        // Ping-pong buffers for multi-step chains.
        let mut buf_a = String::with_capacity(input.len());
        let mut buf_b = String::with_capacity(input.len());

        // First step reads from `input`.
        self.steps[0].apply(input, &mut buf_a);

        // Remaining steps alternate between the two buffers.
        for (i, step) in self.steps.iter().enumerate().skip(1) {
            if !i.is_multiple_of(2) {
                // Read from buf_a, write to buf_b
                buf_b.clear();
                step.apply(&buf_a, &mut buf_b);
            } else {
                // Read from buf_b, write to buf_a
                buf_a.clear();
                step.apply(&buf_b, &mut buf_a);
            }
        }

        // Return whichever buffer was last written to.
        // After step 0: result in buf_a (i=0, which is even)
        // After step 1: result in buf_b (i=1, which is odd)
        // After step 2: result in buf_a (i=2, which is even)
        // Pattern: last step index determines which buffer.
        let last_idx = self.steps.len() - 1;
        if last_idx.is_multiple_of(2) {
            buf_a
        } else {
            buf_b
        }
    }
}

impl<'a> Default for ConvertChain<'a> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::{CJK_BASE, IDENTITY};

    const TABLE_LEN: usize = 0x5200;
    const PHRASE_DEP: u32 = crate::convert::PHRASE_FLAG;

    fn make_test_table(mappings: &[(char, u32)]) -> [u32; TABLE_LEN] {
        let mut table = [IDENTITY; TABLE_LEN];
        for &(ch, val) in mappings {
            let idx = (ch as u32 - CJK_BASE) as usize;
            table[idx] = val;
        }
        table
    }

    /// Build a string table and a phrase trie from `(from, to)` pairs.
    ///
    /// Returns `(trie, string_table_bytes)`. The trie is leaked for `'static`.
    fn build_test_phrase_data(pairs: &[(&str, &str)]) -> (DATrie<'static>, Vec<u8>) {
        use crate::trie::build::{build_datrie, serialize_trie};

        let mut string_table: Vec<u8> = Vec::new();
        let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        for &(from, to) in pairs {
            let offset = string_table.len() as u32;
            let to_bytes = to.as_bytes();
            string_table.extend_from_slice(&(to_bytes.len() as u16).to_le_bytes());
            string_table.extend_from_slice(to_bytes);

            entries.push((from.as_bytes().to_vec(), offset.to_le_bytes().to_vec()));
        }

        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let trie_data = build_datrie(&entries);
        let blob = serialize_trie(&trie_data);
        let leaked: &'static [u8] = Box::leak(blob.into_boxed_slice());
        let trie = DATrie::from_bytes(leaked).expect("test trie blob should be valid");

        (trie, string_table)
    }

    #[test]
    fn empty_chain_returns_input_unchanged() {
        let chain = ConvertChain::new();
        assert_eq!(chain.convert("Hello 世界"), "Hello 世界");
    }

    #[test]
    fn single_step_chain_with_char_mapping() {
        let table = make_test_table(&[('國', '国' as u32)]);
        let trie = DATrie::empty();
        let string_table: Vec<u8> = Vec::new();

        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::new(&table, &trie, &string_table));

        assert_eq!(chain.convert("中國人民"), "中国人民");
    }

    #[test]
    fn single_step_chain_with_phrase() {
        // Mark '記' and '憶' and '體' as PHRASE_FLAG
        let table = make_test_table(&[('記', PHRASE_DEP), ('憶', PHRASE_DEP), ('體', PHRASE_DEP)]);

        let (trie, string_table) = build_test_phrase_data(&[("記憶體", "内存")]);

        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::new(&table, &trie, &string_table));

        assert_eq!(chain.convert("記憶體"), "内存");
    }

    #[test]
    fn two_step_chain() {
        // Step 1: map 國→国
        let table1 = make_test_table(&[('國', '国' as u32)]);
        let trie1 = DATrie::empty();
        let st1: Vec<u8> = Vec::new();

        // Step 2: map 国→國 (reverse)
        let table2 = make_test_table(&[('国', '國' as u32)]);
        let trie2 = DATrie::empty();
        let st2: Vec<u8> = Vec::new();

        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::new(&table1, &trie1, &st1));
        chain.push(ConvertStep::new(&table2, &trie2, &st2));

        // 國→国 (step 1) → 國 (step 2)
        assert_eq!(chain.convert("國"), "國");
    }

    #[test]
    fn three_step_chain() {
        // Step 1: 國→国
        let table1 = make_test_table(&[('國', '国' as u32)]);
        let trie1 = DATrie::empty();
        let st1: Vec<u8> = Vec::new();

        // Step 2: 国→囯 (U+56EF)
        let table2 = make_test_table(&[('国', '囯' as u32)]);
        let trie2 = DATrie::empty();
        let st2: Vec<u8> = Vec::new();

        // Step 3: 囯→圀 (U+5700)
        let table3 = make_test_table(&[('囯', '圀' as u32)]);
        let trie3 = DATrie::empty();
        let st3: Vec<u8> = Vec::new();

        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::new(&table1, &trie1, &st1));
        chain.push(ConvertStep::new(&table2, &trie2, &st2));
        chain.push(ConvertStep::new(&table3, &trie3, &st3));

        assert_eq!(chain.convert("國"), "圀");
    }

    #[test]
    fn chain_default() {
        let chain = ConvertChain::default();
        assert_eq!(chain.convert("test"), "test");
    }

    #[test]
    fn step_phrase_fallback_when_no_match() {
        // Mark '記' as PHRASE_FLAG but provide no trie entry matching it
        let table = make_test_table(&[('記', PHRASE_DEP)]);
        let trie = DATrie::empty();
        let string_table: Vec<u8> = Vec::new();

        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::new(&table, &trie, &string_table));

        // Should fall back to pushing the char unchanged
        assert_eq!(chain.convert("記"), "記");
    }

    #[test]
    fn step_mixed_phrase_and_char() {
        let table = make_test_table(&[
            ('記', PHRASE_DEP),
            ('憶', PHRASE_DEP),
            ('體', PHRASE_DEP),
            ('國', '国' as u32),
        ]);

        let (trie, string_table) = build_test_phrase_data(&[("記憶體", "内存")]);

        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::new(&table, &trie, &string_table));

        assert_eq!(chain.convert("中國的記憶體"), "中国的内存");
    }

    /// Regression: a caller-supplied trie key that ends inside a character
    /// must not move the input cursor off a char boundary (that produced an
    /// invalid UTF-8 `String`). The match is ignored and the character-level
    /// fallback applies.
    #[test]
    fn phrase_key_ending_mid_char_is_ignored() {
        use crate::trie::build::{build_datrie, serialize_trie};

        let mut table = Box::new([0u32; TABLE_LEN]);
        table[('記' as u32 - CJK_BASE) as usize] = PHRASE_DEP;
        let st: &'static [u8] = Box::leak(vec![1, 0, b'X'].into_boxed_slice());
        let key = "記".as_bytes()[..2].to_vec(); // truncated E8 A8
        let blob = serialize_trie(&build_datrie(&[(key, 0u32.to_le_bytes().to_vec())]));
        let trie: &'static DATrie<'static> = Box::leak(Box::new(
            DATrie::from_bytes(Box::leak(blob.into_boxed_slice())).unwrap(),
        ));
        let mut chain = ConvertChain::new();
        chain.push(ConvertStep::new(Box::leak(table), trie, st));
        for input in ["記ab", "記", "a記記b", &"記".repeat(40)] {
            let out = chain.convert(input);
            assert!(std::str::from_utf8(out.as_bytes()).is_ok());
            assert_eq!(out, input);
        }
    }
}
