//! Stage 2 (spec §12): scalar direct-gather hot loop for Plain.
//!
//! Consumes the three baked tables emitted by `build.rs`:
//! `PLAIN_PTR_BY_CP`, `PLAIN_LEN_BY_CP`, `PLAIN_STRING_POOL`. Outer-layer
//! structure mirrors `tonemark_borrowed.rs` (ASCII fast-skip via
//! `simd::ascii_skip`, CJK-run gather); inner layer is scalar pending
//! the Stage 3 SIMD pipeline.
//!
//! Sandhi is skipped outright: spec §6.3 invariant 5 guarantees Plain
//! is sandhi-invariant, enforced at build time in `write_plain_tables`.

use super::plain_tables::{PLAIN_LEN_BY_CP, PLAIN_PTR_BY_CP, PLAIN_STRING_POOL};

use super::format::format_syllable_with;
use super::{
    CJK_BASE, CJK_LIMIT, POLYPHONIC, PinyinConverter, PinyinOptions, PinyinStyle, SANDHI_SENTINEL,
};
use crate::dict::DictData;
use std::borrow::Cow;

/// Resolve one concrete (non-POLYPHONIC) syllable index to its Plain
/// form. Used by the phrase-trie match block and the polyphone slow
/// path, where we have the resolved idx but not its codepoint — so we
/// can't direct-index into `PLAIN_PTR_BY_CP`. `syllables_plain()` is
/// the syllable-indexed parallel of `PLAIN_STRING_POOL` (same baked
/// strings) so the returned `Cow::Borrowed` points at the static
/// dictionary blob, matching the monophonic lane's borrowedness
/// contract (tests/pinyin_ref.rs::plain_syllables_borrow_from_baked_table).
#[inline]
fn plain_for_idx(_conv: &PinyinConverter<'_>, idx: u16) -> Cow<'static, str> {
    let table = DictData::global().syllables_plain();
    match table.get(idx as usize) {
        Some(&s) => Cow::Borrowed(s),
        None => Cow::Owned(format_syllable_with(
            "?",
            &PinyinOptions::with_style(PinyinStyle::Plain),
        )),
    }
}

/// Emit Plain syllables for a run of resolved phrase-trie indices,
/// read directly from the trie's value-region byte slice (two LE bytes
/// per `u16`). Shared between the longest-prefix-match block inside the
/// CJK lane and the POLYPHONIC slow path: both loops map each decoded
/// index via `plain_for_idx`, passing `SANDHI_SENTINEL` through as a
/// `"?"` passthrough.
///
/// Task 2.8: the slice is borrowed from the `'static` trie value region
/// (`DictData::global()`), so this avoids the per-match `Vec<u16>`
/// allocation that `get_phrase_pinyin_indices` used to return.
#[inline]
fn emit_phrase_indices_from_bytes(
    out: &mut Vec<Cow<'static, str>>,
    conv: &PinyinConverter<'_>,
    index_bytes: &[u8],
) {
    debug_assert!(index_bytes.len().is_multiple_of(2));
    let mut i = 0;
    while i + 2 <= index_bytes.len() {
        let idx = u16::from_le_bytes([index_bytes[i], index_bytes[i + 1]]);
        if idx == SANDHI_SENTINEL {
            out.push(Cow::Borrowed("?"));
        } else {
            out.push(plain_for_idx(conv, idx));
        }
        i += 2;
    }
}

/// Borrow the Plain form for a CJK codepoint whose flat-table entry is
/// concrete (non-sentinel) and whose baked ptr/len slot is non-sentinel.
#[inline]
fn plain_from_cp(cp: u32) -> Cow<'static, str> {
    debug_assert!((CJK_BASE..CJK_LIMIT).contains(&cp));
    let idx = (cp - CJK_BASE) as usize;
    let ptr = PLAIN_PTR_BY_CP[idx];
    debug_assert!(ptr != u32::MAX, "plain_from_cp called on sentinel slot");
    let len = PLAIN_LEN_BY_CP[idx] as usize;
    let start = ptr as usize;
    let slice = &PLAIN_STRING_POOL[start..start + len];
    // Safety: build-time invariant 1 guarantees this slice is valid UTF-8.
    Cow::Borrowed(unsafe { std::str::from_utf8_unchecked(slice) })
}

/// Stage 2 entry point — scalar direct-gather for Plain under default
/// `PinyinOptions` (v_to_u=false). Caller (pinyin/mod.rs::convert_with)
/// guarantees those preconditions.
pub(crate) fn convert_plain_borrowed(
    conv: &PinyinConverter<'_>,
    input: &str,
) -> Vec<Cow<'static, str>> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos: usize = 0;
    let mut out: Vec<Cow<'static, str>> = Vec::with_capacity(input.len() / 2);

    while pos < len {
        // Outer layer: ASCII fast-skip, identical to tonemark_borrowed.rs.
        let skip = crate::simd::ascii_skip(&bytes[pos..]);
        if skip > 0 {
            for i in 0..skip {
                out.push(Cow::Owned(input[pos + i..pos + i + 1].to_owned()));
            }
            pos += skip;
            continue;
        }

        // Classify one UTF-8 scalar. CJK run is advanced char-by-char
        // in the inner loop; the run is implicit (keep going until we
        // hit an ASCII byte or EOF).
        let ch = unsafe { input[pos..].chars().next().unwrap_unchecked() };
        let ch_len = ch.len_utf8();
        let cp = ch as u32;

        if !(CJK_BASE..CJK_LIMIT).contains(&cp) {
            // Non-CJK non-ASCII: char-trie default reading or passthrough.
            if let Some(reading_idx) = conv.char_trie.default_reading(ch) {
                let s = conv
                    .syllables
                    .get(reading_idx as usize)
                    .copied()
                    .unwrap_or("?");
                out.push(Cow::Owned(format_syllable_with(
                    s,
                    &PinyinOptions::with_style(PinyinStyle::Plain),
                )));
            } else {
                out.push(Cow::Owned(ch.to_string()));
            }
            pos += ch_len;
            continue;
        }

        // CJK lane. Phrase-trie longest-prefix match BEFORE flat-table
        // classification — mirrors gather::convert_raw (§2.4 hotfix).
        // Monophonic characters like `银` still need the phrase lookup
        // so that `银行` resolves to ["yin", "hang"] rather than
        // defaulting each char independently.
        //
        // Task 2.8: read indices directly from the trie's byte region
        // (zero allocation) via `phrase_pinyin_indices_bytes`.
        let tail = &bytes[pos..];
        if let Some((matched_len, value_bytes)) = conv.phrase_trie.longest_prefix_match(tail)
            && matched_len > ch_len
        {
            debug_assert!(
                matched_len % 3 == 0,
                "phrase-trie match length must be a multiple of 3 (CJK = 3-byte UTF-8)"
            );
            let char_count = matched_len / 3;
            if let Some(index_bytes) = conv
                .phrase_trie
                .phrase_pinyin_indices_bytes(value_bytes, char_count)
                && !index_bytes.is_empty()
            {
                emit_phrase_indices_from_bytes(&mut out, conv, index_bytes);
                pos += matched_len;
                continue;
            }
        }

        // CJK lane. Flat-table lookup.
        let idx = (cp - CJK_BASE) as usize;
        let sidx = conv.flat_table[idx];

        if sidx == POLYPHONIC {
            // Phrase-trie slow path: inline zero-alloc disambiguation.
            // Mirrors `gather::disambiguate_phrase_indexed` but emits
            // directly into `out` without constructing a `Vec<u16>`
            // intermediate. Tone-mark / heteronym lanes still use the
            // owned-Vec variant; this inline copy is Plain-specific.
            if let Some((matched_len, value_bytes)) = conv.phrase_trie.longest_prefix_match(tail)
                && matched_len > 0
            {
                debug_assert!(
                    matched_len % 3 == 0,
                    "phrase-trie match length must be a multiple of 3 (CJK = 3-byte UTF-8)"
                );
                let char_count = matched_len / 3;
                if let Some(index_bytes) = conv
                    .phrase_trie
                    .phrase_pinyin_indices_bytes(value_bytes, char_count)
                    && !index_bytes.is_empty()
                {
                    emit_phrase_indices_from_bytes(&mut out, conv, index_bytes);
                    pos += matched_len;
                    continue;
                }
                // Fall through to single-char phrase-first-index lookup.
                if let Some(single_idx) = conv.phrase_trie.get_first_pinyin_index(value_bytes) {
                    if single_idx == SANDHI_SENTINEL {
                        out.push(Cow::Borrowed("?"));
                    } else {
                        out.push(plain_for_idx(conv, single_idx));
                    }
                    pos += ch_len;
                    continue;
                }
            }
            if let Some(single_idx) = conv.char_trie.default_reading(ch) {
                if single_idx == SANDHI_SENTINEL {
                    out.push(Cow::Borrowed("?"));
                } else {
                    out.push(plain_for_idx(conv, single_idx));
                }
            } else {
                out.push(Cow::Borrowed("?"));
            }
            pos += ch_len;
            continue;
        }

        // Monophonic CJK lane. Direct gather from the baked tables.
        // Spec §6.3 invariant 1 guarantees PLAIN_PTR_BY_CP[idx] is a
        // real offset whenever the flat table is non-POLYPHONIC.
        debug_assert!(
            PLAIN_PTR_BY_CP[idx] != u32::MAX,
            "spec §6.3 invariant 1 violated at cp={cp:#X} (flat={sidx})"
        );
        if PLAIN_PTR_BY_CP[idx] == u32::MAX {
            // Defence-in-depth: spec §6.2 calls out "unmapped" (char-trie
            // readings) as also reaching the sentinel. Format via the
            // runtime formatter rather than UB on a bogus slice.
            let s = conv.syllables.get(sidx as usize).copied().unwrap_or("?");
            out.push(Cow::Owned(format_syllable_with(
                s,
                &PinyinOptions::with_style(PinyinStyle::Plain),
            )));
        } else {
            out.push(plain_from_cp(cp));
        }
        pos += ch_len;
    }

    out
}

/// Test-only surface re-exporting the baked Stage-2 Plain tables so
/// integration tests (see `tests/plain_tables_invariants.rs`) can
/// re-verify spec §6.3 invariants 1, 2, 3, 5 at runtime. Gated behind
/// the `test-hooks` Cargo feature; the production build keeps the
/// statics crate-private via `plain_tables`' `pub(crate)` module gate.
#[cfg(feature = "test-hooks")]
pub mod __test_hooks {
    pub use crate::pinyin::plain_tables::{PLAIN_LEN_BY_CP, PLAIN_PTR_BY_CP, PLAIN_STRING_POOL};
}
