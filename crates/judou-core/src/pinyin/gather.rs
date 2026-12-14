//! Resolve one syllable index per input character, then emit the selected
//! style directly. Phrase and sandhi rewrites only touch the u16 buffer.

use super::{
    CJK_BASE, CJK_LIMIT, POLYPHONIC, PinyinConverter, PinyinOptions, PinyinStyle, SANDHI_SENTINEL,
    backend::Backend,
    output::{ASCII, Formatter, Output, passthrough},
    sandhi,
};
use crate::dict::DictData;
use crate::pipeline::InputChunk;
use std::borrow::Cow;

#[derive(Default)]
pub(crate) struct Scratch {
    pub codepoints: Vec<u32>,
    pub indices: Vec<u16>,
}

/// Materialize default readings for the polyphonic slots once. Phrase
/// matches still take precedence. Only long inputs pay the initial cost of
/// walking the character trie for ~7,000 slots. Short inputs can reuse the
/// table once it exists, or fall back to individual lookups.
fn defaults<'a>(conv: &'a PinyinConverter<'_>, count: usize) -> &'a [u16] {
    static DEFAULTS: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    let dict = DictData::global();
    // DictData has public fields. Never cache a caller's custom entries.
    if !std::ptr::eq(conv.char_trie, dict.pinyin_char_trie())
        || !std::ptr::eq(conv.flat_table, dict.pinyin_char_table())
    {
        return conv.flat_table;
    }
    if count < 16 * 1024 {
        return DEFAULTS.get().map_or(conv.flat_table, Vec::as_slice);
    }
    DEFAULTS.get_or_init(|| {
        let mut table = conv.flat_table.to_vec();
        for (off, idx) in table.iter_mut().enumerate() {
            if *idx == POLYPHONIC {
                let ch = char::from_u32(CJK_BASE + off as u32).unwrap();
                *idx = conv
                    .char_trie
                    .default_reading(ch)
                    .unwrap_or(SANDHI_SENTINEL);
            }
        }
        table
    })
}

pub(super) fn convert<T: Output>(
    conv: &PinyinConverter<'_>,
    input: &str,
    opts: &PinyinOptions,
) -> Vec<T> {
    convert_with_backend(conv, input, opts, conv.backend)
}

pub(super) fn convert_with_backend<T: Output>(
    conv: &PinyinConverter<'_>,
    input: &str,
    opts: &PinyinOptions,
    backend: Backend,
) -> Vec<T> {
    let bytes = input.as_bytes();
    if (backend.ascii_skip)(bytes) == bytes.len() {
        return bytes.iter().map(|&b| T::from(ASCII[b as usize])).collect();
    }
    let mut scratch = conv.scratch.borrow_mut();
    let Scratch {
        codepoints,
        indices,
    } = &mut *scratch;
    codepoints.clear();
    codepoints.reserve(input.len() / 3);
    codepoints.extend(input.chars().map(u32::from));
    backend.gather(codepoints, defaults(conv, codepoints.len()), indices);
    resolve::<false>(conv, bytes, codepoints, indices);
    emit(conv, codepoints, indices, opts)
}

/// Keep the pipeline's original phrase policy (polyphonic starts only)
/// and its passthrough of Other chunks. Codepoints include ASCII and
/// punctuation so sandhi sees the same neighbours across chunk boundaries.
pub(crate) fn convert_prescan(
    conv: &PinyinConverter<'_>,
    input: &str,
    chunks: &[InputChunk],
    scanned: &[u32],
    style: PinyinStyle,
    _word_boundaries: Option<&[core::ops::Range<usize>]>,
) -> Vec<Cow<'static, str>> {
    let mut scratch = conv.scratch.borrow_mut();
    let Scratch {
        codepoints,
        indices,
    } = &mut *scratch;
    codepoints.clear();
    for chunk in chunks {
        match *chunk {
            InputChunk::Ascii { start, end } => {
                codepoints.extend(input.as_bytes()[start..end].iter().copied().map(u32::from));
            },
            InputChunk::Cjk {
                cp_offset, count, ..
            } => {
                codepoints.extend_from_slice(&scanned[cp_offset..cp_offset + count]);
            },
            InputChunk::Other { start, end } => {
                codepoints.extend(input[start..end].chars().map(u32::from));
            },
        }
    }
    conv.backend
        .gather(codepoints, defaults(conv, codepoints.len()), indices);
    resolve::<true>(conv, input.as_bytes(), codepoints, indices);
    emit(conv, codepoints, indices, &PinyinOptions::with_style(style))
}

fn resolve<const PRESCAN: bool>(
    conv: &PinyinConverter<'_>,
    bytes: &[u8],
    codepoints: &[u32],
    indices: &mut [u16],
) {
    let starters = DictData::global().pinyin_phrase_starter_bitset();
    let mut pos = 0;
    let mut i = 0;
    while i < codepoints.len() {
        let cp = codepoints[i];
        if !(CJK_BASE..CJK_LIMIT).contains(&cp) {
            let ch = char::from_u32(cp).unwrap();
            // The pipeline scanner groups U+4000..U+4DFF with CJK.
            indices[i] = if ch.is_ascii() || (PRESCAN && !(0x4000..CJK_BASE).contains(&cp)) {
                SANDHI_SENTINEL
            } else {
                conv.char_trie
                    .default_reading(ch)
                    .unwrap_or(SANDHI_SENTINEL)
            };
            pos += ch.len_utf8();
            i += 1;
            continue;
        }

        let off = (cp - CJK_BASE) as usize;
        // All phrase keys are sequences of three-byte CJK characters.
        // A match overwrites the gathered defaults, one index per char.
        // The pipeline must test the original polyphonic flag even
        // when the gathered default is already a concrete index.
        if (!PRESCAN || conv.flat_table[off] == POLYPHONIC)
            && starters[off / 64] & (1 << (off % 64)) != 0
            && let Some((len, value)) = conv.phrase_trie.longest_prefix_match(&bytes[pos..])
            && len > 3
            && len.is_multiple_of(3)
            && let Some(raw) = conv.phrase_trie.phrase_pinyin_indices_bytes(value, len / 3)
            && raw.len() == len / 3 * 2
        {
            let pairs = raw.as_chunks::<2>().0;
            for (slot, &pair) in indices[i..i + pairs.len()].iter_mut().zip(pairs) {
                *slot = u16::from_le_bytes(pair);
            }
            i += pairs.len();
            pos += len;
            continue;
        }
        if indices[i] == POLYPHONIC {
            indices[i] = conv
                .char_trie
                .default_reading(char::from_u32(cp).unwrap())
                .unwrap_or(SANDHI_SENTINEL);
        }
        pos += 3;
        i += 1;
    }
    debug_assert_eq!(pos, bytes.len());
}

fn emit<T: Output>(
    conv: &PinyinConverter<'_>,
    codepoints: &[u32],
    indices: &mut [u16],
    opts: &PinyinOptions,
) -> Vec<T> {
    if opts.style != PinyinStyle::Plain {
        sandhi::apply_tone_sandhi(codepoints, indices, DictData::global().syllable_tones());
    }
    let format = Formatter::new(opts, conv.syllables);
    indices
        .iter()
        .zip(codepoints)
        .map(|(&idx, &cp)| {
            if idx != SANDHI_SENTINEL {
                format.reading(idx)
            } else if (CJK_BASE..CJK_LIMIT).contains(&cp) {
                format.unknown()
            } else {
                passthrough(char::from_u32(cp).unwrap())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::DictData;
    use crate::simd::scalar::{CJK_BASE, CJK_LAST};

    /// Reference lookup mirroring `crate::simd::scalar::pinyin_gather`:
    /// in-range → raw table entry (may be `0xFFFF`), out-of-range → `0`.
    fn scalar_lookup(cp: u32, table: &[u16]) -> u16 {
        if (CJK_BASE..=CJK_LAST).contains(&cp) {
            table[(cp - CJK_BASE) as usize]
        } else {
            0
        }
    }

    #[test]
    fn gather_matches_scalar_lookup() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        let input: Vec<u32> = "我们喜欢北京烤鸭中国人民"
            .chars()
            .map(|c| c as u32)
            .collect();
        let mut out = Vec::new();
        Backend::detect().gather(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
        assert_eq!(out.len(), input.len());
    }

    #[test]
    fn gather_returns_sentinel_for_unknown_codepoints() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        // 'a' is below CJK_BASE, '啊' is in range, U+FFFD is above CJK_LAST.
        let input: Vec<u32> = vec!['a' as u32, '啊' as u32, '\u{FFFD}' as u32];
        let mut out = Vec::new();
        Backend::detect().gather(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
        // Out-of-range codepoints produce the gather's 0 sentinel (matches
        // the scalar reference); callers route these through the non-flat
        // path.
        assert_eq!(out[0], 0, "ASCII must produce the 0 sentinel");
        assert_eq!(out[2], 0, "U+FFFD must produce the 0 sentinel");
    }

    #[test]
    fn gather_matches_scalar_for_long_run() {
        let d = DictData::global();
        let table = d.pinyin_char_table();
        let s = "我们喜欢北京烤鸭中国人民万岁天安门长城黄河长江珠江三峡西湖东湖南山北海";
        let input: Vec<u32> = s.chars().map(|c| c as u32).collect();
        assert!(
            input.len() >= 32,
            "need at least one full SIMD block, got {}",
            input.len()
        );
        let mut out = Vec::new();
        Backend::detect().gather(&input, table, &mut out);
        let expected: Vec<u16> = input.iter().map(|&cp| scalar_lookup(cp, table)).collect();
        assert_eq!(out, expected);
    }

    use crate::pinyin::{PinyinConverter, PinyinOptions, PinyinStyle};
    use std::cell::RefCell;

    #[test]
    fn tonemark_is_borrowed_direct() {
        let conv = PinyinConverter::new(DictData::global());
        let out = conv.convert_ref("好", PinyinStyle::ToneMark);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_borrowed());
        assert_eq!(out[0].as_str(), "hǎo");
    }

    #[test]
    fn scalar_and_dispatched_styles_agree_at_mixed_boundaries() {
        use PinyinStyle::*;
        let conv = PinyinConverter::new(DictData::global());
        let mut input: String = (0u8..128).map(char::from).collect();
        for n in 0..=33 {
            input.push_str(&"好".repeat(n));
            input.push_str("银行行长重庆不 对，看一看一二㐤𠀀🙂\0");
        }
        // Include every flat-table slot, including non-starter polyphones.
        input.extend((super::CJK_BASE..CJK_LIMIT).map(|cp| char::from_u32(cp).unwrap()));
        for style in [
            Plain,
            ToneMark,
            ToneNumber,
            ToneNumberInline,
            Initial,
            FirstLetter,
            Final,
            FinalPlain,
            FinalToneNumber,
            Bopomofo,
            BopomofoFirst,
        ] {
            let opts = PinyinOptions::with_style(style);
            let expected: Vec<Cow<'static, str>> =
                convert_with_backend(&conv, &input, &opts, Backend::SCALAR);
            assert_eq!(expected.len(), input.chars().count());
            assert_eq!(conv.convert_with(&input, &opts), expected, "{style:?}");
        }
    }

    #[test]
    fn prescan_keeps_polyphonic_starts_and_other_passthrough() {
        let conv = PinyinConverter::new(DictData::global());
        let input = "银行㐀不 对";
        let scan = crate::pipeline::pre_scan(input);
        let got = conv.convert_prescan(
            input,
            &scan.chunks,
            &scan.codepoints,
            PinyinStyle::ToneMark,
            None,
        );
        assert_eq!(got, ["yín", "xíng", "㐀", "bú", " ", "duì"]);
        assert_eq!(
            conv.convert(input, PinyinStyle::ToneMark),
            ["yín", "háng", "qiū", "bú", " ", "duì"]
        );
    }

    #[test]
    fn cached_and_uncached_defaults_resolve_identically() {
        let conv = PinyinConverter::new(DictData::global());
        let text: String = (super::CJK_BASE..CJK_LIMIT)
            .filter_map(char::from_u32)
            .collect();
        let cps: Vec<_> = text.chars().map(u32::from).collect();
        let mut uncached = conv.flat_table.to_vec();
        let mut cached = defaults(&conv, cps.len()).to_vec();
        assert_ne!(uncached, cached);
        resolve::<false>(&conv, text.as_bytes(), &cps, &mut uncached);
        resolve::<false>(&conv, text.as_bytes(), &cps, &mut cached);
        assert_eq!(uncached, cached);
    }

    #[test]
    fn scratch_is_reused() {
        let c = PinyinConverter::new(DictData::global());
        let _ = c.convert("中国人", PinyinStyle::Plain);
        let cap1 = c.scratch_capacity();
        let _ = c.convert("你好世界", PinyinStyle::Plain);
        let cap2 = c.scratch_capacity();
        assert!(
            cap1 > 0 && cap2 >= cap1,
            "scratch must grow from zero and not shrink (cap1={cap1}, cap2={cap2})"
        );
    }

    #[test]
    fn scratch_accessor_exists_and_starts_empty() {
        let c = PinyinConverter::new(DictData::global());
        assert_eq!(c.scratch_capacity(), 0, "fresh converter has empty scratch");
    }

    #[test]
    fn scratch_capacity_reflects_manual_reserves() {
        let c = PinyinConverter::new(DictData::global());
        c.scratch_reserve_for_test(128);
        assert!(c.scratch_capacity() >= 128);
    }

    #[test]
    fn convert_ref_tonemark_borrows_from_dict() {
        let c = PinyinConverter::new(DictData::global());
        let syls = c.convert_ref("中国人", PinyinStyle::ToneMark);
        assert!(syls.iter().all(|s| s.is_borrowed()));
    }

    #[test]
    fn convert_mixed_simd_parity() {
        let c = PinyinConverter::new(DictData::global());
        let got = c.convert("我们喜欢 Beijing 烤鸭", PinyinStyle::Plain);
        assert_eq!(got.join(" "), "wo men xi huan   B e i j i n g   kao ya");
    }

    #[test]
    fn heteronym_monophonic_matches_monomorphic() {
        let ju = crate::Judou::new();
        let mono = ju.pinyin("你好世界", PinyinStyle::ToneMark);
        let het: Vec<std::borrow::Cow<'static, str>> = ju
            .pinyin_heteronym_with(
                "你好世界",
                &PinyinOptions {
                    heteronym: true,
                    ..Default::default()
                },
            )
            .into_iter()
            .map(|row| row[0].clone())
            .collect();
        assert_eq!(mono, het);
    }

    #[test]
    fn heteronym_respects_style_plain() {
        let ju = crate::Judou::new();
        let opts = PinyinOptions {
            style: PinyinStyle::Plain,
            heteronym: true,
            ..Default::default()
        };
        let got = ju.pinyin_heteronym_with("重", &opts);
        assert_eq!(got.len(), 1);
        assert_eq!(
            got[0].iter().map(|s| s.as_ref()).collect::<Vec<&str>>(),
            vec!["zhong", "chong", "tong"]
        );
    }

    #[test]
    fn heteronym_takes_style_argument() {
        let ju = crate::Judou::new();
        let tm = ju.pinyin_heteronym("重", PinyinStyle::ToneMark);
        assert_eq!(tm, vec![vec!["zhòng", "chóng", "tóng"]]);

        let plain = ju.pinyin_heteronym("重", PinyinStyle::Plain);
        assert_eq!(plain, vec![vec!["zhong", "chong", "tong"]]);
    }

    #[test]
    fn convert_ref_is_fully_borrowed_on_1mib() {
        let ju = crate::Judou::new();
        let big = "中国人民".repeat(65_536);
        let syls = ju.pinyin_ref(&big, crate::PinyinStyle::ToneMark);
        assert!(syls.iter().all(|s| s.is_borrowed()));
    }

    #[test]
    fn non_cjk_passthrough_empty() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert("", PinyinStyle::ToneMark);
        assert!(result.is_empty());
    }

    #[test]
    fn basic_pinyin_lookup_multiple_chars() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert("\u{4E2D}\u{56FD}", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 2);
        for r in &result {
            assert!(!r.is_empty() && r != "?");
        }
    }

    #[test]
    fn pinyin_mixed_cjk_and_ascii() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert("A\u{4E2D}B", PinyinStyle::ToneMark);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], "A");
        assert_eq!(result[2], "B");
        assert!(!result[1].is_empty() && result[1] != "?");
    }

    #[test]
    fn convert_heteronym_non_cjk() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert_heteronym("AB");
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], vec!["A"]);
        assert_eq!(result[1], vec!["B"]);
    }

    #[test]
    fn convert_heteronym_empty() {
        let conv = PinyinConverter::new(DictData::global());
        let result = conv.convert_heteronym("");
        assert!(result.is_empty());
    }

    #[test]
    fn sandhi_across_ascii_gap_still_fires() {
        let c = PinyinConverter::new(DictData::global());
        let got = c.convert("不对", PinyinStyle::ToneMark).join(" ");
        assert_eq!(got, "bú duì");
        let got2 = c.convert("不 对", PinyinStyle::ToneMark).join(" ");
        assert_eq!(got2, "bú   duì");
    }

    /// Invariant: blob-backed `pick_table` output equals the
    /// runtime-formatter output syllable-by-syllable for a small fixed
    /// CJK fixture spanning tones 1/2/3/4/neutral plus a neutral-tone
    /// trailing particle. Guards against codegen drift between the
    /// baked ToneMark blob and `format_syllable_with`.
    ///
    /// Also exercises non-ToneMark styles (Plain, ToneNumber) on both
    /// the owned `convert` path and the pre-scan
    /// `convert_prescan` fusion path, per-syllable, to guard against
    /// blob drift in the newly hoisted `pick_table` call sites. Fixture
    /// widened with 四 (sì, tone 4) to cover all four lexical tones.
    #[test]
    fn convert_tonemark_blob_matches_format_syllable_with() {
        use crate::pinyin::format::format_syllable_with;
        use crate::pinyin::tables::pick_table;

        let conv = PinyinConverter::new(DictData::global());
        // Tone 1 中 (zhōng), tone 2 文 (wén), tone 3 处/好 (chǔ/hǎo),
        // tone 4 四 (sì), neutral 子 (zi). Now covers all four lexical
        // tones plus neutral.
        let fixture = "中文处理四好子";
        let got = conv.convert(fixture, PinyinStyle::ToneMark);
        assert_eq!(got.len(), fixture.chars().count());

        // Each output syllable must equal `format_syllable_with` applied
        // to itself with ToneMark/default flags (which is the identity
        // for ToneMark), proving the blob-backed path agrees with the
        // runtime formatter for every emitted syllable.
        let opts = PinyinOptions {
            style: PinyinStyle::ToneMark,
            ..Default::default()
        };
        for syl in &got {
            assert_eq!(
                *syl,
                format_syllable_with(syl, &opts),
                "blob-backed ToneMark output drifted from format_syllable_with for {syl:?}"
            );
        }

        // The resolved indices must point to the same tone-mark entries.
        let tonemark_table = pick_table(&opts);
        let scratch = conv.scratch.borrow();
        assert_eq!(got.len(), scratch.indices.len());
        for (s, &idx) in got.iter().zip(&scratch.indices) {
            assert_eq!(s, tonemark_table[idx as usize]);
        }
        drop(scratch);

        // Coverage: non-ToneMark styles on both the owned path
        // (`convert`) and the pre-scan fusion path (`convert_prescan`)
        // must match `format_syllable_with`
        // syllable-by-syllable. Each failure points at the exact index
        // and style that diverged.
        let scan = crate::pipeline::pre_scan(fixture);
        for &style in &[PinyinStyle::Plain, PinyinStyle::ToneNumber] {
            let style_opts = PinyinOptions::with_style(style);

            // Owned path — blob lookup.
            let owned = conv.convert(fixture, style);
            assert_eq!(owned.len(), fixture.chars().count());
            for (i, syl) in owned.iter().enumerate() {
                let expected = format_syllable_with(&got[i], &style_opts);
                assert_eq!(
                    *syl, expected,
                    "owned convert({style:?})[{i}] blob drift: got {syl:?}, want {expected:?}"
                );
            }

            // Pre-scan fusion path — blob lookup. Must agree
            // syllable-by-syllable with the owned-path output for the
            // same fixture/style.
            let prescan =
                conv.convert_prescan(fixture, &scan.chunks, &scan.codepoints, style, None);
            assert_eq!(prescan.len(), owned.len());
            for (i, (p, o)) in prescan.iter().zip(owned.iter()).enumerate() {
                assert_eq!(
                    p, o,
                    "convert_prescan({style:?})[{i}] disagrees with convert({style:?})[{i}]: \
                     prescan={p:?}, owned={o:?}"
                );
            }
        }
    }

    #[test]
    fn disambiguate_falls_back_gracefully() {
        use crate::trie::DATrie;
        let empty_phrase = DATrie::empty();
        let empty_char = DATrie::empty();
        static SYLLABLES: &[&str] = &["zhong1"];
        let conv = PinyinConverter {
            flat_table: &[0u16; 0x5200],
            phrase_trie: &empty_phrase,
            char_trie: &empty_char,
            syllables: SYLLABLES,
            scratch: RefCell::new(Scratch::default()),
            backend: Backend::SCALAR,
        };
        let mut indices = [POLYPHONIC];
        resolve::<false>(&conv, "中".as_bytes(), &['中' as u32], &mut indices);
        assert_eq!(indices, [SANDHI_SENTINEL]);
    }
}
