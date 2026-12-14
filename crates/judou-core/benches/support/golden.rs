//! Output fingerprints of every public output API of `judou-core`, shared
//! by the profiling driver (`examples/prof.rs golden`) and the regression
//! test `tests/golden_outputs.rs`.
//!
//! [`golden_lines`] (the original set) and [`golden_lines_ext`] (APIs and
//! option flags added later) return one tab-separated line per (input, API,
//! variant):
//!
//! ```text
//! <input>\t<api>\t<variant>\t<fingerprint>
//! ```
//!
//! where the fingerprint is the 64-bit FNV-1a hash of the output plus its
//! element count (`<hash:016x> n=<len>`). String lists hash every element
//! followed by a `0xff` separator byte (never valid in UTF-8); range lists
//! hash `start` and `end` as little-endian `u64`. Pipeline lines carry three
//! fingerprints (`seg=`, `conv=`, `py=`). Heteronym rows join their
//! readings with `|` and hash like a string list. `<input>\tinput\t-` lines
//! fingerprint the input text itself, so a changed input can be told apart
//! from changed behaviour.
//!
//! The format and the hashing are frozen: `tests/fixtures/golden_outputs.tsv`
//! and reference files saved from earlier `prof golden` runs were produced
//! with them. Callers print all [`golden_lines`] before any
//! [`golden_lines_ext`], so an old reference file stays a prefix of the new
//! output. Add APIs by appending new lines (in a new function if
//! necessary), never by changing existing ones.
//!
//! Include it with
//! `#[path = "<relative path to>/benches/support/golden.rs"] mod golden;`.

use core::ops::Range;

use judou_core::convert::Converter;
use judou_core::dict::DictData;
use judou_core::segment::{SegmentOptions, Segmenter};
use judou_core::{ConvertDirection, Judou, PinyinOptions, PinyinStyle, SegmentMode};

/// Hand-written input with conversion phrases longer than four characters
/// whose phrase-table output differs from shorter-match conversion
/// (`st_phrases` keys of 5-14 characters, all multi-character
/// `ts_phrases` keys that matter), and pinyin phrases of 5-10 characters
/// whose reading changes if phrase matching stops at four characters.
/// Every phrase was checked to change the output under such a cap.
pub const LONG_PHRASES: &str = "\
一物克一物，临海水土志，于奇库杜克，乞力马扎罗山，二姑娘顽老雕，传位于四太子，\
于斯納爾斯貝里，于斯纳尔斯贝里，人如风后入江云，不干不淨吃了没病，丰若有肌柔若无骨，\
养儿防老积谷防饥，棺材出了讨挽歌郎钱，欲善其事必先利其器，爱之欲其生恶之欲其死，\
吃亏的是乖占便宜的是呆，塔什库尔干塔吉克自治县，大白日里借不出个干灯盏来，\
骨头里挣出来的钱才做得肉，先天下之忧而忧后天下之乐而乐，摇车儿里的爷爷拄拐棍儿的孙子。\n\
酒逢知己千鍾少，大目乾連冥間救母變文，酒逢知己千鍾少話不投機半句多。\n\
一物降一物，不为五斗米折腰，一口吸尽西江水，一块石头落了地，一朝天子一朝臣，\
七次量衣一次裁，不看僧面看佛面，丑媳妇总得见公婆，二万五千里长征，八字还没有一撇，\
占着茅坑不拉屎，失败为成功之母，搬起石头打自己的脚，有中国特色的社会主义，\
知其不可为而为之，跑了和尚跑不了庙。";

/// Sandhi cases around counting digits and 〇/零.
pub const SANDHI_EXTRA: &str = "\
一二三，一零，十一点，一〇，一〇一，一零二，第一百零一，一二一，一一〇，\
一点一，统一，一样，一个，一次，一万，一千零一夜，不是，不对，不去，差不多。";

/// Pinyin option sets with one non-default flag each, and the styles each
/// flag can affect.
const OPTION_SETS: [(&str, PinyinOptions, &[&str]); 4] = [
    (
        "v_to_u",
        PinyinOptions {
            style: PinyinStyle::ToneMark,
            v_to_u: true,
            neutral_tone_with_five: true,
            strict_initial: false,
            heteronym: false,
        },
        &[
            "Plain",
            "ToneMark",
            "ToneNumber",
            "Final",
            "FinalPlain",
            "FinalToneNumber",
        ],
    ),
    (
        "no_five",
        PinyinOptions {
            style: PinyinStyle::ToneMark,
            v_to_u: false,
            neutral_tone_with_five: false,
            strict_initial: false,
            heteronym: false,
        },
        &["ToneNumber", "ToneNumberInline", "FinalToneNumber"],
    ),
    (
        "strict_initial",
        PinyinOptions {
            style: PinyinStyle::ToneMark,
            v_to_u: false,
            neutral_tone_with_five: true,
            strict_initial: true,
            heteronym: false,
        },
        &[
            "Initial",
            "FirstLetter",
            "Final",
            "FinalPlain",
            "FinalToneNumber",
        ],
    ),
    (
        "all_flags",
        PinyinOptions {
            style: PinyinStyle::ToneMark,
            v_to_u: true,
            neutral_tone_with_five: false,
            strict_initial: true,
            heteronym: false,
        },
        &["ToneNumber", "FinalToneNumber", "Initial"],
    ),
];

/// Every [`SegmentMode`], with the name used in the golden lines.
pub const MODES: [(&str, SegmentMode); 6] = [
    ("Dag", SegmentMode::Dag),
    ("Forward", SegmentMode::Forward),
    ("Reverse", SegmentMode::Reverse),
    ("Bidirectional", SegmentMode::Bidirectional),
    ("CutForSearch", SegmentMode::CutForSearch),
    ("Full", SegmentMode::Full),
];

/// Every [`PinyinStyle`], with the name used in the golden lines.
pub const STYLES: [(&str, PinyinStyle); 11] = [
    ("Plain", PinyinStyle::Plain),
    ("ToneMark", PinyinStyle::ToneMark),
    ("ToneNumber", PinyinStyle::ToneNumber),
    ("ToneNumberInline", PinyinStyle::ToneNumberInline),
    ("Initial", PinyinStyle::Initial),
    ("FirstLetter", PinyinStyle::FirstLetter),
    ("Final", PinyinStyle::Final),
    ("FinalPlain", PinyinStyle::FinalPlain),
    ("FinalToneNumber", PinyinStyle::FinalToneNumber),
    ("Bopomofo", PinyinStyle::Bopomofo),
    ("BopomofoFirst", PinyinStyle::BopomofoFirst),
];

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

/// Fingerprint of a list of strings.
pub fn hash_strs<S: AsRef<str>>(items: &[S]) -> String {
    let mut h = FNV_OFFSET;
    for s in items {
        fnv(&mut h, s.as_ref().as_bytes());
        fnv(&mut h, &[0xff]);
    }
    format!("{h:016x} n={}", items.len())
}

/// Fingerprint of a list of byte ranges.
pub fn hash_ranges(ranges: &[Range<usize>]) -> String {
    let mut h = FNV_OFFSET;
    for r in ranges {
        fnv(&mut h, &(r.start as u64).to_le_bytes());
        fnv(&mut h, &(r.end as u64).to_le_bytes());
    }
    format!("{h:016x} n={}", ranges.len())
}

/// Fingerprint of heteronym rows (readings joined by `|`).
fn hash_rows<S: AsRef<str>>(rows: &[Vec<S>]) -> String {
    let flat: Vec<String> = rows
        .iter()
        .map(|readings| {
            readings
                .iter()
                .map(AsRef::as_ref)
                .collect::<Vec<&str>>()
                .join("|")
        })
        .collect();
    hash_strs(&flat)
}

fn style_by_name(name: &str) -> PinyinStyle {
    STYLES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, s)| s)
        .unwrap_or_else(|| panic!("unknown pinyin style {name:?}"))
}

/// Conversion step of a pipeline variant.
#[derive(Clone, Copy)]
enum Conversion {
    None,
    Simplified,
    Traditional,
}

/// Fingerprints of all public output APIs over `inputs` (`(name, text)`
/// pairs), in the frozen line format described in the module docs.
///
/// Per input, in this order: `Judou::segment` and a serial
/// `Segmenter::segment` in every mode, `Segmenter::segment_with` (Dag,
/// HMM off), `to_simplified`, `to_traditional`, `pinyin` and `pinyin_ref`
/// in every style, `pinyin_heteronym` (ToneMark, readings joined by `|`),
/// and the Dag + ToneMark pipeline with a Simplified, a Traditional and no
/// conversion step.
pub fn golden_lines(ju: &Judou, inputs: &[(&str, String)]) -> Vec<String> {
    let mut seg = Segmenter::new(DictData::global());
    let mut out = Vec::new();
    for (name, input) in inputs {
        for (mode_name, mode) in MODES {
            out.push(format!(
                "{name}\tsegment\t{mode_name}\t{}",
                hash_strs(&ju.segment(input, mode))
            ));
            out.push(format!(
                "{name}\tsegmenter_serial\t{mode_name}\t{}",
                hash_ranges(seg.segment(input, mode))
            ));
        }
        let no_hmm = SegmentOptions {
            mode: SegmentMode::Dag,
            use_hmm: false,
        };
        out.push(format!(
            "{name}\tsegment_nohmm\tDag\t{}",
            hash_ranges(seg.segment_with(input, &no_hmm))
        ));
        out.push(format!(
            "{name}\tt2s\t-\t{}",
            hash_strs(&[ju.to_simplified(input)])
        ));
        out.push(format!(
            "{name}\ts2t\t-\t{}",
            hash_strs(&[ju.to_traditional(input)])
        ));
        for (style_name, style) in STYLES {
            out.push(format!(
                "{name}\tpinyin\t{style_name}\t{}",
                hash_strs(&ju.pinyin(input, style))
            ));
            out.push(format!(
                "{name}\tpinyin_ref\t{style_name}\t{}",
                hash_strs(&ju.pinyin_ref(input, style))
            ));
        }
        let heteronym: Vec<String> = ju
            .pinyin_heteronym(input, PinyinStyle::ToneMark)
            .iter()
            .map(|readings| readings.join("|"))
            .collect();
        out.push(format!(
            "{name}\theteronym\tToneMark\t{}",
            hash_strs(&heteronym)
        ));
        for (variant, conversion) in [
            ("s", Conversion::Simplified),
            ("t", Conversion::Traditional),
            ("none", Conversion::None),
        ] {
            let builder = ju.pipeline(input).segment(SegmentMode::Dag);
            let builder = match conversion {
                Conversion::Simplified => builder.to_simplified(),
                Conversion::Traditional => builder.to_traditional(),
                Conversion::None => builder,
            };
            let result = builder.pinyin(PinyinStyle::ToneMark).run();
            out.push(format!(
                "{name}\tpipeline_{variant}\tToneMark\tseg={} conv={} py={}",
                hash_ranges(result.segments().unwrap_or(&[])),
                hash_strs(&[result.converted().unwrap_or("")]),
                hash_strs(result.pinyin().unwrap_or(&[]))
            ));
        }
    }
    out
}

/// Fingerprint line of one pipeline run.
fn pipeline_line(
    name: &str,
    api: &str,
    variant: &str,
    result: &judou_core::PipelineResult<'_>,
) -> String {
    format!(
        "{name}\t{api}\t{variant}\tseg={} conv={} py={}",
        hash_ranges(result.segments().unwrap_or(&[])),
        hash_strs(&[result.converted().unwrap_or("")]),
        hash_strs(result.pinyin().unwrap_or(&[]))
    )
}

/// Fingerprints added after [`golden_lines`]; print them after all of its
/// lines. Per input, in this order:
///
/// * `input`: the input text itself;
/// * `heteronym` in the ten styles other than ToneMark (which
///   [`golden_lines`] covers), and `heteronym_ref` (`pinyin_heteronym_ref`);
/// * `pinyin_ref_with` for every flag set in `OPTION_SETS` and each style the
///   flag affects, plus `pinyin_with` and `pinyin_heteronym_with` for the
///   first such style;
/// * `pipeline_s` (Dag + to_simplified + pinyin) in the ten styles other
///   than ToneMark, only for inputs named in `pipeline_styles_for`;
/// * pipelines with pinyin only, conversion only (both directions),
///   Reverse + to_traditional + Plain, and CutForSearch + ToneNumber;
/// * `chain`: `ConvertChain` with S->T->S, T->S->T and S->T->S->T steps;
/// * `convert_into`: `Converter::convert_into` (both directions) appending
///   to a non-empty buffer.
pub fn golden_lines_ext(
    ju: &Judou,
    inputs: &[(&str, String)],
    pipeline_styles_for: &[&str],
) -> Vec<String> {
    let dict = DictData::global();
    let mut out = Vec::new();
    for (name, input) in inputs {
        let input = input.as_str();
        out.push(format!("{name}\tinput\t-\t{}", hash_strs(&[input])));

        for (style_name, style) in STYLES {
            if style != PinyinStyle::ToneMark {
                out.push(format!(
                    "{name}\theteronym\t{style_name}\t{}",
                    hash_rows(&ju.pinyin_heteronym(input, style))
                ));
            }
        }
        out.push(format!(
            "{name}\theteronym_ref\t-\t{}",
            hash_rows(&ju.pinyin_heteronym_ref(input))
        ));

        for (flag, base, styles) in OPTION_SETS {
            for (i, style_name) in styles.iter().enumerate() {
                let opts = PinyinOptions {
                    style: style_by_name(style_name),
                    ..base.clone()
                };
                let variant = format!("{style_name}+{flag}");
                out.push(format!(
                    "{name}\tpinyin_ref_with\t{variant}\t{}",
                    hash_strs(&ju.pinyin_ref_with(input, &opts))
                ));
                if i == 0 {
                    out.push(format!(
                        "{name}\tpinyin_with\t{variant}\t{}",
                        hash_strs(&ju.pinyin_with(input, &opts))
                    ));
                    let het = PinyinOptions {
                        heteronym: true,
                        ..opts.clone()
                    };
                    out.push(format!(
                        "{name}\theteronym_with\t{variant}\t{}",
                        hash_rows(&ju.pinyin_heteronym_with(input, &het))
                    ));
                }
            }
        }

        if pipeline_styles_for.contains(name) {
            for (style_name, style) in STYLES {
                if style != PinyinStyle::ToneMark {
                    let r = ju
                        .pipeline(input)
                        .segment(SegmentMode::Dag)
                        .to_simplified()
                        .pinyin(style)
                        .run();
                    out.push(pipeline_line(name, "pipeline_s", style_name, &r));
                }
            }
        }
        let r = ju.pipeline(input).pinyin(PinyinStyle::ToneMark).run();
        out.push(pipeline_line(name, "pipeline_pinyin_only", "ToneMark", &r));
        let r = ju.pipeline(input).to_simplified().run();
        out.push(pipeline_line(name, "pipeline_convert_only", "s", &r));
        let r = ju.pipeline(input).to_traditional().run();
        out.push(pipeline_line(name, "pipeline_convert_only", "t", &r));
        let r = ju
            .pipeline(input)
            .segment(SegmentMode::Reverse)
            .to_traditional()
            .pinyin(PinyinStyle::Plain)
            .run();
        out.push(pipeline_line(name, "pipeline_reverse_t", "Plain", &r));
        let r = ju
            .pipeline(input)
            .segment(SegmentMode::CutForSearch)
            .pinyin(PinyinStyle::ToneNumber)
            .run();
        out.push(pipeline_line(
            name,
            "pipeline_cut_for_search",
            "ToneNumber",
            &r,
        ));

        use ConvertDirection::{ToSimplified as S, ToTraditional as T};
        for (variant, steps) in [
            ("s_t_s", &[S, T, S][..]),
            ("t_s_t", &[T, S, T][..]),
            ("s_t_s_t", &[S, T, S, T][..]),
        ] {
            let mut chain = ju.convert_chain();
            for &direction in steps {
                chain.push(ju.convert_step(direction));
            }
            out.push(format!(
                "{name}\tchain\t{variant}\t{}",
                hash_strs(&[chain.convert(input)])
            ));
        }

        for (variant, direction) in [("s", S), ("t", T)] {
            let mut buf = String::from("前缀 prefix 後綴|");
            Converter::new(dict, direction).convert_into(input, &mut buf);
            out.push(format!(
                "{name}\tconvert_into\t{variant}\t{}",
                hash_strs(&[buf])
            ));
        }
    }
    out
}
