//! Output fingerprints of every public output API of `judou-core`, shared
//! by the profiling driver (`examples/prof.rs golden`) and the regression
//! test `tests/golden_outputs.rs`.
//!
//! [`golden_lines`] returns one tab-separated line per (input, API,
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
//! fingerprints (`seg=`, `conv=`, `py=`).
//!
//! The format and the hashing are frozen: the campaign reference file
//! `golden-main.tsv` and `tests/fixtures/golden_outputs.tsv` were produced
//! with them. Add APIs by appending new lines, never by changing existing
//! ones.
//!
//! Include it with
//! `#[path = "<relative path to>/benches/support/golden.rs"] mod golden;`.

use core::ops::Range;

use judou_core::dict::DictData;
use judou_core::segment::{SegmentOptions, Segmenter};
use judou_core::{Judou, PinyinStyle, SegmentMode};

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
