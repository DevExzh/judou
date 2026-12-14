//! Throughput benchmarks for judou-core.
//!
//! Measures MB/s for the main public APIs (segmentation, T/S conversion,
//! pinyin, pipeline) and the four low-level SIMD scanner primitives.
//!
//! All benchmarks use 1 MB+ inputs to amortize dictionary initialisation.
//!
//! Most inputs (`cjk`, `mixed`, `ascii`, `cjk_punct`, `sandhi_heavy`) repeat
//! a short seed, so the dictionary nodes they touch stay in L1/L2 and the
//! numbers overstate running-text throughput by 2.5-4x. The `real*` benches
//! (see [`bench_real`]) run on the deterministic non-repetitive corpus from
//! `benches/support/corpus.rs` instead; prefer them when judging cache or
//! memory-layout changes. Filters:
//!
//! * single-threaded real-text benches (safe to pin with `taskset`):
//!   `'/real(_trad|_mixed)?$'` minus the parallel ones below, e.g.
//!   `'(_serial/real|convert/.*/real|pinyin/.*/real|pipeline/full/real)'`
//! * parallel real-text benches (spawn worker threads, do not pin to one
//!   core): `'^segment/(dag|forward|reverse|bidirectional)/real$'`

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

use judou_core::dict::DictData;
use judou_core::segment::Segmenter;
use judou_core::simd::{self, scalar};
use judou_core::{Judou, PinyinStyle, SegmentMode};

#[path = "support/corpus.rs"]
mod corpus;

// ---------------------------------------------------------------------------
//  Input generation
// ---------------------------------------------------------------------------

const TARGET_BYTES: usize = 1 << 20; // 1 MiB

/// Repeat `seed` until the result is at least `TARGET_BYTES` long.
fn repeat_to_size(seed: &str) -> String {
    let repetitions = (TARGET_BYTES / seed.len()) + 1;
    seed.repeat(repetitions)
}

fn make_pure_cjk() -> String {
    repeat_to_size("我们喜欢北京烤鸭和上海小笼包也喜欢广州早茶")
}

fn make_mixed() -> String {
    repeat_to_size("Hello世界test测试foo你好bar数据baz中文")
}

fn make_pure_ascii() -> String {
    repeat_to_size("The quick brown fox jumps over the lazy dog. ")
}

/// CJK seed with heavy coverage of 不 (U+4E0D) and 一 (U+4E00) to
/// exercise the sandhi rewrite rules (not the presence-check fast
/// path). Roughly every third CJK character is 不 or 一.
fn make_sandhi_heavy() -> String {
    repeat_to_size("不对一样不同一个不是一天不好一年不会一定不要一起")
}

/// CJK text with CJK sentence punctuation ("。", "！", "？") so that
/// `segment_parallel` can actually split this at safe boundaries.
/// Used by the Approach-F parallel max-match benches.
fn make_cjk_punctuated() -> String {
    repeat_to_size(
        "我们喜欢北京烤鸭和上海小笼包。也喜欢广州早茶！\
         这是一段测试数据，用于评估分词器在长文本上的表现。\
         北京大学位于北京市海淀区。中国科学院是中国最高学术机构？",
    )
}

// ---------------------------------------------------------------------------
//  Segmentation benchmarks
// ---------------------------------------------------------------------------

fn bench_segment(c: &mut Criterion) {
    let ju = Judou::new();
    let cjk = make_pure_cjk();
    let mixed = make_mixed();
    let ascii = make_pure_ascii();

    let mut group = c.benchmark_group("segment");

    group.throughput(Throughput::Bytes(cjk.len() as u64));
    group.bench_with_input(BenchmarkId::new("dag", "cjk"), &cjk, |b, input| {
        b.iter(|| ju.segment(input, SegmentMode::Dag));
    });

    group.throughput(Throughput::Bytes(mixed.len() as u64));
    group.bench_with_input(BenchmarkId::new("dag", "mixed"), &mixed, |b, input| {
        b.iter(|| ju.segment(input, SegmentMode::Dag));
    });

    group.throughput(Throughput::Bytes(ascii.len() as u64));
    group.bench_with_input(BenchmarkId::new("dag", "ascii"), &ascii, |b, input| {
        b.iter(|| ju.segment(input, SegmentMode::Dag));
    });

    // Forward/Reverse/Bidirectional on >64 KiB CJK input — exercises the
    // parallel max-match path. Uses the
    // punctuated CJK seed so `find_split_points` succeeds and the
    // scoped-thread workers actually engage.
    let cjk_punct = make_cjk_punctuated();

    group.throughput(Throughput::Bytes(cjk_punct.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("forward", "cjk"),
        &cjk_punct,
        |b, input| {
            b.iter(|| ju.segment(input, SegmentMode::Forward));
        },
    );

    group.throughput(Throughput::Bytes(cjk_punct.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("reverse", "cjk"),
        &cjk_punct,
        |b, input| {
            b.iter(|| ju.segment(input, SegmentMode::Reverse));
        },
    );

    group.throughput(Throughput::Bytes(cjk_punct.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("bidirectional", "cjk"),
        &cjk_punct,
        |b, input| {
            b.iter(|| ju.segment(input, SegmentMode::Bidirectional));
        },
    );

    // Also benchmark Dag on the same punctuated input to confirm the
    // parallel DAG path still benefits.
    group.throughput(Throughput::Bytes(cjk_punct.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("dag", "cjk_punct"),
        &cjk_punct,
        |b, input| {
            b.iter(|| ju.segment(input, SegmentMode::Dag));
        },
    );

    group.finish();
}

// ---------------------------------------------------------------------------
//  Conversion benchmarks
// ---------------------------------------------------------------------------

fn bench_convert(c: &mut Criterion) {
    let ju = Judou::new();
    let cjk = make_pure_cjk();
    let mixed = make_mixed();
    let ascii = make_pure_ascii();

    let mut group = c.benchmark_group("convert");

    group.throughput(Throughput::Bytes(cjk.len() as u64));
    group.bench_with_input(BenchmarkId::new("simplified", "cjk"), &cjk, |b, input| {
        b.iter(|| ju.to_simplified(input));
    });

    group.throughput(Throughput::Bytes(mixed.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("simplified", "mixed"),
        &mixed,
        |b, input| {
            b.iter(|| ju.to_simplified(input));
        },
    );

    group.throughput(Throughput::Bytes(ascii.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("simplified", "ascii"),
        &ascii,
        |b, input| {
            b.iter(|| ju.to_simplified(input));
        },
    );

    group.finish();
}

// ---------------------------------------------------------------------------
//  Pinyin benchmarks
// ---------------------------------------------------------------------------

fn bench_pinyin(c: &mut Criterion) {
    let ju = Judou::new();
    let cjk = make_pure_cjk();
    let mixed = make_mixed();
    let ascii = make_pure_ascii();
    let sandhi_heavy = make_sandhi_heavy();

    let mut group = c.benchmark_group("pinyin");

    group.throughput(Throughput::Bytes(cjk.len() as u64));
    group.bench_with_input(BenchmarkId::new("tonemark", "cjk"), &cjk, |b, input| {
        b.iter(|| ju.pinyin(input, PinyinStyle::ToneMark));
    });

    group.throughput(Throughput::Bytes(mixed.len() as u64));
    group.bench_with_input(BenchmarkId::new("tonemark", "mixed"), &mixed, |b, input| {
        b.iter(|| ju.pinyin(input, PinyinStyle::ToneMark));
    });

    group.throughput(Throughput::Bytes(ascii.len() as u64));
    group.bench_with_input(BenchmarkId::new("tonemark", "ascii"), &ascii, |b, input| {
        b.iter(|| ju.pinyin(input, PinyinStyle::ToneMark));
    });

    group.throughput(Throughput::Bytes(sandhi_heavy.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("tonemark", "sandhi_heavy"),
        &sandhi_heavy,
        |b, input| {
            b.iter(|| ju.pinyin(input, PinyinStyle::ToneMark));
        },
    );

    group.finish();
}

// ---------------------------------------------------------------------------
//  Pipeline benchmarks
// ---------------------------------------------------------------------------

fn bench_pipeline(c: &mut Criterion) {
    let ju = Judou::new();
    let cjk = make_pure_cjk();
    let mixed = make_mixed();

    let mut group = c.benchmark_group("pipeline");

    group.throughput(Throughput::Bytes(cjk.len() as u64));
    group.bench_with_input(BenchmarkId::new("full", "cjk"), &cjk, |b, input| {
        b.iter(|| {
            ju.pipeline(input)
                .segment(SegmentMode::Dag)
                .to_simplified()
                .pinyin(PinyinStyle::ToneMark)
                .run()
        });
    });

    group.throughput(Throughput::Bytes(mixed.len() as u64));
    group.bench_with_input(BenchmarkId::new("full", "mixed"), &mixed, |b, input| {
        b.iter(|| {
            ju.pipeline(input)
                .segment(SegmentMode::Dag)
                .to_simplified()
                .pinyin(PinyinStyle::ToneMark)
                .run()
        });
    });

    group.finish();
}

// ---------------------------------------------------------------------------
//  SIMD primitive benchmarks
// ---------------------------------------------------------------------------

fn bench_simd(c: &mut Criterion) {
    let ascii_bytes = make_pure_ascii().into_bytes();
    let mixed_bytes = make_mixed().into_bytes();

    // Prepare codepoint arrays for bulk_map and pinyin_gather.
    // Fill with CJK codepoints (U+4E00..U+9FFF range, cycling).
    let num_codepoints = TARGET_BYTES / 4; // one u32 per element
    let cjk_codepoints: Vec<u32> = (0..num_codepoints as u32)
        .map(|i| scalar::CJK_BASE + (i % (scalar::CJK_LAST - scalar::CJK_BASE + 1)))
        .collect();

    // Dummy tables sized to CJK_TABLE_LEN.
    let map_table: Vec<u32> = (0..scalar::CJK_TABLE_LEN as u32).collect();
    let pinyin_table: Vec<u16> = (0..scalar::CJK_TABLE_LEN as u16).collect();

    let mut group = c.benchmark_group("simd");

    // ascii_skip: pure ASCII bytes
    group.throughput(Throughput::Bytes(ascii_bytes.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("ascii_skip", "ascii"),
        &ascii_bytes,
        |b, input| {
            b.iter(|| simd::ascii_skip(input));
        },
    );

    // cjk_classify: mixed UTF-8 bytes (processes 64 bytes at a time via bitmask)
    // Benchmark the function call in a loop over chunks to get meaningful throughput.
    group.throughput(Throughput::Bytes(mixed_bytes.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("cjk_classify", "mixed"),
        &mixed_bytes,
        |b, input| {
            b.iter(|| {
                let mut offset = 0;
                let mut total = 0u64;
                while offset < input.len() {
                    let end = (offset + 64).min(input.len());
                    total |= simd::cjk_classify(&input[offset..end]);
                    offset += 64;
                }
                total
            });
        },
    );

    // bulk_map: CJK codepoints through a u32 table
    let cp_byte_size = (cjk_codepoints.len() * std::mem::size_of::<u32>()) as u64;
    group.throughput(Throughput::Bytes(cp_byte_size));
    group.bench_with_input(
        BenchmarkId::new("bulk_map", "cjk_codepoints"),
        &cjk_codepoints,
        |b, cps| {
            let mut output = vec![0u32; cps.len()];
            b.iter(|| {
                simd::bulk_map(cps, &map_table, &mut output);
            });
        },
    );

    // pinyin_gather: CJK codepoints through a u16 table
    group.throughput(Throughput::Bytes(cp_byte_size));
    group.bench_with_input(
        BenchmarkId::new("pinyin_gather", "cjk_codepoints"),
        &cjk_codepoints,
        |b, cps| {
            let mut output = vec![0u16; cps.len()];
            b.iter(|| {
                simd::pinyin_gather(cps, &pinyin_table, &mut output);
            });
        },
    );

    group.finish();
}

// ---------------------------------------------------------------------------
//  v0.2 pinyin_ref vs pinyin owned
// ---------------------------------------------------------------------------

fn bench_pinyin_vs_pinyin_ref(c: &mut Criterion) {
    let ju = Judou::new();
    let input = "中国人民银行".repeat(1024);
    let mut g = c.benchmark_group("pinyin_tonemark");
    g.throughput(Throughput::Bytes(input.len() as u64));
    g.bench_function("pinyin_owned", |b| {
        b.iter(|| ju.pinyin(&input, PinyinStyle::ToneMark))
    });
    g.bench_function("pinyin_ref", |b| {
        b.iter(|| ju.pinyin_ref(&input, PinyinStyle::ToneMark))
    });
    g.finish();
}

// ---------------------------------------------------------------------------
//  v0.2 threaded segmentation scaling
// ---------------------------------------------------------------------------

fn bench_segment_threaded(c: &mut Criterion) {
    use std::sync::Arc;
    use std::thread;
    let ju = Arc::new(Judou::new());
    let input: &'static str = "中国人民银行中国人民银行中国人民银行";
    let mut g = c.benchmark_group("segment_threaded");
    for threads in [1usize, 2, 4, 8] {
        g.bench_function(format!("threads_{threads}"), |b| {
            b.iter(|| {
                let handles: Vec<_> = (0..threads)
                    .map(|_| {
                        let j = Arc::clone(&ju);
                        thread::spawn(move || {
                            for _ in 0..64 {
                                let _ = j.segment(input, SegmentMode::Dag);
                            }
                        })
                    })
                    .collect();
                for h in handles {
                    h.join().unwrap();
                }
            })
        });
    }
    g.finish();
}

// ---------------------------------------------------------------------------
//  v0.3 per-style pinyin sweep + ref vs owned zero-alloc
// ---------------------------------------------------------------------------

fn bench_pinyin_all_styles(c: &mut Criterion) {
    let ju = Judou::new();
    let input = make_pure_cjk();
    let mut g = c.benchmark_group("pinyin/styles_cjk_1MiB");
    g.throughput(Throughput::Bytes(input.len() as u64));
    for &style in &[
        PinyinStyle::Plain,
        PinyinStyle::ToneMark,
        PinyinStyle::ToneNumber,
        PinyinStyle::ToneNumberInline,
        PinyinStyle::Initial,
        PinyinStyle::FirstLetter,
        PinyinStyle::Final,
        PinyinStyle::FinalPlain,
        PinyinStyle::FinalToneNumber,
        PinyinStyle::Bopomofo,
        PinyinStyle::BopomofoFirst,
    ] {
        g.bench_function(format!("{style:?}"), |b| {
            b.iter(|| {
                black_box(ju.pinyin(black_box(&input), style));
            })
        });
    }
    g.finish();
}

fn bench_pinyin_ref_zero_alloc(c: &mut Criterion) {
    let ju = Judou::new();
    let input = make_pure_cjk();
    let mut g = c.benchmark_group("pinyin/ref_vs_owned_1MiB");
    g.throughput(Throughput::Bytes(input.len() as u64));
    g.bench_function("tonemark_ref", |b| {
        b.iter(|| {
            black_box(ju.pinyin_ref(black_box(&input), PinyinStyle::ToneMark));
        })
    });
    g.bench_function("tonemark_owned", |b| {
        b.iter(|| {
            black_box(ju.pinyin(black_box(&input), PinyinStyle::ToneMark));
        })
    });
    g.finish();
}

// ---------------------------------------------------------------------------
//  Non-repetitive real-text benches
// ---------------------------------------------------------------------------

const MODES: [(&str, SegmentMode); 4] = [
    ("dag", SegmentMode::Dag),
    ("forward", SegmentMode::Forward),
    ("reverse", SegmentMode::Reverse),
    ("bidirectional", SegmentMode::Bidirectional),
];

/// Benches on the 1 MiB `real` corpus (`corpus::real_text`): CJK words
/// sampled by dictionary frequency, CJK punctuation, a newline every 400
/// words. `real_trad` is the same text converted to Traditional Chinese,
/// `real_mixed` the ASCII-mixed variant (`corpus::real_mixed_text`).
///
/// `segment/<mode>_serial/real` drives one [`Segmenter`] directly
/// (single-threaded). `segment/<mode>/real` goes through
/// [`Judou::segment`], which splits the input at sentence punctuation and
/// newlines and segments the chunks on scoped worker threads.
fn bench_real(c: &mut Criterion) {
    let ju = Judou::new();
    let real = corpus::real_text(corpus::TARGET_BYTES);
    let real_trad = ju.to_traditional(&real);
    let real_mixed = corpus::real_mixed_text(corpus::TARGET_BYTES);
    let cjk = make_pure_cjk();
    let mut seg = Segmenter::new(DictData::global());

    let mut group = c.benchmark_group("segment");
    group.throughput(Throughput::Bytes(real.len() as u64));
    for (name, mode) in MODES {
        group.bench_with_input(
            BenchmarkId::new(format!("{name}_serial"), "real"),
            &real,
            |b, input| {
                b.iter(|| seg.segment(input, mode).len());
            },
        );
    }
    for (name, mode) in MODES {
        group.bench_with_input(BenchmarkId::new(name, "real"), &real, |b, input| {
            b.iter(|| ju.segment(input, mode));
        });
    }
    group.throughput(Throughput::Bytes(real_mixed.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("dag_serial", "real_mixed"),
        &real_mixed,
        |b, input| {
            b.iter(|| seg.segment(input, SegmentMode::Dag).len());
        },
    );
    group.finish();

    let mut group = c.benchmark_group("convert");
    group.throughput(Throughput::Bytes(real_trad.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("simplified", "real_trad"),
        &real_trad,
        |b, input| {
            b.iter(|| ju.to_simplified(input));
        },
    );
    group.throughput(Throughput::Bytes(real.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("traditional", "real"),
        &real,
        |b, input| {
            b.iter(|| ju.to_traditional(input));
        },
    );
    group.throughput(Throughput::Bytes(cjk.len() as u64));
    group.bench_with_input(BenchmarkId::new("traditional", "cjk"), &cjk, |b, input| {
        b.iter(|| ju.to_traditional(input));
    });
    group.finish();

    let mut group = c.benchmark_group("pinyin");
    group.throughput(Throughput::Bytes(real.len() as u64));
    for (name, style) in [
        ("plain", PinyinStyle::Plain),
        ("tonemark", PinyinStyle::ToneMark),
        ("tone_number", PinyinStyle::ToneNumber),
    ] {
        group.bench_with_input(BenchmarkId::new(name, "real"), &real, |b, input| {
            b.iter(|| ju.pinyin(input, style));
        });
    }
    group.bench_with_input(
        BenchmarkId::new("heteronym_tonemark", "real"),
        &real,
        |b, input| {
            b.iter(|| ju.pinyin_heteronym(input, PinyinStyle::ToneMark));
        },
    );
    group.finish();

    let mut group = c.benchmark_group("pipeline");
    group.throughput(Throughput::Bytes(real.len() as u64));
    group.bench_with_input(BenchmarkId::new("full", "real"), &real, |b, input| {
        b.iter(|| {
            ju.pipeline(input)
                .segment(SegmentMode::Dag)
                .to_simplified()
                .pinyin(PinyinStyle::ToneMark)
                .run()
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
//  Criterion harness
// ---------------------------------------------------------------------------

criterion_group!(
    benches,
    bench_segment,
    bench_convert,
    bench_pinyin,
    bench_pipeline,
    bench_simd,
    bench_pinyin_vs_pinyin_ref,
    bench_segment_threaded,
    bench_pinyin_all_styles,
    bench_pinyin_ref_zero_alloc,
    bench_real,
);
criterion_main!(benches);
