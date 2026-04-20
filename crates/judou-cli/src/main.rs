// crates/judou-cli/src/main.rs

//! `judou` CLI -- command-line interface for Chinese text processing.

use std::borrow::Cow;
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};

use clap::{Parser, Subcommand, ValueEnum};
use judou_core::{Judou, PinyinStyle, SegmentMode};
use serde::Serialize;

// ---------------------------------------------------------------------------
// CLI argument types
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(name = "judou", about = "High-performance Chinese text processing")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Segment Chinese text into words
    Segment {
        /// Segmentation algorithm
        #[arg(long, default_value = "dag")]
        mode: SegmentModeArg,

        /// Delimiter between words
        #[arg(long, default_value = " ")]
        delimiter: String,

        #[command(flatten)]
        io: IoArgs,
    },

    /// Convert Traditional Chinese to Simplified Chinese
    T2s {
        #[command(flatten)]
        io: IoArgs,
    },

    /// Convert Simplified Chinese to Traditional Chinese
    S2t {
        #[command(flatten)]
        io: IoArgs,
    },

    /// Convert Chinese text to pinyin
    Pinyin {
        /// Pinyin output style
        #[arg(long, default_value = "tone-mark")]
        style: PinyinStyleArg,

        /// Show all possible readings for polyphonic characters
        #[arg(long)]
        heteronym: bool,

        #[command(flatten)]
        io: IoArgs,
    },

    /// Fused pipeline: combine segment, convert, and pinyin in one pass
    Pipeline {
        /// Enable segmentation (DAG mode)
        #[arg(long)]
        segment: bool,

        /// Enable Traditional-to-Simplified conversion
        #[arg(long)]
        t2s: bool,

        /// Enable Simplified-to-Traditional conversion
        #[arg(long)]
        s2t: bool,

        /// Enable pinyin conversion (tone-mark style by default)
        #[arg(long)]
        pinyin: bool,

        /// Output as JSON
        #[arg(long)]
        json: bool,

        #[command(flatten)]
        io: IoArgs,
    },
}

#[derive(clap::Args)]
struct IoArgs {
    /// Read input from file instead of stdin
    #[arg(long)]
    input: Option<String>,

    /// Write output to file instead of stdout
    #[arg(long)]
    output: Option<String>,
}

#[derive(Clone, ValueEnum)]
enum SegmentModeArg {
    Dag,
    Forward,
    Reverse,
    Bidi,
    Search,
}

impl SegmentModeArg {
    fn to_mode(&self) -> SegmentMode {
        match self {
            SegmentModeArg::Dag => SegmentMode::Dag,
            SegmentModeArg::Forward => SegmentMode::Forward,
            SegmentModeArg::Reverse => SegmentMode::Reverse,
            SegmentModeArg::Bidi => SegmentMode::Bidirectional,
            SegmentModeArg::Search => SegmentMode::CutForSearch,
        }
    }
}

#[derive(Clone, ValueEnum)]
enum PinyinStyleArg {
    ToneMark,
    ToneNumber,
    Plain,
    Initial,
    FirstLetter,
    Final,
}

impl PinyinStyleArg {
    fn to_style(&self) -> PinyinStyle {
        match self {
            PinyinStyleArg::ToneMark => PinyinStyle::ToneMark,
            PinyinStyleArg::ToneNumber => PinyinStyle::ToneNumber,
            PinyinStyleArg::Plain => PinyinStyle::Plain,
            PinyinStyleArg::Initial => PinyinStyle::Initial,
            PinyinStyleArg::FirstLetter => PinyinStyle::FirstLetter,
            PinyinStyleArg::Final => PinyinStyle::Final,
        }
    }
}

// ---------------------------------------------------------------------------
// JSON output types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct PipelineOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    converted: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pinyin: Option<Vec<Cow<'static, str>>>,
}

// ---------------------------------------------------------------------------
// Line-by-line processing
// ---------------------------------------------------------------------------

/// Process input lines through a callback, writing results to the writer.
fn process_lines<R, W, F>(reader: R, mut writer: W, mut process: F) -> io::Result<()>
where
    R: BufRead,
    W: Write,
    F: FnMut(&str) -> String,
{
    for line_result in reader.lines() {
        let line = line_result?;
        let result = process(&line);
        writeln!(writer, "{}", result)?;
    }
    writer.flush()?;
    Ok(())
}

/// Open a `BufRead` from either a file path or stdin.
fn open_input(path: &Option<String>) -> io::Result<Box<dyn BufRead>> {
    match path {
        Some(p) => {
            let contents = fs::read_to_string(p)?;
            Ok(Box::new(io::Cursor::new(contents)))
        },
        None => Ok(Box::new(io::BufReader::new(io::stdin()))),
    }
}

/// Open a `Write` to either a file path or stdout.
fn open_output(path: &Option<String>) -> io::Result<Box<dyn Write>> {
    match path {
        Some(p) => {
            let file = fs::File::create(p)?;
            Ok(Box::new(BufWriter::new(file)))
        },
        None => Ok(Box::new(BufWriter::new(io::stdout()))),
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() -> io::Result<()> {
    let cli = Cli::parse();
    let ju = Judou::new();

    match cli.command {
        Commands::Segment {
            mode,
            delimiter,
            io: io_args,
        } => {
            let reader = open_input(&io_args.input)?;
            let writer = open_output(&io_args.output)?;
            let seg_mode = mode.to_mode();
            process_lines(reader, writer, |line| {
                let words = ju.segment(line, seg_mode);
                words.join(&delimiter)
            })?;
        },

        Commands::T2s { io: io_args } => {
            let reader = open_input(&io_args.input)?;
            let writer = open_output(&io_args.output)?;
            process_lines(reader, writer, |line| ju.to_simplified(line))?;
        },

        Commands::S2t { io: io_args } => {
            let reader = open_input(&io_args.input)?;
            let writer = open_output(&io_args.output)?;
            process_lines(reader, writer, |line| ju.to_traditional(line))?;
        },

        Commands::Pinyin {
            style,
            heteronym,
            io: io_args,
        } => {
            let reader = open_input(&io_args.input)?;
            let writer = open_output(&io_args.output)?;
            if heteronym {
                let py_style = style.to_style();
                process_lines(reader, writer, |line| {
                    ju.pinyin_heteronym(line, py_style)
                        .into_iter()
                        .map(|alts| {
                            alts.iter()
                                .map(|c| c.as_ref())
                                .collect::<Vec<&str>>()
                                .join(",")
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })?;
            } else {
                let py_style = style.to_style();
                process_lines(reader, writer, |line| {
                    ju.pinyin_ref(line, py_style)
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                })?;
            }
        },

        Commands::Pipeline {
            segment,
            t2s,
            s2t,
            pinyin,
            json,
            io: io_args,
        } => {
            let reader = open_input(&io_args.input)?;
            let writer = open_output(&io_args.output)?;
            process_lines(reader, writer, |line| {
                let mut builder = ju.pipeline(line);

                if segment {
                    builder = builder.segment(SegmentMode::Dag);
                }
                if t2s {
                    builder = builder.to_simplified();
                }
                if s2t {
                    builder = builder.to_traditional();
                }
                if pinyin {
                    builder = builder.pinyin(PinyinStyle::ToneMark);
                }

                let result = builder.run();

                if json {
                    let output = PipelineOutput {
                        segments: result
                            .segment_strs()
                            .map(|s| s.iter().map(|w| w.to_string()).collect()),
                        converted: result.converted().map(|s| s.to_string()),
                        pinyin: result.pinyin().map(|s| s.to_vec()),
                    };
                    serde_json::to_string(&output).unwrap_or_default()
                } else {
                    let mut parts: Vec<String> = Vec::new();

                    if let Some(segs) = result.segment_strs() {
                        parts.push(format!("segments: {}", segs.join(" ")));
                    }
                    if let Some(conv) = result.converted() {
                        parts.push(format!("converted: {conv}"));
                    }
                    if let Some(py) = result.pinyin() {
                        let joined = py
                            .iter()
                            .map(|c| c.as_ref())
                            .collect::<Vec<&str>>()
                            .join(" ");
                        parts.push(format!("pinyin: {joined}"));
                    }

                    parts.join("\n")
                }
            })?;
        },
    }

    Ok(())
}
