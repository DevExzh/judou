# judou (句读)

High-performance Chinese text processing library written in Rust.

Provides word segmentation, Traditional/Simplified Chinese conversion, and pinyin lookup with SIMD acceleration across multiple platforms.

## Features

- **Word segmentation** -- DAG + dynamic programming with HMM Viterbi for out-of-vocabulary words, plus forward/reverse/bidirectional maximum match modes
- **T/S conversion** -- Traditional-to-Simplified and Simplified-to-Traditional with phrase-level disambiguation via double-array trie
- **Pinyin** -- Character-to-pinyin with 5 output styles and polyphonic disambiguation
- **SIMD acceleration** -- Platform-adaptive fast paths for ASCII detection, CJK scanning, and batch lookups
- **Multiple interfaces** -- Rust library, CLI binary, C FFI (`cdylib`), and WebAssembly

## Crate Structure

```
judou/
  crates/
    judou-core/     Core library (segmentation, conversion, pinyin, SIMD, trie, dict)
    judou-cli/      Command-line interface (clap-based)
    judou-ffi/      C dynamic library with cbindgen header generation
  wasm/             WebAssembly bindings via wasm-bindgen (standalone, not a workspace member)
```

## Quick Start (Rust)

Add `judou-core` as a dependency:

```toml
[dependencies]
judou-core = { path = "crates/judou-core" }
```

```rust
use judou_core::{Judou, PinyinStyle, SegmentMode};

let ju = Judou::new();

// Word segmentation
let words = ju.segment("我们喜欢北京烤鸭", SegmentMode::Dag);

// Traditional -> Simplified
let simplified = ju.to_simplified("記憶體容量");

// Simplified -> Traditional
let traditional = ju.to_traditional("内存容量");

// Pinyin
let pinyin = ju.pinyin("中国人", PinyinStyle::ToneMark);
// => ["zhōng", "guó", "rén"]

// Fused pipeline
let result = ju.pipeline("我們喜歡聽音樂")
    .segment(SegmentMode::Dag)
    .to_simplified()
    .pinyin(PinyinStyle::ToneMark)
    .run();

if let Some(segs) = result.segment_strs() {
    println!("segments: {:?}", segs);
}
if let Some(conv) = result.converted() {
    println!("converted: {conv}");
}
if let Some(py) = result.pinyin() {
    println!("pinyin: {:?}", py);
}
```

### Segmentation Modes

| Mode | Description |
|------|-------------|
| `Dag` | DAG + DP + HMM -- highest quality, moderate speed |
| `Forward` | Left-to-right maximum match -- fast |
| `Reverse` | Right-to-left maximum match -- fast |
| `Bidirectional` | Forward + reverse, picks fewer singles -- balanced |

### Pinyin Styles

| Style | Example |
|-------|---------|
| `ToneMark` | zhōng guó rén |
| `ToneNumber` | zhong1 guo2 ren2 |
| `Plain` | zhong guo ren |
| `Initial` | zh g r |
| `FirstLetter` | z g r |

## CLI

```bash
cargo install --path crates/judou-cli
```

### Subcommands

```bash
# Word segmentation
echo "我们喜欢北京烤鸭" | judou segment
echo "我们喜欢北京烤鸭" | judou segment --mode forward --delimiter /

# Traditional -> Simplified
echo "記憶體容量" | judou t2s

# Simplified -> Traditional
echo "内存容量" | judou s2t

# Pinyin
echo "中国人" | judou pinyin
echo "中国人" | judou pinyin --style tone-number

# Fused pipeline (text output)
echo "我們喜歡聽音樂" | judou pipeline --segment --t2s --pinyin

# Fused pipeline (JSON output)
echo "我們喜歡聽音樂" | judou pipeline --segment --t2s --pinyin --json
```

All subcommands support `--input <file>` and `--output <file>` for file I/O.

## C FFI

Build the shared library:

```bash
cargo build -p judou-ffi --release
```

This produces `libjudou_ffi.so` (Linux), `libjudou_ffi.dylib` (macOS), or `judou_ffi.dll` (Windows) along with a generated `judou.h` header.

```c
#include "judou.h"

Judou *ju = judou_new();

// Segmentation (mode: 0=Dag, 1=Forward, 2=Reverse, 3=Bidi)
JudouSegments *segs = judou_segment(ju, "我们喜欢北京烤鸭", 0);
size_t len = judou_segments_len(segs);
for (size_t i = 0; i < len; i++) {
    printf("%s ", judou_segments_get(segs, i));
}
judou_segments_free(segs);

// Conversion
char *simplified = judou_to_simplified(ju, "記憶體容量");
printf("%s\n", simplified);
judou_free_string(simplified);

// Pinyin (style: 0=ToneMark, 1=ToneNumber, 2=Plain, 3=Initial, 4=FirstLetter)
JudouPinyin *py = judou_pinyin(ju, "中国人", 0);
size_t py_len = judou_pinyin_len(py);
for (size_t i = 0; i < py_len; i++) {
    printf("%s ", judou_pinyin_get(py, i));
}
judou_pinyin_free(py);

judou_free(ju);
```

### Threads

Large inputs (32 KiB and up) are segmented on several cores; the output is
identical for every thread count. Worker threads are created on first use and
then stay parked for the life of the process, shared by all instances (a call
that finds them busy runs single-threaded). To limit them:

- Rust: `Judou::new().with_max_threads(n)` (`1` = never use worker threads).
- C: `judou_new_with_threads(n)` instead of `judou_new()`.
- Process-wide: set `JUDOU_MAX_THREADS=n` before the first call.

Memory: each instance caches up to one idle segmenter per core (at most 256,
about 0.25 MiB each), and a large DAG call keeps up to 32 MiB of working
buffers for reuse by later calls (inputs up to about 1.5 MiB).

DAG mode keeps one serial step (exact route scoring), which caps its speedup:
beyond 8-16 threads more cores barely help.

A forked child never uses the parent's workers. Do not unload (`dlclose`) the
library once worker threads exist; cap threads at 1 if you need to.

All returned pointers must be freed through their matching `judou_*_free` function. Null pointers are safe to pass to all free functions.

## WebAssembly

```bash
cd wasm
wasm-pack build --target web --out-dir pkg
```

```javascript
import init, { Judou } from './pkg/judou_wasm.js';

await init();
const ju = new Judou();

const words = ju.segment("我们喜欢北京烤鸭", "dag");
const simplified = ju.toSimplified("記憶體容量");
const pinyin = ju.pinyin("中国人", "tone-mark");
```

Mode strings: `"dag"`, `"forward"`, `"reverse"`, `"bidi"`
Style strings: `"tone-mark"`, `"tone-number"`, `"plain"`, `"initial"`, `"first-letter"`

## Cargo Features (`judou-core`)

| Feature | Default | Effect |
|---------|---------|--------|
| `convert-accel` | on | Embeds conversion data derived at build time: the UTF-8 pre-encoded character tables and the exact phrase-walk pre-filters (about 320 KB in total). The first `to_simplified`/`to_traditional` call then does no table construction (about 14/55 µs instead of 83/139 µs in a fresh process), and S->T walks its phrase trie far less often (about 30% faster on real text). Without it the tables are built on first use and phrase tries are walked unfiltered; the output is identical. |
| `serde` | off | `Serialize`/`Deserialize` for public types. |

The WebAssembly crate builds `judou-core` with `default-features = false`: `convert-accel` adds about 320 KB (2.2%) to the release `.wasm` (131 KB, 2.5% gzipped), which outweighs the conversion speedup for most web use. Re-enable it in `wasm/Cargo.toml` if conversion speed matters more than bundle size.

## SIMD Support

The library auto-detects and uses the best available SIMD instruction set at runtime:

| Platform | Instruction Sets |
|----------|-----------------|
| x86_64 | AVX-512BW > AVX2 > SSE4.2 > scalar |
| aarch64 | NEON > scalar |
| wasm32 | simd128 > scalar |
| Other | scalar fallback |

SIMD is used for ASCII fast-lane detection, CJK codepoint scanning, and batch table lookups across segmentation, conversion, and pinyin paths.

## Building

```bash
# Build all workspace crates
cargo build --workspace

# Run the workspace test suite
cargo test --workspace

# Build WASM (separate, not a workspace member)
cd wasm && wasm-pack build --target web --out-dir pkg
```

Requires Rust edition 2024 (nightly or stable 1.85+).

## License

See [`LICENSE`](LICENSE) at the repository root.

Apache-2.0
