#!/usr/bin/env bash
# scripts/build-pgo.sh
#
# Build judou-core with profile-guided optimisation.
#
# Pipeline (spec §8.3):
#   1. Instrument:  -Cprofile-generate=$PGO_DATA
#   2. Train:       run pgo_train + throughput --quick across committed corpus
#   3. Merge:       llvm-profdata merge -> $MERGED
#   4. Rebuild:     -Cprofile-use=$MERGED
#
# Requirements:
#   - rustup component add llvm-tools-preview
#   - stable toolchain

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PGO_DATA="${PGO_DATA:-/tmp/judou-pgo-data}"
MERGED="${MERGED:-$ROOT/target/pgo/merged.profdata}"

mkdir -p "$PGO_DATA"
rm -f "$PGO_DATA"/*.profraw
mkdir -p "$(dirname "$MERGED")"

# Locate llvm-profdata shipped with llvm-tools-preview.
RUST_SYSROOT="$(rustc --print sysroot)"
LLVM_PROFDATA="$(find "$RUST_SYSROOT" -name llvm-profdata -type f | head -n 1)"
if [[ -z "$LLVM_PROFDATA" ]]; then
    echo "llvm-profdata not found. Run: rustup component add llvm-tools-preview" >&2
    exit 1
fi
echo "Using llvm-profdata: $LLVM_PROFDATA"

echo "==> Step 1/4: instrument"
RUSTFLAGS="-Cprofile-generate=$PGO_DATA" \
    cargo build --release -p judou-core --bench throughput
RUSTFLAGS="-Cprofile-generate=$PGO_DATA" \
    cargo build --release -p judou-core --bench pgo_train --features pgo-training

echo "==> Step 2/4: train (pgo_train across committed corpus)"
PGO_TRAIN_BIN="$(ls -t "$ROOT"/target/release/deps/pgo_train-* 2>/dev/null | grep -v '\.d$' | head -n 1)"
if [[ -z "$PGO_TRAIN_BIN" ]]; then
    echo "pgo_train binary not found under target/release/deps" >&2
    exit 1
fi
"$PGO_TRAIN_BIN"

echo "==> Step 2/4: train (throughput --quick, all 11 styles)"
THROUGHPUT_BIN="$(ls -t "$ROOT"/target/release/deps/throughput-* 2>/dev/null | grep -v '\.d$' | head -n 1)"
if [[ -z "$THROUGHPUT_BIN" ]]; then
    echo "throughput bench binary not found under target/release/deps" >&2
    exit 1
fi
"$THROUGHPUT_BIN" --bench --quick 'pinyin/styles_cjk_1MiB/' || true

echo "==> Step 3/4: merge profdata"
"$LLVM_PROFDATA" merge -o "$MERGED" "$PGO_DATA"/*.profraw

echo "==> Step 4/4: rebuild with -Cprofile-use"
RUSTFLAGS="-Cprofile-use=$MERGED" \
    cargo build --release -p judou-core --bench throughput

echo
echo "PGO build complete."
echo "  profraw dir:      $PGO_DATA"
echo "  merged profdata:  $MERGED"
echo "  final bench bin:  $(ls -t "$ROOT"/target/release/deps/throughput-* | grep -v '\.d$' | head -n 1)"
