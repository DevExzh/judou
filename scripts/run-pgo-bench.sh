#!/usr/bin/env bash
# scripts/run-pgo-bench.sh
#
# Run the pinyin Plain gate on the PGO'd binary.
#
# Assumes scripts/build-pgo.sh has already produced a merged profdata at
# $MERGED (default target/pgo/merged.profdata). Forces criterion to use
# the -Cprofile-use binary by setting RUSTFLAGS for `cargo bench`.
#
# Usage:
#   scripts/run-pgo-bench.sh                     # default: Plain 1 MiB gate
#   scripts/run-pgo-bench.sh 'pinyin/'           # all pinyin groups
#   scripts/run-pgo-bench.sh 'styles_cjk_1MiB/'  # all 11 styles

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MERGED="${MERGED:-$ROOT/target/pgo/merged.profdata}"
FILTER="${1:-pinyin/styles_cjk_1MiB/Plain}"

if [[ ! -s "$MERGED" ]]; then
    echo "merged profdata not found at $MERGED" >&2
    echo "run scripts/build-pgo.sh first" >&2
    exit 1
fi

RUSTFLAGS="-Cprofile-use=$MERGED" \
    cargo bench -p judou-core --bench throughput -- "$FILTER"
