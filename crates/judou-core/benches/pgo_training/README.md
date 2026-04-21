# PGO training corpus

These four files are the input set `scripts/build-pgo.sh` feeds to the
instrumented `throughput` bench to generate profile data. They are
committed so any contributor can reproduce a PGO build bit-for-bit.

| File | Size | Role |
|------|------|------|
| `cjk_1mib.txt` | 1 MiB | Mirrors the `styles_cjk_1MiB` gate input. |
| `short_10k.txt` | ~10 KiB | Exercises loop-entry / small-input paths. |
| `mixed.txt` | ~256 KiB | Balanced CJK + ASCII + punctuation. |
| `polyphone_heavy.txt` | ~128 KiB | Biased toward 行、长、中、重、为、和、得、着. |

## Regenerating

Regeneration requires a PR labelled `pgo-retrain`. Use the four
`python3 -c '…'` one-liners recorded in
`docs/superpowers/plans/2026-04-21-pinyin-500mibs.md` (Stage 4, Task 4.2).
After regenerating, re-run `scripts/build-pgo.sh` and `scripts/run-pgo-bench.sh`
and paste the new Plain MiB/s into `docs/PERFORMANCE.md` and the
CHANGELOG entry for the release that ships the change.
