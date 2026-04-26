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

To regenerate these corpora, sample CJK / mixed / polyphone-heavy text
of similar sizes from a public source (for example, a `zh.wikipedia`
dump). Keep each file's byte size close to the table above so PGO
profiles stay representative. After replacing the files:

1. Re-run `scripts/build-pgo.sh` to retrain the profile.
2. Re-run `scripts/run-pgo-bench.sh` to capture fresh numbers.
3. Update any performance numbers in this README that quote results
   measured against these inputs.
