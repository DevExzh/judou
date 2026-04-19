// crates/judou-core/build/blobs.rs
//
// Shared offset/bytes blob helpers used by `build.rs` to emit the syllable-
// style precomputed tables introduced in the pinyin v0.3.0 rework.
//
// This file is `include!`-ed by `build.rs` (for real use at build time) and
// by a `#[cfg(test)]` integration test (so the unit test actually runs under
// `cargo test -p judou-core`). Keep it dependency-free (`std` only) and
// self-contained — no `use` from surrounding scopes.

/// Pack a list of string entries into a flat `(offsets, bytes)` blob.
///
/// The returned `offsets` has length `entries.len() + 1`, with
/// `offsets[0] == 0` and `offsets[N] == bytes.len()`; each entry is then
/// recoverable as `&bytes[offsets[i]..offsets[i+1]]`.
#[allow(dead_code)]
fn build_offset_blob(entries: &[&str]) -> (Vec<u32>, Vec<u8>) {
    let mut offsets = Vec::with_capacity(entries.len() + 1);
    let mut bytes = Vec::new();
    offsets.push(0u32);
    for s in entries {
        debug_assert!(
            bytes.len() + s.len() <= u32::MAX as usize,
            "syllable blob exceeds u32 offset range"
        );
        bytes.extend_from_slice(s.as_bytes());
        offsets.push(bytes.len() as u32);
    }
    (offsets, bytes)
}

/// Write an offset/bytes blob to `{name}_offsets.bin` and `{name}_bytes.bin`
/// inside `out_dir`. Unused until Task 3 wires the first syllable-style blob.
#[allow(dead_code)]
fn write_blob(
    out_dir: &std::path::Path,
    name: &str,
    offsets: &[u32],
    bytes: &[u8],
) -> std::io::Result<()> {
    use std::io::Write;
    {
        let mut f = std::fs::File::create(out_dir.join(format!("{name}_offsets.bin")))?;
        for off in offsets {
            f.write_all(&off.to_le_bytes())?;
        }
        f.sync_all()?;
    }
    let mut f = std::fs::File::create(out_dir.join(format!("{name}_bytes.bin")))?;
    f.write_all(bytes)?;
    f.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_roundtrip() {
        let inputs = vec!["a", "", "zhōng", "bù"];
        let (offs, bytes) = build_offset_blob(&inputs);
        assert_eq!(offs.len(), 5);
        assert_eq!(offs[0], 0);
        assert_eq!(offs[4] as usize, bytes.len());
        for (i, s) in inputs.iter().enumerate() {
            let slice = &bytes[offs[i] as usize..offs[i + 1] as usize];
            assert_eq!(std::str::from_utf8(slice).unwrap(), *s);
        }
    }
}
