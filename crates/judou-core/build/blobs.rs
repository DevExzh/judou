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

/// Write a flat `u8` blob to `{name}.bin` inside `out_dir`. Used for the
/// per-syllable tone table (Task 3) and the flag-variant blobs of Tasks 4-5
/// where each entry is a single byte.
#[allow(dead_code)]
fn write_u8_blob(
    out_dir: &std::path::Path,
    name: &str,
    bytes: &[u8],
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(out_dir.join(format!("{name}.bin")))?;
    f.write_all(bytes)?;
    f.sync_all()
}

/// Write a raw byte blob to `{name}.bin` inside `out_dir`. Used for the
/// Stage 2 Plain string pool, where offsets live in a parallel `u32`
/// table keyed by CJK codepoint instead of a dense entry index.
#[allow(dead_code)]
fn write_bytes_blob(
    out_dir: &std::path::Path,
    name: &str,
    bytes: &[u8],
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(out_dir.join(format!("{name}.bin")))?;
    f.write_all(bytes)?;
    f.sync_all()
}

/// Write a flat `u32` blob (LE) to `{name}.bin` inside `out_dir`. Used by
/// Task 18's `heteronym_codepoints` + `heteronym_offsets` tables.
#[allow(dead_code)]
fn write_u32_blob(
    out_dir: &std::path::Path,
    name: &str,
    values: &[u32],
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(out_dir.join(format!("{name}.bin")))?;
    for v in values {
        f.write_all(&v.to_le_bytes())?;
    }
    f.sync_all()
}

/// Write a flat `u64` blob (LE) to `{name}.bin` inside `out_dir`. Used by
/// Stage 1's `PHRASE_STARTER_BITSET` (328-word bitset covering
/// U+4E00..U+A000, one bit per CJK codepoint).
fn write_u64_blob(
    out_dir: &std::path::Path,
    name: &str,
    values: &[u64],
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(out_dir.join(format!("{name}.bin")))?;
    for v in values {
        f.write_all(&v.to_le_bytes())?;
    }
    f.sync_all()
}

/// Write a flat `u16` blob (LE) to `{name}.bin` inside `out_dir`. Used by
/// Task 18's `heteronym_indices` table (each entry is a syllable index).
#[allow(dead_code)]
fn write_u16_blob(
    out_dir: &std::path::Path,
    name: &str,
    values: &[u16],
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(out_dir.join(format!("{name}.bin")))?;
    for v in values {
        f.write_all(&v.to_le_bytes())?;
    }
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

    #[test]
    fn u8_blob_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "judou-blob-u8-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let data = [1u8, 2, 3, 5, 5];
        write_u8_blob(&tmp, "tones", &data).unwrap();
        let got = std::fs::read(tmp.join("tones.bin")).unwrap();
        assert_eq!(got, data);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
