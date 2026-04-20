// crates/judou-core/tests/build_blobs.rs
//
// Integration test that exercises the offset/bytes blob helper living in
// `build/blobs.rs`. The same source file is `include!`-ed by `build.rs` so
// the build script and the test harness stay in sync without duplication.
//
// We wrap the include in a private module so the helper's
// `#[cfg(test)] mod tests` inside blobs.rs fires under `cargo test -p judou-core`.

#[allow(dead_code)]
mod blobs {
    include!("../build/blobs.rs");
}
