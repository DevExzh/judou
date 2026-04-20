// Stage 2: generated Plain tables. Real contents are emitted by build.rs
// into `$OUT_DIR/plain_tables.rs`; this shim pulls them into the crate.
include!(concat!(env!("OUT_DIR"), "/plain_tables.rs"));
