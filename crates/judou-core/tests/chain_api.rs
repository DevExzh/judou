// crates/judou-core/tests/chain_api.rs
//
// Integration test for the public `ConvertChain` / `ConvertStep` API exposed
// via `Judou::convert_chain` and `Judou::convert_step`.

use judou_core::{ConvertDirection, Judou};

#[test]
fn judou_convert_chain_end_to_end() {
    let ju = Judou::new();
    let mut chain = ju.convert_chain();
    chain.push(ju.convert_step(ConvertDirection::ToSimplified));

    let result = chain.convert("中國人民的記憶體");

    // Output must not contain any traditional characters that were in the
    // input (國, 憶, 體 are all mapped by the T->S dictionary).
    assert!(!result.contains('國'));
    assert!(!result.contains('憶'));
    assert!(!result.contains('體'));
    // And must contain at least one simplified form.
    assert!(result.contains('国'));
}
