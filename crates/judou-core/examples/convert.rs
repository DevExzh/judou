//! Traditional ↔ Simplified conversion: `Judou::to_simplified`,
//! `Judou::to_traditional`, plus composing steps via `convert_chain`
//! and `convert_step`.
//!
//! Run with: `cargo run --example convert -p judou-core`

use judou_core::{ConvertDirection, Judou};

fn main() {
    let ju = Judou::new();

    let traditional = "記憶體容量";
    let simplified = ju.to_simplified(traditional);
    println!("T→S: {traditional}  =>  {simplified}");

    let roundtrip = ju.to_traditional(&simplified);
    println!("S→T: {simplified}  =>  {roundtrip}");

    // Compose steps with a convert_chain.
    let mut chain = ju.convert_chain();
    chain.push(ju.convert_step(ConvertDirection::ToSimplified));
    chain.push(ju.convert_step(ConvertDirection::ToTraditional));
    let chained = chain.convert(traditional);
    println!("T→S→T chain: {traditional}  =>  {chained}");

    // Invariant: converting already-simplified text through T→S is a no-op
    // for the character set we care about here.
    let already_simp = "内存容量";
    assert_eq!(ju.to_simplified(already_simp), already_simp);

    // Invariant: at least one Traditional character in the input mapped to
    // a distinct Simplified codepoint.
    assert_ne!(traditional, simplified);
}
