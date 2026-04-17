fn main() {
    let crate_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let config =
        cbindgen::Config::from_file(format!("{crate_dir}/cbindgen.toml")).unwrap_or_default();

    match cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .with_language(cbindgen::Language::C)
        .generate()
    {
        Ok(bindings) => {
            let out_dir = std::env::var("OUT_DIR").unwrap();
            bindings.write_to_file(format!("{out_dir}/judou.h"));
            bindings.write_to_file(format!("{crate_dir}/judou.h"));
        },
        Err(e) => {
            println!("cargo::warning=cbindgen failed: {e}");
        },
    }
}
