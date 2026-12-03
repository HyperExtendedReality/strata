fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "windows" && target_env == "msvc" {
        // Keep host VA below 40-bit console address ceilings by disabling high-entropy ASLR.
        println!("cargo:rustc-link-arg=/HIGHENTROPYVA:NO");
    }
}
