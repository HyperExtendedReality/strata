//! Builds the decompressing half of libdeflate from `third_party/libdeflate`.
//! Its fast paths are picked at run time, so one build suits every processor.

fn main() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/libdeflate");
    println!("cargo:rerun-if-changed={}", root.display());
    let lib = root.join("lib");
    let files = [
        "utils.c",
        "x86/cpu_features.c",
        "arm/cpu_features.c",
        "deflate_decompress.c",
        "zlib_decompress.c",
        "adler32.c",
    ];
    cc::Build::new()
        .include(&root)
        // Its `stdatomic.h` needs C11.
        .std("c11")
        .files(files.map(|f| lib.join(f)))
        .warnings(false)
        .opt_level(2)
        .compile("strata_deflate");
}
