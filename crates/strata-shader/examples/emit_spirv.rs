//! Writes the SPIR-V of a saved compute program (raw little-endian RDNA2
//! dwords, as `STRATA_SPIRV_DUMP` saves them) for `spirv-dis`.
//!
//! `cargo run -p strata-shader --example emit_spirv -- <file.bin> <out.spv> [x y z]`

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("a program file");
    let out = args.next().expect("an output file");
    let size: Vec<u32> = args.filter_map(|a| a.parse().ok()).collect();
    let wg = [
        size.first().copied().unwrap_or(64),
        size.get(1).copied().unwrap_or(1),
        size.get(2).copied().unwrap_or(1),
    ];
    let bytes = std::fs::read(&path).expect("read the program");
    // A title container holds the program and its group size; anything else
    // is the program itself.
    let found = strata_shader::coverage::extract_programs(&path, &bytes);
    let (words, wg) = match found.into_iter().next() {
        Some(p) => (p.words, p.workgroup_size.unwrap_or(wg)),
        None => (
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            wg,
        ),
    };
    match strata_shader::compile_rdna2_to_spirv_with_decoded(&words, wg) {
        Ok((c, _)) => {
            let b: Vec<u8> = c.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&out, b).expect("write");
            println!("{} SPIR-V words", c.spirv.len());
        }
        Err(e) => println!("translation failed: {e}"),
    }
}
