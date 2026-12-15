//! Times the translation of a saved compute program (raw little-endian
//! RDNA2 dwords, as Strata saves a translation that runs too long).
//!
//! `cargo run --release -p strata-shader --example time_shader -- <file.bin> [x y z]`

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("a program file");
    let size: Vec<u32> = args.filter_map(|a| a.parse().ok()).collect();
    let wg = [
        size.first().copied().unwrap_or(64),
        size.get(1).copied().unwrap_or(1),
        size.get(2).copied().unwrap_or(1),
    ];
    let bytes = std::fs::read(&path).expect("read the program");
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let decoded = strata_shader::rdna2::decode_program(&words).expect("decode");
    println!("{} dwords, {} instructions", words.len(), decoded.len());
    let t = std::time::Instant::now();
    let r = strata_shader::compile_rdna2_to_spirv_with_decoded(&words, wg);
    println!(
        "translation: {:.2}s, {}",
        t.elapsed().as_secs_f64(),
        match &r {
            Ok((c, _)) => format!("{} SPIR-V words", c.spirv.len()),
            Err(e) => e.to_string(),
        }
    );
}
