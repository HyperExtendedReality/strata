//! What the driver makes of a compute or pixel SPIR-V module that needs only the push
//! block: registers, scratch and the hardware program.
//!
//! `STRATA_SHADER_INFO=1 cargo run --release -p strata-gpu --example
//! driver_shader -- <file.spv> [listing.txt]`

fn main() {
    let mut args = std::env::args().skip(1);
    let bytes = std::fs::read(args.next().expect("a SPIR-V file")).expect("read it");
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let runner = strata_gpu::runner::ComputeRunner::new().expect("a device");
    // OpEntryPoint's execution model: 4 is a pixel shader.
    let mut at = 5;
    while words[at] & 0xffff != 15 {
        at += (words[at] >> 16) as usize;
    }
    let d = if words[at + 1] == 4 {
        runner.driver_pixel(&words)
    } else {
        runner.driver_shader(&words)
    };
    let d = d
        .expect("a pipeline")
        .expect("STRATA_SHADER_INFO=1 and VK_AMD_shader_info");
    println!(
        "{} VGPRs, {} SGPRs, {} scratch bytes, {} bytes of code",
        d.vgprs, d.sgprs, d.scratch_bytes, d.code_bytes
    );
    match args.next() {
        Some(out) => std::fs::write(out, d.disassembly).expect("write the listing"),
        None => println!("{}", d.disassembly),
    }
}
