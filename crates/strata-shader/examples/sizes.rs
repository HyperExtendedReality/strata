//! Size of every program under a folder; with a second folder, also writes
//! each compute program as a recipe `.json` for `blob_bench` and as `.spv`.
use strata_shader::coverage::extract_programs;
fn main() {
    let dir = std::env::args().nth(1).expect("folder of programs");
    let out = std::env::args().nth(2);
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("readable folder")
        .filter_map(|e| Some(e.ok()?.path()))
        .collect();
    files.sort();
    for f in files {
        let (Ok(bytes), Some(name)) = (std::fs::read(&f), f.file_stem()) else {
            continue;
        };
        let name = name.to_string_lossy();
        for p in extract_programs(&name, &bytes) {
            // As the game path builds a compute program.
            let inputs = strata_shader::compute_inputs::of(&p.words);
            let opts = strata_shader::ssa::BuildOptions {
                console_wave: strata_shader::wave::console_wave(&p.words),
                compute_inputs: inputs,
                ..Default::default()
            };
            let threads = inputs.map_or([8, 8, 1], |i| i.threads);
            let spirv = strata_shader::compile_rdna2_with(&p.words, threads, &opts)
                .map(|c| c.spirv)
                .unwrap_or_default();
            println!(
                "{} {:?} {} {}",
                p.source,
                p.stage,
                p.words.len(),
                spirv.len()
            );
            if let Some(out) = &out {
                let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                let json = format!("{{\"Compute\":{{\"code\":{spirv:?}}}}}");
                std::fs::write(format!("{out}/{name}.spv"), bytes).expect("written");
                std::fs::write(format!("{out}/{name}.json"), json).expect("written");
            }
        }
    }
}
