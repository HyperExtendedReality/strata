//! Lists the uses of saved title shaders whose sampler two paths build in
//! registers, and the clamp modes (S# bits 0..9; 0 repeats) of each.
//!
//! `cargo run --release -p strata-shader --example sampler_arms -- <folder>...`

fn main() {
    let (mut programs, mut uses) = (0, 0);
    for dir in std::env::args().skip(1) {
        for entry in std::fs::read_dir(&dir).expect("a folder").flatten() {
            let Ok(bytes) = std::fs::read(entry.path()) else {
                continue;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            for p in strata_shader::coverage::extract_programs(&name, &bytes) {
                let Ok(code) = strata_shader::rdna2::decode_program(&p.words) else {
                    continue;
                };
                let found: Vec<String> = strata_shader::resource::trace_descriptors(&code)
                    .iter()
                    .filter_map(|u| {
                        let (word, other) = u.other_sampler()?;
                        let mine = u.sampler_words?;
                        Some(format!(
                            "{:#x}: word {word} {:o} or {:o}",
                            4 * u.pc,
                            mine[0] & 0x1ff,
                            other[0] & 0x1ff
                        ))
                    })
                    .collect();
                if !found.is_empty() {
                    programs += 1;
                    uses += found.len();
                    println!("{name}: {}", found.join(", "));
                }
            }
        }
    }
    println!("{uses} uses in {programs} programs");
}
