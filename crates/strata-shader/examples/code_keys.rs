//! Prints the length and FNV-1a of the code of saved title shaders: the keys of
//! the fixes for single programs, and `fixed` with the number of changed words
//! for those Strata has a fix for.
//!
//! `cargo run -p strata-shader --example code_keys -- <folder>...`

fn main() {
    for dir in std::env::args().skip(1) {
        for entry in std::fs::read_dir(&dir).expect("a folder").flatten() {
            let path = entry.path();
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            for p in strata_shader::coverage::extract_programs(&name, &bytes) {
                let code: Vec<u8> = p.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let fixed = strata_shader::title_fixes::fixed(&p.words);
                let changed = fixed.iter().zip(&p.words).filter(|(a, b)| a != b).count();
                println!(
                    "{} {:016x} {name}{}",
                    code.len(),
                    strata_shader::water_tile::fnv1a_64(&code),
                    if changed > 0 {
                        format!(" fixed {changed}")
                    } else {
                        String::new()
                    }
                );
            }
        }
    }
}
