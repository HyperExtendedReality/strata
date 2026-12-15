//! Prints the decoded RDNA2 program(s) of a saved title shader blob.
//!
//! `cargo run -p strata-shader --example dump_program -- <shader.bin>`

fn main() {
    let path = std::env::args().nth(1).expect("a shader file");
    let bytes = std::fs::read(&path).expect("read the shader");
    for p in strata_shader::coverage::extract_programs(&path, &bytes) {
        println!(
            "== {} stage {:?} workgroup {:?}, {} dwords",
            p.source,
            p.stage,
            p.workgroup_size,
            p.words.len()
        );
        for pc in std::env::args()
            .skip(2)
            .filter_map(|a| a.parse::<usize>().ok())
        {
            println!("word {pc}: {:#010x}", p.words.get(pc).copied().unwrap_or(0));
        }
        match strata_shader::rdna2::decode_program(&p.words) {
            Ok(insts) => {
                for i in insts {
                    println!("{i:?}");
                }
            }
            Err(e) => println!("decode failed: {e:?}"),
        }
    }
}
