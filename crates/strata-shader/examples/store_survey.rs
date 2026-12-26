//! Lists the programs of a folder of saved title shaders with their image
//! stores and the descriptor table offsets their image views come from.
//!
//! `cargo run -p strata-shader --example store_survey -- <folder> [least stores]`

fn main() {
    let dir = std::env::args().nth(1).expect("a folder");
    let least: usize = std::env::args()
        .nth(2)
        .and_then(|a| a.parse().ok())
        .unwrap_or(1);
    let files: Vec<_> = std::fs::read_dir(&dir)
        .expect("read the folder")
        .flatten()
        .map(|e| e.path())
        .collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let share = files.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for part in files.chunks(share) {
            s.spawn(move || {
                for path in part {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    let Ok(bytes) = std::fs::read(path) else {
                        continue;
                    };
                    for p in strata_shader::coverage::extract_programs(&name, &bytes) {
                        let Ok(insts) = strata_shader::rdna2::decode_program(&p.words) else {
                            continue;
                        };
                        let text: Vec<String> = insts.iter().map(|i| format!("{i:?}")).collect();
                        let stores = text.iter().filter(|t| t.contains("ImageStore")).count();
                        if stores < least {
                            continue;
                        }
                        let mut views: Vec<u32> = text
                            .iter()
                            .filter(|t| t.contains("SLoadDword") && t.contains("count: 8"))
                            .filter_map(|t| {
                                let at = t.split("offset: ").nth(1)?;
                                at.split(',').next()?.parse().ok()
                            })
                            .collect();
                        views.sort_unstable();
                        views.dedup();
                        println!("{stores} stores {name} views {views:x?}");
                    }
                }
            });
        }
    });
}
