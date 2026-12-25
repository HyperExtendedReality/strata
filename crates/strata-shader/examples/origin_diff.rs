//! Counts how the image descriptors of saved title shaders are bound, and
//! writes one line per use, to compare two versions of the trace.
//!
//! `cargo run --release -p strata-shader --example origin_diff -- <dir> [part of parts]`

use strata_shader::resource::{ResourceKind, trace_descriptors};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut files: Vec<_> = std::fs::read_dir(&a[1])
        .expect("a folder")
        .flatten()
        .map(|e| e.path())
        .collect();
    files.sort();
    let n = std::thread::available_parallelism().map_or(4, |n| n.get() / 2);
    let out: Vec<String> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n)
            .map(|i| {
                let files = &files;
                s.spawn(move || {
                    let mut out = String::new();
                    for f in files.iter().skip(i).step_by(n) {
                        let Ok(b) = std::fs::read(f) else { continue };
                        let name = f.file_name().unwrap_or_default().to_string_lossy();
                        for p in strata_shader::coverage::extract_programs(&name, &b) {
                            let Ok(insts) = strata_shader::rdna2::decode_program(&p.words) else {
                                continue;
                            };
                            for u in trace_descriptors(&insts) {
                                if matches!(u.kind, ResourceKind::Buffer | ResourceKind::Bvh) {
                                    continue;
                                }
                                let how = if u.looked_up() {
                                    "lookup"
                                } else if u.from_table() {
                                    "table"
                                } else {
                                    "fixed"
                                };
                                out.push_str(&format!(
                                    "{name} {} {:?} {how} {}\n",
                                    u.pc, u.kind, u.resource
                                ));
                            }
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    print!("{}", out.concat());
}
