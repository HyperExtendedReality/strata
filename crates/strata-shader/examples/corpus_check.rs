//! Translates every saved title shader and groups what failed.
//!
//! `cargo run --release -p strata-shader --example corpus_check -- <dir>... [--out <dir for .spv>] [--every <n>]`

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn main() {
    let mut files = Vec::new();
    let (mut out, mut every) = (None, 1usize);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out = args.next(),
            "--every" => every = args.next().and_then(|n| n.parse().ok()).unwrap_or(1),
            _ => files.extend(
                std::fs::read_dir(&a)
                    .expect("a directory")
                    .flatten()
                    .map(|e| e.path()),
            ),
        }
    }
    files.sort();
    let files: Vec<_> = files.into_iter().step_by(every).collect();
    let next = AtomicUsize::new(0);
    let failed: Mutex<BTreeMap<String, Vec<String>>> = Mutex::default();
    let (programs, words) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(10));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some(f) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Ok(bytes) = std::fs::read(f) else {
                        continue;
                    };
                    let name = f.file_stem().unwrap_or_default().to_string_lossy();
                    for (k, p) in strata_shader::coverage::extract_programs(&name, &bytes)
                        .into_iter()
                        .enumerate()
                    {
                        programs.fetch_add(1, Ordering::Relaxed);
                        let r = std::panic::catch_unwind(|| {
                            strata_shader::coverage::translate_module(&p)
                        });
                        let error = match r {
                            Ok((_, Some(spirv))) => {
                                words.fetch_add(spirv.len(), Ordering::Relaxed);
                                if let Some(dir) = &out {
                                    let b: Vec<u8> =
                                        spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                                    let _ = std::fs::write(format!("{dir}/{name}.{k}.spv"), b);
                                }
                                continue;
                            }
                            Ok((report, None)) => format!("{:?}", report.outcome),
                            Err(_) => "panic".into(),
                        };
                        let mut failed = failed.lock().unwrap_or_else(|e| e.into_inner());
                        failed.entry(error).or_default().push(name.to_string());
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap_or_else(|e| e.into_inner());
    for (e, names) in &failed {
        println!("{} x {e} (as {})", names.len(), names[0]);
    }
    println!(
        "{} programs, {} failed, {} SPIR-V words",
        programs.into_inner(),
        failed.values().map(Vec::len).sum::<usize>(),
        words.into_inner()
    );
}
