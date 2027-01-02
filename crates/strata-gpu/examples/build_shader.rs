//! Builds compute SPIR-V modules one after another through a pipeline cache on disk,
//! and says what each took: a program so large that it needs all the PC's memory can
//! be built here, with no game beside it. Stops by itself when little memory is free.
//!
//! `cargo run --release -p strata-gpu --example build_shader -- <pipelines folder> <file.spv>...`

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use strata_gpu::compilemem::{process_private_bytes, system_memory_figures};

const GIB: f64 = (1u64 << 30) as f64;
/// Under this much free memory the program ends.
const LEAST_FREE: u64 = 4 << 30;

fn main() {
    let mut args = std::env::args().skip(1);
    let root = std::path::PathBuf::from(args.next().expect("a pipelines folder"));
    static PEAK: AtomicU64 = AtomicU64::new(0);
    std::thread::spawn(|| {
        loop {
            PEAK.fetch_max(process_private_bytes().unwrap_or(0), Relaxed);
            if system_memory_figures().is_some_and(|f| f.free_physical < LEAST_FREE) {
                let gib = PEAK.load(Relaxed) as f64 / GIB;
                println!("stopped: little memory free, {gib:.1} GiB used here");
                std::process::exit(3);
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    });
    let runner = strata_gpu::runner::ComputeRunner::new().expect("a device");
    println!("{}", runner.adapter_cache_key());
    runner.enable_pipeline_cache(&root, false);
    for file in args {
        let bytes = std::fs::read(&file).expect("read it");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let before = process_private_bytes().unwrap_or(0);
        PEAK.store(before, Relaxed);
        let began = Instant::now();
        let made = runner.pipeline_for(&words, None);
        println!(
            "{file}: {} bytes, {:.1} s, {:.1} GiB at most, {}",
            bytes.len(),
            began.elapsed().as_secs_f64(),
            PEAK.load(Relaxed).saturating_sub(before) as f64 / GIB,
            made.map_or_else(|e| e.to_string(), |_| "made".into())
        );
    }
}
