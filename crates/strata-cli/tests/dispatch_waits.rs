#![cfg(windows)]

//! What small dispatches of the title cost the card, each waited for against
//! waited for only where the title does (`ComputeRunner::title_dispatch`).

use std::time::{Duration, Instant};

use strata_gpu::images::ImageBindings;
use strata_gpu::runner::{ComputeRunner, spirv_hash};

const RUN: u64 = 400;

/// `cargo test -p strata-cli --test dispatch_waits -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn small_direct_dispatches() {
    let runner = ComputeRunner::new().expect("a Vulkan device");
    let words: Vec<u32> = strata_runtime_shaders::CLAMP_DISPATCH_INDIRECT_SPV
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let hash = spirv_hash(&words);
    while !runner.draw_pass_made(hash, &words) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let src = runner.alloc_bda_buffer(RUN * 12).unwrap();
    let dst = runner.alloc_bda_buffer(RUN * 12).unwrap();
    let run = |i: u64| {
        let mut pc = [0u8; 88];
        pc[0..8].copy_from_slice(&(src.bda + i * 12).to_le_bytes());
        pc[8..16].copy_from_slice(&(dst.bda + i * 12).to_le_bytes());
        pc[24..28].copy_from_slice(&12u32.to_le_bytes());
        pc[28..32].copy_from_slice(&1u32.to_le_bytes());
        pc[36..40].copy_from_slice(&65535u32.to_le_bytes());
        runner
            .deferrable(|| {
                runner.dispatch_spirv_bound_batch(
                    hash,
                    &words,
                    &[(&pc[..], [1, 1, 1])],
                    &ImageBindings::default(),
                )
            })
            .unwrap();
    };
    let time = |titles: bool| {
        let _batch = runner.open_batch_always();
        let mut best = Duration::MAX;
        for _ in 0..12 {
            for i in 0..RUN {
                if titles {
                    runner.title_dispatch(Default::default(), || run(i));
                } else {
                    run(i);
                }
            }
            let t = Instant::now();
            runner.flush_batch().unwrap();
            best = best.min(t.elapsed());
        }
        best
    };
    println!(
        "{RUN} dispatches: each waited for {:?}, as the title's {:?}",
        time(false),
        time(true)
    );
}
