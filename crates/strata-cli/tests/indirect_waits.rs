#![cfg(windows)]

//! What a run of small indirect dispatches costs the card, each clamped and
//! waited for on its own, against the clamps first and one wait.

use std::time::{Duration, Instant};

use strata_gpu::images::ImageBindings;
use strata_gpu::runner::{ComputeRunner, spirv_hash};

const RUN: u64 = 400;

fn words() -> Vec<u32> {
    strata_runtime_shaders::CLAMP_DISPATCH_INDIRECT_SPV
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// `cargo test --release -p strata-cli --test indirect_waits -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn a_run_of_indirect_dispatches() {
    let runner = ComputeRunner::new().expect("a Vulkan device");
    let words = words();
    let hash = spirv_hash(&words);
    while !runner.draw_pass_made(hash, &words) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut src = runner.alloc_bda_buffer(RUN * 12).unwrap();
    let mut dst = runner.alloc_bda_buffer(RUN * 12).unwrap();
    // SAFETY: mapped, and no GPU work uses them yet.
    unsafe {
        let groups = std::env::var("GROUPS").map_or(0, |v| v.parse().unwrap());
        src.as_mut_slice::<u32>(RUN as usize * 3).fill(groups);
        dst.as_mut_slice::<u32>(RUN as usize * 3).fill(0);
    }
    let words_of = |i: u64| {
        let mut pc = [0u8; 88];
        pc[0..8].copy_from_slice(&(src.bda + i * 12).to_le_bytes());
        pc[8..16].copy_from_slice(&(dst.bda + i * 12).to_le_bytes());
        pc[24..28].copy_from_slice(&12u32.to_le_bytes());
        pc[28..32].copy_from_slice(&1u32.to_le_bytes());
        pc[36..40].copy_from_slice(&65535u32.to_le_bytes());
        pc
    };
    let clamp = |i: u64| {
        let pc = words_of(i);
        runner
            .deferrable(|| runner.dispatch_internal_spirv_hashed(hash, &words, &pc, [1, 1, 1]))
            .unwrap();
    };
    let run = |i: u64| {
        runner
            .deferrable(|| {
                runner.dispatch_spirv_indirect_bound(
                    hash,
                    &words,
                    &words_of(i),
                    &ImageBindings::default(),
                    dst.buffer,
                    i * 12,
                    1,
                    12,
                )
            })
            .unwrap();
    };
    let time = |grouped: bool| {
        let _batch = runner.open_batch_always();
        let mut best = Duration::MAX;
        for _ in 0..12 {
            for i in 0..RUN {
                runner.beside(grouped && i != 0, || clamp(i));
                if !grouped {
                    runner.mark_compute_barrier_needed();
                    run(i);
                    runner.mark_compute_barrier_needed();
                }
            }
            if grouped {
                runner.mark_compute_barrier_needed();
                (0..RUN).for_each(|i| runner.beside(i % 64 != 0, || run(i)));
            }
            let t = Instant::now();
            runner.flush_batch().unwrap();
            best = best.min(t.elapsed());
        }
        best
    };
    println!(
        "{RUN} pairs: one by one {:?}, together {:?}",
        time(false),
        time(true)
    );
}
