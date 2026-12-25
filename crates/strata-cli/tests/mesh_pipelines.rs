#![cfg(windows)]

//! The expansion pass of an emulated mesh draw is built in the background:
//! asking for it never compiles on the thread that asks.

use std::time::{Duration, Instant};

use strata_gpu::runner::{ComputeRunner, spirv_hash};

#[test]
fn an_unbuilt_expansion_pass_is_not_compiled_by_the_draw() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let words: Vec<u32> = strata_runtime_shaders::CLAMP_DISPATCH_INDIRECT_SPV
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let hash = spirv_hash(&words);
    assert!(!runner.compute_made(hash));
    // Asked outside `deferrable`, as `run_mesh_inner` does. The first answer
    // is "no" however fast the build is; a "yes" was compiled right here.
    assert!(!runner.draw_pass_made(hash, &words));
    let asked = Instant::now();
    while !runner.draw_pass_made(hash, &words) {
        assert!(asked.elapsed() < Duration::from_secs(30), "never built");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(runner.compute_made(hash));

    // One that cannot be built stays left out, and is not queued each time.
    // Its last instruction runs past its end, which Strata refuses itself:
    // the driver crashes on modules that are not valid.
    let broken = [0x0723_0203, 0x0001_0300, 0, 1, 0, 0x00ff_0011];
    let hash = spirv_hash(&broken);
    for _ in 0..20 {
        assert!(!runner.draw_pass_made(hash, &broken));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!runner.compute_made(hash));
}

/// Thousands of records ask for the submission's budget at once: as many run
/// as fit in it, whole, and the word ends at what they took.
#[test]
fn indirect_records_share_the_submissions_budget() {
    const RECORDS: usize = 8192;
    const FIT: u32 = 100;
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let words: Vec<u32> = strata_runtime_shaders::CLAMP_DISPATCH_INDIRECT_SPV
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut src = runner.alloc_bda_buffer(RECORDS as u64 * 12).unwrap();
    let mut dst = runner.alloc_bda_buffer(RECORDS as u64 * 12).unwrap();
    let mut budget = runner.alloc_bda_buffer(16).unwrap();
    // SAFETY: the mapped buffers hold that many words, and no GPU work uses
    // them yet.
    unsafe {
        for record in src.as_mut_slice::<u32>(RECORDS * 3).chunks_exact_mut(3) {
            record.copy_from_slice(&[5, 2, 1]);
        }
        dst.as_mut_slice::<u32>(RECORDS * 3).fill(u32::MAX);
        budget.as_mut_slice::<u32>(4).fill(0);
    }
    let mut pc = [0u8; 88];
    pc[0..8].copy_from_slice(&src.bda.to_le_bytes());
    pc[8..16].copy_from_slice(&dst.bda.to_le_bytes());
    pc[24..28].copy_from_slice(&12u32.to_le_bytes());
    pc[28..32].copy_from_slice(&(RECORDS as u32).to_le_bytes());
    // Ten groups each, a group counted as 64 threads.
    pc[44..48].copy_from_slice(&(FIT * 640).to_le_bytes());
    pc[48..56].copy_from_slice(&budget.bda.to_le_bytes());
    runner
        .dispatch_spirv(&words, &pc, [(RECORDS as u32).div_ceil(64), 1, 1])
        .unwrap();
    // SAFETY: as above; the dispatch is done.
    let (records, used) = unsafe {
        (
            dst.as_slice::<u32>(RECORDS * 3),
            budget.as_slice::<u32>(4)[0],
        )
    };
    let count = |want: [u32; 3]| records.chunks_exact(3).filter(|r| *r == want).count();
    assert_eq!(
        (count([5, 2, 1]), count([0; 3])),
        (FIT as usize, RECORDS - FIT as usize)
    );
    assert_eq!(used, FIT * 10);
}
