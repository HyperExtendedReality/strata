//! Compares each lane's two consecutive logical Wave64 ballots against a CPU
//! bitmask oracle on the selected Vulkan adapter.

use strata_gpu::runner::ComputeRunner;
use strata_shader::rdna2::{CmpOp, CmpType};
use strata_shader::spirv::emit_spirv;
use strata_shader::ssa::{SsaModule, SsaOp, Ty};

fn ballot_shader(group: [u32; 3]) -> Vec<u32> {
    let mut module = SsaModule::new(group);
    let tid = module.emit(0, Ty::U32, SsaOp::LocalThreadIndex);
    let pattern = module.emit(0, Ty::U32, SsaOp::ConstU32(0x44));
    let zero = module.emit(0, Ty::U32, SsaOp::ConstU32(0));
    let masked = module.emit(0, Ty::U32, SsaOp::AndU32(tid, pattern));
    let predicate = module.emit(
        0,
        Ty::Bool,
        SsaOp::Cmp {
            op: CmpOp::Eq,
            ty: CmpType::U32,
            a: masked,
            b: zero,
        },
    );
    let inverse = module.emit(0, Ty::Bool, SsaOp::LogicalNot(predicate));
    let lo = module.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
    let hi = module.emit(0, Ty::U32, SsaOp::PushConstSgpr(1));
    let base = module.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi });
    let shift = module.emit(0, Ty::U32, SsaOp::ConstU32(4));
    let offset = module.emit(0, Ty::U32, SsaOp::ShlU32(tid, shift));
    let offset = module.emit(
        0,
        Ty::U64,
        SsaOp::PackU64 {
            lo: offset,
            hi: zero,
        },
    );
    let addr = module.emit(0, Ty::U64, SsaOp::AddU64(base, offset));
    for (predicate, byte_offset) in [(predicate, 0), (inverse, 8)] {
        let ballot = module.emit(0, Ty::U64, SsaOp::WaveBallot64(predicate));
        let lower = module.emit(0, Ty::U32, SsaOp::UnpackLoU64(ballot));
        let upper = module.emit(0, Ty::U32, SsaOp::UnpackHiU64(ballot));
        module.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset,
                values: vec![lower, upper],
            },
        );
    }
    emit_spirv(&module)
}

#[test]
fn wave64_ballots_match_cpu_in_partial_and_multidimensional_workgroups() {
    let runner = match ComputeRunner::new() {
        Ok(runner) => runner,
        Err(error) => {
            eprintln!("No Vulkan compute device: {error}");
            return;
        }
    };
    let mut sizes = vec![None];
    if runner.subgroup_size_control {
        sizes.extend(
            [32, 64]
                .into_iter()
                .filter(|size| (runner.min_subgroup_size..=runner.max_subgroup_size).contains(size))
                .map(Some),
        );
    }
    eprintln!(
        "Native subgroup {}, requested subgroup sizes {sizes:?}",
        runner.subgroup_size
    );
    for group in [[7, 3, 1], [8, 8, 1], [9, 3, 3], [8, 4, 4]] {
        let invocations = group.into_iter().product::<u32>();
        let shader = ballot_shader(group);
        let mut output = runner
            .alloc_bda_buffer(u64::from(invocations) * 16)
            .unwrap();
        for &size in &sizes {
            // SAFETY: output covers all invocations and is idle before dispatch.
            unsafe { output.as_mut_slice::<u64>(invocations as usize * 2) }.fill(u64::MAX);
            runner
                .dispatch_spirv_with_subgroup_size(
                    &shader,
                    &output.bda.to_le_bytes(),
                    [1, 1, 1],
                    size,
                )
                .unwrap();
            // SAFETY: dispatch is synchronous and the allocation covers the slice.
            let output = unsafe { output.as_slice::<u64>(invocations as usize * 2) };
            for (lane, pair) in output.chunks_exact(2).enumerate() {
                let base = (lane as u32 / 64) * 64;
                let mut expected = [0u64; 2];
                for thread in base..(base + 64).min(invocations) {
                    let predicate = thread & 0x44 == 0;
                    expected[usize::from(!predicate)] |= 1 << (thread - base);
                }
                assert_eq!(pair, expected, "{group:?} subgroup {size:?} lane {lane}");
            }
        }
        runner.free_bda_buffer(output);
    }
}
