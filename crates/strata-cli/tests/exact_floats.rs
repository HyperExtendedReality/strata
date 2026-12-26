//! A surface drawn twice (depth first, then colour where the depth is EQUAL)
//! needs the same position bit for bit from two programs, so every float
//! operation has to round as the title's program has it, whatever is around it.

use strata_gpu::runner::ComputeRunner;
use strata_shader::ssa::{SsaModule, SsaOp, Stage, Ty, ValueId};

const LANES: usize = 64;
/// Floats each lane reads, and writes.
const IN: usize = 8;
const OUT: usize = 4;

/// Per lane: `out[0]` = a chain of fused steps as in a position, `out[1]` =
/// one step, `out[2]` = one step whose product is used elsewhere too, `out[3]`
/// = a step onto a product. With `alone`, only the chain.
fn program(alone: bool) -> Vec<u32> {
    let mut m = SsaModule::new([LANES as u32, 1, 1]);
    m.stage = Stage::Compute;
    let mut e = |ty, op| m.emit(0, ty, op);
    let lo = e(Ty::U32, SsaOp::PushConstSgpr(0));
    let hi = e(Ty::U32, SsaOp::PushConstSgpr(1));
    let base = e(Ty::U64, SsaOp::PackU64 { lo, hi });
    let lane = e(Ty::U32, SsaOp::LocalThreadIndex);
    let zero = e(Ty::U32, SsaOp::ConstU32(0));
    let mut at = |e: &mut dyn FnMut(Ty, SsaOp) -> ValueId, stride: usize| {
        let stride = e(Ty::U32, SsaOp::ConstU32(stride as u32 * 4));
        let lo = e(Ty::U32, SsaOp::MulU32(lane, stride));
        let off = e(Ty::U64, SsaOp::PackU64 { lo, hi: zero });
        e(Ty::U64, SsaOp::AddU64(base, off))
    };
    let from = at(&mut e, IN);
    let to = at(&mut e, OUT);
    let x: Vec<ValueId> = (0..IN as u32)
        .map(|i| {
            let w = e(
                Ty::U32,
                SsaOp::BdaLoad {
                    addr: from,
                    byte_offset: i * 4,
                    count: 1,
                },
            );
            e(Ty::F32, SsaOp::BitcastU32ToF32(w))
        })
        .collect();
    let p = e(Ty::F32, SsaOp::MulF32(x[0], x[1]));
    let s = e(Ty::F32, SsaOp::FmaF32(x[2], x[3], p));
    let s = e(Ty::F32, SsaOp::FmaF32(x[4], x[5], s));
    let chain = e(Ty::F32, SsaOp::AddF32(x[6], s));
    let mut out = vec![chain];
    if !alone {
        let one = e(Ty::F32, SsaOp::FmaF32(x[0], x[1], x[2]));
        let q = e(Ty::F32, SsaOp::MulF32(x[3], x[4]));
        let shared = e(Ty::F32, SsaOp::FmaF32(x[3], x[4], x[5]));
        let shared = e(Ty::F32, SsaOp::AddF32(shared, q));
        out.extend([one, shared, s]);
    }
    let values = out
        .into_iter()
        .map(|f| e(Ty::U32, SsaOp::BitcastF32ToU32(f)))
        .collect();
    e(
        Ty::U32,
        SsaOp::BdaStore {
            addr: to,
            byte_offset: (LANES * IN * 4) as u32,
            values,
        },
    );
    strata_shader::spirv::emit_spirv(&m)
}

#[test]
fn a_position_rounds_alike_in_two_programs() {
    let runner = ComputeRunner::new().unwrap();
    let floats = LANES * (IN + OUT);
    let mut buffer = runner.alloc_bda_buffer(floats as u64 * 4).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1 << 23) as f32 - 1.0) * 100.0
    };
    let programs = [program(false), program(true)];
    let mut differ = 0;
    for _ in 0..16 {
        let x: Vec<f32> = (0..LANES * IN).map(|_| next()).collect();
        let chains = programs.each_ref().map(|spirv| {
            // SAFETY: a mapped buffer nothing on the GPU uses now.
            let all = unsafe { buffer.as_mut_slice::<f32>(floats) };
            all[..LANES * IN].copy_from_slice(&x);
            all[LANES * IN..].fill(0.0);
            let mut push = [0u8; 128];
            push[..8].copy_from_slice(&buffer.bda.to_le_bytes());
            runner.dispatch_spirv(spirv, &push, [1, 1, 1]).unwrap();
            // SAFETY: the dispatch is done.
            let got = &unsafe { buffer.as_slice::<f32>(floats) }[LANES * IN..];
            got.chunks(OUT).map(|o| o[0].to_bits()).collect::<Vec<_>>()
        });
        assert!(chains[0].iter().any(|v| *v != 0), "nothing was written");
        differ += chains[0]
            .iter()
            .zip(&chains[1])
            .filter(|(a, b)| a != b)
            .count();
    }
    assert_eq!(differ, 0, "positions that differ between the programs");
}
