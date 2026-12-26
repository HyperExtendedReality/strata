//! Two 32-thread groups of a console wave32 program in one 64-lane host wave
//! (`STRATA_PAIR_GROUPS`): each keeps its own group id, local ids, first lane
//! and LDS.

use strata_gpu::runner::{ComputeRunner, pair_groups_axis};
use strata_shader::spirv::emit_spirv;
use strata_shader::ssa::{SsaModule, SsaOp, Ty};

const WORDS: usize = 8;

fn shader(group: [u32; 3]) -> Vec<u32> {
    let mut m = SsaModule::new(group);
    m.stage_config.console_wave = 32;
    m.stage_config.declared_lds_dwords = 64;
    m.uses_lds = true;
    let k = |m: &mut SsaModule, v| m.emit(0, Ty::U32, SsaOp::ConstU32(v));
    let [zero, two, row] = [0, 2, 0x100].map(|v| k(&mut m, v));
    let width = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(2));
    let gx = m.emit(0, Ty::U32, SsaOp::GroupId(0));
    let gy = m.emit(0, Ty::U32, SsaOp::GroupId(1));
    let lx = m.emit(0, Ty::U32, SsaOp::LocalThreadId(0));
    let ly = m.emit(0, Ty::U32, SsaOp::LocalThreadId(1));
    let index = m.emit(0, Ty::U32, SsaOp::LocalThreadIndex);
    let tx = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
    let ty = m.emit(0, Ty::U32, SsaOp::ThreadId(1));
    // Which group this is, told apart by every lane of it.
    let scaled = m.emit(0, Ty::U32, SsaOp::MulU32(gy, row));
    let name = m.emit(0, Ty::U32, SsaOp::AddU32(scaled, gx));
    let tagged = m.emit(0, Ty::U32, SsaOp::AddU32(name, index));
    let at = m.emit(0, Ty::U32, SsaOp::ShlU32(index, two));
    m.emit(
        0,
        Ty::U32,
        SsaOp::LdsStoreU32 {
            byte_addr: at,
            val: tagged,
        },
    );
    let first_slot = m.emit(0, Ty::U32, SsaOp::LdsLoadU32 { byte_addr: zero });
    let first_lane = m.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(tagged));
    // out[(ty * width + tx) * WORDS]
    let line = m.emit(0, Ty::U32, SsaOp::MulU32(ty, width));
    let cell = m.emit(0, Ty::U32, SsaOp::AddU32(line, tx));
    let bytes = k(&mut m, WORDS as u32 * 4);
    let offset = m.emit(0, Ty::U32, SsaOp::MulU32(cell, bytes));
    let offset = m.emit(
        0,
        Ty::U64,
        SsaOp::PackU64 {
            lo: offset,
            hi: zero,
        },
    );
    let lo = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
    let hi = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(1));
    let base = m.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi });
    let addr = m.emit(0, Ty::U64, SsaOp::AddU64(base, offset));
    for (byte_offset, values) in [
        (0, vec![gx, gy]),
        (8, vec![lx, ly]),
        (16, vec![index, first_slot]),
        (24, vec![first_lane, tagged]),
    ] {
        m.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset,
                values,
            },
        );
    }
    emit_spirv(&m)
}

#[test]
fn paired_groups_keep_their_own_ids_wave_and_lds() {
    let runner = match ComputeRunner::new() {
        Ok(runner) => runner,
        Err(error) => {
            eprintln!("No Vulkan compute device: {error}");
            return;
        }
    };
    // (group, axis paired, dispatches: an even count along it runs paired, an
    // odd one as written)
    for (group, axis, runs) in [
        ([4u32, 8, 1], 1, [[2u32, 4, 1], [2, 3, 1]]),
        ([8, 4, 1], 1, [[2, 4, 1], [2, 3, 1]]),
        ([32, 1, 1], 0, [[4, 2, 1], [3, 2, 1]]),
    ] {
        let spirv = shader(group);
        assert_eq!(pair_groups_axis(&spirv), Some(axis), "{group:?}");
        check(&runner, &spirv, group, runs);
    }
}

fn check(runner: &ComputeRunner, spirv: &[u32], group: [u32; 3], runs: [[u32; 3]; 2]) {
    let [w, h, _] = group;
    for groups in runs {
        let width = groups[0] * w;
        let cells = (width * groups[1] * h) as usize;
        let mut output = runner.alloc_bda_buffer((cells * WORDS * 4) as u64).unwrap();
        // SAFETY: the dispatch has not started and the buffer covers the slice.
        unsafe { output.as_mut_slice::<u32>(cells * WORDS) }.fill(u32::MAX);
        let mut push = [0u8; 12];
        push[..8].copy_from_slice(&output.bda.to_le_bytes());
        push[8..].copy_from_slice(&width.to_le_bytes());
        runner.dispatch_spirv(spirv, &push, groups).unwrap();
        // SAFETY: the dispatch is synchronous.
        let got = unsafe { output.as_slice::<u32>(cells * WORDS) };
        for (cell, got) in got.chunks_exact(WORDS).enumerate() {
            let (tx, ty) = (cell as u32 % width, cell as u32 / width);
            let (gx, gy, lx, ly) = (tx / w, ty / h, tx % w, ty % h);
            let index = ly * w + lx;
            let name = gy * 0x100 + gx;
            let want = [gx, gy, lx, ly, index, name, name, name + index];
            assert_eq!(got, want, "{group:?} groups {groups:?} thread {tx},{ty}");
        }
        runner.free_bda_buffer(output);
    }
}
