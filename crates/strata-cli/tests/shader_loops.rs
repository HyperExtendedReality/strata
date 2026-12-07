//! Runs the compiler's loop and LDS-atomic kernels on the real GPU and checks
//! every thread's result. Skipped (with a note) when no Vulkan device exists.

use strata_gpu::runner::ComputeRunner;
use strata_shader::compile_rdna2_to_spirv;
use strata_shader::test_kernels::*;

fn run(runner: &ComputeRunner, prog: &[u32]) -> Vec<u32> {
    let compiled = compile_rdna2_to_spirv(prog, [64, 1, 1]).expect("compile");
    let mut out = runner.alloc_bda_buffer(64 * 4).unwrap();
    unsafe { out.as_mut_slice::<u32>(64).fill(0xDEAD_BEEF) };
    let mut push = [0u8; 128];
    push[0..8].copy_from_slice(&out.bda.to_le_bytes());
    runner
        .dispatch_spirv(&compiled.spirv, &push, [1, 1, 1])
        .expect("dispatch");
    let got = unsafe { out.as_slice::<u32>(64).to_vec() };
    runner.free_bda_buffer(out);
    got
}

#[test]
fn loop_kernels_compute_the_right_values_on_the_gpu() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let tids: Vec<u32> = (0..64).collect();

    let want: Vec<u32> = tids.iter().map(|t| 4 * t).collect();
    assert_eq!(run(&runner, &uniform_do_while_sum()), want, "do-while");
    assert_eq!(run(&runner, &while_loop_sum()), want, "while");

    let want: Vec<u32> = tids.iter().map(|t| 6 * t).collect();
    assert_eq!(run(&runner, &nested_loops()), want, "nested");

    let want: Vec<u32> = tids.iter().map(|t| (t & 3) + 1).collect();
    assert_eq!(
        run(&runner, &divergent_exec_loop()),
        want,
        "per-lane EXEC exit"
    );

    assert_eq!(
        run(&runner, &lds_atomic_count()),
        vec![64; 64],
        "ds_add_u32"
    );
}

#[test]
fn pair_lds_exchange_returns_both_words_and_updates_memory() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    for (opcode, stride) in [(0x2e, 4), (0x2f, 256)] {
        let mut program = vec![
            v_lshlrev_b32_imm(1, 9, 0),
            v_lshlrev_b32_imm(2, 2, 0),
            v_mov_b32_sgpr(3, 129),
            v_mov_b32_sgpr(4, 130),
            v_mov_b32_sgpr(5, 132),
            v_mov_b32_sgpr(6, 136),
        ];
        program.extend(ds_write_b32(1, 3, 0));
        program.extend(ds_write_b32(1, 4, stride));
        // v[7:8] = swap LDS(v1 + [0, stride]), v5 and v6.
        program.extend([(0b1101_10 << 26) | (opcode << 18) | 0x100, 0x0706_0501]);
        program.extend(ds_read_b32(9, 1, 0));
        program.extend(ds_read_b32(10, 1, stride));
        program.extend([
            v_lshlrev_b32_imm(8, 4, 8),
            v_lshlrev_b32_imm(9, 8, 9),
            v_lshlrev_b32_imm(10, 12, 10),
            v_add_nc_u32(7, 7, 8),
            v_add_nc_u32(7, 7, 9),
            v_add_nc_u32(7, 7, 10),
        ]);
        program.extend(global_store_dword(2, 7, 0, 0));
        program.push(s_endpgm());
        assert_eq!(run(&runner, &program), vec![0x8421; 64]);
    }
}

#[test]
fn null_global_atomics_return_zero() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    // s[2:3] is zero. The signed immediate cancels the byte offset in v1.
    // v2 holds the addend or limit, which must not reach the output.
    for opcode in [0x32, 0x3c] {
        let mut program = vec![v_mov_b32_sgpr(1, 132), v_mov_b32_sgpr(2, 135)];
        program.extend([
            (0b1101_11 << 26) | (opcode << 18) | (1 << 16) | (2 << 14) | 0xffc,
            0x0302_0201,
        ]);
        program.push(v_lshlrev_b32_imm(4, 2, 0));
        program.extend(global_store_dword(4, 3, 0, 0));
        program.push(s_endpgm());
        assert_eq!(run(&runner, &program), vec![0; 64]);
    }
}

#[test]
fn dispatch_limits_reject_oversized_work_without_submitting_partial_batches() {
    use strata_gpu::context::GpuError;
    use strata_gpu::runner::{ListDispatch, ParallelDispatchError};
    let mut runner = match ComputeRunner::new() {
        Ok(runner) => runner,
        Err(error) if strata_gpu::context::require_gpu_from_env() => panic!("{error}"),
        Err(error) => {
            eprintln!("no Vulkan device: skipped ({error})");
            return;
        }
    };
    // Keep the test small while exercising each selected-adapter limit.
    let limits = [1_000, 16, 4];
    runner.max_workgroup_count = limits;
    use strata_shader::rdna2::encode::*;
    let mut prog = vec![v_mov_b32_sgpr(1, 129), v_lshlrev_b32_imm(2, 2, 0)]; // v1 = 1
    prog.extend_from_slice(&global_store_dword(2, 1, 0, 0));
    prog.push(s_endpgm());
    let compiled = compile_rdna2_to_spirv(&prog, [1, 1, 1]).expect("compile");
    let total = limits[0];
    let mut out = runner.alloc_bda_buffer(u64::from(total) * 4).unwrap();
    unsafe { out.as_mut_slice::<u32>(total as usize).fill(0) };
    let mut push = [0u8; 128];
    push[0..8].copy_from_slice(&out.bda.to_le_bytes());
    for groups in [[1_001, 1, 1], [1, 17, 1], [1, 1, 5]] {
        assert!(matches!(
            runner.dispatch_spirv(&compiled.spirv, &push, groups),
            Err(GpuError::DispatchGroups { groups: requested, limits: adapter })
                if requested == groups && adapter == limits
        ));
    }
    let valid = ListDispatch {
        spirv: &compiled.spirv,
        push: &push,
        groups: [total, 1, 1],
    };
    let invalid = ListDispatch {
        groups: [total + 1, 1, 1],
        ..valid
    };
    assert!(matches!(
        runner.try_dispatch_lists_parallel(&[vec![valid], vec![invalid]]),
        Err(ParallelDispatchError::Recording(
            GpuError::DispatchGroups { .. }
        ))
    ));
    assert!(
        unsafe { out.as_slice::<u32>(total as usize) }
            .iter()
            .all(|&value| value == 0)
    );
    runner
        .dispatch_spirv(&compiled.spirv, &push, [total, 1, 1])
        .expect("dispatch");
    let got = unsafe { out.as_slice::<u32>(total as usize).to_vec() };
    runner.free_bda_buffer(out);
    let ran = got.iter().filter(|&&v| v == 1).count();
    assert_eq!(ran, total as usize, "groups that ran");
}
