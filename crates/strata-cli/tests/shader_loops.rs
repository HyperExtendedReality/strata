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

fn wave_width(runner: &ComputeRunner) -> usize {
    if runner
        .native_wave64_stages
        .contains(ash::vk::ShaderStageFlags::COMPUTE)
    {
        64
    } else {
        (runner.subgroup_size as usize).clamp(1, 64)
    }
}

fn run_wave64(runner: &ComputeRunner, prog: &[u32]) -> Vec<u32> {
    let compiled = compile_rdna2_to_spirv(prog, [64, 1, 1]).expect("compile");
    let mut out = runner.alloc_bda_buffer(64 * 4).unwrap();
    unsafe { out.as_mut_slice::<u32>(64).fill(0xDEAD_BEEF) };
    let mut push = [0u8; 128];
    push[0..8].copy_from_slice(&out.bda.to_le_bytes());
    let req = (runner
        .native_wave64_stages
        .contains(ash::vk::ShaderStageFlags::COMPUTE)
        && runner.subgroup_size != 64)
        .then_some(64);
    runner
        .dispatch_spirv_with_subgroup_size(&compiled.spirv, &push, [1, 1, 1], req)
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

#[test]
fn a_compare_clears_its_mask_in_the_lanes_outside_exec() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    const VCC: u8 = 106;
    const EXEC: u8 = 126;
    let mut program = vec![
        v_lshlrev_b32_imm(1, 2, 0),
        v_mov_b32_sgpr(2, 128), // v2 = 0
        v_cmp_lt_u32_imm(0, 1),
        s_and_saveexec_b64(10, VCC), // lane 0 only
        v_cmp_eq_u32_imm(0, 5),      // true in lane 5, which is not active
        s_mov_b64(EXEC, 10),
        s_cbranch_vccnz(1),
        v_mov_b32_sgpr(2, 135), // v2 = 7
    ];
    program.extend(global_store_dword(1, 2, 0, 0));
    program.push(s_endpgm());
    assert_eq!(run(&runner, &program), vec![7; 64]);
}

#[test]
fn a_saveexec_reads_its_mask_before_it_overwrites_it() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    const VCC: u8 = 106;
    const EXEC: u8 = 126;
    // `s_and_saveexec_b64 s10, s10`: the title's meshlet cull appends from
    // one thread of 128 this way, and every one of its mesh programs has it.
    let mut program = vec![
        v_lshlrev_b32_imm(1, 2, 0),
        v_mov_b32_sgpr(2, 128), // v2 = 0
        v_cmp_lt_u32_imm(0, 1), // lane 0
        s_mov_b64(10, VCC),
        s_and_saveexec_b64(10, 10),
        v_mov_b32_sgpr(2, 135), // v2 = 7
        s_mov_b64(EXEC, 10),
    ];
    program.extend(global_store_dword(1, 2, 0, 0));
    program.push(s_endpgm());
    let mut expected = vec![0; 64];
    expected[0] = 7;
    assert_eq!(run(&runner, &program), expected);

    // `s_or_saveexec_b64 s10, s10` (opcode 0x25) from lane 0 alone, with
    // s10 = all lanes: every lane, not lane 0 again.
    let or_saveexec = s_and_saveexec_b64(10, 10) + (1 << 8);
    let mut program = vec![
        v_lshlrev_b32_imm(1, 2, 0),
        v_mov_b32_sgpr(2, 128),
        v_cmp_lt_u32_imm(0, 1),
        s_mov_b64(10, EXEC),
        s_mov_b64(EXEC, VCC),
        or_saveexec,
        v_mov_b32_sgpr(2, 135),
    ];
    program.extend(global_store_dword(1, 2, 0, 0));
    program.push(s_endpgm());
    assert_eq!(run(&runner, &program), vec![7; 64]);
}

#[test]
fn a_mask_operation_says_in_scc_whether_a_lane_is_left() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    const VCC: u8 = 106;
    const EXEC: u8 = 126;
    // `s_andn2_b64 s10, exec, vcc` with VCC = the lanes below `limit`, then
    // v2 = 7 unless SCC says none is left.
    let stored = |limit: u8| {
        // Opcode 0x15, two after s_xor_b64.
        let andn2 = s_xor_b64(10, EXEC, VCC) + (2 << 23);
        let mut program = vec![
            v_lshlrev_b32_imm(1, 2, 0),
            v_mov_b32_sgpr(2, 128), // v2 = 0
            v_cmp_lt_u32_imm(0, limit),
            andn2,
            s_cbranch_scc0(1),
            v_mov_b32_sgpr(2, 135), // v2 = 7
        ];
        program.extend(global_store_dword(1, 2, 0, 0));
        program.push(s_endpgm());
        run_wave64(&runner, &program)
    };
    let wave = wave_width(&runner);
    if wave == 64 {
        assert_eq!(stored(32), vec![7; 64]);
        assert_eq!(stored(64), vec![0; 64]);
    } else {
        let half = (wave / 2) as u8;
        assert_eq!(stored(half)[..wave], vec![7; wave]);
        assert_eq!(stored(wave as u8)[..wave], vec![0; wave]);
        assert_eq!(stored(64), vec![0; 64]);
    }
}

#[test]
fn a_scalar_operation_sets_scc_as_the_hardware_does() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    // SOP2: s12 = `op`(a, b); then v2 = 7 where SCC is set.
    let sop2 = |op: u32, a: u8, b: u8| {
        (0b10 << 30) | (op << 23) | (12 << 16) | (u32::from(b) << 8) | u32::from(a)
    };
    let scc = |op: u32, a: u8, b: u8| {
        let mut program = vec![
            v_lshlrev_b32_imm(1, 2, 0),
            v_mov_b32_sgpr(2, 128), // v2 = 0
            sop2(op, a, b),
            s_cbranch_scc0(1),
            v_mov_b32_sgpr(2, 135), // v2 = 7
        ];
        program.extend(global_store_dword(1, 2, 0, 0));
        program.push(s_endpgm());
        run(&runner, &program) == vec![7; 64]
    };
    const MINUS_1: u8 = 193;
    let k = |n: u8| 128 + n;
    // s_add_u32: the carry (`s_addc_u32` puts it in an address's high half).
    assert!(scc(0x00, MINUS_1, k(1)));
    assert!(!scc(0x00, k(5), k(1)));
    // s_sub_u32: the borrow.
    assert!(scc(0x01, k(1), k(2)));
    assert!(!scc(0x01, k(2), k(2)));
    // s_and_b32, s_or_b32, s_xor_b32, s_lshl_b32, s_lshr_b32: not zero.
    for (op, a, b) in [
        (0x0e, 6, 2),
        (0x10, 0, 2),
        (0x12, 3, 2),
        (0x1e, 1, 4),
        (0x20, 16, 4),
    ] {
        assert!(scc(op, k(a), k(b)), "{op:#x}");
    }
    for (op, a, b) in [
        (0x0e, 4, 2),
        (0x10, 0, 0),
        (0x12, 3, 3),
        (0x1e, 0, 4),
        (0x20, 1, 4),
    ] {
        assert!(!scc(op, k(a), k(b)), "{op:#x}");
    }
}

#[test]
fn a_console_compute_program_gets_its_group_and_thread_ids() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::compute_inputs::ComputeInputs;
    use strata_shader::rdna2::encode::*;
    // Two user SGPRs, then the group's x and y; thread x and y in v0, v1.
    let inputs = ComputeInputs {
        rsrc2: (2 << 1) | (1 << 7) | (1 << 8) | (1 << 11),
        threads: [4, 2, 1],
    };
    // v2 = x | y << 2 | group x << 3 | group y << 5: each thread's own slot.
    let mut program = vec![
        v_mov_b32_sgpr(3, 2),
        v_mov_b32_sgpr(4, 3),
        v_lshlrev_b32_imm(1, 2, 1),
        v_lshlrev_b32_imm(3, 3, 3),
        v_lshlrev_b32_imm(4, 5, 4),
        v_add_nc_u32(2, 0, 1),
        v_add_nc_u32(2, 2, 3),
        v_add_nc_u32(2, 2, 4),
        v_lshlrev_b32_imm(5, 2, 2),
    ];
    program.extend(global_store_dword(5, 2, 0, 0));
    program.push(s_endpgm());
    let opts = strata_shader::ssa::BuildOptions {
        compute_inputs: Some(inputs),
        ..Default::default()
    };
    let compiled =
        strata_shader::compile_rdna2_with(&program, inputs.threads, &opts).expect("compile");
    let mut out = runner.alloc_bda_buffer(64 * 4).unwrap();
    unsafe { out.as_mut_slice::<u32>(64).fill(0xDEAD_BEEF) };
    // Root arguments fill the push constants: not what s2 and s3 hold.
    let mut push = [0x5a_u8; 128];
    push[0..8].copy_from_slice(&out.bda.to_le_bytes());
    runner
        .dispatch_spirv(&compiled.spirv, &push, [4, 2, 1])
        .expect("dispatch");
    let got = unsafe { out.as_slice::<u32>(64).to_vec() };
    runner.free_bda_buffer(out);
    assert_eq!(got, (0..64).collect::<Vec<u32>>());
}

/// `prog` as a wave32 console program of 64 threads (two console waves).
fn run_wave32(runner: &ComputeRunner, prog: &[u32]) -> Vec<u32> {
    let opts = strata_shader::ssa::BuildOptions {
        console_wave: 32,
        ..Default::default()
    };
    let compiled = strata_shader::compile_rdna2_with(prog, [64, 1, 1], &opts).expect("compile");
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

/// `v_cmp_<op>_u32 sdst, src0, v[vsrc1]` in its VOP3 form.
fn v_cmp_u32_to(op: u32, sdst: u8, src0: u16, vsrc1: u8) -> [u32; 2] {
    [
        (0b11_0101 << 26) | (op << 16) | u32::from(sdst),
        u32::from(src0) | ((256 + u32::from(vsrc1)) << 9),
    ]
}

/// SOP2 `sdst = op(a, b)`.
fn sop2(op: u32, sdst: u8, a: u8, b: u8) -> u32 {
    (0b10 << 30) | (op << 23) | (u32::from(sdst) << 16) | (u32::from(b) << 8) | u32::from(a)
}

const AND_B32: u32 = 0x0e;
const OR_B32: u32 = 0x10;
const XOR_B32: u32 = 0x12;
const ANDN2_B32: u32 = 0x14;

#[test]
fn a_compare_and_a_saveexec_leave_their_mask_in_the_register() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    const EXEC: u8 = 126;
    // `s_and_saveexec_b32 s9, s9`.
    let saveexec = s_and_saveexec_b64(9, 9) + (0x18 << 8);

    // s9 = the lanes whose thread index is below 5, read as a number.
    let mut program = vec![
        v_lshlrev_b32_imm(1, 2, 0),
        s_mov_b32(9, 135), // an older number: 7
    ];
    program.extend(v_cmp_u32_to(0xc4, 9, 128 + 5, 0)); // 5 > v0
    program.push(v_mov_b32_sgpr(2, 9));
    program.extend(global_store_dword(1, 2, 0, 0));
    program.push(s_endpgm());
    let got = run_wave32(&runner, &program);
    assert_eq!(got[..32], [0b11111; 32], "a compare's mask as a number");
    assert_eq!(got[32..], [0; 32], "the second wave has none");

    // `CS_Primary_ShadeVerify`'s loop: two compares ORed, a saveexec onto
    // its own source, EXEC put back from it as a number.
    let mut program = vec![
        v_lshlrev_b32_imm(1, 2, 0),
        v_and_b32_imm(3, 31, 0),
        v_mov_b32_sgpr(2, 128),
    ];
    program.extend(v_cmp_u32_to(0xc2, 9, 128 + 1, 3));
    program.extend(v_cmp_u32_to(0xc2, 12, 128 + 4, 3));
    program.extend([
        sop2(OR_B32, 9, 9, 12),
        saveexec,
        v_mov_b32_sgpr(2, 135), // v2 = 7 in lanes 1 and 4
        s_mov_b32(EXEC, 9),
    ]);
    program.extend(global_store_dword(1, 2, 0, 0));
    program.push(s_endpgm());
    let want: Vec<u32> = (0..64)
        .map(|t| if matches!(t & 31, 1 | 4) { 7 } else { 0 })
        .collect();
    assert_eq!(run_wave32(&runner, &program), want);
}

#[test]
fn a_loop_over_the_lanes_left_ends_when_none_is() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    const EXEC: u8 = 126;
    const MINUS_1: u8 = 193;
    let saveexec = s_and_saveexec_b64(9, 9) + (0x18 << 8);
    // Each lane leaves after (thread index & 3) + 1 passes, as the light
    // probe programs step along a ray.
    let mut program = vec![
        v_lshlrev_b32_imm(1, 2, 0),
        v_and_b32_imm(3, 3, 0),
        v_mov_b32_sgpr(2, 128),
        s_mov_b32(20, 128),
        s_mov_b32(10, EXEC),
        s_mov_b32(11, EXEC),
        s_branch(1),
    ];
    let head = program.len();
    program.push(sop2(AND_B32, EXEC, 9, 11));
    program.push(v_add_nc_u32_imm(2, 1, 2));
    program.extend(v_cmp_u32_to(0xc5, 9, 20, 3)); // s20 != v3: goes on
    program.extend([
        s_addk_i32(20, 1),
        sop2(XOR_B32, 9, 9, MINUS_1),
        saveexec,
        sop2(ANDN2_B32, 11, 11, EXEC),
    ]);
    let back = head as i32 - program.len() as i32 - 1;
    program.push(s_cbranch_scc1(back as i16));
    program.push(s_mov_b32(EXEC, 10));
    program.extend(global_store_dword(1, 2, 0, 0));
    program.push(s_endpgm());
    let want: Vec<u32> = (0..64).map(|t| (t & 3) + 1).collect();
    assert_eq!(run_wave32(&runner, &program), want);
}

/// Each float operation rounds as the title's program wrote it. The console
/// runs the program as compiled, and the title draws a surface again with the
/// depth test on the depth its first pass left: a driver free to reorder the
/// arithmetic of one program and not of the other moves the vertices apart.
#[test]
fn float_operations_are_not_reordered_or_fused() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    let vop2 =
        |op: u32, dst: u32, src0: u32, src1: u32| (op << 25) | (dst << 17) | (src1 << 9) | src0;
    let mov = |dst: u32, x: f32| [0x7e00_0000 | (dst << 17) | (1 << 9) | 0xff, x.to_bits()];
    let (add, sub, mul) = (0x03, 0x04, 0x08);
    let (big, m, n) = (1.0e8f32, 1.700_001f32, 0.333_333_1f32);
    let kinds: [(&str, Vec<u32>, fn(f32, f32, f32, f32) -> f32); 3] = [
        (
            "add then subtract",
            vec![vop2(add, 5, 256 + 2, 1), vop2(sub, 5, 256 + 5, 2)],
            |x, big, _, _| (x + big) - big,
        ),
        (
            "two factors",
            vec![vop2(mul, 5, 256 + 3, 1), vop2(mul, 5, 256 + 4, 5)],
            |x, _, m, n| (x * m) * n,
        ),
        (
            "product then sum",
            vec![vop2(mul, 5, 256 + 3, 1), vop2(add, 5, 256 + 4, 5)],
            |x, _, m, n| (x * m) + n,
        ),
    ];
    let mut wrong = Vec::new();
    for (name, body, want) in kinds {
        // v1 = float(thread), v2..v4 the constants.
        let mut program = vec![0x7e00_0000 | (1 << 17) | (6 << 9) | 256];
        program.extend(mov(2, big));
        program.extend(mov(3, m));
        program.extend(mov(4, n));
        program.extend(body);
        program.push(v_lshlrev_b32_imm(6, 2, 0));
        program.extend(global_store_dword(6, 5, 0, 0));
        program.push(s_endpgm());
        let got = run(&runner, &program);
        let off = (0..64u32)
            .filter(|&t| got[t as usize] != want(t as f32, big, m, n).to_bits())
            .count();
        eprintln!("{name}: {off} of 64 differ");
        if off != 0 {
            wrong.push((name, off));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// The title's depth pyramid passes (`CS_InitDepthPyramid3x3`,
/// `CS_DepthPyramid4`) take each level's minimum with these swizzles: a lane
/// reads the one whose number is its own `& and | or ^ xor`, in its 32.
#[test]
fn the_depth_pyramids_swizzles_read_the_lanes_they_name() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    for offset in [8223u32, 1055, 16415, 2079, 4127] {
        let mut program = vec![
            v_lshlrev_b32_imm(1, 2, 0),
            (0b11_0110 << 26) | (0x35 << 18) | offset,
            (2 << 24) | 1,
        ];
        let mut address = vec![v_lshlrev_b32_imm(3, 2, 0)];
        address.extend(global_store_dword(3, 2, 0, 0));
        program.extend(address);
        program.push(s_endpgm());
        let (and, or, xor) = (offset & 31, (offset >> 5) & 31, (offset >> 10) & 31);
        let want: Vec<u32> = (0..64u32)
            .map(|lane| 4 * ((lane & 32) | (((lane & 31 & and) | or) ^ xor)))
            .collect();
        assert_eq!(run(&runner, &program), want, "offset {offset}");
    }
}

/// `v_fma_f32` with its VOP3 modifiers. Dropped, `scale * q - extent` came
/// out as `scale * q + extent`, and the title's meshlet culls put every
/// meshlet out of the camera's view: no world was drawn.
#[test]
fn fused_multiply_add_applies_its_modifiers() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    // (abs, neg, clamp, omod) and what `fma(x, x - 32, 2)` becomes, with
    // x the lane's number as a float.
    type Want = fn(f32, f32, f32) -> f32;
    let cases: [(u32, u32, u32, u32, Want); 8] = [
        (0, 0, 0, 0, |a, b, c| a * b + c),
        (0, 4, 0, 0, |a, b, c| a * b - c),
        (0, 1, 0, 0, |a, b, c| -a * b + c),
        (0, 2, 0, 0, |a, b, c| a * -b + c),
        (2, 0, 0, 0, |a, b, c| a * b.abs() + c),
        (2, 6, 0, 0, |a, b, c| a * -b.abs() - c),
        (0, 0, 1, 0, |a, b, c| (a * b + c).clamp(0.0, 1.0)),
        (0, 4, 0, 3, |a, b, c| (a * b - c) * 0.5),
    ];
    let cvt = |dst: u32, src: u32| 0x7e00_0000 | (dst << 17) | (6 << 9) | src;
    for (abs, neg, clamp, omod, want) in cases {
        let mut program = vec![
            cvt(1, 256), // v1 = lane
            0x7e04_02ff, // v2 = -32.0
            (-32.0f32).to_bits(),
            (0x03 << 25) | (2 << 17) | (2 << 9) | 257, // v2 = v1 + v2
            cvt(3, 130),                               // v3 = 2.0
        ];
        let [w0, w1] = v_fma_f32_vop3(4, 1, 2, 3);
        program.extend([
            w0 | (abs << 8) | (clamp << 15),
            w1 | (omod << 27) | (neg << 29),
        ]);
        program.push(v_lshlrev_b32_imm(5, 2, 0));
        program.extend(global_store_dword(5, 4, 0, 0));
        program.push(s_endpgm());
        let got: Vec<f32> = run(&runner, &program)
            .into_iter()
            .map(f32::from_bits)
            .collect();
        let wanted: Vec<f32> = (0..64)
            .map(|l| want(l as f32, l as f32 - 32.0, 2.0))
            .collect();
        assert_eq!(got, wanted, "abs {abs} neg {neg} clamp {clamp} omod {omod}");
    }
}

/// A lane mask made of a scalar number selects by that number's bits:
/// `s_cselect_b64 s, exec, 0` is no lanes where SCC is 0. It read as every
/// lane, and the title's light clustering dropped each light it had found.
#[test]
fn a_mask_from_a_scalar_select_follows_scc() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    // s_cselect_b64 s[10:11], src0, src1
    let cselect = |src0: u32, src1: u32| 0x8580_0000 | 10 << 16 | src1 << 8 | src0;
    const EXEC: u32 = 126;
    const ZERO: u32 = 128;
    for (scc, src0, src1, on) in [
        (true, EXEC, ZERO, true),
        (false, EXEC, ZERO, false),
        (true, ZERO, EXEC, false),
        (false, ZERO, EXEC, true),
    ] {
        for through_exec in [false, true] {
            // s8 = 5, SCC = (s8 == 5) or (s8 == 6)
            let mut program = vec![0xbe88_0385, 0xbf06_0008 | (133 + u32::from(!scc)) << 8];
            program.push(cselect(src0, src1));
            if through_exec {
                program.extend([
                    0x7e08_0281, // v4 = 1
                    0xbe8c_047e, // s[12:13] = exec
                    0x87fe_7e0a, // exec = s[10:11] & exec
                    0x7e08_0282, // v4 = 2
                    0xbefe_040c, // exec = s[12:13]
                ]);
            } else {
                program.extend([0xd501_0004, 10 << 18 | 130 << 9 | 129]); // v4 = s[10:11] ? 2 : 1
            }
            program.push(v_lshlrev_b32_imm(5, 2, 0));
            program.extend(global_store_dword(5, 4, 0, 0));
            program.push(s_endpgm());
            let wave = wave_width(&runner);
            let want = vec![if on { 2 } else { 1 }; 64];
            let got = run_wave64(&runner, &program);
            assert_eq!(
                &got[..wave],
                &want[..wave],
                "scc {scc} {src0} {src1} {through_exec}"
            );
        }
    }
}

/// Behind an EXEC branch only some lanes take, a program turns every lane on
/// and reads another's register (how the title sorts screen tiles): the lanes
/// that would have stayed behind take part.
#[test]
fn lanes_turned_on_behind_an_exec_branch_take_part() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::rdna2::encode::*;
    const VCC: u8 = 106;
    const MINUS_ONE: u32 = 193;
    let wave = wave_width(&runner);
    let ons: Vec<u8> = if wave == 64 {
        vec![0, 5, 37, 63]
    } else {
        vec![0, 5, (wave - 1) as u8]
    };
    let froms: Vec<u32> = if wave == 64 {
        vec![0, 32, 63]
    } else {
        vec![0, (wave / 2) as u32, (wave - 1) as u32]
    };
    for on in ons {
        for &from in &froms {
            let body = [
                0xbe86_2500 | MINUS_ONE, // s_or_saveexec_b64 s[6:7], -1
                v_add_nc_u32_imm(2, 60, 0),
                // v_readlane_b32 s8, v2, from
                0xd760_0008,
                (128 + from) << 9 | (256 + 2),
                s_mov_b64(126, 6),
                v_mov_b32_sgpr(3, 8),
            ];
            let mut program = vec![
                v_mov_b32_sgpr(3, 135), // v3 = 7
                v_cmp_eq_u32_imm(0, on),
                s_and_saveexec_b64(4, VCC),
                s_cbranch_execz(body.len() as i16),
            ];
            program.extend(body);
            program.extend([s_mov_b64(126, 4), v_lshlrev_b32_imm(5, 2, 0)]);
            program.extend(global_store_dword(5, 3, 0, 0));
            program.push(s_endpgm());
            let mut want = vec![7; 64];
            want[usize::from(on)] = 60 + from;
            assert_eq!(
                run_wave64(&runner, &program),
                want,
                "lane {on} reads lane {from}"
            );
        }
    }
}
