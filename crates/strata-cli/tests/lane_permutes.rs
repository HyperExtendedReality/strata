//! The cross-lane instructions of wave32 console programs on the GPU against a
//! CPU model of the RDNA2 rules: every lane, with and without EXEC partly
//! cleared, two console waves in one host wave and one wave alone.

use strata_gpu::runner::ComputeRunner;
use strata_shader::rdna2::encode::*;

const OLD: u32 = 999;
const EXEC: u8 = 126;

#[derive(Clone, Copy, Debug)]
enum Op {
    /// `ds_bpermute_b32` from the lane `(lane * step + add) & 31`.
    Bpermute {
        step: u32,
        add: u32,
    },
    /// `ds_swizzle_b32`, quad (bit 15) or and/or/xor pattern.
    Swizzle {
        offset: u16,
    },
    /// `v_permlane16_b32` / `v_permlanex16_b32`.
    Permlane {
        cross: bool,
        sel: [u32; 2],
        fi: bool,
        bc: bool,
    },
    Dpp16 {
        ctrl: u32,
        fi: bool,
        bc: bool,
    },
    Dpp8 {
        sel: u32,
        fi: bool,
    },
    ReadLane {
        lane: u32,
    },
    ReadFirstLane,
}

/// `v_mov_b32 v[dst], v[dst - ..]`-shaped words of `op` from `v1` into `v2`.
fn words(op: Op) -> Vec<u32> {
    let vop1 = |op: u32, dst: u32, src0: u32| (0x3f << 25) | (dst << 17) | (op << 9) | src0;
    match op {
        Op::Bpermute { step, add } => {
            let mut w = vec![v_mov_b32_sgpr(5, 128 + add as u8)];
            for _ in 0..step {
                w.push(v_add_nc_u32(5, 5, 0));
            }
            w.push(v_and_b32_imm(5, 31, 5));
            w.push(v_lshlrev_b32_imm(5, 2, 5));
            w.extend(ds_bpermute_b32(2, 5, 1));
            w
        }
        Op::Swizzle { offset } => ds_swizzle(2, 1, offset).to_vec(),
        Op::Permlane { cross, sel, fi, bc } => {
            // VOP3 0x377 / 0x378; OPSEL[0] is fetch-inactive, [1] bound-control.
            let code = if cross { 0x378 } else { 0x377 };
            let opsel = u32::from(fi) | u32::from(bc) << 1;
            vec![
                s_mov_b32(20, 255),
                sel[0],
                s_mov_b32(21, 255),
                sel[1],
                (0b11_0101 << 26) | (code << 16) | (opsel << 11) | 2,
                (256 + 1) | (20 << 9) | (21 << 18),
            ]
        }
        Op::Dpp16 { ctrl, fi, bc } => vec![
            vop1(1, 2, 250),
            1 | ctrl << 8 | u32::from(fi) << 18 | u32::from(bc) << 19 | 0xff << 24,
        ],
        Op::Dpp8 { sel, fi } => vec![vop1(1, 2, if fi { 234 } else { 233 }), 1 | sel << 8],
        // VOP3 0x360: the SGPR result, then copied to every lane.
        Op::ReadLane { lane } => vec![
            (0b11_0101 << 26) | (0x360 << 16) | 22,
            (256 + 1) | ((128 + lane) << 9),
            s_mov_b32(EXEC, 193),
            v_mov_b32_sgpr(2, 22),
        ],
        Op::ReadFirstLane => vec![
            vop1(2, 22, 256 + 1),
            s_mov_b32(EXEC, 193),
            v_mov_b32_sgpr(2, 22),
        ],
    }
}

/// What the console's lane `lane` of one wave32 wave holds in `v2` after `op`.
fn model(op: Op, lane: u32, v: &[u32; 32], exec: u32) -> u32 {
    let on = |l: u32| exec >> l & 1 != 0;
    if let Op::ReadLane { lane: n } = op {
        // Scalar: any lane, active or not; the copy is under the full EXEC.
        return v[n as usize & 31];
    }
    if let Op::ReadFirstLane = op {
        return v[if exec == 0 {
            0
        } else {
            exec.trailing_zeros() as usize
        }];
    }
    if !on(lane) {
        return OLD;
    }
    let row = lane & 16;
    let (src, fi, bc) = match op {
        Op::Bpermute { step, add } => {
            let src = (lane * step + add) & 31;
            return if on(src) { v[src as usize] } else { 0 };
        }
        Op::Swizzle { offset } => {
            let o = u32::from(offset);
            let src = if o >> 15 != 0 {
                (lane & !3) | (o >> (2 * (lane & 3)) & 3)
            } else {
                ((lane & (o & 31)) | (o >> 5 & 31)) ^ (o >> 10 & 31)
            };
            return if on(src) { v[src as usize] } else { 0 };
        }
        Op::Permlane { cross, sel, fi, bc } => {
            let pick = sel[(lane & 15) as usize / 8] >> (4 * (lane & 7)) & 15;
            let row = if cross { row ^ 16 } else { row };
            (Some(row | pick), fi, bc)
        }
        Op::Dpp16 { ctrl, fi, bc } => {
            let i = lane & 15;
            let n = ctrl & 15;
            let src = match ctrl {
                0..=0xff => Some((i & !3) | (ctrl >> (2 * (i & 3)) & 3)),
                0x101..=0x10f => (i + n < 16).then_some(i + n),
                0x111..=0x11f => i.checked_sub(n),
                0x121..=0x12f => Some((i + 16 - n) & 15),
                0x140 => Some(15 - i),
                0x141 => Some((i & 8) | (7 - (i & 7))),
                0x150..=0x15f => Some(n),
                0x160..=0x16f => Some(i ^ n),
                _ => unreachable!("dpp control {ctrl:#x}"),
            };
            (src.map(|s| row | s), fi, bc)
        }
        Op::Dpp8 { sel, fi } => (Some((lane & !7) | (sel >> (3 * (lane & 7)) & 7)), fi, false),
        Op::ReadLane { .. } | Op::ReadFirstLane => unreachable!(),
    };
    match src {
        Some(s) if fi || on(s) => v[s as usize],
        // An inactive or out-of-row source: zero with bound-control, else the
        // destination keeps its value. DPP8 has no bound-control: zero.
        _ if bc || matches!(op, Op::Dpp8 { .. }) => 0,
        _ => OLD,
    }
}

fn run(runner: &ComputeRunner, group: [u32; 3], op: Op, exec: u32) -> Vec<u32> {
    let mut program = vec![
        // v1 = 100 + thread, v3 = the thread's output byte.
        v_mov_b32_literal(1, 100)[0],
        100,
        v_add_nc_u32(1, 1, 0),
        v_lshlrev_b32_imm(3, 2, 0),
        v_mov_b32_literal(2, OLD)[0],
        OLD,
        s_mov_b32(EXEC, 255),
        exec,
    ];
    program.extend(words(op));
    program.push(s_mov_b32(EXEC, 193));
    program.extend(global_store_dword(3, 2, 0, 0));
    program.push(s_endpgm());
    let opts = strata_shader::ssa::BuildOptions {
        console_wave: 32,
        ..Default::default()
    };
    let compiled = strata_shader::compile_rdna2_with(&program, group, &opts).expect("compile");
    let n = group.into_iter().product::<u32>() as usize;
    let mut out = runner.alloc_bda_buffer(n as u64 * 4).unwrap();
    unsafe { out.as_mut_slice::<u32>(n).fill(0xDEAD_BEEF) };
    let mut push = [0u8; 128];
    push[0..8].copy_from_slice(&out.bda.to_le_bytes());
    runner
        .dispatch_spirv(&compiled.spirv, &push, [1, 1, 1])
        .expect("dispatch");
    let got = unsafe { out.as_slice::<u32>(n).to_vec() };
    runner.free_bda_buffer(out);
    got
}

#[test]
fn wave32_lane_permutes_follow_the_console() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let mut ops = vec![
        Op::Bpermute { step: 1, add: 0 },
        Op::Bpermute { step: 1, add: 5 },
        Op::Bpermute { step: 3, add: 7 },
        Op::Swizzle { offset: 0x801b },
        Op::Swizzle { offset: 0x80b1 },
        Op::Swizzle { offset: 0x8055 },
        Op::Swizzle { offset: 0x8036 },
        // Swap neighbours, reverse all 32, the first of each eight.
        Op::Swizzle { offset: 0x041f },
        Op::Swizzle { offset: 0x7c1f },
        Op::Swizzle { offset: 0x0018 },
        Op::Permlane {
            cross: true,
            sel: [0, 0],
            fi: false,
            bc: false,
        },
        Op::Permlane {
            cross: true,
            sel: [0x7654_3210, 0xfedc_ba98],
            fi: false,
            bc: false,
        },
        Op::Permlane {
            cross: false,
            sel: [0x0123_4567, 0x89ab_cdef],
            fi: true,
            bc: false,
        },
        Op::Permlane {
            cross: true,
            sel: [0x1111_1111, 0x2222_2222],
            fi: false,
            bc: true,
        },
        Op::Dpp8 {
            sel: 14_570_689,
            fi: false,
        },
        Op::Dpp8 {
            sel: 9_658_386,
            fi: false,
        },
        Op::Dpp8 {
            sel: 2340,
            fi: true,
        },
        Op::ReadLane { lane: 0 },
        Op::ReadLane { lane: 31 },
        Op::ReadFirstLane,
    ];
    for ctrl in [27, 177, 78, 0x101, 0x111, 0x121, 0x140, 0x141, 0x153, 0x161] {
        for (fi, bc) in [(false, false), (false, true), (true, true)] {
            ops.push(Op::Dpp16 { ctrl, fi, bc });
        }
    }
    let mut failed = Vec::new();
    // Two console waves per host wave, and one alone (the shadow mask).
    for group in [[64, 1, 1], [32, 1, 1]] {
        for &op in &ops {
            for exec in [u32::MAX, 0xffff_fffe, 0x5a5a_c3f0, 0x0001_0000] {
                let got = run(&runner, group, op, exec);
                let want: Vec<u32> = (0..got.len() as u32)
                    .map(|t| {
                        let v = std::array::from_fn(|l| 100 + (t & !31) + l as u32);
                        model(op, t & 31, &v, exec)
                    })
                    .collect();
                if got != want {
                    let at = (0..got.len()).find(|&i| got[i] != want[i]).unwrap();
                    failed.push(format!(
                        "{group:?} {op:?} exec {exec:#x}: lane {at} got {} want {}",
                        got[at], want[at]
                    ));
                }
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{} cases:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

/// The shadow mask's layout: 4x8 threads and 160x90 groups cover each
/// checkerboard pixel of 1280x720 once.
#[test]
fn shadow_mask_thread_ids_cover_the_checkerboard() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    use strata_shader::compute_inputs::ComputeInputs;
    let inputs = ComputeInputs {
        rsrc2: (2 << 1) | (1 << 7) | (1 << 8) | (1 << 11),
        threads: [4, 8, 1],
    };
    let mut program = vec![
        v_mov_b32_sgpr(2, 2),
        v_lshlrev_b32_imm(2, 2, 2),
        v_add_nc_u32(2, 2, 0), // x of the half-width mask
        v_mov_b32_sgpr(3, 3),
        v_lshlrev_b32_imm(3, 3, 3),
        v_add_nc_u32(3, 3, 1), // y
        v_and_b32_imm(4, 1, 3),
        v_lshlrev_b32_imm(2, 1, 2),
        v_add_nc_u32(2, 2, 4), // the pixel's x
        v_lshlrev_b32_imm(5, 10, 3),
        v_lshlrev_b32_imm(6, 8, 3),
        v_add_nc_u32(5, 5, 6),
        v_add_nc_u32(5, 5, 2),
        v_lshlrev_b32_imm(5, 2, 5),
        v_mov_b32_sgpr(7, 129),
    ];
    program.extend(global_store_dword(5, 7, 0, 0));
    program.push(s_endpgm());
    let opts = strata_shader::ssa::BuildOptions {
        compute_inputs: Some(inputs),
        console_wave: 32,
        ..Default::default()
    };
    let compiled =
        strata_shader::compile_rdna2_with(&program, inputs.threads, &opts).expect("compile");
    let mut out = runner.alloc_bda_buffer(1280 * 720 * 4).unwrap();
    unsafe { out.as_mut_slice::<u32>(1280 * 720).fill(0) };
    let mut push = [0u8; 128];
    push[0..8].copy_from_slice(&out.bda.to_le_bytes());
    runner
        .dispatch_spirv(&compiled.spirv, &push, [160, 90, 1])
        .expect("dispatch");
    let got = unsafe { out.as_slice::<u32>(1280 * 720) };
    let wrong = (0..1280 * 720)
        .filter(|i| got[*i] != u32::from((i % 1280 + i / 1280) % 2 == 0))
        .count();
    runner.free_bda_buffer(out);
    assert_eq!(wrong, 0);
}
