#![cfg(windows)]

//! Emulated mesh draws (no `VK_EXT_mesh_shader`) through `ExecuteIndirect`:
//! the picture shows each draw read the vertices its own expansion wrote.

// The D3D12.X queue API takes `Arc<ComputeRunner>` (one thread uses it here).
#![allow(clippy::arc_with_non_send_sync)]

use std::sync::{Arc, Mutex};

use ash::vk;
use strata_gpu::graphics::GraphicsPsoState;
use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::{
    IndirectArg, IndirectLayout, PipelineKey, ThinCommand, ThinCommandList,
};
use strata_gpu::uma::UmaManager;
use strata_hle::d3d12x::{D3D12CommandQueueX, TranslateFlags, translate_mesh_with_flags};
use strata_shader::descriptor::{ImageDescriptor, ImageKind, Select};
use strata_shader::geometry::{GsOutputPrimitive, MeshShaderDesc};
use strata_shader::rdna2::encode::*;
use strata_shader::test_kernels::interpolated_color_ps;

/// One triangle a group: (-1, -1), (1, -1), (-1, 1) times s8, in the colour
/// (s9, s10, 0, 1).
fn half_target_ms() -> Vec<u32> {
    let vop2 =
        |op: u32, dst: u32, src0: u32, vsrc1: u32| (op << 25) | (dst << 17) | (vsrc1 << 9) | src0;
    // A mesh program starts with its thread's index in v0.
    let mut p = vec![v_and_b32_imm(1, 1, 0)];
    p.push(vop2(0x16, 2, 129, 0)); // v2 = v0 >> 1
    p.push(v_and_b32_imm(2, 1, 2));
    for v in [1u8, 2] {
        p.push(v_cvt_f32_u32(v, v));
        p.push(v_mul_f32_code(v, 244, v)); // * 2.0
        p.push(vop2(0x03, u32::from(v), 243, u32::from(v))); // - 1.0
        p.push(v_mul_f32_code(v, 8, v)); // * s8
    }
    p.extend(v_mov_b32_literal(3, 0));
    p.extend(v_mov_b32_literal(4, 1.0f32.to_bits()));
    p.push(v_mov_b32_sgpr(5, 9));
    p.push(v_mov_b32_sgpr(6, 10));
    p.extend(v_mov_b32_literal(7, (2 << 20) | (1 << 10)));
    p.extend(exp(20, 1, [7, 7, 7, 7], true, false));
    p.extend(exp(12, 15, [1, 2, 3, 4], true, false));
    p.extend(exp(32, 15, [5, 6, 3, 4], false, false));
    p.push(s_endpgm());
    p
}

#[test]
fn emulated_indirect_mesh_draws_read_their_own_vertices() {
    // Build in line. SAFETY: the only test of this binary.
    unsafe { std::env::set_var("STRATA_ASYNC_PIPELINES", "0") };
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    if runner.mesh_shader {
        eprintln!("mesh shaders are native here: skipped");
        return;
    }
    let runner = Arc::new(runner);
    let uma = Arc::new(Mutex::new(UmaManager::new()));
    let alloc = |size| {
        let mut u = uma.lock().unwrap();
        let a = u.xmem_alloc_identity(&runner, 0, size).ok()?;
        Some((a.console_va, a.cpu_ptr().unwrap()))
    };
    let (Some((rt_va, rt)), Some((args_va, args))) = (alloc(8 * 256), alloc(4096)) else {
        eprintln!("no VK_EXT_external_memory_host: skipped");
        return;
    };
    // Nothing, two groups, three (the console ignores y and z), nothing.
    let records = [[0u32, 1, 1], [2, 1, 1], [3, 0, 0], [0, 0, 0]];
    // The GPU copies them to where the draws read them, over others: a draw
    // left out (or not) for what was there before shows in the picture. In
    // the last rounds nothing is copied: known at once.
    let stale = [[1u32, 1, 1], [0, 1, 1], [0, 0, 0], [7, 1, 1]];
    const SOURCE: u64 = 1024;
    unsafe {
        args.add(SOURCE as usize)
            .cast::<[[u32; 3]; 4]>()
            .write_unaligned(records);
    }
    let entry = translate_mesh_with_flags(
        None,
        &half_target_ms(),
        Some(&interpolated_color_ps()),
        runner.quad_control,
        Some(GraphicsPsoState {
            blend_attachments: vec![
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
            ],
            ..Default::default()
        }),
        TranslateFlags {
            emulate_mesh: true,
            mesh_desc: Some(MeshShaderDesc {
                workgroup_size: [32, 1, 1],
                max_vertices: 3,
                max_primitives: 1,
                output_topology: GsOutputPrimitive::TriangleStrip,
                console_wave: 0,
            }),
            ..Default::default()
        },
    )
    .expect("translate");
    assert!(entry.mesh_emu.is_some(), "emulated");
    let target = ImageDescriptor {
        base_address: rt_va,
        format: 56, // 8_8_8_8_UNORM
        width: 8,
        height: 8,
        depth: 1,
        kind: ImageKind::Tex2D,
        sw_mode: 0,
        select: [Select::X, Select::Y, Select::Z, Select::W],
        base_level: 0,
        last_level: 0,
        base_array: 0,
    };
    unsafe {
        let queue = D3D12CommandQueueX::new_boxed_with_memory(runner.clone(), uma.clone());
        (*queue)
            .pipelines
            .lock()
            .unwrap()
            .insert(PipelineKey(9), entry);
        for round in 0..16 {
            let copied = round < 13;
            if copied {
                args.cast::<[[u32; 3]; 4]>().write_unaligned(stale);
            }
            std::ptr::write_bytes(rt, 0, 8 * 256);
            let mut list = ThinCommandList::new();
            if copied {
                list.push(ThinCommand::CopyMemory {
                    dst: args_va,
                    src: args_va + SOURCE,
                    len: 48,
                });
            }
            list.bind_pipeline(PipelineKey(9));
            list.push(ThinCommand::BindTargets {
                colors: vec![Some(target.encode())],
                depth: None,
            });
            let half =
                |sign: f32, red: f32, green: f32| [sign.to_bits(), red.to_bits(), green.to_bits()];
            let draws = [
                half(1.0, 1.0, 1.0),
                half(1.0, 1.0, 0.0),
                half(-1.0, 0.0, 1.0),
                half(-1.0, 1.0, 1.0),
            ];
            for (i, constants) in draws.iter().enumerate() {
                list.push_sgprs(8, constants);
                list.push(ThinCommand::ExecuteIndirect {
                    layout: Arc::new(IndirectLayout {
                        stride: 12,
                        args: vec![IndirectArg::DispatchMesh],
                    }),
                    max_count: 1,
                    args_va: args_va + i as u64 * 12,
                    count_va: 0,
                });
            }
            (*queue).execute_command_lists(vec![list]);
            (*queue)
                .textures
                .lock()
                .unwrap()
                .flush_write_backs(&runner)
                .unwrap();
            runner.flush_batch().unwrap();
            let picture = std::slice::from_raw_parts(rt, 8 * 256);
            let row = |y: usize| -> String {
                (0..8)
                    .map(|x| match picture[y * 256 + x * 4..][..4] {
                        [255, 0, 0, 255] => 'r',
                        [0, 255, 0, 255] => 'g',
                        [0, 0, 0, 0] => '.',
                        _ => '?',
                    })
                    .collect()
            };
            let shown = (0..8).map(row).collect::<Vec<_>>().join("\n");
            for (x, y) in (0..64).map(|i| (i % 8, i / 8)) {
                let px = &picture[y * 256 + x * 4..][..4];
                // Clip space's y goes up, the picture's down.
                let want = match x.cmp(&y) {
                    std::cmp::Ordering::Less => [255, 0, 0, 255],
                    std::cmp::Ordering::Greater => [0, 255, 0, 255],
                    // The shared edge: either.
                    std::cmp::Ordering::Equal => continue,
                };
                assert_eq!(px, want, "round {round}, pixel ({x}, {y}):\n{shown}");
            }
        }
        ((*queue).header.vtable.release)(queue as *mut _);
    }
    let (groups, passes) = strata_gpu::batch::ahead_counts();
    assert!(passes >= 12 && groups < passes, "{passes} in {groups}");
    uma.lock().unwrap().destroy_all(&runner);
}
