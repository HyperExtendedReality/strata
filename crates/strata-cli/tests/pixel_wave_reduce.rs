#![cfg(windows)]

//! A pixel wave that combines a value over all its lanes in whole-wave mode
//! (`s_or_saveexec` -1, identity in the lanes that were off, DPP and
//! `v_permlanex16` down to one lane, `v_readlane`) — how the title's lighting
//! shaders take the OR of their light masks. A triangle's edge gives the wave
//! helper lanes and lanes with no pixel: the result must not depend on them.

// The D3D12.X queue API takes `Arc<ComputeRunner>` (one thread uses it here).
#![allow(clippy::arc_with_non_send_sync)]

use std::sync::{Arc, Mutex};

use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::{PipelineKey, RenderTargetDesc};
use strata_gpu::uma::UmaManager;
use strata_hle::d3d12x::{D3D12CommandListX, D3D12CommandQueueX};
use strata_shader::descriptor::{ImageDescriptor, ImageKind, Select};
use strata_shader::rdna2::encode::*;

fn image(base: u64) -> ImageDescriptor {
    ImageDescriptor {
        base_address: base,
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
    }
}

/// The lower right half of the target: the pixels with `x + y >= 7`, whose
/// quads along the diagonal have a helper for their first lane.
fn lower_right_vs() -> Vec<u32> {
    let mut p = vec![
        // x = 1 - 2 * (id >> 1): 1, 1, -1
        v_lshrrev_b32_imm(1, 1, 0),
        v_cvt_f32_u32(1, 1),
        v_mul_f32_code(1, 245, 1),
        v_add_f32_code(1, 242, 1),
        // y = 1 - 2 * ((id + 1) >> 1): 1, -1, -1 (up is +1)
        v_add_nc_u32_imm(2, 1, 0),
        v_lshrrev_b32_imm(2, 1, 2),
        v_cvt_f32_u32(2, 2),
        v_mul_f32_code(2, 245, 2),
        v_add_f32_code(2, 242, 2),
        v_mov_b32_sgpr(3, 128),
        v_mov_b32_sgpr(4, 242),
    ];
    p.extend(exp(12, 0xf, [1, 2, 3, 4], true, false));
    p.push(s_endpgm());
    p
}

/// Red: the OR over the wave of each live lane's `v1 = 32`, in units of 1/255.
fn or_reduce_ps() -> Vec<u32> {
    const VOP3: u32 = 0b11_0101 << 26;
    let v_or = |dst: u32, src0: u32, vsrc1: u32| (0x1C << 25) | (dst << 17) | (vsrc1 << 9) | src0;
    let mut p = vec![
        v_mov_b32_sgpr(1, 128 + 32),
        // s_or_saveexec_b64 s[2:3], -1
        s_and_saveexec_b64(2, 193) + (1 << 8),
        // v_cndmask_b32_e64 v0, 0, v1, s2
        VOP3 | (0x101 << 16),
        128 | (257 << 9) | (2 << 18),
    ];
    // The three DPP8 steps and the DPP16 row mirror of a cluster reduce.
    for sel in [14_570_689u32, 9_658_386, 2340] {
        p.extend([v_or(0, 233, 0), sel << 8]);
    }
    p.extend([v_or(0, 250, 0), 320 << 8 | 0xff << 24]);
    // v_permlanex16_b32 v3, v0, 0, 0 ; v_or_b32 v0, v3, v0
    p.extend([VOP3 | (0x378 << 16) | 3, 256 | (128 << 9) | (128 << 18)]);
    p.push(v_or(0, 256 + 3, 0));
    // v_readlane_b32 s4, v0, 0
    p.extend([VOP3 | (0x360 << 16) | 4, 256 | (128 << 9)]);
    p.extend([s_mov_b64(126, 2), v_mov_b32_sgpr(2, 4), v_cvt_f32_u32(2, 2)]);
    p.extend(v_mov_b32_literal(3, (1.0f32 / 255.0).to_bits()));
    p.push(v_mul_f32(2, 2, 3));
    p.push(v_mov_b32_sgpr(4, 128));
    p.push(v_mov_b32_sgpr(8, 242));
    p.extend(exp(0, 0xf, [2, 4, 4, 8], true, false));
    p.push(s_endpgm());
    p
}

#[test]
fn a_wave_reduction_does_not_read_lanes_without_a_pixel() {
    // SAFETY: the only test of this binary.
    unsafe { std::env::set_var("STRATA_ASYNC_PIPELINES", "0") };
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let runner = Arc::new(runner);
    let uma = Arc::new(Mutex::new(UmaManager::new()));
    let Some((rt_va, rt)) = ({
        let mut u = uma.lock().unwrap();
        u.xmem_alloc_identity(&runner, 0, 8 * 256)
            .ok()
            .map(|a| (a.console_va, a.cpu_ptr().unwrap()))
    }) else {
        eprintln!("no VK_EXT_external_memory_host: skipped");
        return;
    };
    let ps = or_reduce_ps();
    strata_shader::wave::note_console_wave(&ps, false);
    unsafe {
        std::ptr::write_bytes(rt, 0, 8 * 256);
        let queue = D3D12CommandQueueX::new_boxed_with_memory(runner.clone(), uma.clone());
        (*queue).register_render_target(image(rt_va));
        (*queue)
            .register_rdna2_graphics_pipeline(PipelineKey(9), &lower_right_vs(), &ps)
            .expect("translate");
        let list = D3D12CommandListX::new_boxed();
        let vt = (*list).header.vtable;
        let this = list as *mut std::ffi::c_void;
        (vt.set_pipeline_state)(this, 9);
        (vt.set_compute_root_32bit_constants)(this, 0, 32, [0u32; 32].as_ptr(), 0);
        let rt_desc = RenderTargetDesc {
            console_va: rt_va,
            format_is_integer: false,
            blend_enabled: false,
        };
        (vt.om_set_render_targets)(this, 1, &rt_desc);
        (vt.draw_instanced)(this, 3, 1, 0, 0);
        (vt.close)(this);
        let lists = [this];
        ((*queue).header.vtable.execute_command_lists)(queue as *mut _, 1, lists.as_ptr());
        (*queue)
            .textures
            .lock()
            .unwrap()
            .flush_write_backs(&runner)
            .unwrap();
        runner.flush_batch().unwrap();
        (vt.release)(this);
        ((*queue).header.vtable.release)(queue as *mut _);
    }
    let mem = unsafe { std::slice::from_raw_parts(rt, 8 * 256) };
    let red: Vec<Vec<u8>> = (0..8)
        .map(|y| (0..8).map(|x| mem[y * 256 + x * 4]).collect())
        .collect();
    let drawn = (0..64)
        .filter(|i| mem[i / 8 * 256 + i % 8 * 4 + 3] != 0)
        .count();
    assert_eq!(drawn, 36, "{red:?}");
    for (y, row) in red.iter().enumerate() {
        for (x, &r) in row.iter().enumerate() {
            let want = if x + y >= 7 { 32 } else { 0 };
            assert_eq!(r, want, "pixel {x},{y}: {red:?}");
        }
    }
}
