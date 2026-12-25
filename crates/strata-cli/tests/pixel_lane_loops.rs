#![cfg(windows)]

//! Loops over the lanes of a pixel wave that pick one lane's value a turn (how
//! the title samples a texture each lane chose itself), where a triangle's
//! edge gives the wave helper lanes.

// The D3D12.X queue API takes `Arc<ComputeRunner>` (one thread uses it here).
#![allow(clippy::arc_with_non_send_sync)]

use std::sync::{Arc, Mutex};

use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::{PipelineKey, RenderTargetDesc};
use strata_gpu::uma::UmaManager;
use strata_hle::d3d12x::{D3D12CommandListX, D3D12CommandQueueX};
use strata_shader::descriptor::{ImageDescriptor, ImageKind, Select};
use strata_shader::rdna2::encode::*;
use strata_shader::ssa::{BuildOptions, Stage};
use strata_shader::test_kernels::*;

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

/// Draws the lower left half with `ps` into the 8x8 render target at
/// `rt_va`; returns the queue's draw count.
fn draw(
    runner: &Arc<ComputeRunner>,
    uma: &Arc<Mutex<UmaManager>>,
    ps: &[u32],
    rt_va: u64,
    sgprs: [u32; 32],
) -> u32 {
    unsafe {
        let queue = D3D12CommandQueueX::new_boxed_with_memory(runner.clone(), uma.clone());
        (*queue).register_render_target(image(rt_va));
        (*queue)
            .register_rdna2_graphics_pipeline(PipelineKey(9), &half_vs(), ps)
            .expect("translate");
        let list = D3D12CommandListX::new_boxed();
        let vt = (*list).header.vtable;
        let this = list as *mut std::ffi::c_void;
        (vt.set_pipeline_state)(this, 9);
        (vt.set_compute_root_32bit_constants)(this, 0, 32, sgprs.as_ptr(), 0);
        let rt = RenderTargetDesc {
            console_va: rt_va,
            format_is_integer: false,
            blend_enabled: false,
        };
        (vt.om_set_render_targets)(this, 1, &rt);
        (vt.draw_instanced)(this, 3, 1, 0, 0);
        (vt.close)(this);
        let lists = [this];
        ((*queue).header.vtable.execute_command_lists)(queue as *mut _, 1, lists.as_ptr());
        // ExecuteCommandLists submits asynchronously; read back only finished work.
        // Image write-backs to title memory are owed until a CPU read asks.
        (*queue)
            .textures
            .lock()
            .unwrap()
            .flush_write_backs(runner)
            .unwrap();
        runner.flush_batch().unwrap();
        let n = (*queue)
            .executed_draws
            .load(std::sync::atomic::Ordering::Relaxed);
        (vt.release)(this);
        ((*queue).header.vtable.release)(queue as *mut _);
        n
    }
}

fn pixels(ptr: *const u8) -> Vec<[u8; 4]> {
    let mem = unsafe { std::slice::from_raw_parts(ptr, 8 * 256) };
    (0..64)
        .map(|i| {
            let (x, y) = (i % 8, i / 8);
            mem[y * 256 + x * 4..y * 256 + x * 4 + 4]
                .try_into()
                .unwrap()
        })
        .collect()
}

/// The full-screen triangle's vertex shader at half the size: the diagonal
/// from the upper left to the lower right is its edge.
fn half_vs() -> Vec<u32> {
    fullscreen_triangle_vs()
        .into_iter()
        .map(|w| match w {
            _ if w == v_mul_f32_code(1, 246, 1) => v_mul_f32_code(1, 244, 1),
            _ if w == v_mul_f32_code(2, 246, 2) => v_mul_f32_code(2, 244, 2),
            w => w,
        })
        .collect()
}

/// Red: turns of the loop, of 255. Green: how much of the pixel's quad had
/// its turn. Without `count` nothing tells one turn from another, and the
/// loop is translated to run once.
fn lane_loop_ps(count: bool) -> Vec<u32> {
    let mut p = vec![
        0xD765_0000,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD766_0000,
        0x0002_00C1,            // v_mbcnt_hi_u32_b32 v0, -1, v0
        v_mov_b32_sgpr(1, 128), // v1 = 0
        s_mov_b32(14, 128),     // s14 = 0
        s_mov_b64(4, 126),      // s[4:5] = exec
        0x7E18_0500,            // loop: v_readfirstlane_b32 s12, v0
        if count {
            s_add_u32(14, 14, 129)
        } else {
            0xBF80_0000
        }, // s14 += 1
        0x7D84_000C,            // v_cmp_eq_u32 vcc, s12, v0
        s_and_saveexec_b64(6, 106),
        v_mov_b32_sgpr(1, 242), // v1 = 1.0
        s_xor_b64(126, 126, 6),
        s_cbranch_execnz(-7),
        s_mov_b64(126, 4),
        v_mov_b32_sgpr(2, 14),
        v_cvt_f32_u32(2, 2),
    ];
    p.extend(v_mov_b32_literal(3, (1.0f32 / 255.0).to_bits()));
    p.push(v_mul_f32(2, 2, 3));
    p.push(v_mov_b32_sgpr(4, 128));
    for lane in 0..4u16 {
        p.extend(ds_swizzle(5, 1, 0x8000 | (lane * 0x55)));
        p.push(v_add_f32(4, 4, 5));
    }
    p.extend(v_mov_b32_literal(3, 0.25f32.to_bits()));
    p.push(v_mul_f32(4, 4, 3));
    p.push(v_mov_b32_sgpr(7, 128));
    p.push(v_mov_b32_sgpr(8, 242));
    p.extend(exp(0, 0xf, [2, 4, 7, 8], true, false));
    p.push(s_endpgm());
    p
}

/// Has `spirv-val`, where there is one, look at `ps` translated.
fn check(ps: &[u32]) {
    let opts = BuildOptions {
        stage: Stage::Pixel,
        ..Default::default()
    };
    let spirv = strata_shader::compile_rdna2_with(ps, [1, 1, 1], &opts)
        .expect("translate")
        .spirv;
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let path = std::env::temp_dir().join("strata-pixel-lane-loops.spv");
    std::fs::write(&path, bytes).unwrap();
    if let Ok(said) = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&path)
        .output()
    {
        assert!(said.status.success(), "{said:?}");
    }
}

#[test]
fn helper_lanes_get_their_turn() {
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
    for count in [true, false] {
        let ps = lane_loop_ps(count);
        check(&ps);
        unsafe { std::ptr::write_bytes(rt, 0, 8 * 256) };
        assert_eq!(draw(&runner, &uma, &ps, rt_va, [0; 32]), 1);
        let drawn: Vec<_> = pixels(rt).into_iter().filter(|p| p[3] != 0).collect();
        assert!((24..40).contains(&drawn.len()), "{} pixels", drawn.len());
        for p in &drawn {
            assert!(p[0] <= 64, "{} turns", p[0]);
            assert_eq!(p[1], 255, "a quad was left without its value ({count})");
        }
    }
    uma.lock().unwrap().destroy_all(&runner);
}
