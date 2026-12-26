#![cfg(windows)]

//! A wave32 pixel shader keeps a lane mask in one register. The host's waves
//! have 64 lanes: a mask read back as the number of its lower half turned the
//! upper half's pixels off (the title's lamps went missing in quads), or on.

use ash::vk;
use strata_gpu::graphics::{DrawArgs, GraphicsPsoState};
use strata_gpu::images::{ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::ComputeRunner;
use strata_shader::geometry::PsInputVgprs;
use strata_shader::rdna2::encode::*;
use strata_shader::ssa::{BuildOptions, Stage};

const SIZE: u32 = 128;

/// Red and green are 1 where `x` (`y` if `down`) has bit `bit`. Red comes from
/// a mask saved in `s1` before `s2` is written, green from `s_cselect_b32` of
/// EXEC and 0.
fn masked_ps(bit: u32, down: bool) -> Vec<u32> {
    let s_mov_b32 = |dst: u32, src: u32| 0xbe80_0300 | dst << 16 | src;
    let (exec_lo, minus_one, zero) = (126, 193, 128);
    let from = if down { 3 } else { 2 };
    let mut p = vec![
        v_mov_b32_sgpr(4, 128),
        v_mov_b32_sgpr(5, 128),
        v_mov_b32_sgpr(6, 128),
        v_mov_b32_sgpr(7, 242),
        // v_cvt_u32_f32 v0, v[from] ; v_and_b32 v0, 1 << bit, v0
        0x7e00_0000 | 7 << 9 | (256 + from),
        0x1b << 25 | (128 + (1 << bit)),
        // v_cmpx_ne_u32 0, v0
        0x7c00_0000 | 0xd5 << 17 | zero,
        // s_or_saveexec_b32 s1, -1
        0xbe80_3d00 | 1 << 16 | minus_one,
        // v_readlane_b32 s2, v7, 0
        0b11_0101 << 26 | 0x360 << 16 | 2,
        (256 + 7) | zero << 9,
        s_mov_b32(exec_lo, 1),
        v_mov_b32_sgpr(4, 242),
        // s_cmp_eq_u32 0, 0 ; s_cselect_b32 s3, exec_lo, 0
        0xbf06_0000 | zero << 8 | zero,
        0x8500_0000 | 3 << 16 | zero << 8 | exec_lo,
        s_mov_b32(exec_lo, minus_one),
        // s_and_saveexec_b32 s5, s3
        0xbe80_3c00 | 5 << 16 | 3,
        v_mov_b32_sgpr(5, 242),
        s_mov_b32(exec_lo, 5),
    ];
    p.extend(exp(0, 0xf, [4, 5, 6, 7], true, false));
    p.push(s_endpgm());
    p
}

#[test]
fn a_wave32_mask_holds_in_both_halves_of_a_wave() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let build = |words: &[u32], opts: &BuildOptions| {
        strata_shader::compile_rdna2_with(words, [1, 1, 1], opts)
            .unwrap()
            .spirv
    };
    let vs = build(
        &strata_shader::test_kernels::fullscreen_triangle_vs(),
        &BuildOptions {
            stage: Stage::Vertex,
            ..BuildOptions::default()
        },
    );
    for (bit, down) in (0..6).flat_map(|b| [(b, false), (b, true)]) {
        let ps = build(
            &masked_ps(bit, down),
            &BuildOptions {
                stage: Stage::Pixel,
                ps_input_vgprs: Some(PsInputVgprs {
                    persp_center: Some(0),
                    pos_x: Some(2),
                    pos_y: Some(3),
                    total_vgprs: 4,
                    ..Default::default()
                }),
                ..BuildOptions::default()
            },
        );
        let color = runner
            .create_image(&ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: SIZE,
                height: SIZE,
                shape: ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: false,
                components: Default::default(),
            })
            .unwrap();
        runner
            .clear_image_aspects(&color, false, false, [0; 4], 0.0, 0)
            .unwrap();
        runner
            .draw_spirv_with_state(
                &vs,
                &ps,
                &[0u8; 128],
                DrawArgs {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                &[&color],
                None,
                None,
                &ImageBindings::default(),
                &GraphicsPsoState {
                    cull_mode: vk::CullModeFlags::NONE,
                    ..GraphicsPsoState::default()
                },
            )
            .unwrap();
        let got = runner
            .read_image(&color, (SIZE * SIZE * 4) as usize)
            .unwrap();
        let wrong = |channel: usize| {
            (0..SIZE * SIZE)
                .filter(|i| {
                    let along = if down { i / SIZE } else { i % SIZE };
                    let want = if along >> bit & 1 != 0 { 255 } else { 0 };
                    got[*i as usize * 4 + channel] != want
                })
                .count()
        };
        assert_eq!(
            (wrong(0), wrong(1)),
            (0, 0),
            "wrong pixels (saved mask, selected mask), bit {bit}, down {down}"
        );
    }
}
