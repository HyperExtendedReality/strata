//! Runs the title's tiled-light vertex shader on the GPU with made-up tile
//! masks, then tests its quads with depth EQUAL against the material depth
//! plane Strata makes from the R16 ids. Needs the extracted programs
//! (`STRATA_TITLE_SHADERS=<folder>`); skipped without it.

use ash::vk;
use strata_gpu::graphics::{DrawArgs, GraphicsPsoState};
use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::{BdaBuffer, ComputeRunner};
use strata_shader::resource::{ImageBinding, Origin};
use strata_shader::ssa::{BuildOptions, Stage};

const W: u32 = 1280;
const H: u32 = 720;

fn load(part: &str) -> Option<strata_shader::coverage::Program> {
    let dir = std::env::var_os("STRATA_TITLE_SHADERS")?;
    let path = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| {
            let n = p.to_string_lossy();
            n.contains(part) && n.ends_with(".bin")
        })?;
    let bytes = std::fs::read(&path).ok()?;
    let name = path.to_string_lossy().into_owned();
    Some(strata_shader::coverage::extract_programs(&name, &bytes).remove(0))
}

fn image(
    runner: &ComputeRunner,
    format: vk::Format,
    w: u32,
    h: u32,
    bytes: Option<&[u8]>,
) -> GpuImage {
    let img = runner
        .create_image(&ImageSpec {
            format,
            width: w,
            height: h,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: false,
            components: Default::default(),
        })
        .unwrap();
    if let Some(b) = bytes {
        runner.upload_image(&img, b).unwrap();
    }
    img
}

fn words(b: &mut BdaBuffer, at: usize, values: &[u32]) {
    let all = unsafe { b.as_mut_slice::<u32>(at / 4 + values.len()) };
    all[at / 4..].copy_from_slice(values);
}

fn buffer_at(at: u64) -> [u32; 4] {
    [
        at as u32,
        (at >> 32) as u32 & 0xffff,
        0x100,
        0xfac | 22 << 12 | 2 << 28,
    ]
}

/// A pixel shader that writes 1 to target 0.
fn white_ps() -> Vec<u32> {
    let mut p = vec![strata_shader::rdna2::encode::v_mov_b32_sgpr(0, 242)];
    p.extend(strata_shader::rdna2::encode::exp(
        0,
        0xf,
        [0, 0, 0, 0],
        true,
        false,
    ));
    p.push(strata_shader::rdna2::encode::s_endpgm());
    p
}

#[test]
fn every_masked_tile_gives_a_quad_that_passes_depth_equal() {
    let Some(vs) = load("VS_TiledLighting_44e") else {
        return;
    };
    let opts = BuildOptions {
        stage: Stage::Vertex,
        console_wave: strata_shader::wave::console_wave(&vs.words),
        ..BuildOptions::default()
    };
    let vs_spirv = strata_shader::compile_rdna2_with(&vs.words, [1, 1, 1], &opts)
        .unwrap()
        .spirv;
    let ps_spirv = strata_shader::compile_rdna2_with(
        &white_ps(),
        [1, 1, 1],
        &BuildOptions {
            stage: Stage::Pixel,
            ..BuildOptions::default()
        },
    )
    .unwrap()
    .spirv;
    let decoded = strata_shader::rdna2::decode_program(&vs.words).unwrap();
    let uses = strata_shader::resource::trace_descriptors(&decoded);
    let binds = strata_shader::resource::planned_image_bindings(&decoded, &uses, 0, 0);
    let runner = ComputeRunner::new().unwrap();

    // 10x6 tiles of 128 pixels; the last row is 80 pixels high.
    let class_mask = |t: u32| 1u32 << (t % 4) | if t % 7 == 0 { 1 << 2 } else { 0 };
    let material_mask = |t: u32| 1u32 << (t % 30) | 1 << ((t * 7 + 3) % 30) | u32::from(t >= 50);
    let tiles =
        |f: &dyn Fn(u32) -> u32| -> Vec<u8> { (0..60).flat_map(|t| f(t).to_le_bytes()).collect() };
    let classes = image(
        &runner,
        vk::Format::R32_SFLOAT,
        10,
        6,
        Some(&tiles(&class_mask)),
    );
    let materials = image(
        &runner,
        vk::Format::R32_SFLOAT,
        10,
        6,
        Some(&tiles(&material_mask)),
    );
    let flags = image(
        &runner,
        vk::Format::R8_UNORM,
        10,
        6,
        Some(&{
            let mut f = [0u8; 60];
            f.iter_mut().step_by(3).for_each(|v| *v = 1);
            f
        }),
    );
    let mut bindings = ImageBindings::default();
    for (u, b) in uses.iter().zip(binds) {
        let (Origin::Load { offset, .. }, Some(b)) = (&u.resource, b) else {
            continue;
        };
        let img = match *offset as i64 {
            32 => &classes,
            64 => &materials,
            128 => &flags,
            o => panic!("image at {o}"),
        };
        match b {
            ImageBinding::Storage(s) => bindings.set_storage(s, img.view),
            ImageBinding::Sampled(s) | ImageBinding::Fetched(s) => {
                bindings.set_texture(s, img.view, None)
            }
        }
    }

    let mut b = runner.alloc_bda_buffer(0x10000).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x4000]);
    words(&mut b, 5696, &buffer_at(bda + 0x3000));
    let steps = image(&runner, vk::Format::R16_UNORM, W, H, None);
    let depth = image(&runner, vk::Format::D32_SFLOAT_S8_UINT, W, H, None);
    let color = image(&runner, vk::Format::R8G8B8A8_UNORM, W, H, None);
    let tile_of = |x: u32, y: u32| y / 128 * 10 + x / 128;

    let mut failures = Vec::new();
    // The second root constant picks tiles by their flag: all of them,
    // those with it, those without.
    for (mode, class_only) in [(0u32, 0u32), (0, 2), (1, 2), (2, 2)] {
        let cb = [
            (128.0f32 / W as f32).to_bits(),
            (128.0f32 / H as f32).to_bits(),
            6,
            0,
            10,
        ];
        words(&mut b, 0x3000, &cb);
        words(&mut b, 0x3000 + 60, &[class_only]);
        for (class, material) in (0..4u32).flat_map(|c| (0..30u32).map(move |m| (c, m))) {
            let id = class * 30 + material;
            let raw: Vec<u8> = (id as u16).to_le_bytes().repeat((W * H) as usize);
            runner.upload_image(&steps, &raw).unwrap();
            runner
                .clear_image_aspects(&depth, true, true, [0; 4], 0.0, 0)
                .unwrap();
            runner.copy_unorm16_to_depth32(&steps, &depth).unwrap();
            runner
                .clear_image_aspects(&color, false, false, [0; 4], 0.0, 0)
                .unwrap();
            let mut push = [0u8; 128];
            for (i, value) in [
                (8, bda as u32),
                (9, bda as u32 + 0x2000),
                (10, id),
                (11, mode),
                (31, (bda >> 32) as u32),
            ] {
                push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
            let state = GraphicsPsoState {
                depth_test_enable: true,
                depth_write_enable: false,
                depth_compare_op: vk::CompareOp::EQUAL,
                depth_format: Some(vk::Format::D32_SFLOAT_S8_UINT),
                cull_mode: vk::CullModeFlags::NONE,
                ..GraphicsPsoState::default()
            };
            runner
                .draw_spirv_with_state(
                    &vs_spirv,
                    &ps_spirv,
                    &push,
                    DrawArgs {
                        vertex_count: 360,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    &[&color],
                    Some(&depth),
                    None,
                    &bindings,
                    &state,
                )
                .unwrap();
            let got = runner.read_image(&color, (W * H * 4) as usize).unwrap();
            let (mut missing, mut extra, mut wanted) = (0u32, 0u32, 0u32);
            let mut first = None;
            for y in 0..H {
                for x in 0..W {
                    let t = tile_of(x, y);
                    let flagged = t % 3 == 0;
                    let want = (mode == 0 || (mode == 1) == flagged)
                        && material_mask(t) >> material & 1 != 0
                        && (class_only == 0 || class_mask(t) >> class & 1 != 0);
                    let drawn = got[((y * W + x) * 4) as usize] != 0;
                    wanted += u32::from(want);
                    if want != drawn {
                        first.get_or_insert((x, y, drawn));
                        if want {
                            missing += 1;
                        } else {
                            extra += 1;
                        }
                    }
                }
            }
            if missing + extra != 0 {
                failures.push((
                    mode, class_only, class, material, wanted, missing, extra, first,
                ));
            }
        }
    }
    runner.free_bda_buffer(b);
    drop((classes, materials, flags, steps, depth, color));
    assert!(
        failures.is_empty(),
        "{} of 480 draws wrong, first: {:?}",
        failures.len(),
        &failures[..failures.len().min(8)]
    );
}
