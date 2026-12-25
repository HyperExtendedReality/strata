//! Runs the title's two shadow-reveal passes on the GPU against a CPU version.
//! They say which 128-pixel tiles are lit by the shaders with the directional
//! shadow. Needs the extracted programs (`STRATA_TITLE_SHADERS=<folder>`);
//! skipped without it. `STRATA_REVEAL_CAPTURE=<draw capture folder>` adds the
//! captured mask and depth as inputs and prints the flags they give.

use ash::vk;
use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::{BdaBuffer, ComputeRunner};
use strata_shader::resource::{ImageBinding, Origin};
use strata_shader::ssa::BuildOptions;

const W: usize = 1280;
const H: usize = 720;

struct Pass {
    spirv: Vec<u32>,
    /// (table's offset, binding).
    images: Vec<(i64, ImageBinding)>,
}

fn pass(part: &str) -> Option<Pass> {
    let dir = std::env::var_os("STRATA_TITLE_SHADERS")?;
    let path = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| {
            let n = p.to_string_lossy();
            n.contains(part) && n.ends_with(".bin")
        })?;
    let bytes = std::fs::read(&path).ok()?;
    let p = strata_shader::coverage::extract_programs(&path.to_string_lossy(), &bytes).remove(0);
    let opts = BuildOptions {
        console_wave: strata_shader::wave::console_wave(&p.words),
        compute_inputs: strata_shader::compute_inputs::of(&p.words),
        ..BuildOptions::default()
    };
    let c = strata_shader::compile_rdna2_with(&p.words, p.workgroup_size.unwrap(), &opts).unwrap();
    let decoded = strata_shader::rdna2::decode_program(&p.words).unwrap();
    let uses = strata_shader::resource::trace_descriptors(&decoded);
    let binds = strata_shader::resource::planned_image_bindings(&decoded, &uses, 0, 0);
    let images = uses
        .iter()
        .zip(binds)
        .filter_map(|(u, b)| match u.resource {
            Origin::Load { offset, .. } => Some((i64::from(offset), b?)),
            _ => None,
        })
        .collect();
    Some(Pass {
        spirv: c.spirv,
        images,
    })
}

fn image(runner: &ComputeRunner, format: vk::Format, w: u32, h: u32, bytes: &[u8]) -> GpuImage {
    let img = runner
        .create_image(&ImageSpec {
            format,
            width: w,
            height: h,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: true,
            components: Default::default(),
        })
        .unwrap();
    runner.upload_image(&img, bytes).unwrap();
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
        0x1000,
        0xfac | 22 << 12 | 2 << 28,
    ]
}

fn bind<'a>(p: &Pass, image_at: impl Fn(i64) -> &'a GpuImage) -> ImageBindings {
    let mut bindings = ImageBindings::default();
    for &(offset, binding) in &p.images {
        let img = image_at(offset);
        match binding {
            ImageBinding::Storage(s) => bindings.set_storage(s, img.view),
            ImageBinding::Sampled(s) | ImageBinding::Fetched(s) => {
                bindings.set_texture(s, img.view, None)
            }
        }
    }
    bindings
}

/// The 10x6 flags of a mask and a depth image: what the two passes write.
fn run(
    runner: &ComputeRunner,
    first: &Pass,
    second: &Pass,
    mask: &[u8],
    depth: &[f32],
    enabled: u32,
) -> Vec<u8> {
    let mask = image(runner, vk::Format::R8_UNORM, 1280, 720, mask);
    let bytes: Vec<u8> = depth.iter().flat_map(|v| v.to_le_bytes()).collect();
    let depth = image(runner, vk::Format::R32_SFLOAT, 1280, 720, &bytes);
    let small = image(runner, vk::Format::R8_UNORM, 80, 45, &[7; 80 * 45]);
    let flags = image(runner, vk::Format::R8_UNORM, 10, 6, &[7; 60]);
    // 0: the global table (s4), 0x2000: the passes' table (s5).
    let mut b = runner.alloc_bda_buffer(0x10000).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x4000]);
    words(&mut b, 5696, &buffer_at(bda + 0x3000));
    words(&mut b, 0x3000 + 24, &[80, 45]);
    words(&mut b, 0x3000 + 48, &[enabled]);
    words(&mut b, 0x2000, &buffer_at(bda + 0x4000));
    words(
        &mut b,
        0x4000 + 76,
        &[(1.0f32 / 1280.0).to_bits(), (1.0f32 / 720.0).to_bits()],
    );
    let mut push = [0u8; 128];
    for (i, value) in [
        (4, bda as u32),
        (5, bda as u32 + 0x2000),
        (31, (bda >> 32) as u32),
    ] {
        push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let one = bind(first, |offset| match offset {
        3040 => &mask,
        3968 => &depth,
        32 => &small,
        o => panic!("image at {o}"),
    });
    runner
        .dispatch_spirv_bound(&first.spirv, &push, [80, 45, 1], None, &one)
        .unwrap();
    let two = bind(second, |offset| match offset {
        0 => &small,
        32 => &flags,
        o => panic!("image at {o}"),
    });
    runner
        .dispatch_spirv_bound(&second.spirv, &push, [10, 6, 1], None, &two)
        .unwrap();
    let got = runner.read_image(&flags, 60).unwrap();
    runner.free_bda_buffer(b);
    for img in [mask, depth, small, flags] {
        runner.destroy_image(img);
    }
    got
}

/// A tile is flagged when one of its pixels has both a mask and a depth.
fn on_the_cpu(mask: &[u8], depth: &[f32]) -> Vec<u8> {
    let mut flags = vec![0u8; 60];
    for y in 0..H {
        for x in 0..W {
            if mask[y * W + x] != 0 && depth[y * W + x] != 0.0 {
                flags[y / 128 * 10 + x / 128] = 255;
            }
        }
    }
    flags
}

#[test]
fn reveal_flags_are_the_tiles_with_a_masked_pixel() {
    let (Some(first), Some(second)) = (
        pass("CS_ShadowRevealTilesInitial_"),
        pass("CS_ShadowRevealTiles_f146"),
    ) else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    // One pixel in some tiles, in odd places; others get only one of the two.
    let (mut mask, mut depth) = (vec![0u8; W * H], vec![0f32; W * H]);
    for t in 0..60 {
        let x = t % 10 * 128 + (t * 37) % 128;
        let y = (t / 10 * 128 + (t * 53) % 80).min(H - 1);
        if t % 3 != 1 {
            mask[y * W + x] = if t % 2 == 0 { 1 } else { 255 };
        }
        if t % 3 != 2 {
            depth[y * W + x] = if t % 2 == 0 { -0.02 } else { 1e-3 };
        }
    }
    let want = on_the_cpu(&mask, &depth);
    assert_eq!(run(&runner, &first, &second, &mask, &depth, 1), want);
    // The constant buffer's word 12 turns every flag off.
    assert_eq!(run(&runner, &first, &second, &mask, &depth, 0), vec![0; 60]);

    let Some(dir) = std::env::var_os("STRATA_REVEAL_CAPTURE") else {
        return;
    };
    let read = |name: &str| std::fs::read(std::path::Path::new(&dir).join(name)).unwrap();
    let mask = read("img-10e42e0000-R8_UNORM-1280x720x1.bin");
    let depth: Vec<f32> = read("img-1139ee0000-R32_SFLOAT-1280x720x1.bin")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let got = run(&runner, &first, &second, &mask, &depth, 1);
    assert_eq!(got, on_the_cpu(&mask, &depth));
    let captured = read("img-11062b0000-R8_UNORM-10x6x1.bin");
    println!(
        "captured inputs give {} flagged tiles; the capture holds {}",
        got.iter().filter(|&&f| f != 0).count(),
        captured.iter().filter(|&&f| f != 0).count()
    );
}
