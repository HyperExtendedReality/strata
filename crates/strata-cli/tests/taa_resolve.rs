//! Runs the title's upscaling temporal resolve (`CS_TAA2_Resolve`) on the GPU
//! with no history to trust: each pixel is then a weighted mean of the 3x3 around it,
//! channel by channel, so a channel read from the wrong place shows. Needs the
//! extracted programs (`STRATA_TITLE_SHADERS=<folder>`); skipped without it.

use ash::vk;
use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::{BdaBuffer, ComputeRunner};
use strata_shader::resource::{ImageBinding, Origin};
use strata_shader::ssa::BuildOptions;

const W: usize = 64;
const H: usize = 64;

fn image(runner: &ComputeRunner, texel: [f32; 4]) -> GpuImage {
    let img = runner
        .create_image(&ImageSpec {
            format: vk::Format::R32G32B32A32_SFLOAT,
            width: W as u32,
            height: H as u32,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: true,
            components: Default::default(),
        })
        .unwrap();
    let bytes: Vec<u8> = texel.iter().flat_map(|v| v.to_le_bytes()).collect();
    runner.upload_image(&img, &bytes.repeat(W * H)).unwrap();
    img
}

fn words(b: &mut BdaBuffer, at: usize, values: &[u32]) {
    let all = unsafe { b.as_mut_slice::<u32>(at / 4 + values.len()) };
    all[at / 4..].copy_from_slice(values);
}

fn floats(b: &mut BdaBuffer, at: usize, values: &[f32]) {
    let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
    words(b, at, &bits);
}

fn buffer_at(at: u64, stride: u32) -> [u32; 4] {
    [
        at as u32,
        (at >> 32) as u32 & 0xffff | stride << 16,
        0x1000,
        0xfac | 22 << 12 | 2 << 28,
    ]
}

/// A program of the title and its images: (table's offset, binding).
fn pass(part: &str) -> Option<(Vec<u32>, Vec<(i64, ImageBinding)>)> {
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
    Some((c.spirv, images))
}

fn bind<'a>(
    images: &[(i64, ImageBinding)],
    sampler: Option<vk::Sampler>,
    image_at: impl Fn(i64) -> &'a GpuImage,
) -> ImageBindings {
    let mut bindings = ImageBindings::default();
    for &(offset, binding) in images {
        let view = image_at(offset).view;
        match binding {
            ImageBinding::Storage(s) => bindings.set_storage(s, view),
            ImageBinding::Sampled(s) => bindings.set_texture(s, view, sampler),
            ImageBinding::Fetched(s) => bindings.set_texture(s, view, None),
        }
    }
    bindings
}

fn push(bda: u64) -> [u8; 128] {
    let mut push = [0u8; 128];
    for (i, value) in [
        (4, bda as u32),
        (5, bda as u32 + 0x2000),
        (31, (bda >> 32) as u32),
    ] {
        push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    push
}

fn texels(runner: &ComputeRunner, img: &GpuImage) -> Vec<[f32; 4]> {
    runner
        .read_image(img, W * H * 16)
        .unwrap()
        .chunks_exact(16)
        .map(|t| {
            std::array::from_fn(|i| f32::from_le_bytes(t[i * 4..i * 4 + 4].try_into().unwrap()))
        })
        .collect()
}

/// With `trust` 0 the output is a weighted mean of the 3x3; with `trust` 1 and a
/// history clamp of nothing it is the filtered input, here the centre alone.
#[test]
fn the_resolve_keeps_each_channel_of_its_input() {
    let Some((spirv, images)) = pass("_TAA2U_CS_TAA2_Resolve_") else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    let sampler = runner
        .create_sampler(&strata_shader::descriptor::SamplerDescriptor::decode(
            [0; 4],
        ))
        .unwrap();
    // (trust, the history's colour, the most of it the blend takes)
    for (trust, history, limit) in [
        (0.0f32, None, 0.0f32),
        (1.0, None, 0.0),
        (1.0, Some([0.5f32, 0.4, 50.0, 0.0]), 0.9),
    ] {
        let mut seed = 0x1234_5678u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 1000) as f32 / 1000.0
        };
        let input: Vec<[f32; 4]> = (0..W * H)
            .map(|_| std::array::from_fn(|_| random()))
            .collect();
        // Against a history, an even sky: whatever the history holds, the
        // clamp to the neighbourhood brings it back to the input.
        let input = match history {
            Some(_) => vec![[0.5, 0.45, 0.3, 1.0]; W * H],
            None => input,
        };
        let colour = image(&runner, [0.0; 4]);
        let bytes: Vec<u8> = input
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        runner.upload_image(&colour, &bytes).unwrap();
        let zero = image(&runner, [0.0; 4]);
        let trusted = image(&runner, [trust; 4]);
        let past = image(&runner, history.unwrap_or([0.0; 4]));
        let outputs: [GpuImage; 6] = std::array::from_fn(|_| image(&runner, [-1.0; 4]));

        let mut b = runner.alloc_bda_buffer(0x40000).unwrap();
        let bda = b.bda;
        words(&mut b, 0, &vec![0; 0x10000]);
        for at in (0..768).step_by(32) {
            words(
                &mut b,
                0x2000 + at,
                &buffer_at(bda + 0x10000 + at as u64 * 0x100, 0),
            );
        }
        // Gains of one, the resolve's constants and the camera's.
        words(&mut b, 128, &buffer_at(bda + 0x4000, 0));
        words(&mut b, 224, &buffer_at(bda + 0x4100, 0));
        floats(&mut b, 0x4000, &[1.0; 4]);
        floats(&mut b, 0x4100, &[1.0; 4]);
        words(&mut b, 0x2000 + 704, &buffer_at(bda + 0x4800, 0));
        words(&mut b, 0x2000 + 672, &buffer_at(bda + 0x4a00, 0));
        let size = [W as f32, H as f32, 1.0 / W as f32, 1.0 / H as f32];
        floats(&mut b, 0x4800, &size);
        floats(&mut b, 0x4800 + 2 * 16, &size);
        // The centre's weight alone, then a history weight of one.
        floats(&mut b, 0x4800 + 6 * 16, &[0.0, 0.0, 0.0, 1.0]);
        floats(&mut b, 0x4800 + 9 * 16, &[limit, limit, 1.0, 1.0]);
        for row in [25, 29] {
            floats(&mut b, 0x4a00 + row * 16, &[0.0, 0.0, 0.0, 1.0]);
        }

        let bindings = bind(&images, Some(sampler), |offset| match offset {
            224 => &colour,
            448 => &past,
            // The stores: mask4, mask2, history, flicker, packed, colour.
            480 => &outputs[0],
            512 => &outputs[1],
            544 => &outputs[2],
            576 => &outputs[3],
            608 => &outputs[4],
            640 => &outputs[5],
            416 => &trusted,
            _ => &zero,
        });
        runner
            .dispatch_spirv_bound(
                &spirv,
                &push(bda),
                [W as u32 / 8, H as u32 / 8, 1],
                None,
                &bindings,
            )
            .unwrap();
        let got = texels(&runner, &outputs[5]);
        let mut wrong = Vec::new();
        for y in 1..H - 1 {
            for x in 1..W - 1 {
                let at = y * W + x;
                let want: [f32; 3] = std::array::from_fn(|c| {
                    if trust > 0.0 {
                        return input[at][c];
                    }
                    // Gaussian weights, exp(-0.4 d^2), over the 3x3.
                    let (mut sum, mut total) = (0.0, 0.0);
                    for i in 0..9 {
                        let (dx, dy) = ((i % 3) as f32 - 1.0, (i / 3) as f32 - 1.0);
                        let w = (-0.4 * (dx * dx + dy * dy)).exp();
                        sum += w * input[at - W - 1 + i / 3 * W + i % 3][c];
                        total += w;
                    }
                    sum / total
                });
                if (0..3).any(|c| !((got[at][c] - want[c]).abs() <= 2e-3)) {
                    wrong.push((x, y, got[at], want));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "trust {trust}, history {history:?}: {} wrong, first {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(4)]
        );
    }
}
