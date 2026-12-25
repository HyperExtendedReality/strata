//! Runs the title's exposure measurement (`avgLuminanceCompute`) on the GPU
//! over a picture of known brightness. Needs the extracted programs
//! (`STRATA_TITLE_SHADERS=<folder>`); skipped without it.

use ash::vk;
use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::{BdaBuffer, ComputeRunner};
use strata_shader::resource::{ImageBinding, Origin};
use strata_shader::ssa::BuildOptions;

const W: usize = 256;
const H: usize = 128;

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

/// Every pixel is counted once, and the averages of the dark, middle and
/// bright parts are the picture's.
#[test]
fn the_exposure_measures_the_whole_picture() {
    let (Some(count), Some(average)) = (
        pass("_avgLuminanceCompute_ComputeSceneHistogramCS"),
        pass("ComputeAverageLuminanceFromHistogramCS_b3fd0161"),
    ) else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    let mut seed = 0x2545_f491u32;
    for bright in [1.0f32, 64.0] {
        let (mut texel, mut lums) = (vec![], vec![]);
        for _ in 0..W * H {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let v = bright * (0.01 + (seed % 1000) as f32 / 1000.0);
            lums.push(v);
            texel.extend([v, v, v, 1.0].iter().flat_map(|v: &f32| v.to_le_bytes()));
        }
        let scene = image(&runner, [0.0; 4]);
        runner.upload_image(&scene, &texel).unwrap();
        // Mean, least and most.
        let range = image(&runner, [0.5 * bright, 0.005 * bright, 2.0 * bright, 0.0]);
        let ones = image(&runner, [1.0; 4]);
        let out = image(&runner, [-1.0; 4]);
        let mut b = runner.alloc_bda_buffer(0x10000).unwrap();
        let bda = b.bda;
        words(&mut b, 0, &vec![0; 0x4000]);
        words(&mut b, 0x2000 + 64, &buffer_at(bda + 0x6000, 16));
        words(&mut b, 0x2000 + 96, &buffer_at(bda + 0x5000, 4));
        // The brightness scale, through the other table.
        words(&mut b, 128, &buffer_at(bda + 0x4100, 4));
        words(&mut b, 0x2000 + 160, &buffer_at(bda + 0x5000, 4));
        words(&mut b, 0x2000 + 192, &buffer_at(bda + 0x4200, 0));
        floats(&mut b, 0x4100, &[1.0]);
        floats(&mut b, 0x4200 + 32, &[0.0, 0.0, 1.0, 1.0]);
        floats(&mut b, 0x4200 + 56, &[W as f32, H as f32]);
        let bindings = bind(&count.1, None, |offset| match offset {
            0 => &range,
            32 => &scene,
            _ => &ones,
        });
        runner
            .dispatch_spirv_bound(&count.0, &push(bda), [W as u32 / 16, 1, 1], None, &bindings)
            .unwrap();
        let bins = unsafe { b.as_mut_slice::<u32>(0x6000 / 4) }[0x1400..0x1500].to_vec();
        assert_eq!(bins.iter().sum::<u32>() as usize, W * H, "{bins:?}");

        // Its own constants, where the first program's image range was.
        words(&mut b, 0x2000 + 160, &buffer_at(bda + 0x4300, 0));
        floats(&mut b, 0x4300 + 32, &[0.0, 0.0, 1.0, 1.0]);
        floats(&mut b, 0x4300 + 56, &[W as f32, H as f32, 0.25, 0.25]);
        floats(&mut b, 0x4300 + 84, &[-8.0, 8.0, 1.0, 0.0]);
        floats(&mut b, 0x4300 + 96, &[0.0, 1.0, 1.0, 0.0, 1.0, 1.0]);
        let bindings = bind(&average.1, None, |offset| match offset {
            0 => &range,
            128 => &out,
            other => panic!("image at {other}"),
        });
        runner
            .dispatch_spirv_bound(&average.0, &push(bda), [1, 1, 1], None, &bindings)
            .unwrap();
        let got = texels(&runner, &out)[0];
        // The darkest quarter, the half between and the brightest quarter.
        lums.sort_by(f32::total_cmp);
        let (low, rest) = lums.split_at(W * H / 4);
        let (middle, high) = rest.split_at(W * H / 2);
        for (got, part) in got.iter().zip([low, middle, high]) {
            let mean = part.iter().sum::<f32>() / part.len() as f32;
            assert!((got / mean - 1.0).abs() < 0.02, "{got}, not {mean}");
        }
    }
}
