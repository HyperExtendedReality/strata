//! Runs the title's tiled-light material mask passes on the GPU with made-up
//! inputs. Needs the extracted programs (`STRATA_TITLE_SHADERS=<folder>`);
//! skipped without it.

use strata_shader::ssa::BuildOptions;

fn load(part: &str) -> Option<strata_shader::coverage::Program> {
    let dir = std::env::var_os("STRATA_TITLE_SHADERS")?;
    let path = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| p.to_string_lossy().contains(part))?;
    let bytes = std::fs::read(&path).ok()?;
    let name = path.to_string_lossy().into_owned();
    Some(strata_shader::coverage::extract_programs(&name, &bytes).remove(0))
}

use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::{BdaBuffer, ComputeRunner};
use strata_shader::resource::{ImageBinding, Origin};

/// A title compute program with its images at their table offsets.
struct Pass {
    spirv: Vec<u32>,
    /// (table's offset, binding).
    images: Vec<(i64, ImageBinding)>,
}

fn pass(part: &str) -> Option<Pass> {
    let p = load(part)?;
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

fn image(runner: &ComputeRunner, w: u32, h: u32, texels: &[u32]) -> GpuImage {
    let img = runner
        .create_image(&ImageSpec {
            format: ash::vk::Format::R32_SFLOAT,
            width: w,
            height: h,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: true,
            components: Default::default(),
        })
        .unwrap();
    let bytes: Vec<u8> = texels.iter().flat_map(|t| t.to_le_bytes()).collect();
    runner.upload_image(&img, &bytes).unwrap();
    img
}

fn texels(runner: &ComputeRunner, img: &GpuImage, n: usize) -> Vec<u32> {
    let bytes = runner.read_image(img, n * 4).unwrap();
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn words(b: &mut BdaBuffer, at: usize, values: &[u32]) {
    let all = unsafe { b.as_mut_slice::<u32>(at / 4 + values.len()) };
    all[at / 4..].copy_from_slice(values);
}

/// A structured or raw V#.
fn buffer_at(at: u64, stride: u32, records: u32) -> [u32; 4] {
    let oob = if stride == 0 { 2 << 28 } else { 0 };
    [
        at as u32,
        (at >> 32) as u32 & 0xffff | stride << 16,
        records,
        0xfac | 22 << 12 | oob,
    ]
}

#[test]
fn material_tiles_ors_the_16_pixel_masks_of_each_tile() {
    let Some(p) = pass("CS_MaterialTiles_d49") else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    // 80x45 tiles of 16 pixels; 45 is not a multiple of 8.
    let (w, h) = (80u32, 45u32);
    let kind = |x: u32, y: u32| 1u32 << ((x + y) % 2);
    // The first tiles' masks are NaN as floats (every bit of 23..30 set).
    let material = |x: u32, y: u32| match (x / 8, y / 8) {
        (0, 0) => 0xffff_ffff,
        (1, 0) => 0xffbf_ffff,
        (2, 0) => 0x7f80_0001,
        _ => (1u32 << ((x * 7 + y * 3) % 30)) | 1,
    };
    let all = |f: &dyn Fn(u32, u32) -> u32| -> Vec<u32> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect()
    };
    let kinds = image(&runner, w, h, &all(&kind));
    let materials = image(&runner, w, h, &all(&material));
    let out_materials = image(&runner, 10, 6, &[0xdead_beef; 60]);
    let out_kinds = image(&runner, 10, 6, &[0xdead_beef; 60]);
    let mut bindings = ImageBindings::default();
    for &(offset, binding) in &p.images {
        let img = match offset {
            0 => &kinds,
            32 => &materials,
            96 => &out_materials,
            128 => &out_kinds,
            _ => panic!("image at {offset}"),
        };
        match binding {
            ImageBinding::Storage(s) => bindings.set_storage(s, img.view),
            ImageBinding::Sampled(s) | ImageBinding::Fetched(s) => {
                bindings.set_texture(s, img.view, None)
            }
        }
    }
    // 0: s4's table (the V# of constants at 5696), 0x2000: s5's table,
    // 0x3000: constants, 0x4000: indirect arguments.
    let mut b = runner.alloc_bda_buffer(0x10000).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x4000]);
    words(&mut b, 5696, &buffer_at(bda + 0x3000, 0, 0x100));
    words(&mut b, 0x2000 + 64, &buffer_at(bda + 0x4000, 0, 0x8000));
    words(&mut b, 0x3000 + 24, &[w, h]);
    let mut push = [0u8; 128];
    for (i, value) in [
        (4, bda as u32),
        (5, bda as u32 + 0x2000),
        (31, (bda >> 32) as u32),
    ] {
        push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    for round in 0..4 {
        runner
            .dispatch_spirv_bound(&p.spirv, &push, [10, 6, 1], None, &bindings)
            .unwrap();
        let expect = |f: &dyn Fn(u32, u32) -> u32| -> Vec<u32> {
            (0..6)
                .flat_map(|ty| (0..10).map(move |tx| (tx, ty)))
                .map(|(tx, ty)| {
                    let mut or = 0;
                    for y in 0..8 {
                        for x in 0..8 {
                            or |= f((tx * 8 + x).min(w - 1), (ty * 8 + y).min(h - 1));
                        }
                    }
                    or
                })
                .collect()
        };
        assert_eq!(
            texels(&runner, &out_materials, 60),
            expect(&material),
            "materials {round}"
        );
        assert_eq!(
            texels(&runner, &out_kinds, 60),
            expect(&kind),
            "kinds {round}"
        );
        // One indirect draw per material and class some tile has: its instance
        // count, the second word of record `class * 30 + material`.
        let args = unsafe { b.as_slice::<u32>(0x6000 / 4)[0x4000 / 4..].to_vec() };
        let drawn: Vec<usize> = (0..args.len() / 4)
            .filter(|r| args[r * 4 + 1] != 0)
            .collect();
        let (mut kinds_seen, mut materials_seen) = (0u32, 0u32);
        let mut want = std::collections::BTreeSet::new();
        for (k, m) in expect(&kind).into_iter().zip(expect(&material)) {
            kinds_seen |= k;
            materials_seen |= m;
            for class in (0..32).filter(|c| k >> c & 1 != 0) {
                for bit in (0..32).filter(|c| m >> c & 1 != 0) {
                    want.insert(class * 30 + bit);
                }
            }
        }
        println!("classes {kinds_seen:#x} materials {materials_seen:#x}");
        assert_eq!(drawn, want.into_iter().collect::<Vec<_>>(), "draws {round}");
    }
    runner.free_bda_buffer(b);
    drop((kinds, materials, out_materials, out_kinds));
}

/// Uniform inputs must give uniform masks: any difference between tiles is
/// something left over (group memory, registers).
#[test]
fn material_tiles_initial_gives_every_tile_of_a_uniform_screen_the_same_masks() {
    let Some(p) = pass("CS_MaterialTilesInitial") else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    let (w, h) = (1280u32, 720u32);
    let n = (w * h) as usize;
    for alpha_id in [0u32, 3, 17] {
        // The G-buffer's alphas hold the material id over 256.
        let input = image(&runner, w, h, &vec![(alpha_id as f32 / 256.0).to_bits(); n]);
        let zero = image(&runner, w, h, &vec![0; n]);
        let mut bindings = ImageBindings::default();
        let mut outputs: Vec<(i64, GpuImage)> = Vec::new();
        for &(offset, binding) in &p.images {
            match binding {
                ImageBinding::Storage(s) => {
                    if !outputs.iter().any(|(o, _)| *o == offset) {
                        outputs.push((offset, image(&runner, w, h, &vec![0xdead_beef; n])));
                    }
                    let img = &outputs.iter().find(|(o, _)| *o == offset).unwrap().1;
                    bindings.set_storage(s, img.view);
                }
                ImageBinding::Sampled(s) => {
                    let sampler = runner
                        .create_sampler(&strata_shader::descriptor::SamplerDescriptor::decode(
                            [0; 4],
                        ))
                        .unwrap();
                    bindings.set_texture(s, input.view, Some(sampler))
                }
                ImageBinding::Fetched(s) => bindings.set_texture(s, zero.view, None),
            }
        }
        let mut b = runner.alloc_bda_buffer(0x20_0000).unwrap();
        let bda = b.bda;
        words(&mut b, 0, &vec![0; 0x80000]);
        // Every V# either table could hold, then the constants.
        for table in [0x0usize, 0x4000] {
            for at in (0..0x4000).step_by(16) {
                words(&mut b, table + at, &buffer_at(bda + 0x10000, 0, 0x8000));
            }
        }
        let floats = [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32];
        words(&mut b, 0x10000 + 68, &floats.map(f32::to_bits));
        words(&mut b, 0x10000 + 52, &[w, h]);
        let mut push = [0u8; 128];
        for (i, value) in [
            (4, bda as u32),
            (5, bda as u32 + 0x4000),
            (31, (bda >> 32) as u32),
        ] {
            push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        runner
            .dispatch_spirv_bound(&p.spirv, &push, [80, 45, 1], None, &bindings)
            .unwrap();
        for (offset, img) in &outputs {
            let got = texels(&runner, img, n);
            let mut seen = std::collections::BTreeMap::new();
            let mut last = (0, 0);
            for (i, &t) in got.iter().enumerate() {
                if t != 0xdead_beef {
                    *seen.entry(t).or_insert(0u32) += 1;
                    last = (last.0.max(i as u32 % w), i as u32 / w);
                }
            }
            // The 16-pixel tiles' material and class masks: 80x45, all alike.
            if [224, 320].contains(offset) {
                assert_eq!(seen.len(), 1, "id {alpha_id} +{offset}: {seen:x?}");
                assert_eq!(seen.values().next(), Some(&3600), "id {alpha_id} +{offset}");
            }
            println!(
                "id {alpha_id} out +{offset}: up to {last:?} {:x?}",
                seen.iter().take(12).collect::<Vec<_>>()
            );
        }
        runner.free_bda_buffer(b);
        drop((input, zero, outputs));
    }
}

/// The 16-pixel pass on a captured G-buffer (`STRATA_TILE_CAPTURE`, a capture
/// folder): the masks ORed over each 128-pixel tile.
#[test]
fn material_tiles_initial_on_a_captured_g_buffer() {
    let (Some(p), Some(dir)) = (
        pass("CS_MaterialTilesInitial"),
        std::env::var_os("STRATA_TILE_CAPTURE"),
    ) else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let runner = ComputeRunner::new().unwrap();
    let (w, h) = (1280u32, 720u32);
    let n = (w * h) as usize;
    let real = |name: &str, format: ash::vk::Format| {
        let bytes = std::fs::read(dir.join(name)).unwrap();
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
        runner.upload_image(&img, &bytes).unwrap();
        img
    };
    use ash::vk::Format;
    let third = std::env::var("STRATA_TILE_THIRD")
        .unwrap_or_else(|_| "img-1108250000-R8G8B8A8_UNORM-1280x720x1.bin".into());
    // `STRATA_TILE_ID`: every pixel holds that one id instead.
    let uniform: Option<u8> = std::env::var("STRATA_TILE_ID")
        .ok()
        .map(|v| v.parse().unwrap());
    let depth = real(
        "img-1139ee0000-R32_SFLOAT-1280x720x1.bin",
        Format::R32_SFLOAT,
    );
    let mut albedo = real(
        "img-1108610000-R8G8B8A8_SRGB-1280x720x1.bin",
        Format::R8G8B8A8_UNORM,
    );
    if let Some(id) = uniform {
        albedo = runner
            .create_image(&ImageSpec {
                format: Format::R8G8B8A8_UNORM,
                width: w,
                height: h,
                shape: ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: false,
                components: Default::default(),
            })
            .unwrap();
        runner
            .upload_image(&albedo, &[0, 0, 0, id].repeat(n))
            .unwrap();
    }
    let other = real(&third, Format::R8G8B8A8_UNORM);
    let spec = real(
        "img-1107ad0000-R8G8B8A8_UNORM-1280x720x1.bin",
        Format::R8G8B8A8_UNORM,
    );
    let zero = image(&runner, w, h, &vec![0; n]);
    let mut bindings = ImageBindings::default();
    let mut outputs: Vec<(i64, GpuImage)> = Vec::new();
    let sampler = runner
        .create_sampler(&strata_shader::descriptor::SamplerDescriptor::decode(
            [0; 4],
        ))
        .unwrap();
    for &(offset, binding) in &p.images {
        match binding {
            ImageBinding::Storage(s) => {
                if !outputs.iter().any(|(o, _)| *o == offset) {
                    outputs.push((offset, image(&runner, w, h, &vec![0; n])));
                }
                let img = &outputs.iter().find(|(o, _)| *o == offset).unwrap().1;
                bindings.set_storage(s, img.view);
            }
            ImageBinding::Sampled(s) => {
                let img = match offset {
                    3968 => &depth,
                    2336 => &albedo,
                    3488 => &other,
                    3008 => &spec,
                    _ => panic!("gather at {offset}"),
                };
                bindings.set_texture(s, img.view, Some(sampler))
            }
            ImageBinding::Fetched(s) => bindings.set_texture(s, zero.view, None),
        }
    }
    let mut b = runner.alloc_bda_buffer(0x20_0000).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x80000]);
    for table in [0x0usize, 0x4000] {
        for at in (0..0x4000).step_by(16) {
            words(&mut b, table + at, &buffer_at(bda + 0x10000, 0, 0x8000));
        }
    }
    let floats = [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32];
    words(&mut b, 0x10000 + 68, &floats.map(f32::to_bits));
    words(&mut b, 0x10000 + 52, &[w, h]);
    // Off: the debug views that replace a pixel's material id.
    words(&mut b, 0x10000 + 1608, &[1.0f32.to_bits(), 0]);
    let mut push = [0u8; 128];
    for (i, value) in [
        (4, bda as u32),
        (5, bda as u32 + 0x4000),
        (31, (bda >> 32) as u32),
    ] {
        push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    runner
        .dispatch_spirv_bound(&p.spirv, &push, [80, 45, 1], None, &bindings)
        .unwrap();
    let albedo_bytes =
        std::fs::read(dir.join("img-1108610000-R8G8B8A8_SRGB-1280x720x1.bin")).unwrap();
    for (offset, img) in &outputs {
        if ![224, 320].contains(offset) {
            continue;
        }
        let got = texels(&runner, img, n);
        println!("+{offset}");
        for ty in 0..6 {
            let row: Vec<String> = (0..10)
                .map(|tx| {
                    let (mut or, mut empty) = (0, 0);
                    for y in ty * 8..(ty * 8 + 8).min(45) {
                        for x in tx * 8..tx * 8 + 8 {
                            let t = got[(y * w + x) as usize];
                            or |= t;
                            empty += u32::from(t == 0);
                        }
                    }
                    format!("{or:08x}/{empty:02}")
                })
                .collect();
            println!("{}", row.join(" "));
        }
    }
    drop(albedo_bytes);
    // Then the 128-pixel pass on those masks, against the capture's own words.
    let tiles = pass("CS_MaterialTiles_d49").unwrap();
    let find = |offset: i64| &outputs.iter().find(|(o, _)| *o == offset).unwrap().1;
    let out_materials = image(&runner, 10, 6, &[0; 60]);
    let out_kinds = image(&runner, 10, 6, &[0; 60]);
    let mut second = ImageBindings::default();
    for &(offset, binding) in &tiles.images {
        let img = match offset {
            0 => find(320),
            32 => find(224),
            96 => &out_materials,
            128 => &out_kinds,
            _ => panic!("image at {offset}"),
        };
        match binding {
            ImageBinding::Storage(s) => second.set_storage(s, img.view),
            ImageBinding::Sampled(s) | ImageBinding::Fetched(s) => {
                second.set_texture(s, img.view, None)
            }
        }
    }
    words(&mut b, 0, &vec![0; 0x4000]);
    words(&mut b, 5696, &buffer_at(bda + 0x8000, 0, 0x100));
    words(&mut b, 0x4000 + 64, &buffer_at(bda + 0xa000, 0, 0x8000));
    words(&mut b, 0x8000 + 24, &[80, 45]);
    runner
        .dispatch_spirv_bound(&tiles.spirv, &push, [10, 6, 1], None, &second)
        .unwrap();
    let got = texels(&runner, &out_materials, 60);
    let was = std::fs::read(dir.join("img-11062d0000-R32_SFLOAT-10x6x1.bin")).unwrap();
    for ty in 0..6 {
        let row: Vec<String> = (0..10)
            .map(|tx| {
                let i = ty * 10 + tx;
                let was = u32::from_le_bytes(was[i * 4..i * 4 + 4].try_into().unwrap());
                format!("{:08x}/{was:08x}", got[i])
            })
            .collect();
        println!("{}", row.join(" "));
    }
    runner.free_bda_buffer(b);
    drop((depth, albedo, other, spec, zero, outputs));
}
