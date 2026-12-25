//! Runs the title's under-skin blur (`CS_SSSResolve`) on the GPU over evenly
//! lit skin: whatever samples it takes, evenly lit skin stays evenly lit, and
//! grey light stays grey. Needs the extracted programs
//! (`STRATA_TITLE_SHADERS=<folder>`); skipped without it.

use ash::vk;
use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::{BdaBuffer, ComputeRunner};
use strata_shader::resource::{ImageBinding, Origin};
use strata_shader::ssa::BuildOptions;

const W: usize = 256;
const H: usize = 128;
const LIGHT: f32 = 0.25;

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

/// An integer image as Strata holds one: the bits of its R32 texels.
fn integers(runner: &ComputeRunner, value: u32) -> GpuImage {
    image(runner, [f32::from_bits(value), 0.0, 0.0, 1.0])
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

/// The blur's first pass stores the skin's light and depth, then their means
/// over 2x2, 4x4 and 8x8 pixels, each over the texels that have skin.
#[test]
fn the_blurs_levels_are_the_means_of_the_skin_in_them() {
    let Some((spirv, images)) = pass("CS_SSSPrefilterFull_892603fe") else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    let mut seed = 0x1234_5678u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let (mut ids, mut depths, mut lights, mut level) = (vec![], vec![], vec![], vec![]);
    for i in 0..W * H {
        // Whole groups with and without skin, and mixed ones.
        let group = i % W / 16 + i / W / 16;
        let skin = match group % 3 {
            0 => true,
            1 => random() % 4 != 0,
            _ => random() % 16 == 0,
        };
        let halves: [u32; 3] = std::array::from_fn(|_| 0x140 + random() % 0xc0);
        let depth = (random() % 1000) as f32 / 2000.0;
        ids.push([0.0, 0.0, 0.0, if skin { 19.0 } else { 1.0 } / 255.0]);
        depths.push([depth, 0.0, 0.0, 0.0]);
        let packed = halves[0] << 22 | halves[1] << 12 | halves[2] << 2 | 1;
        lights.push([f32::from_bits(packed), 0.0, 0.0, 0.0]);
        let value = |h: u32| {
            let h = h << 5;
            f32::from_bits(((h >> 10) + 112) << 23 | (h & 0x3ff) << 13)
        };
        level.push(if skin {
            [
                value(halves[0]),
                value(halves[1]),
                value(halves[2]),
                1.0 / (1.0 - depth),
            ]
        } else {
            [0.0; 4]
        });
    }
    let upload = |texel: &[[f32; 4]]| {
        let img = image(&runner, [0.0; 4]);
        let bytes: Vec<u8> = texel
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        runner.upload_image(&img, &bytes).unwrap();
        img
    };
    let (ids, depths, lights) = (upload(&ids), upload(&depths), upload(&lights));
    let zero = image(&runner, [0.0; 4]);
    let everywhere = integers(&runner, 0xffff);
    let levels: [GpuImage; 4] = std::array::from_fn(|_| image(&runner, [-1.0; 4]));
    let mut b = runner.alloc_bda_buffer(0x40000).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x10000]);
    // Every table entry that is no image: a buffer of its own.
    for at in (0..448).step_by(32) {
        words(
            &mut b,
            0x2000 + at,
            &buffer_at(bda + 0x10000 + at as u64 * 0x100, 4),
        );
    }
    words(&mut b, 0x2000, &buffer_at(bda + 0x4800, 0));
    words(&mut b, 0x2000 + 416, &buffer_at(bda + 0x4900, 0));
    floats(&mut b, 0x4800, &[1.5, 1.5, 1.0, 0.0]);
    floats(&mut b, 0x4800 + 68, &[W as f32, H as f32]);
    let w = W as u32;
    words(&mut b, 0x4900 + 64, &[w, 1, w / 2, 1, w / 4, 1, w / 8, 1]);
    let bindings = bind(&images, None, |offset| match offset {
        2336 => &ids,
        3520 => &depths,
        32 => &lights,
        64 => &everywhere,
        384 => &levels[0],
        288 => &levels[1],
        352 => &levels[2],
        320 => &levels[3],
        _ => &zero,
    });
    runner
        .dispatch_spirv_bound(
            &spirv,
            &push(bda),
            [w / 16, H as u32 / 16, 1],
            None,
            &bindings,
        )
        .unwrap();
    for (n, img) in levels.iter().enumerate() {
        let got = texels(&runner, img);
        let (lw, lh) = (W >> n, H >> n);
        if n > 0 {
            level = (0..lw * lh)
                .map(|i| {
                    let (x, y) = (i % lw * 2, i / lw * 2);
                    let four = [(0, 0), (1, 0), (0, 1), (1, 1)]
                        .map(|(dx, dy)| level[(y + dy) * lw * 2 + x + dx]);
                    let count = four.iter().filter(|t| t[3] > 0.0).count().max(1) as f32;
                    std::array::from_fn(|c| four.iter().map(|t| t[c]).sum::<f32>() / count)
                })
                .collect();
        }
        let wrong: Vec<usize> = (0..lw * lh)
            .filter(|&i| {
                let g = got[i / lw * W + i % lw];
                (0..4).any(|c| !((g[c] - level[i][c]).abs() <= 1e-4 + level[i][c].abs() * 1e-4))
            })
            .collect();
        assert!(
            wrong.is_empty(),
            "level {n}: {} of {} wrong, first at {}, {}: {:?}, not {:?}",
            wrong.len(),
            lw * lh,
            wrong[0] % lw,
            wrong[0] / lw,
            got[wrong[0] / lw * W + wrong[0] % lw],
            level[wrong[0]]
        );
    }
}

/// The blur's second pass gives each texel without skin the mean of the skin
/// around it (depth too), on every level, and leaves the others alone.
#[test]
fn the_blurs_levels_spread_past_the_edge_of_the_skin() {
    let Some((spirv, images)) = pass("CS_SSSDilateFull_MipMaps") else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    let mut seed = 0x9e37_79b9u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut b = runner.alloc_bda_buffer(0x20000).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x8000]);
    let size = |n: usize| (W >> n, H >> n);
    // (table's offset of the bits, of the image)
    let places = [(0, 256), (128, 160), (64, 224), (96, 192)];
    let (mut bits, mut before) = (vec![], vec![]);
    for (n, (buffer, _)) in places.into_iter().enumerate() {
        let (w, h) = size(n);
        let mut set = vec![0u32; W * H / 32 + 64];
        for i in 0..w * h {
            if random() % 5 == 0 {
                set[i / 32] |= 1 << (i % 32);
            }
        }
        let at = 0x8000 + n * 0x4000;
        words(&mut b, at, &set);
        words(&mut b, 0x2000 + buffer, &buffer_at(bda + at as u64, 4));
        let texel: Vec<[f32; 4]> = (0..W * H)
            .map(|_| std::array::from_fn(|_| (random() % 1000 + 1) as f32 / 500.0))
            .collect();
        bits.push(set);
        before.push(texel);
    }
    words(&mut b, 0x2000 + 32, &buffer_at(bda + 0x5000, 8));
    words(&mut b, 0x2000 + 288, &buffer_at(bda + 0x4900, 0));
    let dims: Vec<u32> = (0..4)
        .flat_map(|n| [size(n).0 as u32, size(n).1 as u32])
        .collect();
    words(&mut b, 0x4900 + 64, &dims);
    let tiles: Vec<u32> = (0..W * H / 256)
        .flat_map(|i| [(i % (W / 16)) as u32, (i / (W / 16)) as u32])
        .collect();
    words(&mut b, 0x5000, &tiles);
    let levels: Vec<GpuImage> = before
        .iter()
        .map(|t| {
            let img = image(&runner, [0.0; 4]);
            let bytes: Vec<u8> = t.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            runner.upload_image(&img, &bytes).unwrap();
            img
        })
        .collect();
    let bindings = bind(&images, None, |offset| {
        let n = places.iter().position(|p| p.1 == offset);
        &levels[n.unwrap_or_else(|| panic!("image at {offset}"))]
    });
    runner
        .dispatch_spirv_bound(
            &spirv,
            &push(bda),
            [tiles.len() as u32 / 2, 1, 1],
            None,
            &bindings,
        )
        .unwrap();
    for (n, img) in levels.iter().enumerate() {
        let (w, h) = size(n);
        let got = texels(&runner, img);
        let (mut wrong, mut example) = (0, None);
        for i in 0..w * h {
            let (x, y) = (i % w, i / w);
            let has = |x: usize, y: usize| {
                let i = y * w + x;
                bits[n][i / 32] >> (i % 32) & 1 != 0
            };
            let at = |x: usize, y: usize| {
                if x < W && y < H {
                    before[n][y * W + x]
                } else {
                    [0.0; 4]
                }
            };
            let mut want = at(x, y);
            if !has(x, y) {
                let (mut sum, mut count) = ([0f32; 4], 0f32);
                for dy in -1..=1isize {
                    for dx in -1..=1isize {
                        // The title's own limits: one past the last texel.
                        let nx = (x as isize + dx).clamp(0, w as isize) as usize;
                        let ny = (y as isize + dy).clamp(0, h as isize) as usize;
                        if (dx, dy) != (0, 0) && has(nx, ny) {
                            let t = at(nx, ny);
                            (0..4).for_each(|c| sum[c] += t[c]);
                            count += 1.0;
                        }
                    }
                }
                if sum[3] != 0.0 {
                    want = sum.map(|v| v / count);
                }
            }
            let g = got[y * W + x];
            if (0..4).any(|c| !((g[c] - want[c]).abs() <= 1e-4)) {
                wrong += 1;
                example.get_or_insert((x, y, g, want));
            }
        }
        println!("level {n}: {wrong} of {} wrong {example:?}", w * h);
        assert_eq!(wrong, 0, "level {n}: {example:?}");
    }
}

#[test]
fn evenly_lit_skin_stays_even_and_grey() {
    let Some((spirv, images)) = pass("CS_SSSResolve_ae43264d") else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    let sampler = runner
        .create_sampler(&strata_shader::descriptor::SamplerDescriptor::decode([
            146,
            0xc0_0000,
            0x1850_0000,
            0,
        ]))
        .unwrap();
    let half = u32::from(half_bits(LIGHT)) >> 5;
    let packed = half << 22 | half << 12 | half << 2 | 1;
    let mut bad = Vec::new();
    // How far (m) behind the skin the blurred light lies. Not further: from
    // 0.05 on, the weights of the channels that travel least are subnormal,
    // which the console flushes (MODE 0xC0) as this does, and the title then
    // divides by next to nothing: single channels go black. Coloured spots on
    // skin therefore mean wrong depths in the blur's input, not a wrong blur.
    for behind in [0.0f32, 0.01, 0.02, 0.03] {
        for few in [false, true] {
            let mut b = runner.alloc_bda_buffer(0x10000).unwrap();
            let bda = b.bda;
            words(&mut b, 0, &vec![0; 0x4000]);
            // 0: the global table (s4); 0x2000: the pass's (s5).
            for (at, buffer, stride) in [
                (672, 0x3000u64, 0),
                (704, 0x3100, 0),
                (768, 0x3800, 0),
                (416, 0x5000, 0),
                (5568, 0x5000, 0),
                (5664, 0x5000, 0),
                (1440, 0x4000, 36),
                (0x2000, 0x4800, 0),
                (0x2000 + 192, 0x5000, 0),
                (0x2000 + 224, 0x4900, 0),
            ] {
                words(&mut b, at, &buffer_at(bda + buffer, stride));
            }
            floats(&mut b, 0x3000, &[1.0, 1.0]);
            words(&mut b, 0x3800 + 900, &[W as u32, H as u32]);
            // A profile: 1/distance of red, green and blue, the longest one.
            for i in 0..4 {
                floats(&mut b, 0x4000 + i * 36, &[0.7, 2.2, 4.5, 1.0 / 0.7]);
                words(&mut b, 0x4000 + i * 36 + 32, &[1]);
            }
            let (w, h) = (W as f32, H as f32);
            floats(&mut b, 0x4800, &[1.5, 1.5, 1.0, 0.0]);
            floats(
                &mut b,
                0x4800 + 16,
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            );
            floats(&mut b, 0x4800 + 68, &[w, h, 1.0 / w, 1.0 / h]);
            floats(&mut b, 0x4900 + 4, &[0.0, 1.0]);
            let most = if few { 1_000_000 } else { 0 };
            words(&mut b, 0x4900 + 12, &[most, most, W as u32, H as u32]);
            words(&mut b, 0x4900 + 32, &[3]);
            floats(&mut b, 0x4900 + 40, &[1.0, 1.0]);

            let zero = image(&runner, [0.0; 4]);
            let albedo = image(&runner, [0.5, 0.5, 0.5, 19.0 / 255.0]);
            let surface = image(&runner, [0.2, 0.2, 1.0, 0.0]);
            let light = integers(&runner, packed);
            let everywhere = integers(&runner, 0xffff);
            let blurred = image(&runner, [LIGHT, LIGHT, LIGHT, 1.0 + behind]);
            let lit = image(&runner, [0.0; 4]);
            let bindings = bind(&images, Some(sampler), |offset| match offset {
                2336 => &albedo,
                3008 => &surface,
                32 => &light,
                64 | 128 => &everywhere,
                96 => &blurred,
                160 => &lit,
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
            let got = texels(&runner, &lit);
            let grey = |t: &[f32; 4]| {
                t[0].is_finite()
                    && (t[0] - t[1]).abs() <= t[0] * 1e-3
                    && (t[0] - t[2]).abs() <= t[0] * 1e-3
            };
            let off = got.iter().filter(|t| !grey(t)).count();
            let (lo, hi) = got
                .iter()
                .flat_map(|t| &t[..3])
                .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            let example = got.iter().find(|t| !grey(t));
            println!("behind {behind} few {few}: {off} coloured, {lo}..{hi} {example:?}");
            if off != 0 || lo <= 0.0 {
                bad.push((behind, few, off, lo, hi));
            }
            runner.free_bda_buffer(b);
            for img in [zero, albedo, surface, light, everywhere, blurred, lit] {
                runner.destroy_image(img);
            }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// `v` (a normal half) as its bits.
fn half_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((((b >> 23) & 0xff) - 112) << 10 | (b >> 13) & 0x3ff) as u16
}

/// The tiles the blur runs over: the classification marks each tile of 16x16
/// pixels that has skin, lists and counts once each that has some or touches
/// one that has, and the next pass makes the count the indirect dispatch's groups.
#[test]
fn every_tile_with_skin_is_listed_and_counted_once() {
    let (Some((classify, images)), Some((set_args, _)), Some((clear, _))) = (
        pass("CS_SSSTileClassification"),
        pass("CS_SetMaterialTileIndirectArgs"),
        pass("CS_ClearMaterialTileCounter"),
    ) else {
        return;
    };
    const TILES: (usize, usize) = (80, 45);
    const SKIN: u32 = 0x20;
    let runner = ComputeRunner::new().unwrap();
    let mut seed = 0x2545_f491u32;
    let mut masks = vec![[0.0f32; 4]; W * H];
    for i in 0..TILES.0 * TILES.1 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let skin = if seed % 23 == 0 { SKIN } else { 0 };
        masks[i / TILES.0 * W + i % TILES.0][0] = f32::from_bits(skin | 0x40 | seed >> 31);
    }
    let skin_at = |x: i32, y: i32| {
        (0..TILES.0 as i32).contains(&x)
            && (0..TILES.1 as i32).contains(&y)
            && masks[y as usize * W + x as usize][0].to_bits() & SKIN != 0
    };
    let wanted: std::collections::BTreeSet<(u32, u32)> = (0..TILES.0 as i32 * TILES.1 as i32)
        .map(|i| (i % TILES.0 as i32, i / TILES.0 as i32))
        .filter(|&(x, y)| (-1..=1).any(|dy| (-1..=1).any(|dx| skin_at(x + dx, y + dy))))
        .map(|(x, y)| (x as u32, y as u32))
        .collect();
    let mask = image(&runner, [0.0; 4]);
    let bytes: Vec<u8> = masks
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    runner.upload_image(&mask, &bytes).unwrap();
    let bits = image(&runner, [0.0; 4]);
    let mut b = runner.alloc_bda_buffer(0x40000).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x10000]);
    const COUNTER: usize = 0x5000;
    const ARGS: usize = 0x5100;
    const LIST: usize = 0x8000;
    // What an earlier frame left there.
    words(&mut b, COUNTER, &[777]);
    words(&mut b, ARGS, &[777, 1, 1]);
    // Three tables: of the clear, the classification and the arguments.
    let tables = [0x2000usize, 0x2400, 0x2800];
    let typed = |at: usize| {
        let mut v = buffer_at(bda + at as u64, 4);
        // 32_UINT.
        v[3] = v[3] & !(0x7f << 12) | 20 << 12;
        v
    };
    for at in (0..256).step_by(32) {
        words(&mut b, tables[0] + at, &buffer_at(bda + 0x20000, 4));
    }
    words(&mut b, tables[0] + 96, &typed(COUNTER));
    words(&mut b, tables[1] + 32, &buffer_at(bda + LIST as u64, 8));
    words(&mut b, tables[1] + 64, &buffer_at(bda + COUNTER as u64, 4));
    words(&mut b, tables[1] + 128, &buffer_at(bda + 0x4800, 0));
    words(&mut b, 0x4800 + 20, &[TILES.0 as u32, TILES.1 as u32]);
    words(&mut b, 0x4800 + 36, &[SKIN]);
    words(&mut b, tables[2], &typed(COUNTER));
    words(&mut b, tables[2] + 32, &typed(ARGS));
    let none = ImageBindings::default();
    let bindings = bind(&images, None, |offset| match offset {
        0 => &mask,
        96 => &bits,
        _ => panic!("image at {offset}"),
    });
    for (spirv, table, groups, bindings) in [
        (&clear, tables[0], [1, 1, 1], &none),
        (&classify, tables[1], [20, 12, 1], &bindings),
        (&set_args, tables[2], [1, 1, 1], &none),
    ] {
        let mut push = push(bda);
        push[20..24].copy_from_slice(&(bda as u32 + table as u32).to_le_bytes());
        runner
            .dispatch_spirv_bound(spirv, &push, groups, None, bindings)
            .unwrap();
    }
    let all = unsafe { b.as_mut_slice::<u32>(0x10000) };
    let count = all[COUNTER / 4] as usize;
    let list: Vec<(u32, u32)> = all[LIST / 4..][..count.min(3600) * 2]
        .chunks_exact(2)
        .map(|t| (t[0], t[1]))
        .collect();
    let args = [all[ARGS / 4], all[ARGS / 4 + 1], all[ARGS / 4 + 2]];
    let listed: std::collections::BTreeSet<_> = list.iter().copied().collect();
    println!(
        "{} tiles, counted {count}, arguments {args:?}",
        wanted.len()
    );
    assert_eq!((list.len(), &listed), (wanted.len(), &wanted));
    assert_eq!(args, [count as u32, 1, 1]);
    let got = texels(&runner, &bits);
    for y in 0..TILES.1 {
        for x in 0..TILES.0 {
            let word = got[y / 4 * W + x / 4][0].to_bits();
            assert_eq!(
                word >> (y % 4 * 4 + x % 4) & 1 != 0,
                skin_at(x as i32, y as i32),
                "tile {x}, {y}"
            );
        }
    }
}
