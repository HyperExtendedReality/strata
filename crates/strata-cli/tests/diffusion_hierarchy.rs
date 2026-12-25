//! Runs the title's in-scattering pyramid (`CS_GenerateDiffusionHierarchy_
//! Downscale` and `_Upscale`) on the GPU with synthetic levels and compares
//! both of their output paths with a model of the listings. Needs the
//! extracted programs (`STRATA_TITLE_SHADERS=<folder>`); skipped without it.

use ash::vk;
use strata_gpu::images::{GpuImage, ImageBindings, ImageShape, ImageSpec};
use strata_gpu::runner::{BdaBuffer, ComputeRunner};
use strata_shader::resource::{ImageBinding, Origin};
use strata_shader::ssa::BuildOptions;

type Rgb = [f32; 3];

fn image(
    runner: &ComputeRunner,
    format: vk::Format,
    w: usize,
    h: usize,
    storage: bool,
) -> GpuImage {
    runner
        .create_image(&ImageSpec {
            format,
            width: w as u32,
            height: h as u32,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage,
            components: Default::default(),
        })
        .unwrap()
}

/// RGB to 5_9_9_9 (nearest), as the hardware stores it.
fn pack(c: Rgb) -> u32 {
    let c = c.map(|v| v.clamp(0.0, 65408.0));
    let max = c[0].max(c[1]).max(c[2]).max(1e-20);
    let mut e = (max.log2().floor() as i32 + 16).clamp(0, 31);
    if (max / 2f32.powi(e - 24) + 0.5).floor() >= 512.0 {
        e += 1;
    }
    let m = c.map(|v| (v / 2f32.powi(e - 24) + 0.5).floor() as u32);
    m[0] | m[1] << 9 | m[2] << 18 | (e as u32) << 27
}

fn unpack(w: u32) -> Rgb {
    let scale = 2f32.powi((w >> 27) as i32 - 24);
    std::array::from_fn(|c| (w >> (9 * c) & 511) as f32 * scale)
}

fn half(h: u16) -> f32 {
    let (s, e, m) = (h >> 15, (h >> 10) & 31, (h & 1023) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024.0 + m) * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

struct Level {
    w: usize,
    h: usize,
    texels: Vec<Rgb>,
}

impl Level {
    /// Bilinear with the edges clamped, at a normalised position.
    fn sample(&self, u: f32, v: f32) -> Rgb {
        let (x, y) = (u * self.w as f32 - 0.5, v * self.h as f32 - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let at = |dx: f32, dy: f32| {
            let px = (x.floor() + dx).clamp(0.0, self.w as f32 - 1.0) as usize;
            let py = (y.floor() + dy).clamp(0.0, self.h as f32 - 1.0) as usize;
            self.texels[py * self.w + px]
        };
        let (a, b, c, d) = (at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0), at(1.0, 1.0));
        std::array::from_fn(|i| {
            (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (c[i] * (1.0 - fx) + d[i] * fx) * fy
        })
    }
}

/// The 13-tap downsample with each tap weighed by 1 / (1 + luma).
fn downscaled(source: &Level, w: usize, h: usize) -> Vec<Rgb> {
    let step = if source.w > w { 2.0 } else { 1.0 };
    let (sx, sy) = (step / source.w as f32, step / source.h as f32);
    (0..w * h)
        .map(|i| {
            let u = ((i % w) as f32 + 0.5) / w as f32;
            let v = ((i / w) as f32 + 0.5) / h as f32;
            let boxed = |taps: [(f32, f32); 4]| -> Rgb {
                let (mut sum, mut total) = ([0.0f32; 3], 0.0);
                for (dx, dy) in taps {
                    let c = source.sample(u + dx * sx, v + dy * sy);
                    let weight = 1.0 / (1.0 + 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
                    total += weight;
                    for k in 0..3 {
                        sum[k] += c[k] * weight;
                    }
                }
                sum.map(|s| s / total)
            };
            let inner = boxed([(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)]);
            let mut out = inner.map(|c| 0.5 * c);
            for (cx, cy) in [(-1.0, -1.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 0.0)] {
                let corner = boxed([
                    (cx, cy),
                    (cx + 1.0, cy),
                    (cx, cy + 1.0),
                    (cx + 1.0, cy + 1.0),
                ]);
                for k in 0..3 {
                    out[k] += 0.125 * corner[k];
                }
            }
            out
        })
        .collect()
}

/// `cur + factor * (tent(coarse) - cur)`.
fn upscaled(cur: &Level, coarse: &Level, factor: f32) -> Vec<Rgb> {
    (0..cur.w * cur.h)
        .map(|i| {
            let u = ((i % cur.w) as f32 + 0.5) / cur.w as f32;
            let v = ((i / cur.w) as f32 + 0.5) / cur.h as f32;
            let mut tent = [0.0f32; 3];
            for (dy, wy) in [(-1.0, 0.25), (0.0, 0.5), (1.0, 0.25)] {
                for (dx, wx) in [(-1.0, 0.25), (0.0, 0.5), (1.0, 0.25)] {
                    let c = coarse.sample(u + dx / coarse.w as f32, v + dy / coarse.h as f32);
                    for k in 0..3 {
                        tent[k] += wx * wy * c[k];
                    }
                }
            }
            std::array::from_fn(|k| cur.texels[i][k] + factor * (tent[k] - cur.texels[i][k]))
        })
        .collect()
}

struct Pass {
    spirv: Vec<u32>,
    images: Vec<(i64, ImageBinding)>,
}

fn pass(part: &str) -> Option<Pass> {
    let dir = std::env::var_os("STRATA_TITLE_SHADERS")?;
    let path = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| p.to_string_lossy().contains(part))?;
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

fn words(b: &mut BdaBuffer, at: usize, values: &[u32]) {
    let all = unsafe { b.as_mut_slice::<u32>(at / 4 + values.len()) };
    all[at / 4..].copy_from_slice(values);
}

/// Runs `pass` over `w` x `h`; `user` are s6.. and `packs` the constant bit
/// that picks the 5_9_9_9 path.
fn dispatch<'a>(
    runner: &ComputeRunner,
    pass: &Pass,
    user: &[u32],
    packs: bool,
    (w, h): (usize, usize),
    image_at: impl Fn(i64) -> &'a GpuImage,
) {
    let sampler = runner
        .create_sampler(&strata_shader::descriptor::SamplerDescriptor::decode([
            146,
            0x00c0_0000,
            0x1450_0000,
            0,
        ]))
        .unwrap();
    let mut b = runner.alloc_bda_buffer(0x8000).unwrap();
    let bda = b.bda;
    words(&mut b, 0, &vec![0; 0x2000]);
    // T#s of the title's table differ (address, format): a store whose image
    // a branch picked is matched to one of its two by those words.
    for at in (0..128).step_by(32) {
        words(&mut b, 0x2000 + at, &[0x100 + at as u32; 8]);
    }
    let constants = bda + 0x4000;
    words(
        &mut b,
        3232,
        &[
            constants as u32,
            (constants >> 32) as u32 & 0xffff,
            0x1000,
            0xfac | 22 << 12 | 2 << 28,
        ],
    );
    words(&mut b, 0x4000 + 2412, &[if packs { 32 } else { 0 }]);
    let mut push = [0u8; 128];
    let mut set = |i: usize, v: u32| push[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    set(4, bda as u32);
    set(5, bda as u32 + 0x2000);
    set(31, (bda >> 32) as u32);
    for (i, &v) in user.iter().enumerate() {
        set(6 + i, v);
    }
    let mut bindings = ImageBindings::default();
    for &(offset, binding) in &pass.images {
        let view = image_at(offset).view;
        match binding {
            ImageBinding::Storage(s) => bindings.set_storage(s, view),
            ImageBinding::Sampled(s) => bindings.set_texture(s, view, Some(sampler)),
            ImageBinding::Fetched(s) => bindings.set_texture(s, view, None),
        }
    }
    let groups = [w.div_ceil(8) as u32, h.div_ceil(8) as u32, 1];
    runner
        .dispatch_spirv_bound(&pass.spirv, &push, groups, None, &bindings)
        .unwrap();
}

fn source(runner: &ComputeRunner, level: &Level) -> GpuImage {
    let img = image(
        runner,
        vk::Format::E5B9G9R9_UFLOAT_PACK32,
        level.w,
        level.h,
        false,
    );
    let bytes: Vec<u8> = level
        .texels
        .iter()
        .flat_map(|&c| pack(c).to_le_bytes())
        .collect();
    runner.upload_image(&img, &bytes).unwrap();
    img
}

fn outputs(runner: &ComputeRunner, w: usize, h: usize) -> (GpuImage, GpuImage) {
    (
        image(runner, vk::Format::R16G16B16A16_SFLOAT, w, h, true),
        image(runner, vk::Format::R32_UINT, w, h, true),
    )
}

fn floats(runner: &ComputeRunner, img: &GpuImage, w: usize, h: usize) -> Vec<Rgb> {
    runner
        .read_image(img, w * h * 8)
        .unwrap()
        .chunks_exact(8)
        .map(|t| std::array::from_fn(|c| half(u16::from_le_bytes([t[2 * c], t[2 * c + 1]]))))
        .collect()
}

fn packed(runner: &ComputeRunner, img: &GpuImage, w: usize, h: usize) -> Vec<Rgb> {
    runner
        .read_image(img, w * h * 4)
        .unwrap()
        .chunks_exact(4)
        .map(|t| unpack(u32::from_le_bytes(t.try_into().unwrap())))
        .collect()
}

fn check(what: &str, got: &[Rgb], want: &[Rgb], w: usize) {
    let wrong: Vec<_> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (g, m))| {
            let allow = m[0].max(m[1]).max(m[2]) / 128.0 + 2e-3;
            !(0..3).all(|c| (g[c] - m[c]).abs() <= allow)
        })
        .map(|(i, (g, m))| (i % w, i / w, *g, *m))
        .collect();
    assert!(
        wrong.is_empty(),
        "{what}: {} of {} wrong, first {:?}",
        wrong.len(),
        got.len(),
        &wrong[..wrong.len().min(4)]
    );
}

/// Levels of kinds the sky gives: smooth, far brighter than one, mostly dark,
/// all dark and saturated blue.
fn level(kind: usize, w: usize, h: usize) -> Level {
    let mut seed = 0x9e37_79b9u32 ^ (w as u32) << 3 ^ kind as u32;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 1000) as f32 / 1000.0
    };
    let texels = (0..w * h)
        .map(|i| {
            let (u, v) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
            let c = match kind {
                0 => [0.1 + u, 0.2 + v, 0.5 * (u + v)],
                1 => std::array::from_fn(|_| {
                    let r = random();
                    r * r * r * 4000.0
                }),
                2 => {
                    let lit = random() > 0.99;
                    std::array::from_fn(|c| if lit { 50.0 * (c + 1) as f32 } else { 0.0 })
                }
                3 => [0.0; 3],
                _ => [0.0, 0.0, 65408.0],
            };
            unpack(pack(c))
        })
        .collect();
    Level { w, h, texels }
}

#[test]
fn the_downscale_matches_its_listing_on_both_paths() {
    let Some(p) = pass("CS_GenerateDiffusionHierarchy_Downscale_") else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    for (sw, sh) in [(640usize, 360usize), (320, 180), (80, 45)] {
        let (w, h) = (sw / 2, sh.div_ceil(2));
        for kind in 0..5 {
            let from = level(kind, sw, sh);
            let input = source(&runner, &from);
            let want = downscaled(&from, w, h);
            for packs in [false, true] {
                let (float, raw) = outputs(&runner, w, h);
                let user = [w as u32, h as u32, sw as u32, sh as u32];
                dispatch(&runner, &p, &user, packs, (w, h), |offset| match offset {
                    32 => &float,
                    64 => &raw,
                    _ => &input,
                });
                let got = if packs {
                    packed(&runner, &raw, w, h)
                } else {
                    floats(&runner, &float, w, h)
                };
                check(
                    &format!("{sw}x{sh} kind {kind} packs {packs}"),
                    &got,
                    &want,
                    w,
                );
            }
        }
    }
}

#[test]
fn the_upscale_matches_its_listing_on_both_paths() {
    let Some(p) = pass("CS_GenerateDiffusionHierarchy_Upscale_") else {
        return;
    };
    let runner = ComputeRunner::new().unwrap();
    let factor = 0.6f32;
    for (w, h) in [(640, 360), (160, 90)] {
        let (cw, ch) = (w / 2, h / 2);
        for (cur_kind, coarse_kind) in [(0, 0), (1, 1), (2, 2), (3, 3), (3, 4), (0, 1)] {
            let (cur, coarse) = (level(cur_kind, w, h), level(coarse_kind, cw, ch));
            let (a, b) = (source(&runner, &cur), source(&runner, &coarse));
            let want = upscaled(&cur, &coarse, factor);
            for packs in [false, true] {
                let (float, raw) = outputs(&runner, w, h);
                let user = [
                    (w | h << 16) as u32,
                    (cw | ch << 16) as u32,
                    factor.to_bits(),
                ];
                dispatch(&runner, &p, &user, packs, (w, h), |offset| match offset {
                    0 => &a,
                    32 => &b,
                    64 => &float,
                    _ => &raw,
                });
                let got = if packs {
                    packed(&runner, &raw, w, h)
                } else {
                    floats(&runner, &float, w, h)
                };
                let what = format!("{w}x{h} kinds {cur_kind}/{coarse_kind} packs {packs}");
                check(&what, &got, &want, w);
            }
        }
    }
}

/// `v_movreld v10, 7` with M0 = 2 writes v12, a VGPR the program first names
/// afterwards: the move must still reach it.
#[test]
fn a_relative_move_reaches_a_vgpr_named_only_later() {
    use strata_shader::rdna2::encode::*;
    let mut program = vec![s_mov_b32(124, 6), 0x7e00_0000 | 10 << 17 | 0x42 << 9 | 135];
    program.extend(buffer_store_dword(12, 0, 8, 0));
    program.push(s_endpgm());
    let c =
        strata_shader::compile_rdna2_with(&program, [1, 1, 1], &BuildOptions::default()).unwrap();
    let runner = ComputeRunner::new().unwrap();
    let mut b = runner.alloc_bda_buffer(256).unwrap();
    words(&mut b, 0, &[u32::MAX]);
    let mut push = [0u8; 128];
    let [v0, v1] = [b.bda as u32, (b.bda >> 32) as u32 & 0xffff];
    for (i, v) in [
        (6, 2),
        (8, v0),
        (9, v1),
        (10, 0x100),
        (11, 0xfac | 22 << 12 | 2 << 28),
    ] {
        push[i * 4..i * 4 + 4].copy_from_slice(&u32::to_le_bytes(v));
    }
    push[124..].copy_from_slice(&((b.bda >> 32) as u32).to_le_bytes());
    runner
        .dispatch_spirv_bound(&c.spirv, &push, [1, 1, 1], None, &ImageBindings::default())
        .unwrap();
    assert_eq!(unsafe { b.as_mut_slice::<u32>(1) }[0], 7);
}
