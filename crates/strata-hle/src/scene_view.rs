//! Render targets decoded into viewable PPM images (the scene probe,
//! `STRATA_SCENE_PROBE`): what the title drew before it reached the
//! planes it presents.

use ash::vk::Format as F;
use strata_gpu::images::GpuImage;
use strata_gpu::runner::ComputeRunner;

fn half(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    s * match e {
        0 => m * 2f32.powi(-24),
        31 if m != 0.0 => f32::NAN,
        31 => f32::INFINITY,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn uf(bits: u32, mbits: u32) -> f32 {
    let m = (bits & ((1 << mbits) - 1)) as f32;
    let e = (bits >> mbits) as i32;
    match e {
        0 => m / (1 << mbits) as f32 * 2f32.powi(-14),
        31 => f32::INFINITY,
        _ => (1.0 + m / (1 << mbits) as f32) * 2f32.powi(e - 15),
    }
}

/// What `R16G16B16A16_SFLOAT` texels hold: lit ones, their mean and largest
/// channel (finite ones), and how many are not finite.
pub(crate) fn hdr_level(px: &[u8]) -> (usize, f32, f32, usize) {
    let (mut lit, mut sum, mut max, mut bad) = (0usize, 0f64, 0f32, 0usize);
    for p in px.chunks_exact(8) {
        let c = [0, 2, 4].map(|i| half(u16::from_le_bytes([p[i], p[i + 1]])));
        if c.iter().any(|v| !v.is_finite()) {
            bad += 1;
            continue;
        }
        let m = c[0].max(c[1]).max(c[2]);
        if m > 0.0 {
            lit += 1;
            sum += f64::from(m);
            max = max.max(m);
        }
    }
    (lit, (sum / (px.len() / 8).max(1) as f64) as f32, max, bad)
}

/// Tone-mapped 0..=255 for an HDR value.
fn tone(v: f32) -> u8 {
    if !v.is_finite() || v <= 0.0 {
        return if v.is_infinite() && v > 0.0 { 255 } else { 0 };
    }
    ((v / (1.0 + v)).powf(1.0 / 2.2) * 255.0) as u8
}

/// The image as a PPM at most 640 wide, and a line: non-black share,
/// brightest byte, value range (for one-channel images).
pub(crate) fn to_ppm(runner: &ComputeRunner, img: &GpuImage) -> Result<(Vec<u8>, String), String> {
    let bpp = strata_gpu::images::element_bytes(img.format);
    let (w, h) = (img.width as usize, img.height as usize);
    if bpp == 0 || w == 0 || h == 0 {
        return Err("no size".into());
    }
    let px = runner
        .read_image(img, w * h * bpp)
        .map_err(|e| e.to_string())?;
    let rd16 = |p: &[u8], i: usize| u16::from_le_bytes([p[2 * i], p[2 * i + 1]]);
    let rd32 = |p: &[u8]| u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
    // One value per pixel for one-channel images: scaled by the range.
    let scalar: Option<Vec<f32>> = match img.format {
        F::R32_SFLOAT | F::D32_SFLOAT => Some(
            px.chunks_exact(4)
                .map(|p| f32::from_bits(rd32(p)))
                .collect(),
        ),
        F::R16_UNORM | F::D16_UNORM => {
            Some(px.chunks_exact(2).map(|p| f32::from(rd16(p, 0))).collect())
        }
        F::R16_SFLOAT => Some(px.chunks_exact(2).map(|p| half(rd16(p, 0))).collect()),
        F::R8_UNORM => Some(px.iter().map(|&b| f32::from(b)).collect()),
        _ => None,
    };
    let rgb: Vec<[u8; 3]> = if let Some(v) = &scalar {
        let fin: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
        let lo = fin.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = fin.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = (hi - lo).max(1e-20);
        v.iter()
            .map(|x| {
                let g = if x.is_finite() {
                    ((x - lo) / span * 255.0) as u8
                } else {
                    255
                };
                [g, g, g]
            })
            .collect()
    } else {
        match img.format {
            F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::R8G8B8A8_SNORM => {
                px.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect()
            }
            F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
                px.chunks_exact(4).map(|p| [p[2], p[1], p[0]]).collect()
            }
            F::R16G16B16A16_SFLOAT => px
                .chunks_exact(8)
                .map(|p| {
                    [
                        tone(half(rd16(p, 0))),
                        tone(half(rd16(p, 1))),
                        tone(half(rd16(p, 2))),
                    ]
                })
                .collect(),
            F::R16G16B16A16_UNORM => px.chunks_exact(8).map(|p| [p[1], p[3], p[5]]).collect(),
            F::R16G16_UNORM | F::R16G16_SNORM => {
                px.chunks_exact(4).map(|p| [p[1], p[3], 0]).collect()
            }
            F::R16G16_SFLOAT => px
                .chunks_exact(4)
                .map(|p| [tone(half(rd16(p, 0))), tone(half(rd16(p, 1))), 0])
                .collect(),
            F::R32G32B32A32_SFLOAT => px
                .chunks_exact(16)
                .map(|p| {
                    let f = |i: usize| f32::from_bits(rd32(&p[4 * i..]));
                    [tone(f(0)), tone(f(1)), tone(f(2))]
                })
                .collect(),
            F::B10G11R11_UFLOAT_PACK32 => px
                .chunks_exact(4)
                .map(|p| {
                    let v = rd32(p);
                    [
                        tone(uf(v & 0x7ff, 6)),
                        tone(uf((v >> 11) & 0x7ff, 6)),
                        tone(uf(v >> 22, 5)),
                    ]
                })
                .collect(),
            F::A2B10G10R10_UNORM_PACK32 => px
                .chunks_exact(4)
                .map(|p| {
                    let v = rd32(p);
                    [(v >> 2) as u8, (v >> 12) as u8, (v >> 22) as u8]
                })
                .collect(),
            F::E5B9G9R9_UFLOAT_PACK32 => px
                .chunks_exact(4)
                .map(|p| {
                    let v = rd32(p);
                    let e = 2f32.powi((v >> 27) as i32 - 15 - 9);
                    let c = |s: u32| tone(((v >> s) & 0x1ff) as f32 * e);
                    [c(0), c(9), c(18)]
                })
                .collect(),
            other => return Err(format!("{other:?} not decoded")),
        }
    };
    let nonblack = rgb.iter().filter(|c| c.iter().any(|&b| b != 0)).count();
    let top = rgb.iter().flatten().copied().max().unwrap_or(0);
    let range = scalar.as_ref().map_or(String::new(), |v| {
        let fin: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
        format!(
            ", values {:.4}..{:.4}",
            fin.iter().copied().fold(f32::INFINITY, f32::min),
            fin.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        )
    });
    let step = w.div_ceil(640).max(1);
    let (ow, oh) = (w.div_ceil(step), h.div_ceil(step));
    let mut out = format!("P6\n{ow} {oh}\n255\n").into_bytes();
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            out.extend_from_slice(&rgb[y * w + x]);
        }
    }
    Ok((
        out,
        format!(
            "non-black {:.1}%, brightest {top}{range}",
            nonblack as f64 * 100.0 / rgb.len().max(1) as f64
        ),
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_hdr_level_counts_lit_and_bad_texels_apart() {
        let texel = |r: u16| {
            let mut t = [0u8; 8];
            t[..2].copy_from_slice(&r.to_le_bytes());
            t
        };
        // 0, 1.0, 2.0, NaN
        let px: Vec<u8> = [0, 0x3c00, 0x4000, 0x7e00]
            .into_iter()
            .flat_map(texel)
            .collect();
        assert_eq!(super::hdr_level(&px), (2, 0.75, 2.0, 1));
    }
}
