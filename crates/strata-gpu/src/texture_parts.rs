//! The parts of a tiled texture that changed, for an upload of those alone.
//!
//! A virtual texture's page is some hundred kilobytes of a texture of many
//! megabytes, a new one every frame: read again, that is one block of memory
//! in a hundred changed, and the whole of it was detiled and uploaded (9 % of
//! the replay thread in run G321).

use strata_formats::texture::SurfaceLayout;

use crate::texture::CHUNK_BYTES;

/// A rectangle of one level of the image, in texels, and where its elements
/// lie in the bytes to upload, row after row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Part {
    pub level: u32,
    pub at: [u32; 2],
    pub size: [u32; 2],
    pub offset: usize,
}

/// The parts of levels `first..first + levels` of `src` with a chunk set in
/// `flags`, detiled. `extent`: the texture's texels. `None`: upload it whole
/// (most of it changed, or it is not one plain slice).
pub(crate) fn changed(
    layout: &SurfaceLayout,
    (first, levels): (u32, u32),
    extent: [u32; 2],
    src: &[u8],
    flags: &[u32],
) -> Option<(Vec<u8>, Vec<Part>)> {
    const MOST_PARTS: usize = 1024;
    let per = usize::try_from(layout.alignment).ok()?;
    if layout.thick || layout.slices != 1 || per < CHUNK_BYTES || !per.is_power_of_two() {
        return None;
    }
    let (size, block) = (layout.desc.element_bytes as usize, layout.desc.block_dim);
    let mut bytes = Vec::new();
    let mut parts = Vec::new();
    for level in 0..levels {
        let mip = first + level;
        let m = layout.mips.get(mip as usize)?;
        let texels = extent.map(|n| (n >> mip).max(1));
        // The levels of a tail share a block.
        let [bw, bh] = if m.in_tail {
            [m.width, m.height]
        } else {
            [layout.block[0], layout.block[1]]
        };
        for y0 in (0..m.height).step_by(bh.max(1) as usize) {
            for x0 in (0..m.width).step_by(bw.max(1) as usize) {
                let at = layout.element_offset(mip, 0, x0, y0, 0)? as usize & !(per - 1);
                let chunks = at / CHUNK_BYTES..(at + per).div_ceil(CHUNK_BYTES).min(flags.len());
                if flags.get(chunks)?.iter().all(|&f| f == 0) {
                    continue;
                }
                let (x1, y1) = ((x0 + bw).min(m.width), (y0 + bh).min(m.height));
                parts.push(Part {
                    level,
                    at: [x0 * block, y0 * block],
                    size: [
                        (x1 * block).min(texels[0]) - x0 * block,
                        (y1 * block).min(texels[1]) - y0 * block,
                    ],
                    offset: bytes.len(),
                });
                for y in y0..y1 {
                    for x in x0..x1 {
                        let from = layout.element_offset(mip, 0, x, y, 0)? as usize;
                        bytes.extend_from_slice(src.get(from..from + size)?);
                    }
                }
                if parts.len() > MOST_PARTS || bytes.len() > src.len() / 2 {
                    return None;
                }
                // An offset has to be a multiple of 4 and of an element.
                bytes.resize(bytes.len().next_multiple_of(16), 0);
            }
        }
    }
    Some((bytes, parts))
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use strata_formats::texture::{Dimension, SurfaceDesc, SurfaceLayout, Swizzle};

    use crate::images::{ImageShape, ImageSpec};

    /// An image brought up to date in parts holds what a whole upload would
    /// put there: a page on four blocks, one corner, a small level of the tail.
    #[test]
    fn parts_leave_the_image_as_a_whole_upload_does() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        for (format, size, swizzle, [w, h]) in [
            (vk::Format::BC1_RGBA_UNORM_BLOCK, 8, 5, [2048u32, 1024u32]),
            (vk::Format::BC7_UNORM_BLOCK, 16, 5, [1000, 1000]),
            (vk::Format::BC1_RGBA_UNORM_BLOCK, 8, 9, [2048, 2048]),
        ] {
            let mips = 6;
            let layout = SurfaceLayout::compute(&SurfaceDesc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth: 1,
                mips,
                element_bytes: size,
                block_dim: 4,
                samples: 1,
                swizzle: Swizzle(swizzle),
            })
            .unwrap();
            let whole = |src: &[u8]| {
                let mut out = Vec::new();
                for m in 0..mips {
                    let lm = &layout.mips[m as usize];
                    let at = out.len();
                    out.resize(at + (lm.width * lm.height * size) as usize, 0);
                    layout.detile_mip(m, 0, src, &mut out[at..]).unwrap();
                }
                out
            };
            let mut src: Vec<u8> = (0..layout.total_size as usize)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect();
            let image = runner
                .create_image(&ImageSpec {
                    format,
                    width: w,
                    height: h,
                    shape: ImageShape::D2 { layers: 1 },
                    mips,
                    storage: false,
                    components: vk::ComponentMapping::default(),
                })
                .unwrap();
            runner.upload_image_levels(&image, &whole(&src), 4).unwrap();
            let before = crate::simd::chunk_hashes(&src);
            let last = |m: u32| {
                let l = &layout.mips[m as usize];
                (l.width - 1, l.height - 1)
            };
            let mut touch = |m: u32, x: u32, y: u32| {
                let at = layout.element_offset(m, 0, x, y, 0).unwrap() as usize;
                for b in &mut src[at..at + size as usize] {
                    *b ^= 0xa5;
                }
            };
            for y in 100..166 {
                for x in 90..156 {
                    touch(0, x, y);
                }
            }
            touch(0, last(0).0, last(0).1);
            touch(5, last(5).0, last(5).1);
            let flags: Vec<u32> = crate::simd::chunk_hashes(&src)
                .iter()
                .zip(&before)
                .map(|(a, b)| u32::from(a != b))
                .collect();
            let (bytes, parts) = super::changed(&layout, (0, mips), [w, h], &src, &flags)
                .unwrap_or_else(|| panic!("{format:?} {w}x{h} mode {swizzle}: whole"));
            assert!(!parts.is_empty() && bytes.len() < src.len() / 2);
            runner.upload_image_parts(&image, &bytes, &parts).unwrap();
            let want = whole(&src);
            let got = runner.read_image_levels(&image, want.len(), 4).unwrap();
            assert!(got == want, "{format:?} {w}x{h} mode {swizzle}");
            // Nothing changed: nothing to send. All of it: as a whole.
            let none = vec![0; flags.len()];
            let parts = super::changed(&layout, (0, mips), [w, h], &src, &none);
            assert_eq!(parts, Some((Vec::new(), Vec::new())));
            let all = vec![1; flags.len()];
            assert_eq!(super::changed(&layout, (0, mips), [w, h], &src, &all), None);
            runner.destroy_image(image);
        }
    }
}
