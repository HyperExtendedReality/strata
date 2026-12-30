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

/// Makes the hashes of the blocks that hold elements `at..at + size` of level
/// `mip` match no bytes: the image got those another way.
pub(crate) fn forget(
    layout: &SurfaceLayout,
    mip: u32,
    at: [u32; 2],
    size: [u32; 2],
    hashes: &mut [u32],
) -> Option<()> {
    if hashes.is_empty() || size[0] == 0 || size[1] == 0 {
        return Some(());
    }
    let per = usize::try_from(layout.alignment).ok()?;
    let m = layout.mips.get(mip as usize)?;
    if !per.is_power_of_two() || per < CHUNK_BYTES {
        return None;
    }
    let [bw, bh] = if m.in_tail {
        [m.width, m.height]
    } else {
        [layout.block[0], layout.block[1]]
    }
    .map(|n| n.max(1));
    let x_end = at[0].saturating_add(size[0]).min(m.width);
    let y_end = at[1].saturating_add(size[1]).min(m.height);
    if at[0] >= x_end || at[1] >= y_end {
        return Some(());
    }
    let from = |v: u32, b: u32| v / b * b;
    for y in (from(at[1], bh)..y_end).step_by(bh as usize) {
        for x in (from(at[0], bw)..x_end).step_by(bw as usize) {
            let at = layout.element_offset(mip, 0, x, y, 0)? as usize & !(per - 1);
            let start = at / CHUNK_BYTES;
            if start >= hashes.len() {
                continue;
            }
            let end = (at + per).div_ceil(CHUNK_BYTES).min(hashes.len());
            for h in &mut hashes[start..end] {
                *h = !*h;
            }
        }
    }
    Some(())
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

    /// A copy into a tiled texture reaches its image without a look at the
    /// memory, all of the image is then as the memory has it, and a later
    /// check of the memory finds nothing it would leave out.
    #[test]
    fn a_copy_into_a_texture_reaches_its_image() {
        use crate::texture::{TRAILER_CONSOLE_SWIZZLE, TRAILER_MAGIC, TextureCache};
        use crate::thin_list::{Surface, TextureCopy, Tiling};
        use strata_shader::descriptor::{ImageDescriptor, ImageKind, Select};
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let base = 0x31_0000_0000u64;
        for (format, bpe, mode, [w, h], level, at, size) in [
            (
                109u32,
                8u32,
                5u8,
                [1024u32, 1024u32],
                0u32,
                [64u32, 128u32],
                [66u32, 66u32],
            ),
            (109, 8, 5, [1000, 1000], 0, [186, 184], [64, 66]),
            (121, 16, 9, [1024, 512], 1, [3, 5], [70, 40]),
            (109, 8, 5, [512, 512], 5, [0, 0], [4, 4]),
        ] {
            let mips = 6u32;
            let tiling = Tiling {
                mode,
                three_d: false,
                width: w,
                height: h,
                depth: 1,
                mips,
                block: 4,
                level,
                slice: 0,
            };
            let layout = tiling.layout(bpe).unwrap();
            let mut d = ImageDescriptor::decode([0; 8]);
            (d.width, d.height, d.depth) = (w, h, 1);
            (d.format, d.sw_mode, d.kind) = (format as _, mode, ImageKind::Tex2D);
            (d.base_address, d.last_level) = (base, (mips - 1) as _);
            d.select = [Select::X, Select::Y, Select::Z, Select::W];
            let mut words = d.encode();
            words[5] = TRAILER_MAGIC | TRAILER_CONSOLE_SWIZZLE | (mips - 1) << 4;
            let memory = std::cell::RefCell::new(
                (0..layout.total_size as usize)
                    .map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8)
                    .collect::<Vec<u8>>(),
            );
            let read = |at: u64, n: usize| {
                let from = at.checked_sub(base)? as usize;
                memory.borrow().get(from..from + n).map(<[u8]>::to_vec)
            };
            let mut cache = TextureCache::new();
            // (The second time its blocks' hashes are made.)
            cache.texture(&runner, words, false, &read).unwrap();
            crate::dirty_log::note(base, 64);
            cache.texture(&runner, words, false, &read).unwrap();

            let row = (u64::from(size[0] * bpe)).next_multiple_of(256);
            let mut from = runner.alloc_bda_buffer(row * u64::from(size[1])).unwrap();
            // SAFETY: mapped; no work uses it yet.
            let given = unsafe {
                let n = (row * u64::from(size[1]) / 4) as usize;
                for (k, v) in from.as_mut_slice::<u32>(n).iter_mut().enumerate() {
                    *v = (k as u32).wrapping_mul(0x9E37_79B9);
                }
                from.as_slice::<u8>(4 * n).to_vec()
            };
            let side = |tiling, row_pitch| Surface {
                va: base,
                row_pitch,
                slice_pitch: row_pitch * u64::from(size[1]),
                bpe,
                tiling,
            };
            let c = TextureCopy {
                dst: side(Some(tiling), 0),
                dst_origin: [at[0], at[1], 0],
                src: side(None, row),
                src_origin: [0; 3],
                extent: [size[0], size[1], 1],
            };
            let mut told = false;
            let span = (base, layout.total_size);
            let src = Some((from.buffer, 0));
            cache.copied_into(&runner, &c, base, span, src, || told = true);
            cache.flush_part_copies(&runner);
            assert!(told);
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let to = layout
                        .element_offset(level, 0, at[0] + x, at[1] + y, 0)
                        .unwrap();
                    let of = (u64::from(y) * row + u64::from(x * bpe)) as usize;
                    memory.borrow_mut()[to as usize..][..bpe as usize]
                        .copy_from_slice(&given[of..][..bpe as usize]);
                }
            }
            let mut want = Vec::new();
            for m in 0..mips {
                let l = &layout.mips[m as usize];
                let start = want.len();
                want.resize(start + (l.width * l.height * bpe) as usize, 0);
                layout
                    .detile_mip(m, 0, &memory.borrow(), &mut want[start..])
                    .unwrap();
            }
            let what = format!("{w}x{h} format {format} level {level}");
            let held = |cache: &TextureCache| {
                let img = cache.image_of(&words).expect("cached");
                runner.read_image_levels(img, want.len(), 4).unwrap()
            };
            assert!(held(&cache) == want, "{what}: after the copy");
            // One block of the memory goes back to what it was: seen.
            crate::dirty_log::note(base, 64);
            cache.texture(&runner, words, false, &read).unwrap();
            assert!(held(&cache) == want, "{what}: after a check");
            cache.destroy(&runner);
            runner.free_bda_buffer(from);
        }
    }

    #[test]
    fn forget_clamps_edge_clipped_rects_and_keeps_other_hashes() {
        let layout = SurfaceLayout::compute(&SurfaceDesc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth: 1,
            mips: 4,
            element_bytes: 8,
            block_dim: 4,
            samples: 1,
            swizzle: Swizzle(5),
        })
        .unwrap();
        let n = (layout.total_size as usize).div_ceil(super::CHUNK_BYTES);
        let mut hashes: Vec<u32> = (0..n as u32).map(|i| i.wrapping_add(1)).collect();
        let before = hashes.clone();
        let m = &layout.mips[0];
        // Edge-clipped rectangle extending past mip width/height must succeed.
        assert_eq!(
            super::forget(
                &layout,
                0,
                [m.width - 1, m.height - 1],
                [32, 32],
                &mut hashes
            ),
            Some(())
        );
        let changed = hashes.iter().zip(&before).filter(|(a, b)| a != b).count();
        assert!(changed > 0 && changed < hashes.len());
        // Empty hash slice is a no-op success, never wiping caller state.
        assert_eq!(super::forget(&layout, 0, [0, 0], [4, 4], &mut []), Some(()));
        // Completely out-of-bounds rectangle is also a safe no-op.
        let snap = hashes.clone();
        assert_eq!(
            super::forget(&layout, 0, [m.width + 8, m.height + 8], [8, 8], &mut hashes),
            Some(())
        );
        assert_eq!(hashes, snap);
    }

    #[test]
    fn batched_copy_buffer_to_parts_matches_individual_copies() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (64u32, 64u32);
        let mk_img = || {
            runner
                .create_image(&ImageSpec {
                    format: vk::Format::R8G8B8A8_UNORM,
                    width: w,
                    height: h,
                    shape: ImageShape::D2 { layers: 1 },
                    mips: 1,
                    storage: false,
                    components: vk::ComponentMapping::default(),
                })
                .unwrap()
        };
        let img_single = mk_img();
        let img_batch = mk_img();
        let zero = vec![0u8; (w * h * 4) as usize];
        runner.upload_image_levels(&img_single, &zero, 1).unwrap();
        runner.upload_image_levels(&img_batch, &zero, 1).unwrap();
        let mut src = runner.alloc_bda_buffer(4096).unwrap();
        unsafe {
            for (i, v) in src.as_mut_slice::<u32>(1024).iter_mut().enumerate() {
                *v = 0xFF00_0000u32 | ((i as u32).wrapping_mul(2654435761) & 0x00FF_FFFF);
            }
        }
        let parts = [
            (
                super::Part {
                    level: 0,
                    at: [0, 0],
                    size: [16, 16],
                    offset: 0,
                },
                0u64,
                16u32,
            ),
            (
                super::Part {
                    level: 0,
                    at: [32, 16],
                    size: [16, 16],
                    offset: 0,
                },
                1024u64,
                16u32,
            ),
        ];
        for (p, off, row) in &parts {
            runner
                .copy_buffer_to_part(&img_single, src.buffer, p, *off, *row)
                .unwrap();
        }
        let regions: Vec<vk::BufferImageCopy> = parts
            .iter()
            .map(|(p, off, row)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(*off)
                    .buffer_row_length(*row)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(p.level)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D {
                        x: p.at[0] as i32,
                        y: p.at[1] as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: p.size[0],
                        height: p.size[1],
                        depth: 1,
                    })
            })
            .collect();
        runner
            .copy_buffer_to_parts(&img_batch, src.buffer, &regions)
            .unwrap();
        let a = runner
            .read_image_levels(&img_single, zero.len(), 1)
            .unwrap();
        let b = runner.read_image_levels(&img_batch, zero.len(), 1).unwrap();
        assert_eq!(a, b);
        runner.free_bda_buffer(src);
        runner.destroy_image(img_single);
        runner.destroy_image(img_batch);
    }
}
