//! Textures made from console image descriptors (T#) and title memory.
//!
//! A T# names an address, format, size and tiling; Strata reads the texel
//! bytes there (title memory is host memory), detiles them, and keeps a
//! Vulkan image per descriptor, uploaded again when the bytes change.
//! Storage images a shader wrote are copied back to title memory with
//! [`TextureCache::write_back`], since the title's CPU code reads them there.
//!
//! Layouts: `SW_MODE` 0 is linear with rows padded to 256 bytes; 9 and 10
//! (`64KB_S`/`64KB_D`) use Strata's 8×8 Morton micro-tile model, the one its
//! own `XGTextureAddressComputer` reports to titles (`strata-hle::xg`). That
//! model is not AMD's full address equation; other modes are refused.
//! Levels, array layers, cube faces and 3D slices follow one another (see
//! [`SurfaceModel`]); BCn formats tile 4×4 blocks as elements.
//! Only float-typed (`UNORM`/`SNORM`/`FLOAT`) and BCn formats are made,
//! because translated shaders declare float images; integer formats are
//! refused.

use std::collections::HashMap;

use ash::vk;
use strata_shader::descriptor::{ImageDescriptor, ImageKind, SamplerDescriptor, Select};
use strata_shader::format::{FormatInfo, NumFormat, gfx10_format};
use strata_shader::resource::ImageDim;
use thiserror::Error;

use crate::context::GpuError;
use crate::images::{GpuImage, ImageShape, ImageSpec, level_extent};
use crate::runner::ComputeRunner;

#[derive(Debug, Error)]
pub enum TextureError {
    #[error("image format {0} is not one Strata reads")]
    Format(u16),
    #[error("integer image format {0}: translated shaders read float images")]
    IntegerFormat(u16),
    #[error("image kind {0:?} is not one Strata reads")]
    Kind(ImageKind),
    #[error("a {shape:?} image cannot be bound as a {dim:?} image")]
    View { shape: ImageShape, dim: ImageDim },
    #[error("swizzle mode {0} is not modelled")]
    SwizzleMode(u8),
    #[error("cannot read {len} bytes of texels at 0x{addr:x}")]
    Read { addr: u64, len: usize },
    #[error("cannot write texels back to 0x{0:x}")]
    Write(u64),
    #[error("the device cannot {what} {format:?} images")]
    Unsupported {
        format: vk::Format,
        what: &'static str,
    },
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Schema version mixed into persistent texture-cache keys so detiler/layout
/// algorithm changes cleanly invalidate stale on-disk entries.
pub const TEXTURE_CACHE_SCHEMA_VERSION: u32 = 4;

/// Expected byte length of the tightly packed detiled output for `model`.
pub fn surface_tight_bytes(model: &SurfaceModel) -> usize {
    let mut total = 0usize;
    for l in 0..model.levels {
        let m = model.first_level + l;
        let (w, h) = level_extent(model.desc.width, model.desc.height, m);
        let ew = w.div_ceil(model.block) as usize;
        let eh = h.div_ceil(model.block) as usize;
        total += ew * eh * model.bpe * model.slices(m) as usize;
    }
    total
}

/// The complete identity of a detiled surface for the persistent cache:
/// schema version, every field [`SurfaceModel::detile_levels`] depends on
/// (Vulkan and T# format, dimensions, swizzle mode, element size, block
/// size, shape and slice count, mip range) and the source length plus a
/// host-independent 128-bit digest of the source bytes. Linear row pitch,
/// level and slice offsets are derived from these fields.
pub fn surface_cache_identity(model: &SurfaceModel, src: &[u8]) -> Vec<u8> {
    let mut id = Vec::with_capacity(80);
    id.extend_from_slice(&TEXTURE_CACHE_SCHEMA_VERSION.to_le_bytes());
    id.extend_from_slice(&(model.format.as_raw() as u32).to_le_bytes());
    id.extend_from_slice(&model.desc.width.to_le_bytes());
    id.extend_from_slice(&model.desc.height.to_le_bytes());
    id.push(model.desc.sw_mode);
    id.extend_from_slice(&model.desc.format.to_le_bytes());
    id.extend_from_slice(&(model.bpe as u32).to_le_bytes());
    id.extend_from_slice(&model.block.to_le_bytes());
    id.extend_from_slice(&model.first_level.to_le_bytes());
    id.extend_from_slice(&model.levels.to_le_bytes());
    let (shape_tag, shape_val) = match model.shape {
        ImageShape::D2 { layers } => (2u32, layers),
        ImageShape::Cube { cubes } => (3u32, cubes),
        ImageShape::D3 { depth } => (4u32, depth),
    };
    id.extend_from_slice(&shape_tag.to_le_bytes());
    id.extend_from_slice(&shape_val.to_le_bytes());
    id.extend_from_slice(&(src.len() as u64).to_le_bytes());
    id.extend_from_slice(&crate::texstore::content_digest(src).to_le_bytes());
    id
}

/// Deterministic, cross-host persistent texture-cache key: FNV-1a of
/// [`surface_cache_identity`]. Entries also store the identity itself, so a
/// key collision is detected on read.
pub fn surface_cache_key(model: &SurfaceModel, src: &[u8]) -> u64 {
    surface_cache_key_of(&surface_cache_identity(model, src))
}

fn surface_cache_key_of(identity: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    identity.iter().fold(FNV_OFFSET, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(FNV_PRIME)
    })
}

/// The Vulkan format a translated shader may read a GFX10 format as.
pub fn vk_format(info: &FormatInfo) -> Option<vk::Format> {
    use NumFormat::*;
    use vk::Format as F;
    Some(match (info.comps, info.bits, info.num) {
        (1, 8, Unorm) => F::R8_UNORM,
        (1, 8, Snorm) => F::R8_SNORM,
        (2, 8, Unorm) => F::R8G8_UNORM,
        (2, 8, Snorm) => F::R8G8_SNORM,
        (4, 8, Unorm) => F::R8G8B8A8_UNORM,
        (4, 8, Snorm) => F::R8G8B8A8_SNORM,
        (1, 16, Unorm) => F::R16_UNORM,
        (1, 16, Snorm) => F::R16_SNORM,
        (1, 16, Float) => F::R16_SFLOAT,
        (2, 16, Unorm) => F::R16G16_UNORM,
        (2, 16, Snorm) => F::R16G16_SNORM,
        (2, 16, Float) => F::R16G16_SFLOAT,
        (4, 16, Unorm) => F::R16G16B16A16_UNORM,
        (4, 16, Snorm) => F::R16G16B16A16_SNORM,
        (4, 16, Float) => F::R16G16B16A16_SFLOAT,
        (1, 32, Float) => F::R32_SFLOAT,
        (2, 32, Float) => F::R32G32_SFLOAT,
        (4, 32, Float) => F::R32G32B32A32_SFLOAT,
        _ => return None,
    })
}

fn swizzle(s: Select) -> vk::ComponentSwizzle {
    match s {
        Select::Zero => vk::ComponentSwizzle::ZERO,
        Select::One => vk::ComponentSwizzle::ONE,
        Select::X => vk::ComponentSwizzle::R,
        Select::Y => vk::ComponentSwizzle::G,
        Select::Z => vk::ComponentSwizzle::B,
        Select::W => vk::ComponentSwizzle::A,
    }
}

/// The BCn format of a GFX10 `IMG_FORMAT` code (public RDNA2 ISA
/// enumeration: `BC1_UNORM` = 109 through `BC7_SRGB` = 122).
pub fn bc_format(code: u16) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match code {
        109 => F::BC1_RGBA_UNORM_BLOCK,
        110 => F::BC1_RGBA_SRGB_BLOCK,
        111 => F::BC2_UNORM_BLOCK,
        112 => F::BC2_SRGB_BLOCK,
        113 => F::BC3_UNORM_BLOCK,
        114 => F::BC3_SRGB_BLOCK,
        115 => F::BC4_UNORM_BLOCK,
        116 => F::BC4_SNORM_BLOCK,
        117 => F::BC5_UNORM_BLOCK,
        118 => F::BC5_SNORM_BLOCK,
        119 => F::BC6H_UFLOAT_BLOCK,
        120 => F::BC6H_SFLOAT_BLOCK,
        121 => F::BC7_UNORM_BLOCK,
        122 => F::BC7_SRGB_BLOCK,
        _ => return None,
    })
}

/// Vulkan format lookup for T# format codes: BCn block formats, packed 10/11-bit
/// and 16-bit formats, and the whole-bit float formats of [`vk_format`].
pub fn vk_format_extended(dfmt: u16) -> Option<vk::Format> {
    use strata_shader::format::{PackedFormat, gfx10_packed_format};
    // Xbox console depth/stencil formats 189/190/191:
    // 189 = D16_UNORM_S8_UINT -> D24_UNORM_S8_UINT
    // 190 = R16_UNORM_X8_TYPELESS -> R16_UNORM
    // 191 = X16_TYPELESS_G8_UINT -> R8_UINT
    match dfmt {
        189 => return Some(vk::Format::D24_UNORM_S8_UINT),
        190 => return Some(vk::Format::R16_UNORM),
        191 => return Some(vk::Format::R8_UINT),
        _ => {}
    }
    if let Some(bc) = bc_format(dfmt) {
        return Some(bc);
    }
    if let Some(packed) = gfx10_packed_format(dfmt) {
        return Some(match packed {
            PackedFormat::F10_11_11 | PackedFormat::F11_11_10 => {
                vk::Format::B10G11R11_UFLOAT_PACK32
            }
            PackedFormat::Unorm2_10_10_10 => vk::Format::A2B10G10R10_UNORM_PACK32,
            PackedFormat::Snorm2_10_10_10 => vk::Format::A2B10G10R10_SNORM_PACK32,
            PackedFormat::Uint2_10_10_10 => vk::Format::A2B10G10R10_UINT_PACK32,
            PackedFormat::Sint2_10_10_10 => vk::Format::A2B10G10R10_SINT_PACK32,
            PackedFormat::Unorm10_10_10_2 => vk::Format::A2R10G10B10_UNORM_PACK32,
            PackedFormat::Snorm10_10_10_2 => vk::Format::A2R10G10B10_SNORM_PACK32,
            PackedFormat::Uint10_10_10_2 => vk::Format::A2R10G10B10_UINT_PACK32,
            PackedFormat::Sint10_10_10_2 => vk::Format::A2R10G10B10_SINT_PACK32,
            PackedFormat::F5_9_9_9 => vk::Format::E5B9G9R9_UFLOAT_PACK32,
            PackedFormat::Unorm5_6_5 => vk::Format::R5G6B5_UNORM_PACK16,
            PackedFormat::Unorm1_5_5_5 => vk::Format::A1R5G5B5_UNORM_PACK16,
            PackedFormat::Unorm4_4_4_4 => vk::Format::R4G4B4A4_UNORM_PACK16,
        });
    }
    gfx10_format(dfmt).and_then(|info| vk_format(&info))
}

/// Returns `true` if `fmt` is a 4×4 BCn block-compressed format.
pub fn is_block_compressed(fmt: vk::Format) -> bool {
    (vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()..=vk::Format::BC7_SRGB_BLOCK.as_raw())
        .contains(&fmt.as_raw())
}

/// Byte size of a single 4×4 BCn block (8 for BC1/BC4, 16 for BC2/BC3/BC5/BC6H/BC7).
pub fn bcn_block_bytes(fmt: vk::Format) -> usize {
    match fmt {
        vk::Format::BC1_RGB_UNORM_BLOCK
        | vk::Format::BC1_RGB_SRGB_BLOCK
        | vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK => 8,
        _ => 16,
    }
}

/// Returns `true` if `fmt` is a depth or depth/stencil attachment format.
pub fn is_depth_stencil(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::D16_UNORM
            | vk::Format::D32_SFLOAT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

/// How texels sit in title memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tiling {
    /// Rows of `pitch` bytes.
    Linear { pitch: usize },
    /// Strata's 8×8 Morton micro-tiles (`4KB_S`, `4KB_D`, `64KB_S`, `64KB_D`).
    Morton,
    /// GFX10 bank-XOR 64KB swizzle modes (`64KB_S_X` = 25, `64KB_D_X` = 26, `64KB_R_X` = 27).
    MortonXor { mode: u8 },
}

/// The tiling and byte footprint of level 0 of `d`.
pub fn source_layout(d: &ImageDescriptor, bpp: usize) -> Result<(Tiling, usize), TextureError> {
    let (w, h) = (d.width as usize, d.height as usize);
    match d.sw_mode {
        0 => {
            let pitch = (w * bpp).next_multiple_of(256);
            Ok((Tiling::Linear { pitch }, pitch * h))
        }
        5 | 6 | 9 | 10 => Ok((Tiling::Morton, w.div_ceil(8) * h.div_ceil(8) * 64 * bpp)),
        m @ 25..=27 => Ok((
            Tiling::MortonXor { mode: m },
            w.div_ceil(8) * h.div_ceil(8) * 64 * bpp,
        )),
        m => Err(TextureError::SwizzleMode(m)),
    }
}

/// Dimensions `(width, height)` of mip level `mip` (clamped to `>= 1`).
pub const fn mip_level_dimensions(width: u32, height: u32, mip: u32) -> (u32, u32) {
    let shift = if mip >= 31 { 31 } else { mip };
    let w = width >> shift;
    let h = height >> shift;
    (if w == 0 { 1 } else { w }, if h == 0 { 1 } else { h })
}

/// Total byte footprint across `mip_levels` levels for a 2D texture.
pub fn mip_chain_footprint(
    width: u32,
    height: u32,
    mip_levels: u32,
    bpp: usize,
    sw_mode: u8,
) -> Result<usize, TextureError> {
    let levels = mip_levels.max(1);
    let mut total = 0usize;
    for m in 0..levels {
        let (mw, mh) = mip_level_dimensions(width, height, m);
        let level_bytes = match sw_mode {
            0 => (mw as usize * bpp).next_multiple_of(256) * mh as usize,
            5 | 6 | 9 | 10 | 25 | 26 | 27 => {
                (mw as usize).div_ceil(8) * (mh as usize).div_ceil(8) * 64 * bpp
            }
            other => return Err(TextureError::SwizzleMode(other)),
        };
        total += level_bytes;
    }
    Ok(total)
}

fn morton_offset(x: usize, y: usize, width: usize, bpp: usize) -> usize {
    let tiles_per_row = width.div_ceil(8);
    let (lx, ly) = (x & 7, y & 7);
    let morton = (lx & 1)
        | ((ly & 1) << 1)
        | ((lx & 2) << 1)
        | ((ly & 2) << 2)
        | ((lx & 4) << 2)
        | ((ly & 4) << 3);
    ((((y >> 3) * tiles_per_row + (x >> 3)) << 6) | morton) * bpp
}

fn morton_xor_offset(x: usize, y: usize, width: usize, bpp: usize, mode: u8) -> usize {
    let tiles_per_row = width.div_ceil(8);
    let (tx, ty) = (x >> 3, y >> 3);
    let (lx, ly) = (x & 7, y & 7);
    let bank_xor = match mode {
        26 => (ty & 3) ^ ((tx & 3) << 1),
        27 => (ty & 7) ^ (tx & 3),
        _ => ty & 3, // 64KB_S_X (25)
    };
    let lx_sw = lx ^ (bank_xor & 7);
    let morton = (lx_sw & 1)
        | ((ly & 1) << 1)
        | ((lx_sw & 2) << 1)
        | ((ly & 2) << 2)
        | ((lx_sw & 4) << 2)
        | ((ly & 4) << 3);
    (((ty * tiles_per_row + tx) << 6) | morton) * bpp
}

/// Title-memory bytes -> tightly packed rows.
pub fn detile(d: &ImageDescriptor, bpp: usize, tiling: Tiling, src: &[u8]) -> Vec<u8> {
    let (w, h) = (d.width as usize, d.height as usize);
    let mut out = vec![0u8; w * h * bpp];
    for y in 0..h {
        match tiling {
            Tiling::Linear { pitch } => {
                out[y * w * bpp..(y + 1) * w * bpp]
                    .copy_from_slice(&src[y * pitch..y * pitch + w * bpp]);
            }
            Tiling::Morton => {
                for x in 0..w {
                    let s = morton_offset(x, y, w, bpp);
                    let o = (y * w + x) * bpp;
                    out[o..o + bpp].copy_from_slice(&src[s..s + bpp]);
                }
            }
            Tiling::MortonXor { mode } => {
                for x in 0..w {
                    let s = morton_xor_offset(x, y, w, bpp, mode);
                    let o = (y * w + x) * bpp;
                    out[o..o + bpp].copy_from_slice(&src[s..s + bpp]);
                }
            }
        }
    }
    out
}

/// Tightly packed rows -> title-memory bytes (`dst` holds the footprint).
pub fn retile(d: &ImageDescriptor, bpp: usize, tiling: Tiling, tight: &[u8], dst: &mut [u8]) {
    let (w, h) = (d.width as usize, d.height as usize);
    for y in 0..h {
        match tiling {
            Tiling::Linear { pitch } => {
                dst[y * pitch..y * pitch + w * bpp]
                    .copy_from_slice(&tight[y * w * bpp..(y + 1) * w * bpp]);
            }
            Tiling::Morton => {
                for x in 0..w {
                    let s = (y * w + x) * bpp;
                    let o = morton_offset(x, y, w, bpp);
                    dst[o..o + bpp].copy_from_slice(&tight[s..s + bpp]);
                }
            }
            Tiling::MortonXor { mode } => {
                for x in 0..w {
                    let s = (y * w + x) * bpp;
                    let o = morton_xor_offset(x, y, w, bpp, mode);
                    dst[o..o + bpp].copy_from_slice(&tight[s..s + bpp]);
                }
            }
        }
    }
}

/// Detile an entire multi-mip 2D chain from title memory into tightly packed
/// per-mip buffers (`out[m]` has `mw * mh * bpp` bytes).
pub fn detile_mip_chain(
    width: u32,
    height: u32,
    mip_levels: u32,
    bpp: usize,
    sw_mode: u8,
    src: &[u8],
) -> Result<Vec<Vec<u8>>, TextureError> {
    let levels = mip_levels.max(1);
    let mut out = Vec::with_capacity(levels as usize);
    let mut cursor = 0usize;
    for m in 0..levels {
        let (mw, mh) = mip_level_dimensions(width, height, m);
        let mut desc = ImageDescriptor::decode([0; 8]);
        desc.width = mw;
        desc.height = mh;
        desc.sw_mode = sw_mode;
        let (tiling, foot) = source_layout(&desc, bpp)?;
        let slice = src.get(cursor..cursor + foot).ok_or(TextureError::Read {
            addr: cursor as u64,
            len: foot,
        })?;
        out.push(detile(&desc, bpp, tiling, slice));
        cursor += foot;
    }
    Ok(out)
}

/// Retile tightly packed per-mip buffers back into a contiguous title-memory
/// mip chain buffer.
pub fn retile_mip_chain(
    width: u32,
    height: u32,
    bpp: usize,
    sw_mode: u8,
    mips: &[Vec<u8>],
) -> Result<Vec<u8>, TextureError> {
    let total = mip_chain_footprint(width, height, mips.len() as u32, bpp, sw_mode)?;
    let mut dst = vec![0u8; total];
    let mut cursor = 0usize;
    for (m, tight) in mips.iter().enumerate() {
        let (mw, mh) = mip_level_dimensions(width, height, m as u32);
        let mut desc = ImageDescriptor::decode([0; 8]);
        desc.width = mw;
        desc.height = mh;
        desc.sw_mode = sw_mode;
        let (tiling, foot) = source_layout(&desc, bpp)?;
        retile(&desc, bpp, tiling, tight, &mut dst[cursor..cursor + foot]);
        cursor += foot;
    }
    Ok(dst)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn aes_digest_4lane(bytes: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    let mut s0 = _mm_set_epi64x(
        0x243f_6a88_85a3_08d3u64 as i64,
        0x1319_8a2e_0370_7344u64 as i64,
    );
    let mut s1 = _mm_set_epi64x(
        0xa409_3822_299f_31d0u64 as i64,
        0x082e_fa98_ec4e_6c89u64 as i64,
    );
    let mut s2 = _mm_set_epi64x(
        0x4528_21e6_38d0_1377u64 as i64,
        0xbe54_66cf_34e9_0c6cu64 as i64,
    );
    let mut s3 = _mm_set_epi64x(
        0xc0ac_29b7_c97c_50ddu64 as i64,
        0x3f84_d5b5_b547_0917u64 as i64,
    );

    let mut chunks = bytes.chunks_exact(64);
    for c in chunks.by_ref() {
        let p = c.as_ptr().cast::<__m128i>();
        s0 = _mm_aesenc_si128(s0, _mm_loadu_si128(p));
        s1 = _mm_aesenc_si128(s1, _mm_loadu_si128(p.add(1)));
        s2 = _mm_aesenc_si128(s2, _mm_loadu_si128(p.add(2)));
        s3 = _mm_aesenc_si128(s3, _mm_loadu_si128(p.add(3)));
    }
    let mix01 = _mm_aesenc_si128(s0, s1);
    let mix23 = _mm_aesenc_si128(s2, s3);
    let mut acc = _mm_aesenc_si128(mix01, mix23);
    acc = _mm_aesenc_si128(acc, _mm_set1_epi64x(bytes.len() as i64));
    let mut h =
        (_mm_cvtsi128_si64(acc) as u64) ^ (_mm_cvtsi128_si64(_mm_srli_si128::<8>(acc)) as u64);
    for &b in chunks.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn fnv(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 64 && std::is_x86_feature_detected!("aes") {
            // SAFETY: runtime feature check confirmed AES-NI is available.
            return unsafe { aes_digest_4lane(bytes) };
        }
    }
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Bytes per dirty-detection chunk (`chunk_dirty_hash.slang`).
pub const CHUNK_BYTES: usize = 64;

/// CPU mirror of `chunk_dirty_hash.slang`'s per-chunk hash (`common.slang`
/// `mix32` over the chunk's 16 little-endian dwords, seeded by its index).
pub fn chunk_hash(index: u32, chunk: &[u8]) -> u32 {
    chunk.chunks_exact(4).fold(0x811C_9DC5 ^ index, |h, d| {
        let v = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
        let h = h ^ v.wrapping_mul(0x85EB_CA6B);
        h.rotate_left(13).wrapping_mul(5).wrapping_add(0xE654_6B64)
    })
}

/// `(dword offset, value)` writes for every dirty chunk (`flags[i] != 0`)
/// of `src`, for `scatter_upload.slang`.
pub fn dirty_chunk_writes(src: &[u8], flags: &[u32]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for (i, chunk) in src.chunks_exact(CHUNK_BYTES).enumerate() {
        if flags.get(i).is_some_and(|&f| f != 0) {
            let base = (i * CHUNK_BYTES / 4) as u32;
            out.extend(chunk.chunks_exact(4).enumerate().map(|(j, d)| {
                (
                    base + j as u32,
                    u32::from_le_bytes([d[0], d[1], d[2], d[3]]),
                )
            }));
        }
    }
    out
}

/// A folded content hash of the per-chunk hashes (stands in for [`fnv`] on
/// GPU-hashed textures).
fn fold_chunk_hashes(hashes: &[u32]) -> u64 {
    hashes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &c| {
        (h ^ u64::from(c)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Title-memory bytes prepared off-thread by the prefetch worker
/// ([`TextureCache::enable_prefetch`]).
struct Prepared {
    base_address: u64,
    src: Vec<u8>,
    hash: u64,
}

/// Reads title memory from any thread (prefetch worker).
pub type SharedReadFn = std::sync::Arc<dyn Fn(u64, usize) -> Option<Vec<u8>> + Send + Sync>;
/// Writes bytes to title memory (for write-backs the cache makes itself).
pub type SharedWriteBackReadFn =
    std::sync::Arc<dyn Fn(&ComputeRunner, u64, usize) -> Option<Vec<u8>> + Send + Sync>;
pub type SharedWriteFn = std::sync::Arc<dyn Fn(&ComputeRunner, u64, &[u8]) -> bool + Send + Sync>;

/// An image a draw or shader wrote whose bytes title memory does not hold
/// yet ([`TextureCache::write_back_later`]).
#[derive(Clone, Copy)]
struct LateWriteBack {
    key: TextureKey,
    words: [u32; 8],
    depth: Option<vk::Format>,
    base: u64,
    len: u64,
}

impl LateWriteBack {
    fn overlaps(&self, base: u64, len: u64) -> bool {
        len != 0
            && self.len != 0
            && self.base < base.saturating_add(len)
            && base < self.base.saturating_add(self.len)
    }
}

#[derive(Default)]
struct PrefetchState {
    ready: HashMap<TextureKey, Prepared>,
    reading: Option<(u64, u64)>,
}

impl PrefetchState {
    fn invalidate(&mut self, overlaps: impl Fn(u64, u64) -> bool) {
        if self.reading.is_some_and(|(base, len)| overlaps(base, len)) {
            self.reading = None;
        }
        self.ready
            .retain(|_, p| !overlaps(p.base_address, p.src.len() as u64));
    }
}

/// Ahead-of-bind reader: a [`crate::async_submit::HeapTextureWorker`]
/// draining a [`crate::async_submit::TextureAheadQueue`] reads and hashes
/// title memory for textures the title is about to bind.
struct Prefetcher {
    worker: crate::async_submit::HeapTextureWorker,
    state: std::sync::Arc<std::sync::Mutex<PrefetchState>>,
    queued: std::collections::HashSet<TextureKey>,
}

/// The parker's slot id and descriptor hash for a texture key.
fn park_id(k: &TextureKey) -> (u32, u64) {
    let words: Vec<u32> = k.0.iter().copied().chain([k.1 as u32, k.2]).collect();
    let h = fold_chunk_hashes(&words);
    (h as u32 ^ (h >> 32) as u32, h)
}

/// At most this many prepared textures wait for their bind.
const PREFETCH_CAP: usize = 64;

/// A texture's device-local title-memory copy ([`Entry::raw_mirror`]).
struct RawMirror(crate::runner::BdaBuffer);

// SAFETY: a device-local buffer only the runner touches (its mapped pointer
// is unused), like `PendingUpload`'s staging buffer.
unsafe impl Send for RawMirror {}

struct Entry {
    image: GpuImage,
    hash: u64,
    /// Per-chunk hashes (`chunk_dirty_hash.slang`) for textures at least
    /// `gpu_hash_min` bytes; empty until the first re-bind seeds them.
    chunk_hashes: Vec<u32>,
    /// Device-local copy of the title-memory bytes for textures that
    /// changed after their first upload: dirty chunks are scattered into it
    /// and it is detiled on the GPU (`None`: not dynamic or not GPU-detilable).
    raw_mirror: Option<RawMirror>,
    /// Re-uploads after the first.
    reuploads: u32,
    base_address: u64,
    footprint: usize,
    /// A logged write overlapped the texture since it was last verified.
    dirty: bool,
    /// Eviction slot (`0`: never evicted — storage images and depth
    /// targets hold GPU-written contents).
    slot: u32,
    /// The first upload still running on the transfer queue: the texture
    /// binds a placeholder until it finishes ("show after").
    pending: Option<crate::images::PendingUpload>,
}

/// Finishes `e`'s transfer-queue upload, if any (blocking if still running).
fn settle(runner: &ComputeRunner, e: &mut Entry) -> Result<(), GpuError> {
    if let Some(p) = e.pending.take() {
        runner.finish_upload(p)?;
    }
    Ok(())
}

/// Reads `len` bytes of title memory at an address (`None` if unreadable).
pub type ReadFn<'a> = &'a dyn Fn(u64, usize) -> Option<Vec<u8>>;
/// Writes bytes to title memory at an address (`false` if unwritable).
pub type WriteFn<'a> = &'a dyn Fn(u64, &[u8]) -> bool;

/// How a T# lays out in title memory, under Strata's texture model (the
/// one `strata-hle::xg` reports to titles): levels from 0 one after another,
/// each level its slices (array layers, cube faces, 3D slices) one after
/// another, each slice a 2D surface in the descriptor's swizzle mode with
/// 4×4 blocks as elements for BCn formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceModel {
    pub desc: ImageDescriptor,
    pub format: vk::Format,
    /// Bytes per element (texel, or 4×4 block for BCn).
    pub bpe: usize,
    /// 4 for BCn formats, else 1.
    pub block: u32,
    pub shape: ImageShape,
    /// Levels the image holds: `base_level..=last_level` of the resource.
    pub first_level: u32,
    pub levels: u32,
}

impl SurfaceModel {
    /// Slices of resource level `m`.
    fn slices(&self, m: u32) -> u32 {
        match self.shape {
            ImageShape::D3 { depth } => (depth >> m).max(1),
            s => s.layers(),
        }
    }

    /// The tiling and byte footprint of one slice of resource level `m`.
    fn slice_layout(&self, m: u32) -> Result<(ImageDescriptor, Tiling, usize), TextureError> {
        let (w, h) = level_extent(self.desc.width, self.desc.height, m);
        let mut d = self.desc;
        d.width = w.div_ceil(self.block);
        d.height = h.div_ceil(self.block);
        let (t, f) = source_layout(&d, self.bpe)?;
        Ok((d, t, f))
    }

    /// Byte offset of resource level `m` from the base address.
    fn level_offset(&self, m: u32) -> Result<usize, TextureError> {
        let mut off = 0;
        for l in 0..m {
            off += self.slice_layout(l)?.2 * self.slices(l) as usize;
        }
        Ok(off)
    }

    /// Bytes from the base address to the end of the last level held.
    pub fn footprint(&self) -> Result<usize, TextureError> {
        self.level_offset(self.first_level + self.levels)
    }

    /// Title-memory bytes (from the base address, `footprint()` long) →
    /// tightly packed levels in [`ComputeRunner::upload_image_levels`] order.
    fn detile_all(&self, src: &[u8]) -> Result<Vec<u8>, TextureError> {
        let mut out = Vec::new();
        for m in self.first_level..self.first_level + self.levels {
            let (d, tiling, foot) = self.slice_layout(m)?;
            let mut at = self.level_offset(m)?;
            for _ in 0..self.slices(m) {
                let slice = src.get(at..at + foot).ok_or(TextureError::Read {
                    addr: self.desc.base_address + at as u64,
                    len: foot,
                })?;
                out.extend_from_slice(&detile(&d, self.bpe, tiling, slice));
                at += foot;
            }
        }
        Ok(out)
    }

    /// [`Self::detile_all`]: title-memory bytes to tightly packed levels.
    pub fn detile_levels(&self, src: &[u8]) -> Result<Vec<u8>, TextureError> {
        self.detile_all(src)
    }

    /// The `detile.slang` jobs for every level and slice, and the packed
    /// size, when the GPU detiler reproduces [`Self::detile_all`] exactly:
    /// every swizzle mode this model covers (256-byte-pitch linear, 8×8
    /// Morton and the bank-XOR variants; parity is tested in
    /// `gpu_decode::tests`) with 1, 2, 4, 8 or 16-byte elements.
    pub fn gpu_detile_jobs(&self) -> Option<(Vec<crate::images::GpuDetileJob>, usize)> {
        if !matches!(self.bpe, 1 | 2 | 4 | 8 | 16)
            || crate::images::packed_stencil_offset(self.format).is_some()
        {
            return None;
        }
        let mut jobs = Vec::new();
        let mut cursor = 0usize;
        for m in self.first_level..self.first_level + self.levels {
            let (d, _tiling, foot) = self.slice_layout(m).ok()?;
            let mode = crate::gpu_decode::Gfx10SwizzleMode::from_sw_mode(d.sw_mode)?;
            // detile.slang indexes elements with 32-bit coordinates.
            d.width.checked_mul(d.height)?;
            let mut at = self.level_offset(m).ok()?;
            for _ in 0..self.slices(m) {
                jobs.push(crate::images::GpuDetileJob {
                    src_offset: at as u64,
                    dst_offset: cursor as u64,
                    width: d.width,
                    height: d.height,
                    bpp: self.bpe as u32,
                    mode: mode.to_shader_mode(),
                });
                cursor += (d.width * d.height) as usize * self.bpe;
                at += foot;
            }
        }
        Some((jobs, cursor))
    }

    /// The inverse of [`Self::detile_all`], into `dst` (keeps bytes the
    /// model does not cover, such as linear row padding).
    fn retile_all(&self, tight: &[u8], dst: &mut [u8]) -> Result<(), TextureError> {
        let mut cursor = 0usize;
        for m in self.first_level..self.first_level + self.levels {
            let (d, tiling, foot) = self.slice_layout(m)?;
            let tight_slice = (d.width * d.height) as usize * self.bpe;
            let mut at = self.level_offset(m)?;
            for _ in 0..self.slices(m) {
                let src = tight
                    .get(cursor..cursor + tight_slice)
                    .ok_or(TextureError::Write(self.desc.base_address))?;
                let out = dst
                    .get_mut(at..at + foot)
                    .ok_or(TextureError::Write(self.desc.base_address + at as u64))?;
                retile(&d, self.bpe, tiling, src, out);
                cursor += tight_slice;
                at += foot;
            }
        }
        Ok(())
    }
}

/// `'ST'` in the top half of T# dword 5: a descriptor Strata built itself
/// (D3D12 views), whose low half holds these flags and dword 6 a Vulkan
/// depth format. Console T#s keep metadata there; only the host reads it.
pub const TRAILER_MAGIC: u32 = 0x5354_0000;
/// Bytes are B, G, R, A (the GFX10 format is `8_8_8_8` with swapped selects).
pub const TRAILER_BGRA: u32 = 1;
/// sRGB-encoded.
pub const TRAILER_SRGB: u32 = 2;
/// A depth format (dword 6: its `VkFormat`).
pub const TRAILER_DEPTH: u32 = 4;

/// Strata's trailer flags, when `w` carries them.
pub fn trailer_flags(w: &[u32; 8]) -> Option<u32> {
    (w[5] & 0xffff_0000 == TRAILER_MAGIC).then_some(w[5] & 0xffff)
}

/// Vulkan images and samplers for the descriptors titles use, with integrated
/// dirty-range tracking, persistent [`crate::texstore::TextureStore`] caching,
/// [`crate::memory_stack::BindlessFeedbackEvictor`] VRAM eviction, and
/// [`crate::memory_stack::MemoryTelemetry`] latency histograms.
type TextureKey = ([u32; 5], i32, u32);

pub struct TextureCache {
    /// By the T#'s first five dwords (address, format, size, tiling, selects,
    /// levels, depth) and, for depth targets, the depth format.
    textures: HashMap<TextureKey, Entry>,
    samplers: HashMap<([u32; 4], Option<u8>), vk::Sampler>,
    key_by_slot: HashMap<u32, TextureKey>,
    next_slot: u32,
    /// Write-backs put off until something reads the bytes outside the image.
    late_write_backs: Vec<LateWriteBack>,
    /// Title-memory access for those write-backs; `None`: none is put off.
    late_write_io: Option<(SharedWriteBackReadFn, SharedWriteFn)>,
    /// Title-memory writes since the last bind ([`crate::dirty_log`]).
    dirty: Option<std::sync::Arc<crate::dirty_log::DirtyQueue>>,
    epoch: std::time::Instant,
    clock_sec: u64,
    /// Detile on the GPU (`detile.slang`) for Morton surfaces of at least
    /// this many bytes (`usize::MAX`: never).
    gpu_detile_min: usize,
    store: Option<crate::texstore::TextureStore>,
    evictor: crate::memory_stack::BindlessFeedbackEvictor,
    frame_counter: u64,
    pub telemetry: crate::memory_stack::MemoryTelemetry,
    pub uploads: u64,
    pub clean_skips: u64,
    pub store_hits: u64,
    pub evicted_images: u64,
    pub gpu_detiles: u64,
    /// First uploads started on the transfer queue.
    pub async_uploads: u64,
    /// First uploads detiled on the GPU without waiting (main queue).
    pub gpu_async_detiles: u64,
    /// Re-binds whose change check ran on the GPU (`chunk_dirty_hash.slang`).
    pub gpu_chunk_hashes: u64,
    /// Dirty 64-byte chunks those checks found.
    pub dirty_chunks: u64,
    /// Re-uploads that scattered only dirty chunks into a VRAM mirror.
    pub mirror_patches: u64,
    /// Binds served from prefetched title-memory bytes.
    pub prefetch_hits: u64,
    /// Textures at least this large check for changes on the GPU
    /// (`usize::MAX`: never).
    gpu_hash_min: usize,
    prefetch: Option<Prefetcher>,
    /// Evicted textures: not read ahead again until a draw binds them.
    parker: crate::mapped_cache::BindlessSlotParker,
    /// Binds that showed a placeholder while an upload ran.
    pub placeholder_binds: u64,
    /// Sampled textures at least this large upload asynchronously
    /// (`usize::MAX`: never).
    async_min: usize,
    staging_limit: u64,
    pending_bytes: u64,
    pending_order: std::collections::BTreeSet<(std::time::Instant, TextureKey)>,
    configured_budget: u64,
    pressure: bool,
    streaming: StreamingStats,
    /// Wired memory-defense guards (`mem_defense.rs`).
    pub wddm_guard: crate::mem_defense::WddmPressureGuard,
    pub vram_evictor: crate::mem_defense::SubmissionAwareVramEvictor,
    pub wave_promoter: crate::mem_defense::WaveResidencyPromoter,
    pub bar_copy_planner: crate::mem_defense::DirectBarCopyPlanner,
    pub hardened_slots: crate::mem_defense::HardenedSlotTable,
    pub hole_reuse_pool: crate::mem_defense::VramHoleReusePool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StreamingStats {
    pub heap_usage: u64,
    pub heap_budget: u64,
    pub commit_available: u64,
    pub resident_bytes: u64,
    pub oldest_upload_ms: u64,
}

/// Default sampled-texture VRAM budget: `STRATA_TEXTURE_BUDGET_MB`, else
/// 4 GiB (fits 8–16 GB cards next to render targets and buffers), with the
/// 512 MiB `mem_defense::effective_texture_budget` headroom reserve applied.
fn texture_budget_bytes() -> u64 {
    let raw = crate::envx::var("STRATA_TEXTURE_BUDGET_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb >= 64)
        .map_or(4 << 30, |mb| mb << 20);
    crate::mem_defense::effective_texture_budget(raw)
}

/// `STRATA_GPU_DETILE=0` keeps detiling on the CPU.
fn gpu_detile_min_bytes() -> usize {
    match crate::envx::var("STRATA_GPU_DETILE")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("0" | "off" | "false") => usize::MAX,
        _ => 256 << 10,
    }
}

/// `STRATA_GPU_HASH=0` keeps change detection on the CPU.
fn gpu_hash_min_bytes() -> usize {
    match crate::envx::var("STRATA_GPU_HASH")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("0" | "off" | "false") => usize::MAX,
        _ => 8 << 20,
    }
}

impl Default for TextureCache {
    fn default() -> Self {
        let budget = texture_budget_bytes();
        Self {
            textures: HashMap::new(),
            samplers: HashMap::new(),
            key_by_slot: HashMap::new(),
            next_slot: 1,
            late_write_backs: Vec::new(),
            late_write_io: None,
            dirty: None,
            epoch: std::time::Instant::now(),
            clock_sec: 0,
            gpu_detile_min: gpu_detile_min_bytes(),
            store: None,
            // Two-watermark bindless slot_evict: 60s grace, 60% high -> 50% low watermark.
            evictor: {
                crate::memory_stack::BindlessFeedbackEvictor::new(
                    60,
                    budget * 60 / 100,
                    budget * 50 / 100,
                )
            },
            frame_counter: 0,
            telemetry: crate::memory_stack::MemoryTelemetry::default(),
            uploads: 0,
            clean_skips: 0,
            store_hits: 0,
            evicted_images: 0,
            gpu_detiles: 0,
            async_uploads: 0,
            gpu_async_detiles: 0,
            gpu_chunk_hashes: 0,
            dirty_chunks: 0,
            mirror_patches: 0,
            prefetch_hits: 0,
            gpu_hash_min: gpu_hash_min_bytes(),
            prefetch: None,
            parker: Default::default(),
            placeholder_binds: 0,
            async_min: 1 << 20,
            staging_limit: 64 << 20,
            pending_bytes: 0,
            pending_order: Default::default(),
            configured_budget: budget,
            pressure: false,
            streaming: StreamingStats::default(),
            wddm_guard: crate::mem_defense::WddmPressureGuard::default(),
            vram_evictor: crate::mem_defense::SubmissionAwareVramEvictor::new(),
            wave_promoter: crate::mem_defense::WaveResidencyPromoter::new(),
            bar_copy_planner: crate::mem_defense::DirectBarCopyPlanner::default(),
            hardened_slots: crate::mem_defense::HardenedSlotTable::new(65_536),
            hole_reuse_pool: crate::mem_defense::VramHoleReusePool::new(
                16 * crate::mem_defense::MIB,
            ),
        }
    }
}

impl TextureCache {
    /// Evaluates WDDM local + shared memory pressure via [`crate::mem_defense::WddmPressureGuard`]
    /// and updates the cache's pressure flag.
    pub fn evaluate_wddm_pressure(
        &mut self,
        snap: crate::mem_defense::WddmMemorySnapshot,
    ) -> crate::mem_defense::MemoryPressureLevel {
        let lvl = self.wddm_guard.evaluate(snap);
        self.pressure = lvl != crate::mem_defense::MemoryPressureLevel::Normal;
        lvl
    }

    /// Runtime texture-slot coherence verifier: validates that every slot in
    /// `key_by_slot` maps to a live texture entry with a matching slot ID and
    /// that no two texture keys alias the same slot.
    pub fn verify_slot_coherence(&self) -> Result<usize, Vec<String>> {
        let mut errors = Vec::new();
        let mut seen_slots = std::collections::HashSet::new();
        for (&slot, key) in &self.key_by_slot {
            match self.textures.get(key) {
                None => errors.push(format!("dangling key_by_slot entry for slot {slot}")),
                Some(entry) if entry.slot != slot => errors.push(format!(
                    "slot mismatch for slot {slot}: entry claims slot {}",
                    entry.slot
                )),
                Some(_) => {
                    seen_slots.insert(slot);
                }
            }
        }
        for entry in self.textures.values() {
            if entry.slot != 0 && !seen_slots.contains(&entry.slot) {
                errors.push(format!(
                    "live texture entry has slot {} missing from key_by_slot",
                    entry.slot
                ));
            }
        }
        if errors.is_empty() {
            Ok(seen_slots.len())
        } else {
            Err(errors)
        }
    }
}

#[cfg(test)]
mod mem_defense_wiring_tests {
    use super::*;

    #[test]
    fn texture_cache_wires_mem_defense_and_coherence_verifier() {
        let mut cache = TextureCache::default();
        assert_eq!(cache.verify_slot_coherence(), Ok(0));
        let lvl = cache.evaluate_wddm_pressure(crate::mem_defense::WddmMemorySnapshot {
            local_usage_bytes: 95,
            local_budget_bytes: 100,
            shared_usage_bytes: 10,
            shared_budget_bytes: 100,
        });
        assert_eq!(lvl, crate::mem_defense::MemoryPressureLevel::Critical);
        assert!(cache.pressure);
    }
}

fn key(words: &[u32; 8], depth: Option<vk::Format>) -> TextureKey {
    let view = ImageDescriptor::decode(*words).encode();
    let flags =
        trailer_flags(words).unwrap_or_default() & (TRAILER_BGRA | TRAILER_SRGB | TRAILER_DEPTH);
    (
        view[..5].try_into().expect("five view dwords"),
        depth.map_or(0, |format| format.as_raw()),
        flags,
    )
}

/// The Vulkan format a T#'s format code reads as, its element size and
/// block size (`None`: Strata does not read it).
pub fn rgba8_order(format: vk::Format, bgra: bool, srgb: bool) -> vk::Format {
    match (format, bgra, srgb) {
        (vk::Format::R8G8B8A8_UNORM, true, true) => vk::Format::B8G8R8A8_SRGB,
        (vk::Format::R8G8B8A8_UNORM, true, false) => vk::Format::B8G8R8A8_UNORM,
        (vk::Format::R8G8B8A8_UNORM, false, true) => vk::Format::R8G8B8A8_SRGB,
        _ => format,
    }
}

fn rgb9e5_to_rgba16(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for bytes in src.chunks_exact(4) {
        let word = u32::from_le_bytes(bytes.try_into().unwrap());
        let exponent = word >> 27;
        for shift in [0, 9, 18] {
            let mantissa = (word >> shift) & 0x1ff;
            let leading = (31 - (mantissa | 1).leading_zeros()) + exponent;
            let half = if mantissa == 0 {
                0
            } else if leading < 10 {
                mantissa << exponent
            } else {
                ((leading - 9) << 10) | ((mantissa << (10 - mantissa.ilog2())) & 0x3ff)
            };
            out.extend_from_slice(&(half as u16).to_le_bytes());
        }
        out.extend_from_slice(&0x3c00u16.to_le_bytes());
    }
    out
}

fn rgba16_to_rgb9e5(src: &[u8]) -> Vec<u8> {
    fn component(bits: u16) -> f32 {
        let exponent = u32::from(bits >> 10) & 31;
        let mantissa = u32::from(bits & 0x3ff);
        if bits & 0x8000 != 0 || (exponent == 31 && mantissa != 0) {
            return 0.0;
        }
        match exponent {
            0 => mantissa as f32 * f32::from_bits(103 << 23),
            31 => 65_408.0,
            _ => f32::from_bits(((exponent + 112) << 23) | (mantissa << 13)).min(65_408.0),
        }
    }
    let mut out = Vec::with_capacity(src.len() / 2);
    for texel in src.chunks_exact(8) {
        let rgb = [0, 2, 4].map(|at| component(u16::from_le_bytes([texel[at], texel[at + 1]])));
        let largest = rgb[0].max(rgb[1]).max(rgb[2]);
        let mut exponent = (largest.to_bits() >> 23).saturating_sub(111);
        let mut scale = f32::from_bits((151 - exponent) << 23);
        if (largest * scale + 0.5) as u32 == 512 {
            exponent += 1;
            scale *= 0.5;
        }
        let [r, g, b] = rgb.map(|v| (v * scale + 0.5) as u32);
        out.extend_from_slice(&(r | (g << 9) | (b << 18) | (exponent << 27)).to_le_bytes());
    }
    out
}

pub fn texel_format(code: u16) -> Result<(vk::Format, usize, u32), TextureError> {
    if let Some(f) = bc_format(code) {
        return Ok((f, bcn_block_bytes(f), 4));
    }
    // Packed 32-bit formats with a Vulkan equivalent (component order:
    // GFX10 names the high bits first; DXGI/Vulkan agree on the bit layout).
    use strata_shader::format::{PackedFormat, gfx10_packed_format};
    match gfx10_packed_format(code) {
        Some(PackedFormat::F10_11_11 | PackedFormat::F11_11_10) => {
            return Ok((vk::Format::B10G11R11_UFLOAT_PACK32, 4, 1));
        }
        Some(PackedFormat::Unorm2_10_10_10) => {
            return Ok((vk::Format::A2B10G10R10_UNORM_PACK32, 4, 1));
        }
        Some(PackedFormat::Snorm2_10_10_10) => {
            return Ok((vk::Format::A2B10G10R10_SNORM_PACK32, 4, 1));
        }
        Some(PackedFormat::Unorm10_10_10_2) => {
            return Ok((vk::Format::A2R10G10B10_UNORM_PACK32, 4, 1));
        }
        Some(PackedFormat::Snorm10_10_10_2) => {
            return Ok((vk::Format::A2R10G10B10_SNORM_PACK32, 4, 1));
        }
        Some(PackedFormat::F5_9_9_9) => {
            return Ok((vk::Format::E5B9G9R9_UFLOAT_PACK32, 4, 1));
        }
        Some(PackedFormat::Unorm5_6_5) => {
            return Ok((vk::Format::R5G6B5_UNORM_PACK16, 2, 1));
        }
        Some(PackedFormat::Unorm1_5_5_5) => {
            return Ok((vk::Format::A1R5G5B5_UNORM_PACK16, 2, 1));
        }
        Some(PackedFormat::Unorm4_4_4_4) => {
            return Ok((vk::Format::R4G4B4A4_UNORM_PACK16, 2, 1));
        }
        Some(_) => return Err(TextureError::IntegerFormat(code)),
        None => {}
    }
    let info = gfx10_format(code).ok_or(TextureError::Format(code))?;
    if !info.num.is_float() {
        return Err(TextureError::IntegerFormat(code));
    }
    let fmt = vk_format(&info).ok_or(TextureError::Format(code))?;
    Ok((fmt, info.bytes_per_element() as usize, 1))
}

/// The image shape a T# describes (`Cube`: `depth` counts cubes).
pub fn shape_of(d: &ImageDescriptor) -> Result<ImageShape, TextureError> {
    Ok(match d.kind {
        ImageKind::Tex1D | ImageKind::Tex2D | ImageKind::Tex2DMsaa => ImageShape::D2 { layers: 1 },
        ImageKind::Tex1DArray | ImageKind::Tex2DArray | ImageKind::Tex2DMsaaArray => {
            ImageShape::D2 { layers: d.depth }
        }
        ImageKind::Tex3D => ImageShape::D3 { depth: d.depth },
        ImageKind::Cube => ImageShape::Cube { cubes: d.depth },
        k @ ImageKind::Other(_) => return Err(TextureError::Kind(k)),
    })
}

impl TextureCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Trust the title-memory write log ([`crate::dirty_log`]): a cached
    /// texture in write-watched memory that no logged write touched is bound
    /// without re-reading and re-hashing its footprint. Textures outside
    /// watched memory are always verified.
    pub fn set_dirty_tracking(&mut self, enabled: bool) {
        match (enabled, &self.dirty) {
            (true, None) => self.dirty = Some(crate::dirty_log::subscribe()),
            (false, Some(_)) => self.dirty = None,
            _ => return,
        }
        for e in self.textures.values_mut() {
            e.dirty = true;
        }
        if let Some(pf) = &self.prefetch {
            pf.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .invalidate(|_, _| true);
        }
    }

    /// Upload new sampled textures of at least `min_bytes` on the transfer
    /// queue (`usize::MAX` disables; needs a device transfer queue).
    pub fn set_async_upload_min(&mut self, min_bytes: usize) {
        self.async_min = min_bytes;
    }

    /// Detile Morton surfaces of at least `min_bytes` on the GPU
    /// (`usize::MAX` disables).
    pub fn set_gpu_detile_min(&mut self, min_bytes: usize) {
        self.gpu_detile_min = min_bytes;
    }

    /// Check textures of at least `min_bytes` for changes on the GPU
    /// (`usize::MAX` disables).
    pub fn set_gpu_hash_min(&mut self, min_bytes: usize) {
        self.gpu_hash_min = min_bytes;
    }

    /// Start the ahead-of-bind worker: [`Self::prefetch`] queues a T# whose
    /// title-memory bytes `read` fetches and hashes off the calling thread.
    /// Prepared bytes are used only with dirty tracking on, for write-watched
    /// memory (a logged write discards them).
    pub fn enable_prefetch(&mut self, read: SharedReadFn) {
        let state = std::sync::Arc::new(std::sync::Mutex::new(PrefetchState::default()));
        let sink = std::sync::Arc::clone(&state);
        let queue = std::sync::Arc::new(crate::async_submit::TextureAheadQueue::new());
        let worker = crate::async_submit::HeapTextureWorker::spawn(queue, move |ticket| {
            let Ok(model) = Self::model(&ticket.words, None) else {
                return;
            };
            let Ok(footprint) = model.footprint() else {
                return;
            };
            let base = model.desc.base_address;
            sink.lock().unwrap_or_else(|e| e.into_inner()).reading = Some((base, footprint as u64));
            let prepared = read(base, footprint).map(|src| Prepared {
                base_address: base,
                hash: fnv(&src),
                src,
            });
            let mut state = sink.lock().unwrap_or_else(|e| e.into_inner());
            if state.reading.take().is_some()
                && let Some(p) = prepared
                && state.ready.len() < PREFETCH_CAP
            {
                state.ready.insert(key(&ticket.words, None), p);
            }
        });
        self.prefetch = Some(Prefetcher {
            worker,
            state,
            queued: Default::default(),
        });
    }

    /// Queue a sampled T# for ahead-of-bind reading (see
    /// [`Self::enable_prefetch`]); a no-op for cached, clean textures.
    pub fn prefetch(&mut self, words: [u32; 8]) {
        let k = key(&words, None);
        let Some(pf) = &mut self.prefetch else {
            return;
        };
        let (slot, h) = park_id(&k);
        if self.textures.get(&k).is_some_and(|e| !e.dirty)
            || self.parker.should_skip_upload(slot, h)
            || !pf.queued.insert(k)
        {
            return;
        }
        let Ok(model) = Self::model(&words, None) else {
            pf.queued.remove(&k);
            return;
        };
        pf.worker.enqueue(crate::async_submit::TextureUploadTicket {
            descriptor_hash: fold_chunk_hashes(&words),
            src_addr: model.desc.base_address,
            width: model.desc.width,
            height: model.desc.height,
            mip_levels: model.levels,
            ready_fence: self.frame_counter,
            words,
        });
    }

    /// Whether [`Self::enable_prefetch`] ran.
    pub fn prefetch_enabled(&self) -> bool {
        self.prefetch.is_some()
    }

    /// Textures the parker kept from being read ahead after eviction.
    pub fn parked_prefetch_skips(&self) -> u64 {
        self.parker.skipped_reuploads
    }

    /// `ID3D12Device::Evict`: drops sampled images over `[addr, addr + len)`
    /// (re-read from title memory when next bound). Storage images, depth
    /// targets and uploads in flight keep their GPU contents. Returns the
    /// images freed.
    pub fn evict_range(&mut self, runner: &ComputeRunner, addr: u64, len: u64) -> usize {
        self.forget_write_backs_over(addr, len);
        let end = addr.saturating_add(len);
        let keys: Vec<TextureKey> = self
            .textures
            .iter()
            .filter(|(_, e)| {
                e.slot != 0
                    && e.pending.is_none()
                    && e.base_address < end
                    && addr < e.base_address.saturating_add(e.footprint as u64)
            })
            .map(|(k, _)| *k)
            .collect();
        for k in &keys {
            if let Some(e) = self.textures.remove(k) {
                let (slot, h) = park_id(k);
                self.parker.park(slot, h);
                self.destroy_entry(runner, e);
                self.evicted_images += 1;
            }
        }
        keys.len()
    }

    /// Prefetched bytes for `k`, if still valid for a bind now.
    fn take_prepared(&mut self, k: TextureKey, base: u64, footprint: usize) -> Option<Prepared> {
        let pf = self.prefetch.as_mut()?;
        pf.queued.remove(&k);
        let p = pf
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ready
            .remove(&k)?;
        (self.dirty.is_some()
            && p.base_address == base
            && p.src.len() == footprint
            && crate::dirty_log::is_watched(base, footprint as u64))
        .then_some(p)
    }

    /// Applies logged writes to the cached entries.
    fn apply_dirty_log(&mut self) {
        if let Some(q) = &self.dirty {
            let d = q.drain();
            if d.everything {
                for e in self.textures.values_mut() {
                    e.dirty = true;
                }
                if let Some(pf) = &self.prefetch {
                    pf.state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .invalidate(|_, _| true);
                }
            }
            self.mark_dirty_runs(&d.ranges);
        }
        // Also drain the 64-way sharded dirty journal directly using O(log N) run-index.
        let runs = crate::dirty_log::drain_sharded();
        self.mark_dirty_runs(&runs);
    }

    /// Attach a persistent on-disk [`crate::texstore::TextureStore`] for detiled
    /// texture caching across runs.
    pub fn attach_store(&mut self, store: crate::texstore::TextureStore) {
        self.store = Some(store);
    }

    /// Configure bindless feedback VRAM eviction thresholds.
    pub fn configure_eviction(
        &mut self,
        idle_window_s: u64,
        high_water_bytes: u64,
        low_water_bytes: u64,
    ) {
        self.configured_budget = high_water_bytes;
        self.evictor = crate::memory_stack::BindlessFeedbackEvictor::new(
            idle_window_s,
            high_water_bytes,
            low_water_bytes,
        );
    }

    /// Advance the logical texture-streaming clock (in seconds).
    pub fn set_clock_sec(&mut self, now_sec: u64) {
        self.clock_sec = now_sec;
    }

    /// Mark any cached textures overlapping any sorted, coalesced `(addr, len)`
    /// run in `sorted_runs` as dirty using O(log N) binary-search run-index lookup.
    pub fn mark_dirty_runs(&mut self, sorted_runs: &[(u64, u64)]) {
        if sorted_runs.is_empty() {
            return;
        }
        for entry in self.textures.values_mut() {
            if crate::dirty_log::run_index_overlaps_sorted(
                sorted_runs,
                entry.base_address,
                entry.footprint as u64,
            ) {
                entry.dirty = true;
            }
        }
        if let Some(pf) = &self.prefetch {
            pf.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .invalidate(|base, len| {
                    crate::dirty_log::run_index_overlaps_sorted(sorted_runs, base, len)
                });
        }
    }

    /// Mark any cached textures overlapping `[addr, addr + len)` as dirty so
    /// their next bind re-reads and uploads updated mip bytes.
    pub fn mark_dirty_range(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        for entry in self.textures.values_mut() {
            let e_end = entry.base_address.saturating_add(entry.footprint as u64);
            if entry.base_address < end && addr < e_end {
                entry.dirty = true;
            }
        }
        if let Some(pf) = &self.prefetch {
            pf.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .invalidate(|base, len| base < end && addr < base.saturating_add(len));
        }
    }

    /// Evict idle GPU textures above the VRAM high-water mark, destroying their
    /// Vulkan `VkImage`s to reclaim VRAM immediately. Binds do this on their
    /// own whenever an upload takes the cache over budget.
    pub fn evict_idle(&mut self, runner: &ComputeRunner, now_sec: u64) -> usize {
        self.clock_sec = now_sec;
        let owed = &self.late_write_backs;
        let slots = self.evictor.sweep_at_most(now_sec, 8, |slot| {
            self.key_by_slot.get(&slot).is_some_and(|key| {
                // An image title memory is still owed stays until it is paid.
                !owed.iter().any(|w| w.key == *key)
                    && self
                        .textures
                        .get(key)
                        .is_some_and(|entry| entry.pending.is_none())
            })
        });
        let mut count = 0usize;
        for slot in slots {
            self.evictor.forget(slot);
            if let Some(k) = self.key_by_slot.remove(&slot)
                && let Some(entry) = self.textures.remove(&k)
            {
                let (park_slot, h) = park_id(&k);
                self.parker.park(park_slot, h);
                self.telemetry.vram_textures_bytes = self
                    .telemetry
                    .vram_textures_bytes
                    .saturating_sub(entry.footprint as u64);
                let mut entry = entry;
                let _ = settle(runner, &mut entry);
                if let Some(m) = entry.raw_mirror.take() {
                    runner.free_bda_buffer(m.0);
                }
                runner.destroy_image(entry.image);
                self.evicted_images += 1;
                count += 1;
            }
        }
        count
    }

    /// Reclaims completed staging and idle textures between frames.
    pub fn maintain_streaming(&mut self, runner: &ComputeRunner) {
        const GIB: u64 = 1 << 30;
        let snap = runner.memory_budget_snapshot();
        let tier = runner.poll_pressure();
        let (usage, budget, commit) = if let Some(s) = snap {
            (
                s.device_local_used,
                s.device_local_budget,
                s.os_commit_avail,
            )
        } else {
            let (u, b) = runner.texture_heap_budget().unwrap_or_default();
            (u, b, crate::residency::available_commit_bytes())
        };
        let heap_recovery = budget / 10 * 8;
        if snap.is_some() {
            self.pressure = tier != crate::residency::PressureTier::Normal;
        } else {
            let heap_pressure = budget / 10 * 9;
            if self.pressure {
                self.pressure = (budget > 0 && usage >= heap_recovery)
                    || commit.is_some_and(|bytes| bytes < 5 * GIB);
            } else {
                self.pressure = (budget > 0 && usage >= heap_pressure)
                    || commit.is_some_and(|bytes| bytes < 3 * GIB);
            }
        }
        self.staging_limit = match tier {
            crate::residency::PressureTier::Critical => {
                let _ = runner.trim_transient_rings(self.staging_limit, self.frame_counter);
                8 << 20
            }
            crate::residency::PressureTier::Mild => 16 << 20,
            crate::residency::PressureTier::Normal if self.pressure => 16 << 20,
            crate::residency::PressureTier::Normal => 64 << 20,
        };
        self.streaming = StreamingStats {
            heap_usage: usage,
            heap_budget: budget,
            commit_available: commit.unwrap_or_default(),
            resident_bytes: self.telemetry.vram_textures_bytes,
            oldest_upload_ms: self
                .pending_order
                .first()
                .map_or(0, |(start, _)| start.elapsed().as_millis() as u64),
        };
        // Transfers use one FIFO queue. An unfinished oldest transfer also
        // means that newer uploads have yet to signal.
        for _ in 0..8 {
            let Some(&(_, key)) = self.pending_order.first() else {
                break;
            };
            let upload = self.textures[&key].pending.as_ref().unwrap();
            if matches!(runner.upload_ready(upload), Ok(false)) {
                break;
            }
            if let Err(error) = self.settle_entry(runner, key) {
                crate::perf::binding_errors(1);
                eprintln!("texture upload: {error}");
            }
        }
        let resident = self.evictor.resident_bytes();
        let floor = crate::residency::DynamicRtReserve::world_texture_floor(budget);
        let goal = if self.pressure {
            let reclaim = usage.saturating_sub(heap_recovery);
            let target = self
                .configured_budget
                .min(resident.saturating_sub(reclaim.max(resident / 8)));
            target.max(floor.min(self.configured_budget))
        } else if crate::residency::levels_on_demand_enabled() {
            self.configured_budget.max(floor)
        } else {
            self.configured_budget
        };
        self.frame_counter += 1;
        if let Some(target_staging) =
            runner.trim_transient_rings(self.pending_bytes, self.frame_counter)
        {
            self.staging_limit = self.staging_limit.min(target_staging.max(16 << 20));
        }
        self.evictor.set_watermarks(goal, goal / 4 * 3);
        self.evict_idle(runner, self.epoch.elapsed().as_secs());
    }

    pub fn streaming_stats(&self) -> StreamingStats {
        self.streaming
    }

    /// The memory model of a T#, with `format` overriding its format (depth
    /// targets).
    pub fn model(
        words: &[u32; 8],
        depth: Option<vk::Format>,
    ) -> Result<SurfaceModel, TextureError> {
        let d = ImageDescriptor::decode(*words);
        let (format, bpe, block) = match depth {
            Some(f) => (f, crate::images::element_bytes(f), 1),
            None => texel_format(d.format)?,
        };
        // Host-built T#s say how the bytes are really stored (BGRA order,
        // sRGB encoding) in Strata's trailer.
        let flags = trailer_flags(words).unwrap_or_default();
        let format = rgba8_order(format, flags & TRAILER_BGRA != 0, flags & TRAILER_SRGB != 0);
        let first_level = u32::from(d.base_level);
        let levels = u32::from(d.last_level).saturating_sub(first_level) + 1;
        Ok(SurfaceModel {
            desc: d,
            format,
            bpe,
            block,
            shape: shape_of(&d)?,
            first_level,
            levels,
        })
    }

    #[cfg(test)]
    fn check(words: &[u32; 8]) -> Result<SurfaceModel, TextureError> {
        Self::model(words, None)
    }

    /// Resolve a color attachment at full fidelity, including its first upload.
    pub fn color_target(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        read: ReadFn<'_>,
    ) -> Result<&GpuImage, TextureError> {
        self.entry(runner, words, false, None, read)
    }

    /// The image for a T# (`depth`: as a depth/stencil target of that
    /// format), created or refreshed from title memory. `storage`: a
    /// shader writes it (the image gets `STORAGE` usage).
    fn entry(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        storage: bool,
        depth: Option<vk::Format>,
        read: ReadFn<'_>,
    ) -> Result<&GpuImage, TextureError> {
        self.entry_with(runner, words, storage, depth, read, false)
    }

    /// [`Self::entry`]; `allow_async`: a new sampled texture may start a
    /// transfer-queue upload (the caller shows a placeholder meanwhile).
    fn entry_with(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        storage: bool,
        depth: Option<vk::Format>,
        read: ReadFn<'_>,
        allow_async: bool,
    ) -> Result<&GpuImage, TextureError> {
        let k = key(&words, depth);
        if !self.late_write_backs.is_empty() {
            // Title memory this read covers may be owed an image's bytes.
            // The image under this same T# is current itself, unless it is
            // made again (needed as storage now).
            let model = Self::model(&words, depth)?;
            let keep = self
                .textures
                .get(&k)
                .is_some_and(|e| e.image.storage || !storage)
                .then_some(k);
            self.flush_write_backs_over(
                runner,
                model.desc.base_address,
                model.footprint()? as u64,
                keep,
            )?;
        }
        self.clock_sec = self.epoch.elapsed().as_secs();
        self.apply_dirty_log();
        // Whoever reaches the image now needs the upload done.
        self.settle_entry(runner, k)?;

        // Fast path: a cached entry in write-watched memory that no logged
        // write touched is unchanged: skip reading and hashing title memory.
        if self.dirty.is_some()
            && let Some(e) = self.textures.get(&k)
            && crate::dirty_log::is_watched(e.base_address, e.footprint as u64)
            && !e.dirty
            && (e.image.storage || !storage)
        {
            self.clean_skips += 1;
            self.evictor.on_gpu_read(e.slot, self.clock_sec);
            return Ok(&self.textures[&k].image);
        }

        let model = Self::model(&words, depth)?;
        let d = model.desc;
        let footprint = model.footprint()?;
        let reuse = match self.textures.get(&k) {
            Some(e) => e.image.storage || !storage,
            None => false,
        };
        let prepared = if depth.is_none() {
            self.take_prepared(k, d.base_address, footprint)
        } else {
            None
        };
        let src = match &prepared {
            Some(p) => {
                self.prefetch_hits += 1;
                p.src.clone()
            }
            None => read(d.base_address, footprint).ok_or(TextureError::Read {
                addr: d.base_address,
                len: footprint,
            })?,
        };
        // Large re-binds check for changes per chunk on the GPU instead.
        let gpu_check = reuse
            && footprint >= self.gpu_hash_min
            && footprint.is_multiple_of(CHUNK_BYTES)
            && prepared.is_none();
        let hash = match &prepared {
            Some(p) => p.hash,
            None if gpu_check => 0,
            None => fnv(&src),
        };

        if !reuse && let Some(old) = self.textures.remove(&k) {
            // Needed as storage now: made again with STORAGE usage below.
            self.destroy_entry(runner, old);
        }
        if reuse {
            let mut e = self.textures.remove(&k).expect("present");
            let result = self.refresh(runner, &mut e, &model, &src, hash, gpu_check);
            if let Err(error) = result {
                self.destroy_entry(runner, e);
                return Err(error);
            }
            e.dirty = false;
            let slot = e.slot;
            self.textures.insert(k, e);
            self.evictor.on_gpu_read(slot, self.clock_sec);
            return Ok(&self.textures[&k].image);
        }

        let need = match (depth, storage) {
            (Some(_), _) => vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
            (None, true) => {
                vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE
            }
            (None, false) => vk::FormatFeatureFlags::SAMPLED_IMAGE,
        };
        let mut host_format = model.format;
        if model.format == vk::Format::E5B9G9R9_UFLOAT_PACK32
            && !runner.format_supports(
                model.format,
                need | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            )
        {
            // RGB9E5 values are exactly representable in RGBA16F, including
            // the smallest nonzero shared-exponent values.
            host_format = vk::Format::R16G16B16A16_SFLOAT;
        }
        if !runner.format_supports(host_format, need) {
            return Err(TextureError::Unsupported {
                format: model.format,
                what: match (depth, storage) {
                    (Some(_), _) => "render depth to",
                    (None, true) => "store to",
                    (None, false) => "sample",
                },
            });
        }
        let components = if depth.is_some() {
            vk::ComponentMapping::default()
        } else {
            vk::ComponentMapping {
                r: swizzle(d.select[0]),
                g: swizzle(d.select[1]),
                b: swizzle(d.select[2]),
                a: swizzle(d.select[3]),
            }
        };
        let (w, h) = level_extent(d.width, d.height, model.first_level);
        let shape = match model.shape {
            ImageShape::D3 { depth } => ImageShape::D3 {
                depth: (depth >> model.first_level).max(1),
            },
            s => s,
        };
        let image = runner.create_image(&ImageSpec {
            format: host_format,
            width: w,
            height: h,
            shape,
            mips: model.levels,
            storage,
            components,
        })?;
        let mut pending = None;
        let async_ok = host_format == model.format
            && allow_async
            && !storage
            && depth.is_none()
            && src.len() >= self.async_min
            && self.pending_bytes.saturating_add(footprint as u64) <= self.staging_limit;
        // Large modelled surfaces: detile on the GPU without waiting.
        if async_ok
            && self.store.is_none()
            && src.len() >= self.gpu_detile_min
            && let Some((jobs, tight_len)) = model.gpu_detile_jobs()
            && let Ok(p) =
                runner.upload_image_detiled_gpu_async(&image, &src, &jobs, tight_len, model.block)
        {
            self.gpu_async_detiles += 1;
            self.gpu_detiles += 1;
            self.uploads += 1;
            self.pending_bytes += p.bytes;
            self.pending_order.insert((p.started, k));
            pending = Some(p);
        }
        if pending.is_none() && async_ok && runner.has_transfer_queue() {
            match self
                .detile_or_store(&model, &src)
                .map(|tight| runner.upload_image_levels_async(&image, &tight, model.block))
            {
                Ok(Ok(Some(p))) => {
                    self.async_uploads += 1;
                    self.uploads += 1;
                    self.pending_bytes += p.bytes;
                    self.pending_order.insert((p.started, k));
                    pending = Some(p);
                }
                Ok(Ok(None)) | Ok(Err(_)) => {}
                Err(e) => {
                    runner.destroy_image(image);
                    return Err(e);
                }
            }
        }
        if pending.is_none()
            && let Err(e) = self.fill(runner, &image, &model, &src)
        {
            runner.destroy_image(image);
            return Err(e);
        }
        // Sampled textures can be evicted and re-read from title memory;
        // storage images and depth targets hold GPU-written contents.
        let slot = if storage || depth.is_some() {
            0
        } else {
            // Residency bookkeeping uses the full texture entry identity.
            // Descriptor slots belong to command recording and can be reused
            // independently of the texture's upload and eviction lifetime.
            let slot = self.next_slot;
            self.next_slot = self.next_slot.wrapping_add(1).max(1);
            self.key_by_slot.insert(slot, k);
            self.evictor
                .on_write(slot, hash, footprint as u64, self.clock_sec);
            slot
        };
        self.telemetry.vram_textures_bytes += footprint as u64;
        // A draw bound it: read-ahead may resume after a later eviction.
        self.parker.apply_gpu_feedback(&[park_id(&k).0]);
        self.textures.insert(
            k,
            Entry {
                image,
                hash: if hash == 0 { fnv(&src) } else { hash },
                chunk_hashes: Vec::new(),
                raw_mirror: None,
                reuploads: 0,
                base_address: d.base_address,
                footprint,
                dirty: false,
                slot,
                pending,
            },
        );
        Ok(&self.textures[&k].image)
    }

    /// Brings a cached entry up to date with `src` (re-bind). With
    /// `gpu_check`, the change test runs per 64-byte chunk on the GPU and a
    /// dynamic texture's dirty chunks are scattered into its VRAM mirror and
    /// detiled there; otherwise the whole-footprint hash decides.
    fn refresh(
        &mut self,
        runner: &ComputeRunner,
        e: &mut Entry,
        model: &SurfaceModel,
        src: &[u8],
        hash: u64,
        gpu_check: bool,
    ) -> Result<(), TextureError> {
        let chunks = src.len() / CHUNK_BYTES;
        let flags = if gpu_check && e.chunk_hashes.len() == chunks {
            match runner.chunk_dirty_hash_gpu(src, &mut e.chunk_hashes) {
                Ok(f) => Some(f),
                Err(_) => {
                    e.chunk_hashes.clear();
                    None
                }
            }
        } else {
            None
        };
        let (changed, new_hash) = match &flags {
            Some(f) => {
                self.gpu_chunk_hashes += 1;
                let dirty = f.iter().filter(|&&v| v != 0).count();
                self.dirty_chunks += dirty as u64;
                (dirty != 0, fold_chunk_hashes(&e.chunk_hashes))
            }
            None => {
                let h = if hash == 0 { fnv(src) } else { hash };
                if gpu_check {
                    // Seed the chunk hashes for the next re-bind.
                    e.chunk_hashes = src
                        .chunks_exact(CHUNK_BYTES)
                        .enumerate()
                        .map(|(i, c)| chunk_hash(i as u32, c))
                        .collect();
                }
                (h != e.hash, h)
            }
        };
        if !changed {
            return Ok(());
        }
        e.reuploads = e.reuploads.saturating_add(1);
        let jobs = (gpu_check && self.store.is_none() && e.image.format == model.format)
            .then(|| model.gpu_detile_jobs())
            .flatten();
        let patched = match (&jobs, &e.raw_mirror, &flags) {
            // Dirty chunks only: scatter into the VRAM mirror, detile there.
            (Some((jobs, tight_len)), Some(mirror), Some(f)) => {
                let writes = dirty_chunk_writes(src, f);
                (writes.len() * 4 <= src.len() / 2
                    && runner
                        .patch_mirror_and_detile(
                            &e.image,
                            &mirror.0,
                            &writes,
                            jobs,
                            *tight_len,
                            model.block,
                        )
                        .is_ok())
                .then_some(())
            }
            _ => None,
        };
        if patched.is_some() {
            self.mirror_patches += 1;
            self.uploads += 1;
        } else {
            if let Some(m) = e.raw_mirror.take() {
                runner.free_bda_buffer(m.0);
            }
            match &jobs {
                // A texture that changed after its first upload: keep its
                // bytes in VRAM so later changes move only dirty chunks.
                Some((jobs, tight_len)) if e.reuploads >= 1 => {
                    let mirror = runner.alloc_vram_bda_buffer(src.len() as u64, src)?;
                    let done = runner.patch_mirror_and_detile(
                        &e.image,
                        &mirror,
                        &[],
                        jobs,
                        *tight_len,
                        model.block,
                    );
                    match done {
                        Ok(()) => {
                            e.raw_mirror = Some(RawMirror(mirror));
                            self.gpu_detiles += 1;
                            self.uploads += 1;
                        }
                        Err(_) => {
                            runner.free_bda_buffer(mirror);
                            self.fill(runner, &e.image, model, src)?;
                        }
                    }
                }
                _ => self.fill(runner, &e.image, model, src)?,
            }
        }
        e.hash = new_hash;
        Ok(())
    }

    /// Uploads `src` (title-memory bytes) into `image`: from the texture
    /// store when it has the detiled levels, detiled on the GPU for large
    /// Morton surfaces, else detiled on the CPU (and stored).
    fn fill(
        &mut self,
        runner: &ComputeRunner,
        image: &GpuImage,
        model: &SurfaceModel,
        src: &[u8],
    ) -> Result<(), TextureError> {
        let t0 = std::time::Instant::now();
        if image.format == model.format
            && self.store.is_none()
            && src.len() >= self.gpu_detile_min
            && let Some((jobs, tight_len)) = model.gpu_detile_jobs()
        {
            if runner
                .upload_image_detiled_gpu(image, src, &jobs, tight_len, model.block)
                .is_ok()
            {
                self.gpu_detiles += 1;
                self.uploads += 1;
                self.telemetry
                    .upload_latency
                    .record_us(t0.elapsed().as_micros() as u64);
                return Ok(());
            }
            // Fall back to the CPU path below.
        }
        let mut tight = self.detile_or_store(model, src)?;
        if image.format != model.format {
            tight = rgb9e5_to_rgba16(&tight);
        }
        self.telemetry
            .detile_latency
            .record_us(t0.elapsed().as_micros() as u64);
        let up_t0 = std::time::Instant::now();
        runner.upload_image_levels(image, &tight, model.block)?;
        self.telemetry
            .upload_latency
            .record_us(up_t0.elapsed().as_micros() as u64);
        self.uploads += 1;
        Ok(())
    }

    fn detile_or_store(
        &mut self,
        model: &SurfaceModel,
        src: &[u8],
    ) -> Result<Vec<u8>, TextureError> {
        let identity = self
            .store
            .as_ref()
            .map(|_| surface_cache_identity(model, src));
        let store_key = identity.as_deref().map(surface_cache_key_of);
        if let (Some(store), Some(sk), Some(id)) = (self.store.as_mut(), store_key, &identity)
            && let Some(cached) = store.get_identified(sk, id, surface_tight_bytes(model))
        {
            self.store_hits += 1;
            return Ok(cached);
        }
        let tight = model.detile_all(src)?;
        if let (Some(store), Some(sk), Some(id)) = (self.store.as_ref(), store_key, &identity) {
            let _ = store.put_identified(sk, id, &tight);
        }
        Ok(tight)
    }

    /// The 2D image view for a T#, created or refreshed from title memory.
    /// `storage`: the shader writes it (the image gets `STORAGE` usage).
    pub fn texture(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        storage: bool,
        read: ReadFn<'_>,
    ) -> Result<vk::ImageView, TextureError> {
        self.texture_dim(runner, words, storage, ImageDim::D2, read)
    }

    /// The view of class `dim` for a T# (an instruction's class may differ
    /// from the T#'s own kind: a 2D read of an array reads layer 0).
    pub fn texture_dim(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        storage: bool,
        dim: ImageDim,
        read: ReadFn<'_>,
    ) -> Result<vk::ImageView, TextureError> {
        let k = key(&words, None);
        // An upload still on the transfer queue: show the placeholder.
        if !storage
            && let Some(e) = self.textures.get(&k)
            && let Some(p) = &e.pending
            && matches!(runner.upload_ready(p), Ok(false))
            && let Some(v) = runner
                .placeholder_image(e.image.shape)
                .and_then(|i| i.view_for(dim))
        {
            self.placeholder_binds += 1;
            return Ok(v);
        }
        self.entry_with(runner, words, storage, None, read, !storage)?;
        let e = &self.textures[&k];
        if e.pending.is_some() {
            match runner
                .placeholder_image(e.image.shape)
                .and_then(|i| i.view_for(dim))
            {
                Some(v) => {
                    self.placeholder_binds += 1;
                    return Ok(v);
                }
                None => self.settle_entry(runner, k)?,
            }
        }
        let img = &self.textures[&k].image;
        img.view_for(dim).ok_or(TextureError::View {
            shape: img.shape,
            dim,
        })
    }

    /// Finishes every transfer-queue upload still running (before reading
    /// images back or tearing down).
    pub fn settle_uploads(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        let keys: Vec<_> = self
            .textures
            .iter()
            .filter_map(|(key, entry)| entry.pending.is_some().then_some(*key))
            .collect();
        let mut first_error = None;
        for key in keys {
            if let Err(error) = self.settle_entry(runner, key) {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    fn settle_entry(&mut self, runner: &ComputeRunner, k: TextureKey) -> Result<(), GpuError> {
        if let Some(upload) = self.textures.get(&k).and_then(|e| e.pending.as_ref()) {
            self.pending_order.remove(&(upload.started, k));
            self.pending_bytes -= upload.bytes;
        }
        if let Some(entry) = self.textures.get_mut(&k)
            && let Err(error) = settle(runner, entry)
        {
            let entry = self.textures.remove(&k).expect("entry is present");
            self.destroy_entry(runner, entry);
            return Err(error);
        }
        Ok(())
    }

    fn destroy_entry(&mut self, runner: &ComputeRunner, entry: Entry) {
        self.key_by_slot.remove(&entry.slot);
        self.evictor.forget(entry.slot);
        self.telemetry.vram_textures_bytes = self
            .telemetry
            .vram_textures_bytes
            .saturating_sub(entry.footprint as u64);
        if let Some(m) = entry.raw_mirror {
            runner.free_bda_buffer(m.0);
        }
        runner.destroy_image(entry.image);
    }

    /// Uploads still running on the transfer queue.
    pub fn pending_uploads(&self) -> usize {
        self.pending_order.len()
    }

    /// A depth/stencil target of `format` over the memory a T# names.
    pub fn depth_target(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        format: vk::Format,
        read: ReadFn<'_>,
    ) -> Result<&GpuImage, TextureError> {
        self.entry(runner, words, false, Some(format), read)
    }

    /// The image made for a T# (after [`Self::texture`]).
    pub fn image(&self, words: &[u32; 8]) -> Option<&GpuImage> {
        self.textures
            .get(&key(words, None))
            .filter(|e| e.pending.is_none())
            .map(|e| &e.image)
    }

    /// The depth target made for a T# (after [`Self::depth_target`]).
    pub fn depth_image(&self, words: &[u32; 8], format: vk::Format) -> Option<&GpuImage> {
        self.textures
            .get(&key(words, Some(format)))
            .map(|e| &e.image)
    }

    /// Lets [`Self::write_back_later`] put write-backs off, reading and
    /// writing title memory through `read` and `write` when it makes them.
    pub fn defer_write_backs(&mut self, read: SharedWriteBackReadFn, write: SharedWriteFn) {
        self.late_write_io = Some((read, write));
    }

    /// Write-backs still owed to title memory.
    pub fn late_write_back_count(&self) -> usize {
        self.late_write_backs.len()
    }

    /// [`Self::write_back`] (`depth`: of a depth target), put off when
    /// enabled ([`Self::defer_write_backs`]): on a console the image *is*
    /// title memory, so its bytes are owed there, but nothing needs them
    /// while only the GPU reads the image under the same T#. The cache pays
    /// the debt before it reads title memory the image overlaps (another
    /// T# over the same bytes, a depth buffer sampled as a texture), and the
    /// caller pays the rest ([`Self::flush_write_backs`]) before the CPU or
    /// anything else may read it (at the end of a command list, and before
    /// a command that is not a draw or dispatch).
    pub fn write_back_later(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        depth: Option<vk::Format>,
        write: WriteFn<'_>,
        read: ReadFn<'_>,
    ) -> Result<(), TextureError> {
        if self.late_write_io.is_none() {
            return self.write_back_as(runner, words, depth, write, read);
        }
        let k = key(&words, depth);
        if self.late_write_backs.iter().any(|w| w.key == k) {
            return Ok(());
        }
        let model = Self::model(&words, depth)?;
        let len = model.footprint()? as u64;
        self.late_write_backs.push(LateWriteBack {
            key: k,
            words,
            depth,
            base: model.desc.base_address,
            len,
        });
        Ok(())
    }

    /// Makes every write-back put off so far.
    pub fn flush_write_backs(&mut self, runner: &ComputeRunner) -> Result<(), TextureError> {
        let owed = std::mem::take(&mut self.late_write_backs);
        self.pay_write_backs(runner, owed)
    }

    /// Makes deferred image writes visible to a buffer accessing this title-memory range.
    pub fn flush_write_backs_range(
        &mut self,
        runner: &ComputeRunner,
        base: u64,
        len: u64,
    ) -> Result<(), TextureError> {
        self.flush_write_backs_over(runner, base, len, None)
    }

    /// Makes the write-backs put off that overlap `base..base + len`, but
    /// not `keep`'s (an image read under its own T# is current itself).
    fn flush_write_backs_over(
        &mut self,
        runner: &ComputeRunner,
        base: u64,
        len: u64,
        keep: Option<TextureKey>,
    ) -> Result<(), TextureError> {
        let conflicts = |w: &LateWriteBack| w.overlaps(base, len) && Some(w.key) != keep;
        if !self.late_write_backs.iter().any(conflicts) {
            return Ok(());
        }
        let (owed, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.late_write_backs)
            .into_iter()
            .partition(conflicts);
        self.late_write_backs = rest;
        self.pay_write_backs(runner, owed)
    }

    fn pay_write_backs(
        &mut self,
        runner: &ComputeRunner,
        owed: Vec<LateWriteBack>,
    ) -> Result<(), TextureError> {
        if owed.is_empty() {
            return Ok(());
        }
        let Some((read, write)) = self.late_write_io.clone() else {
            return Ok(());
        };
        let read_bytes = |addr, len| read(runner, addr, len);
        let write_bytes = |addr, bytes: &[u8]| write(runner, addr, bytes);
        let mut first_error = None;
        let mut retry = Vec::new();
        for w in owed {
            if let Err(error) =
                self.write_back_as(runner, w.words, w.depth, &write_bytes, &read_bytes)
            {
                first_error.get_or_insert(error);
                retry.push(w);
            }
        }
        if !retry.is_empty() {
            retry.append(&mut self.late_write_backs);
            self.late_write_backs = retry;
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Forgets write-backs owed to `base..base + len` (memory the title
    /// gave up, whose images are evicted).
    fn forget_write_backs_over(&mut self, base: u64, len: u64) {
        self.late_write_backs.retain(|w| !w.overlaps(base, len));
    }

    /// Copies an image a shader or draw wrote back to the title memory its
    /// T# names (every level and slice it holds).
    pub fn write_back(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        write: WriteFn<'_>,
        read: ReadFn<'_>,
    ) -> Result<(), TextureError> {
        self.write_back_as(runner, words, None, write, read)
    }

    /// [`Self::write_back`] for a depth target of `format`.
    pub fn write_back_depth(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        format: vk::Format,
        write: WriteFn<'_>,
        read: ReadFn<'_>,
    ) -> Result<(), TextureError> {
        self.write_back_as(runner, words, Some(format), write, read)
    }

    fn write_back_as(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        depth: Option<vk::Format>,
        write: WriteFn<'_>,
        read: ReadFn<'_>,
    ) -> Result<(), TextureError> {
        let model = Self::model(&words, depth)?;
        let d = model.desc;
        let footprint = model.footprint()?;
        let k = key(&words, depth);
        self.settle_entry(runner, k)?;
        let Some(e) = self.textures.get_mut(&k) else {
            return Ok(());
        };
        let bytes = e
            .image
            .tight_bytes(crate::images::element_bytes(e.image.format), model.block);
        let mut tight = runner.read_image_levels(&e.image, bytes, model.block)?;
        if e.image.format != model.format {
            tight = rgba16_to_rgb9e5(&tight);
            // Keep the cached image consistent with the quantized guest bytes.
            runner.upload_image_levels(&e.image, &rgb9e5_to_rgba16(&tight), model.block)?;
        }
        // Keep the bytes between rows (linear padding) as they were.
        let mut dst = read(d.base_address, footprint).ok_or(TextureError::Read {
            addr: d.base_address,
            len: footprint,
        })?;
        if model.format == vk::Format::D32_SFLOAT_S8_UINT {
            let before = model.detile_levels(&dst)?;
            for (pixel, old) in tight.chunks_exact_mut(8).zip(before.chunks_exact(8)) {
                pixel[5..].copy_from_slice(&old[5..]);
            }
        }
        model.retile_all(&tight, &mut dst)?;
        if !write(d.base_address, &dst) {
            return Err(TextureError::Write(d.base_address));
        }
        e.hash = fnv(&dst); // what title memory now holds: no re-upload needed
        e.chunk_hashes.clear();
        if let Some(m) = e.raw_mirror.take() {
            runner.free_bda_buffer(m.0);
        }
        Ok(())
    }

    /// Fills the image a T# names with a clear value and writes it back to
    /// title memory (`ClearRenderTargetView` / `ClearUnorderedAccessView*`
    /// / `ClearDepthStencilView`).
    #[allow(clippy::too_many_arguments)]
    pub fn clear(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        depth: Option<vk::Format>,
        color: [u32; 4],
        depth_value: f32,
        stencil: u32,
        write: WriteFn<'_>,
        read: ReadFn<'_>,
    ) -> Result<(), TextureError> {
        let img = self.entry(runner, words, false, depth, read)?;
        runner.clear_image(img, color, depth_value, stencil)?;
        self.write_back_as(runner, words, depth, write, read)
    }

    /// The sampler for an S# (`compare`: for a depth-comparison sample).
    pub fn sampler(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 4],
    ) -> Result<vk::Sampler, TextureError> {
        self.sampler_for(runner, words, false)
    }

    /// [`Self::sampler`], as a comparison sampler when `compare`.
    pub fn sampler_for(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 4],
        compare: bool,
    ) -> Result<vk::Sampler, TextureError> {
        let mut desc = SamplerDescriptor::decode(words);
        if compare {
            desc.compare = Some(desc.depth_compare_func);
        }
        let k = (words, desc.compare);
        if let Some(&s) = self.samplers.get(&k) {
            return Ok(s);
        }
        let s = runner.create_sampler(&desc)?;
        self.samplers.insert(k, s);
        Ok(s)
    }

    pub fn destroy(&mut self, runner: &ComputeRunner) {
        self.late_write_backs.clear();
        for (_, mut e) in self.textures.drain() {
            let _ = settle(runner, &mut e);
            if let Some(m) = e.raw_mirror.take() {
                runner.free_bda_buffer(m.0);
            }
            runner.destroy_image(e.image);
        }
        self.prefetch = None;
        for (_, s) in self.samplers.drain() {
            runner.destroy_sampler(s);
        }
        self.pending_bytes = 0;
        self.pending_order.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_write_back_overlap_uses_nonempty_half_open_ranges() {
        let write = LateWriteBack {
            key: key(&[0; 8], None),
            words: [0; 8],
            depth: None,
            base: 100,
            len: 20,
        };
        assert!(write.overlaps(99, 2));
        assert!(write.overlaps(119, 2));
        assert!(!write.overlaps(80, 20));
        assert!(!write.overlaps(120, 1));
        assert!(!write.overlaps(110, 0));
    }

    #[test]
    fn texture_identity_ignores_reserved_bits_but_preserves_view_semantics() {
        let mut a = [0u32; 8];
        a[3] = 9 << 28;
        let mut b = a;
        b[1] |= 1 << 10;
        b[2] |= 1 << 12;
        b[4] |= 1 << 30;
        assert_eq!(key(&a, None), key(&b, None));
        b[0] = 1;
        assert_ne!(key(&a, None), key(&b, None));
        b = a;
        b[5] = TRAILER_MAGIC | TRAILER_SRGB;
        assert_ne!(key(&a, None), key(&b, None));
        assert_ne!(key(&a, Some(vk::Format::D32_SFLOAT)), key(&a, None));
    }

    #[test]
    fn chunk_hash_and_dirty_writes() {
        let mut src = vec![0u8; CHUNK_BYTES * 4];
        let before: Vec<u32> = src
            .chunks_exact(CHUNK_BYTES)
            .enumerate()
            .map(|(i, c)| chunk_hash(i as u32, c))
            .collect();
        // Identical chunks at different indices hash differently.
        assert_ne!(before[0], before[1]);
        src[CHUNK_BYTES * 2 + 5] = 0x7F;
        let after: Vec<u32> = src
            .chunks_exact(CHUNK_BYTES)
            .enumerate()
            .map(|(i, c)| chunk_hash(i as u32, c))
            .collect();
        let flags: Vec<u32> = before
            .iter()
            .zip(&after)
            .map(|(a, b)| u32::from(a != b))
            .collect();
        assert_eq!(flags, [0, 0, 1, 0]);
        let writes = dirty_chunk_writes(&src, &flags);
        assert_eq!(writes.len(), 16);
        assert_eq!(writes[0].0, 32);
        assert_eq!(writes[1], (33, 0x7F00));
    }

    #[test]
    fn gpu_chunk_hash_matches_cpu_mirror() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let src: Vec<u8> = (0..CHUNK_BYTES * 130).map(|i| (i * 7 + 3) as u8).collect();
        let mut prev = vec![0u32; 130];
        let flags = runner.chunk_dirty_hash_gpu(&src, &mut prev).unwrap();
        assert_eq!(flags.len(), 130);
        let cpu: Vec<u32> = src
            .chunks_exact(CHUNK_BYTES)
            .enumerate()
            .map(|(i, c)| chunk_hash(i as u32, c))
            .collect();
        assert_eq!(prev, cpu);
    }

    fn desc(w: u32, h: u32, sw_mode: u8) -> ImageDescriptor {
        ImageDescriptor {
            base_address: 0,
            format: 56,
            width: w,
            height: h,
            depth: 1,
            kind: ImageKind::Tex2D,
            sw_mode,
            select: [Select::X, Select::Y, Select::Z, Select::W],
            base_level: 0,
            last_level: 0,
            base_array: 0,
        }
    }

    #[test]
    fn linear_and_morton_layouts_round_trip() {
        for mode in [0u8, 9, 25, 26, 27] {
            let d = desc(12, 5, mode);
            let (tiling, footprint) = source_layout(&d, 4).unwrap();
            let tight: Vec<u8> = (0..12 * 5 * 4).map(|i| i as u8).collect();
            let mut mem = vec![0xEE; footprint];
            retile(&d, 4, tiling, &tight, &mut mem);
            assert_eq!(detile(&d, 4, tiling, &mem), tight, "mode {mode}");
        }
        // GFX10 BC codes; 36..=55 are the packed 10/11-bit formats, not BCn.
        assert!(is_block_compressed(vk_format_extended(121).unwrap()));
        assert_eq!(bc_format(109), Some(vk::Format::BC1_RGBA_UNORM_BLOCK));
        assert_eq!(
            vk_format_extended(43),
            Some(vk::Format::B10G11R11_UFLOAT_PACK32)
        );
        assert_eq!(
            vk_format_extended(50),
            Some(vk::Format::A2B10G10R10_UNORM_PACK32)
        );
        assert_eq!(vk_format_extended(200), None);
        assert!(is_depth_stencil(vk::Format::D32_SFLOAT));
        assert_eq!(
            source_layout(&desc(8, 8, 0), 4).unwrap(),
            (Tiling::Linear { pitch: 256 }, 2048)
        );
        assert!(matches!(
            source_layout(&desc(8, 8, 24), 4),
            Err(TextureError::SwizzleMode(24))
        ));
    }

    #[test]
    fn gpu_detile_jobs_reproduce_the_cpu_detiler() {
        // Morton 2D array: 2 layers, levels 0..=2, RGBA8.
        let mut d = desc(40, 24, 9);
        d.kind = ImageKind::Tex2DArray;
        d.depth = 2;
        d.last_level = 2;
        let m = TextureCache::model(&d.encode(), None).unwrap();
        let src: Vec<u8> = (0..m.footprint().unwrap())
            .map(|i| (i * 13 + 1) as u8)
            .collect();
        let cpu = m.detile_levels(&src).unwrap();
        let (jobs, tight_len) = m.gpu_detile_jobs().unwrap();
        assert_eq!(jobs.len(), 6);
        assert_eq!(tight_len, cpu.len());
        // What detile.slang computes, per job (its CPU mirror).
        let detile_like_gpu = |m: &SurfaceModel, src: &[u8]| {
            let (jobs, tight_len) = m.gpu_detile_jobs().unwrap();
            let mut gpu = vec![0u8; tight_len];
            for j in &jobs {
                let bpp = j.bpp as usize;
                for y in 0..j.height {
                    for x in 0..j.width {
                        let t = j.src_offset as usize
                            + crate::gpu_decode::shader_tiled_offset(x, y, j.width, j.bpp, j.mode)
                                as usize;
                        let o = j.dst_offset as usize
                            + (y as usize * j.width as usize + x as usize) * bpp;
                        gpu[o..o + bpp].copy_from_slice(&src[t..t + bpp]);
                    }
                }
            }
            gpu
        };
        assert_eq!(detile_like_gpu(&m, &src), cpu);
        // Linear (256-byte pitch) and bank-XOR surfaces, including BCn
        // blocks, take the GPU path with identical output.
        for (sw, format) in [(0u8, 56u16), (25, 56), (26, 109), (27, 121)] {
            let mut d = desc(21, 10, sw);
            d.format = format;
            d.kind = ImageKind::Tex2DArray;
            d.depth = 3;
            d.last_level = 1;
            let m = TextureCache::model(&d.encode(), None).unwrap();
            let src: Vec<u8> = (0..m.footprint().unwrap())
                .map(|i| (i * 7 + 3) as u8)
                .collect();
            assert_eq!(
                detile_like_gpu(&m, &src),
                m.detile_levels(&src).unwrap(),
                "SW {sw}"
            );
        }
        // Modes the CPU model refuses have no GPU jobs either.
        assert!(
            TextureCache::model(&desc(16, 16, 24).encode(), None)
                .is_ok_and(|m| m.gpu_detile_jobs().is_none())
        );
    }

    #[test]
    fn odd_texture_mips_survive_device_upload_and_readback() {
        let runner = match ComputeRunner::new() {
            Ok(runner) => runner,
            Err(error) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping texture layout parity: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        for (mode, kind, depth, format) in [
            (0, ImageKind::Tex2DArray, 2, 56),
            (9, ImageKind::Tex2D, 1, 109),
            (9, ImageKind::Tex3D, 5, 56),
            (25, ImageKind::Tex2D, 1, 56),
            (26, ImageKind::Tex2DArray, 2, 109),
            (27, ImageKind::Tex2D, 1, 56),
        ] {
            let mut descriptor = desc(19, 11, mode);
            descriptor.kind = kind;
            descriptor.depth = depth;
            descriptor.last_level = 3;
            descriptor.format = format;
            let model = TextureCache::model(&descriptor.encode(), None).unwrap();
            let image = runner
                .create_image(&ImageSpec {
                    format: model.format,
                    width: descriptor.width,
                    height: descriptor.height,
                    shape: model.shape,
                    mips: model.levels,
                    storage: false,
                    components: Default::default(),
                })
                .unwrap();
            let tight: Vec<u8> = (0..image.tight_bytes(model.bpe, model.block))
                .map(|i| (i.wrapping_mul(49) ^ i.rotate_right(3)) as u8)
                .collect();
            let mut guest = vec![0xEE; model.footprint().unwrap()];
            model.retile_all(&tight, &mut guest).unwrap();
            assert_eq!(model.detile_levels(&guest).unwrap(), tight);
            if let Some((jobs, packed)) = model.gpu_detile_jobs() {
                runner
                    .upload_image_detiled_gpu(&image, &guest, &jobs, packed, model.block)
                    .unwrap();
            } else {
                let cpu = model.detile_levels(&guest).unwrap();
                runner
                    .upload_image_levels(&image, &cpu, model.block)
                    .unwrap();
            }
            let output = runner
                .read_image_levels(&image, tight.len(), model.block)
                .unwrap();
            assert_eq!(output, tight, "kind {kind:?}, format {format}, mode {mode}");
            let mut retiled = vec![0xEE; guest.len()];
            model.retile_all(&output, &mut retiled).unwrap();
            assert_eq!(retiled, guest);
            runner.destroy_image(image);
        }
    }

    #[test]
    fn surface_model_lays_levels_then_slices() {
        // A 2D array of 3 layers, levels 0..=2, linear RGBA8: each slice's
        // rows pad to 256 bytes; levels follow one another.
        let mut d = desc(64, 16, 0);
        d.kind = ImageKind::Tex2DArray;
        d.depth = 3;
        d.last_level = 2;
        let m = TextureCache::model(&d.encode(), None).unwrap();
        assert_eq!(m.shape, ImageShape::D2 { layers: 3 });
        // Level 0: 256 B pitch x 16 rows x 3; level 1: 256 x 8 x 3; level 2: 256 x 4 x 3.
        assert_eq!(m.footprint().unwrap(), 3 * 256 * (16 + 8 + 4));
        let src: Vec<u8> = (0..m.footprint().unwrap()).map(|i| (i * 7) as u8).collect();
        let tight = m.detile_all(&src).unwrap();
        assert_eq!(tight.len(), 3 * 4 * (64 * 16 + 32 * 8 + 16 * 4));
        let mut back = src.clone();
        m.retile_all(&tight, &mut back).unwrap();
        assert_eq!(back, src);

        // A cube's depth counts cubes: 6 faces each.
        let mut c = desc(8, 8, 9);
        c.kind = ImageKind::Cube;
        c.depth = 1;
        let m = TextureCache::model(&c.encode(), None).unwrap();
        assert_eq!(m.shape, ImageShape::Cube { cubes: 1 });
        assert_eq!(m.footprint().unwrap(), 6 * 64 * 4);

        // BC1: 4x4 blocks of 8 bytes are the elements.
        let mut b = desc(16, 8, 0);
        b.format = 109;
        let m = TextureCache::model(&b.encode(), None).unwrap();
        assert_eq!((m.bpe, m.block), (8, 4));
        assert_eq!(m.footprint().unwrap(), 256 * 2);
    }

    #[test]
    fn morton_matches_strata_xg_model() {
        // Same equation as strata-hle's XGTextureAddressComputer reference.
        assert_eq!(morton_offset(0, 0, 16, 4), 0);
        assert_eq!(morton_offset(1, 0, 16, 4), 4);
        assert_eq!(morton_offset(0, 1, 16, 4), 8);
        assert_eq!(morton_offset(8, 0, 16, 4), 64 * 4);
    }

    #[test]
    fn only_float_formats_map_to_vulkan() {
        assert_eq!(
            vk_format(&gfx10_format(56).unwrap()),
            Some(vk::Format::R8G8B8A8_UNORM)
        );
        assert_eq!(
            vk_format(&gfx10_format(71).unwrap()),
            Some(vk::Format::R16G16B16A16_SFLOAT)
        );
        assert!(matches!(
            TextureCache::check(&{
                let mut d = desc(8, 8, 0);
                d.format = 60; // 8_8_8_8_UINT
                d.encode()
            }),
            Err(TextureError::IntegerFormat(60))
        ));
    }

    #[test]
    fn g12_aliasing_barrier_skip_scoped_queue_and_quarantined_shadow_pool() {
        // Committed textures never need aliasing barriers; only aliased placed textures do.
        assert!(!should_emit_aliasing_barrier(true, false));
        assert!(!should_emit_aliasing_barrier(true, true));
        assert!(should_emit_aliasing_barrier(false, true));

        // Scoped texture queue locks only the queued slots list.
        let q = ScopedTextureQueue::default();
        q.enqueue(0x1000, 0..4096);
        let batch = q.drain_queued();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0], (0x1000, 0..4096));

        // Tightened dirty-mip span clamps to selected texture span.
        assert_eq!(
            tighten_dirty_mip_span(0x1000, 0x2000, 0x1200, 0x1800),
            Some(0x1200..0x1800)
        );
        assert_eq!(tighten_dirty_mip_span(0x1000, 0x2000, 0x3000, 0x4000), None);
        assert_eq!(
            q.enqueue_trusted_dirty_mip(0x1000, 0x1000, 0x2000, 0x0800, 0x1800),
            Some(0x1000..0x1800)
        );
        assert_eq!(q.drain_queued(), vec![(0x1000, 0x1000..0x1800)]);

        // Quarantined shadow pool recycles buffers only after GPU fence retires.
        let mut pool = QuarantinedShadowPool::default();
        pool.quarantine(vec![0u8; 256], 5);
        assert!(pool.acquire(256, 4).is_none());
        assert_eq!(pool.acquire(256, 5).map(|b| b.len()), Some(256));
    }
}

// ============================================================================
// G12: Committed-Texture Aliasing Barrier Skip, Scoped Queue & Quarantined Pool
// ============================================================================

/// Returns `true` only when an aliasing barrier is actually required:
/// committed textures own dedicated memory and skip aliasing barriers.
#[inline]
pub fn should_emit_aliasing_barrier(is_committed: bool, is_aliased_placement: bool) -> bool {
    !is_committed && is_aliased_placement
}

/// Tightens a dirty-mip byte range `[dirty_start, dirty_end)` to the selected
/// texture's `[tex_start, tex_end)` span.
#[inline]
pub fn tighten_dirty_mip_span(
    tex_start: u64,
    tex_end: u64,
    dirty_start: u64,
    dirty_end: u64,
) -> Option<std::ops::Range<u64>> {
    let start = tex_start.max(dirty_start);
    let end = tex_end.min(dirty_end);
    (start < end).then_some(start..end)
}

/// Scoped texture-upload queue that holds its mutex only for queued slot metadata,
/// never across GPU upload or detile work.
#[derive(Debug, Default)]
pub struct ScopedTextureQueue {
    queued: std::sync::Mutex<Vec<(u64, std::ops::Range<u64>)>>,
}

impl ScopedTextureQueue {
    pub fn enqueue(&self, texture_va: u64, dirty_span: std::ops::Range<u64>) {
        if dirty_span.start < dirty_span.end {
            self.queued.lock().unwrap().push((texture_va, dirty_span));
        }
    }

    /// Narrows a trusted dirty-mip watched-read range to the selected subresource's
    /// byte span via `clamp_trusted_dirty_mip_span` and `tighten_dirty_mip_span`
    /// before queuing detile/upload work (`4.15`).
    pub fn enqueue_trusted_dirty_mip(
        &self,
        texture_va: u64,
        tex_start: u64,
        tex_end: u64,
        dirty_start: u64,
        dirty_end: u64,
    ) -> Option<std::ops::Range<u64>> {
        let clamped = crate::refresh_ranges::clamp_trusted_dirty_mip_span(
            dirty_start,
            dirty_end,
            tex_start,
            tex_end,
        )?;
        let tightened = tighten_dirty_mip_span(tex_start, tex_end, clamped.start, clamped.end)?;
        self.enqueue(texture_va, tightened.clone());
        Some(tightened)
    }

    pub fn drain_queued(&self) -> Vec<(u64, std::ops::Range<u64>)> {
        let mut guard = self.queued.lock().unwrap();
        std::mem::take(&mut *guard)
    }
}

/// GPU-quarantined shadow buffer recycling pool: buffers returned after a GPU
/// copy stay quarantined until their GPU completion fence has retired.
#[derive(Debug, Default)]
pub struct QuarantinedShadowPool {
    quarantined: Vec<(u64, Vec<u8>)>,
}

impl QuarantinedShadowPool {
    pub fn quarantine(&mut self, buf: Vec<u8>, retire_fence: u64) {
        self.quarantined.push((retire_fence, buf));
    }

    /// Acquire a retired shadow buffer of at least `min_bytes` capacity.
    pub fn acquire(&mut self, min_bytes: usize, completed_fence: u64) -> Option<Vec<u8>> {
        let pos = self
            .quarantined
            .iter()
            .position(|(fence, buf)| *fence <= completed_fence && buf.capacity() >= min_bytes)?;
        let (_, mut buf) = self.quarantined.swap_remove(pos);
        buf.resize(min_bytes, 0);
        Some(buf)
    }
}

// ============================================================================
// 4.1 Non-Blocking Texture Staging & Per-Pass / Per-Frame Upload Queue Budget
// ============================================================================

/// Configuration for non-blocking texture staging and per-pass/per-frame upload
/// queue budgets (`STRATA_TEXTURE_NO_WAIT`, `STRATA_TEXTURE_STAGE_MS`,
/// `STRATA_TEXTURE_STAGE_MB`, `STRATA_TEXTURE_QUEUE_MB`,
/// `STRATA_TEXTURE_QUEUE_MS`, `STRATA_TEXTURE_CATCHUP`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureUploadBudgetConfig {
    pub no_wait: bool,
    pub stage_ms: u64,
    pub stage_bytes: u64,
    pub queue_ms: u64,
    pub queue_bytes: u64,
    pub catchup: bool,
}

impl Default for TextureUploadBudgetConfig {
    fn default() -> Self {
        Self {
            no_wait: false,
            stage_ms: 6,
            stage_bytes: 64 << 20,
            queue_ms: 8,
            queue_bytes: 128 << 20,
            catchup: true,
        }
    }
}

impl TextureUploadBudgetConfig {
    fn env_bool(primary: &str, legacy: &str, default: bool) -> bool {
        crate::envx::var(primary)
            .or_else(|_| crate::envx::var(legacy))
            .ok()
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off"
                )
            })
            .unwrap_or(default)
    }

    fn env_u64(primary: &str, legacy: &str, default: u64) -> u64 {
        crate::envx::var(primary)
            .or_else(|_| crate::envx::var(legacy))
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(default)
    }

    pub fn from_env() -> Self {
        let def = Self::default();
        Self {
            no_wait: Self::env_bool("STRATA_TEXTURE_NO_WAIT", "TEXTURE_NO_WAIT", def.no_wait),
            stage_ms: Self::env_u64("STRATA_TEXTURE_STAGE_MS", "TEXTURE_STAGE_MS", def.stage_ms),
            stage_bytes: Self::env_u64(
                "STRATA_TEXTURE_STAGE_MB",
                "TEXTURE_STAGE_MB",
                def.stage_bytes >> 20,
            )
            .saturating_mul(1 << 20),
            queue_ms: Self::env_u64("STRATA_TEXTURE_QUEUE_MS", "TEXTURE_QUEUE_MS", def.queue_ms),
            queue_bytes: Self::env_u64(
                "STRATA_TEXTURE_QUEUE_MB",
                "TEXTURE_QUEUE_MB",
                def.queue_bytes >> 20,
            )
            .saturating_mul(1 << 20),
            catchup: Self::env_bool("STRATA_TEXTURE_CATCHUP", "TEXTURE_CATCHUP", def.catchup),
        }
    }
}

/// Per-frame / per-pass texture staging and queue budget tracker (4.1).
#[derive(Debug, Clone)]
pub struct TextureUploadPassBudget {
    pub config: TextureUploadBudgetConfig,
    pub staged_bytes: u64,
    pub staged_ms: u64,
    pub queued_bytes: u64,
    pub queued_ms: u64,
    pub deferred_count: u64,
}

impl TextureUploadPassBudget {
    pub fn new(config: TextureUploadBudgetConfig) -> Self {
        Self {
            config,
            staged_bytes: 0,
            staged_ms: 0,
            queued_bytes: 0,
            queued_ms: 0,
            deferred_count: 0,
        }
    }

    pub fn begin_frame(&mut self) {
        self.staged_bytes = 0;
        self.staged_ms = 0;
        self.queued_bytes = 0;
        self.queued_ms = 0;
        self.deferred_count = 0;
    }

    /// Returns `false` when `STRATA_TEXTURE_NO_WAIT=1`, allowing draw calls to
    /// proceed with placeholders instead of blocking on pending texture uploads.
    pub const fn should_block_draw(&self) -> bool {
        !self.config.no_wait
    }

    /// Admits a staging upload if within the per-pass byte/ms budget (or if
    /// `catchup` is enabled and nothing has been staged yet this pass).
    pub fn try_admit_stage(&mut self, bytes: u64, estimated_ms: u64) -> bool {
        let within_bytes = self.staged_bytes.saturating_add(bytes) <= self.config.stage_bytes;
        let within_ms = self.staged_ms.saturating_add(estimated_ms) <= self.config.stage_ms;
        if (within_bytes && within_ms) || (self.config.catchup && self.staged_bytes == 0) {
            self.staged_bytes = self.staged_bytes.saturating_add(bytes);
            self.staged_ms = self.staged_ms.saturating_add(estimated_ms);
            true
        } else {
            self.deferred_count += 1;
            false
        }
    }

    /// Admits a queued GPU upload if within the per-frame queue byte/ms cap.
    pub fn try_admit_queue(&mut self, bytes: u64, estimated_ms: u64) -> bool {
        let within_bytes = self.queued_bytes.saturating_add(bytes) <= self.config.queue_bytes;
        let within_ms = self.queued_ms.saturating_add(estimated_ms) <= self.config.queue_ms;
        if (within_bytes && within_ms) || (self.config.catchup && self.queued_bytes == 0) {
            self.queued_bytes = self.queued_bytes.saturating_add(bytes);
            self.queued_ms = self.queued_ms.saturating_add(estimated_ms);
            true
        } else {
            self.deferred_count += 1;
            false
        }
    }
}

// ============================================================================
// 4.2 Partial Hash-Checked Texture Detiling (`STRATA_PARTIAL_DETILE`)
// ============================================================================

/// Returns `true` when partial hash-checked texture detiling is enabled
/// (`STRATA_PARTIAL_DETILE` / `VESPER_PARTIAL_DETILE`, default `true`).
pub fn partial_detile_enabled() -> bool {
    crate::envx::var("STRATA_PARTIAL_DETILE")
        .or_else(|_| crate::envx::var("VESPER_PARTIAL_DETILE"))
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
        .unwrap_or(true)
}

/// Detiles only 8-row bands whose 128-bit digest changed since `prev_band_digests`,
/// updating `dst` and `prev_band_digests` in place and returning the dirty
/// `(y_start, y_count)` bands.
pub fn detile_changed_bands(
    d: &ImageDescriptor,
    bpp: usize,
    tiling: Tiling,
    src: &[u8],
    prev_band_digests: &mut Vec<u128>,
    dst: &mut [u8],
) -> Vec<(usize, usize)> {
    const BAND_ROWS: usize = 8;
    let (w, h) = (d.width as usize, d.height as usize);
    let band_count = h.div_ceil(BAND_ROWS);
    if prev_band_digests.len() != band_count {
        prev_band_digests.resize(band_count, 0);
    }
    let mut dirty_bands = Vec::new();
    let row_bytes = w * bpp;

    for band in 0..band_count {
        let y0 = band * BAND_ROWS;
        let y1 = (y0 + BAND_ROWS).min(h);
        let rows = y1 - y0;

        // Compute source digest for this band.
        let digest = match tiling {
            Tiling::Linear { pitch } => {
                let start = y0 * pitch;
                let end = (y1 * pitch).min(src.len());
                crate::dirty_log::texture_digest_128(&src[start..end])
            }
            Tiling::Morton | Tiling::MortonXor { .. } => {
                let tiles_per_row = w.div_ceil(8);
                let tile_row_bytes = tiles_per_row * 64 * bpp;
                let start = (y0 >> 3) * tile_row_bytes;
                let end = (start + tile_row_bytes).min(src.len());
                crate::dirty_log::texture_digest_128(&src[start..end])
            }
        };

        if prev_band_digests[band] == digest {
            continue;
        }
        prev_band_digests[band] = digest;
        dirty_bands.push((y0, rows));

        for y in y0..y1 {
            match tiling {
                Tiling::Linear { pitch } => {
                    dst[y * row_bytes..(y + 1) * row_bytes]
                        .copy_from_slice(&src[y * pitch..y * pitch + row_bytes]);
                }
                Tiling::Morton => {
                    for x in 0..w {
                        let s = morton_offset(x, y, w, bpp);
                        let o = (y * w + x) * bpp;
                        dst[o..o + bpp].copy_from_slice(&src[s..s + bpp]);
                    }
                }
                Tiling::MortonXor { mode } => {
                    for x in 0..w {
                        let s = morton_xor_offset(x, y, w, bpp, mode);
                        let o = (y * w + x) * bpp;
                        dst[o..o + bpp].copy_from_slice(&src[s..s + bpp]);
                    }
                }
            }
        }
    }
    dirty_bands
}

// ============================================================================
// 4.3 Preserve Remapped Texture Ranges During Loading
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemappedTextureRange {
    pub old_va: u64,
    pub new_va: u64,
    pub size_bytes: u64,
    pub pinned_for_loading: bool,
}

/// Preserves remapped sparse/texture virtual address ranges across loading
/// transitions so remapped textures are not discarded and re-uploaded (4.3).
#[derive(Debug, Default)]
pub struct RemappedTextureRangeRegistry {
    loading_active: bool,
    ranges: Vec<RemappedTextureRange>,
}

impl RemappedTextureRangeRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin_loading(&mut self) {
        self.loading_active = true;
    }

    pub fn end_loading(&mut self) {
        self.loading_active = false;
        for r in &mut self.ranges {
            r.pinned_for_loading = false;
        }
    }

    pub fn record_remap(&mut self, old_va: u64, new_va: u64, size_bytes: u64) {
        if size_bytes == 0 {
            return;
        }
        self.ranges.push(RemappedTextureRange {
            old_va,
            new_va,
            size_bytes,
            pinned_for_loading: self.loading_active,
        });
    }

    /// Returns `true` if `va` belongs to a remapped range that must be preserved.
    pub fn should_preserve(&self, va: u64) -> bool {
        self.ranges.iter().any(|r| {
            r.pinned_for_loading
                && ((va >= r.old_va && va < r.old_va.saturating_add(r.size_bytes))
                    || (va >= r.new_va && va < r.new_va.saturating_add(r.size_bytes)))
        })
    }

    /// Discards unpinned ranges after loading completes, keeping any currently pinned.
    pub fn prune_unpinned(&mut self) -> usize {
        let before = self.ranges.len();
        self.ranges.retain(|r| r.pinned_for_loading);
        before - self.ranges.len()
    }
}

// ============================================================================
// 4.4 Sampled Texture Eviction Under VRAM Pressure (`STRATA_SAMPLED_EVICT`)
// ============================================================================

/// Returns `true` when sampled texture eviction under VRAM pressure is enabled
/// (`STRATA_SAMPLED_EVICT` / `SCARLETT_SAMPLED_EVICT`, default `true`).
pub fn sampled_evict_enabled() -> bool {
    crate::envx::var("STRATA_SAMPLED_EVICT")
        .or_else(|_| crate::envx::var("SCARLETT_SAMPLED_EVICT"))
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
        .unwrap_or(true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampledTextureEntry {
    pub id: u64,
    pub size_bytes: u64,
    pub last_sampled_frame: u64,
    pub pinned: bool,
}

/// Evicts previously sampled textures under VRAM fullness so new textures do
/// not stall permanently in open-world traversal (4.4).
#[derive(Debug, Default)]
pub struct SampledTextureEvictor {
    pub enabled: bool,
    entries: HashMap<u64, SampledTextureEntry>,
}

impl SampledTextureEvictor {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entries: HashMap::new(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(sampled_evict_enabled())
    }

    pub fn mark_sampled(&mut self, id: u64, size_bytes: u64, frame: u64, pinned: bool) {
        self.entries.insert(
            id,
            SampledTextureEntry {
                id,
                size_bytes,
                last_sampled_frame: frame,
                pinned,
            },
        );
    }

    /// Evicts coldest unpinned sampled textures (idle at least `min_idle_frames`)
    /// until `bytes_needed` have been reclaimed.
    pub fn evict_for_pressure(
        &mut self,
        current_frame: u64,
        min_idle_frames: u64,
        bytes_needed: u64,
    ) -> Vec<u64> {
        if !self.enabled || bytes_needed == 0 {
            return Vec::new();
        }
        let mut cands: Vec<(u64, u64, u64)> = self
            .entries
            .values()
            .filter(|e| {
                !e.pinned && current_frame.saturating_sub(e.last_sampled_frame) >= min_idle_frames
            })
            .map(|e| (e.last_sampled_frame, e.id, e.size_bytes))
            .collect();
        cands.sort_unstable();
        let mut reclaimed = 0u64;
        let mut evicted = Vec::new();
        for (_, id, bytes) in cands {
            if reclaimed >= bytes_needed {
                break;
            }
            self.entries.remove(&id);
            reclaimed = reclaimed.saturating_add(bytes);
            evicted.push(id);
        }
        evicted
    }

    /// Real-budget 256 MiB headroom guard (`STRATA_ROOM_REAL`):
    /// refuses new texture room when within 256 MiB of the adapter VRAM budget.
    pub fn has_real_room_256mb(
        &self,
        used_vram_bytes: u64,
        adapter_budget_bytes: u64,
        request_bytes: u64,
    ) -> bool {
        let policy = crate::vram::RoomWeightedEvictionPolicy::default();
        policy.has_real_room(used_vram_bytes, adapter_budget_bytes, request_bytes)
    }
}

/// Clamps `(width, height)` to `STRATA_TEXTURE_MAX` (e.g. 512 or 1024) while
/// preserving aspect ratio when configured.
pub fn clamp_texture_dimensions(width: u32, height: u32, max_dim: Option<u32>) -> (u32, u32) {
    let Some(cap) = max_dim.filter(|&c| c > 0) else {
        return (width, height);
    };
    let longest = width.max(height);
    if longest <= cap {
        return (width, height);
    }
    let scale = cap as f64 / longest as f64;
    let w = ((width as f64 * scale).round() as u32).max(1);
    let h = ((height as f64 * scale).round() as u32).max(1);
    (w, h)
}

/// Whether system-RAM texture fallback (`STRATA_TEXTURES_IN_PC`)
/// is enabled when local VRAM is full.
pub fn textures_in_pc_enabled() -> bool {
    crate::envx::var("STRATA_TEXTURES_IN_PC")
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
        .unwrap_or(true)
}

/// Whether migrating host-RAM fallback textures back to VRAM (`STRATA_TEXTURES_BACK` /
/// `STRATA_TEXTURES_BACK`) is enabled once VRAM headroom returns.
pub fn textures_back_enabled() -> bool {
    crate::envx::var("STRATA_TEXTURES_BACK")
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
        .unwrap_or(true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostFallbackTexture {
    pub id: u64,
    pub size_bytes: u64,
    pub last_used_frame: u64,
}

/// System-RAM texture fallback & VRAM migration-back tracker
/// (`STRATA_TEXTURES_IN_PC` / `STRATA_TEXTURES_BACK`).
#[derive(Debug, Default)]
pub struct SystemRamTextureFallback {
    pub in_pc_enabled: bool,
    pub migrate_back_enabled: bool,
    pub host_textures: HashMap<u64, HostFallbackTexture>,
    pub host_bytes: u64,
    pub migrated_back_count: u64,
}

impl SystemRamTextureFallback {
    pub fn from_env() -> Self {
        Self {
            in_pc_enabled: textures_in_pc_enabled(),
            migrate_back_enabled: textures_back_enabled(),
            host_textures: HashMap::new(),
            host_bytes: 0,
            migrated_back_count: 0,
        }
    }

    /// Place a texture in system RAM when local VRAM cannot fit it.
    pub fn place_in_system_ram(&mut self, id: u64, size_bytes: u64, frame: u64) -> bool {
        if !self.in_pc_enabled {
            return false;
        }
        if let Some(prev) = self.host_textures.insert(
            id,
            HostFallbackTexture {
                id,
                size_bytes,
                last_used_frame: frame,
            },
        ) {
            self.host_bytes = self.host_bytes.saturating_sub(prev.size_bytes);
        }
        self.host_bytes = self.host_bytes.saturating_add(size_bytes);
        true
    }

    /// Select hottest system-RAM textures to migrate back to VRAM when
    /// `available_vram_bytes` headroom is available.
    pub fn drain_migrate_back(&mut self, available_vram_bytes: u64) -> Vec<u64> {
        if !self.migrate_back_enabled || available_vram_bytes == 0 || self.host_textures.is_empty()
        {
            return Vec::new();
        }
        let mut cands: Vec<HostFallbackTexture> = self.host_textures.values().copied().collect();
        // Migrate most-recently-used textures back to VRAM first.
        cands.sort_by(|a, b| b.last_used_frame.cmp(&a.last_used_frame));
        let mut remaining = available_vram_bytes;
        let mut migrated = Vec::new();
        for tex in cands {
            if tex.size_bytes <= remaining {
                self.host_textures.remove(&tex.id);
                self.host_bytes = self.host_bytes.saturating_sub(tex.size_bytes);
                remaining -= tex.size_bytes;
                self.migrated_back_count = self.migrated_back_count.saturating_add(1);
                migrated.push(tex.id);
            }
        }
        migrated
    }
}

#[cfg(test)]
mod streaming_budget_and_eviction_tests {
    use super::*;

    #[test]
    fn texture_upload_pass_budget_enforces_caps_and_no_wait() {
        let cfg = TextureUploadBudgetConfig {
            no_wait: true,
            stage_ms: 6,
            stage_bytes: 16 << 20,
            queue_ms: 8,
            queue_bytes: 32 << 20,
            catchup: true,
        };
        let mut budget = TextureUploadPassBudget::new(cfg);
        assert!(!budget.should_block_draw());
        assert!(budget.try_admit_stage(10 << 20, 4));
        assert!(!budget.try_admit_stage(10 << 20, 4));
        assert_eq!(budget.deferred_count, 1);
        budget.begin_frame();
        assert!(budget.try_admit_stage(20 << 20, 10)); // catchup admits first oversized item
    }

    #[test]
    fn partial_detile_updates_only_changed_bands() {
        let mut d = ImageDescriptor::decode([0; 8]);
        d.width = 8;
        d.height = 16;
        d.sw_mode = 0;
        let pitch = 256;
        let mut src = vec![0u8; pitch * 16];
        let mut dst = vec![0u8; 8 * 16 * 4];
        let mut digests = Vec::new();

        let first = detile_changed_bands(
            &d,
            4,
            Tiling::Linear { pitch },
            &src,
            &mut digests,
            &mut dst,
        );
        assert_eq!(first, vec![(0, 8), (8, 8)]);

        // Mutate only band 1 (row 10).
        src[10 * pitch] = 0x7F;
        let second = detile_changed_bands(
            &d,
            4,
            Tiling::Linear { pitch },
            &src,
            &mut digests,
            &mut dst,
        );
        assert_eq!(second, vec![(8, 8)]);
        assert_eq!(dst[10 * 8 * 4], 0x7F);
    }

    #[test]
    fn remapped_ranges_and_sampled_eviction() {
        let mut reg = RemappedTextureRangeRegistry::new();
        reg.begin_loading();
        reg.record_remap(0x1000_0000, 0x2000_0000, 0x10000);
        assert!(reg.should_preserve(0x1000_0400));
        assert!(reg.should_preserve(0x2000_0400));
        reg.end_loading();
        assert!(!reg.should_preserve(0x1000_0400));
        assert_eq!(reg.prune_unpinned(), 1);

        let mut evictor = SampledTextureEvictor::new(true);
        evictor.mark_sampled(1, 4 << 20, 10, false);
        evictor.mark_sampled(2, 4 << 20, 12, true); // pinned
        evictor.mark_sampled(3, 4 << 20, 15, false);
        let evicted = evictor.evict_for_pressure(20, 4, 4 << 20);
        assert_eq!(evicted, vec![1]);
    }

    #[test]
    fn surface_cache_key_distinguishes_layout_swizzle_mips_and_slices() {
        let mut base_desc = ImageDescriptor::decode([0; 8]);
        base_desc.width = 16;
        base_desc.height = 16;
        base_desc.depth = 1;
        base_desc.format = 10;
        base_desc.sw_mode = 0;
        let base_model = SurfaceModel {
            desc: base_desc,
            format: vk::Format::R8G8B8A8_UNORM,
            bpe: 4,
            block: 1,
            shape: ImageShape::D2 { layers: 1 },
            first_level: 0,
            levels: 1,
        };
        let bytes = vec![0xABu8; 4096];
        let k_base = surface_cache_key(&base_model, &bytes);
        assert_eq!(surface_tight_bytes(&base_model), 16 * 16 * 4);

        let mut swizzled = base_model;
        swizzled.desc.sw_mode = 9;
        assert_ne!(surface_cache_key(&swizzled, &bytes), k_base);

        let mut mipped = base_model;
        mipped.levels = 2;
        assert_ne!(surface_cache_key(&mipped, &bytes), k_base);
        assert_eq!(surface_tight_bytes(&mipped), (16 * 16 + 8 * 8) * 4);

        let mut arrayed = base_model;
        arrayed.shape = ImageShape::D2 { layers: 2 };
        assert_ne!(surface_cache_key(&arrayed, &bytes), k_base);
        assert_eq!(surface_tight_bytes(&arrayed), 16 * 16 * 4 * 2);

        // Linear row pitch is derived from width and element size, so a
        // change of either must invalidate an otherwise identical source.
        let mut wider = base_model;
        wider.desc.width = 65;
        assert_ne!(surface_cache_key(&wider, &bytes), k_base);
        let mut element_size = base_model;
        element_size.bpe = 8;
        assert_ne!(surface_cache_key(&element_size, &bytes), k_base);
        let mut first_mip = base_model;
        first_mip.first_level = 1;
        assert_ne!(surface_cache_key(&first_mip, &bytes), k_base);
        let mut blocked = base_model;
        blocked.block = 4;
        assert_ne!(surface_cache_key(&blocked, &bytes), k_base);
        let mut changed_bytes = bytes.clone();
        changed_bytes[123] ^= 1;
        assert_ne!(surface_cache_key(&base_model, &changed_bytes), k_base);
    }

    #[test]
    fn persistent_store_round_trips_through_the_live_detile_path() {
        let dir =
            std::env::temp_dir().join(format!("strata_texture_store_live_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cache = TextureCache::new();
        cache.attach_store(crate::texstore::TextureStore::open(&dir).unwrap());
        let model_for = |sw: u8, layers: u32, last_level: u8| {
            let mut d = ImageDescriptor::decode([0; 8]);
            (d.width, d.height, d.sw_mode, d.format) = (24, 16, sw, 56);
            d.kind = if layers > 1 {
                ImageKind::Tex2DArray
            } else {
                ImageKind::Tex2D
            };
            d.depth = layers;
            d.last_level = last_level;
            TextureCache::model(&d.encode(), None).unwrap()
        };
        let base = model_for(9, 1, 0);
        let src: Vec<u8> = (0..base.footprint().unwrap())
            .map(|i| (i * 11) as u8)
            .collect();
        let first = cache.detile_or_store(&base, &src).unwrap();
        assert_eq!(cache.store_hits, 0);
        assert_eq!(cache.detile_or_store(&base, &src).unwrap(), first);
        assert_eq!(cache.store_hits, 1);
        // Same bytes under other layouts never reuse the stored entry.
        for other in [model_for(25, 1, 0), model_for(26, 1, 0), model_for(0, 1, 0)] {
            let bytes = &src[..other.footprint().unwrap().min(src.len())];
            if bytes.len() < other.footprint().unwrap() {
                continue;
            }
            let tight = cache.detile_or_store(&other, bytes).unwrap();
            assert_eq!(tight, other.detile_levels(bytes).unwrap());
        }
        assert_eq!(cache.store_hits, 1);
        // A corrupted entry is recomputed, not trusted.
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let mut bytes = std::fs::read(&path).unwrap();
            *bytes.last_mut().unwrap() ^= 0xFF;
            std::fs::write(&path, bytes).unwrap();
        }
        assert_eq!(cache.detile_or_store(&base, &src).unwrap(), first);
        assert_eq!(cache.store_hits, 1);
        let _ = std::fs::remove_dir_all(dir);
    }
}
