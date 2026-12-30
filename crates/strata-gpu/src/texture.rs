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

use ash::vk;
use strata_shader::descriptor::{ImageDescriptor, ImageKind, SamplerDescriptor, Select};
use strata_shader::fast_hash::HashMap;
use strata_shader::format::{FormatInfo, NumFormat, gfx10_format};
use strata_shader::resource::ImageDim;
use thiserror::Error;

use crate::context::GpuError;
use crate::images::{GpuImage, ImageShape, ImageSpec, level_extent};
use crate::runner::ComputeRunner;

#[path = "texture_memo.rs"]
mod memo;
pub use memo::{RunAnswers, memo_counts, memo_misses};
#[path = "texture_table.rs"]
mod table;
use table::LookupTable;
pub use table::{LookupRef, lookup_counts, lookup_losses};
#[path = "texture_heaps.rs"]
mod heaps;
pub use heaps::{heap_counts, note_heap, note_same};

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
    #[error("the {len} bytes of texels at 0x{addr:x} end before the layout does")]
    Layout { addr: u64, len: usize },
    #[error("{width}x{height}x{depth} texels at 0x{addr:x} take {len} bytes: not a title's image")]
    Oversized {
        addr: u64,
        width: u32,
        height: u32,
        depth: u32,
        len: usize,
    },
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
pub const TEXTURE_CACHE_SCHEMA_VERSION: u32 = 6;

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

/// Whether two view mappings read the same channels (IDENTITY is the
/// component's own channel).
fn owed_alias_matches(o: &ImageDescriptor, d: &ImageDescriptor) -> bool {
    let depth_matches = if d.kind == ImageKind::Tex3D {
        o.depth == d.depth
    } else {
        o.depth >= d.depth
    };
    o.kind == d.kind
        && o.format == d.format
        && o.width == d.width
        && o.height == d.height
        && depth_matches
        && o.sw_mode == d.sw_mode
        && o.select == d.select
        && o.base_level == d.base_level
        && o.last_level == d.last_level
        && o.base_array == d.base_array
}

/// The levels `first..=last` a colour view holds.
fn key_levels(k: &TextureKey) -> (u32, u32) {
    ((k.0[3] >> 12) & 0xf, (k.0[3] >> 16) & 0xf)
}

/// Whether two colour views are of one mipped resource. Its views all name the
/// resource's base and size and differ in the levels they hold, so neither the
/// base nor the extent of an image says which bytes are its.
fn same_resource(a: &TextureKey, b: &TextureKey) -> bool {
    const LEVELS_AND_SELECTS: u32 = 0xf_ffff;
    const FORMAT: u32 = 0x1ff << 20;
    let texel = |k: &TextureKey| {
        texel_format(((k.0[1] >> 20) & 0x1ff) as u16)
            .ok()
            .map(|f| (f.1, f.2))
    };
    let levelled = |k: &TextureKey| k.1 == 0 && k.0[3] >> 28 != 14 && k.0[3] >> 28 != 15;
    levelled(a)
        && levelled(b)
        && a.0[0] == b.0[0]
        && a.0[1] & !FORMAT == b.0[1] & !FORMAT
        && a.0[2] == b.0[2]
        && a.0[3] & !LEVELS_AND_SELECTS == b.0[3] & !LEVELS_AND_SELECTS
        && a.0[4] == b.0[4]
        && ((a.0[1] ^ b.0[1]) & FORMAT == 0 || texel(a).is_some() && texel(a) == texel(b))
}

/// Two views of one resource with no level in common: neither holds a byte
/// of the other's.
fn levels_apart(a: &TextureKey, b: &TextureKey) -> bool {
    let ((af, al), (bf, bl)) = (key_levels(a), key_levels(b));
    (al < bf || bl < af) && same_resource(a, b)
}

/// Whether an image written over the whole memory of `old` replaces all of
/// it: not where they are views of one resource and `old` holds a level
/// `new` does not.
fn replaces(new: &TextureKey, old: &TextureKey) -> bool {
    let ((nf, nl), (of, ol)) = (key_levels(new), key_levels(old));
    (nf <= of && ol <= nl) || !same_resource(new, old)
}

fn same_mapping(a: vk::ComponentMapping, b: vk::ComponentMapping) -> bool {
    use vk::ComponentSwizzle as S;
    let own = |s: S, c: S| if s == S::IDENTITY { c } else { s };
    own(a.r, S::R) == own(b.r, S::R)
        && own(a.g, S::G) == own(b.g, S::G)
        && own(a.b, S::B) == own(b.b, S::B)
        && own(a.a, S::A) == own(b.a, S::A)
}

/// Logs (once each, at most 32) a written image read through the writer's
/// swizzle because no view in the reader's could be made.
fn log_swizzle_miss(what: &str) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 32 && !seen.iter().any(|s| s == what) {
        seen.push(what.to_owned());
        eprintln!("[strata-gpu] written image read in the writer's swizzle: {what}");
    }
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
        88 => return Some(vk::Format::R8_SRGB),
        89 => return Some(vk::Format::R8G8_SRGB),
        90 => return Some(vk::Format::R8G8B8A8_SRGB),
        102 => return Some(vk::Format::R32_SFLOAT),
        105 => return Some(vk::Format::R8G8B8A8_UNORM),
        159 | 160 => return Some(vk::Format::R16G16B16A16_SFLOAT),
        189 => return Some(vk::Format::D24_UNORM_S8_UINT),
        190 => return Some(vk::Format::R16_UNORM),
        191 => return Some(vk::Format::R8_UINT),
        192 => return Some(vk::Format::R8G8B8A8_UNORM),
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
            PackedFormat::Uint10_11_11 | PackedFormat::Uint11_11_10 => vk::Format::R32_UINT,
            PackedFormat::Sint10_11_11 | PackedFormat::Sint11_11_10 => vk::Format::R32_SINT,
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
            PackedFormat::Snorm10_11_11 | PackedFormat::Snorm11_11_10 => {
                vk::Format::R16G16B16A16_SNORM
            }
            PackedFormat::Uscaled10_11_11
            | PackedFormat::Sscaled10_11_11
            | PackedFormat::Uscaled11_11_10
            | PackedFormat::Sscaled11_11_10
            | PackedFormat::Uscaled10_10_10_2
            | PackedFormat::Sscaled10_10_10_2
            | PackedFormat::Uscaled2_10_10_10
            | PackedFormat::Sscaled2_10_10_10 => vk::Format::R32G32B32A32_SFLOAT,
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
        1..=15 => Ok((Tiling::Morton, w.div_ceil(8) * h.div_ceil(8) * 64 * bpp)),
        m @ 16..=31 => Ok((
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
            1..=31 => (mw as usize).div_ceil(8) * (mh as usize).div_ceil(8) * 64 * bpp,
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
    let bank_xor = match mode & 3 {
        2 => (ty & 3) ^ ((tx & 3) << 1), // *_D_T / *_D_X (e.g. 64KB_D_X = 26)
        3 => (ty & 7) ^ (tx & 3),        // *_R_T / *_R_X (e.g. 64KB_R_X = 27)
        _ => ty & 3,                     // *_Z_* / *_S_* (e.g. 64KB_S_X = 25)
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

/// Owed images on their way into title memory `[base, base + len)`.
struct Landing {
    base: u64,
    len: u64,
    /// The batches the recording thread had sent ([`crate::batch::thread_sent`]).
    batches: u64,
    /// The submission the work is in, or a later one; `None`: not sent yet.
    sent: Option<u64>,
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

/// One owed image as the looked-up table was told of it: base, reach, key.
type Owed = (u64, u64, TextureKey);

fn owed_in_order(owed: &[LateWriteBack], out: &mut Vec<Owed>) {
    out.clear();
    out.extend(owed.iter().map(|w| (w.base, w.len.max(w.tight_len), w.key)));
    out.sort_unstable();
    out.dedup();
}

/// Gives `f` each item of one of the two sorted lists that the other lacks.
fn only_in_one<T: Ord + Copy>(a: &[T], b: &[T], mut f: impl FnMut(T)) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                f(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                f(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    a[i..].iter().chain(&b[j..]).for_each(|&x| f(x));
}

/// An image a draw or shader wrote whose bytes title memory does not hold
/// yet ([`TextureCache::write_back_later`]).
#[derive(Clone, Copy)]
struct LateWriteBack {
    key: TextureKey,
    words: [u32; 8],
    depth: Option<vk::Format>,
    base: u64,
    len: u64,
    tight_len: u64,
    epoch: u64,
    /// `(memo.insert_seq, lookup_check_seq)` when `self.touch(base, len)` last
    /// ran for this owed write-back. When unchanged, a repeat `write_back_later`
    /// in the same render pass can elide redundant `touch()` and stencil-copy
    /// invalidation.
    touched_memo_seq: u64,
    touched_lookup_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct OffsetTableKey {
    width: u32,
    height: u32,
    sw_mode: u8,
    bpe: usize,
    block: u32,
    shape: ImageShape,
    resource_mips: u32,
    first_level: u32,
    levels: u32,
    tight_rows: bool,
}

impl LateWriteBack {
    fn overlaps(&self, base: u64, len: u64) -> bool {
        len != 0
            && self.len != 0
            && self.base < base.saturating_add(len)
            && base < self.base.saturating_add(self.len)
    }

    /// [`Self::overlaps_tex`] for the texture of key `k`: not where they
    /// are different levels of one resource.
    fn conflicts(&self, k: &TextureKey, base: u64, len: u64, tight_len: u64) -> bool {
        self.key != *k && self.overlaps_tex(base, len, tight_len) && !levels_apart(&self.key, k)
    }

    fn overlaps_tex(&self, base: u64, len: u64, tight_len: u64) -> bool {
        if len == 0 || self.len == 0 {
            return false;
        }
        if self.base == base {
            return true;
        }
        self.base < base.saturating_add(tight_len)
            && base < self.base.saturating_add(self.tight_len)
    }
}

/// The owed images that share whole slices with a texture
/// ([`TextureCache::owed_slices`]), in the order they were written.
struct OwedSlices {
    of: Vec<OwedSlice>,
    /// Nothing else is owed over it.
    all: bool,
}

/// `count` slices of the owed image `key` from its slice `from`: the
/// texture's from its slice `to`.
struct OwedSlice {
    key: TextureKey,
    epoch: u64,
    from: u32,
    to: u32,
    count: u32,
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
struct RawMirror(crate::runner::BdaBuffer, std::sync::Arc<MirrorJobs>);

/// How a mirror is detiled into its image (kept for patches made outside
/// `refresh`: [`TextureCache::patch_containers`]).
struct MirrorJobs {
    jobs: Vec<crate::images::GpuDetileJob>,
    tight_len: usize,
    block: u32,
}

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
    tight_len: u64,
    /// A logged write overlapped the texture since it was last verified.
    dirty: bool,
    /// `TextureCache::bind_epoch` at which this entry was last verified clean.
    clean_epoch: u64,
    /// Eviction slot (`0`: never evicted — storage images and depth
    /// targets hold GPU-written contents).
    slot: u32,
    /// The first upload still running on the transfer queue: the texture
    /// binds a placeholder until it finishes ("show after").
    pending: Option<crate::images::PendingUpload>,
    /// The watch token of the memory last checked, and the GPU raw-store
    /// count then ([`WatchFns`]): equal now, nothing wrote it since.
    watch: Option<(u64, u64)>,
    /// Highest `LateWriteBack::gen` already GPU-copied into this entry.
    wb_synced_gen: u64,
    /// `wb_gen` when the GPU last wrote this image (`0`: never), kept after
    /// the write-back is paid: which of two images over one memory is newer.
    written_gen: u64,
    /// The finest levels left out of the image: their memory was not there
    /// ([`SurfaceModel::absent_levels`]).
    skipped: u32,
    /// Global watch epoch when `watch` was last verified (`0` = unverified).
    watch_epoch: u64,
    /// Cached `(resource_mips, model, console_layout)` for fast `copied_into` tile updates.
    copied_layout: Option<(
        u32,
        SurfaceModel,
        std::sync::Arc<strata_formats::texture::SurfaceLayout>,
    )>,
}

/// `STRATA_UPLOAD_BEHIND=1`: large textures are uploaded beside the frame, and
/// draws read a placeholder until they are done.
fn upload_behind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_UPLOAD_BEHIND").is_some_and(|v| v == "1"))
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

/// What tells the texture cache that title memory was not written since it
/// was checked, set by the runtime (`strata_hle::tex_watch`): `arm` watches
/// a range and gives its token, before the cache reads it; `token` gives it
/// again while every block of the range is watched.
#[derive(Clone, Copy)]
pub struct WatchFns {
    pub arm: fn(u64, u64) -> Option<u64>,
    pub token: fn(u64, u64) -> Option<u64>,
    /// Adds the ranges written since a call gave a number (0 at first), and
    /// gives the next one.
    pub changes: fn(u64, &mut Vec<(u64, u64)>) -> u64,
}
static WATCH: std::sync::OnceLock<WatchFns> = std::sync::OnceLock::new();
/// Global monotonic watch epoch bumped whenever any watched page is written,
/// disarmed, or opened (`bump_watch_epoch`). When unchanged since the last
/// check, `(w.token)(base, len)` is guaranteed unchanged in O(1).
static WATCH_GLOBAL_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bumps the global watch epoch (called by `tex_watch` on every write/disarm).
#[inline]
pub fn bump_watch_epoch() {
    if WATCH_GLOBAL_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release) == u64::MAX {
        WATCH_GLOBAL_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// Returns the current global watch epoch.
#[inline]
pub fn current_watch_epoch() -> u64 {
    WATCH_GLOBAL_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}
/// Whether the title has memory at all of a range.
static PRESENT: std::sync::OnceLock<fn(u64, u64) -> bool> = std::sync::OnceLock::new();

/// Tells the cache which title memory is there ([`SurfaceModel::absent_levels`]).
pub fn set_present(f: fn(u64, u64) -> bool) {
    let _ = PRESENT.set(f);
}

/// One owed image [`TextureCache::land_gpu`] retiles into title memory.
struct LandPlan {
    key: TextureKey,
    xfer: LandXfer,
    tight: usize,
    block: u32,
    base: u64,
    foot: usize,
}

/// How a surface's texels move between title memory and tight levels on
/// the GPU (see [`crate::images::TileXfer`]).
enum LandXfer {
    Jobs(Vec<crate::images::GpuDetileJob>),
    Table(std::sync::Arc<OffsetTable>),
}

impl LandXfer {
    fn as_xfer(&self) -> crate::images::TileXfer<'_> {
        match self {
            Self::Jobs(j) => crate::images::TileXfer::Jobs(j),
            Self::Table(t) => crate::images::TileXfer::Table {
                bda: t.buf.bda,
                count: t.count,
                dwords: t.dwords,
            },
        }
    }
}

/// A console layout's per-element offsets in GPU memory
/// ([`SurfaceModel::console_offset_table`]).
struct OffsetTable {
    buf: crate::runner::BdaBuffer,
    count: u32,
    dwords: u32,
}
// SAFETY: the buffer is written once at creation and only read by the GPU after.
unsafe impl Send for OffsetTable {}
unsafe impl Sync for OffsetTable {}

/// The device's title memory manager, reached only through its mutex.
struct TitleUma(std::sync::Weak<std::sync::Mutex<crate::uma::UmaManager>>);
// SAFETY: the manager is only used under its mutex (`try_lock`), as every
// queue sharing it does; its raw pointers are host mappings of title memory.
unsafe impl Send for TitleUma {}
unsafe impl Sync for TitleUma {}

/// Told of title memory the GPU writes outside a title command (owed images
/// landed by [`TextureCache::try_land_alias_gpu`]), so CPU reads of it wait.
static GPU_WROTE: std::sync::OnceLock<fn(u64, u64)> = std::sync::OnceLock::new();
static RANGE_MATERIALIZER: std::sync::OnceLock<fn(u64, u64) -> bool> = std::sync::OnceLock::new();

/// Sets the [`GPU_WROTE`] hook.
pub fn set_gpu_wrote(f: fn(u64, u64)) {
    let _ = GPU_WROTE.set(f);
}

/// Registers an HLE callback that commits/imports lazy reserved title memory
/// covering `[va, va + len)` before GPU landing retries `buffer_at`.
pub fn set_range_materializer(f: fn(u64, u64) -> bool) {
    let _ = RANGE_MATERIALIZER.set(f);
}

/// Lets re-binds of unchanged textures skip reading title memory.
pub fn set_watch(w: WatchFns) {
    let _ = WATCH.set(w);
}
/// Writes bytes to title memory at an address (`false` if unwritable).
pub type WriteFn<'a> = &'a dyn Fn(u64, &[u8]) -> bool;

/// Bytes a depth target's texel takes in title memory. The console keeps a
/// depth-stencil texture's stencil in a plane of its own after the depth plane,
/// so a 32-bit float depth with stencil is 4 bytes a texel there, not the
/// host's interleaved 8: modelled as 8, its write-backs ran past the depth
/// plane into whatever the title keeps after it (a heap, say).
fn depth_plane_bytes(format: vk::Format) -> usize {
    match format {
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT => 4,
        vk::Format::D16_UNORM_S8_UINT => 2,
        f => crate::images::element_bytes(f),
    }
}

/// The host format of a depth target asked for as `format`: formats with
/// stencil that hosts often lack (the RX 580 has neither D24S8 nor D16S8)
/// are held as D32S8 (Vulkan requires D24S8 or D32S8; AMD has D32S8).
/// D24S8 title planes are already 32-bit floats; a D16S8
/// one is converted ([`Repack::Unorm16Depth`]).
pub(crate) fn host_depth_format(format: vk::Format) -> vk::Format {
    match format {
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT => {
            vk::Format::D32_SFLOAT_S8_UINT
        }
        f => f,
    }
}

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
    /// The resource's whole mip count, from a console T#: such a texture lies in
    /// title memory as the console's address library places it
    /// ([`Self::console_layout`]). 0 for descriptors Strata built (their memory
    /// is laid out by Strata's own model) and depth views.
    pub resource_mips: u32,
    /// Linear rows follow one another without padding ([`TRAILER_TIGHT_ROWS`]).
    pub tight_rows: bool,
}

// Compact in place. Earlier destinations never overwrite an unread texel.
fn compact_channels(mut host: Vec<u8>, stride: usize, keep: usize) -> Vec<u8> {
    let count = host.len() / stride;
    for i in 0..count {
        host.copy_within(i * stride..i * stride + keep, i * keep);
    }
    host.truncate(count * keep);
    host
}

// Check spans before the write watch or the UMA walker sees them. A texture
// can exceed the cache budget but cannot exceed the whole guest memory pool.
/// Largest footprint a plausible UAV T# names: more than any console
/// resource (16384² × 16 bytes, all mips) and far less than the 9–12 GB
/// junk descriptors read as.
const MAX_PLAUSIBLE_FOOTPRINT: usize = 6 << 30;

/// Largest sampled image: over the biggest one a title ships (16384² block
/// compressed with its mips, 341 MiB). In run G276 junk T#s looked up at run
/// time asked for one of 758 MiB, widened to 3 GiB and read again every frame,
/// and for one of 9 GiB: seconds a frame, and no video memory for the rest.
const MAX_SAMPLED_FOOTPRINT: usize = 512 << 20;

/// Why a sampled T# is not one a driver wrote ([`implausible_storage_t`]).
/// A chain longer than the image has levels is only clamped by the console.
pub(crate) fn implausible_sampled_t(words: &[u32; 8]) -> Option<&'static str> {
    let d = ImageDescriptor::decode(*words);
    implausible_storage_t(words).filter(|why| *why != "mip range" || d.base_level > d.last_level)
}

/// Names the first few refused sampled T#s, each once.
pub(crate) fn note_refused_t(words: &[u32; 8], why: &str) {
    static SEEN: std::sync::Mutex<Vec<[u32; 8]>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 48 && !seen.contains(words) {
        seen.push(*words);
        eprintln!("[strata-gpu] junk texture T# refused ({why}): {words:08x?}");
    }
}

/// Why a storage (UAV) T# is not one a driver wrote, if it is not: the structural rules on the
/// fields Strata does not reuse for its own trailer, plus a footprint bound. Such a T# binds as a
/// null view: its writes are dropped, as a null UAV's are, rather than read back and written over
/// title memory.
pub fn implausible_storage_t(words: &[u32; 8]) -> Option<&'static str> {
    let d = ImageDescriptor::decode(*words);
    if words[2] & (3 << 12 | 3 << 28) != 0 {
        return Some("reserved bits set");
    }
    if matches!(d.sw_mode, 12..=15 | 28..=31) {
        return Some("variable swizzle mode");
    }
    let layered = matches!(
        d.kind,
        ImageKind::Tex1DArray | ImageKind::Tex2DArray | ImageKind::Tex2DMsaaArray
    );
    match d.kind {
        ImageKind::Other(_) => return Some("not an image type"),
        ImageKind::Tex3D if d.width > 2048 || d.height > 2048 || d.depth > 2048 => {
            return Some("volume extent");
        }
        ImageKind::Cube if d.width != d.height => return Some("cube not square"),
        ImageKind::Tex1D | ImageKind::Tex1DArray if d.height != 1 => {
            return Some("1D image with height");
        }
        _ => {}
    }
    if layered && (d.depth > 8192 || d.base_array >= d.depth) {
        return Some("array range");
    }
    if matches!(d.kind, ImageKind::Tex2DMsaa | ImageKind::Tex2DMsaaArray) {
        if d.last_level > 4 {
            return Some("sample count");
        }
    } else {
        let depth = if d.kind == ImageKind::Tex3D {
            d.depth
        } else {
            1
        };
        let full_chain = 32 - d.width.max(d.height).max(depth).max(1).leading_zeros();
        if u32::from(d.last_level) >= full_chain || d.base_level > d.last_level {
            return Some("mip range");
        }
    }
    if TextureCache::model(words, None)
        .and_then(|m| m.footprint())
        .is_ok_and(|bytes| bytes > MAX_PLAUSIBLE_FOOTPRINT)
    {
        return Some("footprint");
    }
    None
}

/// Says (at powers of two) that a texture is shown without its finest levels.
fn note_absent_levels(words: &[u32; 8], skipped: u32, left: u32) {
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let d = ImageDescriptor::decode(*words);
        eprintln!(
            "[strata-gpu] texture levels not in memory, {n} so far: {}x{} format {} at {:#x} shown from level {skipped} ({left} left)",
            d.width, d.height, d.format, d.base_address
        );
    }
}

fn checked_texture_span(addr: u64, len: usize, pool: u64) -> Result<usize, TextureError> {
    if len == 0
        || len > isize::MAX as usize
        || len as u64 > pool
        || addr.checked_add(len as u64).is_none()
    {
        return Err(TextureError::Read { addr, len });
    }
    Ok(len)
}

impl SurfaceModel {
    /// The same texture laid out by Strata's own model (as a descriptor
    /// Strata built is).
    #[cfg(test)]
    fn strata(mut self) -> Self {
        self.resource_mips = 0;
        self
    }

    /// The console's placement of this texture (AMD addrlib, the layout
    /// `strata_formats::texture::SurfaceLayout` computes and `strata-hle`'s XG reports
    /// to the title): mips of a slice smallest first with a shared tail, mip 0 last,
    /// in the mode's real micro-tile pattern. The 256 B / 4 KiB / 64 KiB `S` and `D`
    /// modes (linear keeps Strata's model, which matches it for one slice), and
    /// `SW_64KB_S_T`, `SW_64KB_D_T` and `SW_64KB_R_X` with their console XOR equations
    /// (checked in `strata-formats/tests/xg_layout_cross_check.rs`); the other
    /// pipe/bank XOR modes keep Strata's model. `None` too when the layout's element
    /// sizes are not the ones the host image is made with.
    pub fn console_layout(&self) -> Option<strata_formats::texture::SurfaceLayout> {
        use strata_formats::texture::{Dimension, SurfaceDesc, SurfaceLayout, Swizzle};
        if self.resource_mips == 0
            || !matches!(
                self.desc.sw_mode,
                1 | 2 | 5 | 6 | 9 | 10 | 17 | 18 | 21 | 22 | 25 | 26 | 27
            )
        {
            return None;
        }
        let (dimension, depth) = match self.shape {
            ImageShape::D3 { depth } => (Dimension::Tex3d, depth),
            s => (Dimension::Tex2d, s.layers()),
        };
        let layout = SurfaceLayout::compute(&SurfaceDesc {
            dimension,
            width: self.desc.width,
            height: self.desc.height,
            depth,
            mips: self.resource_mips.max(self.first_level + self.levels),
            element_bytes: self.bpe as u32,
            block_dim: self.block,
            samples: 1,
            swizzle: Swizzle(u32::from(self.desc.sw_mode)),
        })
        .ok()
        .filter(|l| l.addressable())?;
        for m in self.first_level..self.first_level + self.levels {
            let (w, h) = level_extent(self.desc.width, self.desc.height, m);
            let lm = layout.mips.get(m as usize)?;
            let depth = if dimension == Dimension::Tex3d {
                self.slices(m)
            } else {
                1
            };
            if (lm.width, lm.height, lm.depth)
                != (w.div_ceil(self.block), h.div_ceil(self.block), depth)
            {
                return None;
            }
        }
        Some(layout)
    }

    /// The (mip, slice) subresources held, in upload order, under `layout`.
    fn console_subresources(
        &self,
        layout: &strata_formats::texture::SurfaceLayout,
    ) -> Vec<(u32, u32)> {
        let three_d = matches!(self.shape, ImageShape::D3 { .. });
        let mut out = Vec::new();
        for m in self.first_level..self.first_level + self.levels {
            if three_d {
                out.push((m, 0));
            } else {
                out.extend((0..layout.slices).map(|s| (m, s)));
            }
        }
        out
    }

    /// Bytes from the base address to the end of the last held byte under
    /// `layout` (a streamed texture's memory may hold only the small mips).
    fn console_footprint(&self, layout: &strata_formats::texture::SurfaceLayout) -> usize {
        let three_d = matches!(self.shape, ImageShape::D3 { .. });
        let mut end = 0u64;
        for m in self.first_level..self.first_level + self.levels {
            let Some(lm) = layout.mips.get(m as usize) else {
                continue;
            };
            let size = if lm.in_tail {
                layout.alignment
            } else {
                lm.size_bytes
            };
            // A volume's slabs (its slices, in a thin mode) follow each other
            // too, each with the whole mip chain. Counted as one, the read
            // ended after the first and every deeper volume bound as zeros
            // (G251: 1/16 of a 128x128x128 BC5 texture).
            let last_slice = if three_d {
                let slab = if layout.thick {
                    layout.block[2].max(1)
                } else {
                    1
                };
                u64::from(lm.depth.saturating_sub(1) / slab)
            } else {
                u64::from(layout.slices.saturating_sub(1))
            };
            end = end.max(
                last_slice
                    .saturating_mul(layout.slice_size)
                    .saturating_add(lm.offset)
                    .saturating_add(size),
            );
        }
        usize::try_from(end.min(layout.total_size)).unwrap_or(usize::MAX)
    }

    /// How many of the finest levels held have no memory yet, of a streamed texture whose coarser
    /// ones do: the title maps those first, for they lie at the start. Read as they are the missing
    /// ones are zeros, black from close by. Such a texture is shown from the first level whose
    /// bytes are all there. With no level there at all: 0, as ever.
    fn absent_levels(&self, present: impl Fn(u64, u64) -> bool) -> u32 {
        if self.levels < 2 {
            return 0;
        }
        let Some(layout) = self.console_layout() else {
            return 0;
        };
        // Down to a level the coarser ones lie before it, and all of an
        // array's slices but the last: those count whole.
        let there = |level: u32| {
            let from_it = Self {
                first_level: level,
                levels: self.first_level + self.levels - level,
                ..*self
            };
            present(
                self.desc.base_address,
                from_it.console_footprint(&layout) as u64,
            )
        };
        (0..self.levels)
            .find(|&l| there(self.first_level + l))
            .unwrap_or(0)
    }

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
        if self.tight_rows && d.sw_mode == 0 {
            let pitch = d.width as usize * self.bpe;
            // A T# names a level or a slice by a multiple of 256 bytes.
            let bytes = (pitch * d.height as usize).next_multiple_of(256);
            return Ok((d, Tiling::Linear { pitch }, bytes));
        }
        let (t, f) = source_layout(&d, self.bpe)?;
        Ok((d, t, f))
    }

    /// Byte offset of resource level `m` from the base address.
    fn level_offset(&self, m: u32) -> Result<usize, TextureError> {
        let mut off = 0usize;
        for l in 0..m {
            off = off.saturating_add(
                self.slice_layout(l)?
                    .2
                    .saturating_mul(self.slices(l) as usize),
            );
        }
        Ok(off)
    }

    /// Bytes from the base address to the end of the last level held.
    pub fn footprint(&self) -> Result<usize, TextureError> {
        let bytes = if let Some(layout) = self.console_layout() {
            self.console_footprint(&layout)
        } else {
            self.level_offset(self.first_level + self.levels)?
        };
        checked_texture_span(self.desc.base_address, bytes, u64::MAX)
    }

    /// Bytes from the base an owed image or a read of this surface is taken
    /// to cover, of the `footprint` it spans. One linear level: its texels
    /// alone (what lies after them may be another resource). Several: all of
    /// it, for the last levels start after the padding of the first ones'
    /// rows, past the sum of the texels.
    fn reach(&self, footprint: u64) -> u64 {
        if self.desc.sw_mode == 0 && self.first_level == 0 && self.levels == 1 {
            self.tight_bytes().min(footprint)
        } else {
            footprint
        }
    }

    /// Tightly packed texel byte count across held levels and slices (without
    /// 256-byte linear row-pitch padding).
    fn tight_bytes(&self) -> u64 {
        let mut total = 0u64;
        for m in self.first_level..self.first_level + self.levels {
            let (w, h) = level_extent(self.desc.width, self.desc.height, m);
            let blocks_w = u64::from(w.div_ceil(self.block));
            let blocks_h = u64::from(h.div_ceil(self.block));
            let slices = u64::from(self.slices(m));
            total = total.saturating_add(
                blocks_w
                    .saturating_mul(blocks_h)
                    .saturating_mul(slices)
                    .saturating_mul(self.bpe as u64),
            );
        }
        total
    }

    /// Title-memory bytes (from the base address, `footprint()` long) →
    /// tightly packed levels in [`ComputeRunner::upload_image_levels`] order.
    fn detile_all(&self, src: &[u8]) -> Result<Vec<u8>, TextureError> {
        if let Some(layout) = self.console_layout() {
            let mut out = Vec::new();
            for (m, slice) in self.console_subresources(&layout) {
                let lm = &layout.mips[m as usize];
                let at = out.len();
                out.resize(
                    at + (lm.width * lm.height * lm.depth) as usize * self.bpe,
                    0,
                );
                let dst = &mut out[at..];
                if layout.detile_mip_simd(m, slice, src, dst).is_err() {
                    layout
                        .detile_mip(m, slice, src, dst)
                        .map_err(|_| TextureError::Layout {
                            addr: self.desc.base_address,
                            len: src.len(),
                        })?;
                }
            }
            return Ok(out);
        }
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

    /// For a console-layout surface of 4, 8 or 16-byte elements stored as
    /// is: each element's byte offset from the base, in [`Self::detile_all`]
    /// (tight) order, and the tight size, for `table_retile.slang`.
    pub fn console_offset_table(&self) -> Option<(Vec<u32>, usize)> {
        if !matches!(self.bpe, 4 | 8 | 16)
            || (!self.is_d32s8_depth_plane()
                && (crate::images::packed_stencil_offset(self.format).is_some()
                    || !matches!(self.repack(), Repack::None)))
        {
            return None;
        }
        let layout = self.console_layout()?;
        let foot = self.console_footprint(&layout) as u64;
        let mut table = Vec::new();
        for (m, slice) in self.console_subresources(&layout) {
            let lm = layout.mips.get(m as usize)?;
            for z in 0..lm.depth {
                for y in 0..lm.height {
                    for x in 0..lm.width {
                        let off = layout.element_offset(m, slice, x, y, z)?;
                        if off + self.bpe as u64 > foot || off > u64::from(u32::MAX) {
                            return None;
                        }
                        table.push(off as u32);
                    }
                }
            }
        }
        let tight = table.len() * self.bpe;
        Some((table, tight))
    }

    /// The `detile.slang` jobs for every level and slice, and the packed
    /// size, when the GPU detiler reproduces [`Self::detile_all`] exactly:
    /// every swizzle mode this model covers (256-byte-pitch linear, 8×8
    /// Morton and the bank-XOR variants; parity is tested in
    /// `gpu_decode::tests`) with 1, 2, 4, 8 or 16-byte elements.
    /// How this model's title texels differ from its host image's.
    fn repack(&self) -> Repack {
        if self.format == vk::Format::D32_SFLOAT_S8_UINT {
            match self.bpe {
                4 => return Repack::SplitStencil,
                2 => return Repack::Unorm16Depth,
                _ => {}
            }
        }
        repack_of(self.desc.format, self.format)
    }

    /// Tight bytes for the host image from tight title bytes ([`Repack`]).
    pub fn host_tight(&self, tight: Vec<u8>) -> Vec<u8> {
        match self.repack() {
            Repack::None => tight,
            Repack::SplitStencil => {
                let mut out = Vec::with_capacity(tight.len() * 2);
                for depth in tight.chunks_exact(4) {
                    out.extend_from_slice(depth);
                    out.extend_from_slice(&[0; 4]);
                }
                out
            }
            Repack::Widen { bytes, signed } => {
                let mut out = Vec::with_capacity(tight.len() / bytes * 4);
                for c in tight.chunks_exact(bytes) {
                    let mut v = [0u8; 4];
                    v[..bytes].copy_from_slice(c);
                    let mut word = u32::from_le_bytes(v);
                    if signed {
                        let shift = 32 - 8 * bytes as u32;
                        word = (((word << shift) as i32) >> shift) as u32;
                    }
                    out.extend_from_slice(&word.to_le_bytes());
                }
                out
            }
            Repack::Unorm16Depth => {
                // Match the title's tiled-lighting vertex shaders: `step *
                // f32::from_bits(0x3780_0080)` instead of `step / 65535.0`, which differs for 512
                // of 65,536 steps and breaks `DepthFunc = EQUAL` in D32S8.
                const STEP: f32 = f32::from_bits(0x3780_0080);
                let mut out = Vec::with_capacity(tight.len() * 4);
                for d in tight.chunks_exact(2) {
                    let depth = f32::from(u16::from_le_bytes([d[0], d[1]])) * STEP;
                    out.extend_from_slice(&depth.to_le_bytes());
                    out.extend_from_slice(&[0; 4]);
                }
                out
            }
            Repack::Unorm16 { channels } => {
                let mut out = Vec::with_capacity(tight.len() * 2);
                for t in tight.chunks_exact(4) {
                    let word = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                    for (at, width) in channels {
                        let max = (1u32 << width) - 1;
                        let v = (word >> at) & max;
                        let wide = (v * 65535 + max / 2) / max;
                        out.extend_from_slice(&(wide as u16).to_le_bytes());
                    }
                    out.extend_from_slice(&u16::MAX.to_le_bytes());
                }
                out
            }
            Repack::WidenPacked { channels, signed } => {
                let mut out = Vec::with_capacity(tight.len() * 4);
                for t in tight.chunks_exact(4) {
                    let word = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                    for (at, width) in channels {
                        let mask = (1u32 << width) - 1;
                        let mut v = (word >> at) & mask;
                        if signed {
                            let shift = 32 - width;
                            v = (((v << shift) as i32) >> shift) as u32;
                        }
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                out
            }
            Repack::Scaled32 { channels, signed } => {
                let mut out = Vec::with_capacity(tight.len() * 4);
                for t in tight.chunks_exact(4) {
                    let word = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                    for (at, width) in channels {
                        let mask = (1u32 << width) - 1;
                        let v = (word >> at) & mask;
                        let f = if signed {
                            let shift = 32 - width;
                            (((v << shift) as i32) >> shift) as f32
                        } else {
                            v as f32
                        };
                        out.extend_from_slice(&f.to_le_bytes());
                    }
                    out.extend_from_slice(&1.0f32.to_le_bytes());
                }
                out
            }
            Repack::PadRgb32 { alpha_bits } => {
                let mut out = Vec::with_capacity(tight.len() / 12 * 16);
                let alpha = alpha_bits.to_le_bytes();
                for t in tight.chunks_exact(12) {
                    out.extend_from_slice(t);
                    out.extend_from_slice(&alpha);
                }
                out
            }
        }
    }

    /// Tight title bytes from the host image's: the inverse of
    /// [`Self::host_tight`] (a widened channel keeps its low bits, as a
    /// UINT/SINT store does).
    pub fn title_tight(&self, host: Vec<u8>) -> Vec<u8> {
        match self.repack() {
            Repack::None => host,
            Repack::SplitStencil => compact_channels(host, 8, 4),
            Repack::Widen { bytes, .. } => compact_channels(host, 4, bytes),
            Repack::Unorm16Depth => host
                .chunks_exact(8)
                .flat_map(|t| {
                    let depth = f32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                    ((depth.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes()
                })
                .collect(),
            Repack::Unorm16 { channels } => {
                let mut out = Vec::with_capacity(host.len() / 2);
                for t in host.chunks_exact(8) {
                    let mut word = 0u32;
                    for (i, (at, width)) in channels.into_iter().enumerate() {
                        let max = (1u32 << width) - 1;
                        let wide = u32::from(u16::from_le_bytes([t[2 * i], t[2 * i + 1]]));
                        word |= ((wide * max + 32767) / 65535) << at;
                    }
                    out.extend_from_slice(&word.to_le_bytes());
                }
                out
            }
            Repack::WidenPacked { channels, .. } => {
                let mut out = Vec::with_capacity(host.len() / 4);
                for t in host.chunks_exact(16) {
                    let mut word = 0u32;
                    for (i, (at, width)) in channels.into_iter().enumerate() {
                        let mask = (1u32 << width) - 1;
                        let v = u32::from_le_bytes([
                            t[4 * i],
                            t[4 * i + 1],
                            t[4 * i + 2],
                            t[4 * i + 3],
                        ]);
                        word |= (v & mask) << at;
                    }
                    out.extend_from_slice(&word.to_le_bytes());
                }
                out
            }
            Repack::Scaled32 { channels, signed } => {
                let mut out = Vec::with_capacity(host.len() / 4);
                for t in host.chunks_exact(16) {
                    let mut word = 0u32;
                    for (i, (at, width)) in channels.into_iter().enumerate() {
                        let mask = (1u32 << width) - 1;
                        let f = f32::from_le_bytes([
                            t[4 * i],
                            t[4 * i + 1],
                            t[4 * i + 2],
                            t[4 * i + 3],
                        ]);
                        let v = if signed {
                            (f.round() as i32) as u32
                        } else {
                            f.max(0.0).round() as u32
                        };
                        word |= (v & mask) << at;
                    }
                    out.extend_from_slice(&word.to_le_bytes());
                }
                out
            }
            Repack::PadRgb32 { .. } => compact_channels(host, 16, 12),
        }
    }

    fn is_d32s8_depth_plane(&self) -> bool {
        self.format == vk::Format::D32_SFLOAT_S8_UINT && self.bpe == 4
    }

    pub fn gpu_detile_jobs(&self) -> Option<(Vec<crate::images::GpuDetileJob>, usize)> {
        // `detile.slang` knows Strata's model only.
        if self.console_layout().is_some() {
            return None;
        }
        if !matches!(self.bpe, 1 | 2 | 4 | 8 | 16)
            || (!self.is_d32s8_depth_plane()
                && (crate::images::packed_stencil_offset(self.format).is_some()
                    || !matches!(self.repack(), Repack::None)))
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
                    mode: if self.tight_rows && d.sw_mode == 0 {
                        crate::gpu_decode::SHADER_MODE_TIGHT_LINEAR
                    } else {
                        mode.to_shader_mode()
                    },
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
        if let Some(layout) = self.console_layout() {
            let mut cursor = 0usize;
            for (m, slice) in self.console_subresources(&layout) {
                let lm = &layout.mips[m as usize];
                let len = (lm.width * lm.height * lm.depth) as usize * self.bpe;
                let src = tight
                    .get(cursor..cursor + len)
                    .ok_or(TextureError::Write(self.desc.base_address))?;
                layout
                    .retile_mip(m, slice, src, dst)
                    .map_err(|_| TextureError::Write(self.desc.base_address))?;
                cursor += len;
            }
            return Ok(());
        }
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
/// Resource uses console GFX10.3 swizzle layout; `(w[5] >> 4) & 0xf` is `MAX_MIP`.
pub const TRAILER_CONSOLE_SWIZZLE: u32 = 0x100;
/// Linear rows without the padding to 256 bytes: padded, the texture is larger
/// than the title was told, and its last levels lie in the next one.
pub const TRAILER_TIGHT_ROWS: u32 = 0x200;

/// Strata's trailer flags, when `w` carries them.
pub fn trailer_flags(w: &[u32; 8]) -> Option<u32> {
    (w[5] & 0xffff_0000 == TRAILER_MAGIC).then_some(w[5] & 0xffff)
}

/// Vulkan images and samplers for the descriptors titles use, with integrated
/// dirty-range tracking, persistent [`crate::texstore::TextureStore`] caching,
/// [`crate::memory_stack::BindlessFeedbackEvictor`] VRAM eviction, and
/// [`crate::memory_stack::MemoryTelemetry`] latency histograms.
type TextureKey = ([u32; 5], i32, u32);

/// Kinds of read whose write-back went through the CPU (logged once each).
/// Whether owed write-backs under a different resource are dropped
/// (default) rather than read back (`STRATA_ALIAS_WRITE_BACK=pay`).
fn alias_write_back_dropped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !crate::envx::var("STRATA_ALIAS_WRITE_BACK").is_ok_and(|v| v.trim() == "pay")
    })
}

/// Present planes looked at again through title memory's path.
pub static PRESENT_REFRESHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static PAID_SEEN: std::sync::Mutex<Vec<(u32, u32, u32, u32, bool)>> =
    std::sync::Mutex::new(Vec::new());

struct PendingPartCopy {
    key: TextureKey,
    src: vk::Buffer,
    region: vk::BufferImageCopy,
}

static HAS_PENDING_PART_COPIES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Lock-free hint for callers to skip locking `TextureCache` when no batched
/// `CopyTextureRegion` part copies are waiting.
#[inline]
pub fn has_pending_part_copies() -> bool {
    HAS_PENDING_PART_COPIES.load(std::sync::atomic::Ordering::Acquire)
}

pub struct TextureCache {
    /// By the T#'s first five dwords (address, format, size, tiling, selects,
    /// levels, depth) and, for depth targets, the depth format.
    textures: HashMap<TextureKey, Entry>,
    samplers: HashMap<([u32; 4], Option<u8>), vk::Sampler>,
    key_by_slot: HashMap<u32, TextureKey>,
    next_slot: u32,
    /// The T#s shaders look up by their words ([`LookupTable`]), made when
    /// the first such shader is drawn with (`lookup_on` from then on).
    lookup: Option<Box<LookupTable>>,
    lookup_on: bool,
    /// Monotonic counter bumped whenever `LookupTable::enter` or non-fast-path
    /// `catch_up` runs, paired with `memo.insert_seq` to elide redundant
    /// `touch()` calls in `write_back_later`.
    lookup_check_seq: u64,
    /// Memory something happened to since the table was brought up to date
    /// ([`TextureCache::touch`]).
    touched: Vec<(u64, u64)>,
    /// The last binds' answers, and what they hold on (`texture_memo.rs`).
    memo: memo::Memo,
    stamps: memo::Stamps,
    /// The key the last bind was judged by.
    last_judged: Option<TextureKey>,
    /// Memory the title gave back, for the looked-up table to note.
    lookup_freed: Vec<(u64, u64)>,
    /// Counts changes to the list of owed write-backs.
    owed_version: u64,
    /// The write-backs owed when [`Self::touch_owed_changes`] last looked.
    /// In order, each once, as (base, reach, key).
    owed_told: Vec<Owed>,
    /// The list `owed_told` was before, for the next one.
    owed_spare: Vec<Owed>,
    /// Write-backs put off until something reads the bytes outside the image.
    late_write_backs: Vec<LateWriteBack>,
    /// Images are made and aliased as in the title's run. Off in unit tests
    /// that count reads and writes; those of the title's own paths turn it
    /// on.
    title_paths: bool,
    late_wb_keys: strata_shader::fast_hash::HashSet<TextureKey>,
    /// Where the last write-backs written again were in the list, and which
    /// of these goes next: a pass's draws write the same few targets.
    late_wb_last: ([usize; 8], usize),
    /// When a stencil was last cleared or drawn, by its texture's address, in
    /// `wb_gen`: a title also stores to stencils ([`Self::stored_stencil`]).
    stencil_gens: HashMap<u64, u64>,
    /// Storage T#s bound as another T#'s owed image: their stores are its.
    stored_through: strata_shader::fast_hash::HashMap<TextureKey, TextureKey>,
    late_wb_min: u64,
    late_wb_max: u64,
    /// Owed ranges sorted by base, and the running maximum of their ends:
    /// an O(log n) overlap test for the bind fast path, built with the
    /// bounds above (a scan of up to 64 used to stand in, and past 64 owed
    /// images every bind in their span took the slow path: G87).
    late_wb_index: Vec<(u64, u64, u32)>,
    late_wb_prefix_end: Vec<u64>,
    late_wb_index_of: usize,
    /// `(base, len, texture)`: Strata's own writes of paid write-backs
    /// already patched into `texture`'s mirror; the dirty-log runs of
    /// exactly those writes leave it clean.
    self_patched: Vec<(u64, u64, TextureKey)>,
    /// Title memory images were landed in by GPU work not known to be
    /// finished ([`Self::land_gpu`]).
    landing: Vec<Landing>,
    /// The last [`crate::dirty_log::freed_generation`] applied.
    freed_seen: u64,
    /// Title memory as the GPU sees it, for landing owed images there on
    /// the GPU ([`Self::try_land_alias_gpu`]).
    title_uma: Option<TitleUma>,
    /// Packed levels of owed images read back beside another's pay, by key,
    /// with the write-back's epoch ([`Self::pay_write_backs`]).
    readback_cache: HashMap<TextureKey, (u64, Vec<u8>)>,
    /// Console-layout offset tables by layout ([`Self::land_xfer`]).
    offset_tables: HashMap<OffsetTableKey, std::sync::Arc<OffsetTable>>,
    late_wb_len: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    late_wb_min_shared: std::sync::Arc<std::sync::atomic::AtomicU64>,
    late_wb_max_shared: std::sync::Arc<std::sync::atomic::AtomicU64>,
    wb_gen: u64,
    by_base: std::collections::BTreeMap<u64, Vec<(TextureKey, u64)>>,
    max_footprint: u64,
    /// Largest footprint among textures with `footprint <= LARGE_FOOTPRINT`
    /// so `mark_dirty_runs` only scans a small BTreeMap window.
    small_max_footprint: u64,
    /// Textures with `footprint > LARGE_FOOTPRINT` (`(key, base, footprint)`).
    large_textures: Vec<(TextureKey, u64, u64)>,
    copied_keys_scratch: Vec<TextureKey>,
    copied_done_scratch: Vec<TextureKey>,
    pending_part_copies: Vec<PendingPartCopy>,
    /// See [`TextureCache::superseded_write_back_count`].
    superseded_write_backs: u64,
    /// Title-memory access for those write-backs; `None`: none is put off.
    late_write_io: Option<(SharedWriteBackReadFn, SharedWriteFn)>,
    /// Title-memory writes since the last bind ([`crate::dirty_log`]).
    dirty: Option<std::sync::Arc<crate::dirty_log::DirtyQueue>>,
    /// Last observed [`crate::dirty_log::sharded_generation`] when `dirty` is `None`.
    last_dirty_gen: u64,
    /// Monotonic epoch bumped whenever any texture state or write-back changes;
    /// clean entries stamped with `bind_epoch` take the O(1) fast path in `texture_dim`.
    bind_epoch: u64,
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
    /// When `maintain_streaming` last said what images hold.
    said_memory: u64,
    pub gpu_detiles: u64,
    /// First uploads started on the transfer queue.
    pub async_uploads: u64,
    /// First uploads detiled on the GPU without waiting (main queue).
    pub gpu_async_detiles: u64,
    /// Re-binds whose change check ran per chunk.
    pub gpu_chunk_hashes: u64,
    /// Dirty 64-byte chunks those checks found.
    pub dirty_chunks: u64,
    /// Re-uploads that scattered only dirty chunks into a VRAM mirror.
    pub mirror_patches: u64,
    /// Binds served from prefetched title-memory bytes.
    pub prefetch_hits: u64,
    /// Textures at least this large check for changes on the GPU
    /// (`usize::MAX`: never).
    guest_bytes: u64,
    gpu_hash_min: usize,
    prefetch: Option<Prefetcher>,
    /// How the thread that looks at the descriptor heaps reads title memory.
    heap_read: Option<SharedReadFn>,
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
            textures: HashMap::default(),
            samplers: HashMap::default(),
            key_by_slot: HashMap::default(),
            next_slot: 1,
            lookup: None,
            lookup_on: false,
            lookup_check_seq: 1,
            touched: Vec::new(),
            memo: Default::default(),
            stamps: Default::default(),
            last_judged: None,
            lookup_freed: Vec::new(),
            owed_version: 0,
            owed_told: Vec::new(),
            owed_spare: Vec::new(),
            late_write_backs: Vec::new(),
            title_paths: !cfg!(test),
            late_wb_keys: Default::default(),
            late_wb_last: Default::default(),
            stencil_gens: HashMap::default(),
            stored_through: Default::default(),
            late_wb_min: u64::MAX,
            late_wb_max: 0,
            late_wb_index: Vec::new(),
            late_wb_prefix_end: Vec::new(),
            late_wb_index_of: 0,
            self_patched: Vec::new(),
            landing: Vec::new(),
            freed_seen: 0,
            title_uma: None,
            offset_tables: HashMap::default(),
            readback_cache: HashMap::default(),
            late_wb_len: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            late_wb_min_shared: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX)),
            late_wb_max_shared: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            wb_gen: 0,
            by_base: std::collections::BTreeMap::new(),
            max_footprint: 0,
            small_max_footprint: 0,
            large_textures: Vec::new(),
            copied_keys_scratch: Vec::new(),
            copied_done_scratch: Vec::new(),
            pending_part_copies: Vec::new(),
            superseded_write_backs: 0,
            late_write_io: None,
            dirty: None,
            last_dirty_gen: 0,
            bind_epoch: 1,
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
            said_memory: 0,
            gpu_detiles: 0,
            async_uploads: 0,
            gpu_async_detiles: 0,
            gpu_chunk_hashes: 0,
            dirty_chunks: 0,
            mirror_patches: 0,
            prefetch_hits: 0,
            guest_bytes: u64::MAX,
            gpu_hash_min: gpu_hash_min_bytes(),
            prefetch: None,
            heap_read: None,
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

/// Hundredths of the card's budget over which images go, and down to which.
const PRESSED_OVER: u64 = 88;
const PRESSED_UNTIL: u64 = 84;

/// Whether images should go to make room: video memory filling up, or the system about to run out
/// of commit; `was`: it was so before. Only over the card's target. Told so from 70% on and until
/// 60%, which what else is on the card never let it reach, Strata let 21,653 images go in run G286
/// and made them again, with 1.3 GiB of the card free.
fn images_pressed(was: bool, used: u64, budget: u64, commit: Option<u64>) -> bool {
    let (hundredths, spare) = if was {
        (PRESSED_UNTIL, 5)
    } else {
        (PRESSED_OVER, 3)
    };
    (budget > 0 && used >= budget / 100 * hundredths) || commit.is_some_and(|c| c < spare << 30)
}

/// How much of the `resident` images stays while pressed: all but what the card
/// holds over its target, or an eighth less where commit is what runs out.
fn pressed_goal(
    resident: u64,
    used: u64,
    budget: u64,
    commit: Option<u64>,
    configured: u64,
    floor: u64,
) -> u64 {
    let over = used.saturating_sub(budget / 100 * PRESSED_UNTIL);
    let reclaim = if commit.is_some_and(|c| c < 5 << 30) {
        over.max(resident / 8)
    } else {
        over
    };
    configured
        .min(resident.saturating_sub(reclaim))
        .max(floor.min(configured))
}

#[cfg(test)]
#[test]
fn only_video_memory_or_commit_presses_images() {
    const MIB: u64 = 1 << 20;
    let commit = Some(11_000 * MIB);
    // Run G261, whose system heap was 87% full.
    assert!(!images_pressed(false, 3705 * MIB, 7171 * MIB, commit));
    assert!(!images_pressed(true, 3705 * MIB, 7171 * MIB, commit));
    // Run G286: 1.3 GiB free.
    assert!(!images_pressed(false, 5741 * MIB, 7059 * MIB, commit));
    assert!(!images_pressed(true, 5741 * MIB, 7059 * MIB, commit));
    assert!(images_pressed(false, 6400 * MIB, 7171 * MIB, commit));
    assert!(images_pressed(true, 6100 * MIB, 7171 * MIB, commit));
    // Only what is over the target goes, never below the floor.
    let goal = |used, commit| {
        pressed_goal(2600 * MIB, used, 7100 * MIB, commit, 5378 * MIB, 1536 * MIB) / MIB
    };
    assert_eq!(goal(6064 * MIB, commit), 2500);
    assert_eq!(goal(5000 * MIB, commit), 2600);
    assert_eq!(goal(7100 * MIB, commit), 1536);
    assert_eq!(goal(5000 * MIB, Some(4000 * MIB)), 2275);
    assert!(images_pressed(false, 0, 7171 * MIB, Some(2000 * MIB)));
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
    match code {
        88 => return Ok((vk::Format::R8_SRGB, 1, 1)),
        89 => return Ok((vk::Format::R8G8_SRGB, 2, 1)),
        90 => return Ok((vk::Format::R8G8B8A8_SRGB, 4, 1)),
        102 => return Ok((vk::Format::R32_SFLOAT, 4, 1)),
        105 => return Ok((vk::Format::R8G8B8A8_UNORM, 4, 1)),
        159 | 160 => return Ok((vk::Format::R16G16B16A16_SFLOAT, 8, 1)),
        192 => return Ok((vk::Format::R8G8B8A8_UNORM, 4, 1)),
        _ => {}
    }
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
        Some(
            PackedFormat::Uint10_11_11
            | PackedFormat::Sint10_11_11
            | PackedFormat::Uint11_11_10
            | PackedFormat::Sint11_11_10,
        ) => {
            return Ok((vk::Format::R32_SFLOAT, 4, 1));
        }
        Some(
            PackedFormat::Uint2_10_10_10
            | PackedFormat::Sint2_10_10_10
            | PackedFormat::Uint10_10_10_2
            | PackedFormat::Sint10_10_10_2
            | PackedFormat::Uscaled10_11_11
            | PackedFormat::Sscaled10_11_11
            | PackedFormat::Uscaled11_11_10
            | PackedFormat::Sscaled11_11_10
            | PackedFormat::Uscaled10_10_10_2
            | PackedFormat::Sscaled10_10_10_2
            | PackedFormat::Uscaled2_10_10_10
            | PackedFormat::Sscaled2_10_10_10,
        ) => {
            return Ok((vk::Format::R32G32B32A32_SFLOAT, 4, 1));
        }
        Some(PackedFormat::Snorm10_11_11 | PackedFormat::Snorm11_11_10) => {
            return Ok((vk::Format::R16G16B16A16_SNORM, 4, 1));
        }
        None => {}
    }
    if unorm_10_11_11(code).is_some() {
        return Ok((vk::Format::R16G16B16A16_UNORM, 4, 1));
    }
    let info = gfx10_format(code).ok_or(TextureError::Format(code))?;
    if !info.num.is_float()
        || matches!(
            info.num,
            strata_shader::format::NumFormat::Uscaled | strata_shader::format::NumFormat::Sscaled
        )
    {
        // A float view of 32-bit channels loads and stores the same bits,
        // and translated shaders keep texels as raw register bits, so the
        // integer image reads as itself. 8- and 16-bit integer/scaled channels
        // are widened to 32 bits in the host image (`Repack::Widen`) and
        // narrowed again on write-back.
        let as_float = match info.comps {
            1 => Some(vk::Format::R32_SFLOAT),
            2 => Some(vk::Format::R32G32_SFLOAT),
            3 if info.bits == 32 => Some(vk::Format::R32G32B32A32_SFLOAT),
            4 => Some(vk::Format::R32G32B32A32_SFLOAT),
            _ => None,
        };
        return match as_float {
            Some(f) => Ok((f, info.bytes_per_element() as usize, 1)),
            None => Err(TextureError::IntegerFormat(code)),
        };
    }
    if (info.comps, info.bits, info.num) == (3, 32, NumFormat::Float) {
        return Ok((vk::Format::R32G32B32A32_SFLOAT, 12, 1));
    }
    let fmt = vk_format(&info).ok_or(TextureError::Format(code))?;
    Ok((fmt, info.bytes_per_element() as usize, 1))
}

/// Whether image format `code` is an integer format read through a float view
/// of the same bits ([`texel_format`]). The host cannot filter one, so a sample
/// of it reads the nearest texel.
pub fn reads_integer_bits(code: u16) -> bool {
    gfx10_format(code).is_some_and(|i| !i.num.is_float())
        || matches!(
            strata_shader::format::gfx10_packed_format(code),
            Some(
                strata_shader::format::PackedFormat::Uint10_11_11
                    | strata_shader::format::PackedFormat::Sint10_11_11
                    | strata_shader::format::PackedFormat::Uint11_11_10
                    | strata_shader::format::PackedFormat::Sint11_11_10
                    | strata_shader::format::PackedFormat::Uint10_10_10_2
                    | strata_shader::format::PackedFormat::Sint10_10_10_2
                    | strata_shader::format::PackedFormat::Uint2_10_10_10
                    | strata_shader::format::PackedFormat::Sint2_10_10_10
            )
        )
}

/// How a model's title texels become its host image's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Repack {
    /// Byte for byte.
    None,
    /// A D32S8 depth plane: 4 title bytes a texel, 8 on the host.
    SplitStencil,
    /// A D16S8 target's 16-bit UNORM depth plane, as D32S8 on the host.
    Unorm16Depth,
    /// Integer channels of `bytes` bytes, each a 32-bit host channel.
    Widen { bytes: usize, signed: bool },
    /// A 32-bit word of three UNORM channels `(bit offset, width)`, as
    /// four 16-bit UNORM host channels (alpha 1).
    Unorm16 { channels: [(u32, u32); 3] },
    /// A 32-bit word of four packed integer channels `(bit offset, width)`,
    /// widened to four 32-bit raw-bit channels (`R32G32B32A32_SFLOAT`).
    WidenPacked {
        channels: [(u32, u32); 4],
        signed: bool,
    },
    /// A 32-bit word of three packed USCALED/SSCALED channels `(bit offset, width)`,
    /// converted to unnormalized `f32` (`R32G32B32A32_SFLOAT`, alpha 1.0).
    Scaled32 {
        channels: [(u32, u32); 3],
        signed: bool,
    },
    /// Three 32-bit channels (GFX10 formats 72/73/74: `32_32_32_UINT/SINT/FLOAT`),
    /// padded to four 32-bit channels (`R32G32B32A32_SFLOAT`) because optimal-tiling
    /// 96-bit RGB images are widely unsupported on Vulkan.
    PadRgb32 { alpha_bits: u32 },
}

/// The UNORM channels of the packed `10_11_11` (30) and `11_11_10` (37)
/// formats, from the lowest bits, which Vulkan has no format for.
fn unorm_10_11_11(code: u16) -> Option<[(u32, u32); 3]> {
    match code {
        30 => Some([(0, 11), (11, 11), (22, 10)]),
        37 => Some([(0, 10), (10, 11), (21, 11)]),
        _ => None,
    }
}

/// [`Repack`] for T# format `code` held as host `format` (not depth).
fn repack_of(code: u16, format: vk::Format) -> Repack {
    if let Some(channels) = unorm_10_11_11(code)
        && format == vk::Format::R16G16B16A16_UNORM
    {
        return Repack::Unorm16 { channels };
    }
    if let Some(pf) = strata_shader::format::gfx10_packed_format(code) {
        match pf {
            strata_shader::format::PackedFormat::Uint2_10_10_10 => {
                return Repack::WidenPacked {
                    channels: [(0, 10), (10, 10), (20, 10), (30, 2)],
                    signed: false,
                };
            }
            strata_shader::format::PackedFormat::Sint2_10_10_10 => {
                return Repack::WidenPacked {
                    channels: [(0, 10), (10, 10), (20, 10), (30, 2)],
                    signed: true,
                };
            }
            strata_shader::format::PackedFormat::Uint10_10_10_2 => {
                return Repack::WidenPacked {
                    channels: [(0, 2), (2, 10), (12, 10), (22, 10)],
                    signed: false,
                };
            }
            strata_shader::format::PackedFormat::Sint10_10_10_2 => {
                return Repack::WidenPacked {
                    channels: [(0, 2), (2, 10), (12, 10), (22, 10)],
                    signed: true,
                };
            }
            strata_shader::format::PackedFormat::Uscaled10_11_11 => {
                return Repack::Scaled32 {
                    channels: [(0, 11), (11, 11), (22, 10)],
                    signed: false,
                };
            }
            strata_shader::format::PackedFormat::Sscaled10_11_11 => {
                return Repack::Scaled32 {
                    channels: [(0, 11), (11, 11), (22, 10)],
                    signed: true,
                };
            }
            _ => {}
        }
    }
    match gfx10_format(code) {
        Some(i) if i.comps == 3 && i.bits == 32 && format == vk::Format::R32G32B32A32_SFLOAT => {
            Repack::PadRgb32 {
                alpha_bits: if i.num.is_float() {
                    1.0f32.to_bits()
                } else {
                    1
                },
            }
        }
        Some(i) if !i.num.is_float() && i.bits < 32 => Repack::Widen {
            bytes: usize::from(i.bits / 8),
            signed: i.num == NumFormat::Sint,
        },
        _ => Repack::None,
    }
}

/// `sampler` (S# words) with point filtering and no anisotropy: filtering
/// an integer image's raw bits would blend them into garbage.
pub fn point_sampler(mut sampler: [u32; 4]) -> [u32; 4] {
    sampler[0] &= !(7 << 9); // MAX_ANISO_RATIO
    sampler[2] &= !((1 << 20) | (1 << 22)); // XY mag / min: point
    if (sampler[2] >> 26) & 3 != 0 {
        sampler[2] = (sampler[2] & !(3 << 26)) | (1 << 26); // mip: point
    }
    sampler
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
        self.stamps.note(0, u64::MAX);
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

    /// Set the guest capacity independently of host cache eviction policy.
    pub fn set_guest_bytes(&mut self, bytes: u64) {
        self.guest_bytes = bytes;
    }

    fn span(&self, model: &SurfaceModel) -> Result<usize, TextureError> {
        checked_texture_span(
            model.desc.base_address,
            model.footprint()?,
            self.guest_bytes,
        )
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

    /// The title's descriptor heaps are looked at on a thread of their own,
    /// with `read` ([`heaps::LookAside`]). For the tables made from now on.
    pub fn look_at_heaps_aside(&mut self, read: SharedReadFn) {
        self.heap_read = Some(read);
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
                self.unindex_texture(*k, e.base_address);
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

    fn index_texture(&mut self, k: TextureKey, base: u64, footprint: u64) {
        const LARGE_FOOTPRINT: u64 = 4 * 1024 * 1024;
        // Also where only the image behind the same key is another.
        self.stamps.note(base, footprint);
        let list = self.by_base.entry(base).or_default();
        if let Some(slot) = list.iter_mut().find(|(ek, _)| *ek == k) {
            if slot.1 == footprint {
                return;
            }
            slot.1 = footprint;
        } else {
            list.push((k, footprint));
        }
        self.max_footprint = self.max_footprint.max(footprint);
        if footprint > LARGE_FOOTPRINT {
            if let Some(slot) = self.large_textures.iter_mut().find(|e| e.0 == k) {
                *slot = (k, base, footprint);
            } else {
                self.large_textures.push((k, base, footprint));
            }
        } else {
            self.small_max_footprint = self.small_max_footprint.max(footprint);
            self.large_textures.retain(|e| e.0 != k);
        }
        self.touch(base, footprint);
    }

    /// The cached depth target a sampled one-level R32_SFLOAT (bpe 4) or
    /// R16_UNORM (bpe 2) T# `d` reads: same base, size and layer count, a
    /// D32/D32S8 (or D16) image with no upload in flight.
    ///
    /// Without it the bind fast path answered such a T# from a colour image
    /// made earlier from title memory (all zeros, or the stencil dwords of a
    /// D32S8 copy), so the world's lighting and post passes read depth 0, the
    /// far plane in reverse-Z, everywhere: G193 PROBE_RT at 0xdd1600000 had
    /// the D32S8 target 99.9% written (centre depth 0.027) and the R32 images
    /// there at 0% and at stencil 7, and the lit scene stayed black.
    ///
    /// Not once the memory has newer contents: the CPU wrote it, or the GPU
    /// wrote another image at this base since the depth image (a reused heap).
    fn depth_alias_key(&self, d: &ImageDescriptor) -> Option<TextureKey> {
        if d.base_level != 0 || d.last_level != 0 || d.base_address == 0 {
            return None;
        }
        let (format, bpe, _) = texel_format(d.format).ok()?;
        let depth_ok = |f: vk::Format| match (format, bpe) {
            (vk::Format::R32_SFLOAT, 4) => {
                matches!(f, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT)
            }
            (vk::Format::R16_UNORM, 2) => f == vk::Format::D16_UNORM,
            _ => false,
        };
        if !matches!(
            (format, bpe),
            (vk::Format::R32_SFLOAT, 4) | (vk::Format::R16_UNORM, 2)
        ) {
            return None;
        }
        let list = self.by_base.get(&d.base_address)?;
        let layers = match d.kind {
            ImageKind::Tex1DArray | ImageKind::Tex2DArray | ImageKind::Tex2DMsaaArray => {
                d.depth.max(1)
            }
            _ => 1,
        };
        list.iter().map(|&(tk, _)| tk).find(|tk| {
            self.textures.get(tk).is_some_and(|e| {
                e.pending.is_none()
                    && !e.dirty
                    && !list.iter().any(|(other, _)| {
                        other != tk
                            && self
                                .textures
                                .get(other)
                                .is_some_and(|o| o.written_gen > e.written_gen)
                    })
                    && depth_ok(e.image.format)
                    && e.image.width == d.width
                    && e.image.height == d.height
                    && e.image.mips == 1
                    && e.image.shape.layers() == layers
            })
        })
    }

    fn unindex_texture(&mut self, k: TextureKey, base: u64) {
        self.touch(base, 1);
        if let Some(list) = self.by_base.get_mut(&base) {
            list.retain(|&(ek, _)| ek != k);
            if list.is_empty() {
                self.by_base.remove(&base);
            }
        }
        if !self.large_textures.is_empty() {
            self.large_textures.retain(|e| e.0 != k);
        }
    }

    #[inline]
    fn bump_bind_epoch(&mut self) {
        self.bind_epoch = self.bind_epoch.wrapping_add(1).max(1);
    }

    /// Applies logged writes to the cached entries.
    fn apply_dirty_log(&mut self) {
        if crate::dirty_log::freed_generation() != self.freed_seen {
            let freed = crate::dirty_log::freed_since(&mut self.freed_seen);
            if self.lookup_on {
                // (Only a hint; the newest 8192 do.)
                if self.lookup_freed.len() >= 8192 {
                    self.lookup_freed.clear();
                }
                self.lookup_freed.extend_from_slice(&freed);
            }
            if !freed.is_empty() && !self.late_write_backs.is_empty() {
                let before = self.late_write_backs.len();
                self.late_write_backs
                    .retain(|w| !freed.iter().any(|&(b, l)| w.overlaps(b, l)));
                let dropped = before - self.late_write_backs.len();
                if dropped != 0 {
                    self.wb_gen = self.wb_gen.wrapping_add(1);
                    self.sync_late_wb_len();
                    bind_stats::freed_dropped(dropped as u64);
                }
            }
        }
        if let Some(q) = &self.dirty {
            let d = q.drain();
            if d.everything {
                for e in self.textures.values_mut() {
                    e.dirty = true;
                }
                self.touch(0, u64::MAX);
                self.bump_bind_epoch();
                if let Some(pf) = &self.prefetch {
                    pf.state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .invalidate(|_, _| true);
                }
            }
            if !d.ranges.is_empty() {
                self.mark_dirty_runs(&d.ranges);
            }
            // Every write noted so far was in this drain.
            self.self_patched.clear();
        } else {
            let dirty_gen = crate::dirty_log::sharded_generation();
            if dirty_gen == self.last_dirty_gen {
                return;
            }
            self.last_dirty_gen = dirty_gen;
            let runs = crate::dirty_log::drain_sharded();
            if !runs.is_empty() {
                self.mark_dirty_runs(&runs);
            }
            self.self_patched.clear();
        }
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

    /// Forgets owed write-backs whose memory was written after they were
    /// owed (`written(base, len)`): the title's newer bytes win. Paying one
    /// later wrote a stale image over memory the title had reused, such as
    /// a freed render target's pages now holding heap nodes or a streamed
    /// texture (the 64 KiB of garbage behind the crash at game+0x4e9b54a,
    /// runs 100 and 103).
    fn drop_superseded_write_backs(&mut self, written: impl Fn(u64, u64) -> bool) {
        if self.late_write_backs.is_empty() {
            return;
        }
        let before = self.late_write_backs.len();
        self.late_write_backs.retain(|w| !written(w.base, w.len));
        let dropped = before - self.late_write_backs.len();
        // Most writes are to other memory: the index stays as it is then.
        // Built again for each of them, it was a fifth of the replay thread,
        // and every looked-up T# owed a write-back was looked at again (run
        // G263).
        if dropped != 0 {
            self.sync_late_wb_len();
            self.superseded_write_backs += dropped as u64;
        }
    }

    /// Owed write-backs dropped because the title wrote their memory first.
    pub fn superseded_write_back_count(&self) -> u64 {
        self.superseded_write_backs
    }

    /// Mark any cached textures overlapping any sorted, coalesced `(addr, len)`
    /// run in `sorted_runs` as dirty using O(log N) binary-search run-index lookup.
    pub fn mark_dirty_runs(&mut self, sorted_runs: &[(u64, u64)]) {
        if sorted_runs.is_empty() {
            return;
        }
        for &(base, len) in sorted_runs {
            self.touch(base, len);
        }
        self.drop_superseded_write_backs(|base, len| {
            crate::dirty_log::run_index_overlaps_sorted(sorted_runs, base, len)
        });
        if !self.by_base.is_empty() {
            let has_patched = !self.self_patched.is_empty();
            for &(addr, len) in sorted_runs {
                if len == 0 {
                    continue;
                }
                let lo = addr.saturating_sub(self.small_max_footprint);
                let hi = addr.saturating_add(len);
                for (&base, list) in self.by_base.range(lo..hi) {
                    for &(k, foot) in list {
                        if base < hi
                            && addr < base.saturating_add(foot)
                            && (!has_patched
                                || !self.self_patched.iter().any(|&(b, l, pk)| {
                                    pk == k
                                        && b <= addr
                                        && addr.saturating_add(len) <= b.saturating_add(l)
                                }))
                            && let Some(entry) = self.textures.get_mut(&k)
                        {
                            entry.dirty = true;
                            entry.clean_epoch = 0;
                        }
                    }
                }
                for &(k, base, foot) in &self.large_textures {
                    if base < hi
                        && addr < base.saturating_add(foot)
                        && (!has_patched
                            || !self.self_patched.iter().any(|&(b, l, pk)| {
                                pk == k
                                    && b <= addr
                                    && addr.saturating_add(len) <= b.saturating_add(l)
                            }))
                        && let Some(entry) = self.textures.get_mut(&k)
                    {
                        entry.dirty = true;
                        entry.clean_epoch = 0;
                    }
                }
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
        self.mark_dirty_runs(&[(addr, len)]);
    }

    /// Evict idle GPU textures above the VRAM high-water mark, destroying their
    /// Vulkan `VkImage`s to reclaim VRAM immediately. Binds do this on their
    /// own whenever an upload takes the cache over budget.
    pub fn evict_idle(&mut self, runner: &ComputeRunner, now_sec: u64) -> usize {
        self.clock_sec = now_sec;
        let owed = &self.late_write_backs;
        // By the frame alone, 8 were 16 a second at 2 frames/s, while the
        // world brought in more: video memory filled and spilled over into
        // the system's (run G265, both full at 500 s).
        let most = if self.pressure { 512 } else { 8 };
        let slots = self.evictor.sweep_at_most(now_sec, most, |slot| {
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
                self.unindex_texture(k, entry.base_address);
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
        // Room in blocks already taken holds new images without asking for
        // more: letting images go shows there first, and in what the card
        // reports only once a whole block is empty.
        let (blocks, in_use) = runner.image_heap_use();
        let taken = usage.saturating_sub(blocks.saturating_sub(in_use));
        // Not `tier`: that also counts system memory, which the title's own
        // memory fills for good (imported in place: 13.6 of 15.6 GiB in run
        // G261). Images are in video memory; letting them go gives none of
        // it back, and an eighth of them went every frame to be made again,
        // with video memory half empty.
        self.pressure = images_pressed(self.pressure, taken, budget, commit);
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
            let Some(upload) = self.textures.get(&key).and_then(|e| e.pending.as_ref()) else {
                debug_assert!(false, "an upload is listed for an image that has none");
                self.pending_order.pop_first();
                continue;
            };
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
            pressed_goal(
                resident,
                taken,
                budget,
                commit,
                self.configured_budget,
                floor,
            )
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
        // Pressed, `goal` is already what is to be left.
        let low = if self.pressure { goal } else { goal / 4 * 3 };
        self.evictor.set_watermarks(goal, low);
        self.evictor
            .set_idle_window(if taken >= budget / 100 * 95 { 8 } else { 30 });
        self.evict_idle(runner, self.epoch.elapsed().as_secs());
        let now = self.epoch.elapsed().as_secs();
        if now >= self.said_memory + 15 {
            self.said_memory = now;
            let (blocks, used) = runner.image_heap_use();
            eprintln!(
                "[strata-gpu] image memory: {} images, {} MiB by the title's sizes (goal {}), blocks {} MiB with {} used; let go so far {}; video memory {}/{} MiB{}",
                self.textures.len(),
                self.evictor.resident_bytes() >> 20,
                goal >> 20,
                blocks >> 20,
                used >> 20,
                self.evicted_images,
                usage >> 20,
                budget >> 20,
                if self.pressure { ", pressed" } else { "" },
            );
        }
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
            Some(f) => (host_depth_format(f), depth_plane_bytes(f), 1),
            None => texel_format(d.format)?,
        };
        // Host-built T#s say how the bytes are really stored (BGRA order,
        // sRGB encoding) in Strata's trailer.
        let flags = trailer_flags(words).unwrap_or_default();
        let format = rgba8_order(format, flags & TRAILER_BGRA != 0, flags & TRAILER_SRGB != 0);
        let first_level = u32::from(d.base_level);
        let levels = u32::from(d.last_level).saturating_sub(first_level) + 1;
        // A console T# (no trailer of Strata's) or a Strata-built T# with
        // `TRAILER_CONSOLE_SWIZZLE`: its resource's mip count.
        let resource_mips = if (trailer_flags(words).is_none()
            || (flags & TRAILER_CONSOLE_SWIZZLE) != 0)
            && depth.is_none()
        {
            ((words[5] >> 4) & 0xf).max(u32::from(d.last_level)) + 1
        } else {
            0
        };
        Ok(SurfaceModel {
            desc: d,
            format,
            bpe,
            block,
            shape: shape_of(&d)?,
            first_level,
            levels,
            resource_mips,
            tight_rows: flags & TRAILER_TIGHT_ROWS != 0,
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
        // Fast path: active render target already in `late_wb_keys` with clean
        // dirty log and no conflicting *other* owed write-back. Skips
        // `Self::model`, `format_supports`, `Tick::now`, and `apply_dirty_log`.
        let k = key(&words, None);
        if self.dirty_is_clean()
            && self.late_wb_keys.contains(&k)
            && let Some(e) = self.textures.get(&k)
            && !e.dirty
            && e.pending.is_none()
        {
            let base = e.base_address;
            let foot = e.footprint as u64;
            let tight = e.tight_len;
            let synced_gen = e.wb_synced_gen;
            let has_conflict = self.late_write_backs.len() > 1
                && base < self.late_wb_max
                && base.saturating_add(foot) > self.late_wb_min
                && self.late_wb_over(base, foot.max(tight)).any(|w| {
                    w.key != k && w.epoch > synced_gen && w.conflicts(&k, base, foot, tight)
                });
            if !has_conflict {
                self.clean_skips += 1;
                if self.clean_skips & 0xff == 0 {
                    self.clock_sec = self.epoch.elapsed().as_secs();
                    self.evictor.on_gpu_read(e.slot, self.clock_sec);
                }
                return Ok(&self.textures[&k].image);
            }
        }
        let storage = self.title_paths
            && Self::model(&words, None).is_ok_and(|m| {
                runner.format_supports(m.format, vk::FormatFeatureFlags::STORAGE_IMAGE)
            });
        self.entry(runner, words, storage, None, read)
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

    /// Returns `true` when `STRATA_TRACE_TEX=1` is set.
    fn trace_tex_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("STRATA_TRACE_TEX").is_ok_and(|v| v == "1"))
    }

    /// Checks whether a secondary `STRATA_TRACE_TEX=1` diagnostic event is under its 60-event cap.
    fn trace_tex_slot() -> bool {
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        Self::trace_tex_enabled()
            && COUNT
                .try_update(
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                    |n| (n < 60).then_some(n + 1),
                )
                .is_ok()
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
        if self.clean_skips & 0xff == 0 {
            self.clock_sec = self.epoch.elapsed().as_secs();
        }
        // Apply logged writes once up front so clean cached entries can return
        // without re-decoding T# descriptors or recomputing surface layouts.
        if !self.dirty_is_clean() {
            let t_dirty = crate::tick::Tick::now();
            self.apply_dirty_log();
            bind_stats::add_phase(0, t_dirty.elapsed().as_micros() as u64);
        }
        if (storage || !allow_async) && !self.stored_through.is_empty() {
            self.stored_through.remove(&k);
        }
        if let Some(e) = self.textures.get(&k)
            && !e.dirty
            && e.pending.is_none()
            && (e.image.storage || !storage)
        {
            let base = e.base_address;
            let foot = e.footprint as u64;
            let tight = e.tight_len;
            let slot = e.slot;
            let watch_tok = e.watch;
            let synced_gen = e.wb_synced_gen;
            let clean_ep = e.clean_epoch;
            let is_self_wb = self.late_wb_keys.contains(&k);
            let mut has_conflict = false;
            if !self.late_write_backs.is_empty()
                && base < self.late_wb_max
                && base.saturating_add(foot) > self.late_wb_min
            {
                has_conflict = self
                    .late_wb_over(base, foot.max(tight))
                    .any(|w| w.epoch > synced_gen && w.conflicts(&k, base, foot, tight));
            }
            if !has_conflict {
                if is_self_wb || (depth.is_some() && self.late_write_io.is_some()) {
                    self.clean_skips += 1;
                    self.evictor.on_gpu_read(slot, self.clock_sec);
                    if clean_ep != self.bind_epoch
                        && let Some(e) = self.textures.get_mut(&k)
                    {
                        e.clean_epoch = self.bind_epoch;
                    }
                    return Ok(&self.textures[&k].image);
                }
                if depth.is_none()
                    && let Some((token, _)) = watch_tok
                    && let Some(w) = WATCH.get().copied()
                {
                    let t_w = crate::tick::Tick::now();
                    let ok = (w.token)(base, foot) == Some(token);
                    bind_stats::add_phase(1, t_w.elapsed().as_micros() as u64);
                    if ok {
                        self.clean_skips += 1;
                        bind_stats::watched_clean();
                        self.evictor.on_gpu_read(slot, self.clock_sec);
                        if let Some(e) = self.textures.get_mut(&k) {
                            e.clean_epoch = self.bind_epoch;
                        }
                        return Ok(&self.textures[&k].image);
                    }
                } else if self.dirty.is_some()
                    && WATCH.get().is_none()
                    && crate::dirty_log::is_watched(base, foot)
                {
                    self.clean_skips += 1;
                    if let Some(e) = self.textures.get_mut(&k) {
                        e.clean_epoch = self.bind_epoch;
                    }
                    self.evictor.on_gpu_read(slot, self.clock_sec);
                    return Ok(&self.textures[&k].image);
                }
            }
        }
        // Owed images that are single levels of the chain read here, by views
        // that start at the level's own address (the host-built ones).
        let mut own_levels: Vec<TextureKey> = Vec::new();
        // Sampled and storage (UAV) binds consume the returned view directly.
        // A render target (allow_async=false, storage=false) is looked up again
        // by its exact key and receives writes; borrowing another key there
        // would silently lose draws and clears.
        if (allow_async || storage) && depth.is_none() {
            let model = Self::model(&words, depth)?;
            let base = model.desc.base_address;
            let footprint = self.span(&model)? as u64;
            if !storage && footprint > MAX_SAMPLED_FOOTPRINT as u64 {
                let e = TextureError::Oversized {
                    addr: base,
                    width: model.desc.width,
                    height: model.desc.height,
                    depth: model.desc.depth,
                    len: footprint as usize,
                };
                note_refused_t(&words, &e.to_string());
                return Err(e);
            }
            // A depth target sampled as R32_SFLOAT (fmt 22, bpe 4) or R16_UNORM
            // (fmt 7, bpe 2) reads the same texels through the depth image's
            // own sampled (depth-aspect) view. Guard `model.bpe` so widened
            // 8-bit integer formats such as fmt 5 (`R8_UINT`, bpe 1 — the
            // stencil plane) NEVER alias the float depth plane.
            let depth_as_color = |f: vk::Format| {
                !storage
                    && ((model.format == vk::Format::R32_SFLOAT
                        && model.bpe == 4
                        && matches!(f, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT))
                        || (model.format == vk::Format::R16_UNORM
                            && model.bpe == 2
                            && f == vk::Format::D16_UNORM))
            };
            // Sampling a stencil plane (GFX10 fmt 5 = R8_UINT, bpe 1, widened
            // to R32_SFLOAT): copy the depth-stencil target's STENCIL aspect
            // into this cached R32_SFLOAT image on the GPU instead of reading
            // zeros or the float depth plane.
            // Unless a program stored to that plane since, which leaves the
            // target's own stencil as it was.
            let stored = (!storage && model.desc.format == 5 && model.levels == 1)
                .then(|| self.stored_stencil(&model))
                .flatten();
            if !storage
                && stored.is_none()
                && model.desc.format == 5
                && model.bpe == 1
                && model.levels == 1
            {
                let src_info = self
                    .late_write_backs
                    .iter()
                    .find(|w| {
                        w.base == base
                            && w.depth.is_some()
                            && self.textures.get(&w.key).is_some_and(|e| {
                                e.pending.is_none()
                                    && e.image.width == model.desc.width
                                    && e.image.height == model.desc.height
                                    && e.image.mips == 1
                                    && e.image.shape.layers() == model.shape.layers()
                                    && matches!(
                                        e.image.format,
                                        vk::Format::D32_SFLOAT_S8_UINT
                                            | vk::Format::D24_UNORM_S8_UINT
                                    )
                            })
                    })
                    .map(|w| w.key)
                    .or_else(|| {
                        self.textures
                            .iter()
                            .find(|&(&tk, e)| {
                                tk != k
                                    && e.base_address == base
                                    && e.pending.is_none()
                                    && e.image.width == model.desc.width
                                    && e.image.height == model.desc.height
                                    && e.image.mips == 1
                                    && e.image.shape.layers() == model.shape.layers()
                                    && matches!(
                                        e.image.format,
                                        vk::Format::D32_SFLOAT_S8_UINT
                                            | vk::Format::D24_UNORM_S8_UINT
                                    )
                            })
                            .map(|(&tk, _)| tk)
                    });
                if let Some(src_key) = src_info {
                    let src_epoch = self.textures[&src_key].written_gen;
                    let target_epoch = src_epoch.max(1);
                    let need_create = !self.textures.contains_key(&k)
                        || self.textures.get(&k).is_some_and(|e| {
                            e.image.format != vk::Format::R32_SFLOAT
                                || e.image.width != model.desc.width
                                || e.image.height != model.desc.height
                                || e.image.mips != 1
                                || e.image.shape.layers() != model.shape.layers()
                        });
                    if need_create {
                        let new_img = runner.create_image(&ImageSpec {
                            format: vk::Format::R32_SFLOAT,
                            width: model.desc.width,
                            height: model.desc.height,
                            shape: model.shape,
                            mips: 1,
                            storage: false,
                            // D3D gives the stencil in green: the title
                            // reads .g, which an identity view answers 0.
                            components: vk::ComponentMapping {
                                r: swizzle(model.desc.select[0]),
                                g: swizzle(model.desc.select[1]),
                                b: swizzle(model.desc.select[2]),
                                a: swizzle(model.desc.select[3]),
                            },
                        })?;
                        let slot = self.next_slot;
                        self.next_slot = self.next_slot.wrapping_add(1).max(1);
                        self.drop_replaced(runner, k);
                        self.key_by_slot.insert(slot, k);
                        self.index_texture(k, base, footprint);
                        self.textures.insert(
                            k,
                            Entry {
                                image: new_img,
                                hash: 0,
                                chunk_hashes: Vec::new(),
                                watch: None,
                                wb_synced_gen: 0,
                                written_gen: 0,
                                raw_mirror: None,
                                skipped: 0,
                                watch_epoch: 0,
                                copied_layout: None,
                                reuploads: 0,
                                base_address: base,
                                footprint: footprint as usize,
                                tight_len: model.reach(footprint),
                                dirty: false,
                                clean_epoch: 0,
                                slot,
                                pending: None,
                            },
                        );
                    }
                    let need_copy = need_create
                        || self
                            .textures
                            .get(&k)
                            .is_some_and(|e| e.wb_synced_gen == 0 || src_epoch > e.wb_synced_gen);
                    if need_copy {
                        let copied = runner.deferrable(|| {
                            runner.copy_stencil_to_r32(
                                &self.textures[&src_key].image,
                                &self.textures[&k].image,
                            )
                        });
                        if let Err(err) = copied {
                            static STENCIL_ERR: std::sync::Once = std::sync::Once::new();
                            STENCIL_ERR.call_once(|| {
                                eprintln!(
                                    "[strata-gpu] stencil view copy failed at {base:#x}: {err}"
                                );
                            });
                        } else if let Some(e) = self.textures.get_mut(&k) {
                            e.wb_synced_gen = target_epoch;
                            e.dirty = false;
                            e.clean_epoch = self.bind_epoch;
                        }
                    }
                    return Ok(&self.textures[&k].image);
                }
            }
            let (level_w, level_h) =
                level_extent(model.desc.width, model.desc.height, model.first_level);
            // The newest of them, where the memory is owed in two encodings.
            let matches = |w: &&LateWriteBack| {
                w.base == base
                    && (w.len == footprint
                        || w.tight_len == model.tight_bytes()
                        || w.depth.is_some())
                    && self.textures.get(&w.key).is_some_and(|e| {
                        e.pending.is_none()
                            && e.image.width == level_w
                            && e.image.height == level_h
                            && if w.depth.is_none() {
                                // The same levels: a view of level 0 alone
                                // spans as much memory as one of the whole
                                // chain, whose other levels it lacks.
                                key_levels(&w.key) == key_levels(&k)
                                    && if storage {
                                        (e.image.format == model.format && e.image.storage)
                                            || (e.image.twin_format == Some(model.format)
                                                && !matches!(
                                                    model.format,
                                                    vk::Format::R8G8B8A8_SRGB
                                                        | vk::Format::B8G8R8A8_SRGB
                                                ))
                                    } else {
                                        e.image.format == model.format
                                            || e.image.twin_format == Some(model.format)
                                    }
                            } else {
                                e.image.mips == 1
                                    && e.image.shape.layers() == model.shape.layers()
                                    && depth_as_color(e.image.format)
                            }
                    })
            };
            let owed = || {
                let newest = self.owed_at(base).filter(matches).max_by_key(|w| w.epoch);
                newest.map(|w| w.key)
            };
            if let Some(wk) = stored.or_else(owed) {
                if storage && wk != k {
                    self.stored_through.insert(k, wk);
                }
                self.newer_slices_into(runner, wk)?;
                let slot = self.textures[&wk].slot;
                self.clean_skips += 1;
                self.evictor.on_gpu_read(slot, self.clock_sec);
                // Rendered in one encoding and read in the other (UNORM /
                // sRGB): the same texels through views of the other format.
                let e = self.textures.get_mut(&wk).expect("found above");
                if depth_as_color(e.image.format) {
                    return Ok(&self.textures[&wk].image);
                }
                // Read through this T#'s own swizzle, not the writer's view: an
                // R8 glyph atlas drawn as a target and sampled with alpha = red
                // read alpha 1 through the target's identity view (solid glyph
                // boxes on the legal and load screens).
                let wanted = vk::ComponentMapping {
                    r: swizzle(model.desc.select[0]),
                    g: swizzle(model.desc.select[1]),
                    b: swizzle(model.desc.select[2]),
                    a: swizzle(model.desc.select[3]),
                };
                if !storage && !same_mapping(e.image.components, wanted) {
                    let fits = |v: &GpuImage| {
                        v.format == model.format && same_mapping(v.components, wanted)
                    };
                    if e.image.swizzled.is_none() {
                        match runner.make_swizzled(&e.image, model.format, wanted) {
                            Ok(v) => e.image.swizzled = Some(Box::new(v)),
                            Err(err) => {
                                log_swizzle_miss(&format!("{base:#x} {:?}: {err}", model.format))
                            }
                        }
                    }
                    if e.image.swizzled.as_deref().is_some_and(fits) {
                        return Ok(self.textures[&wk]
                            .image
                            .swizzled
                            .as_deref()
                            .expect("checked above"));
                    }
                    log_swizzle_miss(&format!(
                        "{base:#x} {:?}: a view in another swizzle is already made",
                        model.format
                    ));
                }
                if e.image.format != model.format {
                    if e.image.twin.is_none() {
                        e.image.twin = Some(Box::new(runner.make_twin(&e.image)?));
                    }
                    return Ok(self.textures[&wk]
                        .image
                        .twin
                        .as_deref()
                        .expect("made above"));
                }
                return Ok(&self.textures[&wk].image);
            }
            // If a depth target was already flushed out of `late_write_backs`
            // (so `in_wb=false`), still reuse its live depth-aspect view when
            // sampled as R32_SFLOAT (bpe 4) or R16_UNORM (bpe 2).
            if !storage && let Some(dk) = self.depth_alias_key(&model.desc) {
                let slot = self.textures[&dk].slot;
                self.clean_skips += 1;
                self.evictor.on_gpu_read(slot, self.clock_sec);
                return Ok(&self.textures[&dk].image);
            }
            // A 1-mip RT/UAV at `base` (or any mip level of `model`) sampled as
            // a full N-mip chain: copy matching 1-mip write-backs directly on
            // the GPU into the cached (or newly created) multi-mip image instead
            // of flushing to CPU and re-uploading the whole chain.
            if allow_async && model.first_level == 0 && model.levels > 1 {
                let mut mip_copies: Vec<(u32, TextureKey, u64)> = Vec::new();
                for lvl in 0..model.levels {
                    let (lw, lh) = level_extent(model.desc.width, model.desc.height, lvl);
                    let Some(lo_off) = model.level_offset(lvl).ok() else {
                        continue;
                    };
                    let lvl_base = base.saturating_add(lo_off as u64);
                    if let Some((wb_key, wb_gen)) = self
                        .late_write_backs
                        .iter()
                        .find(|w| {
                            (w.base == lvl_base && !same_resource(&w.key, &k)
                                || key_levels(&w.key) == (lvl, lvl) && same_resource(&w.key, &k))
                                && w.depth.is_none()
                                && w.key != k
                                && self.textures.get(&w.key).is_some_and(|src| {
                                    src.pending.is_none()
                                        && src.image.mips == 1
                                        && src.image.width == lw
                                        && src.image.height == lh
                                        && crate::images::formats_copy_compatible(
                                            src.image.format,
                                            model.format,
                                        )
                                        && src.image.shape.layers() == model.shape.layers()
                                })
                        })
                        .map(|w| (w.key, w.epoch))
                    {
                        mip_copies.push((lvl, wb_key, wb_gen));
                    }
                }
                own_levels = mip_copies.iter().map(|c| c.1).collect();
                // Another view of this resource written since, not one level
                // alone: the copies below would not bring it in.
                let others = self.late_write_backs.iter().any(|w| {
                    w.key != k
                        && same_resource(&w.key, &k)
                        && self
                            .textures
                            .get(&k)
                            .is_none_or(|e| w.epoch > e.wb_synced_gen)
                        && !mip_copies.iter().any(|&(_, mk, _)| mk == w.key)
                });
                // The title wrote the chain's memory since: levels no copy
                // brings in are taken from there, below.
                if !mip_copies.is_empty() {
                    self.apply_dirty_log();
                }
                let rewritten = mip_copies.len() as u32 != model.levels
                    && self.textures.get(&k).is_some_and(|e| e.dirty);
                if !mip_copies.is_empty() && !others && !rewritten {
                    let layers = model.shape.layers();
                    let max_copied_gen = mip_copies.iter().map(|&(_, _, g)| g).max().unwrap_or(0);
                    if let Some(dst) = self.textures.get(&k) {
                        // Only the levels drawn since the chain last took
                        // its write-backs (every one up to `wb_synced_gen`
                        // is in it). Copying all of them on each read made
                        // a mip chain drawn level by level, each level read
                        // back as the chain, cost a copy per level per
                        // level (run G65: 5.7 s of 9 s of GPU time).
                        let synced = dst.wb_synced_gen;
                        let mut all_ok = true;
                        for &(lvl, wb_key, _) in mip_copies.iter().filter(|&&(_, _, g)| g > synced)
                        {
                            let ok = if let (Some(src), Some(dst)) =
                                (self.textures.get(&wb_key), self.textures.get(&k))
                            {
                                dst.pending.is_none()
                                    && runner
                                        .deferrable(|| {
                                            let _gpu_label = crate::gpu_times::label_named(
                                                "copy: mips into cached chain",
                                            );
                                            runner.copy_image_subresource(
                                                &src.image, 0, 0, &dst.image, lvl, 0, layers,
                                            )
                                        })
                                        .is_ok()
                            } else {
                                false
                            };
                            if !ok {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok {
                            let e = self.textures.get_mut(&k).expect("present");
                            e.dirty = false;
                            e.wb_synced_gen = e.wb_synced_gen.max(max_copied_gen);
                            let slot = e.slot;
                            self.clean_skips += 1;
                            self.evictor.on_gpu_read(slot, self.clock_sec);
                            return Ok(&self.textures[&k].image);
                        }
                    } else if self.title_paths {
                        let tight = model.reach(footprint);
                        // Every level comes from a copy: one that does not
                        // is in title memory, which this image never reads.
                        let whole = mip_copies.len() as u32 == model.levels;
                        let all_overlaps_covered = whole
                            && self.late_write_backs.iter().all(|w| {
                                !w.conflicts(&k, base, footprint, tight)
                                    || mip_copies.iter().any(|&(_, wk, _)| wk == w.key)
                            });
                        if all_overlaps_covered
                            && let Ok(new_img) = runner.create_image(&ImageSpec {
                                format: model.format,
                                width: model.desc.width,
                                height: model.desc.height,
                                shape: model.shape,
                                mips: model.levels,
                                storage: false,
                                components: vk::ComponentMapping {
                                    r: swizzle(model.desc.select[0]),
                                    g: swizzle(model.desc.select[1]),
                                    b: swizzle(model.desc.select[2]),
                                    a: swizzle(model.desc.select[3]),
                                },
                            })
                        {
                            let mut all_ok = true;
                            for &(lvl, wb_key, _) in &mip_copies {
                                let ok = self.textures.get(&wb_key).is_some_and(|src| {
                                    runner
                                        .deferrable(|| {
                                            let _gpu_label = crate::gpu_times::label_named(
                                                "copy: mips into new chain",
                                            );
                                            runner.copy_image_subresource(
                                                &src.image, 0, 0, &new_img, lvl, 0, layers,
                                            )
                                        })
                                        .is_ok()
                                });
                                if !ok {
                                    all_ok = false;
                                    break;
                                }
                            }
                            if all_ok {
                                let slot = self.next_slot;
                                self.next_slot += 1;
                                self.drop_replaced(runner, k);
                                self.key_by_slot.insert(slot, k);
                                self.index_texture(k, base, footprint);
                                self.textures.insert(
                                    k,
                                    Entry {
                                        image: new_img,
                                        hash: 0,
                                        chunk_hashes: Vec::new(),
                                        reuploads: 0,
                                        base_address: base,
                                        footprint: footprint as usize,
                                        tight_len: tight,
                                        dirty: false,
                                        clean_epoch: 0,
                                        watch: None,
                                        wb_synced_gen: max_copied_gen,
                                        written_gen: 0,
                                        pending: None,
                                        raw_mirror: None,
                                        skipped: 0,
                                        watch_epoch: 0,
                                        copied_layout: None,
                                        slot,
                                    },
                                );
                                self.clean_skips += 1;
                                self.evictor.on_gpu_read(slot, self.clock_sec);
                                return Ok(&self.textures[&k].image);
                            }
                            runner.destroy_image(new_img);
                        }
                    }
                }
            }
        }
        if !self.late_write_backs.is_empty() {
            self.apply_dirty_log();
        }
        if !self.late_write_backs.is_empty() {
            // Title memory this read covers may be owed an image's bytes.
            // The image under this same T# is current itself, unless it is
            // made again (needed as storage now).
            let model = Self::model(&words, depth)?;
            // A storage bind of a format the GPU cannot store to (BC7 and
            // the other block formats: no STORAGE_IMAGE feature) ends in
            // "store to" below and binds a placeholder anyway: fail before
            // paying the owed bytes with a GPU read-back (run G85: BC7
            // 32x32 storage reads paid every frame).
            if storage
                && depth.is_none()
                && !self.textures.get(&k).is_some_and(|e| e.image.storage)
                && !Self::block_storable(runner, &model)
                && !runner.format_supports(
                    model.format,
                    vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE,
                )
                && !(model.format == vk::Format::E5B9G9R9_UFLOAT_PACK32
                    && runner.format_supports(
                        vk::Format::R16G16B16A16_SFLOAT,
                        vk::FormatFeatureFlags::SAMPLED_IMAGE
                            | vk::FormatFeatureFlags::STORAGE_IMAGE,
                    ))
            {
                return Err(TextureError::Unsupported {
                    format: model.format,
                    what: "store to",
                });
            }
            let keep = self
                .textures
                .get(&k)
                .is_some_and(|e| e.image.storage || !storage)
                .then_some(k);
            let (fb, fl) = (model.desc.base_address, self.span(&model)? as u64);
            let ft = model.reach(fl);
            let mut paid_note: Option<((u32, u32, u32, u32, bool), String)> = None;
            if let Some(w) = self.late_wb_over(fb, fl.max(ft)).find(|w| {
                w.overlaps_tex(fb, fl, ft) && !levels_apart(&w.key, &k) && Some(w.key) != keep
            }) {
                // Which reads cost a CPU round trip (first few kinds only;
                // logged below only when no GPU copy stood in for it).
                let img = self.textures.get(&w.key).map(|e| {
                    (
                        e.image.width,
                        e.image.height,
                        e.image.format,
                        e.pending.is_some(),
                        e.image.mips,
                    )
                });
                let kind = (
                    u32::from(model.desc.format),
                    model.desc.width,
                    u32::from(model.desc.sw_mode),
                    img.map_or(0, |i| i.2.as_raw() as u32),
                    storage,
                );
                let seen = PAID_SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 48 && !seen.contains(&kind) {
                    paid_note = Some((
                        kind,
                        format!(
                            "[strata-gpu] write-back paid for a read: read fmt {} ({:?}, {} levels) {}x{} sw {} at {fb:#x}+{fl:#x} storage={storage} depth={:?}; owed image (w, h, format, pending, mips) {:?} at {:#x}+{:#x} depth={:?}",
                            model.desc.format,
                            model.format,
                            model.levels,
                            model.desc.width,
                            model.desc.height,
                            model.desc.sw_mode,
                            depth.is_some(),
                            img,
                            w.base,
                            w.len,
                            w.depth.is_some()
                        ),
                    ));
                }
            }
            let has_overlap = self.late_wb_over(fb, fl.max(ft)).any(|w| {
                w.overlaps_tex(fb, fl, ft) && !levels_apart(&w.key, &k) && Some(w.key) != keep
            });
            if has_overlap {
                let t_ovl = crate::tick::Tick::now();
                let slices = self.owed_slices(&k, &model, fb, fl, ft, keep);
                if self.copy_slices(runner, k, storage, &slices)? {
                    bind_stats::slice_copied();
                    bind_stats::add_phase(2, t_ovl.elapsed().as_micros() as u64);
                    self.clean_skips += 1;
                    let slot = self.textures[&k].slot;
                    self.evictor.on_gpu_read(slot, self.clock_sec);
                    return Ok(&self.textures[&k].image);
                }
                let mut gpu_copied = false;
                if self.title_paths
                    && let Some((wb_key, wb_epoch, cross_aspect)) =
                        self.late_write_backs.iter().find_map(|w| {
                            if w.base != fb || Some(w.key) == keep {
                                return None;
                            }
                            let src = self.textures.get(&w.key)?;
                            if src.pending.is_some()
                                || src.image.mips < 1
                                // Levels the copy would leave out, or
                                // another view's levels.
                                || (depth.is_none()
                                    && w.depth.is_none()
                                    && (key_levels(&w.key).0 != model.first_level
                                        || src.image.mips < model.levels))
                                || (src.image.width, src.image.height)
                                    != level_extent(
                                        model.desc.width,
                                        model.desc.height,
                                        model.first_level,
                                    )
                            {
                                return None;
                            }
                            if w.depth.is_some() == depth.is_some() {
                                // The drawn image must hold every layer
                                // the read sees (an array read as fewer
                                // slices copies the first ones).
                                (std::mem::discriminant(&src.image.shape)
                                    == std::mem::discriminant(&model.shape)
                                    && src.image.shape.layers() >= model.shape.layers()
                                    && crate::images::formats_copy_compatible(
                                        src.image.format,
                                        model.format,
                                    ))
                                .then_some((w.key, w.epoch, false))
                            } else {
                                crate::images::formats_cross_aspect_compatible(
                                    src.image.format,
                                    model.format,
                                )
                                .map(|_| (w.key, w.epoch, true))
                            }
                        })
                {
                    let has_other_overlap = self.late_write_backs.iter().any(|w| {
                        w.overlaps_tex(fb, fl, ft)
                            && !levels_apart(&w.key, &k)
                            && Some(w.key) != keep
                            && w.key != wb_key
                    });
                    if let (Some(src), Some(dst)) =
                        (self.textures.get(&wb_key), self.textures.get(&k))
                        && dst.pending.is_none()
                        && (dst.image.storage || !storage)
                    {
                        let copy_ok = if dst.wb_synced_gen >= wb_epoch && wb_epoch != 0 {
                            true
                        } else {
                            if crate::gpu_times::enabled() {
                                static SEEN: std::sync::Mutex<Vec<(i32, i32, u32, u32)>> =
                                    std::sync::Mutex::new(Vec::new());
                                let kind = (
                                    src.image.format.as_raw(),
                                    dst.image.format.as_raw(),
                                    src.image.width,
                                    dst.image.mips,
                                );
                                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                                if seen.len() < 24 && !seen.contains(&kind) {
                                    seen.push(kind);
                                    let ws = self
                                        .late_write_backs
                                        .iter()
                                        .find(|w| w.key == wb_key)
                                        .map(|w| w.words);
                                    let differ: Vec<usize> = ws
                                        .map(|a| (0..8).filter(|&i| a[i] != words[i]).collect())
                                        .unwrap_or_default();
                                    eprintln!(
                                        "[strata-gpu] alias copy into cached: {:?} {}x{} mips {} storage={} -> {:?} mips {} storage={} (read storage={storage}, cross={cross_aspect}); T# words differ at {differ:?}: drawn {ws:x?} read {words:x?}",
                                        src.image.format,
                                        src.image.width,
                                        src.image.height,
                                        src.image.mips,
                                        src.image.storage,
                                        dst.image.format,
                                        dst.image.mips,
                                        dst.image.storage,
                                    );
                                }
                            }
                            if cross_aspect {
                                let layers = src.image.shape.layers().min(dst.image.shape.layers());
                                runner
                                    .deferrable(|| {
                                        runner
                                            .copy_image_cross_aspect(&src.image, &dst.image, layers)
                                    })
                                    .is_ok()
                            } else {
                                let copy_mips = src.image.mips.min(dst.image.mips);
                                (0..copy_mips).all(|mip| {
                                    runner
                                        .deferrable(|| {
                                            let _gpu_label = crate::gpu_times::label_named(
                                                "copy: alias into cached",
                                            );
                                            runner.copy_image_subresource(
                                                &src.image,
                                                mip,
                                                0,
                                                &dst.image,
                                                mip,
                                                0,
                                                src.image
                                                    .shape
                                                    .layers()
                                                    .min(dst.image.shape.layers()),
                                            )
                                        })
                                        .is_ok()
                                })
                            }
                        };
                        if copy_ok {
                            // Keep `wb_key` in `late_write_backs`! The GPU copy
                            // only refreshed this alias view `k`; `wb_key` is
                            // still owed to title memory (and other aspects,
                            // mips, layers, or CPU/copy reads).
                            gpu_copied = !has_other_overlap;
                            if let Some(dst_mut) = self.textures.get_mut(&k) {
                                dst_mut.dirty = false;
                                dst_mut.wb_synced_gen = dst_mut.wb_synced_gen.max(wb_epoch);
                                let slot = dst_mut.slot;
                                self.evictor.on_gpu_read(slot, self.clock_sec);
                            }
                        }
                    } else if self.textures.get(&wb_key).is_some()
                        && let Ok(new_img) = runner.create_image(&ImageSpec {
                            format: if model.format == vk::Format::E5B9G9R9_UFLOAT_PACK32 && storage
                            {
                                vk::Format::R16G16B16A16_SFLOAT
                            } else {
                                model.format
                            },
                            width: model.desc.width,
                            height: model.desc.height,
                            shape: model.shape,
                            mips: model.levels,
                            storage: storage && depth.is_none(),
                            components: if depth.is_some() {
                                vk::ComponentMapping::default()
                            } else {
                                vk::ComponentMapping {
                                    r: swizzle(model.desc.select[0]),
                                    g: swizzle(model.desc.select[1]),
                                    b: swizzle(model.desc.select[2]),
                                    a: swizzle(model.desc.select[3]),
                                }
                            },
                        })
                    {
                        let copy_ok = {
                            let src = &self.textures[&wb_key];
                            if cross_aspect {
                                let layers = src.image.shape.layers().min(new_img.shape.layers());
                                runner
                                    .deferrable(|| {
                                        runner.copy_image_cross_aspect(&src.image, &new_img, layers)
                                    })
                                    .is_ok()
                            } else {
                                let copy_mips = src.image.mips.min(new_img.mips);
                                (0..copy_mips).all(|mip| {
                                    runner
                                        .deferrable(|| {
                                            let _gpu_label = crate::gpu_times::label_named(
                                                "copy: alias into new",
                                            );
                                            runner.copy_image_subresource(
                                                &src.image,
                                                mip,
                                                0,
                                                &new_img,
                                                mip,
                                                0,
                                                src.image
                                                    .shape
                                                    .layers()
                                                    .min(new_img.shape.layers()),
                                            )
                                        })
                                        .is_ok()
                                })
                            }
                        };
                        if copy_ok {
                            self.drop_replaced(runner, k);
                            let slot = self.next_slot;
                            self.next_slot += 1;
                            self.key_by_slot.insert(slot, k);
                            self.index_texture(k, fb, fl);
                            self.textures.insert(
                                k,
                                Entry {
                                    image: new_img,
                                    hash: 0,
                                    chunk_hashes: Vec::new(),
                                    reuploads: 0,
                                    base_address: fb,
                                    footprint: fl as usize,
                                    tight_len: ft,
                                    dirty: false,
                                    clean_epoch: self.bind_epoch,
                                    watch: None,
                                    wb_synced_gen: wb_epoch,
                                    written_gen: 0,
                                    pending: None,
                                    raw_mirror: None,
                                    skipped: 0,
                                    watch_epoch: 0,
                                    copied_layout: None,
                                    slot,
                                },
                            );
                            // Keep `wb_key` in `late_write_backs`: the alias
                            // copy only populated `k`, not title memory or
                            // other overlapping views/aspects/mips.
                            if !has_other_overlap {
                                self.clean_skips += 1;
                                self.evictor.on_gpu_read(slot, self.clock_sec);
                                return Ok(&self.textures[&k].image);
                            }
                            gpu_copied = false;
                        } else {
                            runner.destroy_image(new_img);
                        }
                    }
                }
                if !gpu_copied && self.title_paths && alias_write_back_dropped() {
                    // Owed images over this memory that are another resource
                    // (another base, size or texel size): the memory was given to
                    // the resource read now, and an aliased placed resource's
                    // contents are undefined until written (D3D12). Their debt is
                    // dropped, not paid by a GPU read-back and a wait (run G57:
                    // ~17% of the replay thread). The images stay cached under
                    // their own T#.
                    let other = |w: &LateWriteBack| {
                        w.overlaps_tex(fb, fl, ft)
                            && Some(w.key) != keep
                            && !same_resource(&w.key, &k)
                            && !own_levels.contains(&w.key)
                            // Slices of the array read here, not another's.
                            && !slices.of.iter().any(|s| s.key == w.key)
                            && (w.base != fb
                                // A depth target over a colour one's memory
                                // (or the reverse) is another resource even
                                // at equal texel bytes (D32_S8 and RGBA16 at
                                // 1280x720 were paid each read: run G85).
                                || w.depth.is_some() != depth.is_some()
                                || self.textures.get(&w.key).is_none_or(|src| {
                                    src.image.width != model.desc.width
                                        || src.image.height != model.desc.height
                                        || crate::images::element_bytes(src.image.format)
                                            != crate::images::element_bytes(model.format)
                                }))
                    };
                    let before = self.late_write_backs.len();
                    let kept: Vec<LateWriteBack> = std::mem::take(&mut self.late_write_backs)
                        .into_iter()
                        .filter(|w| !other(w))
                        .collect();
                    let dropped = before - kept.len();
                    self.late_write_backs = kept;
                    if dropped > 0 {
                        self.sync_late_wb_len();
                        bind_stats::alias_dropped(dropped as u64);
                        if !own_levels.is_empty() {
                            // Only the others kept this chain's own levels
                            // from being copied in above.
                            return self.entry_with(
                                runner,
                                words,
                                storage,
                                depth,
                                read,
                                allow_async,
                            );
                        }
                    }
                    gpu_copied = !self.late_write_backs.iter().any(|w| {
                        w.overlaps_tex(fb, fl, ft)
                            && !levels_apart(&w.key, &k)
                            && Some(w.key) != keep
                    });
                }
                if !gpu_copied && !storage && depth.is_none() {
                    match self.try_land_alias_gpu(runner, k, &model, fb, fl, ft, keep) {
                        Ok(()) => gpu_copied = true,
                        Err(why) => {
                            if let Some((_, note)) = &mut paid_note {
                                note.push_str("; not on the GPU: ");
                                note.push_str(why);
                            }
                        }
                    }
                }
                if !gpu_copied {
                    if let Some((kind, note)) = paid_note.take() {
                        let mut seen = PAID_SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 48 && !seen.contains(&kind) {
                            seen.push(kind);
                            eprintln!("{note}");
                        }
                    }
                    let t_wb = crate::tick::Tick::now();
                    self.flush_write_backs_over_tex(runner, &k, fb, fl, ft, keep)?;
                    bind_stats::wb_flush(t_wb.elapsed());
                }
                bind_stats::add_phase(2, t_ovl.elapsed().as_micros() as u64);
            }
        }
        let t_dirty = crate::tick::Tick::now();
        self.apply_dirty_log();
        bind_stats::add_phase(0, t_dirty.elapsed().as_micros() as u64);
        // Whoever reaches the image now needs the upload done.
        self.settle_entry(runner, k)?;

        // GPU-authoritative fast path: a render target or storage image with a
        // deferred write-back is already current in VRAM under its own T# key.
        if let Some(e) = self.textures.get(&k)
            && (e.image.storage || !storage)
            && self.late_wb_keys.contains(&k)
        {
            self.clean_skips += 1;
            self.evictor.on_gpu_read(e.slot, self.clock_sec);
            return Ok(&self.textures[&k].image);
        }

        // GPU-resident depth targets stay authoritative in VRAM while deferred
        // write-backs are active and no CPU/GPU write dirtied them.
        if depth.is_some()
            && self.late_write_io.is_some()
            && let Some(e) = self.textures.get(&k)
            && e.pending.is_none()
            && !e.dirty
        {
            self.clean_skips += 1;
            self.evictor.on_gpu_read(e.slot, self.clock_sec);
            return Ok(&self.textures[&k].image);
        }

        // Fast path: a cached entry in write-watched memory that no logged
        // write touched is unchanged: skip reading and hashing title memory.
        if self.dirty.is_some()
            && let Some(e) = self.textures.get(&k)
            && crate::dirty_log::is_watched(e.base_address, e.footprint as u64)
            && !e.dirty
            && (e.image.storage || !storage)
        {
            if e.footprint >= 1_000_000 && Self::trace_tex_slot() {
                eprintln!(
                    "[TRACE_TEX] clean_skip va={:#x} footprint={} watched=true dirty={} reuse_storage={}",
                    e.base_address, e.footprint, e.dirty, e.image.storage
                );
            }
            self.clean_skips += 1;
            self.evictor.on_gpu_read(e.slot, self.clock_sec);
            return Ok(&self.textures[&k].image);
        }

        let model = Self::model(&words, depth)?;
        let d = model.desc;
        let [max_2d, max_3d, max_cube, max_layers] = runner.image_limits;
        let (w, h) = level_extent(d.width, d.height, model.first_level);
        let fits = match model.shape {
            ImageShape::D3 { depth } => w.max(h).max(depth >> model.first_level) <= max_3d,
            ImageShape::Cube { .. } => {
                w == h && w <= max_cube && model.shape.layers() <= max_layers
            }
            ImageShape::D2 { layers } => w.max(h) <= max_2d && layers <= max_layers,
        };
        if !fits {
            return Err(TextureError::Unsupported {
                format: model.format,
                what: "fit the dimensions of",
            });
        }
        // Watched and indexed whole, so the rest is seen to arrive.
        let footprint = self.span(&model)?;
        let skipped = match PRESENT.get() {
            Some(present) if !storage && depth.is_none() => model.absent_levels(present),
            _ => 0,
        };
        let model = SurfaceModel {
            first_level: model.first_level + skipped,
            levels: model.levels - skipped,
            ..model
        };
        let read_len = if skipped == 0 {
            footprint
        } else {
            note_absent_levels(&words, skipped, model.levels);
            self.span(&model)?
        };
        let reuse = match self.textures.get(&k) {
            Some(e) => (e.image.storage || !storage) && (storage || e.skipped == skipped),
            None => false,
        };
        let prepared = if depth.is_none() {
            self.take_prepared(k, d.base_address, footprint)
                .filter(|_| skipped == 0)
        } else {
            None
        };
        // Unchanged since it was checked (no write to its blocks, no GPU store that may have
        // reached it): used as it is, without reading it (run 135: re-reading 14 MB textures at
        // every bind took 8 s of every 10 s after the menu). Untracked raw-pointer shader stores
        // (`global_store`/`flat_store`) write to buffers, not tiled sampled textures; legitimate
        // texture writes (RT/depth/UAV, CopyTextureRegion/CopyTiles/Resolve, tracked stored_buffers
        // V#s, and CPU writes) already invalidate via `e.dirty`, `e.pending`, or the page-watch
        // token.
        let watch = (reuse && depth.is_none() && prepared.is_none())
            .then(|| WATCH.get().copied())
            .flatten();
        if let Some(w) = watch
            && let Some(e) = self.textures.get(&k)
            && let Some((token, _stores)) = e.watch
            && !e.dirty
            && e.pending.is_none()
            && (w.token)(d.base_address, footprint as u64) == Some(token)
        {
            let slot = e.slot;
            self.clean_skips += 1;
            bind_stats::watched_clean();
            self.evictor.on_gpu_read(slot, self.clock_sec);
            return Ok(&self.textures[&k].image);
        }
        let mut watch_written = false;
        if watch.is_some()
            && let Some(e) = self.textures.get(&k)
        {
            let why = match e.watch {
                None => 0,
                Some(_) if e.dirty => 1,
                Some(_) => {
                    watch_written = true;
                    3
                }
            };
            bind_stats::not_clean(why);
        }
        // (Bytes read ahead may be from before the landing.)
        let prepared = match self.wait_landed(runner, d.base_address, read_len as u64)? {
            true => None,
            false => prepared,
        };
        // Watched before it is read: a write while it is read counts.
        let stores_before = crate::dirty_log::gpu_raw_stores();
        let armed = watch.and_then(|w| (w.arm)(d.base_address, footprint as u64));
        let read_started = crate::tick::Tick::now();
        let prepared_hash = prepared.as_ref().map(|p| p.hash);
        let src = match prepared {
            Some(p) => {
                self.prefetch_hits += 1;
                p.src
            }
            None => read(d.base_address, read_len).ok_or(TextureError::Read {
                addr: d.base_address,
                len: read_len,
            })?,
        };
        bind_stats::read(reuse, footprint, read_started.elapsed());
        // Large re-binds check for changes per chunk instead,
        // except when a video/lock watch already confirmed a full-frame CPU
        // rewrite (e.g. Bink video planes), where chunk-hashing and VRAM
        // raw_mirror reallocation are pure overhead.
        let gpu_check = reuse
            && !watch_written
            && skipped == 0
            // (In the console's layout the parts that changed go up alone, which
            // pays sooner: `crate::texture_parts`.)
            && footprint
                >= if model.resource_mips != 0 && model.desc.sw_mode != 0 {
                    self.gpu_hash_min.min(1 << 20).max(self.gpu_hash_min / 8)
                } else {
                    self.gpu_hash_min
                }
            && footprint.is_multiple_of(CHUNK_BYTES)
            && prepared_hash.is_none();
        if footprint >= 1_000_000 && Self::trace_tex_enabled() {
            static BIND_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static NZ_LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            static SAMPLED_LOGGED: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            let call_idx = BIND_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let nz = src.iter().step_by(4096).filter(|&&b| b != 0).count();
            let log_nz = nz > 0
                && NZ_LOGGED
                    .try_update(
                        std::sync::atomic::Ordering::Relaxed,
                        std::sync::atomic::Ordering::Relaxed,
                        |n| (n < 30).then_some(n + 1),
                    )
                    .is_ok();
            let log_sampled = (call_idx < 15 || call_idx.is_multiple_of(200))
                && SAMPLED_LOGGED
                    .try_update(
                        std::sync::atomic::Ordering::Relaxed,
                        std::sync::atomic::Ordering::Relaxed,
                        |n| (n < 60).then_some(n + 1),
                    )
                    .is_ok();
            if log_nz || log_sampled {
                eprintln!(
                    "[TRACE_TEX] bind#{call_idx} va={:#x} {}x{} fmt={:?} sw={} footprint={} reuse={} gpu_check={} nz_samples={}",
                    d.base_address,
                    d.width,
                    d.height,
                    model.format,
                    d.sw_mode,
                    footprint,
                    reuse,
                    gpu_check,
                    nz
                );
            }
        }
        let hash = match prepared_hash {
            Some(hash) => hash,
            None if gpu_check || watch_written => 0,
            None if src.len() >= 65_536 => {
                let d = crate::texstore::aes_ni_texture_digest(&src);
                (d as u64) ^ ((d >> 64) as u64)
            }
            None => fnv(&src),
        };

        if !reuse && let Some(old) = self.textures.remove(&k) {
            self.unindex_texture(k, old.base_address);
            // Needed as storage now: made again with STORAGE usage below.
            self.destroy_entry(runner, old);
        }
        if reuse {
            let mut e = self.textures.remove(&k).expect("present");
            let refresh_started = crate::tick::Tick::now();
            let eff_hash = if watch_written && hash == 0 {
                e.hash.wrapping_add(1).max(1)
            } else {
                hash
            };
            let result = self.refresh(runner, &mut e, &model, &src, eff_hash, gpu_check);
            bind_stats::refreshed(gpu_check, refresh_started.elapsed());
            e.watch = armed.map(|t| (t, stores_before));
            if let Err(error) = result {
                self.forget_write_back_key(k);
                self.destroy_entry(runner, e);
                return Err(error);
            }
            e.dirty = false;
            e.wb_synced_gen = 0;
            let slot = e.slot;
            self.index_texture(k, d.base_address, footprint as u64);
            self.textures.insert(k, e);
            self.evictor.on_gpu_read(slot, self.clock_sec);
            return Ok(&self.textures[&k].image);
        }

        let need = match (depth, storage) {
            (Some(_), _) => vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
            // Stored to through its blocks' uncompressed views.
            (None, true) if Self::block_storable(runner, &model) => {
                vk::FormatFeatureFlags::SAMPLED_IMAGE
            }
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
        if std::env::var("STRATA_TRACE_UI_TEX").is_ok_and(|v| v == "1") {
            static UI_SEEN: std::sync::Mutex<Vec<(u32, u32, u16, u8, u32, bool)>> =
                std::sync::Mutex::new(Vec::new());
            let key_ui = (
                d.width,
                d.height,
                d.format,
                d.sw_mode,
                model.resource_mips,
                model.console_layout().is_some(),
            );
            if let Ok(mut seen) = UI_SEEN.lock()
                && seen.len() < 60
                && !seen.contains(&key_ui)
            {
                seen.push(key_ui);
                eprintln!(
                    "[TRACE_UI_TEX] {}x{} fmt={} ({:?}) sw={} res_mips={} console_layout={} levels={} base_lvl={} select={:?}",
                    d.width,
                    d.height,
                    d.format,
                    model.format,
                    d.sw_mode,
                    model.resource_mips,
                    key_ui.5,
                    model.levels,
                    model.first_level,
                    d.select,
                );
            }
        }
        // A storage-capable image has identity views only (Vulkan forbids a swizzled storage view),
        // so a sampled T# whose dst_sel is not the identity must not be made storage-capable on
        // speculation: the R8 glyph atlas (sel [0,0,0,X], alpha = red, linear, one mip) read alpha
        // 1 through the identity view, and every glyph from it drew as a solid box (legal and load
        // screens, G128–G139).
        let img_storage = storage
            || (self.title_paths
                && depth.is_none()
                && same_mapping(components, vk::ComponentMapping::default())
                && model.desc.sw_mode == 0
                && model.levels == 1
                && runner.format_supports(host_format, vk::FormatFeatureFlags::STORAGE_IMAGE));
        if depth.is_none()
            && host_format == vk::Format::R32_SFLOAT
            && self.textures.values().any(|e| {
                e.base_address == model.desc.base_address && is_depth_stencil(e.image.format)
            })
        {
            static SEEN_DEPTH_R32: std::sync::OnceLock<
                std::sync::Mutex<std::collections::HashSet<(u64, bool, bool)>>,
            > = std::sync::OnceLock::new();
            let base_va = model.desc.base_address;
            let in_wb = self.late_write_backs.iter().any(|wb| wb.base == base_va);
            if SEEN_DEPTH_R32
                .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((base_va, storage, in_wb))
            {
                eprintln!(
                    "[strata-gpu] DEPTH_R32_MISS base={base_va:#x} {w}x{h} fmt={} bpe={} storage={storage} allow_async={allow_async} in_wb={in_wb} mips={}",
                    model.desc.format, model.bpe, model.levels
                );
            }
        }
        let image = match runner.create_image(&ImageSpec {
            format: host_format,
            width: w,
            height: h,
            shape,
            mips: model.levels,
            storage: img_storage,
            components,
        }) {
            Ok(img) => img,
            Err(error) => {
                self.forget_write_back_key(k);
                return Err(error.into());
            }
        };
        let mut pending = None;
        // In the title's run the copy goes into the draw's own command buffer
        // ahead of it. On its own it let the draws until then read a
        // placeholder of zeros: every texture past 1 MiB, black at first.
        let async_ok = (!self.title_paths || upload_behind())
            && host_format == model.format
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
            match self.detile_or_store(&model, &src).map(|tight| {
                runner.upload_image_levels_async(&image, &model.host_tight(tight), model.block)
            }) {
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
            && let Err(e) = self.fill(runner, &image, &model, &src, false)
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
        self.index_texture(k, d.base_address, footprint as u64);
        self.textures.insert(
            k,
            Entry {
                image,
                hash: if hash == 0 { fnv(&src) } else { hash },
                chunk_hashes: Vec::new(),
                watch: armed.map(|t| (t, stores_before)),
                wb_synced_gen: 0,
                written_gen: 0,
                raw_mirror: None,
                reuploads: 0,
                base_address: d.base_address,
                footprint,
                tight_len: model.reach(footprint as u64),
                dirty: false,
                clean_epoch: 0,
                slot,
                pending,
                skipped,
                watch_epoch: 0,
                copied_layout: None,
            },
        );
        Ok(&self.textures[&k].image)
    }

    /// Brings a cached entry up to date with `src` (re-bind). With
    /// `gpu_check`, the change test runs per 64-byte chunk and a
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
        let _gpu_label = crate::gpu_times::label_named("texture refresh");
        let chunks = src.len() / CHUNK_BYTES;
        let flags = if gpu_check && e.chunk_hashes.len() == chunks {
            // On the CPU: asking the card waited for all the work before, 17 ms
            // a texture in run G320, for a millisecond of hashing.
            let now = crate::simd::chunk_hashes(src);
            let flags = now
                .iter()
                .zip(&e.chunk_hashes)
                .map(|(a, b)| u32::from(a != b))
                .collect::<Vec<u32>>();
            e.chunk_hashes = now;
            Some(flags)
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
                    e.chunk_hashes = crate::simd::chunk_hashes(src);
                } else {
                    // Those of the bytes before: a block that later went back
                    // to them would count as unchanged, and stay as it is now.
                    e.chunk_hashes.clear();
                }
                (h != e.hash, h)
            }
        };
        if src.len() >= 1_000_000 && Self::trace_tex_slot() {
            eprintln!(
                "[TRACE_TEX] refresh len={} changed={} gpu_check={} reuploads={}",
                src.len(),
                changed,
                gpu_check,
                e.reuploads
            );
        }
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
                        .deferrable(|| {
                            runner.patch_mirror_and_detile(
                                &e.image,
                                &mirror.0,
                                &writes,
                                jobs,
                                *tight_len,
                                model.block,
                            )
                        })
                        .is_ok())
                .then_some(())
            }
            _ => None,
        };
        let in_parts = patched.is_none()
            && jobs.is_none()
            && self.store.is_none()
            && e.raw_mirror.is_none()
            && e.image.format == model.format
            && matches!(e.image.shape, ImageShape::D2 { layers: 0 | 1 })
            && !is_depth_stencil(e.image.format)
            && matches!(model.repack(), Repack::None)
            && flags.as_ref().is_some_and(|f| {
                let extent = [model.desc.width, model.desc.height];
                let levels = (model.first_level, model.levels.min(e.image.mips));
                model
                    .console_layout()
                    .and_then(|l| crate::texture_parts::changed(&l, levels, extent, src, f))
                    .is_some_and(|(bytes, parts)| {
                        parts.is_empty()
                            || runner
                                .deferrable(|| runner.upload_image_parts(&e.image, &bytes, &parts))
                                .is_ok()
                    })
            });
        if patched.is_some() || in_parts {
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
                    let done = runner.deferrable(|| {
                        runner.patch_mirror_and_detile(
                            &e.image,
                            &mirror,
                            &[],
                            jobs,
                            *tight_len,
                            model.block,
                        )
                    });
                    match done {
                        Ok(()) => {
                            e.raw_mirror = Some(RawMirror(
                                mirror,
                                std::sync::Arc::new(MirrorJobs {
                                    jobs: jobs.clone(),
                                    tight_len: *tight_len,
                                    block: model.block,
                                }),
                            ));
                            self.gpu_detiles += 1;
                            self.uploads += 1;
                        }
                        Err(_) => {
                            runner.free_bda_buffer(mirror);
                            self.fill(runner, &e.image, model, src, true)?;
                        }
                    }
                }
                _ => self.fill(runner, &e.image, model, src, true)?,
            }
        }
        e.hash = new_hash;
        Ok(())
    }

    /// Uploads `src` (title-memory bytes) into `image`: from the texture
    /// store when it has the detiled levels, detiled on the GPU for large
    /// Morton surfaces, else detiled on the CPU (and stored).
    /// `refill`: the image already holds GPU contents; a depth/stencil
    /// image then keeps its stencil aspect, which title memory's depth
    /// plane does not carry ([`Repack::SplitStencil`]), instead of being
    /// zeroed under every draw that tests it.
    fn fill(
        &mut self,
        runner: &ComputeRunner,
        image: &GpuImage,
        model: &SurfaceModel,
        src: &[u8],
        refill: bool,
    ) -> Result<(), TextureError> {
        let _gpu_label = crate::gpu_times::label_named("texture fill");
        let t0 = crate::tick::Tick::now();
        // Fast path for single-mip, single-slice linear textures (e.g. Bink
        // 3840x2160 / 1920x1080 R8_UNORM video planes, which are 256-byte row
        // aligned and 64 KiB footprint padded): upload directly via
        // `buffer_row_length` without detile.slang or a VRAM tight BDA buffer.
        if image.format == model.format
            && model.desc.sw_mode == 0
            && model.first_level == 0 // level 0 is at the base address
            && model.levels <= 1
            && model.shape.layers() <= 1
            && model.desc.depth <= 1
            && model.block == 1
            // Title bytes as they are: an 8-bit integer mask, widened in the
            // host image, had the top quarter of its rows filled.
            && matches!(model.repack(), Repack::None)
        {
            let row_bytes = (model.desc.width as usize) * (model.bpe as usize);
            let pitch_bytes = if model.tight_rows {
                row_bytes
            } else {
                row_bytes.next_multiple_of(256)
            };
            let copy_bytes = pitch_bytes.saturating_mul(model.desc.height as usize);
            if pitch_bytes % (model.bpe as usize) == 0 && src.len() >= copy_bytes {
                let pitch_texels = (pitch_bytes / (model.bpe as usize)) as u32;
                let row_len = if pitch_texels == model.desc.width {
                    0
                } else {
                    pitch_texels
                };
                runner.deferrable(|| {
                    runner.upload_image_linear_pitched(image, &src[..copy_bytes], row_len, 1)
                })?;
                self.telemetry
                    .upload_latency
                    .record_us(t0.elapsed().as_micros() as u64);
                self.uploads += 1;
                return Ok(());
            }
        }
        if image.format == model.format
            && src.len() >= self.gpu_detile_min
            && let Some((jobs, tight_len)) = model.gpu_detile_jobs()
        {
            if runner
                .deferrable(|| {
                    runner.upload_image_detiled_gpu(image, src, &jobs, tight_len, model.block)
                })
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
        let mut tight = model.host_tight(self.detile_or_store(model, src)?);
        if image.format != model.format {
            tight = rgb9e5_to_rgba16(&tight);
        }
        self.telemetry
            .detile_latency
            .record_us(t0.elapsed().as_micros() as u64);
        let up_t0 = crate::tick::Tick::now();
        let keep_stencil = refill && matches!(model.repack(), Repack::SplitStencil);
        if keep_stencil {
            runner.deferrable(|| runner.upload_depth_keep_stencil(image, &tight, model.block))?;
        } else {
            runner.deferrable(|| runner.upload_image_levels(image, &tight, model.block))?;
        }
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

    /// Fast GPU-to-GPU image copy when `src_va` is an actively GPU-written
    /// texture (`late_write_backs`) and `dst_va` is a live GPU-resident texture
    /// with matching `(width, height)` and identical Vulkan format. Never fires
    /// for CPU-written staging textures (such as Bink video planes).
    pub fn try_gpu_copy_by_va(
        &mut self,
        runner: &ComputeRunner,
        src_va: u64,
        dst_va: u64,
        width: u32,
        height: u32,
    ) -> bool {
        // The GPU may write a cached image: read-backs made before go.
        self.readback_cache.clear();
        let _gpu_label = crate::gpu_times::label_named("texture gpu copy");
        if src_va == 0 || dst_va == 0 || src_va == dst_va || self.late_write_backs.is_empty() {
            return false;
        }
        self.apply_dirty_log();
        let src_key = self.late_write_backs.iter().find_map(|w| {
            if w.base != src_va {
                return None;
            }
            let e = self.textures.get(&w.key)?;
            (!e.dirty && e.pending.is_none() && e.image.width == width && e.image.height == height)
                .then_some(w.key)
        });
        let Some(sk) = src_key else {
            return false;
        };
        let src_fmt = self.textures[&sk].image.format;
        let dst_key = self.by_base.get(&dst_va).and_then(|list| {
            list.iter().map(|&(k, _)| k).find(|&k| {
                k != sk
                    && self.textures.get(&k).is_some_and(|e| {
                        e.pending.is_none()
                            && e.image.width == width
                            && e.image.height == height
                            && e.image.format == src_fmt
                    })
            })
        });
        let Some(dk) = dst_key else {
            return false;
        };
        let (src, dst) = (&self.textures[&sk], &self.textures[&dk]);
        let layers = src.image.shape.layers().min(dst.image.shape.layers());
        let mips = src.image.mips.min(dst.image.mips);
        let ok = (0..mips).all(|mip| {
            runner
                .deferrable(|| {
                    let _gpu_label = crate::gpu_times::label_named("copy: by va");
                    runner.copy_image_subresource(&src.image, mip, 0, &dst.image, mip, 0, layers)
                })
                .is_ok()
        });
        if ok {
            if let Some(d) = self.textures.get_mut(&dk) {
                d.dirty = false;
            }
            self.clean_skips += 1;
        }
        ok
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

    /// The `R64_UINT` view a 64-bit image atomic of class `dim` writes the
    /// storage image of T# `words` through.
    pub fn texture_atomic(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        dim: ImageDim,
        read: ReadFn<'_>,
    ) -> Result<vk::ImageView, TextureError> {
        let plain = self.texture_dim(runner, words, true, dim, read)?;
        let handle = ash::vk::Handle::as_raw(plain);
        self.entry_with(runner, words, true, None, read, false)
            .ok()
            .filter(|i| i.view_for(dim).map(ash::vk::Handle::as_raw) == Some(handle))
            .and_then(|i| i.atomic_view_for(dim))
            .ok_or(TextureError::Unsupported {
                what: "apply 64-bit atomics to",
                format: vk::Format::R64_UINT,
            })
    }

    /// Drains the dirty log and flushes any pending part copies once before a
    /// draw or dispatch binds its images.
    pub fn prepare_bind(&mut self, runner: &ComputeRunner) {
        if !self.dirty_is_clean() {
            self.settle_dirty_log();
        }
        if !self.pending_part_copies.is_empty() {
            self.flush_part_copies(runner);
        }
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
        if storage {
            self.judge(runner, words, true, dim, read)
        } else {
            self.sampled_view(runner, words, dim, read, true)
        }
    }

    /// Like [`Self::texture_dim`] for sampled images, also returning whether
    /// the view came from the clean memo hit path.
    pub fn texture_dim_counted(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        dim: ImageDim,
        read: ReadFn<'_>,
    ) -> Result<(vk::ImageView, bool), TextureError> {
        self.sampled_view_counted(runner, words, dim, read, true)
    }

    /// [`Self::texture_dim`], worked out from what the cache holds.
    fn judge(
        &mut self,
        runner: &ComputeRunner,
        mut words: [u32; 8],
        storage: bool,
        dim: ImageDim,
        read: ReadFn<'_>,
    ) -> Result<vk::ImageView, TextureError> {
        let placeholder_shape = match dim {
            ImageDim::D3 => ImageShape::D3 { depth: 1 },
            ImageDim::Cube => ImageShape::Cube { cubes: 1 },
            ImageDim::D2 | ImageDim::D2Array => ImageShape::D2 { layers: 1 },
        };
        let d_raw = ImageDescriptor::decode(words);
        // RDNA2 shaders can sample/store a 2D or 2D-array T# through a 3D image
        // instruction (e.g. volumetric LUTs / clipmaps). Vulkan forbids 3D views
        // of 2D images, so promote the descriptor to Tex3D when it fits max_3d
        // (and fall back cleanly to a 3D placeholder for oversized sampled views).
        if dim == ImageDim::D3
            && matches!(
                d_raw.kind,
                ImageKind::Tex1D
                    | ImageKind::Tex2D
                    | ImageKind::Tex2DMsaa
                    | ImageKind::Tex1DArray
                    | ImageKind::Tex2DArray
                    | ImageKind::Tex2DMsaaArray
            )
        {
            let layers = match d_raw.kind {
                ImageKind::Tex1D | ImageKind::Tex2D | ImageKind::Tex2DMsaa => 1,
                _ => d_raw.depth.max(1),
            };
            let (w, h) = level_extent(d_raw.width, d_raw.height, u32::from(d_raw.base_level));
            if w.max(h).max(layers) <= runner.image_limits[1] {
                words[3] = (words[3] & 0x0fff_ffff) | (10 << 28);
                words[4] = (words[4] & !0x1fff) | ((layers - 1) & 0x1fff);
            } else if let Some(v) = runner
                .placeholder_image(placeholder_shape)
                .and_then(|i| i.view_for(dim))
            {
                self.placeholder_binds += 1;
                return Ok(v);
            }
        }
        let k = key(&words, None);
        self.last_judged = Some(k);
        let dirty_clean = match &self.dirty {
            Some(q) => q.is_empty(),
            None => crate::dirty_log::sharded_generation() == self.last_dirty_gen,
        };
        if !dirty_clean {
            self.apply_dirty_log();
        }
        if !self.pending_part_copies.is_empty() {
            self.flush_part_copies(runner);
        }
        // A depth target sampled as R32_SFLOAT / R16_UNORM reads the live
        // depth image's (depth-aspect) view, before any cached colour image
        // of the same memory can answer from the fast path below.
        if !storage && let Some(dk) = self.depth_alias_key(&d_raw) {
            self.clean_skips += 1;
            if let Some(v) = self.textures[&dk].image.view_for(dim) {
                return Ok(v);
            }
        }
        if !storage
            && let Some(e) = self.textures.get(&k)
            && e.clean_epoch == self.bind_epoch
            && !e.dirty
            && e.pending.is_none()
            && match (e.watch, WATCH.get().copied()) {
                (Some((tok, _)), Some(w)) => {
                    (w.token)(e.base_address, e.footprint as u64) == Some(tok)
                }
                _ => true,
            }
            && (self.late_write_backs.is_empty()
                || e.base_address >= self.late_wb_max
                || e.base_address.saturating_add(e.footprint as u64) <= self.late_wb_min
                // As `entry_with` judges it: only another image's write-back
                // newer than what this entry has copied conflicts; its own
                // (a render target sampled afterwards) does not. Counting
                // its own sent every post-process read of a render target
                // down the slow path (~550k misses / 15 s, run G88).
                || !self
                    .late_wb_over(e.base_address, (e.footprint as u64).max(e.tight_len))
                    .any(|w| {
                    w.epoch > e.wb_synced_gen
                        && w.conflicts(&k, e.base_address, e.footprint as u64, e.tight_len)
                }))
        {
            self.clean_skips += 1;
            bind_stats::watched_clean();
            if let Some(v) = e.image.view_for(dim) {
                return Ok(v);
            }
            if let Some(v) = runner
                .placeholder_image(placeholder_shape)
                .and_then(|i| i.view_for(dim))
            {
                self.placeholder_binds += 1;
                return Ok(v);
            }
            return Err(TextureError::View {
                shape: e.image.shape,
                dim,
            });
        }
        // A T# of format 0 (INVALID) or GFX10 MSAA FMASK (123..=134) names no
        // standard sampled image: console reads of one return zeros, as the
        // 1-texel default image does.
        let d = ImageDescriptor::decode(words);
        if (d.format == 0 || (123..=134).contains(&d.format))
            && let Some(v) = runner
                .placeholder_image(shape_of(&d).unwrap_or(placeholder_shape))
                .and_then(|i| i.view_for(dim))
        {
            self.placeholder_binds += 1;
            return Ok(v);
        }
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
        // A sampled read of memory an owed image (a render target or UAV output not landed in title
        // memory) holds under another T# of the same texels: bind that image itself. Copying it
        // into this T#'s image, or paying its write-back with a GPU read-back and a wait when the
        // copy cannot be made, cost ~26% of the replay thread (run G85).
        if !storage
            && !self.late_write_backs.is_empty()
            && let Some(v) = self.owed_alias_view(&words, k, dim)
        {
            bind_stats::alias_view();
            return Ok(v);
        }
        let img = match self.entry_with(runner, words, storage, None, read, !storage) {
            Ok(img) => img,
            Err(TextureError::Unsupported {
                what: "fit the dimensions of" | "store to",
                ..
            }) => {
                if let Some(v) = runner
                    .placeholder_image(placeholder_shape)
                    .and_then(|i| i.view_for(dim))
                {
                    self.placeholder_binds += 1;
                    return Ok(v);
                }
                return Err(TextureError::View {
                    shape: shape_of(&d).unwrap_or(placeholder_shape),
                    dim,
                });
            }
            Err(e) => return Err(e),
        };
        let shape = img.shape;
        let view = if storage && img.block_views.iter().any(Option::is_some) {
            img.block_view_for(dim)
        } else {
            img.view_for(dim)
        };
        if self.textures.get(&k).is_some_and(|e| e.pending.is_some()) {
            match runner
                .placeholder_image(shape)
                .and_then(|i| i.view_for(dim))
            {
                Some(v) => {
                    self.placeholder_binds += 1;
                    return Ok(v);
                }
                None => self.settle_entry(runner, k)?,
            }
            let img = &self.textures[&k].image;
            if let Some(v) = img.view_for(dim) {
                return Ok(v);
            }
            if let Some(v) = runner
                .placeholder_image(placeholder_shape)
                .and_then(|i| i.view_for(dim))
            {
                self.placeholder_binds += 1;
                return Ok(v);
            }
            return Err(TextureError::View {
                shape: img.shape,
                dim,
            });
        }
        if let Some(v) = view {
            return Ok(v);
        }
        if let Some(v) = runner
            .placeholder_image(placeholder_shape)
            .and_then(|i| i.view_for(dim))
        {
            self.placeholder_binds += 1;
            return Ok(v);
        }
        Err(TextureError::View { shape, dim })
    }

    /// Finishes every transfer-queue upload still running (before reading
    /// images back or tearing down).
    /// Smallest and largest value of every level of the cached one-channel
    /// float and depth chains (diagnostics: the depth pyramid the title's
    /// culling tests against). At most `limit` chains, largest first.
    pub fn chain_ranges(&self, runner: &ComputeRunner, limit: usize) -> Vec<String> {
        let mut chains: Vec<(&TextureKey, &Entry)> = self
            .textures
            .iter()
            .filter(|(k, e)| {
                k.1 == 0
                    && e.pending.is_none()
                    && e.image.mips >= 5
                    && e.image.shape == ImageShape::D2 { layers: 1 }
                    && matches!(
                        e.image.format,
                        vk::Format::R32_SFLOAT | vk::Format::R16_UNORM | vk::Format::R16_SFLOAT
                    )
            })
            .collect();
        chains.sort_by_key(|(_, e)| std::cmp::Reverse(e.image.width * e.image.height));
        chains.truncate(limit);
        let ranges = |e: &Entry| -> Option<String> {
            let bpe = crate::images::element_bytes(e.image.format);
            let bytes = e.image.tight_bytes(bpe, 1);
            let texels = runner.read_image_levels(&e.image, bytes, 1).ok()?;
            let mut out = String::new();
            let mut at = 0;
            for m in 0..e.image.mips {
                let (w, h) = level_extent(e.image.width, e.image.height, m);
                let n = w as usize * h as usize * bpe;
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for t in texels.get(at..at + n)?.chunks_exact(bpe) {
                    let v = match e.image.format {
                        vk::Format::R32_SFLOAT => f32::from_le_bytes(t.try_into().ok()?),
                        // Halves as bits: only their order matters here.
                        _ => f32::from(u16::from_le_bytes(t.try_into().ok()?)) / 65535.0,
                    };
                    (lo, hi) = (lo.min(v), hi.max(v));
                }
                out += &format!(" {m}:{lo:.5}..{hi:.5}");
                at += n;
            }
            Some(out)
        };
        chains
            .into_iter()
            .map(|(k, e)| {
                format!(
                    "{:#x} {:?} {}x{} sw {} copied {} of {}:{}",
                    e.base_address,
                    e.image.format,
                    e.image.width,
                    e.image.height,
                    (k.0[3] >> 20) & 0x1f,
                    e.wb_synced_gen,
                    self.wb_gen,
                    ranges(e).unwrap_or_else(|| " unreadable".into())
                )
            })
            .collect()
    }

    /// The cached images whose memory starts at `base` (diagnostics: the
    /// scene probe's render targets).
    pub fn images_at(&self, base: u64) -> Vec<&GpuImage> {
        self.textures
            .values()
            .filter(|e| e.base_address == base && e.pending.is_none())
            .map(|e| &e.image)
            .collect()
    }

    pub fn settle_uploads(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("settle uploads");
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
            self.unindex_texture(k, entry.base_address);
            self.forget_write_back_key(k);
            self.destroy_entry(runner, entry);
            return Err(error);
        }
        Ok(())
    }

    /// Lets go of the image behind `k` before another takes its place. Its
    /// upload may still run: it is waited for and struck off the list first
    /// (left there, it ended run G299, and the image went while written to).
    fn drop_replaced(&mut self, runner: &ComputeRunner, k: TextureKey) {
        if let Err(error) = self.settle_entry(runner, k) {
            eprintln!("texture upload: {error}");
        }
        if let Some(old) = self.textures.remove(&k) {
            self.unindex_texture(k, old.base_address);
            self.destroy_entry(runner, old);
        }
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
        self.entry(runner, words, false, Some(format), read)?;
        self.take_colour_plane(runner, &words, format)?;
        Ok(&self.textures[&key(&words, Some(format))].image)
    }

    /// Copies into the depth plane of a T# what was written to its memory as colour since the plane
    /// was last written. On a console both are the same bytes: the title's tiled lighting stores
    /// each pixel's material class in an R16_UNORM image and draws the lights with the depth test
    /// EQUAL against it, so an old plane rejects their pixels (run G242: 209 light draws a frame,
    /// no pixel lit). The colour twin is drawn into the plane at the same point.
    fn take_colour_plane(
        &mut self,
        runner: &ComputeRunner,
        words: &[u32; 8],
        format: vk::Format,
    ) -> Result<(), TextureError> {
        let k = key(words, Some(format));
        let Some(plane) = self.textures.get(&k) else {
            return Ok(());
        };
        let known = plane.written_gen.max(plane.wb_synced_gen);
        let Some(list) = self.by_base.get(&plane.base_address) else {
            return Ok(());
        };
        let has_candidate = list.iter().any(|&(ck, _)| {
            ck != k
                && self.textures.get(&ck).is_some_and(|e| {
                    e.written_gen > known
                        && e.pending.is_none()
                        && !e.dirty
                        && !is_depth_stencil(e.image.format)
                })
        });
        if !has_candidate {
            return Ok(());
        }
        let bpe = Self::model(words, Some(format))?.bpe;
        let copies = |f: vk::Format| match bpe {
            2 => matches!(f, vk::Format::R16_UNORM | vk::Format::R16_UINT),
            4 => crate::images::formats_cross_aspect_compatible(f, plane.image.format).is_some(),
            _ => false,
        };
        let newest = list
            .iter()
            .filter_map(|&(ck, _)| Some((ck, self.textures.get(&ck)?)))
            .filter(|(ck, e)| {
                *ck != k
                    && e.written_gen > known
                    && e.pending.is_none()
                    && !e.dirty
                    && !is_depth_stencil(e.image.format)
                    && copies(e.image.format)
                    && e.image.width == plane.image.width
                    && e.image.height == plane.image.height
                    && e.image.shape.layers() >= plane.image.shape.layers()
            })
            .max_by_key(|(_, e)| e.written_gen);
        let Some((ck, colour)) = newest else {
            return Ok(());
        };
        let layers = plane.image.shape.layers();
        runner.deferrable(|| {
            if bpe == 2 && plane.image.format != vk::Format::D16_UNORM {
                runner.copy_unorm16_to_depth32(&colour.image, &plane.image)
            } else {
                runner.copy_image_cross_aspect(&colour.image, &plane.image, layers)
            }
        })?;
        let owed = self.late_write_backs.iter().find(|w| w.key == ck);
        let taken = owed.map_or(colour.written_gen, |w| w.epoch.max(colour.written_gen));
        let plane = self.textures.get_mut(&k).expect("found above");
        plane.wb_synced_gen = plane.wb_synced_gen.max(taken);
        plane.dirty = false;
        Ok(())
    }

    /// The image made for a T# (after [`Self::texture`]).
    pub fn image(&self, words: &[u32; 8]) -> Option<&GpuImage> {
        self.textures
            .get(&key(words, None))
            .filter(|e| e.pending.is_none())
            .map(|e| &e.image)
    }

    /// The image a sampled read of a T# is answered from: the depth plane
    /// over the same memory where [`Self::texture_dim`] would bind that,
    /// else the T#'s own. [`Self::image`] knows only the latter, so a depth
    /// buffer read as R32_SFLOAT had none.
    pub fn sampled_image(&self, words: &[u32; 8]) -> Option<&GpuImage> {
        self.depth_alias_key(&ImageDescriptor::decode(*words))
            .and_then(|k| self.textures.get(&k))
            .map(|e| &e.image)
            .or_else(|| self.image(words))
    }

    /// Makes the view a present plane is read through: the image
    /// [`Self::resolve_present_words`] gave (`resolved`) in the format of the
    /// plane the title presented (`presented`), which may be the other encoding
    /// of the image (a UNORM plane drawn through an sRGB target). Returns that
    /// format, or `None` when the plane is read as its image is. The console's
    /// display scans the plane's bytes out as they are; reading them through the
    /// writer's sRGB view decoded them, and the composition re-encoded or not by
    /// the base plane's format: the interface or the scene came out too bright or
    /// too dark.
    pub fn prepare_present_view(
        &mut self,
        runner: &ComputeRunner,
        resolved: &[u32; 8],
        presented: &[u32; 8],
    ) -> Option<vk::Format> {
        // The display shows the plane's bytes: read them unconverted (UNORM)
        // whatever encoding the plane or its writer declared, so the scene,
        // the interface over it and the blit to the window all keep them.
        let want = match Self::model(presented, None).ok()?.format {
            vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
            vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
            f => f,
        };
        let e = self.textures.get_mut(&key(resolved, None))?;
        if e.pending.is_some() || e.image.format == want || e.image.twin_format != Some(want) {
            return None;
        }
        if e.image.twin.is_none() {
            match runner.make_twin(&e.image) {
                Ok(t) => e.image.twin = Some(Box::new(t)),
                Err(err) => {
                    log_swizzle_miss(&format!("present plane in {want:?}: {err}"));
                    return None;
                }
            }
        }
        Some(want)
    }

    /// The image of a present plane after [`Self::prepare_present_view`]:
    /// its view in `format` when one was made.
    pub fn present_plane_image(
        &self,
        resolved: &[u32; 8],
        format: Option<vk::Format>,
    ) -> Option<&GpuImage> {
        let image = self.image(resolved)?;
        Some(match (format, image.twin.as_deref()) {
            (Some(f), Some(t)) if t.format == f => t,
            _ => image,
        })
    }

    /// Diagnostic lookup: every live (non-pending) GPU image at `base`,
    /// such as a depth attachment and its R32 alias.
    pub fn images_by_base(&self, base: u64) -> Vec<&GpuImage> {
        let Some(list) = self.by_base.get(&base) else {
            return Vec::new();
        };
        list.iter()
            .filter_map(|&(k, _)| {
                let e = self.textures.get(&k)?;
                e.pending.is_none().then_some(&e.image)
            })
            .collect()
    }

    /// Diagnostic lookup: any live (non-pending) GPU image at `base`.
    pub fn image_by_base(&self, base: u64) -> Option<&GpuImage> {
        let list = self.by_base.get(&base)?;
        list.iter().find_map(|&(k, _)| {
            let e = self.textures.get(&k)?;
            e.pending.is_none().then_some(&e.image)
        })
    }

    /// Resolves the live VRAM descriptor for a PresentX plane without forcing a
    /// CPU readback/retile round-trip when a deferred render-target write-back
    /// already holds the current contents under an alias key (e.g. sRGB RTV).
    pub fn resolve_present_words(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        read: ReadFn<'_>,
    ) -> Result<[u32; 8], TextureError> {
        let k = key(&words, None);
        let model = Self::model(&words, None)?;
        let base = model.desc.base_address;
        let len = self.span(&model)? as u64;
        // A CPU write or alias remap can supersede a deferred render target
        // between the last draw and PresentX.
        let t_dirty = crate::tick::Tick::now();
        self.apply_dirty_log();
        bind_stats::add_phase(0, t_dirty.elapsed().as_micros() as u64);
        if let Some(wb) = self.late_write_backs.iter().rev().find(|w| {
            w.depth.is_none()
                && w.key != k
                && w.base == base
                && w.len == len
                && self.textures.get(&w.key).is_some_and(|e| {
                    e.pending.is_none()
                        && e.image.width == model.desc.width
                        && e.image.height == model.desc.height
                        && e.image.shape == model.shape
                        && e.image.mips == model.levels
                        && (e.image.format == model.format
                            || e.image.twin_format == Some(model.format))
                })
        }) {
            return Ok(wb.words);
        }
        if let Some(e) = self.textures.get(&k)
            && e.pending.is_none()
            && (!e.dirty || self.late_write_backs.iter().any(|w| w.key == k))
            && !self
                .late_write_backs
                .iter()
                .any(|w| w.key != k && w.overlaps(base, len))
        {
            return Ok(words);
        }
        // A present plane the card drew, made again from title memory, can
        // show black: say when and why.
        if let Some(e) = self.textures.get(&k) {
            let n = PRESENT_REFRESHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 32 {
                eprintln!(
                    "[strata-gpu] present plane {base:#x} looked at again: dirty {}, pending {}, owed {}, overlapped {}",
                    e.dirty,
                    e.pending.is_some(),
                    self.late_write_backs.iter().any(|w| w.key == k),
                    self.late_write_backs
                        .iter()
                        .any(|w| w.key != k && w.overlaps(base, len))
                );
            }
        }
        self.color_target(runner, words, read)?;
        Ok(words)
    }

    /// Resolves a PresentX plane to its live VRAM image.
    pub fn present_image(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        read: ReadFn<'_>,
    ) -> Result<&GpuImage, TextureError> {
        let resolved = self.resolve_present_words(runner, words, read)?;
        Ok(self.image(&resolved).expect("present plane was uploaded"))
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

    /// Shared atomic count of pending late write-backs for lock-free empty checks.
    pub fn late_wb_counter(&self) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
        std::sync::Arc::clone(&self.late_wb_len)
    }

    /// Shared atomic `[min, max)` bounds of pending late write-backs for
    /// lock-free range-disjoint checks before acquiring `TextureCache`.
    pub fn late_wb_bounds(
        &self,
    ) -> (
        std::sync::Arc<std::sync::atomic::AtomicU64>,
        std::sync::Arc<std::sync::atomic::AtomicU64>,
    ) {
        (
            std::sync::Arc::clone(&self.late_wb_min_shared),
            std::sync::Arc::clone(&self.late_wb_max_shared),
        )
    }

    /// Names the write-backs that came or went for the table of looked-up
    /// textures: any one used to have every entry over an owed image looked
    /// at again, some 3,000 a frame (run G289).
    fn touch_owed_changes(&mut self) {
        if !self.lookup_on {
            self.owed_told.clear();
            self.stamps.note(0, u64::MAX);
            return;
        }
        let mut now = std::mem::take(&mut self.owed_spare);
        owed_in_order(&self.late_write_backs, &mut now);
        let was = std::mem::take(&mut self.owed_told);
        only_in_one(&was, &now, |(base, reach, _)| self.touch(base, reach));
        self.owed_told = now;
        self.owed_spare = was;
    }

    fn sync_late_wb_len(&mut self) {
        self.owed_version += 1;
        self.touch_owed_changes();
        self.late_wb_keys.clear();
        let mut min_a = u64::MAX;
        let mut max_a = 0u64;
        for w in &self.late_write_backs {
            self.late_wb_keys.insert(w.key);
            if w.base < min_a {
                min_a = w.base;
            }
            let end = w.base.saturating_add(w.len);
            if end > max_a {
                max_a = end;
            }
        }
        self.late_wb_min = min_a;
        self.late_wb_max = max_a;
        self.late_wb_min_shared
            .store(min_a, std::sync::atomic::Ordering::Release);
        self.late_wb_max_shared
            .store(max_a, std::sync::atomic::Ordering::Release);
        self.late_wb_index.clear();
        self.late_wb_index.extend(
            self.late_write_backs
                .iter()
                .enumerate()
                .filter(|(_, w)| w.len != 0)
                .map(|(i, w)| {
                    let end = w.base.saturating_add(w.len.max(w.tight_len));
                    (w.base, end, i as u32)
                }),
        );
        self.late_wb_index.sort_unstable();
        self.late_wb_prefix_end.clear();
        let mut run = 0u64;
        for &(_, end, _) in &self.late_wb_index {
            run = run.max(end);
            self.late_wb_prefix_end.push(run);
        }
        self.late_wb_index_of = self.late_write_backs.len();
        self.late_wb_len.store(
            self.late_write_backs.len(),
            std::sync::atomic::Ordering::Release,
        );
    }

    /// [`Self::sync_late_wb_len`] after one write-back was put at the end of
    /// the list and nothing else changed: building the index, the key set and
    /// the set the looked-up table hears from again for each new target was
    /// 4% of the replay thread (run G294).
    fn note_owed_pushed(&mut self) {
        let at = self.late_write_backs.len() - 1;
        if self.late_wb_index_of != at || (self.lookup_on && self.owed_told.len() != at) {
            self.sync_late_wb_len();
            return;
        }
        let w = &self.late_write_backs[at];
        let (key, base, len, reach) = (w.key, w.base, w.len, w.len.max(w.tight_len));
        self.owed_version += 1;
        if !self.lookup_on {
            self.owed_told.clear();
        } else if let Err(at) = self.owed_told.binary_search(&(base, reach, key)) {
            self.owed_told.insert(at, (base, reach, key));
            self.touch(base, reach);
        }
        self.late_wb_keys.insert(key);
        self.late_wb_min = self.late_wb_min.min(base);
        self.late_wb_max = self.late_wb_max.max(base.saturating_add(len));
        self.late_wb_min_shared
            .store(self.late_wb_min, std::sync::atomic::Ordering::Release);
        self.late_wb_max_shared
            .store(self.late_wb_max, std::sync::atomic::Ordering::Release);
        if len != 0 {
            let item = (base, base.saturating_add(reach), at as u32);
            let p = self.late_wb_index.partition_point(|&x| x < item);
            self.late_wb_index.insert(p, item);
            self.late_wb_prefix_end.truncate(p);
            let mut run = self.late_wb_prefix_end.last().copied().unwrap_or(0);
            for &(_, end, _) in &self.late_wb_index[p..] {
                run = run.max(end);
                self.late_wb_prefix_end.push(run);
            }
        }
        self.late_wb_index_of = at + 1;
        self.late_wb_len
            .store(at + 1, std::sync::atomic::Ordering::Release);
    }

    /// The owed write-backs that may overlap `base..base + len`, in no
    /// particular order: every one that does, by the sorted index (asked for
    /// each image bound, some ten thousand times a frame, with hundreds
    /// owed; all of them when the index was built for another list).
    fn late_wb_over(&self, base: u64, len: u64) -> impl Iterator<Item = &LateWriteBack> {
        let indexed = self.late_wb_index_of == self.late_write_backs.len();
        let end = base.saturating_add(len.max(1));
        // Ranges starting before `end`, back to the last whose predecessors
        // all end at or before `base`.
        let n = self.late_wb_index.partition_point(|&(b, ..)| b < end);
        let near = (0..if indexed { n } else { 0 })
            .rev()
            .take_while(move |&i| self.late_wb_prefix_end[i] > base)
            .filter_map(move |i| {
                let (_, end, at) = self.late_wb_index[i];
                (end > base).then(|| &self.late_write_backs[at as usize])
            });
        let all = if indexed {
            &[]
        } else {
            &self.late_write_backs[..]
        };
        near.chain(all)
    }

    /// The write-backs owed at exactly `base`, in no particular order: by the
    /// index, where a filter over all of them ran at each bind.
    fn owed_at(&self, base: u64) -> impl Iterator<Item = &LateWriteBack> {
        self.late_wb_over(base, 1).filter(move |w| w.base == base)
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
        let _gpu_label = crate::gpu_times::label_named("write-back later");
        if self.late_write_io.is_none() {
            return self.write_back_as(runner, words, depth, write, read, None);
        }
        let mut k = key(&words, depth);
        // Stored through another T#'s owed image: that one was written.
        if let Some(&wk) = self.stored_through.get(&k)
            && self.late_wb_keys.contains(&wk)
        {
            k = wk;
        }
        let Some(e) = self.textures.get_mut(&k) else {
            return Ok(());
        };
        self.wb_gen = self.wb_gen.wrapping_add(1);
        e.written_gen = self.wb_gen;
        // Written again: a read-back made before is stale.
        if !self.readback_cache.is_empty() {
            self.readback_cache.remove(&k);
        }
        if self.late_wb_keys.contains(&k)
            && let Some(at) = self.owed_by(&k)
        {
            self.wb_gen = self.wb_gen.wrapping_add(1);
            let existing = &mut self.late_write_backs[at];
            existing.epoch = self.wb_gen;
            let already_touched = existing.touched_memo_seq == self.memo.insert_seq
                && existing.touched_lookup_seq == self.lookup_check_seq;
            if already_touched {
                return Ok(());
            }
            let (base, len) = (existing.base, existing.len);
            existing.touched_memo_seq = self.memo.insert_seq;
            existing.touched_lookup_seq = self.lookup_check_seq;
            if depth.is_some() || ((words[1] >> 20) & 0x1ff) == 5 {
                self.stale_stencil_copies(base);
            }
            self.touch(base, len);
            return Ok(());
        }
        let desc = ImageDescriptor::decode(words);
        if depth.is_some() || desc.format == 5 {
            self.stale_stencil_copies(desc.base_address);
        }
        let model = Self::model(&words, depth)?;
        let len = self.span(&model)? as u64;
        let tight_len = model.reach(len);
        let base = model.desc.base_address;
        let end = base.saturating_add(len);
        // Evict stale transient RT/UAV write-backs fully overwritten by this
        // new target at the same aliased heap region.
        let before = self.late_write_backs.len();
        self.late_write_backs.retain(|w| {
            !(w.key != k
                && w.base >= base
                && w.base.saturating_add(w.len) <= end
                && replaces(&k, &w.key))
        });
        self.wb_gen = self.wb_gen.wrapping_add(1);
        let dropped_none = self.late_write_backs.len() == before;
        self.late_write_backs.push(LateWriteBack {
            key: k,
            words,
            depth,
            base,
            len,
            tight_len,
            epoch: self.wb_gen,
            touched_memo_seq: self.memo.insert_seq,
            touched_lookup_seq: self.lookup_check_seq,
        });
        if dropped_none {
            self.note_owed_pushed();
        } else {
            self.sync_late_wb_len();
        }
        self.touch(base, len);
        Ok(())
    }

    /// Where the write-back of `k` is in the list, the last found first (the
    /// search through all of them ran for each target of each draw).
    fn owed_by(&mut self, k: &TextureKey) -> Option<usize> {
        let owed = &self.late_write_backs;
        let (last, next) = &mut self.late_wb_last;
        let is = |&at: &usize| owed.get(at).is_some_and(|w| w.key == *k);
        if let Some(&at) = last.iter().find(|at| is(at)) {
            return Some(at);
        }
        let at = owed.iter().position(|w| w.key == *k)?;
        last[*next] = at;
        *next = (*next + 1) % last.len();
        Some(at)
    }

    /// Marks the stencil-plane copies (fmt 5 T#s) at `base` out of date:
    /// the bind fast paths would answer them with the old stencil.
    fn stale_stencil_copies(&mut self, base: u64) {
        self.touch(base, 1);
        let Some(list) = self.by_base.get(&base) else {
            return;
        };
        for &(k, _) in list {
            let [a, b, c, d, e] = k.0;
            if ImageDescriptor::decode([a, b, c, d, e, 0, 0, 0]).format == 5
                && let Some(entry) = self.textures.get_mut(&k)
                && !entry.image.storage
            {
                entry.dirty = true;
            }
        }
    }

    /// The stencil of the depth target at `words` was cleared or drawn.
    pub fn stencil_written(&mut self, words: [u32; 8]) {
        let base = ImageDescriptor::decode(words).base_address;
        self.stencil_gens.insert(base, self.wb_gen);
    }

    /// The image a program last stored to the stencil plane `model`, if no draw or clear wrote that stencil since. The title
    /// classifies its pixels so, in a target whose own stencil stays 0: read
    /// from there, no pixel asked for a reflection (run G311).
    fn stored_stencil(&self, model: &SurfaceModel) -> Option<TextureKey> {
        let base = model.desc.base_address;
        let drawn = self.stencil_gens.get(&base).copied().unwrap_or(0);
        let (_, at) = self
            .by_base
            .get(&base)?
            .iter()
            .filter(|&&(tk, _)| {
                let [a, b, c, d, e] = tk.0;
                ImageDescriptor::decode([a, b, c, d, e, 0, 0, 0]).format == 5
            })
            .filter_map(|&(tk, _)| {
                let e = self.textures.get(&tk)?;
                (e.image.storage
                    && e.pending.is_none()
                    && e.written_gen > drawn
                    && e.image.format == model.format
                    && e.image.mips == 1
                    && (e.image.width, e.image.height) == (model.desc.width, model.desc.height)
                    && e.image.shape.layers() == model.shape.layers())
                .then_some((e.written_gen, tk))
            })
            .max_by_key(|&(written, _)| written)?;
        Some(at)
    }

    /// Makes every write-back put off so far.
    pub fn flush_write_backs(&mut self, runner: &ComputeRunner) -> Result<(), TextureError> {
        if self.late_write_backs.is_empty() {
            return Ok(());
        }
        self.apply_dirty_log();
        let owed = std::mem::take(&mut self.late_write_backs);
        self.sync_late_wb_len();
        self.pay_write_backs(runner, owed, None)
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
        if !self.late_write_backs.is_empty() {
            self.apply_dirty_log();
        }
        let conflicts = |w: &LateWriteBack| w.overlaps(base, len) && Some(w.key) != keep;
        if !self.late_wb_over(base, len).any(conflicts) {
            return Ok(());
        }
        let (owed, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.late_write_backs)
            .into_iter()
            .partition(conflicts);
        {
            static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
                let list = owed
                    .iter()
                    .map(|w| {
                        let m = Self::model(&w.words, w.depth).ok();
                        format!(
                            "{:#x}+{:#x} {:?} {}x{} sw{}",
                            w.base,
                            w.len,
                            m.as_ref().map(|m| m.format),
                            m.as_ref().map_or(0, |m| m.desc.width),
                            m.as_ref().map_or(0, |m| m.desc.height),
                            m.as_ref().map_or(0, |m| m.desc.sw_mode)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                eprintln!("[strata-gpu] range flush {base:#x}+{len:#x} pays: {list}");
            }
        }
        self.late_write_backs = rest;
        self.sync_late_wb_len();
        self.pay_write_backs(runner, owed, Some((base, len)))
    }

    fn flush_write_backs_over_tex(
        &mut self,
        runner: &ComputeRunner,
        k: &TextureKey,
        base: u64,
        len: u64,
        tight_len: u64,
        keep: Option<TextureKey>,
    ) -> Result<(), TextureError> {
        let _gpu_label = crate::gpu_times::label_named("write-back flush");
        if !self.late_write_backs.is_empty() {
            self.apply_dirty_log();
        }
        let conflicts = |w: &LateWriteBack| {
            w.overlaps_tex(base, len, tight_len) && !levels_apart(&w.key, k) && Some(w.key) != keep
        };
        if !self.late_wb_over(base, len.max(tight_len)).any(conflicts) {
            return Ok(());
        }
        let (owed, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.late_write_backs)
            .into_iter()
            .partition(conflicts);
        self.late_write_backs = rest;
        self.sync_late_wb_len();
        self.pay_write_backs(runner, owed, Some((base, len)))
    }

    /// Lands `owed` in title memory; with `clip`, only the bytes inside `clip` (the range a read
    /// needs). An owed image can be larger than what now lies over its memory: the title placed a
    /// smaller resource there, or gave the rest back and reused it (run 204: an RGBA8 clear colour
    /// landed over a CPU object in a reused physical page). The bytes outside the read stay on the
    /// host.
    fn pay_write_backs(
        &mut self,
        runner: &ComputeRunner,
        owed: Vec<LateWriteBack>,
        clip: Option<(u64, u64)>,
    ) -> Result<(), TextureError> {
        let _gpu_label = crate::gpu_times::label_named("write-back pay");
        if owed.is_empty() {
            return Ok(());
        }
        let Some((read, write)) = self.late_write_io.clone() else {
            return Ok(());
        };
        let read_bytes = |addr, len| read(runner, addr, len);
        let write_bytes = |addr: u64, bytes: &[u8]| {
            if crate::uma::MAIN_HEAP.contains(&addr) {
                static MAIN_HEAP_WB: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if MAIN_HEAP_WB.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    eprintln!(
                        "[strata-gpu] WARNING: pay_write_backs writing {:#x} bytes into main heap at {addr:#x}",
                        bytes.len()
                    );
                }
            }
            match clip {
                None => write(runner, addr, bytes),
                Some((base, len)) => {
                    let end = addr.saturating_add(bytes.len() as u64);
                    let (lo, hi) = (addr.max(base), end.min(base.saturating_add(len)));
                    if lo >= hi {
                        return true;
                    }
                    write(
                        runner,
                        lo,
                        &bytes[(lo - addr) as usize..(hi - addr) as usize],
                    )
                }
            }
        };
        // Every owed image read back in one submission, with same-format
        // owed images within 1 MiB of them (a mip chain a compute pass wrote
        // level by level): one GPU wait, not one per image (run G105:
        // CopyMemory paid a chain image by image, ~900 waits per 10 s).
        // The extra ones are only kept (`readback_cache`, by epoch), and
        // land in title memory when they are paid themselves.
        let mut prefetched: Vec<Option<Vec<u8>>> = owed
            .iter()
            .map(|w| match self.readback_cache.remove(&w.key) {
                Some((epoch, t)) if epoch == w.epoch => Some(t),
                _ => None,
            })
            .collect();
        {
            const NEAR: u64 = 1 << 20;
            let formats: Vec<vk::Format> = owed
                .iter()
                .filter_map(|w| Self::model(&w.words, w.depth).ok().map(|m| m.format))
                .collect();
            let lo = owed
                .iter()
                .map(|w| w.base)
                .min()
                .unwrap_or(0)
                .saturating_sub(NEAR);
            let hi = owed
                .iter()
                .map(|w| w.base.saturating_add(w.len))
                .max()
                .unwrap_or(0)
                .saturating_add(NEAR);
            let extra: Vec<LateWriteBack> = self
                .late_write_backs
                .iter()
                .filter(|w| {
                    w.depth.is_none()
                        && w.base >= lo
                        && w.base.saturating_add(w.len) <= hi
                        && w.len <= 4 << 20
                        && !self
                            .readback_cache
                            .get(&w.key)
                            .is_some_and(|c| c.0 == w.epoch)
                        && Self::model(&w.words, None).is_ok_and(|m| formats.contains(&m.format))
                })
                .take(32)
                .copied()
                .collect();
            let mut want: Vec<(Option<usize>, LateWriteBack)> = owed
                .iter()
                .enumerate()
                .filter(|(i, _)| prefetched[*i].is_none())
                .map(|(i, w)| (Some(i), *w))
                .collect();
            want.extend(extra.into_iter().map(|w| (None, w)));
            if want.len() > 1 {
                let mut reads = Vec::new();
                for (slot, w) in &want {
                    let Ok(model) = Self::model(&w.words, w.depth) else {
                        continue;
                    };
                    let k = key(&w.words, w.depth);
                    if self.settle_entry(runner, k).is_err() {
                        continue;
                    }
                    let Some(e) = self.textures.get(&k) else {
                        continue;
                    };
                    if e.image.format != model.format {
                        continue;
                    }
                    let bytes = e
                        .image
                        .tight_bytes(crate::images::element_bytes(e.image.format), model.block);
                    reads.push((*slot, k, w.epoch, bytes, model.block));
                }
                if reads.len() > 1 {
                    let imgs: Vec<(&crate::images::GpuImage, usize, u32)> = reads
                        .iter()
                        .map(|r| (&self.textures[&r.1].image, r.3, r.4))
                        .collect();
                    if let Ok(got) = runner.read_images_levels(&imgs) {
                        bind_stats::batched_readbacks(reads.len() as u64);
                        for (r, t) in reads.into_iter().zip(got) {
                            match (r.0, t) {
                                (Some(i), t) => prefetched[i] = t,
                                (None, Some(t)) => {
                                    if self.readback_cache.len() >= 256 {
                                        self.readback_cache.clear();
                                    }
                                    self.readback_cache.insert(r.1, (r.2, t));
                                }
                                (None, None) => {}
                            }
                        }
                    }
                }
            }
        }
        let mut first_error = None;
        let mut retry = Vec::new();
        for (w, pre) in owed.into_iter().zip(prefetched) {
            if let Err(error) =
                self.write_back_as(runner, w.words, w.depth, &write_bytes, &read_bytes, pre)
            {
                first_error.get_or_insert(error);
                retry.push(w);
            }
        }
        if !retry.is_empty() {
            retry.append(&mut self.late_write_backs);
            self.late_write_backs = retry;
            self.sync_late_wb_len();
        }
        first_error.map_or(Ok(()), Err)
    }

    /// A block-compressed 2D surface whose blocks' uncompressed format can
    /// be stored to: made as a block-texel-view storage image.
    fn block_storable(runner: &ComputeRunner, model: &SurfaceModel) -> bool {
        !matches!(model.shape, ImageShape::D3 { .. } | ImageShape::Cube { .. })
            && crate::images::block_storage_format(model.format)
                .is_some_and(|b| runner.format_supports(b, vk::FormatFeatureFlags::STORAGE_IMAGE))
    }

    /// Lets owed images be landed in title memory on the GPU.
    pub fn set_title_uma(
        &mut self,
        uma: std::sync::Weak<std::sync::Mutex<crate::uma::UmaManager>>,
    ) {
        self.title_uma = Some(TitleUma(uma));
    }

    fn gpu_land_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !cfg!(test)
            && *ON.get_or_init(|| !std::env::var("STRATA_GPU_LAND").is_ok_and(|v| v.trim() == "0"))
    }

    /// How owed write-back `w` lands on the GPU: its key, retile jobs,
    /// tight size, block and footprint (`None`: only the CPU way).
    fn gpu_land_plan(&mut self, runner: &ComputeRunner, w: &LateWriteBack) -> Option<LandPlan> {
        fn why(reason: &str, detail: String) {
            static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            let k = format!("{reason}: {detail}");
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 24 && !seen.contains(&k) {
                eprintln!("[strata-gpu] GPU landing refused ({k})");
                seen.push(k);
            }
        }
        if let Some(f) = w.depth {
            let host = host_depth_format(f);
            if !matches!(
                host,
                vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT
            ) {
                why("depth", format!("{host:?}"));
                return None;
            }
        }
        let Ok(om) = Self::model(&w.words, w.depth) else {
            why("model", String::new());
            return None;
        };
        if w.depth.is_some() && om.bpe != 4 {
            why("depth bpe", format!("{:?} bpe {}", om.format, om.bpe));
            return None;
        }
        let detail = || {
            format!(
                "{:?} bpe {} sw {} {}x{} levels {} {:?}",
                om.format,
                om.bpe,
                om.desc.sw_mode,
                om.desc.width,
                om.desc.height,
                om.levels,
                om.shape
            )
        };
        let Some(oe) = self.textures.get(&w.key) else {
            why("no image", detail());
            return None;
        };
        if oe.pending.is_some() || oe.image.format != om.format {
            why(
                "pending or format",
                format!("{} image {:?}", detail(), oe.image.format),
            );
            return None;
        }
        let Ok(foot) = self.span(&om) else {
            why("span", detail());
            return None;
        };
        let Some((xfer, tight)) = self.land_xfer(runner, &om) else {
            why("no GPU layout", detail());
            return None;
        };
        Some(LandPlan {
            key: w.key,
            xfer,
            tight,
            block: om.block,
            base: w.base,
            foot,
        })
    }

    /// `model`'s texels as the GPU moves them: `detile.slang` jobs for
    /// Strata's model, else a (cached) console offset table.
    fn land_xfer(
        &mut self,
        runner: &ComputeRunner,
        model: &SurfaceModel,
    ) -> Option<(LandXfer, usize)> {
        if let Some((jobs, tight)) = model.gpu_detile_jobs() {
            return Some((LandXfer::Jobs(jobs), tight));
        }
        let d = model.desc;
        let key = OffsetTableKey {
            width: d.width,
            height: d.height,
            sw_mode: d.sw_mode,
            bpe: model.bpe,
            block: model.block,
            shape: model.shape,
            resource_mips: model.resource_mips,
            first_level: model.first_level,
            levels: model.levels,
            tight_rows: model.tight_rows,
        };
        if let Some(t) = self.offset_tables.get(&key) {
            let tight = t.count as usize * t.dwords as usize * 4;
            return Some((LandXfer::Table(t.clone()), tight));
        }
        let (table, tight) = model.console_offset_table()?;
        let count = u32::try_from(table.len()).ok()?;
        let mut buf = runner
            .alloc_bda_buffer((table.len() * 4).max(16) as u64)
            .ok()?;
        // SAFETY: the buffer holds `table.len()` u32s and is not in use yet.
        unsafe { buf.as_mut_slice::<u32>(table.len()).copy_from_slice(&table) };
        let t = std::sync::Arc::new(OffsetTable {
            buf,
            count,
            dwords: (model.bpe / 4) as u32,
        });
        // A few hundred layouts at most; past that, tables are not kept.
        if self.offset_tables.len() < 512 {
            self.offset_tables.insert(key, t.clone());
        }
        Some((LandXfer::Table(t), tight))
    }

    /// Lands `plans` (owed images) in title memory on the GPU, in the open
    /// batch, and refreshes `cont` (a cached texture over them, with its
    /// detile jobs) from there. On success the write-backs are paid: they
    /// are dropped, CPU reads of the memory wait for the GPU, and textures
    /// over it (but the landed ones and `cont`) are read again.
    fn land_gpu(
        &mut self,
        runner: &ComputeRunner,
        plans: &[LandPlan],
        cont: Option<(TextureKey, &LandXfer, usize, u32, u64, usize)>,
    ) -> bool {
        // The GPU may write a cached image: read-backs made before go.
        self.readback_cache.clear();
        let Some(uma) = self.title_uma.as_ref().and_then(|t| t.0.upgrade()) else {
            return false;
        };
        let bdas = {
            let resolve = |u: &crate::uma::UmaManager,
                           log: bool|
             -> Result<(Vec<u64>, Option<u64>), Option<(u64, u64)>> {
                let bda = |va: u64, len: u64| -> Option<u64> {
                    static MISSES: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    let Some((_, off, rem)) = u.buffer_at(va) else {
                        if log && MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                            eprintln!("[strata-gpu] landing: {va:#x}+{len:#x} has no GPU address");
                        }
                        return None;
                    };
                    if rem < len {
                        if log && MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                            eprintln!(
                                "[strata-gpu] landing: {va:#x}+{len:#x} spans imports (offset {off:#x}, {rem:#x} left)"
                            );
                        }
                        return None;
                    }
                    u.card_writes(runner, va, len);
                    // (Not seen by the watch until run G290's crash.)
                    crate::watch::note("texture landing on the card", va, len);
                    u.bda_of(va)
                };
                let mut owed = Vec::with_capacity(plans.len());
                for p in plans {
                    let Some(b) = bda(p.base, p.foot as u64) else {
                        return Err(Some((p.base, p.foot as u64)));
                    };
                    owed.push(b);
                }
                let cont_bda = match &cont {
                    Some(c) => match bda(c.4, c.5 as u64) {
                        Some(b) => Some(b),
                        None => return Err(Some((c.4, c.5 as u64))),
                    },
                    None => None,
                };
                Ok((owed, cont_bda))
            };
            let first = {
                let Ok(u) = uma.try_lock() else {
                    static BUSY: std::sync::Once = std::sync::Once::new();
                    BUSY.call_once(|| {
                        eprintln!("[strata-gpu] GPU landing refused (title memory busy)")
                    });
                    return false;
                };
                resolve(&u, RANGE_MATERIALIZER.get().is_none())
            };
            match first {
                Ok(v) => v,
                Err(Some((va, len))) if RANGE_MATERIALIZER.get().is_some() => {
                    let materialize = RANGE_MATERIALIZER.get().unwrap();
                    let _ = materialize(va, len);
                    let Ok(u) = uma.try_lock() else {
                        return false;
                    };
                    match resolve(&u, true) {
                        Ok(v) => v,
                        Err(Some((mva, mlen))) => {
                            static NOBDA: std::sync::Once = std::sync::Once::new();
                            NOBDA.call_once(|| {
                                eprintln!(
                                    "[strata-gpu] GPU landing refused (no contiguous GPU address at {mva:#x}+{mlen:#x})"
                                )
                            });
                            return false;
                        }
                        Err(None) => return false,
                    }
                }
                Err(Some((mva, mlen))) => {
                    static NOBDA: std::sync::Once = std::sync::Once::new();
                    NOBDA.call_once(|| {
                        eprintln!(
                            "[strata-gpu] GPU landing refused (no contiguous GPU address at {mva:#x}+{mlen:#x})"
                        )
                    });
                    return false;
                }
                Err(None) => return false,
            }
        };
        let landings: Vec<crate::images::AliasLanding<'_>> = plans
            .iter()
            .zip(&bdas.0)
            .map(|(p, &bda)| crate::images::AliasLanding {
                image: &self.textures[&p.key].image,
                xfer: p.xfer.as_xfer(),
                tight: p.tight,
                block: p.block,
                bda,
                foot: p.foot,
            })
            .collect();
        let cont_landing = match (&cont, bdas.1) {
            (Some(c), Some(bda)) => Some(crate::images::AliasLanding {
                image: &self.textures[&c.0].image,
                xfer: c.1.as_xfer(),
                tight: c.2,
                block: c.3,
                bda,
                foot: c.5,
            }),
            _ => None,
        };
        let done = runner.deferrable(|| runner.land_alias_gpu(&landings, cont_landing));
        drop(landings);
        if let Err(error) = done {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                eprintln!("[strata-gpu] GPU landing of owed images failed: {error}");
            }
            return false;
        }
        let landed: Vec<TextureKey> = plans.iter().map(|p| p.key).collect();
        self.late_write_backs.retain(|w| !landed.contains(&w.key));
        self.wb_gen = self.wb_gen.wrapping_add(1);
        self.sync_late_wb_len();
        let mut touched: Vec<(u64, u64, TextureKey)> = plans
            .iter()
            .map(|p| (p.base, p.foot as u64, p.key))
            .collect();
        if let Some(c) = &cont {
            touched.push((c.4, c.5 as u64, c.0));
        }
        for &(base, len, key) in &touched {
            if let Some(e) = self.textures.get_mut(&key) {
                // Current in VRAM; title memory is not hashed here.
                e.hash = e.hash.wrapping_add(1);
                e.chunk_hashes.clear();
                if let Some(m) = e.raw_mirror.take() {
                    runner.free_bda_buffer(m.0);
                }
            }
            self.self_patched.push((base, len, key));
        }
        let batches = crate::batch::thread_sent().0;
        for p in plans {
            self.landing.push(Landing {
                base: p.base,
                len: p.foot as u64,
                batches,
                sent: None,
            });
            crate::dirty_log::note(p.base, p.foot as u64);
            if let Some(f) = GPU_WROTE.get() {
                f(p.base, p.foot as u64);
            }
        }
        bind_stats::gpu_landed(plans.len() as u64);
        true
    }

    /// The owed images over texture `k` (`model`, `fl` bytes at `fb`) that are
    /// slices of it, or that it is slices of: arrays of one size and texel,
    /// a whole number of slices apart. (A cube of 6 drawn 3 slices at a time
    /// was paid by the CPU at each read: run G311, 32 ms of each frame.)
    fn owed_slices(
        &self,
        k: &TextureKey,
        model: &SurfaceModel,
        fb: u64,
        fl: u64,
        ft: u64,
        keep: Option<TextureKey>,
    ) -> OwedSlices {
        // One slice's bytes, where nothing but slices is in the span.
        let slice = |m: &SurfaceModel, len: u64| {
            let n = u64::from(m.shape.layers());
            (m.levels == 1
                && m.first_level == 0
                && m.resource_mips <= 1
                && m.desc.base_array == 0
                && !matches!(m.shape, ImageShape::D3 { .. })
                && len % n == 0)
                .then(|| len / n)
        };
        let mut found = OwedSlices {
            of: Vec::new(),
            all: false,
        };
        let Some(size) = slice(model, fl).filter(|_| self.title_paths && k.1 == 0) else {
            return found;
        };
        found.all = true;
        for w in self.late_wb_over(fb, fl.max(ft)) {
            if !w.overlaps_tex(fb, fl, ft) || Some(w.key) == keep {
                continue;
            }
            let part = Self::model(&w.words, w.depth).ok().filter(|m| {
                w.depth.is_none()
                    && slice(m, w.len) == Some(size)
                    && (m.desc.width, m.desc.height) == (model.desc.width, model.desc.height)
                    && m.desc.sw_mode == model.desc.sw_mode
                    && m.tight_rows == model.tight_rows
                    && m.bpe == model.bpe
                    && m.block == model.block
                    && fb.abs_diff(w.base) % size == 0
            });
            // Where each starts in the other, and how many they share.
            let copy = part.and_then(|m| {
                let ahead = (w.base.saturating_sub(fb) / size) as u32;
                let behind = (fb.saturating_sub(w.base) / size) as u32;
                let n = model
                    .shape
                    .layers()
                    .checked_sub(ahead)?
                    .min(m.shape.layers().checked_sub(behind)?);
                (n > 0).then_some(OwedSlice {
                    key: w.key,
                    epoch: w.epoch,
                    from: behind,
                    to: ahead,
                    count: n,
                })
            });
            match copy {
                Some(c) => found.of.push(c),
                None => found.all = false,
            }
        }
        // Where two share memory, the last written is copied last.
        found.of.sort_by_key(|c| c.epoch);
        found
    }

    /// Slices of the owed image `k` written since through views of their own
    /// are brought into it.
    fn newer_slices_into(
        &mut self,
        runner: &ComputeRunner,
        k: TextureKey,
    ) -> Result<(), TextureError> {
        let Some(at) = self.owed_by(&k).filter(|_| k.1 == 0) else {
            return Ok(());
        };
        let (w, synced) = (self.late_write_backs[at], self.textures[&k].wb_synced_gen);
        let newer = self
            .late_wb_over(w.base, w.len.max(w.tight_len))
            .any(|o| o.epoch > synced && o.conflicts(&k, w.base, w.len, w.tight_len));
        if newer {
            let model = Self::model(&w.words, None)?;
            let slices = self.owed_slices(&k, &model, w.base, w.len, w.tight_len, Some(k));
            if self.copy_slices(runner, k, false, &slices)? {
                bind_stats::slice_copied();
            }
        }
        Ok(())
    }

    /// Brings `slices` into the cached image `k` on the GPU; they stay owed.
    /// `false` (nothing done) where they are not all that is owed over it, or
    /// the rest of `k` has to come from title memory.
    fn copy_slices(
        &mut self,
        runner: &ComputeRunner,
        k: TextureKey,
        storage: bool,
        slices: &OwedSlices,
    ) -> Result<bool, TextureError> {
        let Some(e) = self.textures.get(&k).filter(|_| slices.all) else {
            return Ok(false);
        };
        let fits = |i: &GpuImage| {
            i.mips == 1 && crate::images::formats_copy_compatible(i.format, e.image.format)
        };
        let current = self.late_wb_keys.contains(&k)
            || match (e.watch, WATCH.get()) {
                (Some((token, _)), Some(w)) => {
                    (w.token)(e.base_address, e.footprint as u64) == Some(token)
                }
                (_, None) => crate::dirty_log::is_watched(e.base_address, e.footprint as u64),
                _ => false,
            };
        let new: Vec<&OwedSlice> = slices
            .of
            .iter()
            .filter(|c| c.epoch > e.wb_synced_gen)
            .collect();
        // Covered by them, those brought in before too: nothing of it is
        // title memory's.
        let has = |l| {
            slices
                .of
                .iter()
                .any(|c| (c.to..c.to + c.count).contains(&l))
        };
        let whole = (0..e.image.shape.layers()).all(has);
        if e.pending.is_some()
            || (storage && !e.image.storage)
            || !whole && (e.dirty || !current)
            || !new.iter().all(|c| {
                self.textures
                    .get(&c.key)
                    .is_some_and(|s| s.pending.is_none() && fits(&s.image))
            })
        {
            return Ok(false);
        }
        for c in &new {
            runner.deferrable(|| {
                let _gpu_label = crate::gpu_times::label_named("copy: slices of an array");
                runner.copy_image_subresource(
                    &self.textures[&c.key].image,
                    0,
                    c.from,
                    &e.image,
                    0,
                    c.to,
                    c.count,
                )
            })?;
        }
        let newest = new.last().map_or(0, |c| c.epoch);
        let e = self.textures.get_mut(&k).expect("found above");
        e.wb_synced_gen = e.wb_synced_gen.max(newest);
        e.dirty = false;
        Ok(true)
    }

    /// A sampled read of cached texture `k` (base `fb`, `fl` bytes) over
    /// memory of owed images: each owed image is retiled into
    /// title memory on the GPU and `k` detiled again from there, in the
    /// open batch, instead of a GPU read-back, a CPU retile and a full CPU
    /// re-read of `k` (`STRATA_GPU_LAND=0`: always the CPU way). An error says
    /// why not here (nothing changed).
    #[allow(clippy::too_many_arguments)]
    fn try_land_alias_gpu(
        &mut self,
        runner: &ComputeRunner,
        k: TextureKey,
        model: &SurfaceModel,
        fb: u64,
        fl: u64,
        ft: u64,
        keep: Option<TextureKey>,
    ) -> Result<(), &'static str> {
        if !Self::gpu_land_enabled() {
            return Err("turned off");
        }
        if PRESENT
            .get()
            .is_some_and(|present| model.absent_levels(present) != 0)
        {
            return Err("levels not in memory yet");
        }
        let have = match self.textures.get(&k) {
            Some(c) if c.pending.is_some() => return Err("its upload is under way"),
            Some(c) if c.image.storage => return Err("a storage image"),
            Some(c) if c.image.format != model.format => return Err("held in another format"),
            Some(c) if c.base_address != fb || c.footprint as u64 != fl => {
                return Err("held at another size");
            }
            Some(_) => true,
            None => false,
        };
        let mut owed: Vec<LateWriteBack> = self
            .late_write_backs
            .iter()
            .filter(|w| {
                w.overlaps_tex(fb, fl, ft) && !levels_apart(&w.key, &k) && Some(w.key) != keep
            })
            .cloned()
            .collect();
        if owed.is_empty() {
            return Err("nothing owed");
        }
        // Where two share memory, the last written lands last.
        owed.sort_by_key(|w| w.epoch);
        let mut plans = Vec::new();
        for w in &owed {
            plans.push(
                self.gpu_land_plan(runner, w)
                    .ok_or("an owed image has no GPU way")?,
            );
        }
        let (cont_xfer, cont_tight) = self
            .land_xfer(runner, model)
            .ok_or("its layout has no GPU way")?;
        // The whole image is taken from title memory again: one the title
        // wrote since, or one not made yet, comes out as it should too.
        // Watched before that, so a write from now on counts.
        let armed = WATCH.get().and_then(|w| (w.arm)(fb, fl));
        let stores = crate::dirty_log::gpu_raw_stores();
        if !have {
            self.make_unfilled(runner, k, model, fb, fl, ft)?;
        }
        if !self.land_gpu(
            runner,
            &plans,
            Some((k, &cont_xfer, cont_tight, model.block, fb, fl as usize)),
        ) {
            if !have && let Some(e) = self.textures.remove(&k) {
                self.unindex_texture(k, fb);
                self.destroy_entry(runner, e);
            }
            return Err("title memory was busy or refused it");
        }
        if let Some(e) = self.textures.get_mut(&k)
            && (e.dirty || !have)
        {
            e.dirty = false;
            e.watch = armed.map(|t| (t, stores));
        }
        Ok(())
    }

    /// Before the CPU reads a texture's bytes from title memory: waits for the
    /// images landed there. (Read at once, another view of that memory showed
    /// what was there before.) `true` where there were any.
    fn wait_landed(
        &mut self,
        runner: &ComputeRunner,
        base: u64,
        len: u64,
    ) -> Result<bool, crate::context::GpuError> {
        if self.landing.is_empty() {
            return Ok(false);
        }
        let end = base.saturating_add(len);
        let over = |l: &Landing| l.base < end && base < l.base + l.len;
        let (batches, last) = crate::batch::thread_sent();
        for l in &mut self.landing {
            if l.sent.is_none() && l.batches != batches {
                l.sent = Some(last);
            }
        }
        let done = runner.finished_submissions();
        self.landing.retain(|l| l.sent.is_none_or(|id| id >= done));
        if !self.landing.iter().any(over) {
            return Ok(false);
        }
        if self.landing.iter().any(|l| l.sent.is_none() && over(l)) {
            runner.flush_batch_async()?;
            let last = crate::batch::thread_sent().1;
            for l in &mut self.landing {
                l.sent.get_or_insert(last);
            }
        }
        let until = self.landing.iter().filter(|l| over(l));
        if let Some(id) = until.filter_map(|l| l.sent).max() {
            runner.wait_submissions_before(id + 1)?;
            self.landing.retain(|l| l.sent.is_none_or(|s| s > id));
        }
        bind_stats::landing_waits(1);
        Ok(true)
    }

    /// An image for the sampled T# `k`, nothing in it yet.
    fn make_unfilled(
        &mut self,
        runner: &ComputeRunner,
        k: TextureKey,
        model: &SurfaceModel,
        base: u64,
        len: u64,
        tight_len: u64,
    ) -> Result<(), &'static str> {
        if !matches!(model.shape, ImageShape::D2 { .. }) {
            return Err("not made yet, and not flat");
        }
        let (width, height) = level_extent(model.desc.width, model.desc.height, model.first_level);
        let [max_2d, _, _, max_layers] = runner.image_limits;
        if width.max(height) > max_2d
            || model.shape.layers() > max_layers
            || !runner.format_supports(model.format, vk::FormatFeatureFlags::SAMPLED_IMAGE)
        {
            return Err("not made yet, and cannot be");
        }
        let image = runner
            .create_image(&ImageSpec {
                format: model.format,
                width,
                height,
                shape: model.shape,
                mips: model.levels,
                storage: false,
                components: vk::ComponentMapping {
                    r: swizzle(model.desc.select[0]),
                    g: swizzle(model.desc.select[1]),
                    b: swizzle(model.desc.select[2]),
                    a: swizzle(model.desc.select[3]),
                },
            })
            .map_err(|_| "no memory for it")?;
        let slot = self.next_slot;
        self.next_slot += 1;
        self.key_by_slot.insert(slot, k);
        self.index_texture(k, base, len);
        self.textures.insert(
            k,
            Entry {
                image,
                hash: 0,
                chunk_hashes: Vec::new(),
                reuploads: 0,
                base_address: base,
                footprint: len as usize,
                tight_len,
                dirty: false,
                clean_epoch: 0,
                watch: None,
                wb_synced_gen: 0,
                written_gen: 0,
                pending: None,
                raw_mirror: None,
                skipped: 0,
                watch_epoch: 0,
                copied_layout: None,
                slot,
            },
        );
        Ok(())
    }

    /// A title copy of the whole of an owed image at `src` (console VA) to
    /// `dst`: the image is copied, on the GPU, into the one the same view of
    /// `dst` names, which is then owed there as if it had been drawn. Carries
    /// the stencil plane, which title memory does not hold. `false`: `src` is
    /// not one owed image of `len` bytes (nothing recorded).
    pub fn copy_owed_image(
        &mut self,
        runner: &ComputeRunner,
        src: u64,
        dst: u64,
        len: u64,
        write: WriteFn<'_>,
        read: ReadFn<'_>,
    ) -> bool {
        if len == 0 || dst & 0xff != 0 || self.late_write_backs.is_empty() {
            return false;
        }
        if src < dst.saturating_add(len) && dst < src.saturating_add(len) {
            return false;
        }
        self.apply_dirty_log();
        let mut hits = self
            .late_write_backs
            .iter()
            .filter(|w| w.overlaps(src, len));
        let (Some(w), None) = (hits.next().copied(), hits.next()) else {
            return false;
        };
        // All of the image, and nothing but it (the copy may take in the
        // padding after its last row).
        if w.base != src || len < w.tight_len || len >= w.len.saturating_add(0x1_0000) {
            return false;
        }
        let mut words = w.words;
        words[0] = (dst >> 8) as u32;
        words[1] = (words[1] & !0xff) | (dst >> 40) as u32 & 0xff;
        if ImageDescriptor::decode(words).base_address != dst {
            return false;
        }
        let to = key(&words, w.depth);
        if self.entry(runner, words, false, w.depth, read).is_err() {
            return false;
        }
        let (Some(a), Some(b)) = (self.textures.get(&w.key), self.textures.get(&to)) else {
            return false;
        };
        let (a, b) = (&a.image, &b.image);
        if a.format != b.format || a.shape != b.shape || a.mips != b.mips {
            return false;
        }
        let done = runner.deferrable(|| {
            (0..a.mips)
                .try_for_each(|m| runner.copy_image_subresource(a, m, 0, b, m, 0, a.shape.layers()))
        });
        if let Err(error) = done {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                eprintln!("[strata-gpu] GPU copy of an owed image failed: {error}");
            }
            return false;
        }
        if self
            .write_back_later(runner, words, w.depth, write, read)
            .is_err()
        {
            return false;
        }
        bind_stats::owed_copies(1);
        true
    }

    /// A title copy of `src..src + len` (console VA) into `dst` at
    /// `dst_off`, made on the GPU from the one owed image that holds every
    /// byte of it, when its title-memory form can be made on the GPU whole
    /// (no padding the retile leaves out). The image stays owed. `false`:
    /// not so (nothing recorded); the caller pays and copies as before.
    pub fn copy_from_owed(
        &mut self,
        runner: &ComputeRunner,
        src: u64,
        len: u64,
        dst: vk::Buffer,
        dst_off: u64,
    ) -> bool {
        if len == 0 || self.late_write_backs.is_empty() || !Self::gpu_land_enabled() {
            return false;
        }
        self.apply_dirty_log();
        let mut hits = self
            .late_write_backs
            .iter()
            .filter(|w| w.overlaps(src, len));
        let (Some(w), None) = (hits.next().copied(), hits.next()) else {
            return false;
        };
        if src < w.base || src + len > w.base + w.len {
            return false;
        }
        let Some(plan) = self.gpu_land_plan(runner, &w) else {
            return false;
        };
        if plan.tight != plan.foot {
            return false; // padding: bytes the retile does not write
        }
        let Some(e) = self.textures.get(&plan.key) else {
            return false;
        };
        let done = runner.deferrable(|| {
            runner.copy_owed_range(
                &e.image,
                plan.xfer.as_xfer(),
                plan.tight,
                plan.block,
                plan.foot,
                src - w.base,
                len,
                dst,
                dst_off,
            )
        });
        if let Err(error) = done {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                eprintln!("[strata-gpu] GPU copy out of an owed image failed: {error}");
            }
            return false;
        }
        bind_stats::owed_copies(1);
        true
    }

    /// [`Self::flush_write_backs_range`] for memory only GPU commands read
    /// next (a buffer or texture copy that runs on the GPU, or whose CPU
    /// fallback reads through `sync_for_read`): owed images that can land
    /// in title memory on the GPU do, the rest are paid the CPU way.
    pub fn flush_write_backs_range_for_gpu(
        &mut self,
        runner: &ComputeRunner,
        base: u64,
        len: u64,
    ) -> Result<(), TextureError> {
        if len == 0
            || self.late_write_backs.is_empty()
            || base >= self.late_wb_max
            || base.saturating_add(len) <= self.late_wb_min
        {
            return Ok(());
        }
        if !self.dirty_is_clean() {
            self.apply_dirty_log();
        }
        if self.late_wb_over(base, len).next().is_none() {
            return Ok(());
        }
        if Self::gpu_land_enabled() && self.title_uma.is_some() {
            let owed: Vec<LateWriteBack> = self
                .late_write_backs
                .iter()
                .filter(|w| w.overlaps(base, len))
                .cloned()
                .collect();
            let plans: Vec<LandPlan> = owed
                .iter()
                .filter_map(|w| self.gpu_land_plan(runner, w))
                .collect();
            if !plans.is_empty() {
                self.land_gpu(runner, &plans, None);
            }
        }
        self.flush_write_backs_over(runner, base, len, None)
    }

    #[inline]
    fn dirty_is_clean(&self) -> bool {
        match &self.dirty {
            Some(q) => q.is_empty(),
            None => crate::dirty_log::sharded_generation() == self.last_dirty_gen,
        }
    }

    /// Emits all queued [`PendingPartCopy`] records, grouping consecutive
    /// regions targeting the same `(TextureKey, vk::Buffer)` under one barrier
    /// and image layout transition pair.
    pub fn flush_part_copies(&mut self, runner: &ComputeRunner) {
        if self.pending_part_copies.is_empty() {
            return;
        }
        let queued = std::mem::take(&mut self.pending_part_copies);
        HAS_PENDING_PART_COPIES.store(false, std::sync::atomic::Ordering::Release);
        let mut i = 0;
        let mut regions = Vec::with_capacity(queued.len().min(64));
        while i < queued.len() {
            let (key, src) = (queued[i].key, queued[i].src);
            regions.clear();
            while i < queued.len() && queued[i].key == key && queued[i].src == src {
                regions.push(queued[i].region);
                i += 1;
            }
            if let Some(e) = self.textures.get(&key) {
                let _ = runner.deferrable(|| runner.copy_buffer_to_parts(&e.image, src, &regions));
            }
        }
    }

    /// A copy into a tiled texture was recorded (`c`; `base`: the texture's
    /// console address, `span`: what was written there, start and length). The
    /// images that show the same texture take the same texels from `src`, the
    /// copy's own source (buffer and the offset of its first byte), instead
    /// of being read again from memory and compared, for which the thread that
    /// draws waited for the copy (run G322: a fifth of its time, for a virtual
    /// texture's pages). `wrote` tells the watch and who else has to know.
    pub fn copied_into(
        &mut self,
        runner: &ComputeRunner,
        c: &crate::thin_list::TextureCopy,
        base: u64,
        span: (u64, u64),
        src: Option<(vk::Buffer, u64)>,
        wrote: impl FnOnce(),
    ) {
        if !self.dirty_is_clean() {
            self.apply_dirty_log();
        }
        let mut done = std::mem::take(&mut self.copied_done_scratch);
        done.clear();
        if let (Some((buffer, offset)), Some(t)) = (src, c.dst.tiling)
            && let [w, h, 1] = c.extent
            && (t.slice, t.depth, t.three_d) == (0, 1, false)
            && c.dst_origin[2] == 0
            && c.src.tiling.is_none()
            && c.src.bpe == c.dst.bpe
            && offset.is_multiple_of(u64::from(c.dst.bpe.max(4)))
            && c.src.row_pitch.is_multiple_of(u64::from(c.dst.bpe))
        {
            let cur_watch_ep = current_watch_epoch();
            let mut keys = std::mem::take(&mut self.copied_keys_scratch);
            keys.clear();
            if let Some(list) = self.by_base.get(&base) {
                keys.extend(list.iter().map(|&(k, _)| k));
            }
            for &k in &keys {
                let Some(e) = self.textures.get_mut(&k) else {
                    continue;
                };
                let current = !e.dirty
                    && e.pending.is_none()
                    && e.skipped == 0
                    && e.raw_mirror.is_none()
                    && e.base_address == base
                    && matches!(e.image.shape, ImageShape::D2 { layers: 0 | 1 })
                    && !is_depth_stencil(e.image.format)
                    && match (WATCH.get(), e.watch) {
                        (Some(w), Some((tok, _))) => {
                            let ok = (cur_watch_ep != 0
                                && (tok & 1) == 0
                                && e.watch_epoch == cur_watch_ep)
                                || (w.token)(base, e.footprint as u64) == Some(tok);
                            if ok {
                                e.watch_epoch = cur_watch_ep;
                            }
                            ok
                        }
                        // (Nothing watches: writes are told by the log alone.)
                        (w, _) => w.is_none(),
                    };
                if !current {
                    continue;
                }
                if !e
                    .copied_layout
                    .as_ref()
                    .is_some_and(|(m, _, _)| *m == t.mips)
                {
                    let Some(model) = Self::model_of_key(&k, t.mips).filter(|m| {
                        m.format == e.image.format
                            && matches!(m.repack(), Repack::None)
                            && (m.bpe, m.block) == (c.dst.bpe as usize, t.block)
                            && [m.desc.width, m.desc.height] == [t.width, t.height]
                            && m.desc.sw_mode == t.mode
                    }) else {
                        continue;
                    };
                    let Some(layout) = model.console_layout() else {
                        continue;
                    };
                    e.copied_layout = Some((t.mips, model, std::sync::Arc::new(layout)));
                }
                let Some((_, model, layout)) = e.copied_layout.as_ref() else {
                    continue;
                };
                let (model_first_level, model_levels) = (model.first_level, model.levels);
                let layout = std::sync::Arc::clone(layout);
                let [x, y] = [c.dst_origin[0], c.dst_origin[1]];
                let level = t.level.wrapping_sub(model_first_level);
                // (Another level than those it shows: nothing changed in it.)
                if level < model_levels.min(e.image.mips) {
                    let (lw, lh) = level_extent(t.width, t.height, t.level);
                    let at = [x * t.block, y * t.block];
                    if at[0] >= lw || at[1] >= lh {
                        continue;
                    }
                    let part = crate::texture_parts::Part {
                        level,
                        at,
                        size: [
                            ((x + w) * t.block).min(lw) - at[0],
                            ((y + h) * t.block).min(lh) - at[1],
                        ],
                        offset: 0,
                    };
                    let row = (c.src.row_pitch / u64::from(c.dst.bpe)) as u32 * t.block;
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .buffer_row_length(row)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(crate::images::data_aspect(e.image.format))
                                .mip_level(part.level)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D {
                            x: part.at[0] as i32,
                            y: part.at[1] as i32,
                            z: 0,
                        })
                        .image_extent(vk::Extent3D {
                            width: part.size[0],
                            height: part.size[1],
                            depth: 1,
                        });
                    self.pending_part_copies.push(PendingPartCopy {
                        key: k,
                        src: buffer,
                        region,
                    });
                    HAS_PENDING_PART_COPIES.store(true, std::sync::atomic::Ordering::Release);
                }
                let known = crate::texture_parts::forget(
                    &layout,
                    t.level,
                    [x, y],
                    [w, h],
                    &mut e.chunk_hashes,
                );
                if known.is_none() {
                    e.chunk_hashes.clear();
                }
                e.hash = e.hash.wrapping_add(1).max(1);
                bind_stats::container_patched();
                done.push(k);
            }
            keys.clear();
            self.copied_keys_scratch = keys;
        }
        wrote();
        crate::dirty_log::note(span.0, span.1);
        let post_watch_ep = current_watch_epoch();
        for &k in &done {
            let Some(e) = self.textures.get_mut(&k) else {
                continue;
            };
            if let (Some(w), Some((tok, _))) = (WATCH.get(), &mut e.watch) {
                let Some(now) = (w.token)(base, e.footprint as u64) else {
                    continue;
                };
                *tok = now;
                e.watch_epoch = post_watch_ep;
            }
            self.self_patched.push((span.0, span.1, k));
        }
        done.clear();
        self.copied_done_scratch = done;
        if self.pending_part_copies.len() >= 64 {
            self.flush_part_copies(runner);
        }
        if !self.dirty_is_clean() {
            self.apply_dirty_log();
        }
    }

    #[cfg(test)]
    pub(crate) fn image_of(&self, words: &[u32; 8]) -> Option<&GpuImage> {
        self.textures.get(&key(words, None)).map(|e| &e.image)
    }

    /// The surface a cached image was made of. A key leaves the levels of the
    /// whole resource out: `mips`.
    fn model_of_key(k: &TextureKey, mips: u32) -> Option<SurfaceModel> {
        let mut words = [0u32; 8];
        words[..5].copy_from_slice(&k.0);
        words[5] = TRAILER_MAGIC | TRAILER_CONSOLE_SWIZZLE | mips.wrapping_sub(1) << 4 & 0xf0 | k.2;
        (k.1 == 0)
            .then(|| Self::model(&words, None).ok())
            .flatten()
            .filter(|m| m.resource_mips == mips)
    }

    /// After Strata wrote a paid write-back's bytes to `base..base + len`:
    /// every other cached texture wholly containing that range and kept in a
    /// VRAM mirror gets only the changed chunks scattered into the mirror
    /// and detiled on the GPU, and stays clean. Re-reading and re-hashing
    /// the whole texture instead (a 7.6 MB BC7 array with small GPU-written
    /// images inside it, every frame) was ~40% of the replay thread (G90).
    fn patch_containers(
        &mut self,
        runner: &ComputeRunner,
        own: TextureKey,
        base: u64,
        len: u64,
        read: ReadFn<'_>,
    ) {
        if len == 0 || self.by_base.is_empty() {
            return;
        }
        let end = base.saturating_add(len);
        let lo = base.saturating_sub(self.max_footprint);
        let mut hits = Vec::new();
        for (&b, list) in self.by_base.range(lo..=base) {
            for &(ck, foot) in list {
                if ck != own && end <= b.saturating_add(foot) {
                    hits.push((ck, b));
                }
            }
        }
        for (ck, cb) in hits {
            let Some(e) = self.textures.get_mut(&ck) else {
                continue;
            };
            if e.dirty || e.pending.is_some() || e.base_address != cb {
                continue;
            }
            let Some(m) = &e.raw_mirror else {
                // A chain takes the levels still owed from their images and
                // the others from memory, where this one is now.
                e.dirty |= e.image.mips > 1;
                continue;
            };
            let chunks = e.footprint / CHUNK_BYTES;
            let first = (base - cb) as usize / CHUNK_BYTES;
            let last = ((end - cb) as usize).div_ceil(CHUNK_BYTES).min(chunks);
            if last <= first || m.0.size < (e.footprint as u64) {
                continue;
            }
            let at = cb + (first * CHUNK_BYTES) as u64;
            let n = (last - first) * CHUNK_BYTES;
            let Some(bytes) = read(at, n).filter(|b| b.len() == n) else {
                continue;
            };
            let dword0 = (first * CHUNK_BYTES / 4) as u32;
            let writes: Vec<(u32, u32)> = bytes
                .chunks_exact(4)
                .enumerate()
                .map(|(j, d)| {
                    (
                        dword0 + j as u32,
                        u32::from_le_bytes([d[0], d[1], d[2], d[3]]),
                    )
                })
                .collect();
            let jobs = std::sync::Arc::clone(&m.1);
            let done = runner.deferrable(|| {
                runner.patch_mirror_and_detile(
                    &e.image,
                    &m.0,
                    &writes,
                    &jobs.jobs,
                    jobs.tight_len,
                    jobs.block,
                )
            });
            if done.is_err() {
                continue;
            }
            if e.chunk_hashes.len() == chunks {
                for (i, c) in bytes.chunks_exact(CHUNK_BYTES).enumerate() {
                    e.chunk_hashes[first + i] = chunk_hash((first + i) as u32, c);
                }
                e.hash = fold_chunk_hashes(&e.chunk_hashes);
            } else {
                // Unknown now: a later full check uploads it once more.
                e.hash = e.hash.wrapping_add(1);
            }
            self.mirror_patches += 1;
            bind_stats::container_patched();
            self.self_patched.push((base, len, ck));
        }
    }

    /// The view of an owed image over the same texels as `words` (same
    /// base, kind, format, size, levels, first slice, tiling and component
    /// select; at least as many slices), if one is settled.
    fn owed_alias_view(
        &self,
        words: &[u32; 8],
        k: TextureKey,
        dim: ImageDim,
    ) -> Option<vk::ImageView> {
        let d = ImageDescriptor::decode(*words);
        // Most have none: by the index, not through the whole list twice.
        if self.owed_at(d.base_address).next().is_none() {
            return None;
        }
        let flags = trailer_flags(words).unwrap_or_default();
        let format = rgba8_order(
            texel_format(d.format).ok()?.0,
            flags & TRAILER_BGRA != 0,
            flags & TRAILER_SRGB != 0,
        );
        // Older than what the key's own image was written with: stale.
        let own = self
            .late_wb_keys
            .contains(&k)
            .then(|| self.late_write_backs.iter().find(|w| w.key == k))
            .flatten()
            .map_or(0, |w| w.epoch);
        // The last in the list that will do.
        let found = self.owed_at(d.base_address).filter_map(|w| {
            if w.key == k || w.epoch < own || w.depth.is_some() {
                return None;
            }
            let o = ImageDescriptor::decode(w.words);
            if !owed_alias_matches(&o, &d) {
                return None;
            }
            let e = self.textures.get(&w.key)?;
            if e.pending.is_some() || e.image.format != format {
                return None;
            }
            Some((std::ptr::from_ref(w), e.image.view_for(dim)?))
        });
        found.max_by_key(|f| f.0).map(|f| f.1)
    }

    /// Drops write-backs owed to images lying wholly inside `base..base +
    /// len`, memory a copy is about to overwrite: paying them first (a GPU
    /// read-back and wait per image) only for the copy to replace the bytes
    /// cost ~18% of the replay thread (run G85). Partial overlaps are kept
    /// for the caller to pay. Returns how many were dropped.
    pub fn drop_write_backs_inside(&mut self, base: u64, len: u64) -> usize {
        if self.late_write_backs.is_empty() || len == 0 {
            return 0;
        }
        let end = base.saturating_add(len);
        let before = self.late_write_backs.len();
        self.late_write_backs
            .retain(|w| !(w.base >= base && w.base.saturating_add(w.len) <= end));
        let dropped = before - self.late_write_backs.len();
        if dropped > 0 {
            self.wb_gen = self.wb_gen.wrapping_add(1);
            self.sync_late_wb_len();
            bind_stats::alias_dropped(dropped as u64);
        }
        dropped
    }

    /// Whether an image still owes `base..base + len` its bytes.
    pub fn owes_over(&self, base: u64, len: u64) -> bool {
        self.late_write_backs.iter().any(|w| w.overlaps(base, len))
    }

    /// [`Self::drop_write_backs_inside`] for every write-back overlapping
    /// `base..base + len`, all of which a copy of `len` bytes from `src` (its
    /// addresses) overwrites, except those it reads. One reaching past the range was paid clipped to it
    /// (a GPU wait) for bytes the copy then replaced, and the rest of it was
    /// left out all the same: run G265's frames each waited for the whole
    /// GPU over one 1280x720 image, ~28% of the replay thread.
    pub fn drop_write_backs_under(&mut self, base: u64, len: u64, src: [u64; 3]) -> usize {
        let before = self.late_write_backs.len();
        self.late_write_backs
            .retain(|w| !w.overlaps(base, len) || src.iter().any(|&s| w.overlaps(s, len)));
        let dropped = before - self.late_write_backs.len();
        if dropped > 0 {
            self.wb_gen = self.wb_gen.wrapping_add(1);
            self.sync_late_wb_len();
            bind_stats::alias_dropped(dropped as u64);
        }
        dropped
    }

    /// Lands the owed images over `base..base + len` in title memory on the
    /// GPU, in the open batch. `false`: one of them has only the CPU way
    /// (nothing changed).
    pub fn land_write_backs_over(&mut self, runner: &ComputeRunner, base: u64, len: u64) -> bool {
        let owed: Vec<LateWriteBack> = self
            .late_write_backs
            .iter()
            .filter(|w| w.overlaps(base, len))
            .copied()
            .collect();
        if owed.is_empty() {
            return true;
        }
        if !Self::gpu_land_enabled() || self.title_uma.is_none() {
            return false;
        }
        self.apply_dirty_log();
        let mut plans = Vec::with_capacity(owed.len());
        for w in &owed {
            match self.gpu_land_plan(runner, w) {
                Some(p) => plans.push(p),
                None => return false,
            }
        }
        self.land_gpu(runner, &plans, None)
    }

    /// Forgets any owed write-back tied to `k` (called when `k` is destroyed
    /// without replacement so `late_write_backs` never holds a dangling key).
    fn forget_write_back_key(&mut self, k: TextureKey) {
        let before = self.late_write_backs.len();
        self.late_write_backs.retain(|w| w.key != k);
        if self.late_write_backs.len() != before {
            self.sync_late_wb_len();
        }
    }

    /// Forgets write-backs owed to `base..base + len` (memory the title
    /// gave up, whose images are evicted).
    fn forget_write_backs_over(&mut self, base: u64, len: u64) {
        let before = self.late_write_backs.len();
        self.late_write_backs.retain(|w| !w.overlaps(base, len));
        if self.late_write_backs.len() != before {
            self.sync_late_wb_len();
        }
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
        self.write_back_as(runner, words, None, write, read, None)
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
        self.write_back_as(runner, words, Some(format), write, read, None)
    }

    fn write_back_as(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        depth: Option<vk::Format>,
        write: WriteFn<'_>,
        read: ReadFn<'_>,
        prefetched: Option<Vec<u8>>,
    ) -> Result<(), TextureError> {
        let model = Self::model(&words, depth)?;
        let d = model.desc;
        let footprint = self.span(&model)?;
        crate::watch::note("texture write-back", d.base_address, footprint as u64);
        if crate::watch::overlaps(d.base_address, footprint as u64) {
            crate::watch::describe_once(
                d.base_address,
                format!(
                    "texture write-back over the watched range: {footprint:#x} bytes, {model:?}, words {words:08x?}"
                ),
            );
        }
        let k = key(&words, depth);
        self.settle_entry(runner, k)?;
        let Some(e) = self.textures.get_mut(&k) else {
            return Ok(());
        };
        let bytes = e
            .image
            .tight_bytes(crate::images::element_bytes(e.image.format), model.block);
        let mut tight = match prefetched {
            Some(t) if t.len() == bytes => t,
            _ => runner.read_image_levels(&e.image, bytes, model.block)?,
        };
        if e.image.format != model.format {
            tight = rgba16_to_rgb9e5(&tight);
            // Keep the cached image consistent with the quantized guest bytes.
            runner.upload_image_levels(&e.image, &rgb9e5_to_rgba16(&tight), model.block)?;
        }
        let tight = model.title_tight(tight);
        // The image read above has already synchronized the GPU. For a
        // complete, tightly packed linear overwrite no old bytes survive,
        // so avoid synchronizing the mirror and reading it back a second time.
        let dst = if d.sw_mode == 0 && model.first_level == 0 && tight.len() == footprint {
            tight
        } else {
            // Preserve padding, unselected levels and shared mip tails.
            let mut dst = read(d.base_address, footprint).ok_or(TextureError::Read {
                addr: d.base_address,
                len: footprint,
            })?;
            model.retile_all(&tight, &mut dst)?;
            dst
        };
        if !write(d.base_address, &dst) {
            return Err(TextureError::Write(d.base_address));
        }
        e.hash = fnv(&dst); // what title memory now holds: no re-upload needed
        e.chunk_hashes.clear();
        if let Some(m) = e.raw_mirror.take() {
            runner.free_bda_buffer(m.0);
        }
        let written = dst.len() as u64;
        self.patch_containers(runner, k, d.base_address, written, read);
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
        // The GPU may write a cached image: read-backs made before go.
        self.readback_cache.clear();
        let _gpu_label = crate::gpu_times::label_named("texture clear");
        self.clear_aspects(
            runner,
            words,
            depth,
            true,
            true,
            color,
            depth_value,
            stencil,
            write,
            read,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clear_aspects(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        depth: Option<vk::Format>,
        clear_depth: bool,
        clear_stencil: bool,
        color: [u32; 4],
        depth_value: f32,
        stencil: u32,
        write: WriteFn<'_>,
        read: ReadFn<'_>,
    ) -> Result<(), TextureError> {
        if let Ok(model) = Self::model(&words, depth)
            && let Ok(len) = self.span(&model)
        {
            let base = model.desc.base_address;
            let end = base.saturating_add(len as u64);
            let k = key(&words, depth);
            let before = self.late_write_backs.len();
            self.late_write_backs.retain(|w| {
                !(w.key != k
                    && w.base >= base
                    && w.base.saturating_add(w.len) <= end
                    && replaces(&k, &w.key))
            });
            if self.late_write_backs.len() != before {
                self.sync_late_wb_len();
            }
        }
        let img = self.entry(runner, words, false, depth, read)?;
        runner.deferrable(|| {
            runner.clear_image_aspects(img, clear_depth, clear_stencil, color, depth_value, stencil)
        })?;
        self.write_back_later(runner, words, depth, write, read)?;
        if depth.is_some() && clear_stencil {
            self.stencil_written(words);
        }
        Ok(())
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
        self.flush_part_copies(runner);
        self.stamps.note(0, u64::MAX);
        self.destroy_lookup(runner);
        self.late_write_backs.clear();
        self.sync_late_wb_len();
        self.by_base.clear();
        self.max_footprint = 0;
        self.small_max_footprint = 0;
        self.large_textures.clear();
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
    #[test]
    fn compact_channels_reuses_the_host_buffer() {
        let input: Vec<u8> = (0..24).collect();
        let ptr = input.as_ptr();
        let depth = super::compact_channels(input, 8, 4);
        assert_eq!(depth.as_ptr(), ptr);
        assert_eq!(depth, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19]);
    }

    #[test]
    fn a_console_volume_is_read_to_its_last_slab() {
        // The T#s G251 bound as zeros: BC5 128x128x128 with 8 mips, and a
        // 32x32x32 volume, both `SW_4KB_S`.
        for (t, slabs) in [
            (
                [
                    0x4804_0000,
                    0xc750_0000,
                    0x001f_c01f,
                    0xa057_0fac,
                    0x7f,
                    0,
                    0,
                    0x80,
                ],
                16,
            ),
            (
                [
                    0x4800_0c00,
                    0xc320_0000,
                    0x0007_c007,
                    0xa050_0fac,
                    0x1f,
                    0,
                    0,
                    0x80,
                ],
                0,
            ),
        ] {
            let model = TextureCache::model(&t, None).unwrap();
            let layout = model.console_layout().expect("a console layout");
            assert!(layout.thick);
            let foot = model.footprint().unwrap();
            assert_eq!(foot as u64, layout.total_size);
            if slabs != 0 {
                assert_eq!(foot, 0x2b000 * slabs);
            }
            let src: Vec<u8> = (0..foot).map(|i| (i / 251 + i) as u8).collect();
            let tight = model.detile_all(&src).unwrap();
            let mut back = src.clone();
            model.retile_all(&tight, &mut back).unwrap();
            assert_eq!(back, src);
        }
    }

    #[test]
    fn texture_span_rejects_corrupt_ranges_before_reading() {
        let pool = 8000u64 << 20;
        assert_eq!(
            super::checked_texture_span(0x10000, 2 << 30, pool).unwrap(),
            2 << 30
        );
        assert!(super::checked_texture_span(0x10000, 1 << 44, pool).is_err());
        assert!(super::checked_texture_span(u64::MAX - 1, 4, pool).is_err());
        assert!(super::checked_texture_span(0x10000, 0, pool).is_err());
    }

    use super::*;

    #[test]
    fn deferred_write_back_overlap_uses_nonempty_half_open_ranges() {
        let write = LateWriteBack {
            key: key(&[0; 8], None),
            words: [0; 8],
            depth: None,
            base: 100,
            len: 20,
            tight_len: 20,
            epoch: 0,
            touched_memo_seq: 0,
            touched_lookup_seq: 0,
        };
        assert!(write.overlaps(99, 2));
        assert!(write.overlaps(119, 2));
        assert!(!write.overlaps(80, 20));
        assert!(!write.overlaps(120, 1));
        assert!(!write.overlaps(110, 0));
    }

    #[test]
    fn a_reader_swizzle_differs_from_the_writer_identity_only_by_channel() {
        use vk::ComponentSwizzle as S;
        let identity = vk::ComponentMapping::default();
        let rgba = vk::ComponentMapping {
            r: S::R,
            g: S::G,
            b: S::B,
            a: S::A,
        };
        let alpha_red = vk::ComponentMapping {
            r: swizzle(Select::Zero),
            g: swizzle(Select::Zero),
            b: swizzle(Select::Zero),
            a: swizzle(Select::X),
        };
        assert!(same_mapping(identity, rgba));
        assert!(!same_mapping(identity, alpha_red));
        assert!(same_mapping(alpha_red, alpha_red));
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

    /// The junk T#s of run G276: refused before a byte is read, and the
    /// biggest real image is not.
    #[test]
    fn oversized_sampled_images_are_refused_unread() {
        let mut big = desc(16384, 16384, 9);
        big.base_address = 0x1_0000_0000;
        let mut bc = big;
        bc.format = 119;
        bc.last_level = 14;
        assert_eq!(implausible_sampled_t(&bc.encode()), None);
        let model = TextureCache::model(&bc.encode(), None).unwrap();
        assert!(model.footprint().unwrap() < MAX_SAMPLED_FOOTPRINT);
        // Clamped by the console, not junk; the wrong way round is.
        let mut long = desc(64, 64, 9);
        long.base_address = 0x1_0000_0000;
        long.last_level = 12;
        assert_eq!(implausible_sampled_t(&long.encode()), None);
        (long.base_level, long.last_level) = (3, 1);
        assert_eq!(implausible_sampled_t(&long.encode()), Some("mip range"));
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let mut cache = TextureCache::new();
        cache.set_guest_bytes(16 << 30);
        let read = |_: u64, _: usize| -> Option<Vec<u8>> { panic!("read a junk image") };
        let made = cache.texture_dim(&runner, big.encode(), false, ImageDim::D2, &read);
        assert!(
            matches!(made, Err(TextureError::Oversized { .. })),
            "{made:?}"
        );
    }

    #[test]
    fn implausible_uav_descriptors_are_named() {
        let mut d = desc(1920, 1080, 27);
        d.base_address = 0x1_0000_0000;
        assert_eq!(implausible_storage_t(&d.encode()), None);
        let mut mips = d;
        mips.last_level = 12;
        assert_eq!(implausible_storage_t(&mips.encode()), Some("mip range"));
        let mut huge = desc(16384, 16384, 9);
        huge.base_address = 0x1_0000_0000;
        huge.kind = ImageKind::Tex2DArray;
        huge.depth = 64;
        assert_eq!(implausible_storage_t(&huge.encode()), Some("footprint"));
        let mut slices = d;
        slices.kind = ImageKind::Tex2DArray;
        slices.depth = 4;
        slices.base_array = 4;
        assert_eq!(implausible_storage_t(&slices.encode()), Some("array range"));
        let mut volume = d;
        volume.kind = ImageKind::Tex3D;
        volume.width = 4096;
        assert_eq!(
            implausible_storage_t(&volume.encode()),
            Some("volume extent")
        );
        let mut variable = d;
        variable.sw_mode = 13;
        assert_eq!(
            implausible_storage_t(&variable.encode()),
            Some("variable swizzle mode")
        );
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
        for sw in [8u8, 16, 17, 20, 23, 24] {
            assert!(source_layout(&desc(8, 8, sw), 4).is_ok(), "sw_mode {sw}");
        }
        assert!(matches!(
            source_layout(&desc(8, 8, 32), 4),
            Err(TextureError::SwizzleMode(32))
        ));
    }

    #[test]
    fn gpu_detile_jobs_reproduce_the_cpu_detiler() {
        // Morton 2D array: 2 layers, levels 0..=2, RGBA8.
        let mut d = desc(40, 24, 9);
        d.kind = ImageKind::Tex2DArray;
        d.depth = 2;
        d.last_level = 2;
        let m = TextureCache::model(&d.encode(), None).unwrap().strata();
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
        for (sw, format) in [(0u8, 56u16), (25, 56), (26, 109)] {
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
        // SW_64KB_R_X is the console's own layout (exact X equation), so it
        // detiles on the CPU from `strata_formats`, not `detile.slang`.
        let mut d = desc(21, 10, 27);
        d.format = 121;
        let m = TextureCache::model(&d.encode(), None).unwrap();
        assert!(m.console_layout().is_some() && m.gpu_detile_jobs().is_none());
        // All 32 GFX10 swizzle modes (0..=31) are now modelled on both CPU and GPU.
        assert!(
            TextureCache::model(&desc(16, 16, 24).encode(), None)
                .is_ok_and(|m| m.gpu_detile_jobs().is_some())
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

    /// A streamed texture whose finest level has no memory yet is the size of
    /// its next level, holds that one's texels, and grows once it arrives.
    #[test]
    fn a_texture_starts_at_the_first_level_in_memory() {
        use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
        // What is there of the one texture this test makes; other tests' all is.
        static AT: AtomicU64 = AtomicU64::new(0);
        static HAS: AtomicU64 = AtomicU64::new(0);
        fn present(va: u64, len: u64) -> bool {
            va != AT.load(SeqCst) || len <= HAS.load(SeqCst)
        }
        let mut d = desc(512, 512, 9);
        d.last_level = 9;
        let base = 0x7e_5a00_0000u64;
        d.base_address = base;
        let mut words = d.encode();
        words[5] |= 9 << 4;
        let model = TextureCache::model(&words, None).unwrap();
        let layout = model.console_layout().expect("console layout");
        let whole = model.footprint().unwrap();
        let end = |l: usize| layout.mips[l].offset + layout.mips[l].size_bytes;
        assert!(end(1) < end(0) && !layout.mips[1].in_tail);
        let has = |n: u64| move |_: u64, len: u64| len <= n;
        assert_eq!(model.absent_levels(has(whole as u64)), 0);
        assert_eq!(model.absent_levels(has(end(0) - 1)), 1);
        assert_eq!(model.absent_levels(has(end(1))), 1);
        assert_eq!(model.absent_levels(has(end(1) - 1)), 2);
        assert_eq!(model.absent_levels(has(0)), 0, "nothing there: as ever");

        let Ok(runner) = ComputeRunner::new() else {
            assert!(!crate::context::require_gpu_from_env());
            return;
        };
        let bytes: Vec<u8> = (0..whole).map(|i| (i * 31 ^ (i >> 7)) as u8).collect();
        let tight = model.detile_levels(&bytes).unwrap();
        let first = 512 * 512 * 4;
        AT.store(base, SeqCst);
        HAS.store(end(1), SeqCst);
        set_present(present);
        let read = |at: u64, len: usize| {
            assert!(at == base && len as u64 <= HAS.load(SeqCst), "read past it");
            Some(bytes[..len].to_vec())
        };
        let mut cache = TextureCache::default();
        let k = key(&words, None);
        let look = |cache: &mut TextureCache, size: u32, texels: &[u8]| {
            cache.texture(&runner, words, false, &read).unwrap();
            let e = &cache.textures[&k];
            assert_eq!((e.image.width, e.footprint), (size, whole));
            assert_eq!(e.image.mips, size.ilog2() + 1);
            let held = runner.read_image_levels(&e.image, texels.len(), 1).unwrap();
            assert!(held == texels, "{size} texels wide");
        };
        look(&mut cache, 256, &tight[first..]);
        look(&mut cache, 256, &tight[first..]);
        HAS.store(whole as u64, SeqCst);
        look(&mut cache, 512, &tight);
        // The title takes the finest one back.
        HAS.store(end(1), SeqCst);
        look(&mut cache, 256, &tight[first..]);
        cache.destroy(&runner);
    }

    #[test]
    fn console_tiled_textures_use_the_console_layout() {
        use strata_formats::texture::{Dimension, SurfaceDesc, SurfaceLayout, Swizzle};
        // 64KB_S RGBA8 with 3 mips (MAX_MIP 2): the console places mip 0 last.
        let mut d = desc(300, 200, 9);
        d.last_level = 2;
        let mut words = d.encode();
        words[5] |= 2 << 4;
        let m = TextureCache::model(&words, None).unwrap();
        assert_eq!(m.resource_mips, 3);
        let layout = m.console_layout().expect("console layout");
        let reference = SurfaceLayout::compute(&SurfaceDesc {
            dimension: Dimension::Tex2d,
            width: 300,
            height: 200,
            depth: 1,
            mips: 3,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: Swizzle(9),
        })
        .unwrap();
        assert_eq!(m.footprint().unwrap() as u64, reference.total_size);
        assert!(m.gpu_detile_jobs().is_none());
        // Every element lands where the layout (what XG tells the title) puts it.
        let mut src = vec![0u8; m.footprint().unwrap()];
        for mip in 0..3u32 {
            let lm = &layout.mips[mip as usize];
            for y in 0..lm.height {
                for x in 0..lm.width {
                    let at = reference.element_offset(mip, 0, x, y, 0).unwrap() as usize;
                    src[at..at + 4].copy_from_slice(&[mip as u8, x as u8, y as u8, 0xaa]);
                }
            }
        }
        let tight = m.detile_levels(&src).unwrap();
        let mut at = 0;
        for mip in 0..3u32 {
            let lm = &layout.mips[mip as usize];
            for y in 0..lm.height {
                for x in 0..lm.width {
                    assert_eq!(&tight[at..at + 4], &[mip as u8, x as u8, y as u8, 0xaa]);
                    at += 4;
                }
            }
        }
        let mut back = vec![0u8; src.len()];
        m.retile_all(&tight, &mut back).unwrap();
        assert_eq!(back, src);
        // Descriptors Strata built keep its own model.
        assert!(m.strata().console_layout().is_none());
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
        let m = TextureCache::model(&c.encode(), None).unwrap().strata();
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
    fn thirty_two_bit_integer_images_read_through_float_views() {
        assert_eq!(texel_format(75).unwrap().0, vk::Format::R32G32B32A32_SFLOAT);
        assert_eq!(texel_format(20).unwrap().0, vk::Format::R32_SFLOAT);
        assert_eq!(texel_format(62).unwrap().0, vk::Format::R32G32_SFLOAT);
        // 8- and 16-bit channels are widened to 32-bit host channels.
        assert_eq!(
            texel_format(60).unwrap(),
            (vk::Format::R32G32B32A32_SFLOAT, 4, 1)
        );
        assert_eq!(texel_format(5).unwrap(), (vk::Format::R32_SFLOAT, 1, 1));
        assert_eq!(texel_format(11).unwrap(), (vk::Format::R32_SFLOAT, 2, 1));
        assert!(reads_integer_bits(5) && reads_integer_bits(60) && !reads_integer_bits(56));
    }

    #[test]
    fn narrow_integer_texels_widen_and_narrow_back() {
        let model = |format: u16| {
            let mut d = desc(2, 1, 0);
            d.format = format;
            TextureCache::check(&d.encode()).unwrap()
        };
        // 8_8_8_8_UINT: each byte a 32-bit channel.
        let m = model(60);
        let title = vec![1, 2, 0xff, 4, 5, 6, 7, 8];
        let host = m.host_tight(title.clone());
        assert_eq!(
            &host[..16],
            &[1, 0, 0, 0, 2, 0, 0, 0, 0xff, 0, 0, 0, 4, 0, 0, 0]
        );
        assert_eq!(m.title_tight(host), title);
        // 16_SINT (12): sign-extended.
        let m = model(12);
        let host = m.host_tight(vec![0xfe, 0xff, 3, 0]);
        assert_eq!(host, [0xfe, 0xff, 0xff, 0xff, 3, 0, 0, 0]);
        assert_eq!(m.title_tight(host), [0xfe, 0xff, 3, 0]);
        // A float format is copied as is.
        let m = model(56);
        assert_eq!(m.host_tight(vec![9; 8]), vec![9; 8]);
        assert!(m.gpu_detile_jobs().is_some());
        assert!(model(60).gpu_detile_jobs().is_none());
    }

    #[test]
    fn forget_write_back_key_drops_dangling_entry_and_updates_index() {
        let mut cache = TextureCache::new();
        let d = desc(1280, 720, 0);
        let words = d.encode();
        let k = key(&words, None);
        cache.late_write_backs.push(LateWriteBack {
            key: k,
            words,
            depth: None,
            base: d.base_address,
            len: 0x384000,
            tight_len: 0x384000,
            epoch: 1,
            touched_memo_seq: 0,
            touched_lookup_seq: 0,
        });
        cache.sync_late_wb_len();
        assert_eq!(cache.late_write_back_count(), 1);
        cache.forget_write_back_key(k);
        assert_eq!(cache.late_write_back_count(), 0);
        assert!(cache.late_wb_index.is_empty());
        assert_eq!(
            cache.late_wb_len.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
    }

    /// Run G263: every write anywhere built the index again.
    #[test]
    fn writes_elsewhere_leave_the_owed_index_as_it_is() {
        let mut cache = TextureCache::new();
        let d = desc(1280, 720, 0);
        let words = d.encode();
        cache.late_write_backs.push(LateWriteBack {
            key: key(&words, None),
            words,
            depth: None,
            base: d.base_address,
            len: 0x384000,
            tight_len: 0x384000,
            epoch: 1,
            touched_memo_seq: 0,
            touched_lookup_seq: 0,
        });
        cache.sync_late_wb_len();
        let version = cache.owed_version;
        cache.mark_dirty_runs(&[(d.base_address + 0x40_0000, 0x1000)]);
        assert_eq!(cache.owed_version, version);
        assert_eq!(cache.late_write_back_count(), 1);
        // The table of looked-up textures hears of the one that comes or
        // goes, not of those still owed (run G289).
        cache.lookup_on = true;
        cache.sync_late_wb_len();
        cache.touched.clear();
        let mut other = desc(64, 64, 0);
        other.base_address = d.base_address + 0x100_0000;
        cache.late_write_backs.push(LateWriteBack {
            key: key(&other.encode(), None),
            words: other.encode(),
            depth: None,
            base: other.base_address,
            len: 0x4000,
            tight_len: 0x4000,
            epoch: 2,
            touched_memo_seq: 0,
            touched_lookup_seq: 0,
        });
        cache.sync_late_wb_len();
        assert_eq!(cache.touched, [(other.base_address, 0x4000)]);
        cache.touched.clear();
        cache.late_write_backs.pop();
        cache.sync_late_wb_len();
        assert_eq!(cache.touched, [(other.base_address, 0x4000)]);
        let version = cache.owed_version;
        cache.mark_dirty_runs(&[(d.base_address + 0x1000, 0x1000)]);
        assert_ne!(cache.owed_version, version);
        assert_eq!(cache.late_write_back_count(), 0);
        assert!(cache.late_wb_index.is_empty());
        assert_eq!(cache.superseded_write_back_count(), 1);
    }

    #[test]
    fn a_pushed_write_back_leaves_the_index_as_a_rebuild_would() {
        let mut cache = TextureCache::new();
        cache.lookup_on = true;
        let mut seed = 0x1234_5678u64;
        let mut rand = |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % n
        };
        for i in 0..200u32 {
            let mut d = desc(64, 64, 0);
            // Keys differ by base.
            d.base_address = 0x10_0000 + u64::from((i * 37) % 200) * 0x100;
            let words = d.encode();
            let len = rand(40) * 0x80;
            cache.late_write_backs.push(LateWriteBack {
                key: key(&words, None),
                words,
                depth: None,
                base: d.base_address,
                len,
                tight_len: len + rand(3) * 0x700,
                epoch: u64::from(i),
                touched_memo_seq: 0,
                touched_lookup_seq: 0,
            });
            cache.touched.clear();
            cache.note_owed_pushed();
            let got = (
                cache.late_wb_index.clone(),
                cache.late_wb_prefix_end.clone(),
                (cache.late_wb_min, cache.late_wb_max, cache.late_wb_index_of),
                cache.late_wb_keys.len(),
                cache.owed_told.len(),
                cache.touched.clone(),
            );
            assert_eq!(
                got.5,
                [(
                    d.base_address,
                    cache.late_write_backs[i as usize]
                        .len
                        .max(cache.late_write_backs[i as usize].tight_len)
                )]
            );
            cache.sync_late_wb_len();
            assert_eq!(got.0, cache.late_wb_index);
            assert_eq!(got.1, cache.late_wb_prefix_end);
            assert_eq!(
                got.2,
                (cache.late_wb_min, cache.late_wb_max, cache.late_wb_index_of)
            );
            assert_eq!(got.3, cache.late_wb_keys.len());
            assert_eq!(got.4, cache.owed_told.len());
        }
    }

    #[test]
    fn what_one_of_two_lists_lacks_is_what_two_sets_differ_in() {
        let mut x = 5u64;
        let mut next = move |m: u64| {
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d).rotate_left(17) ^ 0x9e37;
            x % m
        };
        for _ in 0..500 {
            let mut list = || {
                let n = next(30);
                let mut v: Vec<u64> = (0..n).map(|_| next(40)).collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            let (a, b) = (list(), list());
            let mut got = Vec::new();
            only_in_one(&a, &b, |v| got.push(v));
            let (a, b): (std::collections::BTreeSet<u64>, _) =
                (a.into_iter().collect(), b.into_iter().collect());
            assert_eq!(got, a.symmetric_difference(&b).copied().collect::<Vec<_>>());
        }
    }

    /// `cargo test --release -p strata-gpu owed_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn owed_cost() {
        for n in [32u64, 256] {
            let mut cache = TextureCache::new();
            cache.lookup_on = true;
            let words = desc(64, 64, 0).encode();
            let owed: Vec<LateWriteBack> = (0..n)
                .map(|i| {
                    let mut d = desc(64, 64, 0);
                    d.base_address = 0x10_0000 + (i * 37 % n) * 0x1_0000;
                    LateWriteBack {
                        key: key(&d.encode(), None),
                        words,
                        depth: None,
                        base: d.base_address,
                        len: 0x4000,
                        tight_len: 0x4000,
                        epoch: i,
                        touched_memo_seq: 0,
                        touched_lookup_seq: 0,
                    }
                })
                .collect();
            // As it was: a new set of them all, and what two sets differ in.
            type Set = strata_shader::fast_hash::HashSet<(TextureKey, u64, u64)>;
            let mut told = Set::default();
            let t = std::time::Instant::now();
            for _ in 0..2000 {
                let now: Set = owed
                    .iter()
                    .map(|w| (w.key, w.base, w.len.max(w.tight_len)))
                    .collect();
                for x in told.symmetric_difference(&now) {
                    std::hint::black_box(x);
                }
                told = now;
            }
            let old = t.elapsed() / 2000;
            cache.late_write_backs = owed;
            cache.touch_owed_changes();
            let t = std::time::Instant::now();
            for _ in 0..2000 {
                cache.touch_owed_changes();
            }
            println!(
                "{n} owed: sets {old:?}, sorted lists {:?}",
                t.elapsed() / 2000
            );
            cache.late_write_backs.clear();
        }
    }

    #[test]
    fn the_owed_index_misses_no_overlapping_write_back() {
        let mut cache = TextureCache::new();
        let mut seed = 0x9e37_79b9u64;
        let mut rand = |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % n
        };
        for i in 0..300u32 {
            let mut d = desc(64, 64, 0);
            d.base_address = 0x10_0000 + rand(4000) * 0x100;
            let words = d.encode();
            let len = rand(40) * 0x80;
            cache.late_write_backs.push(LateWriteBack {
                key: key(&words, None),
                words,
                depth: None,
                base: d.base_address,
                len,
                tight_len: len + rand(3) * 0x700,
                epoch: u64::from(i),
                touched_memo_seq: 0,
                touched_lookup_seq: 0,
            });
        }
        cache.sync_late_wb_len();
        let mut hits = 0;
        for i in 0..3000 {
            if i == 2000 {
                // An index built for another list is not trusted.
                cache.late_write_backs.truncate(200);
            }
            let base = 0x10_0000 + rand(4100) * 0x100;
            let len = rand(30) * 0x100;
            let tight = len + rand(2) * 0x900;
            let over =
                |w: &LateWriteBack| w.overlaps_tex(base, len, tight) || w.overlaps(base, len);
            let mut want: Vec<_> = cache
                .late_write_backs
                .iter()
                .filter(|w| over(w))
                .map(|w| w.epoch)
                .collect();
            let mut got: Vec<_> = cache
                .late_wb_over(base, len.max(tight))
                .filter(|w| over(w))
                .map(|w| w.epoch)
                .collect();
            want.sort_unstable();
            got.sort_unstable();
            hits += want.len();
            assert_eq!(got, want, "{base:#x}+{len:#x} ({tight:#x})");
            // Exactly at a base, against the whole list (one that has one).
            let at = cache.late_write_backs[i % 200].base;
            let mut want: Vec<_> = (cache.late_write_backs.iter())
                .filter(|w| w.base == at && w.len != 0)
                .map(|w| w.epoch)
                .collect();
            let mut got: Vec<_> = (cache.owed_at(at))
                .filter(|w| w.len != 0)
                .map(|w| w.epoch)
                .collect();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "{at:#x}");
        }
        assert!(hits > 1000, "{hits}");
    }

    #[test]
    fn owed_alias_requires_exact_depth_for_3d_but_allows_extra_array_slices() {
        let mut owned = desc(8, 8, 0);
        owned.kind = ImageKind::Tex3D;
        owned.depth = 16;
        let mut sampled = owned;
        sampled.depth = 8;
        assert!(!owed_alias_matches(&owned, &sampled));
        sampled.depth = 16;
        assert!(owed_alias_matches(&owned, &sampled));

        owned.kind = ImageKind::Tex2DArray;
        sampled.kind = ImageKind::Tex2DArray;
        owned.depth = 16;
        sampled.depth = 8;
        assert!(owed_alias_matches(&owned, &sampled));
    }

    #[test]
    fn rgb32_formats_pad_to_rgba32_and_compact_back() {
        let model = |format: u16| {
            let mut d = desc(1, 1, 0);
            d.format = format;
            TextureCache::check(&d.encode()).unwrap()
        };
        let m = model(72); // 32_32_32_UINT
        assert_eq!(m.format, vk::Format::R32G32B32A32_SFLOAT);
        let title = [11u32, 22, 33]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let host = m.host_tight(title.clone());
        assert_eq!(host.len(), 16);
        assert_eq!(&host[..12], &title[..]);
        assert_eq!(u32::from_le_bytes(host[12..16].try_into().unwrap()), 1);
        assert_eq!(m.title_tight(host), title);

        let mf = model(74); // 32_32_32_FLOAT
        assert_eq!(mf.format, vk::Format::R32G32B32A32_SFLOAT);
        let host_f = mf.host_tight(title.clone());
        assert_eq!(f32::from_le_bytes(host_f[12..16].try_into().unwrap()), 1.0);
        assert_eq!(mf.title_tight(host_f), title);
    }

    #[test]
    fn unorm_10_11_11_texels_round_trip_through_rgba16() {
        let mut d = desc(4, 1, 0);
        d.format = 30;
        let m = TextureCache::check(&d.encode()).unwrap();
        assert_eq!((m.format, m.bpe), (vk::Format::R16G16B16A16_UNORM, 4));
        let words: [u32; 4] = [0, 0x7ff, 0x7ff << 11 | 0x3ff << 22, 0x1234_5678];
        let title: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let host = m.host_tight(title.clone());
        assert_eq!(&host[8..16], &[0xff, 0xff, 0, 0, 0, 0, 0xff, 0xff]);
        assert_eq!(&host[16..24], &[0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
        assert_eq!(m.title_tight(host), title);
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
        for fmt in [48u16, 54, 33] {
            assert!(
                TextureCache::check(&{
                    let mut d = desc(8, 8, 0);
                    d.format = fmt;
                    d.encode()
                })
                .is_ok(),
                "packed format {fmt} should be supported"
            );
        }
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

/// Returns `true` when partial hash-checked texture detiling is enabled.
pub fn partial_detile_enabled() -> bool {
    crate::envx::var("STRATA_PARTIAL_DETILE")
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
            entries: HashMap::default(),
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
            host_textures: HashMap::default(),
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
            resource_mips: 0,
            tight_rows: false,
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

    #[test]
    fn a_title_write_cancels_an_owed_write_back() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut d = ImageDescriptor::decode([0; 8]);
        (d.width, d.height, d.sw_mode, d.format) = (8, 8, 0, 56);
        d.kind = ImageKind::Tex2D;
        d.depth = 1;
        d.select = [Select::X, Select::Y, Select::Z, Select::W];
        let (_, footprint) = source_layout(&d, 4).unwrap();
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; footprint]));
        let mut words = d.encode();
        words[5] = TRAILER_MAGIC;
        let mut cache = TextureCache::new();
        let (mem_r, mem_w) = (std::sync::Arc::clone(&mem), std::sync::Arc::clone(&mem));
        cache.defer_write_backs(
            std::sync::Arc::new(move |_, _, len| Some(mem_r.lock().unwrap()[..len].to_vec())),
            std::sync::Arc::new(move |_, _, bytes| {
                mem_w.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
                true
            }),
        );
        let read_cb = |_: u64, len: usize| Some(mem.lock().unwrap()[..len].to_vec());
        let write_cb = |_: u64, bytes: &[u8]| {
            mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
            true
        };
        cache
            .clear(
                &runner,
                words,
                None,
                [0x3f80_0000; 4],
                1.0,
                0,
                &write_cb,
                &read_cb,
            )
            .unwrap();
        assert_eq!(cache.late_write_back_count(), 1);
        // A write elsewhere keeps the debt; one over its memory drops it.
        cache.mark_dirty_range(d.base_address + footprint as u64, 64);
        assert_eq!(cache.late_write_back_count(), 1);
        cache.mark_dirty_range(d.base_address + 16, 4);
        assert_eq!(cache.late_write_back_count(), 0);
        assert_eq!(cache.superseded_write_back_count(), 1);
        // Nothing was written over the title's bytes.
        cache.flush_write_backs(&runner).unwrap();
        assert!(mem.lock().unwrap().iter().all(|&b| b == 0));
        cache.destroy(&runner);
    }

    #[test]
    fn a_linear_8_bit_integer_image_is_filled_to_its_last_row() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut d = ImageDescriptor::decode([0; 8]);
        (d.width, d.height, d.sw_mode, d.format) = (80, 45, 0, 5);
        d.kind = ImageKind::Tex2D;
        d.depth = 1;
        d.select = [Select::X, Select::Y, Select::Z, Select::W];
        let (_, footprint) = source_layout(&d, 1).unwrap();
        // Each texel holds its row.
        let mem: Vec<u8> = (0..footprint).map(|at| (at / 256) as u8).collect();
        let mut words = d.encode();
        words[5] = TRAILER_MAGIC;
        let mut cache = TextureCache::new();
        let read = |_: u64, len: usize| mem.get(..len).map(<[u8]>::to_vec);
        cache.texture(&runner, words, false, &read).unwrap();
        let image = cache.images_by_base(d.base_address)[0];
        assert_eq!(image.format, vk::Format::R32_SFLOAT);
        let host = runner.read_image(image, 80 * 45 * 4).unwrap();
        for (at, texel) in host.chunks_exact(4).enumerate() {
            assert_eq!(texel, ((at / 80) as u32).to_le_bytes(), "texel {at}");
        }
        cache.destroy(&runner);
    }

    #[test]
    fn a_write_back_paid_for_a_read_lands_only_where_the_read_is() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut d = ImageDescriptor::decode([0; 8]);
        (d.width, d.height, d.sw_mode, d.format) = (8, 8, 0, 56);
        d.kind = ImageKind::Tex2D;
        d.depth = 1;
        d.select = [Select::X, Select::Y, Select::Z, Select::W];
        let (_, footprint) = source_layout(&d, 4).unwrap();
        let base = d.base_address;
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; footprint]));
        let mut words = d.encode();
        words[5] = TRAILER_MAGIC;
        let mut cache = TextureCache::new();
        let (mem_r, mem_w) = (std::sync::Arc::clone(&mem), std::sync::Arc::clone(&mem));
        cache.defer_write_backs(
            std::sync::Arc::new(move |_, addr, len| {
                let at = (addr - base) as usize;
                Some(mem_r.lock().unwrap()[at..at + len].to_vec())
            }),
            std::sync::Arc::new(move |_, addr, bytes| {
                let at = (addr - base) as usize;
                mem_w.lock().unwrap()[at..at + bytes.len()].copy_from_slice(bytes);
                true
            }),
        );
        let read_cb = |_: u64, len: usize| Some(mem.lock().unwrap()[..len].to_vec());
        let write_cb = |_: u64, _: &[u8]| true;
        cache
            .clear(
                &runner,
                words,
                None,
                [0x3f80_0000; 4],
                1.0,
                0,
                &write_cb,
                &read_cb,
            )
            .unwrap();
        assert_eq!(cache.late_write_back_count(), 1);
        // Linear rows are padded: the second row starts one pitch in.
        let pitch = (footprint / 8) as u64;
        // A copy over part of it that reads the image keeps it owed.
        assert_eq!(
            cache.drop_write_backs_under(base, pitch, [base + pitch; 3]),
            0
        );
        assert!(cache.owes_over(base, pitch));
        cache
            .flush_write_backs_range(&runner, base + pitch, pitch)
            .unwrap();
        let m = mem.lock().unwrap();
        let row = pitch as usize;
        assert!(
            m[row..row + 32].iter().all(|&b| b == 0xff),
            "the read's bytes land"
        );
        assert!(
            m[..row].iter().chain(&m[row + 32..]).all(|&b| b == 0),
            "nothing else is written"
        );
        drop(m);
        // A copy over part of the image from elsewhere: nothing is paid.
        cache
            .clear(&runner, words, None, [0; 4], 1.0, 0, &write_cb, &read_cb)
            .unwrap();
        let elsewhere = base + footprint as u64;
        assert_eq!(cache.drop_write_backs_under(base, pitch, [elsewhere; 3]), 1);
        assert_eq!(cache.late_write_back_count(), 0);
        assert!(
            mem.lock().unwrap()[row..row + 32]
                .iter()
                .all(|&b| b == 0xff)
        );
        cache.destroy(&runner);
    }

    #[test]
    fn clear_defers_write_back_and_resolve_present_words_reuses_alias() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut d = ImageDescriptor::decode([0; 8]);
        (d.width, d.height, d.sw_mode, d.format) = (8, 8, 0, 56);
        d.kind = ImageKind::Tex2D;
        d.depth = 1;
        d.select = [Select::X, Select::Y, Select::Z, Select::W];
        let (_, footprint) = source_layout(&d, 4).unwrap();
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; footprint]));
        let mut rtv_words = d.encode();
        rtv_words[5] = TRAILER_MAGIC | TRAILER_SRGB;
        let present_words = d.encode();

        let mut cache = TextureCache::new();
        let mem_r = std::sync::Arc::clone(&mem);
        let mem_w = std::sync::Arc::clone(&mem);
        cache.defer_write_backs(
            std::sync::Arc::new(move |_, _, len| Some(mem_r.lock().unwrap()[..len].to_vec())),
            std::sync::Arc::new(move |_, _, bytes| {
                mem_w.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
                true
            }),
        );

        let reads = std::cell::Cell::new(0u32);
        let writes = std::cell::Cell::new(0u32);
        let read_cb = |_: u64, len: usize| {
            reads.set(reads.get() + 1);
            Some(mem.lock().unwrap()[..len].to_vec())
        };
        let write_cb = |_: u64, bytes: &[u8]| {
            writes.set(writes.get() + 1);
            mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
            true
        };
        cache
            .clear(
                &runner,
                rtv_words,
                None,
                [0x3f80_0000, 0, 0, 0x3f80_0000],
                1.0,
                0,
                &write_cb,
                &read_cb,
            )
            .unwrap();
        assert_eq!(cache.late_write_back_count(), 1);
        assert_eq!(writes.get(), 0);
        let reads_before_present = reads.get();
        let resolved = cache
            .resolve_present_words(&runner, present_words, &read_cb)
            .unwrap();
        assert_eq!(resolved, rtv_words);
        assert_eq!(reads.get(), reads_before_present);
        assert_eq!(cache.late_write_back_count(), 1);

        // Rebinding as a writable target must populate the exact key used
        // later by draw_attachment_slots, even when a twin view exists.
        let target = cache
            .color_target(&runner, present_words, &read_cb)
            .unwrap()
            .view;
        assert_eq!(cache.image(&present_words).unwrap().view, target);
        let before = reads.get();
        mem.lock().unwrap()[0] = 37;
        cache.mark_dirty_range(d.base_address, footprint as u64);
        let current = cache
            .present_image(&runner, present_words, &read_cb)
            .unwrap();
        assert!(reads.get() > before);
        assert_eq!(runner.read_image(current, 8 * 8 * 4).unwrap()[0], 37);
        cache.destroy(&runner);
    }

    /// A cache with deferred write-backs over `mem` (at `base`), for the
    /// depth-alias tests.
    fn alias_fixture(
        format: u16,
    ) -> (
        TextureCache,
        std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
        ImageDescriptor,
    ) {
        let mut d = ImageDescriptor::decode([0; 8]);
        (d.width, d.height, d.sw_mode, d.format) = (8, 8, 0, format);
        d.kind = ImageKind::Tex2D;
        d.depth = 1;
        d.base_address = 0x10_0000;
        d.select = [Select::X, Select::Y, Select::Z, Select::W];
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; 0x1_0000]));
        let mut cache = TextureCache::new();
        let mem_r = std::sync::Arc::clone(&mem);
        let mem_w = std::sync::Arc::clone(&mem);
        cache.defer_write_backs(
            std::sync::Arc::new(move |_, _, len| Some(mem_r.lock().unwrap()[..len].to_vec())),
            std::sync::Arc::new(move |_, _, bytes| {
                mem_w.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
                true
            }),
        );
        (cache, mem, d)
    }

    /// Run G270: the title copied its depth target every frame, and got
    /// neither its depth nor its stencil.
    #[test]
    fn a_copied_depth_target_brings_its_stencil_and_is_owed() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut cache = TextureCache::new();
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; 0x4_0000]));
        let base = 0x10_0000u64;
        let (r, w) = (mem.clone(), mem.clone());
        let read = move |a: u64, n: usize| -> Option<Vec<u8>> {
            let at = a.checked_sub(base)? as usize;
            r.lock().unwrap().get(at..at + n).map(<[u8]>::to_vec)
        };
        let write = move |a: u64, b: &[u8]| -> bool {
            let at = (a - base) as usize;
            w.lock().unwrap()[at..at + b.len()].copy_from_slice(b);
            true
        };
        let (r2, w2) = (read.clone(), write.clone());
        cache.defer_write_backs(
            std::sync::Arc::new(move |_, a, n| r2(a, n)),
            std::sync::Arc::new(move |_, a, b| w2(a, b)),
        );
        let (_, _, mut d) = alias_fixture(22);
        (d.width, d.height, d.sw_mode) = (64, 64, 0);
        d.format = 22;
        d.base_address = base;
        let from = d.encode();
        d.base_address = base + 0x2_0000;
        let to = d.encode();
        let depth = Some(vk::Format::D32_SFLOAT_S8_UINT);
        cache
            .clear(&runner, from, depth, [0; 4], 0.25, 5, &write, &read)
            .unwrap();
        // Not the whole image: refused, nothing copied.
        assert!(!cache.copy_owed_image(&runner, base, base + 0x2_0000, 0x100, &write, &read));
        assert_eq!(cache.late_write_back_count(), 1);
        assert!(cache.copy_owed_image(&runner, base, base + 0x2_0000, 0x4000, &write, &read));
        assert_eq!(cache.late_write_back_count(), 2);
        let image = &cache.textures[&key(&to, depth)].image;
        let bytes = runner.read_image(image, 64 * 64 * 8).unwrap();
        assert_eq!(bytes[..4], 0.25f32.to_le_bytes());
        assert_eq!(bytes[4], 5);
        cache.flush_write_backs(&runner).unwrap();
        assert_eq!(
            mem.lock().unwrap()[0x2_0000..0x2_0004],
            0.25f32.to_le_bytes()
        );
        cache.destroy(&runner);
    }

    #[test]
    fn a_stencil_copy_follows_later_stencil_writes_already_paid() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (mut cache, mem, d) = alias_fixture(22);
        let depth = d.encode();
        let mut s = d;
        s.format = 5;
        s.select = [Select::Zero, Select::X, Select::Zero, Select::One];
        let stencil = s.encode();
        let read = |_: u64, len: usize| Some(mem.lock().unwrap()[..len].to_vec());
        let write = |_: u64, bytes: &[u8]| {
            mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
            true
        };
        for value in [3u32, 7, 9] {
            cache
                .clear(
                    &runner,
                    depth,
                    Some(vk::Format::D32_SFLOAT_S8_UINT),
                    [0; 4],
                    0.5,
                    value,
                    &write,
                    &read,
                )
                .unwrap();
            // The end of the command list.
            cache.flush_write_backs(&runner).unwrap();
            cache.texture(&runner, stencil, false, &read).unwrap();
            let img = cache.image(&stencil).unwrap();
            assert_eq!(img.components.g, vk::ComponentSwizzle::R, "read as .g");
            let got = runner.read_image(img, 8 * 8 * 4).unwrap();
            assert_eq!(u32::from_le_bytes(got[..4].try_into().unwrap()), value);
        }
        cache.destroy(&runner);
    }

    /// Run G311: the title stores its pixels' marks to a target's stencil plane
    /// and reads them back in green. They are what is read, whether the target
    /// was drawn to since or not, until its stencil is written itself.
    #[test]
    fn marks_stored_to_a_stencil_plane_are_read_back() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (mut cache, mem, d) = alias_fixture(7);
        let depth = d.encode();
        let mut s = d;
        s.format = 5;
        s.select = [Select::X, Select::Zero, Select::Zero, Select::One];
        let stored = s.encode();
        s.select = [Select::Zero, Select::X, Select::Zero, Select::One];
        let marks = s.encode();
        let read = |_: u64, len: usize| Some(mem.lock().unwrap()[..len].to_vec());
        let write = |_: u64, bytes: &[u8]| {
            mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
            true
        };
        let d32 = Some(vk::Format::D32_SFLOAT_S8_UINT);
        let clear = |cache: &mut TextureCache, stencil: bool, value: u32| {
            cache
                .clear_aspects(
                    &runner, depth, d32, true, stencil, [0; 4], 0.5, value, &write, &read,
                )
                .unwrap();
        };
        let seen = |cache: &mut TextureCache| {
            let view = cache.texture(&runner, marks, false, &read).unwrap();
            // Through the picture's own view: green holds the marks.
            let img = cache
                .textures
                .values()
                .flat_map(|e| [Some(&e.image), e.image.swizzled.as_deref()])
                .flatten()
                .find(|i| i.view == view)
                .unwrap();
            assert_eq!(img.components.g, vk::ComponentSwizzle::R, "read as .g");
            let whole = cache.textures.values().find(|e| e.image.image == img.image);
            let got = runner.read_image(&whole.unwrap().image, 8 * 8 * 4).unwrap();
            u32::from_le_bytes(got[..4].try_into().unwrap())
        };
        clear(&mut cache, true, 0);
        assert_eq!(seen(&mut cache), 0);
        for (value, paid) in [(4u32, false), (9, false), (12, true)] {
            // (Bound as a program's storage image, which is what makes it one.)
            cache.texture(&runner, stored, true, &read).unwrap();
            cache
                .clear(&runner, stored, None, [value; 4], 0.0, 0, &write, &read)
                .unwrap();
            assert_eq!(seen(&mut cache), value);
            // The target's depth, not its stencil.
            clear(&mut cache, false, 0);
            if paid {
                cache.flush_write_backs(&runner).unwrap();
            }
            assert_eq!(seen(&mut cache), value, "paid {paid}");
        }
        clear(&mut cache, true, 3);
        assert_eq!(seen(&mut cache), 3);
        cache.destroy(&runner);
    }

    #[test]
    fn depth_alias_yields_to_newer_contents_of_the_same_memory() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (mut cache, mem, d) = alias_fixture(22);
        let words = d.encode();
        let read = |_: u64, len: usize| Some(mem.lock().unwrap()[..len].to_vec());
        let write = |_: u64, bytes: &[u8]| {
            mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
            true
        };
        let d32 = vk::Format::D32_SFLOAT;
        let clear = |cache: &mut TextureCache, depth: Option<vk::Format>, v: f32| {
            cache
                .clear(&runner, words, depth, [v.to_bits(); 4], v, 0, &write, &read)
                .unwrap();
        };
        clear(&mut cache, Some(d32), 0.5);
        let depth_view = cache.depth_image(&words, d32).unwrap().view;
        assert_eq!(
            cache.texture(&runner, words, false, &read).unwrap(),
            depth_view
        );
        cache.flush_write_backs(&runner).unwrap();
        assert_eq!(
            cache.texture(&runner, words, false, &read).unwrap(),
            depth_view,
            "paying its own write-back leaves the depth image current"
        );
        // (The ambient stand-in reads the scene's depth by its R32_SFLOAT T#.)
        assert_eq!(cache.sampled_image(&words).unwrap().view, depth_view);
        // The GPU writes the memory as colour (an aliased heap).
        clear(&mut cache, None, 0.25);
        assert_ne!(cache.sampled_image(&words).unwrap().view, depth_view);
        assert_ne!(
            cache.texture(&runner, words, false, &read).unwrap(),
            depth_view,
            "owed colour is newer"
        );
        cache.flush_write_backs(&runner).unwrap();
        assert_ne!(
            cache.texture(&runner, words, false, &read).unwrap(),
            depth_view,
            "paid colour is newer"
        );
        // Drawn as depth again: the depth image answers again.
        clear(&mut cache, Some(d32), 0.75);
        assert_eq!(
            cache.texture(&runner, words, false, &read).unwrap(),
            depth_view
        );
        // The CPU writes the memory: the depth image is stale.
        cache.flush_write_backs(&runner).unwrap();
        cache.mark_dirty_range(d.base_address, 8 * 8 * 4);
        assert_ne!(
            cache.texture(&runner, words, false, &read).unwrap(),
            depth_view,
            "CPU write is newer"
        );
        cache.destroy(&runner);
    }

    /// The title's tiled lighting writes each pixel's material class to an
    /// R16_UNORM image from a compute program, then draws the lights with the
    /// depth test EQUAL against the same memory as a depth plane.
    #[test]
    fn a_depth_target_takes_the_steps_written_to_its_memory_as_colour() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        const STEP: f32 = f32::from_bits(0x3780_0080);
        for (paid, depth_format) in [
            (false, vk::Format::D16_UNORM_S8_UINT),
            (true, vk::Format::D16_UNORM_S8_UINT),
            (false, vk::Format::D16_UNORM),
            (true, vk::Format::D16_UNORM),
        ] {
            let (mut cache, mem, d) = alias_fixture(7);
            let words = d.encode();
            let read = |_: u64, len: usize| Some(mem.lock().unwrap()[..len].to_vec());
            let write = |_: u64, bytes: &[u8]| {
                mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
                true
            };
            // Two frames: the depth image exists already in the second.
            for class in [1025u16, 2049] {
                let v = f32::from(class) / 65535.0;
                cache
                    .clear(&runner, words, None, [v.to_bits(); 4], v, 0, &write, &read)
                    .unwrap();
                if paid {
                    cache.flush_write_backs(&runner).unwrap();
                }
                let host = host_depth_format(depth_format);
                let img = cache
                    .depth_target(&runner, words, depth_format, &read)
                    .unwrap();
                let texel = depth_plane_bytes(host);
                let got = runner.read_image(img, 8 * 8 * 8).unwrap();
                let what = format!("{depth_format:?} paid {paid} class {class} ({texel} bytes)");
                if host == vk::Format::D16_UNORM {
                    let got = u16::from_le_bytes(got[..2].try_into().unwrap());
                    assert_eq!(got, class, "{what}");
                } else {
                    let got = f32::from_le_bytes(got[..4].try_into().unwrap());
                    assert_eq!(
                        got.to_bits(),
                        (f32::from(class) * STEP).to_bits(),
                        "{what}: {got}"
                    );
                }
            }
            cache.destroy(&runner);
        }
    }

    /// The title stores its bounced light packed through an R32 view and
    /// samples it as RGB9E5 at the same address, each of two images every
    /// other frame: the sampled view shows what was stored last, though one
    /// of its own was made while the memory was black (run G276 held both).
    #[test]
    fn packed_light_is_sampled_as_stored_last() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        for title_paths in [false, true] {
            for paid in [false, true] {
                let (mut cache, mem, d) = alias_fixture(22);
                cache.title_paths = title_paths;
                let stored = d.encode();
                let mut s = d;
                s.format = 81;
                let sampled = s.encode();
                let read = |_: u64, len: usize| Some(mem.lock().unwrap()[..len].to_vec());
                let write = |_: u64, bytes: &[u8]| {
                    mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
                    true
                };
                mem.lock().unwrap().fill(0);
                let mut shown = Vec::new();
                for light in [0u32, 0x7a10_2040, 0x7a30_4060, 0x7a30_4060, 0x6912_3456] {
                    if light != 0 {
                        cache
                            .clear(&runner, stored, None, [light; 4], 0.0, 0, &write, &read)
                            .unwrap();
                        if paid {
                            cache.flush_write_backs(&runner).unwrap();
                        }
                    }
                    let img = cache
                        .entry_with(&runner, sampled, false, None, &read, true)
                        .unwrap();
                    let got = runner.read_image(img, 8 * 8 * 4).unwrap();
                    shown.push((light, u32::from_le_bytes(got[..4].try_into().unwrap())));
                }
                assert!(
                    shown.iter().all(|(a, b)| a == b),
                    "title {title_paths} paid {paid}: {shown:08x?}"
                );
                cache.destroy(&runner);
            }
        }
    }

    /// The same program then stores each pixel's mask in the stencil plane
    /// of that texture: the classes in the depth plane stay as written.
    #[test]
    fn a_store_to_the_stencil_plane_leaves_the_depth_plane_alone() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (mut cache, mem, mut d) = alias_fixture(7);
        // Wide enough that a row of the masks is half a row of classes.
        d.width = 256;
        let words = d.encode();
        let mut s = d;
        s.format = 5;
        let stencil = s.encode();
        let read = |_: u64, len: usize| Some(mem.lock().unwrap()[..len].to_vec());
        let write = |_: u64, bytes: &[u8]| {
            mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
            true
        };
        for (class, paid) in [(1025u16, false), (2049, false), (3073, true), (4097, true)] {
            let v = f32::from(class) / 65535.0;
            cache
                .clear(&runner, words, None, [v.to_bits(); 4], v, 0, &write, &read)
                .unwrap();
            cache
                .clear(&runner, stencil, None, [8; 4], 0.0, 0, &write, &read)
                .unwrap();
            if paid {
                cache.flush_write_backs(&runner).unwrap();
            }
            let img = cache
                .depth_target(&runner, words, vk::Format::D16_UNORM_S8_UINT, &read)
                .unwrap();
            let got = runner.read_image(img, 256 * 8 * 8).unwrap();
            let got = f32::from_le_bytes(got[..4].try_into().unwrap());
            let want = f32::from(class) * f32::from_bits(0x3780_0080);
            assert_eq!(got, want, "class {class} paid {paid}");
        }
        cache.destroy(&runner);
    }

    /// The title builds its depth pyramid a level at a time, each through a
    /// view of that level alone (every view names the resource's base), and
    /// its culling reads them through a view of them all: what each frame
    /// wrote, whatever order the levels were written in.
    #[test]
    fn levels_written_one_by_one_are_read_through_the_whole_chain() {
        levels_one_by_one(22, 4);
    }

    /// The same of the under-skin blur's colour and depth (RGBA16F).
    #[test]
    fn colour_levels_written_one_by_one_are_read_through_the_whole_chain() {
        levels_one_by_one(71, 8);
    }

    /// The under-skin blur's half-size colour and depth as the title makes
    /// them: 640x360, four levels, each past the first written through a view
    /// at the level's own address (`d3d12_types::image_descriptor`), the
    /// whole chain then sampled.
    #[test]
    fn levels_at_their_own_addresses_are_read_through_the_whole_chain() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        const LEVELS: u32 = 4;
        let (_, _, mut d) = alias_fixture(71);
        (d.width, d.height, d.sw_mode) = (640, 360, 0);
        (d.base_level, d.last_level) = (0, LEVELS as u8 - 1);
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; 0x40_0000]));
        let base = d.base_address;
        let get = {
            let mem = std::sync::Arc::clone(&mem);
            move |addr: u64, len: usize| {
                let at = (addr - base) as usize;
                Some(mem.lock().unwrap()[at..at + len].to_vec())
            }
        };
        let put = {
            let mem = std::sync::Arc::clone(&mem);
            move |addr: u64, bytes: &[u8]| {
                let at = (addr - base) as usize;
                mem.lock().unwrap()[at..at + bytes.len()].copy_from_slice(bytes);
                true
            }
        };
        let mut cache = TextureCache::new();
        cache.title_paths = true;
        let (g, p) = (get.clone(), put.clone());
        cache.defer_write_backs(
            std::sync::Arc::new(move |_, addr, len| g(addr, len)),
            std::sync::Arc::new(move |_, addr, bytes| p(addr, bytes)),
        );
        let tagged = |d: ImageDescriptor| {
            let mut w = d.encode();
            w[5] = TRAILER_MAGIC;
            w
        };
        let chain = tagged(d);
        let model = TextureCache::model(&chain, None).unwrap();
        let level = |m: u32| {
            let mut one = d;
            one.base_address = base + model.level_offset(m).unwrap() as u64;
            (one.width, one.height) = (640 >> m, 360 >> m);
            (one.base_level, one.last_level) = (0, 0);
            tagged(one)
        };
        for frame in 1..8u32 {
            let value = |m: u32| (frame * 16 + m) as f32;
            for m in 0..LEVELS {
                let bits = [value(m).to_bits(); 4];
                cache
                    .clear(&runner, level(m), None, bits, 0.0, 0, &put, &get)
                    .unwrap();
            }
            // The fill pass reads a level and stores it again.
            for m in 0..LEVELS {
                cache.texture(&runner, level(m), true, &get).unwrap();
            }
            if frame == 4 {
                cache.flush_write_backs(&runner).unwrap();
            }
            let view = cache.texture(&runner, chain, false, &get).unwrap();
            cache.settle_uploads(&runner).unwrap();
            let img = cache.image(&chain).expect("the chain has an image");
            assert_eq!(img.view_for(ImageDim::D2), Some(view), "frame {frame}");
            assert_eq!(img.mips, LEVELS, "frame {frame}");
            let texels = |m: u32| (640usize >> m) * (360usize >> m);
            let all: usize = (0..LEVELS).map(texels).sum();
            let got = runner.read_image_levels(img, all * 8, 1).unwrap();
            let mut at = 0;
            for m in 0..LEVELS {
                let part = &got[at..at + texels(m) * 8];
                // A whole number from 1 to 1023 as a half.
                let bits = value(m).to_bits();
                let half = (((bits >> 23) - 112) << 10 | (bits >> 13) & 1023) as u16;
                let wanted = half.to_le_bytes();
                let off = part.chunks(2).filter(|c| *c != wanted).count();
                assert_eq!(off, 0, "frame {frame} level {m}: {off} channels differ");
                at += part.len();
            }
        }
        cache.destroy(&runner);
    }

    /// The sun shadows' nearest and farthest caster pyramid: 160x640, eight
    /// levels, the first four read (as four) to make the rest, then all
    /// eight read. Run G307 read zeros in level 0 of the eight: every tile
    /// that asked it was taken to be behind a caster (square dark hair).
    #[test]
    fn a_chain_read_short_then_long_holds_its_first_level() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        const LEVELS: u32 = 8;
        let (_, _, mut d) = alias_fixture(71);
        (d.width, d.height, d.sw_mode) = (160, 640, 0);
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; 0x40_0000]));
        let base = d.base_address;
        let get = {
            let mem = std::sync::Arc::clone(&mem);
            move |addr: u64, len: usize| {
                let at = (addr - base) as usize;
                Some(mem.lock().unwrap()[at..at + len].to_vec())
            }
        };
        let put = {
            let mem = std::sync::Arc::clone(&mem);
            move |addr: u64, bytes: &[u8]| {
                let at = (addr - base) as usize;
                mem.lock().unwrap()[at..at + bytes.len()].copy_from_slice(bytes);
                true
            }
        };
        // Which frames also pay what is owed, and when.
        for (paid, tight) in [
            (0u32, 0),
            (1, 0),
            (2, 0),
            (0, TRAILER_TIGHT_ROWS),
            (1, 0x200),
        ] {
            let mut cache = TextureCache::new();
            cache.title_paths = true;
            let (g, p) = (get.clone(), put.clone());
            cache.defer_write_backs(
                std::sync::Arc::new(move |_, addr, len| g(addr, len)),
                std::sync::Arc::new(move |_, addr, bytes| p(addr, bytes)),
            );
            let tagged = |d: ImageDescriptor| {
                let mut w = d.encode();
                w[5] = TRAILER_MAGIC | tight;
                w
            };
            let chain = |last: u8| {
                let mut c = d;
                (c.base_level, c.last_level) = (0, last);
                tagged(c)
            };
            let (short, long) = (chain(3), chain(LEVELS as u8 - 1));
            let model = TextureCache::model(&long, None).unwrap();
            let level = |m: u32| {
                let mut one = d;
                one.base_address = base + model.level_offset(m).unwrap() as u64;
                (one.width, one.height) = (160 >> m, 640 >> m);
                (one.base_level, one.last_level) = (0, 0);
                tagged(one)
            };
            for frame in 1..8u32 {
                let value = |m: u32| (frame * 16 + m) as f32;
                let write = |cache: &mut TextureCache, m: u32| {
                    let bits = [value(m).to_bits(); 4];
                    cache.texture(&runner, level(m), true, &get).unwrap();
                    cache
                        .clear(&runner, level(m), None, bits, 0.0, 0, &put, &get)
                        .unwrap();
                };
                (0..4).for_each(|m| write(&mut cache, m));
                if paid == 1 && frame % 2 == 0 {
                    cache.flush_write_backs(&runner).unwrap();
                }
                cache.texture(&runner, short, false, &get).unwrap();
                (4..LEVELS).for_each(|m| write(&mut cache, m));
                if paid == 2 && frame % 2 == 0 {
                    cache.flush_write_backs(&runner).unwrap();
                }
                for (chain, levels) in [(long, LEVELS), (short, 4)] {
                    let view = cache.texture(&runner, chain, false, &get).unwrap();
                    cache.settle_uploads(&runner).unwrap();
                    let img = cache.image(&chain).expect("the chain has an image");
                    let what = format!("paid {paid} tight {tight:x} frame {frame} of {levels}");
                    assert_eq!(img.view_for(ImageDim::D2), Some(view), "{what}");
                    let texels = |m: u32| (160usize >> m) * (640usize >> m);
                    let all: usize = (0..levels).map(texels).sum();
                    let got = runner.read_image_levels(img, all * 8, 1).unwrap();
                    let mut at = 0;
                    for m in 0..levels {
                        let part = &got[at..at + texels(m) * 8];
                        let bits = value(m).to_bits();
                        let half = (((bits >> 23) - 112) << 10 | (bits >> 13) & 1023) as u16;
                        let wanted = half.to_le_bytes();
                        let off = part.chunks(2).filter(|c| *c != wanted).count();
                        assert_eq!(off, 0, "{what} level {m}: {off} channels differ");
                        at += part.len();
                    }
                }
            }
            cache.destroy(&runner);
        }
    }

    /// `format`'s texels are `size` bytes: one f32, or four halves.
    fn levels_one_by_one(format: u16, size: usize) {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        const LEVELS: u32 = 9;
        for (sw_mode, descending, title_paths) in [
            (0u8, false, false),
            (0, false, true),
            (0, true, true),
            (9, false, true),
            (9, true, true),
            (25, false, true),
            (27, false, true),
            (27, true, true),
        ] {
            let what = format!(
                "format {format} swizzle {sw_mode} descending {descending} title {title_paths}"
            );
            let (_, _, mut d) = alias_fixture(format);
            (d.width, d.height, d.sw_mode) = (512, 256, sw_mode);
            (d.base_level, d.last_level) = (0, LEVELS as u8 - 1);
            let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; 0x20_0000]));
            let base = d.base_address;
            let get = {
                let mem = std::sync::Arc::clone(&mem);
                move |addr: u64, len: usize| {
                    let at = (addr - base) as usize;
                    Some(mem.lock().unwrap()[at..at + len].to_vec())
                }
            };
            let put = {
                let mem = std::sync::Arc::clone(&mem);
                move |addr: u64, bytes: &[u8]| {
                    let at = (addr - base) as usize;
                    mem.lock().unwrap()[at..at + bytes.len()].copy_from_slice(bytes);
                    true
                }
            };
            let mut cache = TextureCache::new();
            cache.title_paths = title_paths;
            let (g, p) = (get.clone(), put.clone());
            cache.defer_write_backs(
                std::sync::Arc::new(move |_, addr, len| g(addr, len)),
                std::sync::Arc::new(move |_, addr, bytes| p(addr, bytes)),
            );
            let words = |first: u32, last: u32| {
                let mut one = d;
                (one.base_level, one.last_level) = (first as u8, last as u8);
                let mut w = one.encode();
                w[5] = TRAILER_MAGIC | TRAILER_CONSOLE_SWIZZLE | (LEVELS - 1) << 4;
                w
            };
            let chain = words(0, LEVELS - 1);
            // The texel's value; NaN where its channels differ.
            let shown = |t: &[u8]| match t.chunks(2).collect::<Vec<_>>()[..] {
                [_, _] => f32::from_le_bytes(t.try_into().unwrap()),
                [a, b, c, d] if a == b && b == c && c == d => {
                    let h = u32::from(u16::from_le_bytes(a.try_into().unwrap()));
                    f32::from_bits((((h >> 10) & 31) + 112) << 23 | (h & 1023) << 13)
                }
                _ => f32::NAN,
            };
            for frame in 1..7u32 {
                // The last frames write two levels only.
                let written = |m: u32| frame < 5 || matches!(m, 2 | 5);
                let value = |m: u32| (if written(m) { frame } else { 4 } * 16 + m) as f32;
                let mut order: Vec<u32> = (0..LEVELS).filter(|&m| written(m)).collect();
                if descending {
                    order.reverse();
                }
                for m in order {
                    let bits = [value(m).to_bits(); 4];
                    cache
                        .clear(&runner, words(m, m), None, bits, 0.0, 0, &put, &get)
                        .unwrap();
                }
                if frame == 3 {
                    cache.flush_write_backs(&runner).unwrap();
                }
                if format == 22 {
                    // One level read as integers: another format, same texels.
                    let mut one = d;
                    (one.base_level, one.last_level, one.format) = (2, 2, 20);
                    let mut one = one.encode();
                    one[5] = chain[5];
                    let view = cache.texture(&runner, one, false, &get).unwrap();
                    cache.settle_uploads(&runner).unwrap();
                    // Its own image, or the written one seen in this format.
                    let shows = |i: &GpuImage| i.view_for(ImageDim::D2) == Some(view);
                    let img = cache
                        .textures
                        .values()
                        .map(|e| &e.image)
                        .find(|i| shows(i) || i.twin.as_deref().is_some_and(shows));
                    let img = img.or(cache.image(&one)).expect("the level has an image");
                    let got = runner.read_image(img, 128 * 64 * 4).unwrap();
                    let got = f32::from_le_bytes(got[..4].try_into().unwrap());
                    assert_eq!(got, value(2), "{what} frame {frame}: level 2 as integers");
                }
                let view = cache.texture(&runner, chain, false, &get).unwrap();
                cache.settle_uploads(&runner).unwrap();
                if format == 22 {
                    let ranges = cache.chain_ranges(&runner, 1);
                    let last = format!(" 8:{0:.5}..{0:.5}", value(8));
                    assert!(ranges[0].ends_with(&last), "{what}: {ranges:?}");
                }
                let img = cache.image(&chain).expect("the chain has an image");
                assert!(
                    frame == 1 || img.view_for(ImageDim::D2) == Some(view),
                    "{what} frame {frame}: another image is read for the chain"
                );
                let extent = |m: u32| (512usize >> m) * (256usize >> m).max(1);
                let texels: usize = (0..LEVELS).map(extent).sum();
                let got = runner.read_image_levels(img, texels * size, 1).unwrap();
                let mut at = 0;
                for m in 0..LEVELS {
                    let level = &got[at..at + extent(m) * size];
                    let off = level.chunks(size).filter(|t| shown(t) != value(m)).count();
                    let first = shown(&level[..size]);
                    assert_eq!(
                        off,
                        0,
                        "{what} frame {frame} level {m}: {off} of {} texels, first {first}",
                        extent(m)
                    );
                    at += level.len();
                }
            }
            cache.destroy(&runner);
        }
    }

    /// Run G299 ended on an upload listed for an image that had been replaced.
    #[test]
    fn an_image_replaced_during_its_upload_leaves_no_upload_listed() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut d = ImageDescriptor::decode([0; 8]);
        (d.width, d.height, d.sw_mode, d.format) = (512, 512, 0, 56);
        d.kind = ImageKind::Tex2D;
        d.depth = 1;
        d.base_address = 0x10_0000;
        d.select = [Select::X, Select::Y, Select::Z, Select::W];
        let words = d.encode();
        let mut cache = TextureCache::new();
        let read = |_: u64, len: usize| Some(vec![9u8; len]);
        cache.texture(&runner, words, false, &read).unwrap();
        let k = key(&words, None);
        assert!(cache.textures[&k].pending.is_some(), "nothing to test");
        cache.drop_replaced(&runner, k);
        assert_eq!((cache.pending_uploads(), cache.pending_bytes), (0, 0));
        assert!(cache.by_base.values().flatten().all(|e| e.0 != k));
        cache.maintain_streaming(&runner);
        // In the title's run the first draw already reads the texture.
        cache.title_paths = true;
        let view = cache.texture(&runner, words, false, &read).unwrap();
        assert!(cache.textures[&k].pending.is_none());
        assert_eq!(cache.textures[&k].image.view, view);
        cache.destroy(&runner);
    }

    #[test]
    fn sampling_deferred_render_target_under_alias_key_reuses_vram_without_flush() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut d = ImageDescriptor::decode([0; 8]);
        (d.width, d.height, d.sw_mode, d.format) = (8, 8, 0, 56);
        d.kind = ImageKind::Tex2D;
        d.depth = 1;
        d.select = [Select::X, Select::Y, Select::Z, Select::W];
        let (_, footprint) = source_layout(&d, 4).unwrap();
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; footprint]));
        let mut rtv_words = d.encode();
        rtv_words[5] = TRAILER_MAGIC;
        let mut srv_desc = d;
        srv_desc.select = [Select::W, Select::Y, Select::Z, Select::X];
        let srv_words = srv_desc.encode();

        let mut cache = TextureCache::new();
        let mem_r = std::sync::Arc::clone(&mem);
        let mem_w = std::sync::Arc::clone(&mem);
        cache.defer_write_backs(
            std::sync::Arc::new(move |_, _, len| Some(mem_r.lock().unwrap()[..len].to_vec())),
            std::sync::Arc::new(move |_, _, bytes| {
                mem_w.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
                true
            }),
        );

        let reads = std::cell::Cell::new(0u32);
        let writes = std::cell::Cell::new(0u32);
        let read_cb = |_: u64, len: usize| {
            reads.set(reads.get() + 1);
            Some(mem.lock().unwrap()[..len].to_vec())
        };
        let write_cb = |_: u64, bytes: &[u8]| {
            writes.set(writes.get() + 1);
            mem.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
            true
        };
        cache
            .clear(
                &runner,
                rtv_words,
                None,
                [0x3f80_0000, 0, 0, 0x3f80_0000],
                1.0,
                0,
                &write_cb,
                &read_cb,
            )
            .unwrap();
        let rtv_view = cache.image(&rtv_words).unwrap().view;
        let reads_before_srv = reads.get();
        let srv_view = cache.texture(&runner, srv_words, false, &read_cb).unwrap();
        // The same VRAM, read through the SRV's own swizzle (W,Y,Z,X): a
        // view of the target's image, not the target's identity view.
        assert_ne!(srv_view, rtv_view);
        assert_eq!(
            cache
                .image(&rtv_words)
                .unwrap()
                .swizzled
                .as_ref()
                .map(|v| v.view),
            Some(srv_view)
        );
        assert_eq!(reads.get(), reads_before_srv);
        assert_eq!(writes.get(), 0);
        assert_eq!(cache.late_write_back_count(), 1);
        cache.destroy(&runner);
    }

    /// Three slices of an array of six written through a view of their own
    /// (it starts at the fourth's address) are read in the whole array, and
    /// the array's in the view, without the CPU: the view's were dropped as
    /// another resource's, or paid with a wait (run G311).
    #[test]
    fn slices_written_through_another_view_are_read_without_the_cpu() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let words = |base: u64, layers: u32| {
            let mut d = ImageDescriptor::decode([0; 8]);
            (d.width, d.height, d.sw_mode, d.format) = (64, 64, 0, 56);
            d.kind = ImageKind::Tex2DArray;
            d.depth = layers;
            d.base_address = base;
            d.select = [Select::X, Select::Y, Select::Z, Select::W];
            let mut w = d.encode();
            w[5] = TRAILER_MAGIC;
            w
        };
        const BASE: u64 = 0x10_0000;
        const SLICE: u64 = 64 * 64 * 4;
        let (whole, part) = (words(BASE, 6), words(BASE + 3 * SLICE, 3));
        let mem = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; 6 * SLICE as usize]));
        let writes = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let mut cache = TextureCache::new();
        cache.title_paths = true;
        let (mem_r, mem_w, n) = (mem.clone(), mem.clone(), writes.clone());
        cache.defer_write_backs(
            std::sync::Arc::new(move |_, at, len| {
                let at = (at - BASE) as usize;
                Some(mem_r.lock().unwrap()[at..at + len].to_vec())
            }),
            std::sync::Arc::new(move |_, at, bytes| {
                n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let at = (at - BASE) as usize;
                mem_w.lock().unwrap()[at..at + bytes.len()].copy_from_slice(bytes);
                true
            }),
        );
        let read = |at: u64, len: usize| {
            let at = (at - BASE) as usize;
            Some(mem.lock().unwrap()[at..at + len].to_vec())
        };
        let write = |_: u64, _: &[u8]| -> bool { panic!("put off") };
        let one = 1.0f32.to_bits();
        let (red, green) = ([one, 0, 0, one], [0, one, 0, one]);
        let clear = |cache: &mut TextureCache, w, color| {
            cache
                .clear(&runner, w, None, color, 1.0, 0, &write, &read)
                .unwrap();
        };
        let first = |cache: &mut TextureCache, w: [u32; 8]| {
            cache
                .texture_dim(&runner, w, false, ImageDim::D2Array, &read)
                .unwrap();
            let image = &cache.textures[&key(&w, None)].image;
            let bytes = SLICE as usize * image.shape.layers() as usize;
            let texels = runner.read_image_levels(image, bytes, 1).unwrap();
            texels
                .chunks_exact(SLICE as usize)
                .map(|s| u32::from_le_bytes(s[..4].try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let (r, g) = (0xff00_00ff, 0xff00_ff00);
        // The first time the view's image is made, from title memory.
        clear(&mut cache, whole, red);
        clear(&mut cache, part, green);
        for _ in 0..2 {
            let paid = writes.load(std::sync::atomic::Ordering::Relaxed);
            clear(&mut cache, whole, red);
            assert_eq!(first(&mut cache, part), [r; 3]);
            clear(&mut cache, part, green);
            assert_eq!(first(&mut cache, whole), [r, r, r, g, g, g]);
            assert_eq!(writes.load(std::sync::atomic::Ordering::Relaxed), paid);
        }
        cache.destroy(&runner);
    }
}

#[cfg(test)]
mod depth_plane_tests {
    use super::*;

    /// A title's 2560×1440 D32S8 depth target (its T# as the title bound it):
    /// title memory holds the 4-byte depth plane, so write-backs cover
    /// 2560 × 1440 × 4 bytes and no more (8-byte texels covered twice that,
    /// over the title's heap after the plane).
    #[test]
    fn d32s8_targets_cover_their_depth_plane_only() {
        let words = [
            0x0fa6_4000,
            0xc160_0000,
            0x0167_c27f,
            0x9000_0204,
            0,
            0x5354_0004,
            0x82,
            0x1002,
        ];
        let m = TextureCache::model(&words, Some(vk::Format::D32_SFLOAT_S8_UINT)).unwrap();
        assert_eq!(m.bpe, 4);
        assert_eq!(m.footprint().unwrap(), 2560 * 1440 * 4);

        let title: Vec<u8> = (0..16u8).collect();
        let host = m.host_tight(title.clone());
        assert_eq!(host.len(), 32);
        assert_eq!(&host[..8], &[0, 1, 2, 3, 0, 0, 0, 0]);
        assert_eq!(m.title_tight(host), title);

        // D24S8: the same 32-bit float plane, on a D32S8 host image.
        let m = TextureCache::model(&words, Some(vk::Format::D24_UNORM_S8_UINT)).unwrap();
        assert_eq!((m.format, m.bpe), (vk::Format::D32_SFLOAT_S8_UINT, 4));
        assert_eq!(m.footprint().unwrap(), 2560 * 1440 * 4);

        // D16S8: a 16-bit UNORM plane, converted to the host's float depth.
        let m = TextureCache::model(&words, Some(vk::Format::D16_UNORM_S8_UINT)).unwrap();
        assert_eq!((m.format, m.bpe), (vk::Format::D32_SFLOAT_S8_UINT, 2));
        let title: Vec<u8> = [0u16, 1, 0x8000, 0xffff]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let host = m.host_tight(title.clone());
        assert_eq!(host.len(), 32);
        assert_eq!(&host[24..28], &1.0f32.to_le_bytes());
        assert_eq!(m.title_tight(host), title);
    }
}

/// What re-reading title memory for texture binds costs, for the periodic
/// frame-rate line.
pub mod bind_stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static READS: AtomicU64 = AtomicU64::new(0);
    static REREADS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    static READ_US: AtomicU64 = AtomicU64::new(0);
    static GPU_CHECKS: AtomicU64 = AtomicU64::new(0);
    static REFRESH_US: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn read(reuse: bool, len: usize, took: std::time::Duration) {
        READS.fetch_add(1, Relaxed);
        REREADS.fetch_add(u64::from(reuse), Relaxed);
        BYTES.fetch_add(len as u64, Relaxed);
        READ_US.fetch_add(took.as_micros() as u64, Relaxed);
        // Logged from here too: frames can stop while binds go on.
        static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
        if let Ok(mut last) = LAST.try_lock() {
            let now = std::time::Instant::now();
            match *last {
                None => *last = Some(now),
                Some(t) if now.duration_since(t).as_secs() >= 10 => {
                    *last = Some(now);
                    eprintln!(
                        "[strata-gpu] last {:.0} s: {}",
                        now.duration_since(t).as_secs_f64(),
                        take()
                    );
                }
                Some(_) => {}
            }
        }
    }

    static WATCHED_CLEAN: AtomicU64 = AtomicU64::new(0);

    /// Why a watched re-bind was read again: never watched, noted dirty,
    /// a GPU raw store since, the token changed (a write) or is gone.
    static NOT_CLEAN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    pub(crate) fn not_clean(why: usize) {
        NOT_CLEAN[why].fetch_add(1, Relaxed);
    }

    static ALIAS_DROPPED: AtomicU64 = AtomicU64::new(0);
    static ALIAS_VIEWS: AtomicU64 = AtomicU64::new(0);
    static CONTAINER_PATCHES: AtomicU64 = AtomicU64::new(0);
    static FREED_DROPPED: AtomicU64 = AtomicU64::new(0);
    static GPU_LANDED: AtomicU64 = AtomicU64::new(0);
    static LANDING_WAITS: AtomicU64 = AtomicU64::new(0);

    static BATCHED: AtomicU64 = AtomicU64::new(0);
    static OWED_COPIES: AtomicU64 = AtomicU64::new(0);

    /// Title copies made on the GPU straight out of owed images.
    pub(crate) fn owed_copies(n: u64) {
        OWED_COPIES.fetch_add(n, Relaxed);
    }

    /// Owed images read back together in one submission.
    pub(crate) fn batched_readbacks(n: u64) {
        BATCHED.fetch_add(n, Relaxed);
    }

    /// Texture reads that waited for an image landed where they read.
    pub(crate) fn landing_waits(n: u64) {
        LANDING_WAITS.fetch_add(n, Relaxed);
    }

    /// Owed images landed in title memory on the GPU.
    static SLICES: AtomicU64 = AtomicU64::new(0);
    /// Slices brought from one view of an array into another.
    pub(crate) fn slice_copied() {
        SLICES.fetch_add(1, Relaxed);
    }

    pub(crate) fn gpu_landed(n: u64) {
        GPU_LANDED.fetch_add(n, Relaxed);
    }

    /// Owed write-backs dropped because the title freed their memory.
    pub(crate) fn freed_dropped(n: u64) {
        FREED_DROPPED.fetch_add(n, Relaxed);
    }

    /// Containing textures patched after a paid write-back.
    pub(crate) fn container_patched() {
        CONTAINER_PATCHES.fetch_add(1, Relaxed);
    }

    /// Reads served by an owed image's own view.
    pub(crate) fn alias_view() {
        ALIAS_VIEWS.fetch_add(1, Relaxed);
    }

    /// Owed write-backs dropped for an aliasing resource.
    pub(crate) fn alias_dropped(n: u64) {
        ALIAS_DROPPED.fetch_add(n, Relaxed);
    }

    pub(crate) fn watched_clean() {
        WATCHED_CLEAN.fetch_add(1, Relaxed);
    }

    pub(crate) fn watched_clean_n(n: u64) {
        WATCHED_CLEAN.fetch_add(n, Relaxed);
    }

    /// Clean re-binds so far (for a caller timing hits apart from misses).
    pub fn clean_count() -> u64 {
        WATCHED_CLEAN.load(Relaxed)
    }

    pub(crate) fn refreshed(gpu_check: bool, took: std::time::Duration) {
        GPU_CHECKS.fetch_add(u64::from(gpu_check), Relaxed);
        REFRESH_US.fetch_add(took.as_micros() as u64, Relaxed);
    }

    static WB_FLUSHES: AtomicU64 = AtomicU64::new(0);
    static WB_FLUSH_US: AtomicU64 = AtomicU64::new(0);
    static PHASE_US: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    pub(crate) fn add_phase(idx: usize, us: u64) {
        PHASE_US[idx].fetch_add(us, Relaxed);
    }

    pub(crate) fn wb_flush(took: std::time::Duration) {
        WB_FLUSHES.fetch_add(1, Relaxed);
        WB_FLUSH_US.fetch_add(took.as_micros() as u64, Relaxed);
    }

    /// Since the last call: reads (re-reads), MiB, read ms, GPU checks, check ms.
    pub fn take() -> String {
        format!(
            "texture reads {} ({} again), {} MiB in {} ms; {} GPU checks, re-checks {} ms; wb_flush {} ({} ms), alias-dropped {}, alias views {}, container patches {}, freed-dropped {}, gpu-landed {} ({} reads waited for one), batched read-backs {}, GPU copies from owed {}, of slices {}; phases(dirty/watch/ovl={}ms/{}ms/{}ms); {} unchanged by the watch, read again: {} unwatched / {} dirty / {} GPU store / {} written; raw-store runs so far {}; draw passes run ahead {} in {} groups (ended by targets/barrier/work/submit: {:?})",
            READS.swap(0, Relaxed),
            REREADS.swap(0, Relaxed),
            BYTES.swap(0, Relaxed) >> 20,
            READ_US.swap(0, Relaxed) / 1000,
            GPU_CHECKS.swap(0, Relaxed),
            REFRESH_US.swap(0, Relaxed) / 1000,
            WB_FLUSHES.swap(0, Relaxed),
            WB_FLUSH_US.swap(0, Relaxed) / 1000,
            ALIAS_DROPPED.swap(0, Relaxed),
            ALIAS_VIEWS.swap(0, Relaxed),
            CONTAINER_PATCHES.swap(0, Relaxed),
            FREED_DROPPED.swap(0, Relaxed),
            GPU_LANDED.swap(0, Relaxed),
            LANDING_WAITS.swap(0, Relaxed),
            BATCHED.swap(0, Relaxed),
            OWED_COPIES.swap(0, Relaxed),
            SLICES.swap(0, Relaxed),
            PHASE_US[0].swap(0, Relaxed) / 1000,
            PHASE_US[1].swap(0, Relaxed) / 1000,
            PHASE_US[2].swap(0, Relaxed) / 1000,
            WATCHED_CLEAN.swap(0, Relaxed),
            NOT_CLEAN[0].swap(0, Relaxed),
            NOT_CLEAN[1].swap(0, Relaxed),
            NOT_CLEAN[2].swap(0, Relaxed),
            NOT_CLEAN[3].swap(0, Relaxed),
            crate::dirty_log::gpu_raw_stores(),
            crate::batch::ahead_counts().1,
            crate::batch::ahead_counts().0,
            crate::batch::ahead_ends(),
        )
    }
}
