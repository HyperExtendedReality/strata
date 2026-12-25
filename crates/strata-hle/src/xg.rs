//! Xbox Series X|S `xg_xs.dll` Texture Layout Computer.
//!
//! Computes aligned pitches, tile dimensions, and 64 KiB-aligned allocation sizes
//! for console tiled (`64KB_S`, `64KB_D`) and linear textures, matching
//! `detile.slang`'s 8x8 micro-tile Morton addressing, and implements the
//! `xg_xs.dll` ABI (`XGSuggestSwizzleMode`, `XGCreateTextureComputer`, and the
//! 13-slot `XGTextureAddressComputer` vtable backed by `strata_formats::texture`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use strata_formats::texture::{
    Dimension, LayoutError, SurfaceDesc, SurfaceLayout, Swizzle, lookup_dxgi,
};

const S_OK: i32 = 0;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_FAIL: i32 = 0x8000_4005u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;

const SWIZZLED: u32 = 0x100;
const ROW_MAJOR: u32 = 1;
const ALLOW_RENDER_TARGET: u32 = 1;
const ALLOW_DEPTH_STENCIL: u32 = 2;
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;
const XG_MAX_MIPS: usize = 15;
const XG_TILE_BYTES: u64 = 64 << 10;

/// Console `D3D12_RESOURCE_DESC` passed to `XGSuggestSwizzleMode` and
/// `XGCreateTextureComputer` (56 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XgResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array: u16,
    pub mips: u16,
    pub format: u32,
    pub samples: u32,
    pub quality: u32,
    pub layout: u32,
    pub flags: u32,
}
const _: () = assert!(std::mem::size_of::<XgResourceDesc>() == 0x38);

/// One mip entry in `XG_RESOURCE_LAYOUT` (`0x70` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct XgMipOut {
    pub size: u64,
    pub offset: u64,
    pub slice_size: u64,
    pub pitch_texels: u32,
    pub pitch_bytes: u32,
    pub alignment: u32,
    pub padded: [u32; 3],
    pub elements: [u32; 2],
    pub texels: [u32; 2],
    pub depth_or_array: u32,
    pub samples: u32,
    pub swizzle: u32,
    pub bank_rotation: [u64; 2],
    pub slice_depth: u32,
    pub in_tail: u32,
    pub tail_position: u32,
}
const _: () = assert!(std::mem::size_of::<XgMipOut>() == 0x70);

/// One plane entry in `XG_RESOURCE_LAYOUT` (`0x6c8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XgPlaneOut {
    pub usage: u32,
    pub size: u64,
    pub slice_size: u64,
    pub offset: u64,
    pub alignment: u64,
    pub element_bytes: u32,
    pub standard_mips: u32,
    pub tail_mips: u32,
    pub mips: [XgMipOut; XG_MAX_MIPS],
}
const _: () = assert!(std::mem::size_of::<XgPlaneOut>() == 0x6c8);

/// `XG_RESOURCE_LAYOUT` filled by `XGTextureAddressComputer::GetResourceLayout` (`0x1b40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XgLayoutOut {
    pub size: u64,
    pub alignment: u64,
    pub mips: u32,
    pub planes: u32,
    pub plane: [XgPlaneOut; 4],
    pub dimension: u32,
}
const _: () = assert!(std::mem::size_of::<XgLayoutOut>() == 0x1b40);

/// `D3D12_PACKED_MIP_INFO` filled by `XGTextureAddressComputer::GetResourceTiling`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct XgPackedMips {
    pub standard: u8,
    pub packed: u8,
    pub tiles: u32,
    pub start: u32,
}

/// `D3D12_SUBRESOURCE_TILING` filled by `XGTextureAddressComputer::GetResourceTiling`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct XgSubresourceTiling {
    pub width: u32,
    pub height: u16,
    pub depth: u16,
    pub start: u32,
}

fn suggested_swizzle(desc: &XgResourceDesc) -> Swizzle {
    if desc.dimension == TEXTURE_1D {
        Swizzle::LINEAR
    } else if desc.flags & ALLOW_DEPTH_STENCIL != 0 {
        Swizzle::SW_64KB_Z_X
    } else if desc.flags & ALLOW_RENDER_TARGET != 0 {
        Swizzle::SW_64KB_R_X
    } else {
        Swizzle::SW_4KB_S
    }
}

fn tail_swizzle(swizzle: Swizzle) -> u32 {
    match swizzle.0 {
        2 | 6 | 10 | 18 | 22 | 26 => Swizzle::SW_256B_D.0,
        23 | 27 => 3,
        24 => swizzle.0,
        _ => Swizzle::SW_256B_S.0,
    }
}

/// `HRESULT XGSuggestSwizzleMode(const D3D12_RESOURCE_DESC* desc, UINT flags,
/// D3D12_TEXTURE_LAYOUT* out_layout)`.
pub unsafe extern "system" fn xg_suggest_swizzle_mode(
    desc: *const XgResourceDesc,
    _flags: u32,
    out_layout: *mut u32,
) -> i32 {
    if desc.is_null() || out_layout.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; caller passes a `D3D12_RESOURCE_DESC` and output u32.
    let d = unsafe { desc.read_unaligned() };
    let sw = suggested_swizzle(&d);
    // SAFETY: checked non-null.
    unsafe { out_layout.write_unaligned(SWIZZLED | sw.0) };
    S_OK
}

struct XgPlane {
    layout: SurfaceLayout,
    offset: u64,
    stencil: bool,
}

/// 13-slot `XGTextureAddressComputer` vtable (no `QueryInterface` at slot 0).
#[repr(C)]
pub struct XgComputerVTable(pub [*const (); 13]);
// SAFETY: contains only static function pointers.
unsafe impl Sync for XgComputerVTable {}

/// Console `XGTextureAddressComputer` COM-like object returned by `XGCreateTextureComputer`.
#[repr(C)]
pub struct XgTextureComputerCom {
    pub vtable: &'static XgComputerVTable,
    pub ref_count: AtomicU32,
    desc: XgResourceDesc,
    mips: u32,
    total_size: u64,
    alignment: u64,
    planes: Vec<XgPlane>,
}

static XG_COMP_VTABLE: XgComputerVTable = XgComputerVTable([
    xg_add_ref as *const (),          // 0x00 AddRef
    xg_release as *const (),          // 0x08 Release
    xg_get_layout as *const (),       // 0x10 GetResourceLayout
    xg_get_size as *const (),         // 0x18 GetResourceSizeBytes
    xg_get_align as *const (),        // 0x20 GetResourceBaseAlignmentBytes
    xg_get_mip_offset as *const (),   // 0x28 GetMipLevelOffsetBytes
    xg_get_texel_offset as *const (), // 0x30 GetTexelElementOffsetBytes
    xg_unused as *const (),           // 0x38 GetTexelCoordinate
    xg_copy_into as *const (),        // 0x40 CopyIntoSubresource
    xg_copy_from as *const (),        // 0x48 CopyFromSubresource
    xg_get_tiling as *const (),       // 0x50 GetResourceTiling
    xg_unused as *const (),           // 0x58 GetViewDescriptor
    xg_unused as *const (),           // 0x60 GetTiledResource
]);

fn has_stencil_plane(dxgi: u32) -> bool {
    matches!(
        dxgi,
        19 | 20 | 21 | 22 | // R32G8X24_TYPELESS / D32_FLOAT_S8X24_UINT / R32_FLOAT_X8X24 / X32_TYPELESS_G8X24
        44 | 45 | 46 | 47 | // R24G8_TYPELESS / D24_UNORM_S8_UINT / R24_UNORM_X8 / X24_TYPELESS_G8
        118..=120 // console 16-bit depth with stencil
    )
}

pub(crate) fn depth_plane_element_bytes(dxgi: u32, fallback: u32) -> u32 {
    match dxgi {
        19..=22 => 4, // 32-bit float depth plane
        44..=47 => 4, // 24-bit depth in 32-bit lane
        118..=120 => 2,
        _ => fallback,
    }
}

fn compute_xg_planes(desc: &XgResourceDesc) -> Option<(Vec<XgPlane>, u32, u64, u64)> {
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 => suggested_swizzle(desc),
        ROW_MAJOR => Swizzle::LINEAR,
        l if l & !0xff == SWIZZLED => Swizzle(l & 0xff),
        _ => return None,
    };
    let fmt = lookup_dxgi(desc.format)?;
    let width = u32::try_from(desc.width).ok()?.max(1);
    let height = if dimension == Dimension::Tex1d {
        1
    } else {
        desc.height.max(1)
    };
    let depth = u32::from(desc.depth_or_array).max(1);
    let max_dim = if dimension == Dimension::Tex3d {
        width.max(height).max(depth)
    } else {
        width.max(height)
    };
    let full_mips = 1 + max_dim.ilog2();
    let mips = if desc.mips == 0 {
        full_mips
    } else {
        u32::from(desc.mips).min(full_mips)
    };
    if mips as usize > XG_MAX_MIPS {
        return None;
    }
    let samples = desc.samples.max(1);
    let primary_bpe = if has_stencil_plane(desc.format) {
        depth_plane_element_bytes(desc.format, fmt.element_bytes)
    } else {
        fmt.element_bytes
    };
    let primary = SurfaceLayout::compute(&SurfaceDesc {
        dimension,
        width,
        height,
        depth,
        mips,
        element_bytes: primary_bpe,
        block_dim: fmt.block_dim,
        samples,
        swizzle,
    })
    .ok()?;
    let mut planes = vec![XgPlane {
        offset: 0,
        stencil: false,
        layout: primary,
    }];
    let mut alignment = planes[0].layout.alignment;
    let mut total_size = planes[0].layout.total_size;
    if has_stencil_plane(desc.format) {
        let stencil_layout = SurfaceLayout::compute(&SurfaceDesc {
            dimension,
            width,
            height,
            depth,
            mips,
            element_bytes: 1,
            block_dim: 1,
            samples,
            swizzle,
        })
        .ok()?;
        let st_align = stencil_layout.alignment.max(1);
        let offset = total_size.checked_next_multiple_of(st_align)?;
        total_size = offset.checked_add(stencil_layout.total_size)?;
        alignment = alignment.max(st_align);
        planes.push(XgPlane {
            offset,
            stencil: true,
            layout: stencil_layout,
        });
    }
    Some((planes, mips, total_size, alignment))
}

/// Computes the console texture `(size, alignment)` footprint using `xg` surface layout rules.
pub(crate) fn resource_footprint(desc: &XgResourceDesc) -> Option<(u64, u64)> {
    let (_, _, total_size, layout_align) = compute_xg_planes(desc)?;
    let align = desc.alignment.max(layout_align);
    if !align.is_power_of_two() {
        return None;
    }
    Some((total_size.checked_next_multiple_of(align)?, align))
}

/// `HRESULT XGCreateTextureComputer(const D3D12_RESOURCE_DESC* desc,
/// XGTextureAddressComputer** out_computer)`.
pub unsafe extern "system" fn xg_create_texture_computer(
    desc: *const XgResourceDesc,
    out_computer: *mut *mut c_void,
) -> i32 {
    if desc.is_null() || out_computer.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let Some((planes, mips, total_size, alignment)) = compute_xg_planes(&d) else {
        return E_INVALIDARG;
    };
    let comp = Box::new(XgTextureComputerCom {
        vtable: &XG_COMP_VTABLE,
        ref_count: AtomicU32::new(1),
        desc: d,
        mips,
        total_size,
        alignment,
        planes,
    });
    // SAFETY: checked non-null.
    unsafe { out_computer.write_unaligned(Box::into_raw(comp).cast::<c_void>()) };
    S_OK
}

unsafe fn computer_ref<'a>(this: *mut c_void) -> &'a XgTextureComputerCom {
    // SAFETY: `this` is a live `XgTextureComputerCom` created by `xg_create_texture_computer`.
    unsafe { &*(this as *const XgTextureComputerCom) }
}

unsafe extern "system" fn xg_add_ref(this: *mut c_void) -> u32 {
    unsafe { computer_ref(this) }
        .ref_count
        .fetch_add(1, Ordering::Relaxed)
        + 1
}

unsafe extern "system" fn xg_release(this: *mut c_void) -> u32 {
    let prev = unsafe { computer_ref(this) }
        .ref_count
        .fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        // SAFETY: last reference dropped; allocated by `Box::into_raw`.
        unsafe { drop(Box::from_raw(this as *mut XgTextureComputerCom)) };
        0
    } else {
        prev - 1
    }
}

fn mip_out(desc: &XgResourceDesc, l: &SurfaceLayout, i: usize) -> XgMipOut {
    let m = &l.mips[i];
    let bpe = u64::from(l.desc.element_bytes);
    let block = l.desc.block_dim;
    let three_d = desc.dimension == TEXTURE_3D;
    let array = u32::from(desc.depth_or_array).max(1);
    let depth_pitch = if three_d { m.depth_pitch } else { 1 };
    let mut out = XgMipOut {
        pitch_texels: m.pitch * block,
        pitch_bytes: m.pitch * l.desc.element_bytes,
        padded: [m.pitch, m.rows, if three_d { depth_pitch } else { array }],
        elements: [m.width, m.height],
        texels: [((desc.width >> i) as u32).max(1), (desc.height >> i).max(1)],
        depth_or_array: if three_d { m.depth } else { array },
        samples: l.desc.samples,
        slice_depth: l.block[2],
        ..XgMipOut::default()
    };
    let slice = u64::from(m.pitch) * u64::from(m.rows) * bpe;
    let depth_mul = u64::from(if three_d { depth_pitch } else { 1 });
    if !m.in_tail {
        out.offset = m.offset;
        out.slice_size = slice * u64::from(l.desc.samples);
        out.size = out.slice_size * depth_mul;
        out.alignment = l.alignment as u32;
        out.swizzle = l.desc.swizzle.0;
    } else {
        out.in_tail = 1;
        out.alignment = 256;
        out.swizzle = tail_swizzle(l.desc.swizzle);
        if l.thick {
            out.slice_size = l.alignment / u64::from(l.block[2].max(1));
            out.tail_position = m.tail_x | (m.tail_y << 11);
        } else {
            out.offset = u64::from(m.tail_offset);
            out.slice_size = slice;
        }
        out.size = out.slice_size * depth_mul;
    }
    out
}

unsafe extern "system" fn xg_get_layout(this: *mut c_void, out: *mut XgLayoutOut) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let c = unsafe { computer_ref(this) };
    // SAFETY: caller provides room for `XgLayoutOut`; all-zeroes is valid.
    let out = unsafe {
        out.write_bytes(0, 1);
        &mut *out
    };
    out.size = c.total_size;
    out.alignment = c.alignment;
    out.mips = c.mips;
    out.planes = c.planes.len() as u32;
    out.dimension = c.desc.dimension;
    let is_depth = c.desc.flags & ALLOW_DEPTH_STENCIL != 0 && (c.planes.len() > 1 || c.mips == 1);
    for (plane_out, p) in out.plane.iter_mut().zip(&c.planes) {
        let l = &p.layout;
        plane_out.usage = match (p.stencil, is_depth) {
            (true, _) => 8,
            (false, true) => 7,
            (false, false) => 1,
        };
        plane_out.size = l.total_size;
        plane_out.slice_size = l.slice_size;
        plane_out.offset = p.offset;
        plane_out.alignment = l.alignment;
        plane_out.element_bytes = l.desc.element_bytes;
        plane_out.standard_mips = l.first_tail_mip;
        plane_out.tail_mips = c.mips.saturating_sub(l.first_tail_mip);
        for (i, mip) in plane_out.mips.iter_mut().take(l.mips.len()).enumerate() {
            *mip = mip_out(&c.desc, l, i);
        }
    }
    S_OK
}

unsafe extern "system" fn xg_get_size(this: *mut c_void) -> u64 {
    unsafe { computer_ref(this) }.total_size
}

unsafe extern "system" fn xg_get_align(this: *mut c_void) -> u64 {
    unsafe { computer_ref(this) }.alignment
}

unsafe extern "system" fn xg_get_mip_offset(this: *mut c_void, plane: u32, mip: u32) -> u64 {
    let c = unsafe { computer_ref(this) };
    let Some(p) = c.planes.get(plane as usize) else {
        return 0;
    };
    let Some(m) = p.layout.mips.get(mip as usize) else {
        return 0;
    };
    p.offset + m.offset
}

unsafe extern "system" fn xg_get_texel_offset(
    this: *mut c_void,
    plane: u32,
    mip: u32,
    x: u64,
    y: u32,
    z: u32,
    _sample: u32,
    bit: *mut u32,
) -> u64 {
    if !bit.is_null() {
        // SAFETY: caller provides room for bit position or null.
        unsafe { bit.write_unaligned(0) };
    }
    let c = unsafe { computer_ref(this) };
    let Some(p) = c.planes.get(plane as usize) else {
        return 0;
    };
    let Ok(x) = u32::try_from(x) else {
        return 0;
    };
    let (slice, z_coord) = if p.layout.desc.dimension == Dimension::Tex3d {
        (0, z)
    } else {
        (z, 0)
    };
    p.layout
        .element_offset(mip, slice, x, y, z_coord)
        .map_or(0, |off| p.offset + off)
}

unsafe extern "system" fn xg_copy_into(
    this: *mut c_void,
    tiled: *mut u8,
    plane: u32,
    subresource: u32,
    linear: *const u8,
    row_pitch: u32,
    depth_pitch: u32,
) -> i32 {
    if tiled.is_null() || linear.is_null() {
        return E_INVALIDARG;
    }
    let c = unsafe { computer_ref(this) };
    let Some(p) = c.planes.get(plane as usize) else {
        return E_INVALIDARG;
    };
    let (mip, slice) = (subresource % c.mips, subresource / c.mips);
    let Some(m) = p.layout.mips.get(mip as usize) else {
        return E_INVALIDARG;
    };
    let bpp = p.layout.desc.element_bytes as usize;
    let tight_row = (m.width as usize) * bpp;
    let tight_depth = (m.height as usize) * tight_row;
    let tiled_len = p.layout.total_size as usize;
    // SAFETY: caller guarantees `tiled` spans the texture allocation.
    let tiled_slice =
        unsafe { std::slice::from_raw_parts_mut(tiled.add(p.offset as usize), tiled_len) };
    if row_pitch as usize == tight_row && (m.depth <= 1 || depth_pitch as usize == tight_depth) {
        let linear_len = tight_depth * (m.depth as usize);
        // SAFETY: caller guarantees `linear` spans the subresource.
        let linear_slice = unsafe { std::slice::from_raw_parts(linear, linear_len) };
        return match p.layout.retile_mip(mip, slice, linear_slice, tiled_slice) {
            Ok(()) => S_OK,
            Err(LayoutError::Unsupported) => E_NOTIMPL,
            Err(_) => E_INVALIDARG,
        };
    }
    for z in 0..m.depth {
        for y in 0..m.height {
            for x in 0..m.width {
                let Some(dst_off) = p.layout.element_offset(mip, slice, x, y, z) else {
                    return E_INVALIDARG;
                };
                let dst_off = dst_off as usize;
                if dst_off + bpp > tiled_slice.len() {
                    return E_INVALIDARG;
                }
                let src_off = (z as usize) * (depth_pitch as usize)
                    + (y as usize) * (row_pitch as usize)
                    + (x as usize) * bpp;
                // SAFETY: caller guarantees `linear` holds `m.depth` slices of `m.height` rows.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        linear.add(src_off),
                        tiled_slice.as_mut_ptr().add(dst_off),
                        bpp,
                    );
                }
            }
        }
    }
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn xg_copy_from(
    this: *mut c_void,
    linear: *mut u8,
    plane: u32,
    subresource: u32,
    _sample: u32,
    tiled: *const u8,
    row_pitch: u32,
    depth_pitch: u32,
) -> i32 {
    if tiled.is_null() || linear.is_null() {
        return E_INVALIDARG;
    }
    let c = unsafe { computer_ref(this) };
    let Some(p) = c.planes.get(plane as usize) else {
        return E_INVALIDARG;
    };
    let (mip, slice) = (subresource % c.mips, subresource / c.mips);
    let Some(m) = p.layout.mips.get(mip as usize) else {
        return E_INVALIDARG;
    };
    let bpp = p.layout.desc.element_bytes as usize;
    let tight_row = (m.width as usize) * bpp;
    let tight_depth = (m.height as usize) * tight_row;
    let tiled_len = p.layout.total_size as usize;
    // SAFETY: caller guarantees `tiled` spans the texture allocation.
    let tiled_slice =
        unsafe { std::slice::from_raw_parts(tiled.add(p.offset as usize), tiled_len) };
    if row_pitch as usize == tight_row && (m.depth <= 1 || depth_pitch as usize == tight_depth) {
        let linear_len = tight_depth * (m.depth as usize);
        // SAFETY: caller guarantees `linear` spans the subresource.
        let linear_slice = unsafe { std::slice::from_raw_parts_mut(linear, linear_len) };
        return match p.layout.detile_mip(mip, slice, tiled_slice, linear_slice) {
            Ok(()) => S_OK,
            Err(LayoutError::Unsupported) => E_NOTIMPL,
            Err(_) => E_INVALIDARG,
        };
    }
    for z in 0..m.depth {
        for y in 0..m.height {
            for x in 0..m.width {
                let Some(src_off) = p.layout.element_offset(mip, slice, x, y, z) else {
                    return E_INVALIDARG;
                };
                let src_off = src_off as usize;
                if src_off + bpp > tiled_slice.len() {
                    return E_INVALIDARG;
                }
                let dst_off = (z as usize) * (depth_pitch as usize)
                    + (y as usize) * (row_pitch as usize)
                    + (x as usize) * bpp;
                // SAFETY: caller guarantees `linear` holds `m.depth` slices of `m.height` rows.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tiled_slice.as_ptr().add(src_off),
                        linear.add(dst_off),
                        bpp,
                    );
                }
            }
        }
    }
    S_OK
}

unsafe extern "system" fn xg_get_tiling(
    this: *mut c_void,
    tiles: *mut u32,
    packed: *mut XgPackedMips,
    shape: *mut [u32; 3],
    count: *mut u32,
    first: u32,
    out: *mut XgSubresourceTiling,
) -> i32 {
    let c = unsafe { computer_ref(this) };
    let l = &c.planes[0].layout;
    if l.alignment != XG_TILE_BYTES {
        return E_FAIL;
    }
    if l.thick {
        return E_NOTIMPL;
    }
    let standard = l.first_tail_mip;
    let tail = standard < c.mips;
    let tail_tiles = match standard {
        0 => l.slice_size / XG_TILE_BYTES,
        s if s < c.mips => l.mips[s as usize - 1].offset / XG_TILE_BYTES,
        _ => 0,
    };
    let block = l.desc.block_dim;
    // SAFETY: each output pointer is null or points to caller-allocated storage.
    unsafe {
        if !tiles.is_null() {
            tiles.write_unaligned((l.total_size / XG_TILE_BYTES) as u32);
        }
        if !packed.is_null() {
            packed.write_unaligned(XgPackedMips {
                standard: standard as u8,
                packed: (c.mips - standard) as u8,
                tiles: tail_tiles as u32,
                start: 0,
            });
        }
        if !shape.is_null() {
            shape.write_unaligned([l.block[0] * block, l.block[1] * block, l.block[2]]);
        }
        if !count.is_null() {
            let max_count = count.read_unaligned();
            let slices = if tail { l.slices.min(2) } else { l.slices };
            let wanted = (standard * slices).saturating_sub(first).min(max_count);
            if !out.is_null() {
                for i in 0..wanted {
                    let (slice, mip) = ((first + i) / standard, (first + i) % standard);
                    let m = &l.mips[mip as usize];
                    let entry = if tail && slice > 0 {
                        XgSubresourceTiling::default()
                    } else {
                        XgSubresourceTiling {
                            width: m.pitch / l.block[0].max(1),
                            height: (m.rows / l.block[1].max(1)) as u16,
                            depth: 1,
                            start: ((u64::from(slice) * l.slice_size + m.offset) / XG_TILE_BYTES)
                                as u32,
                        }
                    };
                    out.add(i as usize).write_unaligned(entry);
                }
            }
            count.write_unaligned(wanted);
        }
    }
    S_OK
}

unsafe extern "system" fn xg_unused(_this: *mut c_void) -> i32 {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::crash::log_line("XGTextureAddressComputer: unimplemented method called");
    });
    E_NOTIMPL
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwizzleMode {
    Linear = 0,
    Swizzle64KS = 9,
    Swizzle64KD = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureLayout {
    pub width: u32,
    pub height: u32,
    pub bpp: u32,
    pub swizzle: SwizzleMode,
    pub row_pitch_bytes: u32,
    pub total_size_bytes: u64,
    pub alignment_bytes: u64,
}

impl TextureLayout {
    pub fn compute_2d(width: u32, height: u32, bpp: u32, swizzle: SwizzleMode) -> Self {
        match swizzle {
            SwizzleMode::Linear => {
                let row_pitch = (width * bpp).next_multiple_of(256);
                let total = (row_pitch as u64 * height as u64).next_multiple_of(4096);
                Self {
                    width,
                    height,
                    bpp,
                    swizzle,
                    row_pitch_bytes: row_pitch,
                    total_size_bytes: total,
                    alignment_bytes: 4096,
                }
            }
            SwizzleMode::Swizzle64KS | SwizzleMode::Swizzle64KD => {
                let tiles_x = width.div_ceil(8);
                let tiles_y = height.div_ceil(8);
                let raw = (tiles_x as u64) * (tiles_y as u64) * 64 * (bpp as u64);
                let total = raw.max(65_536).next_multiple_of(65_536);
                Self {
                    width,
                    height,
                    bpp,
                    swizzle,
                    row_pitch_bytes: tiles_x * 8 * bpp,
                    total_size_bytes: total,
                    alignment_bytes: 65_536,
                }
            }
        }
    }

    /// CPU reference for 8x8 Morton micro-tile offset (matches `detile.slang::Swizzle64KS`).
    pub fn swizzle_64ks_offset(x: u32, y: u32, width: u32, bpp: u32) -> usize {
        let tile_x = x >> 3;
        let tile_y = y >> 3;
        let tiles_per_row = (width + 7) >> 3;
        let lx = x & 7;
        let ly = y & 7;
        let morton = ((lx & 1) << 0)
            | ((ly & 1) << 1)
            | ((lx & 2) << 1)
            | ((ly & 2) << 2)
            | ((lx & 4) << 2)
            | ((ly & 4) << 3);
        let elem = ((tile_y * tiles_per_row + tile_x) << 6) | morton;
        (elem * bpp) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_64k_aligned_swizzle_layout() {
        let l = TextureLayout::compute_2d(256, 256, 4, SwizzleMode::Swizzle64KS);
        assert_eq!(l.alignment_bytes, 65_536);
        assert_eq!(l.total_size_bytes, 256 * 1024);
        assert_eq!(TextureLayout::swizzle_64ks_offset(0, 0, 16, 4), 0);
        assert_eq!(TextureLayout::swizzle_64ks_offset(1, 0, 16, 4), 4);
        assert_eq!(TextureLayout::swizzle_64ks_offset(0, 1, 16, 4), 8);
    }

    /// The console's 16-bit depth formats keep an 8-bit stencil plane after the
    /// depth plane.
    #[test]
    fn sixteen_bit_depth_has_a_stencil_plane() {
        for format in 118..=120 {
            // SAFETY: plain integers, for which zero is a value.
            let mut desc: XgResourceDesc = unsafe { std::mem::zeroed() };
            desc.dimension = TEXTURE_2D;
            (desc.width, desc.height) = (1280, 720);
            (desc.depth_or_array, desc.mips, desc.samples) = (1, 1, 1);
            (desc.format, desc.flags) = (format, 2);
            let (planes, _, total, _) = compute_xg_planes(&desc).unwrap();
            assert_eq!(planes.len(), 2, "format {format}");
            assert!(planes[1].stencil);
            assert!(planes[1].offset >= 1280 * 720 * 2);
            assert!(total >= 1280 * 720 * 3 && total <= 0x2f_0000, "{total:#x}");
        }
    }

    #[test]
    fn xg_xs_linear_and_tiled_layout_parity() {
        // Linear: 256-byte row pitch alignment, 4 KiB total alignment.
        let lin = TextureLayout::compute_2d(100, 37, 4, SwizzleMode::Linear);
        assert_eq!(lin.row_pitch_bytes, 512);
        assert_eq!(lin.alignment_bytes, 4096);
        assert_eq!(lin.total_size_bytes, (512u64 * 37).next_multiple_of(4096));

        // Tiny tiled surface still rounds up to minimum 64 KiB allocation.
        let tiny_s = TextureLayout::compute_2d(4, 4, 4, SwizzleMode::Swizzle64KS);
        let tiny_d = TextureLayout::compute_2d(4, 4, 4, SwizzleMode::Swizzle64KD);
        assert_eq!(tiny_s.total_size_bytes, 65_536);
        assert_eq!(tiny_d.total_size_bytes, 65_536);
        assert_eq!(tiny_s.row_pitch_bytes, 8 * 4);
        assert_eq!(tiny_s.alignment_bytes, 65_536);

        // Non-power-of-two 1080p RGBA8 tiled layout matches 8x8 tile ceiling.
        let hd = TextureLayout::compute_2d(1920, 1080, 4, SwizzleMode::Swizzle64KS);
        assert_eq!(hd.row_pitch_bytes, 240 * 8 * 4);
        assert_eq!(
            hd.total_size_bytes,
            (240u64 * 135 * 64 * 4).next_multiple_of(65_536)
        );
    }

    #[test]
    fn xg_xs_swizzle_64ks_morton_is_bijective_over_tiles() {
        let (w, h, bpp) = (16u32, 16u32, 8u32);
        let mut seen = vec![false; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let byte_off = TextureLayout::swizzle_64ks_offset(x, y, w, bpp);
                assert_eq!(byte_off % bpp as usize, 0);
                let elem = byte_off / bpp as usize;
                assert!(elem < seen.len());
                assert!(!seen[elem], "duplicate morton offset at ({x}, {y})");
                seen[elem] = true;
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn aligned_resource_size_uses_gfx10_footprint_and_alignment() {
        use crate::d3d12_abi::aligned_resource_size;
        use crate::d3d12_types::{DIMENSION_TEXTURE2D, ResourceDesc};

        // SW_4KB_S (0x105) BC7 256x256 single-mip keeps 4 KiB alignment instead of PC 64 KiB.
        let desc_4kb = ResourceDesc {
            dimension: DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 98, // DXGI_FORMAT_BC7_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0x105, // SWIZZLED | SW_4KB_S
            flags: 0,
        };
        assert_eq!(aligned_resource_size(&desc_4kb), (65_536, 4096));

        // SW_64KB_S (0x109) BC7 256x256 9-mip chain includes tail block + mip 0 = 131072, 64 KiB align.
        let desc_64kb = ResourceDesc {
            mip_levels: 9,
            layout: 0x109, // SWIZZLED | SW_64KB_S
            ..desc_4kb
        };
        assert_eq!(aligned_resource_size(&desc_64kb), (131_072, 65_536));
    }
}
