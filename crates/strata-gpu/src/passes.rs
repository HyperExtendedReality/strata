//! Live GPU compute dispatch wrappers for all 7 internal Slang shaders
//! (`msaa_resolve`, `chunk_dirty_hash`, `scatter_upload`, `rect_expand`,
//! `ambient_clamp`, `overlay_hud`, `bcpack_decode`) over 64-bit BDA.

use crate::{context::GpuError, runner::ComputeRunner};

/// The words of a pass of the software light. In tests from `<name>.spv` in
/// `STRATA_TEST_SPV` if it is there: trying a change without a build.
fn own_words(name: &str, spv: &[u8]) -> Vec<u32> {
    #[cfg(test)]
    if let Some(dir) = std::env::var_os("STRATA_TEST_SPV")
        && let Ok(other) = std::fs::read(std::path::Path::new(&dir).join(format!("{name}.spv")))
    {
        return spirv_words(&other);
    }
    let _ = name;
    spirv_words(spv)
}

pub(crate) fn spirv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub(crate) fn cached_spirv(
    slot: &'static std::sync::OnceLock<(u64, Vec<u32>)>,
    bytes: &[u8],
) -> (u64, &'static [u32]) {
    let (hash, words) = slot.get_or_init(|| {
        let w = spirv_words(bytes);
        (crate::runner::spirv_hash(&w), w)
    });
    (*hash, words.as_slice())
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

/// Push-constant payload for `cas_9tap.slang` (9-tap 3x3 FidelityFX CAS + shadow lift).
pub fn cas_9tap_push(
    src_addr: u64,
    dst_addr: u64,
    width: u32,
    height: u32,
    sharpness: f32,
    shadow_lift: f32,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(32);
    push_u64(&mut p, src_addr);
    push_u64(&mut p, dst_addr);
    push_u32(&mut p, width);
    push_u32(&mut p, height);
    push_f32(&mut p, sharpness.clamp(0.0, 1.0));
    push_f32(&mut p, shadow_lift.clamp(0.0, 0.28));
    p
}

/// The allocation and dispatch operations the BDA passes below need.
///
/// [`ComputeRunner`] implements it; tests substitute a failure-injecting
/// backend to prove every allocation is released on every error path.
///
/// Contract for [`Self::dispatch`]: when it returns, `Ok` or `Err`, the
/// device no longer accesses any buffer the dispatch used. For
/// `ComputeRunner` this holds because submission waits on its fence, a
/// failed fence wait (other than device loss, after which destruction is
/// permitted) waits again for the submission to land, and a failed
/// `vkQueueSubmit` submitted nothing.
pub(crate) trait PassBackend {
    type Buf;
    fn alloc(&self, size: u64) -> Result<Self::Buf, GpuError>;
    fn free(&self, buf: Self::Buf);
    fn bda(buf: &Self::Buf) -> u64;
    fn size(buf: &Self::Buf) -> u64;
    /// Copies `data` to the start of `buf` (`data.len() <= size(buf)`).
    fn write(buf: &mut Self::Buf, data: &[u8]);
    /// Copies the start of `buf` into `out` (`out.len() <= size(buf)`).
    fn read(buf: &Self::Buf, out: &mut [u8]);
    fn dispatch(&self, words: &[u32], push: &[u8], groups: [u32; 3]) -> Result<(), GpuError>;
}

impl PassBackend for ComputeRunner {
    type Buf = crate::runner::BdaBuffer;

    fn alloc(&self, size: u64) -> Result<Self::Buf, GpuError> {
        self.alloc_bda_buffer(size)
    }

    fn free(&self, buf: Self::Buf) {
        self.free_bda_buffer(buf);
    }

    fn bda(buf: &Self::Buf) -> u64 {
        buf.bda
    }

    fn size(buf: &Self::Buf) -> u64 {
        buf.size
    }

    fn write(buf: &mut Self::Buf, data: &[u8]) {
        // SAFETY: BDA buffers are persistently mapped host-visible memory of
        // `buf.size` bytes; ScopedBda::write checked the length.
        unsafe { buf.as_mut_slice::<u8>(data.len()).copy_from_slice(data) };
    }

    fn read(buf: &Self::Buf, out: &mut [u8]) {
        // SAFETY: as in `write`; the dispatch has completed before readback.
        out.copy_from_slice(unsafe { buf.as_slice::<u8>(out.len()) });
    }

    fn dispatch(&self, words: &[u32], push: &[u8], groups: [u32; 3]) -> Result<(), GpuError> {
        self.dispatch_spirv(words, push, groups)
    }
}

/// RAII guard for a pass buffer: multi-allocation paths never leak earlier
/// buffers on early `?` returns, and buffers outlive the (waited) dispatch
/// because guards drop only after it returns.
struct ScopedBda<'a, B: PassBackend> {
    backend: &'a B,
    buf: Option<B::Buf>,
}

impl<'a, B: PassBackend> ScopedBda<'a, B> {
    fn alloc(backend: &'a B, size: u64) -> Result<Self, GpuError> {
        let buf = backend.alloc(size)?;
        Ok(Self {
            backend,
            buf: Some(buf),
        })
    }

    fn get(&self) -> &B::Buf {
        self.buf.as_ref().expect("ScopedBda already freed")
    }

    fn bda(&self) -> u64 {
        B::bda(self.get())
    }

    fn write(&mut self, data: &[u8]) -> Result<(), GpuError> {
        let buf = self.buf.as_mut().expect("ScopedBda already freed");
        if data.len() as u64 > B::size(buf) {
            return Err(GpuError::Unsupported("pass input larger than its buffer"));
        }
        B::write(buf, data);
        Ok(())
    }

    fn read(&self, out: &mut [u8]) -> Result<(), GpuError> {
        if out.len() as u64 > B::size(self.get()) {
            return Err(GpuError::Unsupported(
                "pass readback larger than its buffer",
            ));
        }
        B::read(self.get(), out);
        Ok(())
    }
}

impl<B: PassBackend> Drop for ScopedBda<'_, B> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.backend.free(buf);
        }
    }
}

/// Vulkan's guaranteed minimum `maxComputeWorkGroupCount` per dimension.
/// A portable cap for single-dispatch passes. The runner also validates
/// workgroup counts against the selected adapter.
const MAX_DISPATCH_GROUPS_PER_DIM: u32 = 65_535;

/// Validate inputs for `msaa_resolve.slang` before allocating or dispatching.
/// Returns `(required_src_bytes, dst_bytes)`.
pub fn validate_msaa_resolve_inputs(
    src_len: usize,
    width: u32,
    height: u32,
    sample_count: u32,
    format_mode: u32,
) -> Result<(usize, usize), GpuError> {
    if format_mode > 3 {
        return Err(GpuError::Unsupported(
            "msaa_resolve unsupported format_mode (expected 0..=3)",
        ));
    }
    if !matches!(sample_count, 1 | 2 | 4 | 8 | 16) {
        return Err(GpuError::Unsupported(
            "msaa_resolve unsupported sample_count (expected 1, 2, 4, 8, or 16)",
        ));
    }
    if width == 0 || height == 0 {
        return Ok((0, 0));
    }
    if width.div_ceil(8) > MAX_DISPATCH_GROUPS_PER_DIM
        || height.div_ceil(8) > MAX_DISPATCH_GROUPS_PER_DIM
    {
        return Err(GpuError::Unsupported(
            "msaa_resolve extent exceeds Vulkan compute dispatch group limit",
        ));
    }
    // msaa_resolve.slang computes `uint32_t base_sample = (dtid.y * width + dtid.x) * samples`.
    width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(sample_count))
        .ok_or(GpuError::Unsupported(
            "msaa_resolve pixel*sample index overflows u32",
        ))?;

    let pixel_bytes: usize = if format_mode == 1 { 16 } else { 4 };
    let dst_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(pixel_bytes))
        .ok_or(GpuError::Unsupported(
            "msaa_resolve destination size overflow",
        ))?;
    let required_src_len = dst_len
        .checked_mul(sample_count as usize)
        .ok_or(GpuError::Unsupported("msaa_resolve source size overflow"))?;
    if src_len < required_src_len {
        return Err(GpuError::Unsupported(
            "msaa_resolve source buffer too small for extent and sample count",
        ));
    }
    Ok((required_src_len, dst_len))
}

/// CPU reference matching `msaa_resolve.slang` for modes 0..=3.
pub fn msaa_resolve_cpu_reference(
    src: &[u8],
    width: u32,
    height: u32,
    sample_count: u32,
    format_mode: u32,
) -> Result<Vec<u8>, GpuError> {
    let (_req_src, dst_len) =
        validate_msaa_resolve_inputs(src.len(), width, height, sample_count, format_mode)?;
    if dst_len == 0 {
        return Ok(Vec::new());
    }
    let pixels = (width as usize) * (height as usize);
    let samples = sample_count as usize;
    let mut out = vec![0u8; dst_len];
    match format_mode {
        0 => {
            for p in 0..pixels {
                let mut acc = [0u32; 4];
                for s in 0..samples {
                    let off = (p * samples + s) * 4;
                    for c in 0..4 {
                        acc[c] += u32::from(src[off + c]);
                    }
                }
                let dst_off = p * 4;
                let half_samples = sample_count >> 1;
                for c in 0..4 {
                    out[dst_off + c] = ((acc[c] + half_samples) / sample_count) as u8;
                }
            }
        }
        1 => {
            for p in 0..pixels {
                let mut acc = [0f32; 4];
                for s in 0..samples {
                    let off = (p * samples + s) * 16;
                    for c in 0..4 {
                        let v = f32::from_le_bytes(
                            src[off + c * 4..off + c * 4 + 4].try_into().unwrap(),
                        );
                        acc[c] += v;
                    }
                }
                let dst_off = p * 16;
                for c in 0..4 {
                    let v = acc[c] / (sample_count as f32);
                    out[dst_off + c * 4..dst_off + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        2 | 3 => {
            for p in 0..pixels {
                let first_off = (p * samples) * 4;
                let mut best =
                    f32::from_le_bytes(src[first_off..first_off + 4].try_into().unwrap());
                for s in 1..samples {
                    let off = (p * samples + s) * 4;
                    let v = f32::from_le_bytes(src[off..off + 4].try_into().unwrap());
                    best = if format_mode == 2 {
                        best.min(v)
                    } else {
                        best.max(v)
                    };
                }
                out[p * 4..p * 4 + 4].copy_from_slice(&best.to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Validate inputs for `bcpack_decode.slang` before allocating or dispatching.
/// Returns `(required_stream_bytes, dst_bytes)`.
pub fn validate_bcpack_decode_inputs(
    endpoints_len: usize,
    indices_len: usize,
    block_count: u32,
    block_bytes: u32,
    format_id: u32,
) -> Result<(usize, usize), GpuError> {
    let expected_bytes = match format_id {
        1 | 4 => 8u32,              // BC1, BC4
        2 | 3 | 5 | 6 | 7 => 16u32, // BC2, BC3, BC5, BC6H, BC7
        _ => {
            return Err(GpuError::Unsupported(
                "bcpack_decode unsupported format_id (expected 1..=7)",
            ));
        }
    };
    if block_bytes != expected_bytes {
        return Err(GpuError::Unsupported(
            "bcpack_decode block_bytes does not match format_id",
        ));
    }
    if block_count == 0 {
        return Ok((0, 0));
    }
    if block_count.div_ceil(64) > MAX_DISPATCH_GROUPS_PER_DIM {
        return Err(GpuError::Unsupported(
            "bcpack_decode block_count exceeds Vulkan compute dispatch group limit",
        ));
    }
    let half_bytes = (block_bytes / 2) as usize;
    let required_stream_bytes = (block_count as usize)
        .checked_mul(half_bytes)
        .ok_or(GpuError::Unsupported("bcpack_decode stream size overflow"))?;
    let out_len = (block_count as usize)
        .checked_mul(block_bytes as usize)
        .ok_or(GpuError::Unsupported("bcpack_decode output size overflow"))?;
    if endpoints_len < required_stream_bytes || indices_len < required_stream_bytes {
        return Err(GpuError::Unsupported(
            "bcpack_decode endpoint or index stream too small for block_count",
        ));
    }
    Ok((required_stream_bytes, out_len))
}

/// CPU reference matching `bcpack_decode.slang`.
pub fn bcpack_decode_cpu_reference(
    endpoints: &[u8],
    indices: &[u8],
    block_count: u32,
    block_bytes: u32,
    format_id: u32,
) -> Result<Vec<u8>, GpuError> {
    let (_req, out_len) = validate_bcpack_decode_inputs(
        endpoints.len(),
        indices.len(),
        block_count,
        block_bytes,
        format_id,
    )?;
    if out_len == 0 {
        return Ok(Vec::new());
    }
    let half = (block_bytes / 2) as usize;
    let blk = block_bytes as usize;
    let mut out = vec![0u8; out_len];
    for b in 0..block_count as usize {
        out[b * blk..b * blk + half].copy_from_slice(&endpoints[b * half..(b + 1) * half]);
        out[b * blk + half..(b + 1) * blk].copy_from_slice(&indices[b * half..(b + 1) * half]);
    }
    Ok(out)
}

/// Dispatches the 9-tap (3x3) FidelityFX CAS compute shader (`cas_9tap.slang`)
/// on the 3D scene plane over 64-bit BDA.
pub fn run_cas_9tap(
    runner: &ComputeRunner,
    src_rgba: &[u8],
    width: u32,
    height: u32,
    sharpness: f32,
    shadow_lift: f32,
) -> Result<Vec<u8>, GpuError> {
    cas_9tap_with(runner, src_rgba, width, height, sharpness, shadow_lift)
}

fn cas_9tap_with<B: PassBackend>(
    backend: &B,
    src_rgba: &[u8],
    width: u32,
    height: u32,
    sharpness: f32,
    shadow_lift: f32,
) -> Result<Vec<u8>, GpuError> {
    let byte_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(GpuError::Unsupported("cas_9tap buffer size overflow"))?;
    if src_rgba.len() != byte_len {
        return Err(GpuError::Unsupported(
            "cas_9tap source length does not match width * height * 4",
        ));
    }
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let mut src_buf = ScopedBda::alloc(backend, byte_len as u64)?;
    let dst_buf = ScopedBda::alloc(backend, byte_len as u64)?;
    src_buf.write(src_rgba)?;
    let push = cas_9tap_push(
        src_buf.bda(),
        dst_buf.bda(),
        width,
        height,
        sharpness,
        shadow_lift,
    );
    static CAS_WORDS: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
    let (_, words) = cached_spirv(&CAS_WORDS, strata_runtime_shaders::CAS_9TAP_SPV);
    backend.dispatch(words, &push, [width.div_ceil(8), height.div_ceil(8), 1])?;
    let mut out = vec![0u8; byte_len];
    dst_buf.read(&mut out)?;
    Ok(out)
}

/// Push-constant payload for `msaa_resolve.slang`.
pub fn msaa_resolve_push(
    src_addr: u64,
    dst_addr: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    format_mode: u32,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(32);
    push_u64(&mut p, src_addr);
    push_u64(&mut p, dst_addr);
    push_u32(&mut p, width);
    push_u32(&mut p, height);
    push_u32(&mut p, sample_count);
    push_u32(&mut p, format_mode);
    p
}

/// Push-constant payload for `chunk_dirty_hash.slang`.
pub fn chunk_dirty_hash_push(
    src_addr: u64,
    prev_hash_addr: u64,
    dirty_flags_addr: u64,
    chunk_count: u32,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(32);
    push_u64(&mut p, src_addr);
    push_u64(&mut p, prev_hash_addr);
    push_u64(&mut p, dirty_flags_addr);
    push_u32(&mut p, chunk_count);
    push_u32(&mut p, 0);
    p
}

/// Push-constant payload for `scatter_upload.slang`.
pub fn scatter_upload_push(
    dst_addr: u64,
    entries_addr: u64,
    count: u32,
    mode: u32,
    fill_value: u32,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(32);
    push_u64(&mut p, dst_addr);
    push_u64(&mut p, entries_addr);
    push_u32(&mut p, count);
    push_u32(&mut p, mode);
    push_u32(&mut p, fill_value);
    push_u32(&mut p, 0);
    p
}

/// Push-constant payload for `rect_expand.slang`.
pub fn rect_expand_push(src_verts_addr: u64, dst_verts_addr: u64, rect_count: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(24);
    push_u64(&mut p, src_verts_addr);
    push_u64(&mut p, dst_verts_addr);
    push_u32(&mut p, rect_count);
    push_u32(&mut p, 0);
    p
}

/// Push-constant payload for `upscale.slang` (both passes).
pub fn upscale_push(
    src: u64,
    dst: u64,
    src_wh: [u32; 2],
    dst_wh: [u32; 2],
    sharpness: f32,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(40);
    p.extend_from_slice(&src.to_le_bytes());
    p.extend_from_slice(&dst.to_le_bytes());
    for v in [src_wh[0], src_wh[1], dst_wh[0], dst_wh[1]] {
        push_u32(&mut p, v);
    }
    push_f32(&mut p, sharpness);
    push_u32(&mut p, 0);
    p
}

/// Push-constant payload for `ambient_clamp.slang`.
pub fn ambient_clamp_push(
    surface_addr: u64,
    width: u32,
    height: u32,
    ambient_floor: f32,
    max_luminance: f32,
    scrub_nans: bool,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(32);
    push_u64(&mut p, surface_addr);
    push_u32(&mut p, width);
    push_u32(&mut p, height);
    push_f32(&mut p, ambient_floor);
    push_f32(&mut p, max_luminance);
    push_u32(&mut p, u32::from(scrub_nans));
    push_u32(&mut p, 0);
    p
}

/// Push constants of `reflection_limit.slang`.
#[derive(Debug, Clone, Copy)]
pub struct ReflectionLimitParams {
    pub src_addr: u64,
    pub cells_addr: u64,
    pub points_addr: u64,
    pub sky_addr: u64,
    pub width: u32,
    pub height: u32,
    pub mode: u32,
    pub rgba16f: bool,
    pub multiple: f32,
    pub carry: f32,
}

pub fn reflection_limit_push(params: ReflectionLimitParams) -> Vec<u8> {
    let mut p = Vec::with_capacity(56);
    push_u64(&mut p, params.src_addr);
    push_u64(&mut p, params.cells_addr);
    push_u64(&mut p, params.points_addr);
    push_u64(&mut p, params.sky_addr);
    push_u32(&mut p, params.width);
    push_u32(&mut p, params.height);
    push_u32(&mut p, params.mode);
    push_u32(&mut p, u32::from(params.rgba16f));
    push_f32(&mut p, params.multiple);
    push_f32(&mut p, params.carry);
    p
}

/// Push-constant payload (128 bytes) for `ambient_fallback.slang`.
#[derive(Debug, Clone, Copy)]
pub struct AmbientFallbackParams {
    pub src_addr: u64,
    pub depth_addr: u64,
    pub cells_addr: u64,
    pub points_addr: u64,
    pub width: u32,
    pub height: u32,
    pub depth_slices: u32,
    pub mode: u32,
    pub level: f32,
    pub floor_level: f32,
    pub most_mult: f32,
    pub flags: u32,
    pub follow: f32,
    pub jump_factor: f32,
    pub crease_strength: f32,
    pub crease_radius: f32,
    pub near_plane: f32,
    pub tan_y: f32,
    pub air_multiple: f32,
    pub dt: f32,
    pub carry: f32,
    pub pre: f32,
    pub albedo_addr: u64,
    pub store_addr: u64,
    pub marks_addr: u64,
}

pub fn ambient_fallback_push(params: AmbientFallbackParams) -> Vec<u8> {
    let mut p = Vec::with_capacity(128);
    push_u64(&mut p, params.src_addr);
    push_u64(&mut p, params.depth_addr);
    push_u64(&mut p, params.cells_addr);
    push_u64(&mut p, params.points_addr);
    push_u32(&mut p, params.width);
    push_u32(&mut p, params.height);
    push_u32(&mut p, params.depth_slices);
    push_u32(&mut p, params.mode);
    push_f32(&mut p, params.level);
    push_f32(&mut p, params.floor_level);
    push_f32(&mut p, params.most_mult);
    push_u32(&mut p, params.flags);
    push_f32(&mut p, params.follow);
    push_f32(&mut p, params.jump_factor);
    push_f32(&mut p, params.crease_strength);
    push_f32(&mut p, params.crease_radius);
    push_f32(&mut p, params.near_plane);
    push_f32(&mut p, params.tan_y);
    push_f32(&mut p, params.air_multiple);
    push_f32(&mut p, params.dt);
    push_f32(&mut p, params.carry);
    push_f32(&mut p, params.pre);
    push_u64(&mut p, params.albedo_addr);
    push_u64(&mut p, params.store_addr);
    push_u64(&mut p, params.marks_addr);
    p
}

/// Push-constant payload for `overlay_hud.slang`.
#[allow(clippy::too_many_arguments)]
pub fn overlay_hud_push(
    fb_addr: u64,
    frametimes_addr: u64,
    fb_width: u32,
    fb_height: u32,
    box_rect: [u32; 4],
    vram_ratio: f32,
    ram_ratio: f32,
    backdrop_alpha: f32,
    sample_count: u32,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(56);
    push_u64(&mut p, fb_addr);
    push_u64(&mut p, frametimes_addr);
    push_u32(&mut p, fb_width);
    push_u32(&mut p, fb_height);
    for v in box_rect {
        push_u32(&mut p, v);
    }
    push_f32(&mut p, vram_ratio);
    push_f32(&mut p, ram_ratio);
    push_f32(&mut p, backdrop_alpha);
    push_u32(&mut p, sample_count);
    p
}

/// Push-constant payload for `bcpack_decode.slang`.
pub fn bcpack_decode_push(
    endpoints_addr: u64,
    indices_addr: u64,
    dst_blocks_addr: u64,
    block_count: u32,
    block_bytes: u32,
    format_id: u32,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(40);
    push_u64(&mut p, endpoints_addr);
    push_u64(&mut p, indices_addr);
    push_u64(&mut p, dst_blocks_addr);
    push_u32(&mut p, block_count);
    push_u32(&mut p, block_bytes);
    push_u32(&mut p, format_id);
    push_u32(&mut p, 0);
    p
}

/// A source rectangle and destination origin for a region MSAA resolve
/// (`ResolveSubresourceRegion`-style), in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsaaResolveRegion {
    /// Full extent of the packed multisampled source surface.
    pub src_extent: [u32; 2],
    /// `[x, y, width, height]` of the source rectangle.
    pub src_rect: [u32; 4],
    /// Full extent of the single-sample destination surface.
    pub dst_extent: [u32; 2],
    /// Destination `[x, y]` of the rectangle's top-left pixel.
    pub dst_origin: [u32; 2],
}

/// Bytes per source sample / destination pixel for `format_mode`.
const fn msaa_pixel_bytes(format_mode: u32) -> usize {
    if format_mode == 1 { 16 } else { 4 }
}

/// Validate a region resolve against both surfaces. Returns the bytes per
/// pixel. The whole-surface checks of [`validate_msaa_resolve_inputs`]
/// apply to the source and to the rectangle.
pub fn validate_msaa_resolve_region(
    src_len: usize,
    dst_len: usize,
    region: &MsaaResolveRegion,
    sample_count: u32,
    format_mode: u32,
) -> Result<usize, GpuError> {
    let [sw, sh] = region.src_extent;
    let [rx, ry, rw, rh] = region.src_rect;
    let [dw, dh] = region.dst_extent;
    let [dx, dy] = region.dst_origin;
    validate_msaa_resolve_inputs(src_len, sw, sh, sample_count, format_mode)?;
    validate_msaa_resolve_inputs(usize::MAX, rw, rh, sample_count, format_mode)?;
    let inside = |origin: u32, len: u32, extent: u32| {
        origin.checked_add(len).is_some_and(|end| end <= extent)
    };
    if !inside(rx, rw, sw) || !inside(ry, rh, sh) {
        return Err(GpuError::Unsupported(
            "msaa_resolve source rectangle out of bounds",
        ));
    }
    if !inside(dx, rw, dw) || !inside(dy, rh, dh) {
        return Err(GpuError::Unsupported(
            "msaa_resolve destination rectangle out of bounds",
        ));
    }
    let pixel_bytes = msaa_pixel_bytes(format_mode);
    let required_dst = (dw as usize)
        .checked_mul(dh as usize)
        .and_then(|px| px.checked_mul(pixel_bytes))
        .ok_or(GpuError::Unsupported(
            "msaa_resolve destination size overflow",
        ))?;
    if dst_len < required_dst {
        return Err(GpuError::Unsupported(
            "msaa_resolve destination buffer too small for its extent",
        ));
    }
    Ok(pixel_bytes)
}

/// Packs the rectangle's samples into a tight `rw * rh * samples` surface.
fn gather_msaa_rect(src: &[u8], region: &MsaaResolveRegion, samples: usize, px: usize) -> Vec<u8> {
    let [sw, _] = region.src_extent;
    let [rx, ry, rw, rh] = region.src_rect.map(|v| v as usize);
    let row = rw * samples * px;
    let mut out = Vec::with_capacity(row * rh);
    for y in ry..ry + rh {
        let start = (y * sw as usize + rx) * samples * px;
        out.extend_from_slice(&src[start..start + row]);
    }
    out
}

/// Writes a tight `rw * rh` resolved block into `dst` at the region's origin.
fn scatter_resolved_rect(resolved: &[u8], dst: &mut [u8], region: &MsaaResolveRegion, px: usize) {
    let [dw, _] = region.dst_extent;
    let [dx, dy] = region.dst_origin.map(|v| v as usize);
    let [_, _, rw, rh] = region.src_rect.map(|v| v as usize);
    for y in 0..rh {
        let start = ((dy + y) * dw as usize + dx) * px;
        dst[start..start + rw * px].copy_from_slice(&resolved[y * rw * px..(y + 1) * rw * px]);
    }
}

/// CPU reference for a region resolve: pixels outside the destination
/// rectangle keep their previous contents.
pub fn msaa_resolve_region_cpu_reference(
    src: &[u8],
    dst: &mut [u8],
    region: &MsaaResolveRegion,
    sample_count: u32,
    format_mode: u32,
) -> Result<(), GpuError> {
    let px = validate_msaa_resolve_region(src.len(), dst.len(), region, sample_count, format_mode)?;
    let [_, _, rw, rh] = region.src_rect;
    if rw == 0 || rh == 0 {
        return Ok(());
    }
    let packed = gather_msaa_rect(src, region, sample_count as usize, px);
    let resolved = msaa_resolve_cpu_reference(&packed, rw, rh, sample_count, format_mode)?;
    scatter_resolved_rect(&resolved, dst, region, px);
    Ok(())
}

fn msaa_resolve_with<B: PassBackend>(
    backend: &B,
    src: &[u8],
    width: u32,
    height: u32,
    sample_count: u32,
    format_mode: u32,
) -> Result<Vec<u8>, GpuError> {
    let (required_src_len, dst_len) =
        validate_msaa_resolve_inputs(src.len(), width, height, sample_count, format_mode)?;
    if dst_len == 0 {
        return Ok(Vec::new());
    }
    let mut src_buf = ScopedBda::alloc(backend, required_src_len as u64)?;
    let dst_buf = ScopedBda::alloc(backend, dst_len as u64)?;
    src_buf.write(&src[..required_src_len])?;
    let pc = msaa_resolve_push(
        src_buf.bda(),
        dst_buf.bda(),
        width,
        height,
        sample_count,
        format_mode,
    );
    let words = spirv_words(strata_runtime_shaders::MSAA_RESOLVE_SPV);
    backend.dispatch(&words, &pc, [width.div_ceil(8), height.div_ceil(8), 1])?;
    let mut out = vec![0u8; dst_len];
    dst_buf.read(&mut out)?;
    Ok(out)
}

fn chunk_dirty_hash_with<B: PassBackend>(
    backend: &B,
    src: &[u8],
    prev_hashes: &mut [u32],
) -> Result<Vec<u32>, GpuError> {
    let chunks = (src.len() / 64).min(prev_hashes.len());
    if chunks == 0 {
        return Ok(Vec::new());
    }
    let count = u32::try_from(chunks)
        .map_err(|_| GpuError::Unsupported("chunk_dirty_hash chunk count exceeds u32"))?;
    let mut src_buf = ScopedBda::alloc(backend, (chunks * 64) as u64)?;
    let mut hash_buf = ScopedBda::alloc(backend, (chunks * 4) as u64)?;
    let flag_buf = ScopedBda::alloc(backend, (chunks * 4) as u64)?;
    src_buf.write(&src[..chunks * 64])?;
    let prev_bytes: Vec<u8> = prev_hashes[..chunks]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    hash_buf.write(&prev_bytes)?;
    let pc = chunk_dirty_hash_push(src_buf.bda(), hash_buf.bda(), flag_buf.bda(), count);
    let words = spirv_words(strata_runtime_shaders::CHUNK_DIRTY_HASH_SPV);
    backend.dispatch(&words, &pc, [count.div_ceil(64), 1, 1])?;
    let mut flags_bytes = vec![0u8; chunks * 4];
    let mut new_hash_bytes = vec![0u8; chunks * 4];
    flag_buf.read(&mut flags_bytes)?;
    hash_buf.read(&mut new_hash_bytes)?;
    // Only commit the new hashes once every step succeeded.
    for (dst, c) in prev_hashes[..chunks]
        .iter_mut()
        .zip(new_hash_bytes.chunks_exact(4))
    {
        *dst = u32::from_le_bytes(c.try_into().unwrap());
    }
    Ok(flags_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn scatter_upload_with<B: PassBackend>(
    backend: &B,
    dst_addr: u64,
    entries: &[(u32, u32)],
) -> Result<(), GpuError> {
    if entries.is_empty() {
        return Ok(());
    }
    let count = u32::try_from(entries.len())
        .map_err(|_| GpuError::Unsupported("scatter_upload entry count exceeds u32"))?;
    let bytes: Vec<u8> = entries
        .iter()
        .flat_map(|&(off, val)| [off.to_le_bytes(), val.to_le_bytes()].concat())
        .collect();
    let mut ent_buf = ScopedBda::alloc(backend, bytes.len() as u64)?;
    ent_buf.write(&bytes)?;
    let pc = scatter_upload_push(dst_addr, ent_buf.bda(), count, 0, 0);
    let words = spirv_words(strata_runtime_shaders::SCATTER_UPLOAD_SPV);
    backend.dispatch(&words, &pc, [count.div_ceil(64), 1, 1])
}

fn rect_expand_with<B: PassBackend>(
    backend: &B,
    src_verts: &[[f32; 4]],
) -> Result<Vec<[f32; 4]>, GpuError> {
    let rect_count = src_verts.len() / 3;
    if rect_count == 0 {
        return Ok(Vec::new());
    }
    let count = u32::try_from(rect_count)
        .map_err(|_| GpuError::Unsupported("rect_expand rectangle count exceeds u32"))?;
    let src_bytes: Vec<u8> = src_verts[..rect_count * 3]
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let dst_len = rect_count
        .checked_mul(6 * 16)
        .ok_or(GpuError::Unsupported("rect_expand output size overflow"))?;
    let mut src_buf = ScopedBda::alloc(backend, src_bytes.len() as u64)?;
    let dst_buf = ScopedBda::alloc(backend, dst_len as u64)?;
    src_buf.write(&src_bytes)?;
    let pc = rect_expand_push(src_buf.bda(), dst_buf.bda(), count);
    let words = spirv_words(strata_runtime_shaders::RECT_EXPAND_SPV);
    backend.dispatch(&words, &pc, [count.div_ceil(64), 1, 1])?;
    let mut out_bytes = vec![0u8; dst_len];
    dst_buf.read(&mut out_bytes)?;
    Ok(out_bytes
        .chunks_exact(16)
        .map(|c| {
            [
                f32::from_le_bytes(c[0..4].try_into().unwrap()),
                f32::from_le_bytes(c[4..8].try_into().unwrap()),
                f32::from_le_bytes(c[8..12].try_into().unwrap()),
                f32::from_le_bytes(c[12..16].try_into().unwrap()),
            ]
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn overlay_hud_with<B: PassBackend>(
    backend: &B,
    fb_addr: u64,
    frametimes_ms: &[f32],
    fb_width: u32,
    fb_height: u32,
    box_rect: [u32; 4],
    vram_ratio: f32,
    ram_ratio: f32,
    backdrop_alpha: f32,
) -> Result<(), GpuError> {
    if box_rect[2] == 0 || box_rect[3] == 0 {
        return Ok(());
    }
    let mut samples = [0f32; 120];
    let count = frametimes_ms.len().min(120);
    samples[..count].copy_from_slice(&frametimes_ms[..count]);
    let ft_bytes: Vec<u8> = samples.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut ft_buf = ScopedBda::alloc(backend, ft_bytes.len() as u64)?;
    ft_buf.write(&ft_bytes)?;
    let pc = overlay_hud_push(
        fb_addr,
        ft_buf.bda(),
        fb_width,
        fb_height,
        box_rect,
        vram_ratio,
        ram_ratio,
        backdrop_alpha,
        count as u32,
    );
    let words = spirv_words(strata_runtime_shaders::OVERLAY_HUD_SPV);
    backend.dispatch(
        &words,
        &pc,
        [box_rect[2].div_ceil(8), box_rect[3].div_ceil(8), 1],
    )
}

fn bcpack_decode_with<B: PassBackend>(
    backend: &B,
    endpoints: &[u8],
    indices: &[u8],
    block_count: u32,
    block_bytes: u32,
    format_id: u32,
) -> Result<Vec<u8>, GpuError> {
    let (required_stream_bytes, out_len) = validate_bcpack_decode_inputs(
        endpoints.len(),
        indices.len(),
        block_count,
        block_bytes,
        format_id,
    )?;
    if out_len == 0 {
        return Ok(Vec::new());
    }
    let mut ep_buf = ScopedBda::alloc(backend, required_stream_bytes as u64)?;
    let mut ix_buf = ScopedBda::alloc(backend, required_stream_bytes as u64)?;
    let dst_buf = ScopedBda::alloc(backend, out_len as u64)?;
    ep_buf.write(&endpoints[..required_stream_bytes])?;
    ix_buf.write(&indices[..required_stream_bytes])?;
    let pc = bcpack_decode_push(
        ep_buf.bda(),
        ix_buf.bda(),
        dst_buf.bda(),
        block_count,
        block_bytes,
        format_id,
    );
    let words = spirv_words(strata_runtime_shaders::BCPACK_DECODE_SPV);
    backend.dispatch(&words, &pc, [block_count.div_ceil(64), 1, 1])?;
    let mut out = vec![0u8; out_len];
    dst_buf.read(&mut out)?;
    Ok(out)
}

impl ComputeRunner {
    /// Dispatch `msaa_resolve.slang` on GPU to resolve an RGBA8/RGBA32F/R32F MSAA surface.
    pub fn msaa_resolve_gpu(
        &self,
        src: &[u8],
        width: u32,
        height: u32,
        sample_count: u32,
        format_mode: u32,
    ) -> Result<Vec<u8>, GpuError> {
        msaa_resolve_with(self, src, width, height, sample_count, format_mode)
    }

    /// Resolve `region.src_rect` of a packed multisampled surface into `dst`
    /// at `region.dst_origin` with `msaa_resolve.slang`. Pixels of `dst`
    /// outside the rectangle are left unchanged; `dst` is untouched on error.
    pub fn msaa_resolve_region_gpu(
        &self,
        src: &[u8],
        dst: &mut [u8],
        region: &MsaaResolveRegion,
        sample_count: u32,
        format_mode: u32,
    ) -> Result<(), GpuError> {
        let px =
            validate_msaa_resolve_region(src.len(), dst.len(), region, sample_count, format_mode)?;
        let [_, _, rw, rh] = region.src_rect;
        if rw == 0 || rh == 0 {
            return Ok(());
        }
        let packed = gather_msaa_rect(src, region, sample_count as usize, px);
        let resolved = msaa_resolve_with(self, &packed, rw, rh, sample_count, format_mode)?;
        scatter_resolved_rect(&resolved, dst, region, px);
        Ok(())
    }

    /// Dispatch `chunk_dirty_hash.slang` over 64-byte chunks, updating `prev_hashes`
    /// and returning per-chunk dirty flags (`1` = changed, `0` = clean).
    /// `prev_hashes` is unchanged on error.
    pub fn chunk_dirty_hash_gpu(
        &self,
        src: &[u8],
        prev_hashes: &mut [u32],
    ) -> Result<Vec<u32>, GpuError> {
        let _gpu_label = crate::gpu_times::label_named("chunk_dirty_hash_gpu");
        chunk_dirty_hash_with(self, src, prev_hashes)
    }

    /// Dispatch `scatter_upload.slang` to scatter `(dword_offset, value)` writes
    /// into a 64-bit BDA destination buffer.
    pub fn scatter_upload_gpu(
        &self,
        dst_addr: u64,
        entries: &[(u32, u32)],
    ) -> Result<(), GpuError> {
        scatter_upload_with(self, dst_addr, entries)
    }

    /// Dispatch `rect_expand.slang` to expand N 3-vertex RectList primitives into
    /// 6-vertex triangle-list pairs on GPU.
    pub fn rect_expand_gpu(&self, src_verts: &[[f32; 4]]) -> Result<Vec<[f32; 4]>, GpuError> {
        rect_expand_with(self, src_verts)
    }

    /// Dispatch `ambient_clamp.slang` in-place on an RGBA32F BDA surface.
    pub fn ambient_clamp_gpu(
        &self,
        surface_addr: u64,
        width: u32,
        height: u32,
        ambient_floor: f32,
        max_luminance: f32,
        scrub_nans: bool,
    ) -> Result<(), GpuError> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let pc = ambient_clamp_push(
            surface_addr,
            width,
            height,
            ambient_floor,
            max_luminance,
            scrub_nans,
        );
        static CACHED: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
        let (hash, words) = cached_spirv(&CACHED, strata_runtime_shaders::AMBIENT_CLAMP_SPV);
        self.dispatch_internal_spirv_hashed(
            hash,
            words,
            &pc,
            [width.div_ceil(8), height.div_ceil(8), 1],
        )
    }

    /// Dispatch `ambient_fallback.slang` (No-API BDA-only non-RT ambient GI & air fallback).
    pub fn ambient_fallback_dispatch(
        &self,
        params: AmbientFallbackParams,
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        if groups.contains(&0) {
            return Ok(());
        }
        static CACHED: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
        let (hash, words) = CACHED.get_or_init(|| {
            let w = own_words(
                "ambient_fallback",
                strata_runtime_shaders::AMBIENT_FALLBACK_SPV,
            );
            (crate::runner::spirv_hash(&w), w)
        });
        let pc = ambient_fallback_push(params);
        // Nothing reads its results before the batch goes, as with the image
        // copies around it: sent alone it waited for all GPU work, at every
        // hooked dispatch (run G251).
        self.deferrable(|| self.dispatch_internal_spirv_hashed(*hash, words, &pc, groups))
    }

    /// Dispatch a pass of `light_field.slang` (its FIELD_PASS), recorded like
    /// the ambient passes.
    pub(crate) fn light_field_dispatch(
        &self,
        pass: usize,
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        const PASSES: usize = strata_runtime_shaders::LIGHT_FIELD_SPV.len();
        static CACHED: [std::sync::OnceLock<(u64, Vec<u32>)>; PASSES] =
            [const { std::sync::OnceLock::new() }; PASSES];
        let (hash, words) = CACHED[pass].get_or_init(|| {
            let w = spirv_words(strata_runtime_shaders::LIGHT_FIELD_SPV[pass]);
            (crate::runner::spirv_hash(&w), w)
        });
        self.deferrable(|| self.dispatch_internal_spirv_hashed(*hash, words, push, groups))
    }

    /// Dispatch a pass of `light_trace.slang` (its LIGHT_PASS), recorded like
    /// the ambient passes.
    pub fn light_trace_dispatch(
        &self,
        pass: usize,
        params: AmbientFallbackParams,
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        const PASSES: usize = strata_runtime_shaders::LIGHT_TRACE_SPV.len();
        static CACHED: [std::sync::OnceLock<(u64, Vec<u32>)>; PASSES] =
            [const { std::sync::OnceLock::new() }; PASSES];
        let (hash, words) = CACHED[pass].get_or_init(|| {
            let w = own_words(
                &format!("light_{pass}"),
                strata_runtime_shaders::LIGHT_TRACE_SPV[pass],
            );
            (crate::runner::spirv_hash(&w), w)
        });
        let pc = ambient_fallback_push(params);
        self.deferrable(|| self.dispatch_internal_spirv_hashed(*hash, words, &pc, groups))
    }

    /// Dispatch a pass of `cortao.slang` (its CORTAO_PASS), recorded like the
    /// ambient passes.
    pub(crate) fn cortao_dispatch(
        &self,
        pass: usize,
        params: AmbientFallbackParams,
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        const PASSES: usize = strata_runtime_shaders::CORTAO_SPV.len();
        static CACHED: [std::sync::OnceLock<(u64, Vec<u32>)>; PASSES] =
            [const { std::sync::OnceLock::new() }; PASSES];
        let (hash, words) = CACHED[pass].get_or_init(|| {
            let w = own_words(
                &format!("cortao_{pass}"),
                strata_runtime_shaders::CORTAO_SPV[pass],
            );
            (crate::runner::spirv_hash(&w), w)
        });
        let pc = ambient_fallback_push(params);
        self.deferrable(|| self.dispatch_internal_spirv_hashed(*hash, words, &pc, groups))
    }

    /// Dispatch `reflection_limit.slang`, recorded like the ambient passes.
    pub fn reflection_limit_dispatch(
        &self,
        params: ReflectionLimitParams,
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        static CACHED: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
        let (hash, words) = CACHED.get_or_init(|| {
            let w = spirv_words(strata_runtime_shaders::REFLECTION_LIMIT_SPV);
            (crate::runner::spirv_hash(&w), w)
        });
        let pc = reflection_limit_push(params);
        self.deferrable(|| self.dispatch_internal_spirv_hashed(*hash, words, &pc, groups))
    }

    /// Dispatch `overlay_hud.slang` to composite the performance HUD onto an RGBA8 BDA framebuffer.
    #[allow(clippy::too_many_arguments)]
    pub fn overlay_hud_gpu(
        &self,
        fb_addr: u64,
        frametimes_ms: &[f32],
        fb_width: u32,
        fb_height: u32,
        box_rect: [u32; 4],
        vram_ratio: f32,
        ram_ratio: f32,
        backdrop_alpha: f32,
    ) -> Result<(), GpuError> {
        overlay_hud_with(
            self,
            fb_addr,
            frametimes_ms,
            fb_width,
            fb_height,
            box_rect,
            vram_ratio,
            ram_ratio,
            backdrop_alpha,
        )
    }

    /// Dispatch `bcpack_decode.slang` to unpack parallel BC1-BC7 blocks on GPU from
    /// decoded endpoint and index streams.
    ///
    /// Not wired into DirectStorage on purpose: the shader only interleaves
    /// already-split endpoint and index words, and neither CPU decoder has
    /// that stage. `bcpack-rs` (BC1/3/4/5/7) emits finished blocks from its
    /// rANS lanes, and the table-driven path (BC2/BC6H) rebuilds each block
    /// from back-references to earlier ones, a serial dependency this shader
    /// does not model. Using it would add a split, two uploads, a dispatch
    /// and a readback into title memory to save no decode work.
    pub fn bcpack_decode_gpu(
        &self,
        endpoints: &[u8],
        indices: &[u8],
        block_count: u32,
        block_bytes: u32,
        format_id: u32,
    ) -> Result<Vec<u8>, GpuError> {
        bcpack_decode_with(
            self,
            endpoints,
            indices,
            block_count,
            block_bytes,
            format_id,
        )
    }
}

/// Scene-aware 1st-order SH ambient GI estimator with time-based EMA settling,
/// scene-cut reset, room vs outdoor classification, and hue-preserving `SHADOW_LIFT`.
#[derive(Debug, Clone, Copy)]
pub struct ShAmbientEstimator {
    pub sh_l0: [f32; 3],
    pub sh_l1: [[f32; 3]; 3],
    pub slow_mean_luma: f32,
    pub indoor_threshold: f32,
}

impl Default for ShAmbientEstimator {
    fn default() -> Self {
        Self {
            sh_l0: [0.05; 3],
            sh_l1: [[0.0; 3]; 3],
            slow_mean_luma: 0.05,
            indoor_threshold: 0.18,
        }
    }
}

impl ShAmbientEstimator {
    pub fn update(&mut self, mean_radiance: [f32; 3], dt_secs: f32, scene_cut: bool) {
        let alpha = if scene_cut {
            1.0
        } else {
            (1.0 - (-dt_secs.max(0.0) * 3.0).exp()).clamp(0.01, 1.0)
        };
        for c in 0..3 {
            let v = if mean_radiance[c].is_finite() {
                mean_radiance[c].max(0.0)
            } else {
                0.0
            };
            self.sh_l0[c] += alpha * (v - self.sh_l0[c]);
        }
        let luma = 0.2126 * self.sh_l0[0] + 0.7152 * self.sh_l0[1] + 0.0722 * self.sh_l0[2];
        self.slow_mean_luma += alpha * (luma - self.slow_mean_luma);
    }

    /// Returns the coarse-to-fine SH ambient GI dispatch grid extents (`64x36 -> 160x90`).
    pub const fn dispatch_grid_extents() -> ([u32; 2], [u32; 2]) {
        ([64, 36], [160, 90])
    }

    /// Evaluates mirror ambient stand-in radiance using current SH L0 ambient.
    pub fn mirror_ambient_radiance(&self, base_rgb: [f32; 3]) -> [f32; 3] {
        [
            base_rgb[0].max(self.sh_l0[0] * 0.5),
            base_rgb[1].max(self.sh_l0[1] * 0.5),
            base_rgb[2].max(self.sh_l0[2] * 0.5),
        ]
    }

    /// Updates both L0 mean radiance and 1st-order directional SH (`sh_l1`)
    /// bands with time-based EMA settling and instant reset on scene cuts.
    pub fn update_directional(
        &mut self,
        mean_radiance: [f32; 3],
        grad_xyz: [[f32; 3]; 3],
        dt_secs: f32,
        scene_cut: bool,
    ) {
        self.update(mean_radiance, dt_secs, scene_cut);
        let alpha = if scene_cut {
            1.0
        } else {
            (1.0 - (-dt_secs.max(0.0) * 3.0).exp()).clamp(0.01, 1.0)
        };
        for axis in 0..3 {
            for c in 0..3 {
                let g = if grad_xyz[axis][c].is_finite() {
                    grad_xyz[axis][c]
                } else {
                    0.0
                };
                self.sh_l1[axis][c] += alpha * (g - self.sh_l1[axis][c]);
            }
        }
    }

    pub fn is_indoor(&self) -> bool {
        self.slow_mean_luma < self.indoor_threshold
    }

    /// Hue-preserving post-tonemap shadow lift.
    pub fn shadow_lift_hue_preserving(rgb: [f32; 3], lift: f32) -> [f32; 3] {
        let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).max(1e-5);
        let target = luma + lift.clamp(0.0, 0.27) * (1.0 - luma).max(0.0);
        let scale = target / luma;
        [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale]
    }
}

/// Filters neon green/blue and AMD magenta RTGI garbage probes back to `fallback`.
pub fn filter_rtgi_garbage_probe(rgb: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if !rgb.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return fallback;
    }
    let [r, g, b] = rgb;
    let is_neon_green_blue = (g > 4.0 && g > (r + b) * 3.0) || (b > 4.0 && b > (r + g) * 3.0);
    let is_amd_magenta = r > 4.0 && b > 4.0 && g < 0.1 * r.min(b);
    if is_neon_green_blue || is_amd_magenta {
        fallback
    } else {
        rgb
    }
}

/// Bounds RT-off reflection misses (`CS_RayMiss`/`CS_UpdateHistory`) by
/// `max_mult * slow_ambient_mean` while preserving hue.
pub fn bound_reflection_miss(rgb: [f32; 3], slow_ambient_mean: f32, max_mult: f32) -> [f32; 3] {
    let cap = (slow_ambient_mean.max(0.001) * max_mult.max(1.0)).max(0.01);
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    if luma > cap && luma.is_finite() {
        let s = cap / luma;
        [rgb[0] * s, rgb[1] * s, rgb[2] * s]
    } else {
        rgb
    }
}

/// Builds pre-dispatch Vulkan `ImageMemoryBarrier2` transitions for handing live images
/// to native Streamline / FSR / XeSS SDKs on `desc.command_buffer`.
///
/// Transitions `color`, `depth`, `motion_vectors` (and optional `exposure` / `reactive_mask`)
/// to `SHADER_READ_ONLY_OPTIMAL` and `output` to `GENERAL` for compute storage writes.
pub fn upscaler_interop_barriers(
    desc: &crate::display::VkUpscalerDispatchDesc,
) -> Vec<ash::vk::ImageMemoryBarrier2<'static>> {
    use ash::vk;
    let mut barriers = Vec::with_capacity(6);
    let mut push_ro = |img: crate::display::VkImageInteropDesc, aspect: vk::ImageAspectFlags| {
        if img.image == vk::Image::null() {
            return;
        }
        barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(img.layout)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(img.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
        );
    };

    push_ro(desc.color, vk::ImageAspectFlags::COLOR);
    push_ro(desc.depth, vk::ImageAspectFlags::DEPTH);
    push_ro(desc.motion_vectors, vk::ImageAspectFlags::COLOR);
    if let Some(exp) = desc.exposure {
        push_ro(exp, vk::ImageAspectFlags::COLOR);
    }
    if let Some(mask) = desc.reactive_mask {
        push_ro(mask, vk::ImageAspectFlags::COLOR);
    }
    if desc.output.image != vk::Image::null() {
        barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(desc.output.layout)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(desc.output.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
        );
    }
    barriers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh_ambient_and_rtgi_probe_filters_work() {
        let mut sh = ShAmbientEstimator::default();
        sh.update([0.8, 0.8, 0.8], 0.016, true);
        assert!(!sh.is_indoor());
        sh.update([0.04, 0.04, 0.04], 0.016, true);
        assert!(sh.is_indoor());

        let fb = [0.1, 0.1, 0.1];
        assert_eq!(filter_rtgi_garbage_probe([0.0, 10.0, 0.0], fb), fb);
        assert_eq!(filter_rtgi_garbage_probe([8.0, 0.0, 8.0], fb), fb);
        assert_eq!(
            filter_rtgi_garbage_probe([0.5, 0.4, 0.3], fb),
            [0.5, 0.4, 0.3]
        );

        let clamped = bound_reflection_miss([4.0, 2.0, 1.0], 0.2, 2.0);
        let luma = 0.2126 * clamped[0] + 0.7152 * clamped[1] + 0.0722 * clamped[2];
        assert!(luma <= 0.401);
    }

    #[test]
    fn push_constant_sizes_match_slang_structs() {
        assert_eq!(msaa_resolve_push(1, 2, 16, 16, 4, 0).len(), 32);
        assert_eq!(chunk_dirty_hash_push(1, 2, 3, 64).len(), 32);
        assert_eq!(scatter_upload_push(1, 2, 8, 0, 0).len(), 32);
        assert_eq!(rect_expand_push(1, 2, 4).len(), 24);
        assert_eq!(ambient_clamp_push(1, 16, 16, 0.02, 10.0, true).len(), 32);
        assert_eq!(
            overlay_hud_push(1, 2, 1920, 1080, [16, 16, 320, 120], 0.5, 0.4, 0.8, 60).len(),
            56
        );
        assert_eq!(bcpack_decode_push(1, 2, 3, 128, 16, 7).len(), 40);
    }

    /// Match each reflected member to the offset expected by the host packing.
    #[test]
    fn host_push_constants_match_reflected_slang_layouts() {
        use strata_runtime_shaders as rs;
        let upscale_len = upscale_push(1, 2, [1, 1], [2, 2], 0.3).len();
        let upscale_offsets = &[0, 8, 16, 20, 24, 28, 32, 36];
        let cases: [(&str, &[u8], usize, &[u32]); 11] = [
            (
                "msaa_resolve",
                rs::MSAA_RESOLVE_SPV,
                msaa_resolve_push(1, 2, 3, 4, 4, 0).len(),
                &[0, 8, 16, 20, 24, 28],
            ),
            (
                "chunk_dirty_hash",
                rs::CHUNK_DIRTY_HASH_SPV,
                chunk_dirty_hash_push(1, 2, 3, 4).len(),
                &[0, 8, 16, 24],
            ),
            (
                "scatter_upload",
                rs::SCATTER_UPLOAD_SPV,
                scatter_upload_push(1, 2, 3, 0, 0).len(),
                &[0, 8, 16, 20, 24, 28],
            ),
            (
                "rect_expand",
                rs::RECT_EXPAND_SPV,
                rect_expand_push(1, 2, 3).len(),
                &[0, 8, 16, 20],
            ),
            (
                "ambient_clamp",
                rs::AMBIENT_CLAMP_SPV,
                ambient_clamp_push(1, 2, 3, 0.1, 1.0, true).len(),
                &[0, 8, 12, 16, 20, 24, 28],
            ),
            (
                "ambient_fallback",
                rs::AMBIENT_FALLBACK_SPV,
                ambient_fallback_push(AmbientFallbackParams {
                    src_addr: 1,
                    depth_addr: 2,
                    cells_addr: 3,
                    points_addr: 4,
                    width: 64,
                    height: 36,
                    depth_slices: 1,
                    mode: 0,
                    level: 1.0,
                    floor_level: 0.04,
                    most_mult: 4.0,
                    flags: 2 | 4,
                    follow: 0.1,
                    jump_factor: 3.0,
                    crease_strength: 0.45,
                    crease_radius: 0.6,
                    near_plane: 0.1,
                    tan_y: 0.45,
                    air_multiple: 4.0,
                    dt: 0.016,
                    carry: 1.0,
                    pre: 1.0,
                    albedo_addr: 5,
                    store_addr: 6,
                    marks_addr: 7,
                })
                .len(),
                &[
                    0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92,
                    96, 100, 104, 112, 120,
                ],
            ),
            (
                "overlay_hud",
                rs::OVERLAY_HUD_SPV,
                overlay_hud_push(1, 2, 3, 4, [0; 4], 0.1, 0.2, 0.3, 4).len(),
                &[0, 8, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52],
            ),
            (
                "bcpack_decode",
                rs::BCPACK_DECODE_SPV,
                bcpack_decode_push(1, 2, 3, 4, 16, 7).len(),
                &[0, 8, 16, 24, 28, 32, 36],
            ),
            (
                "cas_9tap",
                rs::CAS_9TAP_SPV,
                cas_9tap_push(1, 2, 3, 4, 0.5, 0.1).len(),
                &[0, 8, 16, 20, 24, 28],
            ),
            (
                "upscale_easu",
                rs::UPSCALE_EASU_SPV,
                upscale_len,
                upscale_offsets,
            ),
            (
                "upscale_rcas",
                rs::UPSCALE_RCAS_SPV,
                upscale_len,
                upscale_offsets,
            ),
        ];
        for (name, spv, host_len, host_offsets) in cases {
            let (size, offsets) = rs::reflect_push_constant_layout(spv)
                .unwrap_or_else(|| panic!("{name}: no push-constant block"));
            // Host blocks may carry trailing padding the shader never reads.
            assert!(
                host_len >= size as usize,
                "{name}: host {host_len} < shader {size}"
            );
            assert!(
                host_len <= size.next_multiple_of(8) as usize,
                "{name}: host {host_len} vs shader {size}"
            );
            assert_eq!(
                offsets, host_offsets,
                "{name}: push-constant member offsets"
            );
        }
        let (detile_size, detile_offsets) =
            rs::reflect_push_constant_layout(rs::DETILE_SPV).unwrap();
        assert_eq!(detile_offsets, [0, 8, 16, 20, 24, 28]);
        let job = crate::gpu_decode::GpuDetileJob {
            width: 8,
            height: 8,
            depth_or_slices: 1,
            bytes_per_element: 4,
            swizzle_mode: crate::gpu_decode::Gfx10SwizzleMode::Sw64KbS,
            src_offset: 0,
            dst_offset: 0,
            tile_to_linear: true,
        };
        assert_eq!(
            job.to_push_constants(0, 0).unwrap().len(),
            detile_size as usize
        );
    }

    #[test]
    fn msaa_resolve_validation_and_cpu_reference() {
        // Unsupported mode and sample count rejected.
        assert!(validate_msaa_resolve_inputs(64, 2, 2, 4, 4).is_err());
        assert!(validate_msaa_resolve_inputs(64, 2, 2, 0, 0).is_err());
        assert!(validate_msaa_resolve_inputs(64, 2, 2, 3, 0).is_err());
        // Short buffer rejected.
        assert!(validate_msaa_resolve_inputs(15, 1, 1, 4, 0).is_err());
        // u32 pixel*sample overflow rejected.
        assert!(validate_msaa_resolve_inputs(usize::MAX, 65_536, 65_536, 2, 0).is_err());
        // Workgroup count is rounded up and bounded independently per axis.
        let max_extent = MAX_DISPATCH_GROUPS_PER_DIM * 8;
        assert!(validate_msaa_resolve_inputs(usize::MAX, max_extent, 1, 1, 0).is_ok());
        assert!(validate_msaa_resolve_inputs(usize::MAX, max_extent + 1, 1, 1, 0).is_err());
        assert!(validate_msaa_resolve_inputs(usize::MAX, 1, max_extent + 1, 1, 0).is_err());
        // Zero extent returns empty cleanly.
        assert_eq!(validate_msaa_resolve_inputs(0, 0, 4, 4, 0).unwrap(), (0, 0));

        // Mode 0: RGBA8 average (2 samples).
        let src_rgba8 = [10u8, 20, 30, 40, 30, 40, 50, 60];
        let out0 = msaa_resolve_cpu_reference(&src_rgba8, 1, 1, 2, 0).unwrap();
        assert_eq!(out0, vec![20, 30, 40, 50]);

        // Mode 2 (depth min) & Mode 3 (depth max): R32F (2 samples).
        let mut src_depth = Vec::new();
        src_depth.extend_from_slice(&0.25f32.to_le_bytes());
        src_depth.extend_from_slice(&0.75f32.to_le_bytes());
        let out_min = msaa_resolve_cpu_reference(&src_depth, 1, 1, 2, 2).unwrap();
        let out_max = msaa_resolve_cpu_reference(&src_depth, 1, 1, 2, 3).unwrap();
        assert_eq!(f32::from_le_bytes(out_min.try_into().unwrap()), 0.25);
        assert_eq!(f32::from_le_bytes(out_max.try_into().unwrap()), 0.75);
    }

    #[test]
    fn msaa_resolve_gpu_matches_cpu_on_non_aligned_extent() {
        // Explicit opt-in ensures an unavailable GPU is distinguishable from a
        // successful comparison in environments that run hardware validation.
        if crate::envx::var_os("STRATA_RUN_GPU_TESTS").is_none() {
            eprintln!("SKIPPED: GPU parity requires STRATA_RUN_GPU_TESTS");
            return;
        }
        let runner = ComputeRunner::new().expect("GPU parity requested but Vulkan unavailable");
        let (width, height, samples) = (13u32, 9u32, 4u32);
        for mode in 0..=3 {
            let mut src = Vec::new();
            for pixel in 0..width * height {
                for sample in 0..samples {
                    if mode == 0 {
                        src.extend_from_slice(&[
                            (pixel % 251) as u8,
                            (sample * 19) as u8,
                            ((pixel + sample) % 251) as u8,
                            255,
                        ]);
                    } else {
                        let channels = if mode == 1 { 4 } else { 1 };
                        for channel in 0..channels {
                            // Exactly representable values avoid device-specific rounding.
                            let value = (pixel % 32 + sample + channel) as f32 * 0.25;
                            src.extend_from_slice(&value.to_le_bytes());
                        }
                    }
                }
            }
            let expected = msaa_resolve_cpu_reference(&src, width, height, samples, mode).unwrap();
            let actual = runner
                .msaa_resolve_gpu(&src, width, height, samples, mode)
                .expect("MSAA GPU resolve failed");
            assert_eq!(actual, expected, "resolve mode {mode}");
        }
    }

    #[test]
    fn bcpack_decode_validation_and_cpu_reference() {
        // Invalid format_id and mismatched block_bytes rejected.
        assert!(validate_bcpack_decode_inputs(8, 8, 1, 8, 0).is_err());
        assert!(validate_bcpack_decode_inputs(8, 8, 1, 16, 1).is_err());
        assert!(validate_bcpack_decode_inputs(8, 8, 1, 8, 7).is_err());
        // Nonempty truncated streams rejected.
        assert!(validate_bcpack_decode_inputs(4, 3, 1, 8, 1).is_err());
        assert!(validate_bcpack_decode_inputs(8, 7, 1, 16, 7).is_err());
        let max_blocks = MAX_DISPATCH_GROUPS_PER_DIM * 64;
        assert!(validate_bcpack_decode_inputs(usize::MAX, usize::MAX, max_blocks, 16, 7).is_ok());
        assert!(
            validate_bcpack_decode_inputs(usize::MAX, usize::MAX, max_blocks + 1, 16, 7).is_err()
        );
        // Zero blocks succeeds with empty output.
        assert_eq!(
            validate_bcpack_decode_inputs(0, 0, 0, 16, 7).unwrap(),
            (0, 0)
        );

        // 8-byte BC1 interleaving (2 blocks).
        let ep8 = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let ix8 = [11u8, 12, 13, 14, 15, 16, 17, 18];
        let out8 = bcpack_decode_cpu_reference(&ep8, &ix8, 2, 8, 1).unwrap();
        assert_eq!(
            out8,
            vec![1, 2, 3, 4, 11, 12, 13, 14, 5, 6, 7, 8, 15, 16, 17, 18]
        );

        // 16-byte BC7 interleaving (1 block).
        let ep16 = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let ix16 = [9u8, 10, 11, 12, 13, 14, 15, 16];
        let out16 = bcpack_decode_cpu_reference(&ep16, &ix16, 1, 16, 7).unwrap();
        assert_eq!(out16, (1u8..=16u8).collect::<Vec<_>>());
    }

    #[test]
    fn bcpack_decode_gpu_matches_cpu_for_all_formats_and_partial_workgroups() {
        if crate::envx::var_os("STRATA_RUN_GPU_TESTS").is_none() {
            eprintln!("SKIPPED: GPU parity requires STRATA_RUN_GPU_TESTS");
            return;
        }
        let runner = ComputeRunner::new().expect("GPU parity requested but Vulkan unavailable");
        for format in 1..=7 {
            let block_bytes = if matches!(format, 1 | 4) { 8 } else { 16 };
            // Exercises both a full workgroup and trailing inactive lanes.
            for count in [1, 63, 64, 65, 129] {
                let len = count as usize * block_bytes as usize / 2;
                let endpoints: Vec<u8> =
                    (0..len).map(|i| (i.wrapping_mul(17) & 255) as u8).collect();
                let indices: Vec<u8> = (0..len)
                    .map(|i| (i.wrapping_mul(31).wrapping_add(7) & 255) as u8)
                    .collect();
                let expected =
                    bcpack_decode_cpu_reference(&endpoints, &indices, count, block_bytes, format)
                        .unwrap();
                let actual = runner
                    .bcpack_decode_gpu(&endpoints, &indices, count, block_bytes, format)
                    .expect("BCPack GPU unpack failed");
                assert_eq!(actual, expected, "format {format}, block count {count}");
            }
        }
    }

    /// A backend whose `n`th allocation or whose dispatch fails, recording
    /// every allocation so leaks and use-after-free are detectable.
    #[derive(Default)]
    struct FaultyBackend {
        fail_alloc_at: Option<usize>,
        fail_dispatch: bool,
        allocs: std::cell::Cell<usize>,
        live: std::cell::RefCell<std::collections::BTreeSet<u64>>,
        dispatches: std::cell::Cell<usize>,
        freed_during_dispatch: std::cell::Cell<bool>,
    }

    impl PassBackend for FaultyBackend {
        type Buf = (u64, Vec<u8>);

        fn alloc(&self, size: u64) -> Result<Self::Buf, GpuError> {
            let n = self.allocs.get();
            if self.fail_alloc_at == Some(n) {
                return Err(GpuError::Unsupported("injected allocation failure"));
            }
            self.allocs.set(n + 1);
            let bda = 0x1000 * (n as u64 + 1);
            self.live.borrow_mut().insert(bda);
            Ok((bda, vec![0; size as usize]))
        }

        fn free(&self, buf: Self::Buf) {
            assert!(self.live.borrow_mut().remove(&buf.0), "double free");
        }

        fn bda(buf: &Self::Buf) -> u64 {
            buf.0
        }

        fn size(buf: &Self::Buf) -> u64 {
            buf.1.len() as u64
        }

        fn write(buf: &mut Self::Buf, data: &[u8]) {
            buf.1[..data.len()].copy_from_slice(data);
        }

        fn read(buf: &Self::Buf, out: &mut [u8]) {
            out.copy_from_slice(&buf.1[..out.len()]);
        }

        fn dispatch(&self, _: &[u32], push: &[u8], _: [u32; 3]) -> Result<(), GpuError> {
            self.dispatches.set(self.dispatches.get() + 1);
            // Every BDA in the push block must still be live during dispatch.
            let live = self.live.borrow();
            for word in push.chunks_exact(8).take(3) {
                let addr = u64::from_le_bytes(word.try_into().unwrap());
                if addr != 0 && addr % 0x1000 == 0 && addr < 0x100_000 && !live.contains(&addr) {
                    self.freed_during_dispatch.set(true);
                }
            }
            if self.fail_dispatch {
                Err(GpuError::Unsupported("injected dispatch failure"))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn bcpack_rejects_truncated_streams_before_allocating_or_dispatching() {
        for format in 1..=7 {
            let block_bytes = if matches!(format, 1 | 4) { 8 } else { 16 };
            let required = 2 * block_bytes as usize / 2;
            let full = vec![0; required];
            let short = vec![0; required - 1];
            for (endpoints, indices) in [(&short, &full), (&full, &short)] {
                let backend = FaultyBackend::default();
                assert!(
                    bcpack_decode_with(&backend, endpoints, indices, 2, block_bytes, format)
                        .is_err()
                );
                assert_eq!(backend.allocs.get(), 0, "format {format}");
                assert_eq!(backend.dispatches.get(), 0, "format {format}");
            }
        }
    }

    /// Runs every multi-buffer pass with each allocation failing in turn and
    /// with a failing dispatch: all buffers must be released, none early.
    #[test]
    fn pass_buffers_are_released_on_every_failure_path() {
        type Pass = fn(&FaultyBackend) -> Result<(), GpuError>;
        let passes: [(&str, usize, Pass); 7] = [
            ("msaa", 2, |b| {
                msaa_resolve_with(b, &[0; 64], 2, 2, 4, 0).map(drop)
            }),
            ("cas", 2, |b| {
                cas_9tap_with(b, &[0; 16], 2, 2, 0.5, 0.1).map(drop)
            }),
            ("chunk_hash", 3, |b| {
                let mut prev = [7u32; 2];
                let result = chunk_dirty_hash_with(b, &[1; 128], &mut prev).map(drop);
                if result.is_err() {
                    assert_eq!(prev, [7; 2], "hashes changed on failure");
                }
                result
            }),
            ("scatter", 1, |b| {
                scatter_upload_with(b, 0xdead_0000, &[(0, 1), (4, 2)])
            }),
            ("rect", 2, |b| rect_expand_with(b, &[[0.0; 4]; 3]).map(drop)),
            ("hud", 1, |b| {
                overlay_hud_with(b, 0xdead_0000, &[16.0], 64, 64, [0, 0, 8, 8], 0.5, 0.5, 0.5)
            }),
            ("bcpack", 3, |b| {
                bcpack_decode_with(b, &[0; 8], &[0; 8], 1, 16, 7).map(drop)
            }),
        ];
        for (name, buffers, pass) in passes {
            let ok = FaultyBackend::default();
            pass(&ok).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(ok.allocs.get(), buffers, "{name}");
            assert!(ok.live.borrow().is_empty(), "{name} leaked on success");
            assert!(!ok.freed_during_dispatch.get(), "{name}");
            for fail_at in 0..buffers {
                let b = FaultyBackend {
                    fail_alloc_at: Some(fail_at),
                    ..Default::default()
                };
                assert!(
                    pass(&b).is_err(),
                    "{name} ignored allocation failure {fail_at}"
                );
                assert_eq!(
                    b.dispatches.get(),
                    0,
                    "{name} dispatched after failed allocation"
                );
                assert!(
                    b.live.borrow().is_empty(),
                    "{name} leaked after allocation {fail_at} failed"
                );
            }
            let b = FaultyBackend {
                fail_dispatch: true,
                ..Default::default()
            };
            assert!(pass(&b).is_err(), "{name} ignored dispatch failure");
            assert!(
                b.live.borrow().is_empty(),
                "{name} leaked after dispatch failure"
            );
            assert!(
                !b.freed_during_dispatch.get(),
                "{name} freed a buffer before dispatch"
            );
        }
        // Mismatched CAS input is rejected before any allocation.
        let b = FaultyBackend::default();
        assert!(cas_9tap_with(&b, &[0; 15], 2, 2, 0.5, 0.1).is_err());
        assert_eq!(b.allocs.get(), 0);
    }

    fn region_src(width: u32, height: u32, samples: u32) -> Vec<u8> {
        (0..width * height * samples)
            .flat_map(|i| [(i % 251) as u8, (i * 7 % 253) as u8, (i * 3) as u8, 255])
            .collect()
    }

    #[test]
    fn msaa_region_resolve_validation_and_cpu_reference() {
        let samples = 4;
        let src = region_src(9, 7, samples);
        let region = MsaaResolveRegion {
            src_extent: [9, 7],
            src_rect: [2, 1, 5, 4],
            dst_extent: [8, 6],
            dst_origin: [3, 2],
        };
        let mut dst = vec![0xEE; 8 * 6 * 4];
        msaa_resolve_region_cpu_reference(&src, &mut dst, &region, samples, 0).unwrap();
        let full = msaa_resolve_cpu_reference(&src, 9, 7, samples, 0).unwrap();
        for y in 0..6usize {
            for x in 0..8usize {
                let got = &dst[(y * 8 + x) * 4..][..4];
                let (sx, sy) = (x as i64 - 3 + 2, y as i64 - 2 + 1);
                if (3..8).contains(&x) && (2..6).contains(&y) {
                    let want = &full[(sy as usize * 9 + sx as usize) * 4..][..4];
                    assert_eq!(got, want, "pixel {x},{y}");
                } else {
                    assert_eq!(got, &[0xEE; 4], "pixel {x},{y} outside the rectangle");
                }
            }
        }
        let bad = |r: MsaaResolveRegion| {
            validate_msaa_resolve_region(src.len(), dst.len(), &r, samples, 0).is_err()
        };
        assert!(bad(MsaaResolveRegion {
            src_rect: [5, 1, 5, 4],
            ..region
        }));
        assert!(bad(MsaaResolveRegion {
            src_rect: [u32::MAX, 0, 2, 1],
            ..region
        }));
        assert!(bad(MsaaResolveRegion {
            dst_origin: [4, 2],
            ..region
        }));
        assert!(bad(MsaaResolveRegion {
            dst_origin: [0, u32::MAX],
            ..region
        }));
        assert!(bad(MsaaResolveRegion {
            dst_extent: [9, 6],
            ..region
        }));
        assert!(
            validate_msaa_resolve_region(src.len() - 1, dst.len(), &region, samples, 0).is_err()
        );
        // An empty rectangle is a no-op.
        let before = dst.clone();
        for (src_rect, dst_origin) in [([9, 0, 0, 4], [8, 2]), ([0, 7, 2, 0], [1, 6])] {
            let empty = MsaaResolveRegion {
                src_rect,
                dst_origin,
                ..region
            };
            msaa_resolve_region_cpu_reference(&src, &mut dst, &empty, samples, 0).unwrap();
        }
        assert_eq!(dst, before);
    }

    #[test]
    fn msaa_region_resolve_gpu_matches_cpu() {
        let runner = match ComputeRunner::new() {
            Ok(runner) => runner,
            Err(error) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping MSAA region GPU parity: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        let samples = 8;
        let src = region_src(21, 17, samples);
        let region = MsaaResolveRegion {
            src_extent: [21, 17],
            src_rect: [3, 5, 13, 9],
            dst_extent: [16, 12],
            dst_origin: [1, 2],
        };
        let mut expected = vec![0x5A; 16 * 12 * 4];
        let mut actual = expected.clone();
        msaa_resolve_region_cpu_reference(&src, &mut expected, &region, samples, 0).unwrap();
        runner
            .msaa_resolve_region_gpu(&src, &mut actual, &region, samples, 0)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn upscaler_interop_descriptors_validate_and_emit_barriers() {
        use crate::display::{UpscalerBackend, VkImageInteropDesc, VkUpscalerDispatchDesc};
        use ash::vk::{self, Handle};

        let mk = |raw: u64, fmt: vk::Format, w: u32, h: u32| VkImageInteropDesc {
            image: vk::Image::from_raw(raw),
            view: vk::ImageView::from_raw(raw + 100),
            format: fmt,
            layout: vk::ImageLayout::GENERAL,
            width: w,
            height: h,
        };
        let mut desc = VkUpscalerDispatchDesc {
            backend: UpscalerBackend::Streamline,
            command_buffer: vk::CommandBuffer::from_raw(1),
            color: mk(1, vk::Format::R16G16B16A16_SFLOAT, 1280, 720),
            depth: mk(2, vk::Format::D32_SFLOAT, 1280, 720),
            motion_vectors: mk(3, vk::Format::R16G16_SFLOAT, 1280, 720),
            output: mk(4, vk::Format::R16G16B16A16_SFLOAT, 2560, 1440),
            exposure: None,
            reactive_mask: Some(mk(5, vk::Format::R8_UNORM, 1280, 720)),
            jitter_offset: [0.25, -0.25],
            motion_vector_scale: [-1280.0, -720.0],
            sharpness: 0.5,
            reset_history: false,
            frame_time_ms: 16.6,
        };
        assert!(desc.validate().is_ok());

        let barriers = upscaler_interop_barriers(&desc);
        assert_eq!(barriers.len(), 5);
        assert_eq!(
            barriers[0].new_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(barriers[4].new_layout, vk::ImageLayout::GENERAL);

        desc.command_buffer = vk::CommandBuffer::null();
        assert!(desc.validate().is_err());
    }
}

// ============================================================================
// Selective Expensive-Pass Omission (Item 11: STRATA_LEAVE_OUT / STRATA_LEAVE_OUT)
// & Ambient RT Pass Wiring (Item 31)
// ============================================================================

/// Selective expensive-pass omission filter (`STRATA_LEAVE_OUT`).
///
/// Comma-separated pass names or hex shader hashes (e.g. `heat_haze,decal_defrag,0xdeadbeef`)
/// that are omitted from GPU submission (~5.6 ms/frame GPU savings on heavy passes).
#[derive(Debug, Clone, Default)]
pub struct LeaveOutFilter {
    omitted_names: Vec<String>,
    omitted_hashes: Vec<u64>,
    pub omitted_count: u64,
}

impl LeaveOutFilter {
    pub fn from_spec(spec: Option<&str>) -> Self {
        let mut omitted_names = Vec::new();
        let mut omitted_hashes = Vec::new();
        if let Some(raw) = spec {
            for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some(hex) = token
                    .strip_prefix("0x")
                    .or_else(|| token.strip_prefix("0X"))
                    && let Ok(h) = u64::from_str_radix(hex, 16)
                {
                    omitted_hashes.push(h);
                } else {
                    omitted_names.push(token.to_ascii_lowercase());
                }
            }
        }
        Self {
            omitted_names,
            omitted_hashes,
            omitted_count: 0,
        }
    }

    pub fn from_env() -> Self {
        let spec = crate::envx::var("STRATA_LEAVE_OUT").ok();
        Self::from_spec(spec.as_deref())
    }

    /// Returns `true` if a pass with `pass_name` or `shader_hash` should be omitted.
    pub fn should_omit(&mut self, pass_name: &str, shader_hash: u64) -> bool {
        let hit = self.omitted_hashes.contains(&shader_hash)
            || (!self.omitted_names.is_empty() && {
                let lower = pass_name.to_ascii_lowercase();
                self.omitted_names
                    .iter()
                    .any(|n| lower.contains(n.as_str()))
            });
        if hit {
            self.omitted_count += 1;
        }
        hit
    }
}

/// Plans frame ambient GI / reflection passes through `ambient_rt` and filters
/// them against `LeaveOutFilter`.
pub fn plan_frame_ambient_passes(
    mode: crate::ambient_rt::AmbientMode,
    width: u32,
    height: u32,
    sky_fraction: f32,
    active_light_count: u32,
    leave_out: &mut LeaveOutFilter,
) -> Vec<crate::ambient_rt::LdsAmbientDispatch> {
    crate::ambient_rt::plan_lds_ambient_passes(
        mode,
        width,
        height,
        sky_fraction,
        active_light_count,
    )
    .into_iter()
    .filter(|d| {
        let name = match d.kind {
            crate::ambient_rt::LdsAmbientPassKind::SkyShare => "sky_share",
            crate::ambient_rt::LdsAmbientPassKind::TallyRaw => "tally_raw",
            crate::ambient_rt::LdsAmbientPassKind::BoundRaymiss => "bound_raymiss",
            crate::ambient_rt::LdsAmbientPassKind::GatherLights => "gather_lights",
        };
        !leave_out.should_omit(name, 0)
    })
    .collect()
}

#[cfg(test)]
mod leave_out_and_ambient_tests {
    use super::*;

    #[test]
    fn leave_out_filter_matches_names_and_hex_hashes() {
        let mut f = LeaveOutFilter::from_spec(Some("heat_haze, decal_defrag, 0xCAFEBABE"));
        assert!(f.should_omit("CS_Heat_Haze_InScatter", 0x1111));
        assert!(f.should_omit("OtherPass", 0xCAFEBABE));
        assert!(!f.should_omit("CS_Lighting", 0x2222));
        assert_eq!(f.omitted_count, 2);
    }

    #[test]
    fn plan_frame_ambient_passes_wires_ambient_rt_and_leave_out() {
        let mut f = LeaveOutFilter::from_spec(Some("gather_lights"));
        let passes = plan_frame_ambient_passes(
            crate::ambient_rt::AmbientMode::Estimate { share: 1.0 },
            1920,
            1080,
            0.3,
            8,
            &mut f,
        );
        assert_eq!(passes.len(), 3);
        assert_eq!(f.omitted_count, 1);
    }
}
