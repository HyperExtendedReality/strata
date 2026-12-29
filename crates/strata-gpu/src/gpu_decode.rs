//! 3-stage GPU compute BCPack decoder, 16-lane CPU fallback, and RDNA2/GFX10.3
//! GPU compute texture detiler with post-burst trim staging ring.

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};
use std::sync::atomic::{AtomicU64, Ordering};

/// The three compute stages of the GPU BCPack decode pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcpackComputeStage {
    /// Stage 1: rANS entropy stream decode into intermediate symbol buffer.
    RansEntropyDecode,
    /// Stage 2: groupshared LZ77 + delta reconstruction.
    GroupsharedLzDelta,
    /// Stage 3: BC1–BC7 4×4 block assembly into destination surface.
    BcBlockAssembly,
}

/// Dispatch plan for one 3-stage GPU compute BCPack decode job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BcpackGpuDispatchPlan {
    pub block_count: u32,
    pub bc_format: u16,
    pub stage1_groups: u32,
    pub stage2_groups: u32,
    pub stage3_groups: u32,
    pub scratch_symbol_bytes: u64,
    pub scratch_lz_bytes: u64,
    pub output_bytes: u64,
}

impl BcpackGpuDispatchPlan {
    /// Build a 3-stage GPU compute dispatch plan for `block_count` 4×4 BC blocks.
    pub fn plan(block_count: u32, bc_format: u16) -> Self {
        let blocks = block_count.max(1);
        let bytes_per_block = bc_format_block_bytes(bc_format) as u64;
        Self {
            block_count: blocks,
            bc_format,
            stage1_groups: blocks.div_ceil(256),
            stage2_groups: blocks.div_ceil(64),
            stage3_groups: blocks.div_ceil(64),
            scratch_symbol_bytes: u64::from(blocks) * 16,
            scratch_lz_bytes: u64::from(blocks) * 16,
            output_bytes: u64::from(blocks) * bytes_per_block,
        }
    }

    pub const fn stages() -> [BcpackComputeStage; 3] {
        [
            BcpackComputeStage::RansEntropyDecode,
            BcpackComputeStage::GroupsharedLzDelta,
            BcpackComputeStage::BcBlockAssembly,
        ]
    }
}

/// Returns the 4×4 block byte size (8 or 16) for a DXGI BC format code.
pub const fn bc_format_block_bytes(bc_format: u16) -> u32 {
    match bc_format {
        // BC1 (70..=72), BC4 (79..=81) are 8 bytes per 4x4 block.
        70..=72 | 79..=81 => 8,
        // BC2, BC3, BC5, BC6H, BC7 are 16 bytes per 4x4 block.
        _ => 16,
    }
}

/// Push-constant payload shared across the 3 GPU BCPack compute stages (48 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BcpackStagePushConstants {
    pub src_bda: u64,
    pub scratch_symbols_bda: u64,
    pub scratch_lz_bda: u64,
    pub dst_bda: u64,
    pub block_count: u32,
    pub bc_format: u32,
    pub stage_index: u32,
    pub flags: u32,
}

impl BcpackStagePushConstants {
    pub fn to_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..8].copy_from_slice(&self.src_bda.to_le_bytes());
        out[8..16].copy_from_slice(&self.scratch_symbols_bda.to_le_bytes());
        out[16..24].copy_from_slice(&self.scratch_lz_bda.to_le_bytes());
        out[24..32].copy_from_slice(&self.dst_bda.to_le_bytes());
        out[32..36].copy_from_slice(&self.block_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.bc_format.to_le_bytes());
        out[40..44].copy_from_slice(&self.stage_index.to_le_bytes());
        out[44..48].copy_from_slice(&self.flags.to_le_bytes());
        out
    }
}

/// Wired 3-stage GPU compute BCPack decoder (`STRATA_GPU_BCPACK=1`).
#[derive(Debug)]
pub struct GpuBcpackDecoder {
    pub enabled: bool,
    pub dispatches_completed: AtomicU64,
    pub blocks_decoded: AtomicU64,
    pub cpu_fallbacks: AtomicU64,
}

impl Default for GpuBcpackDecoder {
    fn default() -> Self {
        Self::new(crate::envx::var("STRATA_GPU_BCPACK").is_ok_and(|v| v.trim() != "0"))
    }
}

impl GpuBcpackDecoder {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            dispatches_completed: AtomicU64::new(0),
            blocks_decoded: AtomicU64::new(0),
            cpu_fallbacks: AtomicU64::new(0),
        }
    }

    /// Build the 3 stage push-constant blocks and workgroup counts for a decode job.
    pub fn build_stage_dispatches(
        &self,
        plan: BcpackGpuDispatchPlan,
        src_bda: u64,
        scratch_symbols_bda: u64,
        scratch_lz_bda: u64,
        dst_bda: u64,
    ) -> [(BcpackStagePushConstants, [u32; 3]); 3] {
        let make = |stage_index: u32, groups: u32| {
            (
                BcpackStagePushConstants {
                    src_bda,
                    scratch_symbols_bda,
                    scratch_lz_bda,
                    dst_bda,
                    block_count: plan.block_count,
                    bc_format: u32::from(plan.bc_format),
                    stage_index,
                    flags: 0,
                },
                [groups, 1, 1],
            )
        };
        [
            make(0, plan.stage1_groups),
            make(1, plan.stage2_groups),
            make(2, plan.stage3_groups),
        ]
    }

    /// Execute the 3-stage GPU compute BCPack pipeline through `ComputeRunner`.
    pub fn dispatch_gpu(
        &self,
        runner: &ComputeRunner,
        stage_spirvs: [&[u32]; 3],
        plan: BcpackGpuDispatchPlan,
        src: &BdaBuffer,
        scratch_symbols: &BdaBuffer,
        scratch_lz: &BdaBuffer,
        dst: &mut BdaBuffer,
    ) -> Result<(), GpuError> {
        if !self.enabled {
            return Err(GpuError::Unsupported("STRATA_GPU_BCPACK is disabled"));
        }
        if scratch_symbols.size < plan.scratch_symbol_bytes
            || scratch_lz.size < plan.scratch_lz_bytes
            || dst.size < plan.output_bytes
        {
            return Err(GpuError::Unsupported(
                "insufficient BCPack GPU scratch or destination buffer size",
            ));
        }
        let dispatches = self.build_stage_dispatches(
            plan,
            src.bda,
            scratch_symbols.bda,
            scratch_lz.bda,
            dst.bda,
        );
        for (i, (pc, groups)) in dispatches.iter().enumerate() {
            runner.dispatch_spirv(stage_spirvs[i], &pc.to_bytes(), *groups)?;
        }
        self.dispatches_completed.fetch_add(1, Ordering::Relaxed);
        self.blocks_decoded
            .fetch_add(u64::from(plan.block_count), Ordering::Relaxed);
        Ok(())
    }

    /// Execute the 16-lane CPU fallback when GPU compute decode is disabled or unavailable.
    pub fn decode_cpu_fallback(&self, encoded_deltas: &[u8], out: &mut [u8]) {
        decode_bcpack_16lane_fallback(encoded_deltas, out);
        self.cpu_fallbacks.fetch_add(1, Ordering::Relaxed);
    }
}

/// 16-lane delta-reconstruct CPU fallback for BCPack symbol streams (AVX2-friendly layout).
pub fn decode_bcpack_16lane_fallback(encoded_deltas: &[u8], out: &mut [u8]) {
    let len = encoded_deltas.len().min(out.len());
    let mut lane_state = [0u8; 16];
    for (i, &delta) in encoded_deltas[..len].iter().enumerate() {
        let lane = i & 15;
        lane_state[lane] = lane_state[lane].wrapping_add(delta);
        out[i] = lane_state[lane];
    }
}

/// Console swizzle modes the GPU compute detiler reproduces.
///
/// Discriminants are the GFX10 `SW_MODE` values (`64KB_S_X` = 25,
/// `64KB_D_X` = 26, `64KB_R_X` = 27). The address model is Strata's CPU
/// texture model ([`crate::texture::detile`], the one `strata-hle::xg`
/// reports to titles), not AMD's full address equations; modes the CPU
/// model refuses have no variant here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gfx10SwizzleMode {
    /// `SW_MODE` 0: rows padded to 256 bytes.
    Linear = 0,
    Sw4KbS = 5,
    Sw4KbD = 6,
    Sw64KbS = 9,
    Sw64KbD = 10,
    Sw64KbSX = 25,
    Sw64KbDX = 26,
    Sw64KbRX = 27,
}

impl Gfx10SwizzleMode {
    /// The mode for a descriptor `SW_MODE`, or `None` when Strata's texture
    /// model does not cover it (the CPU path refuses those too).
    pub const fn from_sw_mode(sw_mode: u8) -> Option<Self> {
        Some(match sw_mode {
            0 => Self::Linear,
            5 => Self::Sw4KbS,
            6 => Self::Sw4KbD,
            9 => Self::Sw64KbS,
            10 => Self::Sw64KbD,
            1..=15 => Self::Sw64KbS,
            16..=31 => match sw_mode & 3 {
                2 => Self::Sw64KbDX,
                3 => Self::Sw64KbRX,
                _ => Self::Sw64KbSX,
            },
            _ => return None,
        })
    }

    /// Encode into `detile.slang`'s `DetilePush::swizzle_mode` low byte:
    /// `2` = 256-byte-pitch linear, `1` = 8×8 Morton, `25..=27` = Morton
    /// with the matching bank XOR (`0`, tight linear, is not a console mode).
    pub const fn to_shader_mode(self) -> u32 {
        match self {
            Self::Linear => SHADER_MODE_PITCHED_LINEAR,
            Self::Sw4KbS | Self::Sw4KbD | Self::Sw64KbS | Self::Sw64KbD => SHADER_MODE_MORTON,
            Self::Sw64KbSX => 25,
            Self::Sw64KbDX => 26,
            Self::Sw64KbRX => 27,
        }
    }
}

/// `detile.slang` mode: tightly packed linear rows.
pub const SHADER_MODE_TIGHT_LINEAR: u32 = 0;
/// `detile.slang` mode: 8×8 Morton micro-tiles.
pub const SHADER_MODE_MORTON: u32 = 1;
/// `detile.slang` mode: linear rows padded to 256 bytes (`SW_MODE` 0).
pub const SHADER_MODE_PITCHED_LINEAR: u32 = 2;
/// `detile.slang` flag: retile (linear -> tiled) instead of detile.
pub const SHADER_MODE_RETILE: u32 = 0x100;

/// Row pitch of a `SW_MODE` 0 surface (`width * bpp` padded to 256 bytes).
fn pitched_row_bytes(width: u32, bpp: u32) -> Option<u64> {
    u64::from(width)
        .checked_mul(u64::from(bpp))?
        .checked_next_multiple_of(256)
}

/// Byte offset of element `(x, y)` in the tiled side of a `detile.slang`
/// dispatch, mirroring the shader's `computeTiledOffset` exactly.
pub fn shader_tiled_offset(x: u32, y: u32, width: u32, bpp: u32, mode: u32) -> u64 {
    let sw = mode & 0xFF;
    let bpp64 = u64::from(bpp);
    match sw {
        SHADER_MODE_TIGHT_LINEAR => (u64::from(y) * u64::from(width) + u64::from(x)) * bpp64,
        SHADER_MODE_PITCHED_LINEAR => {
            let pitch = (u64::from(width) * bpp64).next_multiple_of(256);
            u64::from(y) * pitch + u64::from(x) * bpp64
        }
        _ => {
            let (tile_x, tile_y) = (x >> 3, y >> 3);
            let tiles_per_row = u64::from(width.div_ceil(8));
            let (mut lx, ly) = (x & 7, y & 7);
            let bank_xor = match sw {
                25 => Some(tile_y & 3),
                26 => Some((tile_y & 3) ^ ((tile_x & 3) << 1)),
                27 => Some((tile_y & 7) ^ (tile_x & 3)),
                _ => None,
            };
            if let Some(bank) = bank_xor {
                lx ^= bank & 7;
            }
            let intra = (lx & 1)
                | ((ly & 1) << 1)
                | ((lx & 2) << 1)
                | ((ly & 2) << 2)
                | ((lx & 4) << 2)
                | ((ly & 4) << 3);
            (((u64::from(tile_y) * tiles_per_row + u64::from(tile_x)) << 6) | u64::from(intra))
                * bpp64
        }
    }
}

/// Dispatch parameters for one GPU compute detile pass over a single level:
/// `depth_or_slices` equally sized slices that follow one another on both
/// sides. `width` and `height` count elements (texels, or 4×4 BCn blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuDetileJob {
    pub width: u32,
    pub height: u32,
    pub depth_or_slices: u32,
    pub bytes_per_element: u32,
    pub swizzle_mode: Gfx10SwizzleMode,
    pub src_offset: u64,
    pub dst_offset: u64,
    pub tile_to_linear: bool,
}

impl GpuDetileJob {
    /// Per-slice workgroup dimensions for `detile.slang` (`[numthreads(8, 8, 1)]`).
    pub fn slice_workgroups(&self) -> [u32; 3] {
        [
            self.width.max(1).div_ceil(8),
            self.height.max(1).div_ceil(8),
            1,
        ]
    }

    pub fn workgroups(&self) -> [u32; 3] {
        [
            self.width.max(1).div_ceil(8),
            self.height.max(1).div_ceil(8),
            self.depth_or_slices.max(1),
        ]
    }

    /// Encoded `DetilePush::swizzle_mode` word matching `detile.slang`:
    /// the low 8 bits select the swizzle family, [`SHADER_MODE_RETILE`]
    /// selects retile (`linear -> tiled`).
    pub const fn shader_swizzle_mode(&self) -> u32 {
        let base = self.swizzle_mode.to_shader_mode();
        if self.tile_to_linear {
            base
        } else {
            base | SHADER_MODE_RETILE
        }
    }

    /// Byte size of one tightly packed slice (`width * height * bytes_per_element`).
    pub fn linear_slice_bytes(&self) -> Option<u64> {
        u64::from(self.width)
            .checked_mul(u64::from(self.height))?
            .checked_mul(u64::from(self.bytes_per_element))
    }

    /// Byte size of one console-layout slice: 256-byte-pitch rows for
    /// [`Gfx10SwizzleMode::Linear`], else whole 8×8 micro-tiles.
    pub fn tiled_slice_bytes(&self) -> Option<u64> {
        if self.swizzle_mode == Gfx10SwizzleMode::Linear {
            return pitched_row_bytes(self.width, self.bytes_per_element)?
                .checked_mul(u64::from(self.height));
        }
        let tiles_x = u64::from(self.width.div_ceil(8));
        let tiles_y = u64::from(self.height.div_ceil(8));
        tiles_x
            .checked_mul(tiles_y)?
            .checked_mul(64)?
            .checked_mul(u64::from(self.bytes_per_element))
    }

    /// Required source buffer bytes across all slices (`src_offset + total_src_bytes`).
    pub fn src_required_bytes(&self) -> Option<u64> {
        let slice_bytes = if self.tile_to_linear {
            self.tiled_slice_bytes()?
        } else {
            self.linear_slice_bytes()?
        };
        let total = slice_bytes.checked_mul(u64::from(self.depth_or_slices))?;
        self.src_offset.checked_add(total)
    }

    /// Required destination buffer bytes across all slices (`dst_offset + total_dst_bytes`).
    pub fn dst_required_bytes(&self) -> Option<u64> {
        let slice_bytes = if self.tile_to_linear {
            self.linear_slice_bytes()?
        } else {
            self.tiled_slice_bytes()?
        };
        let total = slice_bytes.checked_mul(u64::from(self.depth_or_slices))?;
        self.dst_offset.checked_add(total)
    }

    pub fn byte_size(&self) -> u64 {
        u64::from(self.width.max(1))
            * u64::from(self.height.max(1))
            * u64::from(self.depth_or_slices.max(1))
            * u64::from(self.bytes_per_element.max(1))
    }

    /// Build the 32-byte `DetilePush` payload matching `crates/strata-runtime-shaders/shaders/common.slang`
    /// for slice `slice_index` (`0..depth_or_slices`). `None` on address overflow.
    pub fn to_slice_push_constants(
        &self,
        src_bda: u64,
        dst_bda: u64,
        slice_index: u32,
    ) -> Option<[u8; 32]> {
        let (src_stride, dst_stride) = if self.tile_to_linear {
            (self.tiled_slice_bytes()?, self.linear_slice_bytes()?)
        } else {
            (self.linear_slice_bytes()?, self.tiled_slice_bytes()?)
        };
        let src_slice_off = self
            .src_offset
            .checked_add(src_stride.checked_mul(u64::from(slice_index))?)?;
        let dst_slice_off = self
            .dst_offset
            .checked_add(dst_stride.checked_mul(u64::from(slice_index))?)?;
        let src_addr = src_bda.checked_add(src_slice_off)?;
        let dst_addr = dst_bda.checked_add(dst_slice_off)?;
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&src_addr.to_le_bytes());
        out[8..16].copy_from_slice(&dst_addr.to_le_bytes());
        out[16..20].copy_from_slice(&self.width.to_le_bytes());
        out[20..24].copy_from_slice(&self.height.to_le_bytes());
        out[24..28].copy_from_slice(&self.bytes_per_element.to_le_bytes());
        out[28..32].copy_from_slice(&self.shader_swizzle_mode().to_le_bytes());
        Some(out)
    }

    /// Build the 32-byte `DetilePush` payload for slice 0. `None` on address overflow.
    pub fn to_push_constants(&self, src_bda: u64, dst_bda: u64) -> Option<[u8; 32]> {
        self.to_slice_push_constants(src_bda, dst_bda, 0)
    }

    /// Validate job dimensions, element size, and buffer bounds before dispatch.
    pub fn validate(&self, src_len: u64, dst_len: u64) -> Result<(), GpuError> {
        if self.width == 0 || self.height == 0 || self.depth_or_slices == 0 {
            return Err(GpuError::Unsupported(
                "detile job dimensions and slice count must be non-zero",
            ));
        }
        if !matches!(self.bytes_per_element, 1 | 2 | 4 | 8 | 16) {
            return Err(GpuError::Unsupported(
                "detile bytes_per_element must be 1, 2, 4, 8, or 16",
            ));
        }
        // detile.slang indexes texels with 32-bit coordinates.
        if self.width.checked_mul(self.height).is_none() {
            return Err(GpuError::Unsupported(
                "detile slice element count overflows u32",
            ));
        }
        let src_req = self
            .src_required_bytes()
            .ok_or(GpuError::Unsupported("detile source size overflow"))?;
        let dst_req = self
            .dst_required_bytes()
            .ok_or(GpuError::Unsupported("detile destination size overflow"))?;
        if src_len < src_req || dst_len < dst_req {
            return Err(GpuError::Unsupported(
                "detile source or destination buffer too small",
            ));
        }
        Ok(())
    }
}

/// CPU mirror of `detile.slang` for every supported mode, partial 8×8 tiles,
/// retile/detile directions, and multi-slice surfaces. Parity against the
/// independent live CPU detiler ([`crate::texture::detile`]) is tested below.
pub fn detile_cpu_reference(
    job: &GpuDetileJob,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), GpuError> {
    job.validate(src.len() as u64, dst.len() as u64)?;
    let bpp = job.bytes_per_element as usize;
    let mode = job.shader_swizzle_mode();
    let retile = !job.tile_to_linear;
    // validate() proved these fit and lie within the slices.
    let tiled_stride = job.tiled_slice_bytes().unwrap() as usize;
    let linear_stride = job.linear_slice_bytes().unwrap() as usize;

    for slice in 0..job.depth_or_slices as usize {
        let src_base =
            job.src_offset as usize + slice * if retile { linear_stride } else { tiled_stride };
        let dst_base =
            job.dst_offset as usize + slice * if retile { tiled_stride } else { linear_stride };
        for y in 0..job.height {
            for x in 0..job.width {
                let linear_off = ((y as usize) * (job.width as usize) + (x as usize)) * bpp;
                let tiled_off =
                    shader_tiled_offset(x, y, job.width, job.bytes_per_element, mode) as usize;
                let s = src_base + if retile { linear_off } else { tiled_off };
                let d = dst_base + if retile { tiled_off } else { linear_off };
                dst[d..d + bpp].copy_from_slice(&src[s..s + bpp]);
            }
        }
    }
    Ok(())
}

/// Compute the 2D Morton (Z-order) micro-tile offset inside a 64 KiB RDNA2 tile.
pub fn gfx10_morton_2d(x: u32, y: u32) -> u32 {
    fn part1by1(mut n: u32) -> u32 {
        n &= 0x0000_ffff;
        n = (n ^ (n << 8)) & 0x00ff_00ff;
        n = (n ^ (n << 4)) & 0x0f0f_0f0f;
        n = (n ^ (n << 2)) & 0x3333_3333;
        n = (n ^ (n << 1)) & 0x5555_5555;
        n
    }
    part1by1(x) | (part1by1(y) << 1)
}

/// One mip/slice entry inside a [`MultiMipDetileBatch`].
#[derive(Debug, Clone, Copy)]
pub struct MultiMipDetileItem {
    pub job: GpuDetileJob,
    pub src_bda: u64,
    pub src_size: u64,
    pub dst_bda: u64,
    pub dst_size: u64,
}

/// Batches multiple mip/slice GPU detile jobs for single-pass validation and dispatch.
#[derive(Debug, Default, Clone)]
pub struct MultiMipDetileBatch {
    pub items: Vec<MultiMipDetileItem>,
}

impl MultiMipDetileBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, item: MultiMipDetileItem) {
        self.items.push(item);
    }

    pub fn validate_all(&self) -> Result<(), GpuError> {
        for item in &self.items {
            item.job.validate(item.src_size, item.dst_size)?;
        }
        Ok(())
    }

    pub fn total_slice_dispatches(&self) -> usize {
        self.items
            .iter()
            .map(|i| i.job.depth_or_slices as usize)
            .sum()
    }
}

/// GPU compute detile staging ring (`STRATA_GPU_DETILE`) with post-burst trim
/// from `burst_bytes` (default 512 MiB) down to `steady_bytes` (default 64 MiB)
/// after `idle_frames_before_trim` frames without burst allocations.
#[derive(Debug, Clone)]
pub struct GpuDetileRing {
    pub enabled: bool,
    pub steady_bytes: u64,
    pub burst_bytes: u64,
    pub current_capacity_bytes: u64,
    pub allocated_bytes: u64,
    pub idle_frames: u32,
    pub idle_frames_before_trim: u32,
    pub jobs_dispatched: u64,
}

impl Default for GpuDetileRing {
    fn default() -> Self {
        Self::new(
            crate::envx::var("STRATA_GPU_DETILE").is_ok_and(|v| v.trim() != "0"),
            64 * 1024 * 1024,
            512 * 1024 * 1024,
            60,
        )
    }
}

impl GpuDetileRing {
    pub fn new(
        enabled: bool,
        steady_bytes: u64,
        burst_bytes: u64,
        idle_frames_before_trim: u32,
    ) -> Self {
        let steady = steady_bytes.max(1);
        let burst = burst_bytes.max(steady);
        Self {
            enabled,
            steady_bytes: steady,
            burst_bytes: burst,
            current_capacity_bytes: steady,
            allocated_bytes: 0,
            idle_frames: 0,
            idle_frames_before_trim: idle_frames_before_trim.max(1),
            jobs_dispatched: 0,
        }
    }

    /// Allocate `bytes` from the detile ring, growing up to `burst_bytes` during
    /// streaming bursts. Returns `Some(offset)` on success.
    pub fn alloc(&mut self, bytes: u64) -> Option<u64> {
        if bytes == 0 || bytes > self.burst_bytes {
            return None;
        }
        let needed = self.allocated_bytes.checked_add(bytes)?;
        if needed > self.burst_bytes {
            return None;
        }
        if needed > self.current_capacity_bytes {
            self.current_capacity_bytes = needed.next_power_of_two().min(self.burst_bytes);
        }
        let offset = self.allocated_bytes;
        self.allocated_bytes = needed;
        self.idle_frames = 0;
        Some(offset)
    }

    /// Dispatch a GPU compute detile job through `ComputeRunner` using the ring.
    pub fn dispatch_detile(
        &mut self,
        runner: &ComputeRunner,
        detile_spirv: &[u32],
        job: GpuDetileJob,
        src: &BdaBuffer,
        dst: &mut BdaBuffer,
    ) -> Result<(), GpuError> {
        if !self.enabled {
            return Err(GpuError::Unsupported("STRATA_GPU_DETILE is disabled"));
        }
        job.validate(src.size, dst.size)?;
        let groups = job.slice_workgroups();
        for slice in 0..job.depth_or_slices {
            let pc = job
                .to_slice_push_constants(src.bda, dst.bda, slice)
                .ok_or(GpuError::Unsupported("detile slice address overflow"))?;
            runner.dispatch_spirv(detile_spirv, &pc, groups)?;
        }
        self.jobs_dispatched += 1;
        Ok(())
    }

    /// Dispatches a batched multi-mip detile set, validating every mip/slice up
    /// front and accounting all jobs in one batch.
    pub fn dispatch_detile_batch(
        &mut self,
        runner: &ComputeRunner,
        detile_spirv: &[u32],
        batch: &MultiMipDetileBatch,
    ) -> Result<usize, GpuError> {
        if batch.items.is_empty() {
            return Ok(0);
        }
        if !self.enabled {
            return Err(GpuError::Unsupported("STRATA_GPU_DETILE is disabled"));
        }
        batch.validate_all()?;
        let mut dispatches = 0usize;
        for item in &batch.items {
            let groups = item.job.slice_workgroups();
            for slice in 0..item.job.depth_or_slices {
                let pc = item
                    .job
                    .to_slice_push_constants(item.src_bda, item.dst_bda, slice)
                    .ok_or(GpuError::Unsupported("detile slice address overflow"))?;
                runner.dispatch_spirv(detile_spirv, &pc, groups)?;
                dispatches += 1;
            }
            self.jobs_dispatched += 1;
        }
        Ok(dispatches)
    }

    /// End-of-frame reset: frees the current frame's transient allocations and
    /// trims the ring capacity back to `steady_bytes` (64 MiB) after a post-burst
    /// idle window. Returns `true` if a trim occurred.
    pub fn end_frame_and_maybe_trim(&mut self) -> bool {
        let used_burst = self.allocated_bytes > self.steady_bytes;
        self.allocated_bytes = 0;
        if used_burst {
            self.idle_frames = 0;
            return false;
        }
        if self.current_capacity_bytes > self.steady_bytes {
            self.idle_frames += 1;
            if self.idle_frames >= self.idle_frames_before_trim {
                self.current_capacity_bytes = self.steady_bytes;
                self.idle_frames = 0;
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bcpack_three_stage_plan_and_16lane_fallback() {
        let plan = BcpackGpuDispatchPlan::plan(300, 121);
        assert_eq!(BcpackGpuDispatchPlan::stages().len(), 3);
        assert_eq!(plan.stage1_groups, 2);
        assert_eq!(plan.stage2_groups, 5);
        assert_eq!(plan.stage3_groups, 5);
        assert_eq!(plan.output_bytes, 300 * 16);

        let dec = GpuBcpackDecoder::new(true);
        let stages = dec.build_stage_dispatches(plan, 0x1000, 0x2000, 0x3000, 0x4000);
        assert_eq!(stages[0].0.stage_index, 0);
        assert_eq!(stages[1].0.stage_index, 1);
        assert_eq!(stages[2].0.stage_index, 2);
        assert_eq!(stages[0].1, [2, 1, 1]);
        assert_eq!(stages[2].0.to_bytes().len(), 48);

        let deltas = [1u8; 32];
        let mut out = [0u8; 32];
        dec.decode_cpu_fallback(&deltas, &mut out);
        assert_eq!(&out[..16], &[1u8; 16]);
        assert_eq!(&out[16..], &[2u8; 16]);
        assert_eq!(dec.cpu_fallbacks.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn gpu_detile_ring_and_job_layout() {
        let mut ring = GpuDetileRing::new(true, 64 * 1024 * 1024, 512 * 1024 * 1024, 3);
        assert!(ring.alloc(200 * 1024 * 1024).is_some());
        assert!(ring.current_capacity_bytes >= 200 * 1024 * 1024);
        assert!(!ring.end_frame_and_maybe_trim());

        assert!(!ring.end_frame_and_maybe_trim());
        assert!(!ring.end_frame_and_maybe_trim());
        assert!(ring.end_frame_and_maybe_trim());
        assert_eq!(ring.current_capacity_bytes, 64 * 1024 * 1024);

        let job = GpuDetileJob {
            width: 256,
            height: 128,
            depth_or_slices: 1,
            bytes_per_element: 4,
            swizzle_mode: Gfx10SwizzleMode::Sw64KbRX,
            src_offset: 64,
            dst_offset: 128,
            tile_to_linear: true,
        };
        assert_eq!(job.workgroups(), [32, 16, 1]);
        assert_eq!(job.byte_size(), 256 * 128 * 4);
        let pc = job.to_push_constants(0x10000, 0x20000).unwrap();
        assert_eq!(pc.len(), 32);
        assert_eq!(u64::from_le_bytes(pc[0..8].try_into().unwrap()), 0x10040);
        assert_eq!(u64::from_le_bytes(pc[8..16].try_into().unwrap()), 0x20080);
        assert_eq!(u32::from_le_bytes(pc[16..20].try_into().unwrap()), 256);
        assert_eq!(u32::from_le_bytes(pc[20..24].try_into().unwrap()), 128);
        assert_eq!(u32::from_le_bytes(pc[24..28].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(pc[28..32].try_into().unwrap()), 27);
        assert!(job.to_push_constants(u64::MAX, 0).is_none());
        assert_eq!(gfx10_morton_2d(3, 2), 0b1101);
    }

    #[test]
    fn detile_push_constants_validation_and_roundtrip_parity() {
        for mode in [
            Gfx10SwizzleMode::Linear,
            Gfx10SwizzleMode::Sw4KbS,
            Gfx10SwizzleMode::Sw4KbD,
            Gfx10SwizzleMode::Sw64KbS,
            Gfx10SwizzleMode::Sw64KbD,
            Gfx10SwizzleMode::Sw64KbSX,
            Gfx10SwizzleMode::Sw64KbRX,
            Gfx10SwizzleMode::Sw64KbDX,
        ] {
            // Partial tiles (13x11) and multiple slices (3), 4 BPP.
            let retile_job = GpuDetileJob {
                width: 13,
                height: 11,
                depth_or_slices: 3,
                bytes_per_element: 4,
                swizzle_mode: mode,
                src_offset: 0,
                dst_offset: 0,
                tile_to_linear: false,
            };
            let detile_job = GpuDetileJob {
                tile_to_linear: true,
                ..retile_job
            };
            assert_eq!(
                retile_job.shader_swizzle_mode(),
                mode.to_shader_mode() | SHADER_MODE_RETILE
            );
            assert_eq!(detile_job.shader_swizzle_mode(), mode.to_shader_mode());

            let lin_bytes = retile_job.src_required_bytes().unwrap() as usize;
            let tiled_bytes = retile_job.dst_required_bytes().unwrap() as usize;
            {
                // Partial tiles and 256-byte row padding both enlarge the tiled side.
                assert!(tiled_bytes > lin_bytes);
                // Short tiled buffer must be rejected.
                assert!(
                    detile_job
                        .validate(lin_bytes as u64, lin_bytes as u64)
                        .is_err()
                );
            }

            let linear_in: Vec<u8> = (0..lin_bytes)
                .map(|i| ((i * 37 + 11) & 0xFF) as u8)
                .collect();
            let mut tiled = vec![0u8; tiled_bytes];
            let mut linear_out = vec![0u8; lin_bytes];
            detile_cpu_reference(&retile_job, &linear_in, &mut tiled).unwrap();
            detile_cpu_reference(&detile_job, &tiled, &mut linear_out).unwrap();
            assert_eq!(linear_out, linear_in, "roundtrip mismatch for {mode:?}");
        }
    }

    /// The shader mirror must agree with the live CPU texture detiler, an
    /// independent implementation, for every mode it accepts, in both
    /// directions, for partial tiles and every element size.
    #[test]
    fn shader_mirror_matches_live_cpu_texture_model() {
        use crate::texture::{detile, retile, source_layout};
        use strata_shader::descriptor::ImageDescriptor;
        for sw in 0u8..=31 {
            let Some(mode) = Gfx10SwizzleMode::from_sw_mode(sw) else {
                let mut d = ImageDescriptor::decode([0; 8]);
                (d.width, d.height, d.sw_mode) = (8, 8, sw);
                assert!(
                    source_layout(&d, 4).is_err(),
                    "CPU model accepts SW_MODE {sw}"
                );
                continue;
            };
            for bpp in [1u32, 2, 4, 8, 16] {
                for (w, h) in [(1u32, 1u32), (13, 11), (40, 17), (64, 8)] {
                    let mut d = ImageDescriptor::decode([0; 8]);
                    (d.width, d.height, d.sw_mode) = (w, h, sw);
                    let (tiling, foot) = source_layout(&d, bpp as usize).unwrap();
                    let job = GpuDetileJob {
                        width: w,
                        height: h,
                        depth_or_slices: 2,
                        bytes_per_element: bpp,
                        swizzle_mode: mode,
                        src_offset: 0,
                        dst_offset: 0,
                        tile_to_linear: true,
                    };
                    assert_eq!(
                        job.tiled_slice_bytes(),
                        Some(foot as u64),
                        "SW {sw} {w}x{h}"
                    );
                    let tiled: Vec<u8> = (0..2 * foot).map(|i| (i * 31 + 7) as u8).collect();
                    let mut gpu = vec![0u8; job.dst_required_bytes().unwrap() as usize];
                    detile_cpu_reference(&job, &tiled, &mut gpu).unwrap();
                    let tight = (w * h * bpp) as usize;
                    for slice in 0..2 {
                        let cpu = detile(&d, bpp as usize, tiling, &tiled[slice * foot..][..foot]);
                        assert_eq!(
                            &gpu[slice * tight..][..tight],
                            &cpu[..],
                            "SW {sw} bpp {bpp} {w}x{h}"
                        );
                    }
                    // Retile: compare only bytes the model owns (row padding is kept).
                    let retile_job = GpuDetileJob {
                        tile_to_linear: false,
                        ..job
                    };
                    let mut gpu_tiled = tiled.clone();
                    detile_cpu_reference(&retile_job, &gpu, &mut gpu_tiled).unwrap();
                    let mut cpu_tiled = tiled.clone();
                    for slice in 0..2 {
                        retile(
                            &d,
                            bpp as usize,
                            tiling,
                            &gpu[slice * tight..][..tight],
                            &mut cpu_tiled[slice * foot..][..foot],
                        );
                    }
                    assert_eq!(gpu_tiled, cpu_tiled, "retile SW {sw} bpp {bpp} {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn detile_validation_rejects_bad_jobs() {
        let job = GpuDetileJob {
            width: 8,
            height: 8,
            depth_or_slices: 1,
            bytes_per_element: 4,
            swizzle_mode: Gfx10SwizzleMode::Sw64KbS,
            src_offset: 0,
            dst_offset: 0,
            tile_to_linear: true,
        };
        assert!(job.validate(256, 256).is_ok());
        assert!(
            GpuDetileJob {
                bytes_per_element: 3,
                ..job
            }
            .validate(u64::MAX, u64::MAX)
            .is_err()
        );
        assert!(
            GpuDetileJob { width: 0, ..job }
                .validate(u64::MAX, u64::MAX)
                .is_err()
        );
        assert!(
            GpuDetileJob {
                depth_or_slices: 0,
                ..job
            }
            .validate(u64::MAX, u64::MAX)
            .is_err()
        );
        assert!(
            GpuDetileJob {
                src_offset: u64::MAX,
                ..job
            }
            .validate(u64::MAX, u64::MAX)
            .is_err()
        );
        assert!(
            GpuDetileJob {
                width: 1 << 16,
                height: 1 << 16,
                ..job
            }
            .validate(u64::MAX, u64::MAX)
            .is_err()
        );
        assert!(job.validate(255, 256).is_err());
        assert!(job.validate(256, 255).is_err());
    }

    /// Hardware parity: `detile.slang` against the shader mirror for every
    /// mode, partial tiles, both directions and several slices.
    #[test]
    fn detile_shader_matches_cpu_reference_on_device() {
        let runner = match ComputeRunner::new() {
            Ok(runner) => runner,
            Err(error) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping detile GPU parity: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        let words = crate::passes::spirv_words(strata_runtime_shaders::DETILE_SPV);
        let mut ring = GpuDetileRing::new(true, 1 << 20, 1 << 22, 4);
        for sw in [0u8, 5, 6, 9, 10, 25, 26, 27] {
            let mode = Gfx10SwizzleMode::from_sw_mode(sw).unwrap();
            for bpp in [1u32, 4, 16] {
                for tile_to_linear in [true, false] {
                    let job = GpuDetileJob {
                        width: 19,
                        height: 13,
                        depth_or_slices: 3,
                        bytes_per_element: bpp,
                        swizzle_mode: mode,
                        src_offset: 16,
                        dst_offset: 32,
                        tile_to_linear,
                    };
                    let src_len = job.src_required_bytes().unwrap() as usize;
                    let dst_len = job.dst_required_bytes().unwrap() as usize;
                    let src: Vec<u8> = (0..src_len).map(|i| (i * 13 + 5) as u8).collect();
                    let mut expected = vec![0xA5u8; dst_len];
                    detile_cpu_reference(&job, &src, &mut expected).unwrap();
                    let mut src_buf = runner.alloc_bda_buffer(src_len as u64).unwrap();
                    let mut dst_buf = runner.alloc_bda_buffer(dst_len as u64).unwrap();
                    // SAFETY: both buffers hold the lengths written here.
                    unsafe {
                        src_buf.as_mut_slice::<u8>(src_len).copy_from_slice(&src);
                        dst_buf.as_mut_slice::<u8>(dst_len).fill(0xA5);
                    }
                    let result = ring.dispatch_detile(&runner, &words, job, &src_buf, &mut dst_buf);
                    // SAFETY: the dispatch waited for completion.
                    let actual = unsafe { dst_buf.as_slice::<u8>(dst_len).to_vec() };
                    runner.free_bda_buffer(src_buf);
                    runner.free_bda_buffer(dst_buf);
                    result.unwrap();
                    assert_eq!(
                        actual, expected,
                        "SW {sw} bpp {bpp} detile {tile_to_linear}"
                    );
                }
            }
        }
    }
}

// ============================================================================
// Item 1.6: GPU Detile Batch Scratch Cap & GPU-Only Copyback Minimum Size
// ============================================================================

/// Default GPU detile batch scratch cap in MiB.
pub const DEFAULT_GPU_DETILE_BATCH_MB: u64 = 64;
/// Default minimum buffer size in MiB for GPU-only copyback promotion.
pub const DEFAULT_GPU_ONLY_MIN_MB: u64 = 4;

/// Configuration for GPU detile batch scratch cap and GPU-only copyback minimum size (Item 1.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuDetileAndCopybackCaps {
    pub detile_batch_cap_bytes: u64,
    pub gpu_only_min_bytes: u64,
}

impl Default for GpuDetileAndCopybackCaps {
    fn default() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }
}

impl GpuDetileAndCopybackCaps {
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let batch_mb = get("STRATA_GPU_DETILE_BATCH_MB")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_GPU_DETILE_BATCH_MB);
        let min_mb = get("STRATA_GPU_ONLY_MIN_MB")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_GPU_ONLY_MIN_MB);
        Self {
            detile_batch_cap_bytes: batch_mb << 20,
            gpu_only_min_bytes: min_mb << 20,
        }
    }

    /// Returns `true` if a detile batch with `current_bytes + next_job_bytes` fits within
    /// the configured scratch-buffer batch cap (or if the batch is currently empty).
    #[inline]
    pub const fn fits_detile_batch(&self, current_bytes: u64, next_job_bytes: u64) -> bool {
        current_bytes == 0
            || current_bytes.saturating_add(next_job_bytes) <= self.detile_batch_cap_bytes
    }

    /// Returns `true` if a buffer of `buffer_bytes` meets the minimum size threshold to be
    /// promoted to GPU-only copyback (avoiding GPU-only overhead on tiny buffers).
    #[inline]
    pub const fn should_promote_gpu_only(&self, buffer_bytes: u64) -> bool {
        buffer_bytes >= self.gpu_only_min_bytes
    }
}

#[cfg(test)]
mod detile_caps_tests {
    use super::*;

    #[test]
    fn detile_batch_cap_and_gpu_only_min_size() {
        let caps = GpuDetileAndCopybackCaps::from_lookup(|k| match k {
            "STRATA_GPU_DETILE_BATCH_MB" => Some("32".into()),
            "STRATA_GPU_ONLY_MIN_MB" => Some("8".into()),
            _ => None,
        });
        assert_eq!(caps.detile_batch_cap_bytes, 32 << 20);
        assert_eq!(caps.gpu_only_min_bytes, 8 << 20);
        assert!(caps.fits_detile_batch(0, 64 << 20)); // single oversized job still runs
        assert!(caps.fits_detile_batch(16 << 20, 16 << 20));
        assert!(!caps.fits_detile_batch(24 << 20, 16 << 20));
        assert!(!caps.should_promote_gpu_only(4 << 20));
        assert!(caps.should_promote_gpu_only(8 << 20));
    }
}
