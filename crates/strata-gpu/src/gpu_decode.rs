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
        Self::new(std::env::var("STRATA_GPU_BCPACK").is_ok_and(|v| v.trim() != "0"))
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

/// RDNA2/GFX10.3 swizzle mode for the GPU compute texture detiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gfx10SwizzleMode {
    Linear = 0,
    Sw64KbS = 9,
    Sw64KbD = 10,
    Sw64KbRX = 26,
    Sw64KbSX = 25,
    Sw64KbDX = 27,
}

impl Gfx10SwizzleMode {
    /// Encode into `detile.slang`'s `DetilePush::swizzle_mode` low byte:
    /// `0` = Linear, `1` = 64KB_S (8×8 Morton), `2` = 64KB_D (display 2D interleaved),
    /// `3` = 64KB_*_X (8×8 Morton + pipe-bank XOR).
    pub const fn to_shader_mode(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::Sw64KbS => 1,
            Self::Sw64KbD => 2,
            Self::Sw64KbSX | Self::Sw64KbRX | Self::Sw64KbDX => 3,
        }
    }
}

/// Dispatch parameters for one RDNA2/GFX10.3 GPU compute detile pass.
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
    /// low 8 bits select the swizzle family, bit 8 (`0x100`) selects retile (`linear -> tiled`).
    pub const fn shader_swizzle_mode(&self) -> u32 {
        let base = self.swizzle_mode.to_shader_mode();
        if self.tile_to_linear {
            base
        } else {
            base | 0x100
        }
    }

    /// Byte size of one linear slice (`width * height * bytes_per_element`), checked for overflow.
    pub fn linear_slice_bytes(&self) -> Option<u64> {
        u64::from(self.width)
            .checked_mul(u64::from(self.height))?
            .checked_mul(u64::from(self.bytes_per_element))
    }

    /// Byte size of one tiled slice (padded to 8×8 micro-tiles when non-linear), checked for overflow.
    pub fn tiled_slice_bytes(&self) -> Option<u64> {
        if self.swizzle_mode == Gfx10SwizzleMode::Linear {
            return self.linear_slice_bytes();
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
    /// for slice `slice_index` (`0..depth_or_slices`).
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

    /// Build the 32-byte `DetilePush` payload for slice 0, matching `common.slang::DetilePush`.
    pub fn to_push_constants(&self, src_bda: u64, dst_bda: u64) -> [u8; 32] {
        self.to_slice_push_constants(src_bda, dst_bda, 0)
            .unwrap_or_else(|| {
                let mut out = [0u8; 32];
                out[0..8].copy_from_slice(&src_bda.wrapping_add(self.src_offset).to_le_bytes());
                out[8..16].copy_from_slice(&dst_bda.wrapping_add(self.dst_offset).to_le_bytes());
                out[16..20].copy_from_slice(&self.width.to_le_bytes());
                out[20..24].copy_from_slice(&self.height.to_le_bytes());
                out[24..28].copy_from_slice(&self.bytes_per_element.to_le_bytes());
                out[28..32].copy_from_slice(&self.shader_swizzle_mode().to_le_bytes());
                out
            })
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

/// CPU reference implementation matching `detile.slang` for all supported modes,
/// partial 8×8 tiles, retile/detile directions, and multi-slice surfaces.
pub fn detile_cpu_reference(job: &GpuDetileJob, src: &[u8], dst: &mut [u8]) -> Result<(), GpuError> {
    job.validate(src.len() as u64, dst.len() as u64)?;
    let bpp = job.bytes_per_element as usize;
    let sw = job.shader_swizzle_mode() & 0xFF;
    let retile = !job.tile_to_linear;
    let tiled_stride = job.tiled_slice_bytes().unwrap() as usize;
    let linear_stride = job.linear_slice_bytes().unwrap() as usize;
    let tiles_per_row = job.width.div_ceil(8) as usize;

    for slice in 0..job.depth_or_slices as usize {
        let src_base = job.src_offset as usize + slice * if retile { linear_stride } else { tiled_stride };
        let dst_base = job.dst_offset as usize + slice * if retile { tiled_stride } else { linear_stride };
        for y in 0..job.height {
            for x in 0..job.width {
                let linear_off = ((y as usize) * (job.width as usize) + (x as usize)) * bpp;
                let tiled_off = if sw == 0 {
                    linear_off
                } else {
                    let tile_x = (x >> 3) as usize;
                    let tile_y = (y >> 3) as usize;
                    let lx = x & 7;
                    let ly = y & 7;
                    let mut intra = ((lx & 1)
                        | ((ly & 1) << 1)
                        | ((lx & 2) << 1)
                        | ((ly & 2) << 2)
                        | ((lx & 4) << 2)
                        | ((ly & 4) << 3)) as usize;
                    if sw == 2 {
                        intra = (intra & 0x0F) | (((intra >> 4) ^ (intra & 3)) << 4);
                    } else if sw == 3 {
                        let xor_bits = ((tile_x ^ tile_y) & 3) << 4;
                        intra ^= xor_bits;
                    }
                    (((tile_y * tiles_per_row + tile_x) << 6) | intra) * bpp
                };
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
            std::env::var("STRATA_GPU_DETILE").is_ok_and(|v| v.trim() != "0"),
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
        let pc = job.to_push_constants(0x10000, 0x20000);
        assert_eq!(pc.len(), 32);
        assert_eq!(u64::from_le_bytes(pc[0..8].try_into().unwrap()), 0x10040);
        assert_eq!(u64::from_le_bytes(pc[8..16].try_into().unwrap()), 0x20080);
        assert_eq!(u32::from_le_bytes(pc[16..20].try_into().unwrap()), 256);
        assert_eq!(u32::from_le_bytes(pc[20..24].try_into().unwrap()), 128);
        assert_eq!(u32::from_le_bytes(pc[24..28].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(pc[28..32].try_into().unwrap()), 3);
        assert_eq!(gfx10_morton_2d(3, 2), 0b1101);
    }

    #[test]
    fn detile_push_constants_validation_and_roundtrip_parity() {
        for mode in [
            Gfx10SwizzleMode::Linear,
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
                mode.to_shader_mode() | 0x100
            );
            assert_eq!(detile_job.shader_swizzle_mode(), mode.to_shader_mode());

            let lin_bytes = retile_job.src_required_bytes().unwrap() as usize;
            let tiled_bytes = retile_job.dst_required_bytes().unwrap() as usize;
            if mode != Gfx10SwizzleMode::Linear {
                assert!(tiled_bytes > lin_bytes);
                // Short tiled buffer must be rejected.
                assert!(detile_job.validate(lin_bytes as u64, lin_bytes as u64).is_err());
            }

            let linear_in: Vec<u8> = (0..lin_bytes).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
            let mut tiled = vec![0u8; tiled_bytes];
            let mut linear_out = vec![0u8; lin_bytes];
            detile_cpu_reference(&retile_job, &linear_in, &mut tiled).unwrap();
            detile_cpu_reference(&detile_job, &tiled, &mut linear_out).unwrap();
            assert_eq!(linear_out, linear_in, "roundtrip mismatch for {mode:?}");
        }
    }
}

// ============================================================================
// Item 1.6: GPU Detile Batch Scratch Cap & GPU-Only Copyback Minimum Size
// ============================================================================

/// Default GPU detile batch scratch cap in MiB (`STRATA_GPU_DETILE_BATCH_MB` / `VESPER_GPU_DETILE_BATCH_MB`).
pub const DEFAULT_GPU_DETILE_BATCH_MB: u64 = 64;
/// Default minimum buffer size in MiB for GPU-only copyback promotion
/// (`STRATA_GPU_ONLY_MIN_MB` / `VESPER_GPU_ONLY_MIN_MB`).
pub const DEFAULT_GPU_ONLY_MIN_MB: u64 = 4;

/// Configuration for GPU detile batch scratch cap and GPU-only copyback minimum size (Item 1.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuDetileAndCopybackCaps {
    pub detile_batch_cap_bytes: u64,
    pub gpu_only_min_bytes: u64,
}

impl Default for GpuDetileAndCopybackCaps {
    fn default() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }
}

impl GpuDetileAndCopybackCaps {
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let batch_mb = get("STRATA_GPU_DETILE_BATCH_MB")
            .or_else(|| get("VESPER_GPU_DETILE_BATCH_MB"))
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_GPU_DETILE_BATCH_MB);
        let min_mb = get("STRATA_GPU_ONLY_MIN_MB")
            .or_else(|| get("VESPER_GPU_ONLY_MIN_MB"))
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
        current_bytes == 0 || current_bytes.saturating_add(next_job_bytes) <= self.detile_batch_cap_bytes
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
            "VESPER_GPU_DETILE_BATCH_MB" => Some("32".into()),
            "VESPER_GPU_ONLY_MIN_MB" => Some("8".into()),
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
