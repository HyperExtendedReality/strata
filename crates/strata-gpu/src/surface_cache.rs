//! Cascaded Spatial-Hash Surface Cache GI (`surface_cache.slang`, Unity `m15_Quyb4hw` +
//! SHaRC `EY-tGZn-uIQ` + Enshrouded `FPPfbkN2W6I` parent-cascade retention).

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};

/// Default power-of-two patch table capacity (65,536 patches × 16 B = 1 MiB VRAM).
pub const DEFAULT_CAPACITY: u32 = 65_536;

#[repr(C)]
#[derive(Clone, Copy)]
struct SurfaceCachePush {
    table_addr: u64,
    input_addr: u64,
    normal_addr: u64,
    color_addr: u64,
    capacity: u32,
    width: u32,
    height: u32,
    mode: u32,
    frame: u32,
    max_age: u32,
    base_cell: f32,
    cascades: u32,
}

fn cached_surface_cache_spv() -> (u64, &'static [u32]) {
    static CACHED: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
    let (hash, words) = CACHED.get_or_init(|| {
        let w: Vec<u32> = strata_runtime_shaders::SURFACE_CACHE_SPV
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (crate::runner::spirv_hash(&w), w)
    });
    (*hash, words.as_slice())
}

fn as_bytes<T>(val: &T) -> &[u8] {
    // SAFETY: `SurfaceCachePush` is `#[repr(C)]` plain-old-data.
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

/// GPU lock-free ring-buffer spatial-hash surface cache for leak-free non-RT / hybrid GI.
pub struct SurfaceCache {
    table: BdaBuffer,
    capacity: u32,
    base_cell: f32,
    cascades: u32,
    frame: u32,
}

impl SurfaceCache {
    pub fn new(runner: &ComputeRunner, capacity: u32) -> Result<Self, GpuError> {
        let cap = capacity.next_power_of_two().max(256);
        let table = runner.alloc_vram_bda_buffer(u64::from(cap) * 16, &[])?;
        let mut sc = Self {
            table,
            capacity: cap,
            base_cell: 0.25,
            cascades: 4,
            frame: 0,
        };
        sc.clear(runner)?;
        Ok(sc)
    }

    pub fn bda(&self) -> u64 {
        self.table.bda
    }

    pub fn clear(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        let (hash, spv) = cached_surface_cache_spv();
        let push = SurfaceCachePush {
            table_addr: self.table.bda,
            input_addr: 0,
            normal_addr: 0,
            color_addr: 0,
            capacity: self.capacity,
            width: self.capacity,
            height: 1,
            mode: 0,
            frame: self.frame,
            max_age: 120,
            base_cell: self.base_cell,
            cascades: self.cascades,
        };
        runner.dispatch_internal_spirv_hashed(
            hash,
            spv,
            as_bytes(&push),
            [self.capacity.div_ceil(8), 1, 1],
        )
    }

    pub fn insert_samples(
        &mut self,
        runner: &ComputeRunner,
        pos_bda: u64,
        normal_bda: u64,
        rad_bda: u64,
        size: [u32; 2],
        scrambled: bool,
    ) -> Result<(), GpuError> {
        self.frame = self.frame.wrapping_add(1);
        let (hash, spv) = cached_surface_cache_spv();
        let push = SurfaceCachePush {
            table_addr: self.table.bda,
            input_addr: pos_bda,
            normal_addr: normal_bda,
            color_addr: rad_bda,
            capacity: self.capacity,
            width: size[0],
            height: size[1],
            mode: if scrambled { 2 } else { 1 },
            frame: self.frame,
            max_age: 120,
            base_cell: self.base_cell,
            cascades: self.cascades,
        };
        runner.dispatch_internal_spirv_hashed(
            hash,
            spv,
            as_bytes(&push),
            [size[0].div_ceil(8), size[1].div_ceil(8), 1],
        )
    }

    pub fn resolve(
        &self,
        runner: &ComputeRunner,
        pos_bda: u64,
        normal_bda: u64,
        out_bda: u64,
        size: [u32; 2],
    ) -> Result<(), GpuError> {
        let (hash, spv) = cached_surface_cache_spv();
        let push = SurfaceCachePush {
            table_addr: self.table.bda,
            input_addr: pos_bda,
            normal_addr: normal_bda,
            color_addr: out_bda,
            capacity: self.capacity,
            width: size[0],
            height: size[1],
            mode: 3,
            frame: self.frame,
            max_age: 120,
            base_cell: self.base_cell,
            cascades: self.cascades,
        };
        runner.dispatch_internal_spirv_hashed(
            hash,
            spv,
            as_bytes(&push),
            [size[0].div_ceil(8), size[1].div_ceil(8), 1],
        )
    }

    pub fn defrag(&self, runner: &ComputeRunner, max_age: u32) -> Result<(), GpuError> {
        let (hash, spv) = cached_surface_cache_spv();
        let push = SurfaceCachePush {
            table_addr: self.table.bda,
            input_addr: 0,
            normal_addr: 0,
            color_addr: 0,
            capacity: self.capacity,
            width: self.capacity,
            height: 1,
            mode: 4,
            frame: self.frame,
            max_age,
            base_cell: self.base_cell,
            cascades: self.cascades,
        };
        runner.dispatch_internal_spirv_hashed(
            hash,
            spv,
            as_bytes(&push),
            [self.capacity.div_ceil(8), 1, 1],
        )
    }

    pub fn destroy(self, runner: &ComputeRunner) {
        runner.free_bda_buffer(self.table);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_cache_inserts_and_resolves_without_leaking_across_normals() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut cache = SurfaceCache::new(&runner, 1024).unwrap();
        let mut pos_buf = runner.alloc_bda_buffer(2 * 16).unwrap();
        let mut nrm_buf = runner.alloc_bda_buffer(2 * 16).unwrap();
        let mut rad_buf = runner.alloc_bda_buffer(2 * 16).unwrap();
        let out_buf = runner.alloc_bda_buffer(2 * 16).unwrap();
        // Same world cell, opposite normals (+Z vs -Z) -> distinct surface patches (no wall leak!).
        unsafe {
            pos_buf
                .as_mut_slice::<[f32; 4]>(2)
                .copy_from_slice(&[[1.1, 2.1, 3.1, 1.0], [1.1, 2.1, 3.1, 1.0]]);
            nrm_buf
                .as_mut_slice::<[f32; 4]>(2)
                .copy_from_slice(&[[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, -1.0, 0.0]]);
            rad_buf
                .as_mut_slice::<[f32; 4]>(2)
                .copy_from_slice(&[[4.0, 0.0, 0.0, 1.0], [0.0, 0.0, 2.0, 1.0]]);
        }
        cache
            .insert_samples(
                &runner,
                pos_buf.bda,
                nrm_buf.bda,
                rad_buf.bda,
                [2, 1],
                false,
            )
            .unwrap();
        cache
            .resolve(&runner, pos_buf.bda, nrm_buf.bda, out_buf.bda, [2, 1])
            .unwrap();
        let out = unsafe { out_buf.as_slice::<[f32; 4]>(2) };
        assert!((out[0][0] - 4.0).abs() < 0.1 && out[0][2] < 0.05);
        assert!((out[1][2] - 2.0).abs() < 0.1 && out[1][0] < 0.05);

        cache.destroy(&runner);
        runner.free_bda_buffer(pos_buf);
        runner.free_bda_buffer(nrm_buf);
        runner.free_bda_buffer(rad_buf);
        runner.free_bda_buffer(out_buf);
    }
}
