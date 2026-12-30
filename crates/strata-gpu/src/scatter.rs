//! Batched GPU compute scatter copy for bursts of small disjoint buffer copies
//! (`STRATA_COMPUTE_SCATTER`, default on; `0` disables).
//!
//! Replaces bursts of `>= 16` 4-byte-aligned disjoint buffer copies (with
//! optional zero-padded tails) with a single compute dispatch over 32-byte
//! BDA descriptors (`scatter_copy.slang`).

use std::sync::OnceLock;

use crate::context::GpuError;
use crate::runner::ComputeRunner;

/// Minimum burst size before routing disjoint buffer copies through the
/// compute scatter pass instead of individual `vkCmdCopyBuffer` commands.
pub const MIN_SCATTER_BURST: usize = 16;

/// One 32-byte descriptor read by `scatter_copy.slang`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScatterCopyDesc {
    pub src_bda: u64,
    pub dst_bda: u64,
    pub copy_dwords: u32,
    pub total_dwords: u32,
    pub _reserved: u64,
}

impl ScatterCopyDesc {
    #[inline]
    pub const fn new(src_bda: u64, dst_bda: u64, copy_dwords: u32, total_dwords: u32) -> Self {
        Self {
            src_bda,
            dst_bda,
            copy_dwords,
            total_dwords,
            _reserved: 0,
        }
    }

    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.dst_bda != 0
            && (self.dst_bda & 3) == 0
            && (self.copy_dwords == 0 || (self.src_bda != 0 && (self.src_bda & 3) == 0))
            && self.copy_dwords <= self.total_dwords
    }
}

/// Whether batched compute scatter copying is enabled (`STRATA_COMPUTE_SCATTER`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_COMPUTE_SCATTER").is_ok_and(|v| v.trim() == "0"))
}

/// Returns `true` when `descs` qualifies for the batched compute scatter path
/// (enabled, `>= MIN_SCATTER_BURST`, all descriptors aligned and valid).
pub fn should_scatter(descs: &[ScatterCopyDesc]) -> bool {
    enabled() && descs.len() >= MIN_SCATTER_BURST && descs.iter().all(ScatterCopyDesc::is_valid)
}

fn scatter_copy_spv() -> (u64, &'static [u32]) {
    static CACHED: OnceLock<(u64, Vec<u32>)> = OnceLock::new();
    crate::passes::cached_spirv(&CACHED, strata_runtime_shaders::SCATTER_COPY_SPV)
}

/// Dispatches `descs` in one compute invocation on `runner`.
///
/// # Safety
/// Every `(src_bda, copy_dwords * 4)` and `(dst_bda, total_dwords * 4)` span
/// must point to valid, disjoint GPU-accessible BDA memory.
pub unsafe fn dispatch_scatter_copies(
    runner: &ComputeRunner,
    descs: &[ScatterCopyDesc],
) -> Result<(), GpuError> {
    if descs.is_empty() {
        return Ok(());
    }
    let byte_len = std::mem::size_of_val(descs) as u64;
    let table = runner.alloc_bda_buffer(byte_len)?;
    // SAFETY: fresh host-visible mapping sized for `descs`.
    unsafe {
        std::ptr::copy_nonoverlapping(descs.as_ptr().cast::<u8>(), table.ptr, byte_len as usize);
    }
    let mut push = [0u8; 16];
    push[..8].copy_from_slice(&table.bda.to_le_bytes());
    push[8..12].copy_from_slice(&(descs.len() as u32).to_le_bytes());
    let (hash, words) = scatter_copy_spv();
    let res = runner.dispatch_internal_spirv_hashed(hash, words, &push, [descs.len() as u32, 1, 1]);
    runner.free_bda_buffer(table);
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_copy_validates_push_layout_and_alignment() {
        assert_eq!(std::mem::size_of::<ScatterCopyDesc>(), 32);
        let ok = ScatterCopyDesc::new(0x1000, 0x2000, 4, 8);
        assert!(ok.is_valid());
        assert!(!ScatterCopyDesc::new(0x1002, 0x2000, 4, 8).is_valid());
        assert!(!ScatterCopyDesc::new(0x1000, 0x2000, 9, 8).is_valid());
        let small = vec![ok; MIN_SCATTER_BURST - 1];
        assert!(!should_scatter(&small));
        let burst = vec![ok; MIN_SCATTER_BURST];
        assert_eq!(should_scatter(&burst), enabled());
        let layout = strata_runtime_shaders::reflect_push_constant_layout(
            strata_runtime_shaders::SCATTER_COPY_SPV,
        );
        assert_eq!(layout, Some((16, vec![0, 8, 12])));
    }

    #[test]
    fn scatter_copy_copies_payload_and_zero_pads_tail_on_gpu() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        const N: usize = MIN_SCATTER_BURST;
        const COPY_DW: usize = 8;
        const TOTAL_DW: usize = 16;
        let mut src = runner.alloc_bda_buffer((N * COPY_DW * 4) as u64).unwrap();
        let mut dst = runner.alloc_bda_buffer((N * TOTAL_DW * 4) as u64).unwrap();
        unsafe {
            for (i, w) in src.as_mut_slice::<u32>(N * COPY_DW).iter_mut().enumerate() {
                *w = 0xA000_0000u32.wrapping_add(i as u32);
            }
            dst.as_mut_slice::<u32>(N * TOTAL_DW).fill(0xDEAD_BEEF);
        }
        let descs: Vec<ScatterCopyDesc> = (0..N)
            .map(|i| {
                ScatterCopyDesc::new(
                    src.bda + (i * COPY_DW * 4) as u64,
                    dst.bda + (i * TOTAL_DW * 4) as u64,
                    COPY_DW as u32,
                    TOTAL_DW as u32,
                )
            })
            .collect();
        unsafe { dispatch_scatter_copies(&runner, &descs) }.unwrap();
        let out = unsafe { dst.as_slice::<u32>(N * TOTAL_DW) };
        for i in 0..N {
            for j in 0..COPY_DW {
                assert_eq!(
                    out[i * TOTAL_DW + j],
                    0xA000_0000u32 + (i * COPY_DW + j) as u32
                );
            }
            for j in COPY_DW..TOTAL_DW {
                assert_eq!(out[i * TOTAL_DW + j], 0, "tail dword {i}:{j} must be zero");
            }
        }
        runner.free_bda_buffer(src);
        runner.free_bda_buffer(dst);
    }
}
