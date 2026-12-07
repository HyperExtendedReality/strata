//! Register spilling (`SCRATCH_LOAD_*` / `SCRATCH_STORE_*`) and per-invocation
//! scratch-frame allocation for high-VGPR RDNA2 shaders.

use std::collections::HashMap;

/// SPIR-V `SpecId`s for the 64-bit BDA scratch base address when a shader spills
/// to [`SpillBacking::BdaScratch`].
pub const SPEC_ID_SCRATCH_LO: u32 = 0x5345;
pub const SPEC_ID_SCRATCH_HI: u32 = 0x5346;

/// Backing strategy for a spilled shader scratch frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillBacking {
    /// Per-invocation SPIR-V `Function` storage-class `uint[N]` array (zero VRAM traffic).
    FunctionArray { dwords: u32 },
    /// 64-bit BDA scratch memory window when spill frame exceeds register/private limits.
    BdaScratch { bytes_per_lane: u32 },
}

/// Tracks VGPR/SGPR spill slots and scratch offsets seen in a shader.
#[derive(Debug, Clone, Default)]
pub struct SpillFrame {
    slot_by_offset: HashMap<i32, u32>,
    next_slot: u32,
    pub max_byte_offset: u32,
}

impl SpillFrame {
    pub fn record_access(&mut self, byte_offset: i32, width_dwords: u32) -> u32 {
        let aligned = byte_offset.max(0) as u32;
        let end = aligned.saturating_add(width_dwords * 4);
        if end > self.max_byte_offset {
            self.max_byte_offset = end;
        }
        *self.slot_by_offset.entry(byte_offset).or_insert_with(|| {
            let s = self.next_slot;
            self.next_slot += width_dwords;
            s
        })
    }

    pub fn total_dwords(&self) -> u32 {
        self.max_byte_offset.div_ceil(4).max(self.next_slot)
    }

    /// Choose `FunctionArray` for compact frames (<= 256 dwords = 1 KiB/lane),
    /// otherwise `BdaScratch`.
    pub fn choose_backing(&self) -> SpillBacking {
        let dwords = self.total_dwords();
        if dwords <= 256 {
            SpillBacking::FunctionArray {
                dwords: dwords.max(1),
            }
        } else {
            SpillBacking::BdaScratch {
                bytes_per_lane: dwords * 4,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2.4: Branchless Spilled `memory_load_dwords` Lowering
// ---------------------------------------------------------------------------

/// Plan for a branchless spilled `memory_load_dwords` access.
///
/// Instead of emitting a divergent `if (in_bounds) { load } else { 0 }` branch
/// per lane (which increases SGPR/VGPR pressure and causes wave divergence on
/// heavy compute/RT shaders), this computes a clamped safe dword index and
/// per-dword `in_bounds` mask so the load can be lowered with branchless
/// `select(in_bounds, loaded_word, 0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BranchlessSpillLoad {
    /// Clamped dword index guaranteed `< frame_dwords` (when `frame_dwords > 0`).
    pub safe_dword_idx: u32,
    /// Number of dwords requested (1..=4).
    pub width_dwords: u32,
    /// Bitmask of which dwords in `0..width_dwords` are strictly in-bounds.
    pub in_bounds_mask: u8,
}

/// Lowers a spilled `memory_load_dwords` at `byte_offset` of `width_dwords`
/// against a scratch frame of `frame_dwords` into a branchless load plan.
pub fn lower_branchless_spill_load_dwords(
    byte_offset: i32,
    width_dwords: u32,
    frame_dwords: u32,
) -> BranchlessSpillLoad {
    let width = width_dwords.clamp(1, 4);
    if frame_dwords == 0 || byte_offset < 0 {
        return BranchlessSpillLoad {
            safe_dword_idx: 0,
            width_dwords: width,
            in_bounds_mask: 0,
        };
    }
    let raw_idx = (byte_offset as u32) / 4;
    let mut mask = 0u8;
    for lane in 0..width {
        if raw_idx.saturating_add(lane) < frame_dwords {
            mask |= 1u8 << lane;
        }
    }
    let max_safe = frame_dwords.saturating_sub(1);
    BranchlessSpillLoad {
        safe_dword_idx: raw_idx.min(max_safe),
        width_dwords: width,
        in_bounds_mask: mask,
    }
}

/// Evaluates a branchless spilled `memory_load_dwords` against `scratch` memory,
/// returning `0` for any out-of-bounds dword without branching on the load.
pub fn eval_branchless_spill_load_dwords(
    scratch: &[u32],
    byte_offset: i32,
    width_dwords: u32,
) -> [u32; 4] {
    let plan = lower_branchless_spill_load_dwords(byte_offset, width_dwords, scratch.len() as u32);
    let mut out = [0u32; 4];
    if scratch.is_empty() {
        return out;
    }
    let max_idx = scratch.len() - 1;
    for i in 0..plan.width_dwords as usize {
        let idx = (plan.safe_dword_idx as usize)
            .saturating_add(i)
            .min(max_idx);
        let raw = scratch[idx];
        let keep = ((plan.in_bounds_mask >> i) & 1) != 0;
        out[i] = if keep { raw } else { 0 };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branchless_spill_load_clamps_and_masks_without_oob() {
        let scratch = [10u32, 20, 30, 40];
        // Fully in-bounds 2-dword load at byte offset 4 (dword 1..3)
        let in_b = eval_branchless_spill_load_dwords(&scratch, 4, 2);
        assert_eq!(in_b, [20, 30, 0, 0]);

        // Partially out-of-bounds 4-dword load at byte offset 8 (dwords 2, 3 valid; 4, 5 OOB)
        let partial = eval_branchless_spill_load_dwords(&scratch, 8, 4);
        assert_eq!(partial, [30, 40, 0, 0]);

        // Negative or fully OOB offset returns all zeros
        assert_eq!(eval_branchless_spill_load_dwords(&scratch, -4, 4), [0; 4]);
        assert_eq!(eval_branchless_spill_load_dwords(&scratch, 64, 4), [0; 4]);
    }

    #[test]
    fn spill_frame_selects_function_array_or_bda() {
        let mut frame = SpillFrame::default();
        let s0 = frame.record_access(0, 1);
        let s1 = frame.record_access(16, 4);
        assert_eq!(s0, 0);
        assert_eq!(s1, 1);
        assert_eq!(
            frame.choose_backing(),
            SpillBacking::FunctionArray { dwords: 8 }
        );

        frame.record_access(2048, 4);
        assert!(matches!(
            frame.choose_backing(),
            SpillBacking::BdaScratch { .. }
        ));
    }
}
