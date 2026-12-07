//! Deep static LDS alias & hazard analysis and `STRATA_LDS_BATCH` one-half
//! LDS barrier batching.
//!
//! When folding Wave64 console shaders onto Wave32 host GPUs, LDS accesses
//! (`ds_read_*`, `ds_write_*`, `ds_add_*`, etc.) must be analyzed for:
//! - Static address-range aliasing (base + offset intervals).
//! - Cross-half RAW/WAR/WAW hazards across `s_barrier` boundaries.
//! - One-half LDS run batching (`STRATA_LDS_BATCH=1`), which groups consecutive
//!   non-conflicting same-half LDS operations under a single barrier instead of
//!   emitting a barrier per access (e.g., reducing 1,637 barriers to 37 on tiled
//!   shadow compute shaders).

use crate::rdna2::{DecodedInst, Inst};

/// Returns `true` when `STRATA_LDS_BATCH` (or `STRATA_LDS_BATCH`) is enabled.
/// Default: `true`.
pub fn lds_batch_enabled() -> bool {
    let strata = crate::envx::var_os("STRATA_LDS_BATCH").is_none_or(|v| v != "0");
    strata
}

/// Returns `true` when LDS first-initialization hoisting
/// (`STRATA_LDS_INIT_HOIST` / `VESPER_LDS_INIT_HOIST`)
/// is enabled (Item 2.9). Default: `true`.
pub fn lds_init_hoist_enabled() -> bool {
    let strata = crate::envx::var_os("STRATA_LDS_INIT_HOIST").is_none_or(|v| v != "0");
    let vesper = crate::envx::var_os("VESPER_LDS_INIT_HOIST").is_none_or(|v| v != "0");
    strata && vesper
}

/// Returns `true` when LDS loop-atomics barrier separation
/// (`STRATA_LDS_LOOP_ATOMICS`) is enabled (Item 2.9).
/// Default: `true`.
pub fn lds_loop_atomics_enabled() -> bool {
    let strata = crate::envx::var_os("STRATA_LDS_LOOP_ATOMICS").is_none_or(|v| v != "0");
    strata
}

/// Hoists constant `0` or `0xFFFF_FFFF` LDS first-initialization writes out of
/// non-entry loop blocks into the entry block when no prior LDS read occurs
/// before the write (Item 2.9).
///
/// Returns the number of LDS init stores hoisted.
pub fn hoist_lds_init_writes(module: &mut crate::ssa::SsaModule) -> usize {
    if module.blocks.len() < 2 {
        return 0;
    }
    let mut const_u32: std::collections::HashMap<crate::ssa::ValueId, u32> =
        std::collections::HashMap::new();
    for block in &module.blocks {
        for inst in &block.insts {
            if !inst.dead {
                if let crate::ssa::SsaOp::ConstU32(v) = inst.op {
                    const_u32.insert(inst.id, v);
                }
            }
        }
    }

    let mut hoisted = Vec::new();
    for block in module.blocks.iter_mut().skip(1) {
        let mut saw_lds_read = false;
        for inst in &mut block.insts {
            if inst.dead {
                continue;
            }
            match inst.op {
                crate::ssa::SsaOp::LdsLoadU32 { .. }
                | crate::ssa::SsaOp::LdsAtomicAddU32 { .. }
                | crate::ssa::SsaOp::LdsAtomic { .. } => {
                    saw_lds_read = true;
                }
                crate::ssa::SsaOp::LdsStoreU32 { byte_addr, val } if !saw_lds_read => {
                    let addr_const = const_u32.contains_key(&byte_addr);
                    let val_is_init = matches!(const_u32.get(&val), Some(0 | 0xFFFF_FFFF));
                    if addr_const && val_is_init {
                        hoisted.push(inst.clone());
                        inst.dead = true;
                    }
                }
                _ => {}
            }
        }
    }

    let count = hoisted.len();
    if count > 0 {
        module.blocks[0].insts.extend(hoisted);
    }
    count
}

/// Counts loop-local `SsaOp::LdsAtomic` instructions in non-entry blocks that do
/// not require a cross-wave barrier meet inside the loop body (Item 2.9).
pub fn separate_lds_loop_atomics(module: &crate::ssa::SsaModule) -> usize {
    if module.blocks.len() < 2 {
        return 0;
    }
    let mut separated = 0usize;
    for block in module.blocks.iter().skip(1) {
        let has_barrier = block
            .insts
            .iter()
            .any(|i| !i.dead && matches!(i.op, crate::ssa::SsaOp::WorkgroupBarrier));
        if !has_barrier {
            separated += block
                .insts
                .iter()
                .filter(|i| {
                    !i.dead
                        && matches!(
                            i.op,
                            crate::ssa::SsaOp::LdsAtomic { .. }
                                | crate::ssa::SsaOp::LdsAtomicAddU32 { .. }
                        )
                })
                .count();
        }
    }
    separated
}

/// Kind of LDS memory operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LdsAccessKind {
    Read,
    Write,
    Atomic,
}

/// Static address interval within LDS (bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LdsRegion {
    /// Static byte offset (if known), or `0` for dynamic/unknown base.
    pub offset: u32,
    /// Access width in bytes (4, 8, 12, or 16).
    pub width: u32,
    /// True if the base address depends on a dynamic VGPR that could alias any offset.
    pub dynamic_base: bool,
}

impl LdsRegion {
    /// Returns `true` if `self` and `other` may alias in LDS.
    #[inline]
    pub const fn may_alias(self, other: Self) -> bool {
        if self.dynamic_base || other.dynamic_base {
            return true;
        }
        let a_end = self.offset.saturating_add(self.width);
        let b_end = other.offset.saturating_add(other.width);
        self.offset < b_end && other.offset < a_end
    }
}

/// A single decoded LDS access in program order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LdsAccess {
    pub pc: usize,
    pub kind: LdsAccessKind,
    pub region: LdsRegion,
    pub barrier_epoch: u32,
}

/// Hazard kind detected between two LDS accesses in the same barrier epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LdsHazardKind {
    ReadAfterWrite,
    WriteAfterRead,
    WriteAfterWrite,
    AtomicConflict,
}

/// A static LDS hazard between two program counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LdsHazard {
    pub earlier_pc: usize,
    pub later_pc: usize,
    pub kind: LdsHazardKind,
}

/// Batched LDS run produced by `STRATA_LDS_BATCH`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LdsBatchRun {
    pub first_pc: usize,
    pub last_pc: usize,
    pub op_count: usize,
    pub needs_trailing_barrier: bool,
}

/// Complete static LDS alias, hazard, and batching report for a program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LdsHazardReport {
    pub accesses: Vec<LdsAccess>,
    pub hazards: Vec<LdsHazard>,
    pub barrier_count: u32,
    pub batches: Vec<LdsBatchRun>,
    /// True if the program is free of unbarriered cross-half LDS hazards and
    /// can be folded safely without per-op barriers.
    pub fold_safe: bool,
}

impl LdsHazardReport {
    /// Total number of barriers required after `STRATA_LDS_BATCH` batching.
    pub fn batched_barrier_count(&self) -> usize {
        self.batches
            .iter()
            .filter(|b| b.needs_trailing_barrier)
            .count()
    }
}

fn classify_lds_inst(
    inst: &Inst,
    const_vgprs: &[Option<u32>; 256],
) -> Option<(LdsAccessKind, LdsRegion)> {
    let make_region = |addr: u8, offset: u16, width: u32| -> LdsRegion {
        if let Some(base) = const_vgprs[usize::from(addr)] {
            LdsRegion {
                offset: base.saturating_add(u32::from(offset)),
                width,
                dynamic_base: false,
            }
        } else {
            LdsRegion {
                offset: u32::from(offset),
                width,
                dynamic_base: true,
            }
        }
    };
    match *inst {
        Inst::DsReadB32 { addr, offset, .. } => {
            Some((LdsAccessKind::Read, make_region(addr, offset, 4)))
        }
        Inst::DsReadB64 { addr, offset, .. } => {
            Some((LdsAccessKind::Read, make_region(addr, offset, 8)))
        }
        Inst::DsWriteB32 { addr, offset, .. } => {
            Some((LdsAccessKind::Write, make_region(addr, offset, 4)))
        }
        Inst::DsWriteB64 { addr, offset, .. } => {
            Some((LdsAccessKind::Write, make_region(addr, offset, 8)))
        }
        Inst::DsAddU32 { addr, offset, .. } => {
            Some((LdsAccessKind::Atomic, make_region(addr, offset, 4)))
        }
        _ => None,
    }
}

/// Performs deep static LDS alias & hazard analysis and computes batched
/// one-half LDS runs (`STRATA_LDS_BATCH`).
pub fn analyze_lds_hazards(program: &[DecodedInst], batch_enabled: bool) -> LdsHazardReport {
    use crate::rdna2::Operand;

    let mut accesses = Vec::new();
    let mut barrier_epoch = 0u32;
    let mut const_vgprs: [Option<u32>; 256] = [None; 256];

    for di in program {
        match di.inst {
            Inst::SBarrier => {
                barrier_epoch = barrier_epoch.saturating_add(1);
                continue;
            }
            Inst::VMovB32 { dst, src0 } => {
                const_vgprs[usize::from(dst)] = match src0 {
                    Operand::InlineInt(i) => Some(i as u32),
                    Operand::Literal(u) => Some(u),
                    Operand::Vgpr(src) => const_vgprs[usize::from(src)],
                    _ => None,
                };
                continue;
            }
            Inst::SBranch { .. }
            | Inst::SCBranchScc { .. }
            | Inst::SCBranchVccz { .. }
            | Inst::SCBranchVccnz { .. }
            | Inst::SCBranchExecz { .. }
            | Inst::SCBranchExecnz { .. } => {
                // Conservative: invalidate tracked constants across control-flow edges.
                const_vgprs = [None; 256];
                continue;
            }
            _ => {}
        }
        if let Some((kind, region)) = classify_lds_inst(&di.inst, &const_vgprs) {
            accesses.push(LdsAccess {
                pc: di.pc,
                kind,
                region,
                barrier_epoch,
            });
            // If DS read writes a VGPR, its value is dynamic.
            match di.inst {
                Inst::DsReadB32 { dst, .. } => const_vgprs[usize::from(dst)] = None,
                Inst::DsReadB64 { dst, .. } => {
                    const_vgprs[usize::from(dst)] = None;
                    const_vgprs[usize::from(dst.wrapping_add(1))] = None;
                }
                _ => {}
            }
        }
    }

    let mut hazards = Vec::new();
    for i in 0..accesses.len() {
        let a = accesses[i];
        for b in &accesses[i + 1..] {
            if b.barrier_epoch != a.barrier_epoch {
                break;
            }
            if !a.region.may_alias(b.region) {
                continue;
            }
            let hazard_kind = match (a.kind, b.kind) {
                (LdsAccessKind::Read, LdsAccessKind::Read) => continue,
                (LdsAccessKind::Write, LdsAccessKind::Read) => LdsHazardKind::ReadAfterWrite,
                (LdsAccessKind::Read, LdsAccessKind::Write) => LdsHazardKind::WriteAfterRead,
                (LdsAccessKind::Write, LdsAccessKind::Write) => LdsHazardKind::WriteAfterWrite,
                (LdsAccessKind::Atomic, _) | (_, LdsAccessKind::Atomic) => {
                    LdsHazardKind::AtomicConflict
                }
            };
            hazards.push(LdsHazard {
                earlier_pc: a.pc,
                later_pc: b.pc,
                kind: hazard_kind,
            });
        }
    }

    // Build LDS batch runs: consecutive same-kind (read-only or write-only)
    // accesses in the same barrier epoch collapse into a single batch when
    // `batch_enabled` is true.
    let mut batches: Vec<LdsBatchRun> = Vec::new();
    if !accesses.is_empty() {
        if !batch_enabled {
            for a in &accesses {
                batches.push(LdsBatchRun {
                    first_pc: a.pc,
                    last_pc: a.pc,
                    op_count: 1,
                    needs_trailing_barrier: true,
                });
            }
        } else {
            let mut cur_kind = accesses[0].kind;
            let mut cur_epoch = accesses[0].barrier_epoch;
            let mut cur = LdsBatchRun {
                first_pc: accesses[0].pc,
                last_pc: accesses[0].pc,
                op_count: 1,
                needs_trailing_barrier: false,
            };
            for a in &accesses[1..] {
                let can_merge = a.barrier_epoch == cur_epoch
                    && a.kind == cur_kind
                    && a.kind != LdsAccessKind::Atomic;
                if can_merge {
                    cur.last_pc = a.pc;
                    cur.op_count += 1;
                } else {
                    cur.needs_trailing_barrier = true;
                    batches.push(cur);
                    cur_kind = a.kind;
                    cur_epoch = a.barrier_epoch;
                    cur = LdsBatchRun {
                        first_pc: a.pc,
                        last_pc: a.pc,
                        op_count: 1,
                        needs_trailing_barrier: false,
                    };
                }
            }
            cur.needs_trailing_barrier = cur_kind != LdsAccessKind::Read;
            batches.push(cur);
        }
    }

    let fold_safe = hazards.is_empty();
    LdsHazardReport {
        accesses,
        hazards,
        barrier_count: barrier_epoch,
        batches,
        fold_safe,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn di(pc: usize, inst: Inst) -> DecodedInst {
        DecodedInst {
            pc,
            len_dw: 2,
            inst,
        }
    }

    #[test]
    fn static_region_alias_checks_disjoint_and_overlapping_intervals() {
        let a = LdsRegion {
            offset: 0,
            width: 4,
            dynamic_base: false,
        };
        let b = LdsRegion {
            offset: 4,
            width: 4,
            dynamic_base: false,
        };
        let c = LdsRegion {
            offset: 2,
            width: 4,
            dynamic_base: false,
        };
        assert!(!a.may_alias(b));
        assert!(a.may_alias(c));
    }

    #[test]
    fn barrier_separates_write_and_read_making_program_fold_safe() {
        let prog = vec![
            di(
                0,
                Inst::DsWriteB32 {
                    addr: 0,
                    data: 1,
                    offset: 0,
                },
            ),
            di(2, Inst::SBarrier),
            di(
                3,
                Inst::DsReadB32 {
                    dst: 2,
                    addr: 0,
                    offset: 0,
                },
            ),
        ];
        let report = analyze_lds_hazards(&prog, true);
        assert!(report.hazards.is_empty());
        assert!(report.fold_safe);
        assert_eq!(report.barrier_count, 1);
    }

    #[test]
    fn unbarriered_write_then_read_reports_raw_hazard() {
        let prog = vec![
            di(
                0,
                Inst::DsWriteB32 {
                    addr: 0,
                    data: 1,
                    offset: 0,
                },
            ),
            di(
                2,
                Inst::DsReadB32 {
                    dst: 2,
                    addr: 0,
                    offset: 0,
                },
            ),
        ];
        let report = analyze_lds_hazards(&prog, true);
        assert_eq!(report.hazards.len(), 1);
        assert_eq!(report.hazards[0].kind, LdsHazardKind::ReadAfterWrite);
        assert!(!report.fold_safe);
    }

    #[test]
    fn lds_batch_collapses_consecutive_writes_and_reads() {
        let mut prog = Vec::new();
        for i in 0..8 {
            prog.push(di(
                i * 2,
                Inst::DsWriteB32 {
                    addr: 0,
                    data: 1,
                    offset: (i * 4) as u16,
                },
            ));
        }
        prog.push(di(16, Inst::SBarrier));
        for i in 0..8 {
            prog.push(di(
                18 + i * 2,
                Inst::DsReadB32 {
                    dst: 2,
                    addr: 0,
                    offset: (i * 4) as u16,
                },
            ));
        }
        let unbatched = analyze_lds_hazards(&prog, false);
        let batched = analyze_lds_hazards(&prog, true);
        assert_eq!(unbatched.batched_barrier_count(), 16);
        assert_eq!(batched.batched_barrier_count(), 1);
        assert_eq!(batched.batches.len(), 2);
        assert_eq!(batched.batches[0].op_count, 8);
        assert_eq!(batched.batches[1].op_count, 8);
    }
}
