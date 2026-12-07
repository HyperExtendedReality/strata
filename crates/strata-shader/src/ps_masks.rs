//! Direct pixel-shader compare mask analysis.
//!
//! On console hardware, pixel-shader compare masks include helper lanes' bits.
//! Rebuilding full 2x2 quad ballots for every `v_cmp_*` is expensive (4 ballots
//! + up to 8 quad reads per compare). Most pixel-shader compares only need:
//! - [`PsMaskKind::OwnBit`]: only the current lane's bit (e.g. `v_cndmask_b32`).
//! - [`PsMaskKind::CondExecOrZero`]: `cond ? EXEC : 0` (predicated `EXEC` narrowing).
//! - [`PsMaskKind::BallotOrOwn`]: `WaveActiveBallot(c) | own_bit` (bitwise SALU
//!   only, no cross-lane reads while `EXEC` carries the mask).
//! - [`PsMaskKind::FullQuadBallot`]: full quad reconstruction required (e.g.
//!   cross-lane `ds_swizzle`, `v_permlane16`, `v_readfirstlane`, or non-bitwise SALU).

use std::collections::BTreeMap;

use crate::rdna2::{DecodedInst, Inst, Operand};

/// Lowering strategy for a pixel-shader compare mask site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsMaskKind {
    /// Only the lane's own boolean bit is observed (`v_cndmask_b32`).
    OwnBit,
    /// `cond ? EXEC : 0` suffices (pure `s_and_saveexec_b64` / `execz` narrowing).
    CondExecOrZero,
    /// `WaveActiveBallot(cond) | (1 << lane)` suffices (bitwise SALU only).
    BallotOrOwn,
    /// Full 2x2 quad ballot reconstruction is required.
    FullQuadBallot,
}

/// Per-PC classification of pixel-shader compare sites.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PsMaskAnalysis {
    pub sites: BTreeMap<usize, PsMaskKind>,
}

impl PsMaskAnalysis {
    /// Returns the number of compare sites that avoided full quad ballot reconstruction.
    pub fn simplified_count(&self) -> usize {
        self.sites
            .values()
            .filter(|&&k| k != PsMaskKind::FullQuadBallot)
            .count()
    }
}

fn is_cross_lane(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::VReadFirstLaneB32 { .. }
            | Inst::VPermlane16 { .. }
            | Inst::DsSwizzleB32 { .. }
            | Inst::DsBpermuteB32 { .. }
    )
}

fn operand_matches_mask(op: &Operand, dst: Option<u8>, wave64: bool) -> bool {
    match dst {
        None => {
            if wave64 {
                matches!(op, Operand::VccLo | Operand::VccHi)
            } else {
                matches!(op, Operand::VccLo)
            }
        }
        Some(base) => match *op {
            Operand::Sgpr(s) => s == base || (wave64 && s == base.saturating_add(1)),
            _ => false,
        },
    }
}

fn reads_mask(inst: &Inst, dst: Option<u8>, wave64: bool) -> bool {
    match inst {
        Inst::VCndMaskB32 { .. } | Inst::SCBranchVccz { .. } | Inst::SCBranchVccnz { .. } => {
            dst.is_none()
        }
        Inst::SAndSaveExecB64 { src0, .. }
        | Inst::SOrSaveExecB64 { src0, .. }
        | Inst::SMovB32 { src0, .. }
        | Inst::VMovB32 { src0, .. } => operand_matches_mask(src0, dst, wave64),
        Inst::SAndB64 { src0, src1, .. }
        | Inst::SOrB64 { src0, src1, .. }
        | Inst::SXorB64 { src0, src1, .. }
        | Inst::SAndN2B64 { src0, src1, .. } => {
            operand_matches_mask(src0, dst, wave64) || operand_matches_mask(src1, dst, wave64)
        }
        _ => false,
    }
}

/// Returns true if `inst` overwrites the mask register(s) for the active wave width.
fn overwrites_mask(inst: &Inst, dst: Option<u8>, wave64: bool) -> bool {
    match inst {
        Inst::VCmp { dst: next_dst, .. } => *next_dst == dst,
        Inst::VCmpx { .. } => false,
        Inst::SMovB32 { dst: s, .. } => match dst {
            Some(base) => *s == base || (wave64 && *s == base.saturating_add(1)),
            None => false,
        },
        _ => false,
    }
}

/// Classifies every `v_cmp_*` / `v_cmpx_*` site in a pixel shader program (Wave64 default).
pub fn analyze_ps_compare_masks(program: &[DecodedInst]) -> PsMaskAnalysis {
    analyze_ps_compare_masks_with_wave(program, true)
}

/// Classifies every `v_cmp_*` / `v_cmpx_*` site in a pixel shader program,
/// respecting Wave32 (1-SGPR mask: `vcc_lo` or `s[d]`) vs Wave64 (2-SGPR mask:
/// `vcc_lo:vcc_hi` or `s[d:d+1]`) register widths so Wave32 compares do not
/// falsely alias or clobber neighbor SGPRs.
pub fn analyze_ps_compare_masks_with_wave(program: &[DecodedInst], wave64: bool) -> PsMaskAnalysis {
    let mut analysis = PsMaskAnalysis::default();

    for (idx, di) in program.iter().enumerate() {
        let cmp_dst = match di.inst {
            Inst::VCmp { dst, .. } => dst,
            Inst::VCmpx { .. } => None,
            _ => continue,
        };
        let writes_exec = matches!(di.inst, Inst::VCmpx { .. });
        let mut saw_cndmask = false;
        let mut saw_saveexec = writes_exec;
        let mut saw_bitwise = false;
        let mut needs_full_quad = false;
        let mut exec_tainted = writes_exec;

        for next in &program[idx + 1..] {
            if overwrites_mask(&next.inst, cmp_dst, wave64) {
                break;
            }
            if exec_tainted && is_cross_lane(&next.inst) {
                needs_full_quad = true;
                break;
            }
            if !reads_mask(&next.inst, cmp_dst, wave64) {
                continue;
            }
            match &next.inst {
                Inst::VCndMaskB32 { .. } => saw_cndmask = true,
                Inst::SAndSaveExecB64 { .. } | Inst::SOrSaveExecB64 { .. } => {
                    saw_saveexec = true;
                    exec_tainted = true;
                }
                Inst::SAndB64 { .. }
                | Inst::SOrB64 { .. }
                | Inst::SXorB64 { .. }
                | Inst::SAndN2B64 { .. } => {
                    saw_bitwise = true;
                }
                Inst::SCBranchVccz { .. }
                | Inst::SCBranchVccnz { .. }
                | Inst::VMovB32 { .. }
                | Inst::SMovB32 { .. } => {
                    needs_full_quad = true;
                    break;
                }
                _ => {
                    needs_full_quad = true;
                    break;
                }
            }
        }

        let kind = if needs_full_quad {
            PsMaskKind::FullQuadBallot
        } else if saw_bitwise {
            PsMaskKind::BallotOrOwn
        } else if saw_saveexec && !saw_cndmask {
            PsMaskKind::CondExecOrZero
        } else {
            PsMaskKind::OwnBit
        };
        analysis.sites.insert(di.pc, kind);
    }

    analysis
}

/// Returns `true` when 32-lane pixel shader half-wave execution on 64-lane
/// hardware (`STRATA_PS_HALVES`) is enabled (Item 2.11).
/// Default: `true`.
pub fn ps_halves_enabled() -> bool {
    let strata = crate::envx::var_os("STRATA_PS_HALVES").is_none_or(|v| v != "0");
    strata
}

/// Execution plan for 32-lane pixel shader half-wave lowering on 64-lane AMD
/// hardware (`STRATA_PS_HALVES`, Item 2.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsHalfWavePlan {
    /// True when the pixel shader should run in two 32-lane half-waves.
    pub half_waves: bool,
    /// Number of lanes per half-wave (32 when `half_waves` is true, else 64 or 32).
    pub lanes_per_half: u32,
    /// True when cross-half permutes prevent independent half-wave execution.
    pub has_cross_half_permute: bool,
}

/// Computes the 32-lane half-wave execution plan for a pixel shader (Item 2.11).
pub fn plan_ps_half_waves(decoded: &[DecodedInst], wave64: bool) -> PsHalfWavePlan {
    let has_cross_half_permute = decoded.iter().any(|di| {
        matches!(
            di.inst,
            Inst::DsBpermuteB32 { .. } | Inst::VPermlane16 { .. }
        )
    });
    let half_waves = ps_halves_enabled() && !wave64 && !has_cross_half_permute;
    PsHalfWavePlan {
        half_waves,
        lanes_per_half: if half_waves || !wave64 { 32 } else { 64 },
        has_cross_half_permute,
    }
}

pub use crate::passes::{
    SampledMarkEarlyZReport, guard_inactive_pixel_quad_reads, restore_early_z_on_sampled_mark_ps,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2::{CmpOp, CmpType};

    fn cmp_inst(pc: usize) -> DecodedInst {
        DecodedInst {
            pc,
            len_dw: 1,
            inst: Inst::VCmp {
                ty: CmpType::F32,
                op: CmpOp::Gt,
                src0: Operand::Vgpr(0),
                src1: Operand::Vgpr(1),
                dst: None,
            },
        }
    }

    #[test]
    fn classifies_own_bit_cond_exec_ballot_or_own_and_full_quad() {
        let prog = vec![
            // Site 0: consumed only by v_cndmask_b32 -> OwnBit
            cmp_inst(0),
            DecodedInst {
                pc: 1,
                len_dw: 1,
                inst: Inst::VCndMaskB32 {
                    dst: 2,
                    src0: Operand::Vgpr(0),
                    src1: Operand::Vgpr(1),
                    mask_src: None,
                },
            },
            // Site 2: consumed only by s_and_saveexec_b64 -> CondExecOrZero
            cmp_inst(2),
            DecodedInst {
                pc: 3,
                len_dw: 1,
                inst: Inst::SAndSaveExecB64 {
                    dst: 4,
                    src0: Operand::VccLo,
                },
            },
            // Site 4: consumed by s_and_b64 -> BallotOrOwn
            cmp_inst(4),
            DecodedInst {
                pc: 5,
                len_dw: 1,
                inst: Inst::SAndB64 {
                    dst: 6,
                    src0: Operand::VccLo,
                    src1: Operand::ExecLo,
                },
            },
            // Site 6: v_cmpx followed by v_readfirstlane_b32 -> FullQuadBallot
            DecodedInst {
                pc: 6,
                len_dw: 1,
                inst: Inst::VCmpx {
                    ty: CmpType::F32,
                    op: CmpOp::Gt,
                    src0: Operand::Vgpr(0),
                    src1: Operand::Vgpr(1),
                },
            },
            DecodedInst {
                pc: 7,
                len_dw: 1,
                inst: Inst::VReadFirstLaneB32 { dst: 8, src: 0 },
            },
        ];

        let res = analyze_ps_compare_masks(&prog);
        assert_eq!(res.sites.get(&0), Some(&PsMaskKind::OwnBit));
        assert_eq!(res.sites.get(&2), Some(&PsMaskKind::CondExecOrZero));
        assert_eq!(res.sites.get(&4), Some(&PsMaskKind::BallotOrOwn));
        assert_eq!(res.sites.get(&6), Some(&PsMaskKind::FullQuadBallot));
        assert_eq!(res.simplified_count(), 3);
    }

    #[test]
    fn wave32_compare_does_not_alias_neighbor_sgpr_or_vcc_hi() {
        let prog = vec![
            // Wave32 compare to VCC (vcc_lo only); subsequent read of vcc_hi must not escalate
            cmp_inst(0),
            DecodedInst {
                pc: 1,
                len_dw: 1,
                inst: Inst::SMovB32 {
                    dst: 10,
                    src0: Operand::VccHi,
                },
            },
            // Wave32 compare to explicit SGPR s4; subsequent read of s5 must not escalate
            DecodedInst {
                pc: 2,
                len_dw: 2,
                inst: Inst::VCmp {
                    ty: CmpType::F32,
                    op: CmpOp::Lt,
                    src0: Operand::Vgpr(0),
                    src1: Operand::Vgpr(1),
                    dst: Some(4),
                },
            },
            DecodedInst {
                pc: 4,
                len_dw: 1,
                inst: Inst::SMovB32 {
                    dst: 11,
                    src0: Operand::Sgpr(5),
                },
            },
        ];

        let w32 = analyze_ps_compare_masks_with_wave(&prog, false);
        assert_eq!(w32.sites.get(&0), Some(&PsMaskKind::OwnBit));
        assert_eq!(w32.sites.get(&2), Some(&PsMaskKind::OwnBit));

        let w64 = analyze_ps_compare_masks_with_wave(&prog, true);
        assert_eq!(w64.sites.get(&0), Some(&PsMaskKind::FullQuadBallot));
        assert_eq!(w64.sites.get(&2), Some(&PsMaskKind::FullQuadBallot));
    }
}
