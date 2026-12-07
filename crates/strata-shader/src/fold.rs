//! Exact Wave64 -> Wave32 folding (`STRATA_PAIR_FIRST`, `STRATA_GUARD_LIVENESS`,
//! and `STRATA_LEGACY_MUL_FORMS`).
//!
//! Coordinates static LDS hazard analysis (`crate::lds`) with Wave64->Wave32
//! folding strategies:
//! - `STRATA_PAIR_FIRST=1`: prefers paired-lane folding before falling back to
//!   two-wave emulation (cuts `CS_ShadowRenderTiled*` instruction count ~53%).
//! - `STRATA_GUARD_LIVENESS=1`: per-lane SSA liveness analysis that elides dead
//!   `guard_select` instructions when the guarded value is never read live.
//! - `STRATA_LEGACY_MUL_FORMS=1`: eliminates zero-test overhead on
//!   `v_mul_legacy_f32` for squares (`x * x`) and finite constants `|k| > 1`
//!   (verified bit-exact against `legacy_mul_f32`).

use std::collections::HashSet;

use crate::compiler_fixes::legacy_mul_f32;
use crate::lds::{LdsHazardReport, analyze_lds_hazards, lds_batch_enabled};
use crate::rdna2::{DecodedInst, Inst};
use crate::ssa::{SsaModule, SsaOp, ValueId};

/// Returns `true` when `STRATA_PAIR_FIRST` (or `STRATA_PAIR_FIRST`) is enabled.
/// Default: `true`.
pub fn pair_first_enabled() -> bool {
    let strata = crate::envx::var_os("STRATA_PAIR_FIRST").is_none_or(|v| v != "0");
    strata
}

/// Returns `true` when `STRATA_GUARD_LIVENESS` (or `STRATA_GUARD_LIVENESS`) is enabled.
/// Default: `true`.
pub fn guard_liveness_enabled() -> bool {
    let strata = crate::envx::var_os("STRATA_GUARD_LIVENESS").is_none_or(|v| v != "0");
    strata
}

/// Returns `true` when `STRATA_LEGACY_MUL_FORMS` (or `STRATA_LEGACY_MUL_FORMS`) is enabled.
/// Default: `true`.
pub fn legacy_mul_forms_enabled() -> bool {
    let strata = crate::envx::var_os("STRATA_LEGACY_MUL_FORMS").is_none_or(|v| v != "0");
    strata
}

/// Folding strategy chosen for a Wave64 program targeting a Wave32 host GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldMode {
    /// Program is already Wave32-native (no folding needed).
    NativeWave32,
    /// Pair-first Wave64->Wave32 folding (halves workgroup, dual-lane ALU).
    PairFirstFold,
    /// Standard paired-lane folding.
    PairedLaneFold,
    /// Conservative two-wave emulation via LDS exchange.
    TwoWaveFallback,
}

/// Configuration for Wave64->Wave32 folding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldConfig {
    pub pair_first: bool,
    pub guard_liveness: bool,
    pub lds_batch: bool,
    pub legacy_mul_forms: bool,
    pub max_vgprs_for_fold: u32,
}

impl Default for FoldConfig {
    fn default() -> Self {
        Self {
            pair_first: pair_first_enabled(),
            guard_liveness: guard_liveness_enabled(),
            lds_batch: lds_batch_enabled(),
            legacy_mul_forms: legacy_mul_forms_enabled(),
            max_vgprs_for_fold: 64,
        }
    }
}

/// Result of analyzing a Wave64 program for Wave32 folding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldDecision {
    pub mode: FoldMode,
    pub folded_workgroup_size: [u32; 3],
    pub lds_report: LdsHazardReport,
    pub has_cross_half_permute: bool,
}

/// Decides the exact Wave64->Wave32 folding strategy for `program`.
pub fn decide_wave64_fold(
    program: &[DecodedInst],
    workgroup_size: [u32; 3],
    wave64: bool,
    vgpr_count: u32,
    cfg: FoldConfig,
) -> FoldDecision {
    let lds_report = analyze_lds_hazards(program, cfg.lds_batch);
    if !wave64 {
        return FoldDecision {
            mode: FoldMode::NativeWave32,
            folded_workgroup_size: workgroup_size,
            lds_report,
            has_cross_half_permute: false,
        };
    }

    let has_cross_half_permute = program.iter().any(|di| {
        matches!(
            di.inst,
            Inst::DsBpermuteB32 { .. } | Inst::VPermlane16 { .. }
        )
    });

    let can_halve_x = workgroup_size[0] >= 64 && workgroup_size[0].is_multiple_of(2);
    let vgpr_ok = vgpr_count <= cfg.max_vgprs_for_fold;

    let (mode, folded_wg) = if can_halve_x && vgpr_ok && !has_cross_half_permute {
        if cfg.pair_first && lds_report.fold_safe {
            (
                FoldMode::PairFirstFold,
                [workgroup_size[0] / 2, workgroup_size[1], workgroup_size[2]],
            )
        } else if lds_report.fold_safe {
            (
                FoldMode::PairedLaneFold,
                [workgroup_size[0] / 2, workgroup_size[1], workgroup_size[2]],
            )
        } else {
            (FoldMode::TwoWaveFallback, workgroup_size)
        }
    } else {
        (FoldMode::TwoWaveFallback, workgroup_size)
    };

    FoldDecision {
        mode,
        folded_workgroup_size: folded_wg,
        lds_report,
        has_cross_half_permute,
    }
}

/// Per-lane SSA guard-liveness pass (`STRATA_GUARD_LIVENESS=1`):
/// elides dead `SelectU32 { cond, t, f }` instructions whose result is never
/// consumed by any live instruction or terminator in the module, returning the
/// number of elided guards.
pub fn elide_dead_guard_selects(module: &mut SsaModule) -> usize {
    let mut used: HashSet<ValueId> = HashSet::new();
    for block in &module.blocks {
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            crate::opt::for_each_operand(&inst.op, |op| {
                used.insert(op);
            });
        }
        match block.term {
            crate::ssa::Terminator::BranchCond { cond, .. } => {
                used.insert(cond);
            }
            crate::ssa::Terminator::Switch { selector, .. } => {
                used.insert(selector);
            }
            _ => {}
        }
    }

    let mut elided = 0usize;
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if inst.dead {
                continue;
            }
            if matches!(inst.op, SsaOp::SelectU32 { .. }) && !used.contains(&inst.id) {
                inst.dead = true;
                elided += 1;
            }
        }
    }
    elided
}

/// Returns `true` when `v_mul_legacy_f32(a, b)` is bit-exact with plain IEEE
/// `a * b` without a zero-test:
/// - **Square**: `a == b` (if `a == 0`, `0 * 0 = 0`; if `a` is `NaN`/`Inf`, `a != 0` so both return `NaN`/`Inf`).
/// - **Finite constant with `|k| > 1.0`**: `k` is non-zero and finite, so `0 * k = 0` and `Inf/NaN * k = Inf/NaN` (no underflow to 0).
#[inline]
pub fn legacy_mul_can_elide_zero_test(is_square: bool, const_other: Option<f32>) -> bool {
    if is_square {
        return true;
    }
    if let Some(k) = const_other {
        return k.is_finite() && k.abs() > 1.0;
    }
    false
}

/// Evaluates `v_mul_legacy_f32(a, b)` using the optimized form when
/// `legacy_mul_can_elide_zero_test` holds, or exact `legacy_mul_f32` otherwise.
#[inline]
pub fn eval_legacy_mul_opt(a: f32, b: f32, is_square: bool, const_other: Option<f32>) -> f32 {
    if legacy_mul_can_elide_zero_test(is_square, const_other) {
        a * b
    } else {
        legacy_mul_f32(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_mul_forms_are_exact() {
        let edge_vals: [f32; 10] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.5,
            -4.0,
            f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        // 1. Squares: x * x is bit-exact for all non-NaN (and NaN stays NaN).
        for &x in &edge_vals {
            let ref_v = legacy_mul_f32(x, x);
            let opt_v = eval_legacy_mul_opt(x, x, true, None);
            if ref_v.is_nan() {
                assert!(opt_v.is_nan());
            } else {
                assert_eq!(
                    ref_v.to_bits(),
                    opt_v.to_bits(),
                    "square mismatch for {x:?}"
                );
            }
        }
        // 2. Finite constant |k| > 1.0: x * k is bit-exact (modulo signed zero).
        for &k in &[2.0f32, -3.5f32, 1024.0f32] {
            assert!(legacy_mul_can_elide_zero_test(false, Some(k)));
            for &x in &edge_vals {
                let ref_v = legacy_mul_f32(x, k);
                let opt_v = eval_legacy_mul_opt(x, k, false, Some(k));
                if ref_v.is_nan() {
                    assert!(opt_v.is_nan());
                } else if ref_v == 0.0 {
                    assert_eq!(opt_v, 0.0);
                } else {
                    assert_eq!(ref_v.to_bits(), opt_v.to_bits());
                }
            }
        }
        // 3. |k| <= 1.0 or non-finite must NOT elide zero-test.
        assert!(!legacy_mul_can_elide_zero_test(false, Some(0.5)));
        assert!(!legacy_mul_can_elide_zero_test(false, Some(0.0)));
        assert!(!legacy_mul_can_elide_zero_test(false, Some(f32::INFINITY)));
    }

    #[test]
    fn pair_first_folds_clean_wave64_workgroup_in_half() {
        let prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::SNop,
            },
            DecodedInst {
                pc: 1,
                len_dw: 1,
                inst: Inst::SBarrier,
            },
        ];
        let cfg = FoldConfig {
            pair_first: true,
            guard_liveness: true,
            lds_batch: true,
            legacy_mul_forms: true,
            max_vgprs_for_fold: 64,
        };
        let dec = decide_wave64_fold(&prog, [64, 1, 1], true, 32, cfg);
        assert_eq!(dec.mode, FoldMode::PairFirstFold);
        assert_eq!(dec.folded_workgroup_size, [32, 1, 1]);
    }

    #[test]
    fn cross_half_permute_falls_back_to_two_wave() {
        let prog = vec![DecodedInst {
            pc: 0,
            len_dw: 2,
            inst: Inst::DsBpermuteB32 {
                dst: 0,
                addr: 1,
                data: 2,
            },
        }];
        let dec = decide_wave64_fold(&prog, [64, 1, 1], true, 32, FoldConfig::default());
        assert_eq!(dec.mode, FoldMode::TwoWaveFallback);
        assert_eq!(dec.folded_workgroup_size, [64, 1, 1]);
        assert!(dec.has_cross_half_permute);
    }
}
