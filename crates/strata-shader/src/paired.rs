//! Paired-lane bitcode emitter for Wave64-on-Wave32 folding.
//!
//! Emits dual-lane `(lo32, hi32)` SSA/bitcode instructions so each host Wave32
//! lane executes two console Wave64 lanes (`lane` and `lane + 32`) without
//! workgroup barriers for lane-local ALU, ballots, and reductions.
//!
//! Supports:
//! - `STRATA_PAIR_FIRST`: emits paired values directly without staging through
//!   two-wave LDS scratch.
//! - `STRATA_GUARD_LIVENESS`: skips emitting `guard_select` for halves whose
//!   guarded output is provably dead.

use crate::fold::{guard_liveness_enabled, pair_first_enabled};

/// A paired-lane value identifier representing `(lo_lane, hi_lane)` in a folded
/// Wave64-on-Wave32 program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PairedValue {
    pub lo: u32,
    pub hi: u32,
}

/// Bitcode-level paired-lane operation emitted by [`PairedLaneEmitter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairedOp {
    /// Dual-lane constant `(c, c)`.
    ConstU32 { dst: PairedValue, imm: u32 },
    /// Dual-lane binary ALU op (`add`, `mul`, `and`, `or`, `xor`, `fadd`, `fmul`).
    BinAlu {
        op: &'static str,
        dst: PairedValue,
        lhs: PairedValue,
        rhs: PairedValue,
    },
    /// Dual-lane 64-bit ballot: `(WaveActiveBallot(lo), WaveActiveBallot(hi))`
    /// with zero workgroup barriers.
    Ballot64 {
        dst_lo: u32,
        dst_hi: u32,
        pred: PairedValue,
    },
    /// Guarded lane select emitted only when the half is live.
    GuardSelect {
        dst: u32,
        cond: u32,
        when_true: u32,
        when_false: u32,
    },
    /// Workgroup barrier (only emitted when cross-half LDS synchronization is required).
    Barrier,
}

/// Emission telemetry for [`PairedLaneEmitter`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PairedEmitStats {
    pub paired_ops_emitted: usize,
    pub guard_selects_emitted: usize,
    pub guard_selects_elided: usize,
    pub barriers_emitted: usize,
    pub peak_value_id: u32,
}

/// Paired-lane bitcode emitter.
#[derive(Debug, Clone)]
pub struct PairedLaneEmitter {
    next_id: u32,
    ops: Vec<PairedOp>,
    pub pair_first: bool,
    pub guard_liveness: bool,
    pub stats: PairedEmitStats,
}

impl Default for PairedLaneEmitter {
    fn default() -> Self {
        Self::new(pair_first_enabled(), guard_liveness_enabled())
    }
}

impl PairedLaneEmitter {
    pub fn new(pair_first: bool, guard_liveness: bool) -> Self {
        Self {
            next_id: 1,
            ops: Vec::new(),
            pair_first,
            guard_liveness,
            stats: PairedEmitStats::default(),
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        if id > self.stats.peak_value_id {
            self.stats.peak_value_id = id;
        }
        id
    }

    fn alloc_pair(&mut self) -> PairedValue {
        let lo = self.alloc_id();
        let hi = self.alloc_id();
        PairedValue { lo, hi }
    }

    /// Emits a dual-lane constant.
    pub fn emit_const_u32(&mut self, imm: u32) -> PairedValue {
        let dst = self.alloc_pair();
        self.ops.push(PairedOp::ConstU32 { dst, imm });
        self.stats.paired_ops_emitted += 1;
        dst
    }

    /// Emits a dual-lane binary ALU operation.
    pub fn emit_bin_alu(
        &mut self,
        op: &'static str,
        lhs: PairedValue,
        rhs: PairedValue,
    ) -> PairedValue {
        let dst = self.alloc_pair();
        self.ops.push(PairedOp::BinAlu { op, dst, lhs, rhs });
        self.stats.paired_ops_emitted += 1;
        dst
    }

    /// Emits a barrier-free 64-bit ballot across both paired halves.
    pub fn emit_ballot64(&mut self, pred: PairedValue) -> (u32, u32) {
        let dst_lo = self.alloc_id();
        let dst_hi = self.alloc_id();
        self.ops.push(PairedOp::Ballot64 {
            dst_lo,
            dst_hi,
            pred,
        });
        self.stats.paired_ops_emitted += 1;
        (dst_lo, dst_hi)
    }

    /// Emits a `GuardSelect` if `is_live` is true (or if `guard_liveness` is
    /// disabled); otherwise elides it and returns `when_false`.
    pub fn emit_guard_select(
        &mut self,
        cond: u32,
        when_true: u32,
        when_false: u32,
        is_live: bool,
    ) -> u32 {
        if self.guard_liveness && !is_live {
            self.stats.guard_selects_elided += 1;
            return when_false;
        }
        let dst = self.alloc_id();
        self.ops.push(PairedOp::GuardSelect {
            dst,
            cond,
            when_true,
            when_false,
        });
        self.stats.guard_selects_emitted += 1;
        dst
    }

    /// Emits an explicit workgroup barrier.
    pub fn emit_barrier(&mut self) {
        self.ops.push(PairedOp::Barrier);
        self.stats.barriers_emitted += 1;
    }

    /// Returns the emitted paired-lane bitcode stream.
    pub fn ops(&self) -> &[PairedOp] {
        &self.ops
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_emitter_emits_zero_barriers_for_alu_and_ballot() {
        let mut em = PairedLaneEmitter::new(true, true);
        let a = em.emit_const_u32(7);
        let b = em.emit_const_u32(13);
        let sum = em.emit_bin_alu("add", a, b);
        let (lo_mask, hi_mask) = em.emit_ballot64(sum);
        assert_ne!(lo_mask, hi_mask);
        assert_eq!(em.stats.barriers_emitted, 0);
        assert_eq!(em.stats.paired_ops_emitted, 4);
    }

    #[test]
    fn guard_liveness_elides_dead_guard_selects() {
        let mut em = PairedLaneEmitter::new(true, true);
        let a = em.emit_const_u32(1);
        let b = em.emit_const_u32(2);
        let kept = em.emit_guard_select(a.lo, a.hi, b.hi, true);
        let elided = em.emit_guard_select(a.lo, a.hi, b.hi, false);
        assert_ne!(kept, b.hi);
        assert_eq!(elided, b.hi);
        assert_eq!(em.stats.guard_selects_emitted, 1);
        assert_eq!(em.stats.guard_selects_elided, 1);
    }
}
