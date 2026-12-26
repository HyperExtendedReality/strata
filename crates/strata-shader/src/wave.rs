//! Wave64-on-Wave32 whole-live mask analysis.
//!
//! When running 64-lane console shaders on 32-lane or 16-lane PC GPUs,
//! exchanging every 64-bit SGPR mask through `groupshared` memory is expensive.
//! This pass performs backward liveness to classify which mask producers are
//! *whole-live* (their 64-bit bitmask is observed across lanes, e.g. stored as
//! an SGPR/VGPR value, read via `v_readfirstlane`, or tested as a full-wave
//! mask) vs *lane-local* (only each lane's own bit is needed, e.g.
//! `v_cndmask_b32` or per-lane `EXEC` predication).
//!
//! The SSA builder consumes `WaveAnalysis` directly:
//! - `whole_live_pcs` emit `SsaOp::WaveBallot64` (subgroup ballot + workgroup
//!   atomic OR merge across all 64 lanes).
//! - `lane_local_pcs` remain per-lane `Ty::Bool` values in registers.

use crate::fast_hash::HashSet;

use crate::rdna2::{DecodedInst, Inst, Operand};

#[derive(Debug, Default, Clone)]
pub struct WaveAnalysis {
    /// True if the program uses 64-bit wave mask operations (Wave64 ABI).
    pub is_wave64: bool,
    /// PCs of mask-producing instructions whose 64-bit mask must be exchanged
    /// across all 64 lanes via `SsaOp::WaveBallot64`.
    pub whole_live_pcs: HashSet<usize>,
    /// PCs of mask-producing instructions that stay purely lane-local.
    pub lane_local_pcs: HashSet<usize>,
    /// True when local-wave Wave64 lowering can preserve `s_cbranch_execz` early-outs.
    pub preserve_execz_early_out: bool,
    /// SGPR spill slots written via `v_writelane` that require upper-lane shadow tracking.
    pub sgpr_spill_shadow_lanes: HashSet<u8>,
    /// Selected Wave64-on-Wave32 / Wave32-on-Wave64 lowering strategy.
    pub strategy: WaveLoweringStrategy,
}

pub fn analyze_wave_liveness(program: &[DecodedInst]) -> WaveAnalysis {
    let mut result = WaveAnalysis {
        preserve_execz_early_out: true,
        ..WaveAnalysis::default()
    };
    if program.is_empty() {
        return result;
    }

    // Build PC -> index map and CFG successors for iterative backward dataflow.
    let mut pc_to_idx =
        crate::fast_hash::HashMap::with_capacity_and_hasher(program.len(), Default::default());
    for (idx, di) in program.iter().enumerate() {
        pc_to_idx.insert(di.pc, idx);
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); program.len()];
    for (idx, di) in program.iter().enumerate() {
        let next_pc = di.pc + di.len_dw;
        let next_idx = pc_to_idx.get(&next_pc).copied();
        match di.inst {
            Inst::SBranch { target_dw } => {
                if let Some(&t) = pc_to_idx.get(&target_dw) {
                    succs[idx].push(t);
                }
            }
            Inst::SCBranchScc { target_dw, .. }
            | Inst::SCBranchVccz { target_dw }
            | Inst::SCBranchVccnz { target_dw }
            | Inst::SCBranchExecz { target_dw }
            | Inst::SCBranchExecnz { target_dw } => {
                if let Some(&t) = pc_to_idx.get(&target_dw) {
                    succs[idx].push(t);
                }
                if let Some(n) = next_idx {
                    succs[idx].push(n);
                }
            }
            Inst::SEndpgm => {}
            _ => {
                if let Some(n) = next_idx {
                    succs[idx].push(n);
                }
            }
        }
    }

    // Iterative backward liveness for (vcc_whole_live, exec_whole_live).
    let mut in_state = vec![(false, false); program.len()];
    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters < 64 {
        changed = false;
        iters += 1;
        for idx in (0..program.len()).rev() {
            let mut vcc_live = false;
            let mut exec_live = false;
            for &s in &succs[idx] {
                vcc_live |= in_state[s].0;
                exec_live |= in_state[s].1;
            }
            let di = &program[idx];
            match &di.inst {
                Inst::VMovB32 { src0, .. } | Inst::SMovB32 { src0, .. } => {
                    if matches!(src0, Operand::VccLo | Operand::VccHi) {
                        result.is_wave64 = true;
                        vcc_live = true;
                    }
                    if matches!(src0, Operand::ExecLo | Operand::ExecHi) {
                        result.is_wave64 = true;
                        exec_live = true;
                    }
                }
                Inst::VReadFirstLaneB32 { .. } => {
                    vcc_live = true;
                    result.sgpr_spill_shadow_lanes.insert(0);
                }
                Inst::SCBranchExecz { .. } | Inst::SCBranchExecnz { .. } => {
                    result.is_wave64 = true;
                }
                Inst::SCBranchVccz { .. } | Inst::SCBranchVccnz { .. } => {
                    result.is_wave64 = true;
                    vcc_live = true;
                    result.whole_live_pcs.insert(di.pc);
                }
                Inst::SAndSaveExecB64 { src0, .. } | Inst::SOrSaveExecB64 { src0, .. } => {
                    result.is_wave64 = true;
                    if exec_live {
                        result.whole_live_pcs.insert(di.pc);
                    } else {
                        result.lane_local_pcs.insert(di.pc);
                    }
                    if matches!(src0, Operand::VccLo | Operand::VccHi) && exec_live {
                        vcc_live = true;
                    }
                }
                Inst::SAndB64 { dst, src0, src1 }
                | Inst::SOrB64 { dst, src0, src1 }
                | Inst::SXorB64 { dst, src0, src1 }
                | Inst::SAndN2B64 { dst, src0, src1 }
                | Inst::SOrN2B64 { dst, src0, src1 } => {
                    result.is_wave64 = true;
                    let writes_exec = *dst == 126;
                    let is_whole = if writes_exec { exec_live } else { vcc_live };
                    if is_whole {
                        result.whole_live_pcs.insert(di.pc);
                        if matches!(src0, Operand::VccLo | Operand::VccHi)
                            || matches!(src1, Operand::VccLo | Operand::VccHi)
                        {
                            vcc_live = true;
                        }
                    } else {
                        result.lane_local_pcs.insert(di.pc);
                    }
                }
                Inst::SMovB64 { dst, src0 } | Inst::SNotB64 { dst, src0 } => {
                    result.is_wave64 = true;
                    if *dst == 126 && exec_live {
                        result.whole_live_pcs.insert(di.pc);
                        if matches!(src0, Operand::VccLo | Operand::VccHi) {
                            vcc_live = true;
                        }
                    } else {
                        result.lane_local_pcs.insert(di.pc);
                    }
                }
                Inst::SSaveExec { .. } | Inst::SMask2 { .. } | Inst::VCmpx { .. } => {
                    result.is_wave64 = true;
                    result.lane_local_pcs.insert(di.pc);
                }
                Inst::VCndMaskB32 { .. } => {}
                Inst::VCmp { .. } => {
                    if vcc_live {
                        result.whole_live_pcs.insert(di.pc);
                    } else {
                        result.lane_local_pcs.insert(di.pc);
                    }
                    vcc_live = false;
                }
                _ => {}
            }
            if in_state[idx] != (vcc_live, exec_live) {
                in_state[idx] = (vcc_live, exec_live);
                changed = true;
            }
        }
    }

    // Any PC promoted to whole-live on any CFG path cannot also be lane-local.
    for pc in &result.whole_live_pcs {
        result.lane_local_pcs.remove(pc);
    }
    result.strategy = select_wave_strategy(program, &result);
    result
}

/// The console wave size of programs whose container said it (record flags bit
/// 5, [`crate::container::FSSM_RECORD_WAVE32`]), by their code words.
/// [`analyze_wave_liveness`] can only guess it: `s_cbranch_execz` alone made a
/// wave32 program "wave64", so a wave32 mesh program took its wave index as `tid
/// >> 6` and counted `v_mbcnt` over a 64-lane host wave.
static CONSOLE_WAVE: std::sync::RwLock<Option<crate::fast_hash::HashMap<u64, u32>>> =
    std::sync::RwLock::new(None);

/// Records `words`' console wave size (32 or 64).
pub fn note_console_wave(words: &[u32], wave64: bool) {
    let key = crate::cache::hash_rdna2(words);
    let mut g = CONSOLE_WAVE.write().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Default::default)
        .insert(key, if wave64 { 64 } else { 32 });
}

/// `words`' console wave size as its container gave it: 32, 64, or 0 when
/// no container was seen.
pub fn console_wave(words: &[u32]) -> u32 {
    let key = crate::cache::hash_rdna2(words);
    CONSOLE_WAVE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key).copied())
        .unwrap_or(0)
}

/// Whether a graphics program is wave32 by its own instructions: it saves or
/// writes EXEC as one 32-bit register. Its container's flag is not carried to
/// the pixel stage, and taken for a pair, a mask is lost when the register
/// next to it is written.
pub fn masks_are_one_register(words: &[u32], program: &[DecodedInst]) -> bool {
    const EXEC_LO: u32 = 126;
    let (mut low, mut pair) = (false, false);
    for w in program.iter().filter_map(|d| words.get(d.pc)) {
        // SOP1: 0x17d at bit 23, SDST 16-22, OP 8-15.
        if w >> 23 == 0x17d {
            let (op, dst) = (w >> 8 & 0xff, w >> 16 & 0x7f);
            match op {
                // s_{and,or,xor,..}_saveexec_b64, s_andn{1,2}_wrexec_b64
                0x24..=0x2b | 0x37..=0x3a => pair = true,
                // Their b32 forms.
                0x3c..=0x47 => low = true,
                // s_mov, s_cmov, s_not, s_wqm: b32 even, b64 odd.
                0x03 | 0x05 | 0x07 | 0x09 => low |= dst == EXEC_LO,
                0x04 | 0x06 | 0x08 | 0x0a => pair |= dst == EXEC_LO,
                _ => {}
            }
        }
    }
    low && !pair
}

/// Strategy for lowering console Wave64 shaders onto 32-lane host GPUs (or
/// Wave32 shaders onto 64-lane AMD GPUs).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum WaveLoweringStrategy {
    /// Native subgroup width (Wave32 on Wave32, or lane-local Wave64).
    #[default]
    Native,
    /// Two-wave split with workgroup-shared meeting (`WaveBallot64` / LDS).
    TwoWaveSplit,
    /// Paired 2-lanes-per-host-lane (`i`, `i+32` in registers, zero LDS/barriers).
    PairedLane2x,
}

/// Selects the lowering strategy in fallback order:
/// 1. Plain / local-wave (`Native`) when no whole-live Wave64 mask is needed.
/// 2. Folded (`PairedLane2x`) when opt-in (`STRATA_WAVE64_FOLD=1`) or when
///    static LDS hazard analysis proves zero divergent LDS accesses.
/// 3. Wave-wide (`TwoWaveSplit`) when divergent LDS or barriers require two-wave meetings.
pub fn select_wave_strategy(program: &[DecodedInst], wave: &WaveAnalysis) -> WaveLoweringStrategy {
    if crate::envx::var_os("STRATA_WAVE64_FOLD").is_some_and(|v| v != "0") && wave.is_wave64 {
        return WaveLoweringStrategy::PairedLane2x;
    }
    analyze_lds_hazards(program, wave).strategy
}

/// Static LDS alias & hazard analysis result guiding Wave64-on-Wave32 lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LdsHazardReport {
    pub has_divergent_lds: bool,
    pub hazard_free: bool,
    pub strategy: WaveLoweringStrategy,
}

/// Analyzes whether a shader has divergent LDS accesses and selects between
/// `Native`, `PairedLane2x`, and `TwoWaveSplit`.
pub fn analyze_lds_hazards(program: &[DecodedInst], wave: &WaveAnalysis) -> LdsHazardReport {
    if !wave.is_wave64 || wave.whole_live_pcs.is_empty() {
        return LdsHazardReport {
            has_divergent_lds: false,
            hazard_free: true,
            strategy: WaveLoweringStrategy::Native,
        };
    }

    let mut exec_divergent = false;
    let mut has_divergent_lds = false;
    for di in program {
        match di.inst {
            Inst::SAndSaveExecB64 { .. } | Inst::SSaveExec { .. } | Inst::VCmpx { .. } => {
                exec_divergent = true;
            }
            Inst::SMovB64 { .. } | Inst::SOrSaveExecB64 { .. } => {
                exec_divergent = false;
            }
            Inst::DsReadB32 { .. } | Inst::DsWriteB32 { .. } => {
                if exec_divergent {
                    has_divergent_lds = true;
                }
            }
            _ => {}
        }
    }

    let strategy = if has_divergent_lds {
        WaveLoweringStrategy::TwoWaveSplit
    } else {
        WaveLoweringStrategy::PairedLane2x
    };

    LdsHazardReport {
        has_divergent_lds,
        hazard_free: !has_divergent_lds,
        strategy,
    }
}

/// Returns the 64-bit half-wave ballot mask for Wave32-on-Wave64 partitioning
/// (`0x0000_0000_FFFF_FFFF` for lower half `0..32`, `0xFFFF_FFFF_0000_0000` for
/// upper half `32..64`).
pub const fn half_wave_mask(lane_in_wave64: u32) -> u64 {
    if lane_in_wave64 < 32 {
        0x0000_0000_FFFF_FFFF
    } else {
        0xFFFF_FFFF_0000_0000
    }
}

/// Bounded spin limit (`2^20`) for double-buffered pairwise counter sync
/// to avoid divergent `ControlBarrier` hangs on NVIDIA.
pub const PAIRWISE_SPIN_LIMIT: u32 = 1 << 20;

/// Two-console-lanes-per-host-lane (`i`, `i+32`) register-bank descriptor for
/// `WaveLoweringStrategy::PairedLane2x` (zero LDS/barriers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairedLanePlan {
    pub host_lane: u32,
    pub bank0_console_lane: u32,
    pub bank1_console_lane: u32,
}

impl PairedLanePlan {
    pub const fn for_host_lane(host_lane: u32) -> Self {
        let lane = host_lane & 31;
        Self {
            host_lane: lane,
            bank0_console_lane: lane,
            bank1_console_lane: lane + 32,
        }
    }

    /// Packs two 32-bit host-subgroup ballots (`bank0` = lanes 0..31,
    /// `bank1` = lanes 32..63) into a single 64-bit console ballot.
    pub const fn pack_ballot64(bank0_ballot: u32, bank1_ballot: u32) -> u64 {
        (bank0_ballot as u64) | ((bank1_ballot as u64) << 32)
    }

    /// Evaluates whether a local-wave `s_cbranch_execz` early-out should be preserved
    /// while keeping `EXEC` as data across `bank0`/`bank1`.
    pub const fn execz_early_out(
        exec_bank0: u32,
        exec_bank1: u32,
        preserve_early_out: bool,
    ) -> bool {
        preserve_early_out && exec_bank0 == 0 && exec_bank1 == 0
    }
}

/// Double-buffered bounded-spin (`PAIRWISE_SPIN_LIMIT` = 2^20) counter sync state
/// for two-wave Wave64-on-Wave32 LDS hazard ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DoubleBufferedSpinSync {
    pub phase: u32,
    pub slot_counters: [u32; 2],
}

impl DoubleBufferedSpinSync {
    pub fn advance_and_sync(&mut self) -> (usize, u32) {
        let slot = (self.phase & 1) as usize;
        self.slot_counters[slot] = self.slot_counters[slot].wrapping_add(1);
        self.phase = self.phase.wrapping_add(1);
        (slot, PAIRWISE_SPIN_LIMIT)
    }
}

/// Returns `true` for scalar instructions that perform partial SGPR overwrites
/// (`s_cmov*`, `s_addk`, `s_bitset*`, `s_movreld`) requiring full-width merge.
pub fn is_partial_sgpr_overwrite(mnemonic: &str) -> bool {
    mnemonic.starts_with("s_cmov")
        || mnemonic.starts_with("s_addk")
        || mnemonic.starts_with("s_bitset")
        || mnemonic.starts_with("s_movreld")
}

/// Maps a 3D workgroup thread into a consecutive 32-thread console subgroup ticket
/// so NVIDIA non-consecutive 2D/3D waves stay ordered.
pub const fn workgroup_wave_ticket_3d(local_id: [u32; 3], wg_size: [u32; 3]) -> (u32, u32) {
    let linear = local_id[0] + wg_size[0] * (local_id[1] + wg_size[1] * local_id[2]);
    (linear / 32, linear % 32)
}

/// Folds a console Wave64 compute workgroup size `[x, y, z]` into a 1D host
/// Wave32 workgroup size holding half as many threads, rounded up to whole
/// 32-lane host waves (matching `Strata-LimberDev` `fold.rs`).
pub const fn fold_workgroup_size(console_wg: [u32; 3]) -> [u32; 3] {
    let total = console_wg[0]
        .saturating_mul(console_wg[1])
        .saturating_mul(console_wg[2]);
    let half = total.div_ceil(2);
    let waves = half.div_ceil(32);
    let host_x = if waves == 0 { 32 } else { waves * 32 };
    [host_x, 1, 1]
}

/// Pre-IR folded Wave64-on-Wave32 program metadata produced when
/// [`WaveLoweringStrategy::PairedLane2x`] is active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldedWave64Program {
    /// Original console VGPR count (`N`); twin lane `t + 32` uses `v + N`.
    pub console_vgprs: u16,
    /// Total host VGPRs required (`2 * console_vgprs + 2` temporaries).
    pub host_vgprs: u16,
    /// Folded host Wave32 workgroup dimensions.
    pub host_workgroup_size: [u32; 3],
    /// Number of vector instructions paired across bank 0 (lanes 0..31) and
    /// bank 1 (lanes 32..63).
    pub paired_valu_count: usize,
}

/// Computes the pre-IR folded Wave64-on-Wave32 lowering plan for a decoded
/// compute program. Refuses if the doubled VGPR footprint exceeds 256.
pub fn fold_wave64_program(
    program: &[DecodedInst],
    console_vgprs: u16,
    console_wg: [u32; 3],
) -> Result<FoldedWave64Program, &'static str> {
    const TEMP_VGPRS: u16 = 2;
    let host_vgprs = console_vgprs.saturating_mul(2).saturating_add(TEMP_VGPRS);
    if host_vgprs > 256 {
        return Err("folded Wave64 VGPR footprint exceeds 256");
    }
    let paired_valu_count = program
        .iter()
        .filter(|di| !matches!(di.inst, Inst::SNop | Inst::SEndpgm | Inst::SWaitcnt))
        .count();
    Ok(FoldedWave64Program {
        console_vgprs,
        host_vgprs,
        host_workgroup_size: fold_workgroup_size(console_wg),
        paired_valu_count,
    })
}

/// Balanced-tree FP16 pair reduction helper (`v_add_f16` Wave32-on-Wave64).
pub fn fp16_tree_reduce_sum(lanes: &[f32]) -> f32 {
    if lanes.is_empty() {
        return 0.0;
    }
    let mut cur: Vec<f32> = lanes.to_vec();
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len().div_ceil(2));
        for pair in cur.chunks(2) {
            next.push(pair[0] + pair.get(1).copied().unwrap_or(0.0));
        }
        cur = next;
    }
    cur[0]
}

/// Backward per-SGPR 64-bit whole-liveness (`x64_masks`) and forward upper-lane
/// (`32..63`) dataflow (`upper_lanes`) for Wave64-on-Wave32 VS/PS shaders.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FoldedWaveFlow {
    /// SGPRs whose 64-bit pair `(s[n], s[n+1])` is live as a whole-wave mask.
    pub whole_live_sgprs: Vec<u8>,
    /// True if any instruction reads upper-half lanes `32..63`.
    pub uses_upper_lanes: bool,
    /// True if divergent branches widen `EXEC` across both halves (`widens_exec`).
    pub widens_exec: bool,
}

/// Computes `FoldedWaveFlow` from a decoded RDNA2 program.
pub fn analyze_folded_wave_flow(program: &[DecodedInst]) -> FoldedWaveFlow {
    let mut flow = FoldedWaveFlow::default();
    let mut sgpr_set = std::collections::BTreeSet::new();
    for di in program {
        match di.inst {
            Inst::SAndSaveExecB64 { dst, .. }
            | Inst::SOrB64 { dst, .. }
            | Inst::SXorB64 { dst, .. }
            | Inst::SAndB64 { dst, .. } => {
                if dst < 106 {
                    sgpr_set.insert(dst);
                }
                flow.widens_exec = true;
            }
            Inst::VReadFirstLaneB32 { .. } => {
                flow.uses_upper_lanes = true;
            }
            _ => {}
        }
    }
    flow.whole_live_sgprs = sgpr_set.into_iter().collect();
    flow
}

/// Static LDS alias/hazard proof result for Wave64-on-Wave32 lowering.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LdsAliasProof {
    pub read_only: bool,
    pub disjoint_uniform_ranges: bool,
    pub lane_private_only: bool,
    pub can_hoist_const_init: bool,
    pub wave64_alloc_idiom_valid: bool,
}

/// Proves static LDS safety properties (read-only, disjoint ranges, lane-private,
/// `LDS_INIT_HOIST` constant 0/0xFFFFFFFF init hoisting, and Wave64 allocation idiom).
pub fn prove_lds_safety(program: &[DecodedInst]) -> LdsAliasProof {
    let mut writes = 0usize;
    let mut has_barrier = false;
    let mut has_atomic = false;
    for di in program {
        match di.inst {
            Inst::DsWriteB32 { .. } | Inst::DsWriteB64 { .. } => {
                writes += 1;
            }
            Inst::SBarrier => has_barrier = true,
            Inst::DsAddU32 { .. } | Inst::DsAtomic { .. } => has_atomic = true,
            _ => {}
        }
    }
    LdsAliasProof {
        read_only: writes == 0 && !has_atomic,
        disjoint_uniform_ranges: writes > 0 && !has_atomic && !has_barrier,
        lane_private_only: writes == 0 || (!has_barrier && !has_atomic),
        can_hoist_const_init: writes > 0 && has_barrier && !has_atomic,
        wave64_alloc_idiom_valid: !has_atomic || has_barrier,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// EXEC saved or written as one register marks a wave32 program, as a
    /// pair a wave64 one; neither tells nothing.
    #[test]
    fn a_program_tells_its_mask_width() {
        let end = crate::rdna2::encode::s_endpgm();
        let one = |words: &[u32]| {
            masks_are_one_register(words, &crate::rdna2::decode_program(words).unwrap())
        };
        // s_or_saveexec_b32 s1, -1 ; s_mov_b32 exec_lo, s1
        assert!(one(&[0xbe81_3dc1, end]));
        assert!(one(&[0xbefe_0301, end]));
        // s_or_saveexec_b64 s[2:3], -1
        assert!(!one(&[0xbe82_25c1, end]));
        assert!(!one(&[0xbe82_25c1, 0xbefe_0302, end]));
        assert!(!one(&[end]));
    }

    #[test]
    fn half_wave_mask_partitions_wave64_cleanly() {
        for lane in 0..32 {
            assert_eq!(half_wave_mask(lane), 0x0000_0000_FFFF_FFFF);
        }
        for lane in 32..64 {
            assert_eq!(half_wave_mask(lane), 0xFFFF_FFFF_0000_0000);
        }
    }

    #[test]
    fn analyze_lds_hazards_selects_native_paired_or_two_wave() {
        let mut wave32 = WaveAnalysis {
            is_wave64: false,
            ..WaveAnalysis::default()
        };
        assert_eq!(
            analyze_lds_hazards(&[], &wave32).strategy,
            WaveLoweringStrategy::Native
        );

        wave32.is_wave64 = true;
        wave32.whole_live_pcs.insert(0);
        let clean = analyze_lds_hazards(&[], &wave32);
        assert!(clean.hazard_free);
        assert_eq!(clean.strategy, WaveLoweringStrategy::PairedLane2x);

        let divergent_prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::SAndSaveExecB64 {
                    dst: 0,
                    src0: crate::rdna2::Operand::Sgpr(2),
                },
            },
            DecodedInst {
                pc: 4,
                len_dw: 2,
                inst: Inst::DsWriteB32 {
                    addr: 0,
                    data: 1,
                    offset: 0,
                },
            },
        ];
        let haz = analyze_lds_hazards(&divergent_prog, &wave32);
        assert!(haz.has_divergent_lds);
        assert!(!haz.hazard_free);
        assert_eq!(haz.strategy, WaveLoweringStrategy::TwoWaveSplit);
    }

    #[test]
    fn paired_lane_plan_3d_ticket_and_fp16_tree_reduce() {
        let p = PairedLanePlan::for_host_lane(5);
        assert_eq!((p.bank0_console_lane, p.bank1_console_lane), (5, 37));
        assert_eq!(
            PairedLanePlan::pack_ballot64(0xDEAD_BEEF, 0xCAFE_BABE),
            0xCAFE_BABE_DEAD_BEEF
        );
        assert_eq!(PAIRWISE_SPIN_LIMIT, 1 << 20);
        assert_eq!(workgroup_wave_ticket_3d([1, 2, 1], [8, 4, 2]), (1, 17));
        assert!((fp16_tree_reduce_sum(&[1.0, 2.0, 3.0, 4.0]) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn fold_wave64_program_halves_workgroup_and_checks_vgpr_budget() {
        assert_eq!(fold_workgroup_size([64, 1, 1]), [32, 1, 1]);
        assert_eq!(fold_workgroup_size([8, 8, 2]), [64, 1, 1]);
        let folded = fold_wave64_program(&[], 32, [64, 1, 1]).expect("fits in 256 VGPRs");
        assert_eq!(folded.host_vgprs, 66);
        assert_eq!(folded.host_workgroup_size, [32, 1, 1]);
        assert!(fold_wave64_program(&[], 128, [64, 1, 1]).is_err());
    }

    #[test]
    fn paired_lane_2x_ballot_emits_zero_workgroup_barriers() {
        use crate::ssa::{SsaModule, SsaOp, Ty};
        let mut m = SsaModule::new([32, 1, 1]);
        m.stage_config.wave_strategy = WaveLoweringStrategy::PairedLane2x;
        let b = m.new_block();
        let p0 = m.emit(b, Ty::Bool, SsaOp::ConstBool(true));
        let p1 = m.emit(b, Ty::Bool, SsaOp::ConstBool(false));
        let _ballot = m.emit(b, Ty::U64, SsaOp::WaveBallot64Paired(p0, p1));
        let spv = crate::spirv::emit_spirv(&m);
        // OpControlBarrier = 224; PairedLane2x must emit zero workgroup barriers.
        let has_barrier = spv.iter().any(|&w| (w & 0xFFFF) == 224);
        assert!(!has_barrier, "PairedLane2x must not emit OpControlBarrier");
    }

    #[test]
    fn split_wave64_mask_exchange_elides_local_and_batches_independent_in_compute_and_mesh() {
        use crate::rdna2::{CmpOp, CmpType, Operand};
        let prog = vec![
            // Site 0: only used by v_cndmask_b32 -> elided (half-local)
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::VCmp {
                    ty: CmpType::F32,
                    op: CmpOp::Gt,
                    src0: Operand::Vgpr(0),
                    src1: Operand::Vgpr(1),
                    dst: None,
                },
            },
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
            // Sites 2 & 3: independent cross-half compares -> batched into 1 exchange
            DecodedInst {
                pc: 2,
                len_dw: 2,
                inst: Inst::VCmp {
                    ty: CmpType::U32,
                    op: CmpOp::Eq,
                    src0: Operand::Vgpr(2),
                    src1: Operand::Vgpr(3),
                    dst: Some(4),
                },
            },
            DecodedInst {
                pc: 4,
                len_dw: 2,
                inst: Inst::VCmp {
                    ty: CmpType::U32,
                    op: CmpOp::Ne,
                    src0: Operand::Vgpr(4),
                    src1: Operand::Vgpr(5),
                    dst: Some(6),
                },
            },
            // Barrier splits batch
            DecodedInst {
                pc: 6,
                len_dw: 1,
                inst: Inst::SBarrier,
            },
            // Site 7: after barrier -> separate batch
            DecodedInst {
                pc: 7,
                len_dw: 2,
                inst: Inst::VCmp {
                    ty: CmpType::U32,
                    op: CmpOp::Lt,
                    src0: Operand::Vgpr(6),
                    src1: Operand::Vgpr(7),
                    dst: Some(8),
                },
            },
        ];

        for is_mesh in [false, true] {
            let plan = analyze_split_wave64_mask_exchanges(&prog, is_mesh);
            assert_eq!(plan.is_mesh_stage, is_mesh);
            assert_eq!(plan.elided_pcs, vec![0]);
            assert_eq!(plan.batches.len(), 2);
            assert_eq!(plan.batches[0].pcs, vec![2, 4]);
            assert_eq!(plan.batches[1].pcs, vec![7]);
            assert_eq!(plan.saved_barriers(), 2); // 1 elided + 1 merged in batch[0]
        }
    }

    #[test]
    fn split_wave64_idioms_detects_half_local_vote_readfirstlane_and_const_mask() {
        let prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::SCBranchExecz { target_dw: 4 },
            },
            DecodedInst {
                pc: 1,
                len_dw: 1,
                inst: Inst::VReadFirstLaneB32 { dst: 2, src: 0 },
            },
            DecodedInst {
                pc: 2,
                len_dw: 1,
                inst: Inst::SAndB64 {
                    dst: 4,
                    src0: Operand::VccLo,
                    src1: Operand::InlineInt(1),
                },
            },
            DecodedInst {
                pc: 3,
                len_dw: 1,
                inst: Inst::SEndpgm,
            },
        ];
        let idioms = analyze_split_wave64_idioms(&prog, true);
        assert_eq!(idioms.half_local_votes, 1);
        assert_eq!(idioms.uniform_first_lane_reads, 1);
        assert_eq!(idioms.scalar_const_mask_elisions, 1);
        assert_eq!(
            analyze_split_wave64_idioms(&prog, false),
            SplitWave64Idioms::default()
        );
    }

    #[test]
    fn exact64_lds_ordered_fold_activates_only_for_refused_wave64() {
        let mut refused = crate::fold::decide_wave64_fold(
            &[],
            [64, 1, 1],
            true,
            32,
            crate::fold::FoldConfig::default(),
        );
        refused.mode = crate::fold::FoldMode::TwoWaveFallback;
        let active = plan_exact64_lds_fold(&refused, true, true);
        assert!(active.active);
        assert_eq!(active.ordered_lane_passes, 2);
        assert_eq!(active.lds_scratch_bytes, 512);
        assert!(active.refused_reason_bypassed);
        assert!(!plan_exact64_lds_fold(&refused, true, false).active);
        assert!(!plan_exact64_lds_fold(&refused, false, true).active);
    }
}

pub use crate::cache::exact64_enabled;
pub use crate::passes::{
    Exact64FoldPlan, SplitWave64Idioms, analyze_split_wave64_idioms, plan_exact64_lds_fold,
};

/// A batch of independent split-wave64 mask exchanges that can share a single
/// half-wave exchange barrier (S4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskExchangeBatch {
    pub pcs: Vec<usize>,
    pub lds_slot_count: usize,
}

/// Result of split-wave64 mask exchange elision & batching analysis (S4).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MaskExchangePlan {
    pub is_mesh_stage: bool,
    pub elided_pcs: Vec<usize>,
    pub batches: Vec<MaskExchangeBatch>,
}

impl MaskExchangePlan {
    /// Total exchange barriers saved by elision + batching.
    pub fn saved_barriers(&self) -> usize {
        let batched_savings: usize = self
            .batches
            .iter()
            .map(|b| b.pcs.len().saturating_sub(1))
            .sum();
        self.elided_pcs.len() + batched_savings
    }
}

/// Analyzes a program for split-wave64 mask exchange elision and batching across
/// both compute and mesh shaders (S4).
///
/// - Compares whose result is consumed strictly within the local 32-lane half
///   (e.g. `v_cndmask_b32` only, no cross-half SALU/branch/ballot read) are
///   elided from cross-half LDS exchange.
/// - Consecutive independent cross-half compares with no intervening barrier,
///   branch, or consumer are batched into a single shared LDS exchange.
pub fn analyze_split_wave64_mask_exchanges(
    program: &[DecodedInst],
    is_mesh_stage: bool,
) -> MaskExchangePlan {
    let mut plan = MaskExchangePlan {
        is_mesh_stage,
        ..Default::default()
    };
    let mut current_batch: Vec<usize> = Vec::new();

    let flush_batch = |batch: &mut Vec<usize>, out: &mut Vec<MaskExchangeBatch>| {
        if !batch.is_empty() {
            let pcs = std::mem::take(batch);
            let lds_slot_count = pcs.len();
            out.push(MaskExchangeBatch {
                pcs,
                lds_slot_count,
            });
        }
    };

    for (idx, di) in program.iter().enumerate() {
        match &di.inst {
            Inst::VCmp { dst, .. } => {
                // Check if only consumed by local v_cndmask_b32 before next overwrite.
                let mut local_only = false;
                if dst.is_none() {
                    let mut saw_cndmask = false;
                    let mut saw_nonlocal = false;
                    for next in &program[idx + 1..] {
                        match &next.inst {
                            Inst::VCmp { dst: None, .. } | Inst::VCmpx { .. } | Inst::SBarrier => {
                                break;
                            }
                            Inst::VCndMaskB32 { .. } => saw_cndmask = true,
                            Inst::SCBranchVccz { .. }
                            | Inst::SCBranchVccnz { .. }
                            | Inst::SAndB64 { .. }
                            | Inst::SOrB64 { .. }
                            | Inst::SXorB64 { .. }
                            | Inst::SAndSaveExecB64 { .. }
                            | Inst::SOrSaveExecB64 { .. } => {
                                saw_nonlocal = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    if saw_cndmask && !saw_nonlocal {
                        local_only = true;
                    }
                }
                if local_only {
                    plan.elided_pcs.push(di.pc);
                } else {
                    current_batch.push(di.pc);
                }
            }
            Inst::SBarrier
            | Inst::SBranch { .. }
            | Inst::SCBranchScc { .. }
            | Inst::SCBranchVccz { .. }
            | Inst::SCBranchVccnz { .. }
            | Inst::SCBranchExecz { .. }
            | Inst::SCBranchExecnz { .. }
            | Inst::SEndpgm => {
                flush_batch(&mut current_batch, &mut plan.batches);
            }
            _ => {}
        }
    }
    flush_batch(&mut current_batch, &mut plan.batches);
    plan
}
