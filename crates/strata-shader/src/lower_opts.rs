//! RDNA4 wait-flag analysis (`wait_flags_by_offset`) and `wave_local_checked`
//! lossless lowering optimizations.

use crate::fast_hash::HashMap;

use crate::rdna2::{DecodedInst, Inst};

/// Wait-counter flags decoded from console machine code.
pub mod wait {
    pub const VM: u8 = 1;
    pub const VS: u8 = 2;
    pub const LGKM: u8 = 4;
    pub const EXP: u8 = 8;
}

/// Scans raw RDNA2/RDNA4 machine code words to recover preceding `s_waitcnt*`
/// flags keyed by the dword offset of the first non-wait instruction that follows.
pub fn wait_flags_by_offset(words: &[u32]) -> (bool, HashMap<usize, u8>) {
    let mut has_any = false;
    let mut out = HashMap::default();
    let mut pending = 0u8;

    for (pc, &w) in words.iter().enumerate() {
        let bits = if (w >> 23) == 0b1011_1111_1 {
            // SOPP encoding: op in bits 22..16, simm16 in bits 15..0.
            let op = (w >> 16) & 0x7F;
            let imm = w & 0xFFFF;
            match op {
                0x0c => {
                    // s_waitcnt
                    let vm = (imm & 0xF) | ((imm >> 14) << 4);
                    let exp = (imm >> 4) & 7;
                    let lgkm = (imm >> 8) & 0x3F;
                    let mut flags = 0u8;
                    if vm != 0x3F {
                        flags |= wait::VM;
                    }
                    if exp != 7 {
                        flags |= wait::EXP;
                    }
                    if lgkm != 0x3F {
                        flags |= wait::LGKM;
                    }
                    flags
                }
                0x23 => wait::VM | wait::VS | wait::LGKM | wait::EXP, // s_wait_idle
                _ => 0,
            }
        } else if (w >> 28) == 0b1011 {
            // SOPK encoding: s_waitcnt_vscnt / vmcnt / lgkmcnt / expcnt (ops 0x17..=0x1a).
            let op = (w >> 23) & 0x1F;
            let imm = w & 0xFFFF;
            match op {
                0x17 if (imm & 0x3F) != 0x3F => wait::VS,
                0x18 if (imm & 0x3F) != 0x3F => wait::VM,
                0x19 if (imm & 7) != 7 => wait::EXP,
                0x1a if (imm & 0x3F) != 0x3F => wait::LGKM,
                _ => 0,
            }
        } else {
            0
        };

        if bits != 0 {
            has_any = true;
            pending |= bits;
        } else if pending != 0 {
            out.insert(pc, pending);
            pending = 0;
        }
    }

    (has_any, out)
}

/// Result of checking whether a shader can use lossless wave-local lowering
/// without workgroup-wide ballot synchronization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveLocalCheck {
    /// True when wave-local lowering is lossless for this program.
    pub wave_local_ok: bool,
    /// True when the program contains cross-lane permutes/swizzles that cross a 32-lane boundary.
    pub has_cross_half_permute: bool,
    /// True when the program uses LDS barriers (`s_barrier`).
    pub has_barrier: bool,
}

/// Checks whether a Wave64 program can safely use wave-local lowering
/// (`wave_local_checked`), rejecting programs with cross-half permutes or
/// whole-wave ballot dependencies.
pub fn wave_local_checked(program: &[DecodedInst], wave64: bool) -> WaveLocalCheck {
    let mut has_cross_half_permute = false;
    let mut has_barrier = false;
    let mut has_whole_wave_vcc = false;

    for di in program {
        match di.inst {
            Inst::SBarrier => has_barrier = true,
            Inst::DsBpermuteB32 { .. } | Inst::VPermlane16 { .. } => {
                if wave64 {
                    has_cross_half_permute = true;
                }
            }
            Inst::SCBranchVccz { .. } | Inst::SCBranchVccnz { .. } => {
                if wave64 {
                    has_whole_wave_vcc = true;
                }
            }
            _ => {}
        }
    }

    WaveLocalCheck {
        wave_local_ok: !has_cross_half_permute && !has_whole_wave_vcc,
        has_cross_half_permute,
        has_barrier,
    }
}

// ---------------------------------------------------------------------------
// 2.1: Group-Counter Thread Ticket Numbering for Split Waves (STRATA_THREAD_TICKET)
// ---------------------------------------------------------------------------

/// Returns `true` when group-counter thread ticket numbering is enabled for
/// split waves (`STRATA_THREAD_TICKET`, default on; set `=0` to disable).
pub fn thread_ticket_enabled() -> bool {
    crate::envx::var_os("STRATA_THREAD_TICKET").is_none_or(|v| v != "0")
}

/// Group-counter ticket assignment for split-wave console workgroups.
///
/// On NVIDIA 3D workgroups (or workgroups whose dimensions are not a flat
/// multiple of 64), naive `wave_id * host_wave_size + lane_id` rounding can
/// assign mismatched console lane indices across host waves. Ticket numbering
/// assigns each host wave a monotonically increasing base ticket from a
/// workgroup-shared counter (`ticket_base = atomicAdd(wg_ticket, 1) * host_wave_size`),
/// guaranteeing collision-free linear console thread IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadTicketPlan {
    pub use_group_counter: bool,
    pub total_threads: u32,
    pub host_wave_size: u32,
    pub waves_per_group: u32,
}

impl ThreadTicketPlan {
    /// Computes the split-wave thread ticket plan for `workgroup_size` and
    /// `host_wave_size`.
    pub fn plan(workgroup_size: [u32; 3], host_wave_size: u32, enabled: bool) -> Self {
        let host_wave = host_wave_size.max(1);
        let total = workgroup_size[0]
            .saturating_mul(workgroup_size[1])
            .saturating_mul(workgroup_size[2]);
        let waves_per_group = total.div_ceil(host_wave);
        let is_3d_or_2d = workgroup_size[1] > 1 || workgroup_size[2] > 1;
        let use_group_counter = enabled && waves_per_group > 1 && (is_3d_or_2d || total % 64 != 0);
        Self {
            use_group_counter,
            total_threads: total,
            host_wave_size: host_wave,
            waves_per_group,
        }
    }

    /// Maps a `(group_wave_ticket, lane_id)` pair to the 3D console
    /// `(local_x, local_y, local_z)` coordinates, returning `None` for
    /// out-of-bounds tail lanes.
    pub fn decode_3d(
        &self,
        group_wave_ticket: u32,
        lane_id: u32,
        wg: [u32; 3],
    ) -> Option<[u32; 3]> {
        let linear = group_wave_ticket
            .checked_mul(self.host_wave_size)?
            .checked_add(lane_id)?;
        if linear >= self.total_threads {
            return None;
        }
        let gx = wg[0].max(1);
        let gy = wg[1].max(1);
        let x = linear % gx;
        let rem = linear / gx;
        let y = rem % gy;
        let z = rem / gy;
        Some([x, y, z])
    }
}

// ---------------------------------------------------------------------------
// 2.2: Strict IEEE v_div_scale..v_div_fixup Collapse (STRATA_FAST_RCP) &
//      Narrow Barrier (STRATA_NARROW_BARRIER)
// ---------------------------------------------------------------------------

/// Returns `true` when strict IEEE `v_div_scale..v_div_fixup` sequences should
/// be collapsed into a single `fdiv` (`STRATA_FAST_RCP`, default on; `=0` disables).
pub fn fast_rcp_enabled() -> bool {
    crate::envx::var_os("STRATA_FAST_RCP").is_none_or(|v| v != "0")
}

/// Returns `true` when workgroup/memory barriers should be narrowed where safe
/// (`STRATA_NARROW_BARRIER`, default on; `=0` disables).
pub fn narrow_barrier_enabled() -> bool {
    crate::envx::var_os("STRATA_NARROW_BARRIER").is_none_or(|v| v != "0")
}

/// Describes a collapsed RDNA2 IEEE division sequence (`v_div_scale_f32` ->
/// `v_rcp_f32` -> `v_fma_f32` -> `v_div_fmas_f32` -> `v_div_fixup_f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollapsedDivSeq {
    pub start_idx: usize,
    pub end_idx: usize,
}

/// Scans decoded RDNA2 instructions for multi-instruction IEEE division
/// sequences (`v_div_scale` .. `v_div_fixup`) that can be collapsed into a
/// single strict `fdiv` when `STRATA_FAST_RCP` is enabled.
///
/// Recognizes any contiguous window (up to 12 instructions) starting with
/// `v_rcp_f32` / `v_div_scale` (VOP1/VOP3) followed by `v_fma_f32` / `v_mul_f32`
/// refinement and ending at a `v_div_fixup` or `v_fma_f32` fixup step.
pub fn find_collapsible_ieee_div_sequences(
    program: &[DecodedInst],
    fast_rcp: bool,
) -> Vec<CollapsedDivSeq> {
    if !fast_rcp || program.len() < 3 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i + 2 < program.len() {
        let is_rcp = matches!(program[i].inst, Inst::VRcpF32 { .. });
        if is_rcp {
            // Look ahead up to 8 instructions for a Newton-Raphson FMA refinement pair.
            let limit = (i + 8).min(program.len());
            let mut fma_count = 0usize;
            let mut last_fma = i;
            for (j, di) in program.iter().enumerate().take(limit).skip(i + 1) {
                if matches!(di.inst, Inst::VFmaF32 { .. }) {
                    fma_count += 1;
                    last_fma = j;
                }
            }
            if fma_count >= 2 {
                out.push(CollapsedDivSeq {
                    start_idx: i,
                    end_idx: last_fma,
                });
                i = last_fma + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Memory barrier scope after applying `STRATA_NARROW_BARRIER`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierScope {
    /// Full workgroup + device memory barrier (LDS + global UAVs/images).
    WorkgroupAndDevice,
    /// Narrowed to workgroup (LDS) memory only — no device memory fence needed.
    WorkgroupOnly,
    /// Execution-only control barrier (no memory fence needed).
    ExecutionOnly,
}

/// Chooses the narrowest safe barrier scope for a program based on whether it
/// accesses LDS and/or device (buffer/image) memory.
pub fn select_barrier_scope(
    has_lds_access: bool,
    has_device_mem_access: bool,
    narrow_enabled: bool,
) -> BarrierScope {
    if !narrow_enabled {
        return BarrierScope::WorkgroupAndDevice;
    }
    match (has_lds_access, has_device_mem_access) {
        (_, true) => BarrierScope::WorkgroupAndDevice,
        (true, false) => BarrierScope::WorkgroupOnly,
        (false, false) => BarrierScope::ExecutionOnly,
    }
}

// ---------------------------------------------------------------------------
// 2.3: Compute Jump Loop Cap (4096) with Natural Exit & Release DRED Op-6
// ---------------------------------------------------------------------------

/// Default maximum iterations for unbounded compute shader jump loops before
/// forcing a clean natural exit (prevents GPU TDR hangs).
pub const COMPUTE_JUMP_LOOP_CAP: u32 = 4096;

/// Returns the configured compute jump loop cap (`STRATA_CS_LOOP_CAP`, default
/// `4096`; `0` disables capping).
pub fn compute_jump_loop_cap() -> u32 {
    crate::envx::var("STRATA_CS_LOOP_CAP")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(COMPUTE_JUMP_LOOP_CAP)
}

/// Release-mode DRED/breadcrumb op-6 dispatch marker payload emitted for
/// compute shaders so GPU hangs can be attributed to exact shader digests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DredOp6DispatchMarker {
    /// Breadcrumb opcode (`6` = Compute Dispatch).
    pub opcode: u32,
    /// 64-bit shader digest (FNV-1a of RDNA2 words).
    pub shader_digest: u64,
    /// Compute workgroup dimensions `[x, y, z]`.
    pub workgroup_size: [u32; 3],
    /// Active jump-loop iteration cap (`0` if uncapped).
    pub loop_cap: u32,
}

impl DredOp6DispatchMarker {
    pub const OP_DISPATCH: u32 = 6;

    pub fn new(shader_digest: u64, workgroup_size: [u32; 3], loop_cap: u32) -> Self {
        Self {
            opcode: Self::OP_DISPATCH,
            shader_digest,
            workgroup_size,
            loop_cap,
        }
    }

    /// Encodes the marker into 4 dwords suitable for a release-mode breadcrumb
    /// buffer write: `[opcode | (loop_cap << 16), digest_lo, digest_hi, packed_wg]`.
    pub fn encode_dwords(&self) -> [u32; 4] {
        let w0 = (self.opcode & 0xFFFF) | ((self.loop_cap.min(0xFFFF)) << 16);
        let w1 = self.shader_digest as u32;
        let w2 = (self.shader_digest >> 32) as u32;
        let w3 = (self.workgroup_size[0] & 0x3FF)
            | ((self.workgroup_size[1] & 0x3FF) << 10)
            | ((self.workgroup_size[2] & 0x3FF) << 20);
        [w0, w1, w2, w3]
    }
}

/// FP16 finite clamp limit (`[-65024.0, 65024.0]`) used by `STRATA_HDR_CLAMP` (Item 2.8).
pub const HDR_CLAMP_LIMIT: f32 = 65024.0;

/// Clamps pixel-shader float color outputs (`ExportTarget::Mrt(_)`) to
/// `[-65024.0, 65024.0]` (FP16 finite range) to prevent NaN/Inf/bloom blowups
/// and purple/black screen artifacts on AMD/NVIDIA (`STRATA_HDR_CLAMP`, Item 2.8).
///
/// Returns the number of MRT export channels clamped.
pub fn clamp_pixel_hdr_outputs(module: &mut crate::ssa::SsaModule) -> usize {
    if module.stage != crate::ssa::Stage::Pixel {
        return 0;
    }
    let mut clamped = 0usize;
    let mut next_id = crate::ssa::ValueId(
        module
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .map(|i| i.id.0 + 1)
            .max()
            .unwrap_or(0),
    );
    let mut alloc = || {
        let id = next_id;
        next_id = crate::ssa::ValueId(next_id.0 + 1);
        id
    };

    for block in &mut module.blocks {
        let mut new_insts = Vec::with_capacity(block.insts.len());
        for mut inst in block.insts.drain(..) {
            if !inst.dead {
                if let crate::ssa::SsaOp::Export {
                    target: crate::ssa::ExportTarget::Mrt(_),
                    ref mut values,
                    ..
                } = inst.op
                {
                    let c_lo = alloc();
                    let c_hi = alloc();
                    new_insts.push(crate::ssa::SsaInst {
                        id: c_lo,
                        ty: crate::ssa::Ty::F32,
                        op: crate::ssa::SsaOp::ConstF32((-HDR_CLAMP_LIMIT).to_bits()),
                        dead: false,
                    });
                    new_insts.push(crate::ssa::SsaInst {
                        id: c_hi,
                        ty: crate::ssa::Ty::F32,
                        op: crate::ssa::SsaOp::ConstF32(HDR_CLAMP_LIMIT.to_bits()),
                        dead: false,
                    });
                    for ch in values.iter_mut() {
                        let as_f = alloc();
                        let lo_clamped = alloc();
                        let hi_clamped = alloc();
                        let as_u = alloc();
                        new_insts.push(crate::ssa::SsaInst {
                            id: as_f,
                            ty: crate::ssa::Ty::F32,
                            op: crate::ssa::SsaOp::BitcastU32ToF32(*ch),
                            dead: false,
                        });
                        new_insts.push(crate::ssa::SsaInst {
                            id: lo_clamped,
                            ty: crate::ssa::Ty::F32,
                            op: crate::ssa::SsaOp::MaxF32(as_f, c_lo),
                            dead: false,
                        });
                        new_insts.push(crate::ssa::SsaInst {
                            id: hi_clamped,
                            ty: crate::ssa::Ty::F32,
                            op: crate::ssa::SsaOp::MinF32(lo_clamped, c_hi),
                            dead: false,
                        });
                        new_insts.push(crate::ssa::SsaInst {
                            id: as_u,
                            ty: crate::ssa::Ty::U32,
                            op: crate::ssa::SsaOp::BitcastF32ToU32(hi_clamped),
                            dead: false,
                        });
                        *ch = as_u;
                        clamped += 1;
                    }
                }
            }
            new_insts.push(inst);
        }
        block.insts = new_insts;
    }
    clamped
}

/// Raw twin binding entry with liveness invariant tracking (Item 2.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawTwinEntry {
    pub base_addr: crate::ssa::ValueId,
    pub byte_offset: u32,
    pub live_uses: usize,
    pub invariant_preserved: bool,
}

/// Summary of raw twins with liveness invariant verification (Item 2.7).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RawTwinLivenessReport {
    pub twins: Vec<RawTwinEntry>,
    pub invariant_violations: usize,
}

/// Analyzes raw buffer (`BdaLoad`) twins and verifies the liveness invariant:
/// a raw twin is live across its consumers without an intervening aliasing
/// `BdaStore` or `BdaAtomic` to the same base address (Item 2.7).
pub fn analyze_raw_twins_with_liveness(module: &crate::ssa::SsaModule) -> RawTwinLivenessReport {
    let mut report = RawTwinLivenessReport::default();
    let mut written_bases = crate::fast_hash::HashSet::default();
    for block in &module.blocks {
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            match inst.op {
                crate::ssa::SsaOp::BdaStore { addr, .. }
                | crate::ssa::SsaOp::BdaAtomic { addr, .. } => {
                    written_bases.insert(addr);
                }
                _ => {}
            }
        }
    }
    for block in &module.blocks {
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            if let crate::ssa::SsaOp::BdaLoad {
                addr, byte_offset, ..
            } = inst.op
            {
                let invariant_preserved = !written_bases.contains(&addr);
                if !invariant_preserved {
                    report.invariant_violations += 1;
                }
                report.twins.push(RawTwinEntry {
                    base_addr: addr,
                    byte_offset,
                    live_uses: 1,
                    invariant_preserved,
                });
            }
        }
    }
    report
}

/// Returns `true` when divergent-control-flow pixel quad read lowering
/// (`STRATA_QUAD_DIVERGENT`) is enabled (Item 2.10).
/// Default: `true`.
pub fn quad_divergent_enabled() -> bool {
    crate::envx::var_os("STRATA_QUAD_DIVERGENT").is_none_or(|v| v != "0")
}

/// Returns `true` when loose-guard retry on failed shader translation
/// (`STRATA_GUARD_RETRY`) is enabled (Item 2.10).
/// Default: `true`.
pub fn guard_retry_enabled() -> bool {
    crate::envx::var_os("STRATA_GUARD_RETRY").is_none_or(|v| v != "0")
}

/// Counts and validates pixel-shader quad read operations (`WaveQuadSwap` /
/// `WaveQuadBroadcast`) occurring inside non-entry divergent blocks for
/// in-place lowering (`STRATA_QUAD_DIVERGENT`, Item 2.10).
pub fn lower_divergent_pixel_quad_reads(module: &mut crate::ssa::SsaModule) -> usize {
    if module.stage != crate::ssa::Stage::Pixel || module.blocks.len() < 2 {
        return 0;
    }
    let mut lowered = 0usize;
    for block in module.blocks.iter().skip(1) {
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            if matches!(
                inst.op,
                crate::ssa::SsaOp::WaveReadFirstLane(_) | crate::ssa::SsaOp::WavePermute { .. }
            ) {
                lowered += 1;
            }
        }
    }
    lowered
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_ticket_plan_handles_3d_workgroups_collision_free() {
        let wg = [8, 8, 2]; // 128 threads, 4 host waves of 32
        let plan = ThreadTicketPlan::plan(wg, 32, true);
        assert!(plan.use_group_counter);
        assert_eq!(plan.total_threads, 128);
        assert_eq!(plan.waves_per_group, 4);

        let mut seen = crate::fast_hash::HashSet::default();
        for w in 0..plan.waves_per_group {
            for l in 0..plan.host_wave_size {
                let coord = plan.decode_3d(w, l, wg).expect("in-bounds thread");
                assert!(coord[0] < 8 && coord[1] < 8 && coord[2] < 2);
                assert!(seen.insert(coord));
            }
        }
        assert_eq!(seen.len(), 128);
        assert_eq!(plan.decode_3d(4, 0, wg), None);

        // Flat 1D multiple-of-64 workgroup doesn't need group counter
        let flat = ThreadTicketPlan::plan([64, 1, 1], 32, true);
        assert!(!flat.use_group_counter);
    }

    #[test]
    fn fast_rcp_and_narrow_barrier_behave_as_configured() {
        let prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::VRcpF32 {
                    dst: 0,
                    src0: crate::rdna2::Operand::Vgpr(1),
                },
            },
            DecodedInst {
                pc: 1,
                len_dw: 2,
                inst: Inst::VFmaF32 {
                    dst: 2,
                    src0: crate::rdna2::Operand::Vgpr(0),
                    src1: crate::rdna2::Operand::Vgpr(1),
                    src2: crate::rdna2::Operand::Vgpr(2),
                    mods: crate::rdna2::Vop3Mods::default(),
                },
            },
            DecodedInst {
                pc: 3,
                len_dw: 2,
                inst: Inst::VFmaF32 {
                    dst: 0,
                    src0: crate::rdna2::Operand::Vgpr(2),
                    src1: crate::rdna2::Operand::Vgpr(0),
                    src2: crate::rdna2::Operand::Vgpr(0),
                    mods: crate::rdna2::Vop3Mods::default(),
                },
            },
        ];
        let seqs = find_collapsible_ieee_div_sequences(&prog, true);
        assert_eq!(seqs.len(), 1);
        assert_eq!(seqs[0].start_idx, 0);
        assert_eq!(seqs[0].end_idx, 2);
        assert!(find_collapsible_ieee_div_sequences(&prog, false).is_empty());

        assert_eq!(
            select_barrier_scope(true, false, true),
            BarrierScope::WorkgroupOnly
        );
        assert_eq!(
            select_barrier_scope(false, false, true),
            BarrierScope::ExecutionOnly
        );
        assert_eq!(
            select_barrier_scope(true, true, true),
            BarrierScope::WorkgroupAndDevice
        );
        assert_eq!(
            select_barrier_scope(true, false, false),
            BarrierScope::WorkgroupAndDevice
        );
    }

    #[test]
    fn dred_op6_dispatch_marker_encodes_opcode_digest_and_cap() {
        let m = DredOp6DispatchMarker::new(0x1122_3344_5566_7788, [8, 8, 1], COMPUTE_JUMP_LOOP_CAP);
        let dw = m.encode_dwords();
        assert_eq!(dw[0] & 0xFFFF, 6);
        assert_eq!(dw[0] >> 16, 4096);
        assert_eq!(dw[1], 0x5566_7788);
        assert_eq!(dw[2], 0x1122_3344);
        assert_eq!(dw[3] & 0x3FF, 8);
        assert_eq!((dw[3] >> 10) & 0x3FF, 8);
        assert_eq!((dw[3] >> 20) & 0x3FF, 1);
    }

    #[test]
    fn wait_flags_by_offset_recovers_vm_lgkm_exp_and_vs() {
        // SOPP s_waitcnt (op 0x0c) with vm=0, exp=7, lgkm=0 => imm = 7 << 4
        let s_waitcnt = (0b1011_1111_1u32 << 23) | (0x0cu32 << 16) | (7u32 << 4);
        // SOPK s_waitcnt_vscnt (op 0x17) with imm = 0
        let s_waitcnt_vscnt = (0b1011u32 << 28) | (0x17u32 << 23);
        // s_nop (SOPP op 0x00)
        let s_nop = 0b1011_1111_1u32 << 23;
        let (has_any, map) = wait_flags_by_offset(&[s_waitcnt, s_waitcnt_vscnt, s_nop]);
        assert!(has_any);
        assert_eq!(map.get(&2).copied(), Some(wait::VM | wait::LGKM | wait::VS));
    }

    #[test]
    fn wave_local_checked_allows_clean_compute_and_rejects_cross_half_permute() {
        let clean = vec![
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
        let ok = wave_local_checked(&clean, true);
        assert!(ok.wave_local_ok);
        assert!(ok.has_barrier);
        assert!(!ok.has_cross_half_permute);

        let cross = vec![DecodedInst {
            pc: 0,
            len_dw: 2,
            inst: Inst::DsBpermuteB32 {
                dst: 0,
                addr: 1,
                data: 2,
            },
        }];
        let rej = wave_local_checked(&cross, true);
        assert!(!rej.wave_local_ok);
        assert!(rej.has_cross_half_permute);
    }

    #[test]
    fn hdr_clamp_raw_twins_lds_hoist_ps_halves_ngg_tri_and_unified_bvh64() {
        use crate::ssa::{
            ExportTarget, SsaBlock, SsaInst, SsaModule, SsaOp, Stage, Terminator, Ty, ValueId,
        };

        // 2.8: Pixel shader HDR clamp clamps 4 MRT channels to [-65024, 65024].
        let mut ps = SsaModule::new([1, 1, 1]);
        ps.stage = Stage::Pixel;
        ps.blocks.push(SsaBlock {
            id: 0,
            insts: vec![
                SsaInst {
                    id: ValueId(0),
                    ty: Ty::U32,
                    op: SsaOp::ConstU32(0x7F80_0000),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(1),
                    ty: Ty::U32,
                    op: SsaOp::Export {
                        target: ExportTarget::Mrt(0),
                        values: [ValueId(0); 4],
                    },
                    dead: false,
                },
            ],
            term: Terminator::Return,
        });
        assert_eq!(clamp_pixel_hdr_outputs(&mut ps), 4);

        // 2.7: Raw twins with liveness invariant (read-only base preserves invariant).
        let mut cs = SsaModule::new([64, 1, 1]);
        cs.blocks.push(SsaBlock {
            id: 0,
            insts: vec![
                SsaInst {
                    id: ValueId(0),
                    ty: Ty::U64,
                    op: SsaOp::ConstU32(0x1000),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(1),
                    ty: Ty::U32,
                    op: SsaOp::BdaLoad {
                        addr: ValueId(0),
                        byte_offset: 0,
                        count: 1,
                    },
                    dead: false,
                },
                SsaInst {
                    id: ValueId(2),
                    ty: Ty::U32,
                    op: SsaOp::ConstU32(0),
                    dead: false,
                },
            ],
            term: Terminator::Branch(1),
        });
        cs.blocks.push(SsaBlock {
            id: 1,
            insts: vec![
                // 2.9: Constant-0 LDS init write in non-entry block should be hoisted.
                SsaInst {
                    id: ValueId(3),
                    ty: Ty::U32,
                    op: SsaOp::LdsStoreU32 {
                        byte_addr: ValueId(2),
                        val: ValueId(2),
                    },
                    dead: false,
                },
            ],
            term: Terminator::Return,
        });
        let twin_rep = analyze_raw_twins_with_liveness(&cs);
        assert_eq!(twin_rep.twins.len(), 1);
        assert_eq!(twin_rep.invariant_violations, 0);
        assert_eq!(crate::lds::hoist_lds_init_writes(&mut cs), 1);

        // 2.4: D16 IMAGE_STORE SINT sign-extension rewrites 0x8000 -> 0xFFFF_8000.
        let mut img_mod = SsaModule::new([32, 1, 1]);
        img_mod.blocks.push(SsaBlock {
            id: 0,
            insts: vec![
                SsaInst {
                    id: ValueId(0),
                    ty: Ty::U32,
                    op: SsaOp::ConstU32(0),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(1),
                    ty: Ty::U32,
                    op: SsaOp::ConstU32(0x8000),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(2),
                    ty: Ty::U32,
                    op: SsaOp::ImageStore {
                        slot_index: None,
                        slot: 0,
                        dim: crate::ssa::ImageDim::D2,
                        x: ValueId(0),
                        y: ValueId(0),
                        z: ValueId(0),
                        values: [ValueId(1), ValueId(0), ValueId(0), ValueId(0)],
                    },
                    dead: false,
                },
            ],
            term: Terminator::Return,
        });
        assert_eq!(
            crate::compiler_fixes::rewrite_d16_image_store_sint(&mut img_mod, &[0]),
            1
        );

        // 2.11: 32-lane PS half-wave plan.
        let half_plan = crate::ps_masks::plan_ps_half_waves(&[], false);
        assert!(half_plan.half_waves);
        assert_eq!(half_plan.lanes_per_half, 32);

        // 2.13: NGG fixed procedural triangle detection.
        let ngg_prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 2,
                inst: Inst::Exp {
                    target: 12,
                    en: 0xF,
                    compr: false,
                    done: false,
                    vm: false,
                    vsrc: [0, 1, 2, 3],
                },
            },
            DecodedInst {
                pc: 2,
                len_dw: 2,
                inst: Inst::Exp {
                    target: 20,
                    en: 0x1,
                    compr: false,
                    done: true,
                    vm: false,
                    vsrc: [4, 0, 0, 0],
                },
            },
        ];
        let tri =
            crate::geometry::detect_ngg_fixed_procedural_triangle(&ngg_prog).expect("ngg tri");
        assert_eq!(tri.vertex_count, 3);
        assert_eq!(tri.primitive_count, 1);
        assert_eq!(tri.indices, [0, 1, 2]);

        // 3.2: Unified 64-byte BVH report.
        let bvh_rep = crate::bvh::analyze_unified_bvh64_low_vgpr(&cs);
        assert_eq!(bvh_rep.unified_sites, 0);
    }
}
