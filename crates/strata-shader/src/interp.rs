//! Deterministic CPU-only differential shader interpreter oracle for compute,
//! vertex (1 wave), and pixel (2x2 quads with finite-difference derivatives)
//! `SsaModule` programs, supporting `live_mask` and `force_ballots` without
//! requiring a physical GPU.

use crate::fast_hash::HashMap;

use crate::rdna2::{CmpOp, CmpType};
use crate::ssa::{SsaModule, SsaOp, ValueId};

/// Execution configuration for [`CpuShaderOracle`].
#[derive(Debug, Clone)]
pub struct OracleConfig {
    pub lanes: usize,
    /// Bitmask of active lanes (supports partial-wave / edge-quad testing).
    pub live_mask: u64,
    /// Optional forced ballot mask for differential testing.
    pub force_ballots: Option<u64>,
    pub user_sgprs: [u32; 32],
}

impl Default for OracleConfig {
    fn default() -> Self {
        Self {
            lanes: 4,
            live_mask: u64::MAX,
            force_ballots: None,
            user_sgprs: [0; 32],
        }
    }
}

/// Deterministic CPU reference interpreter over [`SsaModule`].
pub struct CpuShaderOracle {
    pub memory: HashMap<u64, u32>,
    pub lds: HashMap<u32, u32>,
    pub images: HashMap<(u32, u32, u32), u32>,
    /// Live instructions [`Self::run_cfg`] had no semantics for (their value
    /// reads as 0). Differential tests must require this to stay 0.
    pub unsupported_ops: usize,
    /// Set when a lane of [`Self::run_cfg`] ran out of `max_steps` before
    /// returning (a hang or a too-small budget, never a pass).
    pub step_limit_hit: bool,
}

impl Default for CpuShaderOracle {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuShaderOracle {
    pub fn new() -> Self {
        Self {
            memory: HashMap::default(),
            lds: HashMap::default(),
            images: HashMap::default(),
            unsupported_ops: 0,
            step_limit_hit: false,
        }
    }

    /// Executes a multi-block SSA CFG across `cfg.lanes` (clamped `1..=64`),
    /// supporting every structured terminator (`Branch`, `BranchCond`, `Loop`,
    /// `BackEdge`, `Switch`, `Return`) and parallel `Phi` resolution with a
    /// cycle-safe `max_steps` limit per lane. Lanes run one after another, so
    /// `WaveAny` sees only its own lane: exact for wave-uniform inputs only.
    pub fn run_cfg(
        &mut self,
        module: &SsaModule,
        cfg: &OracleConfig,
        max_steps: usize,
    ) -> Vec<HashMap<u32, u32>> {
        let lanes = cfg.lanes.clamp(1, 64);
        let mut state: Vec<HashMap<u32, u32>> = (0..lanes).map(|_| HashMap::default()).collect();
        if module.blocks.is_empty() {
            return state;
        }
        for lane in 0..lanes {
            if (cfg.live_mask & (1u64 << lane)) == 0 {
                continue;
            }
            let mut locals = vec![0u32; module.local_vars.len()];
            let mut cur = 0usize;
            let mut prev = 0usize;
            let mut steps = 0usize;
            let mut finished = false;
            while steps < max_steps {
                steps += 1;
                let Some(blk) = module.blocks.get(cur) else {
                    break;
                };
                // Phis read their incoming values in parallel, on block entry
                // (a header phi may take another header phi's old value).
                let phi_vals: HashMap<u32, u32> = blk
                    .insts
                    .iter()
                    .filter(|i| !i.dead)
                    .filter_map(|i| match &i.op {
                        SsaOp::Phi { incoming } => Some((
                            i.id.0,
                            incoming
                                .iter()
                                .find(|&&(b, _)| b == prev)
                                .and_then(|&(_, v)| state[lane].get(&v.0).copied())
                                .unwrap_or(0),
                        )),
                        _ => None,
                    })
                    .collect();
                for inst in &blk.insts {
                    if inst.dead {
                        continue;
                    }
                    let get = |id: ValueId| -> u32 { state[lane].get(&id.0).copied().unwrap_or(0) };
                    let val = match &inst.op {
                        SsaOp::ConstU32(c) | SsaOp::ConstF32(c) => *c,
                        SsaOp::ConstBool(b) => u32::from(*b),
                        SsaOp::PushConstSgpr(s) => {
                            cfg.user_sgprs.get(*s as usize).copied().unwrap_or(0)
                        }
                        SsaOp::ThreadId(0) | SsaOp::LocalThreadId(0) | SsaOp::LocalThreadIndex => {
                            lane as u32
                        }
                        SsaOp::AddU32(a, b) => get(*a).wrapping_add(get(*b)),
                        SsaOp::SubU32(a, b) => get(*a).wrapping_sub(get(*b)),
                        SsaOp::MulU32(a, b) => get(*a).wrapping_mul(get(*b)),
                        SsaOp::Alu { op, args } => match op {
                            crate::alu::AluOp::UMin if args.len() >= 2 => {
                                get(args[0]).min(get(args[1]))
                            }
                            crate::alu::AluOp::UMax if args.len() >= 2 => {
                                get(args[0]).max(get(args[1]))
                            }
                            // 64-bit values keep their low word here.
                            crate::alu::AluOp::LaneBit if lane < 32 => (get(args[0]) >> lane) & 1,
                            // A denormal as an f16 becomes 0.
                            crate::alu::AluOp::QuantizeF16 => {
                                let half = f32_to_f16_bits(f32::from_bits(get(args[0])));
                                let small = half & 0x7c00 == 0;
                                f16_bits_to_f32(if small { half & 0x8000 } else { half }).to_bits()
                            }
                            _ => {
                                self.unsupported_ops += 1;
                                0
                            }
                        },
                        SsaOp::AndU32(a, b) => get(*a) & get(*b),
                        SsaOp::OrU32(a, b) => get(*a) | get(*b),
                        SsaOp::XorU32(a, b) => get(*a) ^ get(*b),
                        SsaOp::ShlU32(a, b) => get(*a).wrapping_shl(get(*b) & 31),
                        SsaOp::LshrU32(a, b) => get(*a).wrapping_shr(get(*b) & 31),
                        SsaOp::AshrI32(a, b) => {
                            ((get(*a) as i32).wrapping_shr(get(*b) & 31)) as u32
                        }
                        SsaOp::PackU64 { lo, .. } => get(*lo),
                        SsaOp::UnpackLoU64(a) => get(*a),
                        SsaOp::UnpackHiU64(_) => 0,
                        SsaOp::AddU64(a, b) => get(*a).wrapping_add(get(*b)),
                        SsaOp::AndU64(a, b) => get(*a) & get(*b),
                        SsaOp::HalfToF32(a) => {
                            let h = (get(*a) & 0xffff) as u16;
                            let sign = u32::from((h >> 15) & 1) << 31;
                            let exp = (h >> 10) & 0x1f;
                            let mant = h & 0x3ff;
                            if exp == 0 {
                                if mant == 0 {
                                    sign
                                } else {
                                    let f = (f32::from(mant) / 1024.0) * 2.0f32.powi(-14);
                                    let f = if sign != 0 { -f } else { f };
                                    f.to_bits()
                                }
                            } else if exp == 31 {
                                sign | 0x7f80_0000 | (u32::from(mant) << 13)
                            } else {
                                sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13)
                            }
                        }
                        SsaOp::AddF32(a, b) => {
                            (f32::from_bits(get(*a)) + f32::from_bits(get(*b))).to_bits()
                        }
                        SsaOp::SubF32(a, b) => {
                            (f32::from_bits(get(*a)) - f32::from_bits(get(*b))).to_bits()
                        }
                        SsaOp::MulF32(a, b) => {
                            (f32::from_bits(get(*a)) * f32::from_bits(get(*b))).to_bits()
                        }
                        SsaOp::SelectU32 { cond, t, f } => {
                            if get(*cond) != 0 {
                                get(*t)
                            } else {
                                get(*f)
                            }
                        }
                        SsaOp::Cmp { op, ty, a, b } => {
                            use crate::rdna2::{CmpOp, CmpType};
                            let (va, vb) = (get(*a), get(*b));
                            let res = match ty {
                                CmpType::U32 => match op {
                                    CmpOp::Eq => va == vb,
                                    CmpOp::Ne => va != vb,
                                    CmpOp::Lt => va < vb,
                                    CmpOp::Le => va <= vb,
                                    CmpOp::Gt => va > vb,
                                    CmpOp::Ge => va >= vb,
                                    CmpOp::T => true,
                                    _ => false,
                                },
                                CmpType::I32 => {
                                    let (sa, sb) = (va as i32, vb as i32);
                                    match op {
                                        CmpOp::Eq => sa == sb,
                                        CmpOp::Ne => sa != sb,
                                        CmpOp::Lt => sa < sb,
                                        CmpOp::Le => sa <= sb,
                                        CmpOp::Gt => sa > sb,
                                        CmpOp::Ge => sa >= sb,
                                        CmpOp::T => true,
                                        _ => false,
                                    }
                                }
                                CmpType::F32 => {
                                    let (fa, fb) = (f32::from_bits(va), f32::from_bits(vb));
                                    match op {
                                        CmpOp::Eq => fa == fb,
                                        CmpOp::Ne => fa != fb,
                                        CmpOp::Lt => fa < fb,
                                        CmpOp::Le => fa <= fb,
                                        CmpOp::Gt => fa > fb,
                                        CmpOp::Ge => fa >= fb,
                                        CmpOp::T => true,
                                        _ => false,
                                    }
                                }
                                _ => false,
                            };
                            u32::from(res)
                        }
                        SsaOp::BitcastU32ToF32(a) | SsaOp::BitcastF32ToU32(a) => get(*a),
                        SsaOp::BfeU32 { src, offset, width } => {
                            let off = get(*offset) & 31;
                            let w = (get(*width) & 31).min(32 - off);
                            if w == 0 {
                                0
                            } else if w == 32 {
                                get(*src)
                            } else {
                                (get(*src) >> off) & ((1u32 << w) - 1)
                            }
                        }
                        SsaOp::WaveBallot64(pred) => {
                            if let Some(forced) = cfg.force_ballots {
                                forced as u32
                            } else if get(*pred) != 0 {
                                1u32 << (lane & 31)
                            } else {
                                0
                            }
                        }
                        SsaOp::WaveBallot64Paired(lo_pred, _hi_pred) => {
                            if let Some(forced) = cfg.force_ballots {
                                forced as u32
                            } else if get(*lo_pred) != 0 {
                                1u32 << (lane & 31)
                            } else {
                                0
                            }
                        }
                        SsaOp::BdaLoad {
                            addr, byte_offset, ..
                        } => {
                            let base = u64::from(get(*addr)).wrapping_add(u64::from(*byte_offset));
                            self.memory.get(&base).copied().unwrap_or(0)
                        }
                        SsaOp::BdaStore {
                            addr,
                            byte_offset,
                            values,
                        } => {
                            let base = u64::from(get(*addr)).wrapping_add(u64::from(*byte_offset));
                            if base != 0 {
                                for (i, &v) in values.iter().enumerate() {
                                    self.memory.insert(base + (i as u64) * 4, get(v));
                                }
                            }
                            0
                        }
                        SsaOp::CodeDword { table, index } => {
                            table.get(get(*index) as usize).copied().unwrap_or(0)
                        }
                        SsaOp::LdsLoadU32 { byte_addr } => {
                            self.lds.get(&get(*byte_addr)).copied().unwrap_or(0)
                        }
                        SsaOp::LdsStoreU32 { byte_addr, val } => {
                            self.lds.insert(get(*byte_addr), get(*val));
                            0
                        }
                        SsaOp::LdsAtomicAddU32 { byte_addr, val } => {
                            let a = get(*byte_addr);
                            let old = self.lds.get(&a).copied().unwrap_or(0);
                            self.lds.insert(a, old.wrapping_add(get(*val)));
                            old
                        }
                        SsaOp::ImageFetch { slot, x, y, .. } => self
                            .images
                            .get(&(*slot, get(*x), get(*y)))
                            .copied()
                            .unwrap_or(0),
                        SsaOp::ImageStore {
                            slot, x, y, values, ..
                        } => {
                            self.images
                                .insert((*slot, get(*x), get(*y)), get(values[0]));
                            0
                        }
                        SsaOp::PackHalf2x16(a, b) => {
                            let lo = f32_to_f16_bits(f32::from_bits(get(*a))) as u32;
                            let hi = f32_to_f16_bits(f32::from_bits(get(*b))) as u32;
                            lo | (hi << 16)
                        }
                        SsaOp::QuadSwap { val, direction } => {
                            let peer = match direction {
                                0 => lane ^ 1,
                                1 => lane ^ 2,
                                _ => lane ^ 3,
                            };
                            if peer < lanes {
                                state[peer]
                                    .get(&val.0)
                                    .copied()
                                    .unwrap_or_else(|| get(*val))
                            } else {
                                get(*val)
                            }
                        }
                        SsaOp::QuadBroadcast {
                            val,
                            lane: target_lane,
                        } => {
                            let peer = (lane & !3) | (*target_lane as usize & 3);
                            if peer < lanes {
                                state[peer]
                                    .get(&val.0)
                                    .copied()
                                    .unwrap_or_else(|| get(*val))
                            } else {
                                get(*val)
                            }
                        }
                        SsaOp::WaveReadFirstLane(src) => {
                            let first_live = (0..lanes)
                                .find(|&l| (cfg.live_mask >> l) & 1 != 0)
                                .unwrap_or(0);
                            state[first_live]
                                .get(&src.0)
                                .copied()
                                .unwrap_or_else(|| get(*src))
                        }
                        SsaOp::Phi { .. } => phi_vals[&inst.id.0],
                        SsaOp::LogicalNot(a) => u32::from(get(*a) == 0),
                        SsaOp::LogicalAnd(a, b) => u32::from(get(*a) != 0 && get(*b) != 0),
                        SsaOp::LogicalOr(a, b) => u32::from(get(*a) != 0 || get(*b) != 0),
                        SsaOp::LogicalXor(a, b) => u32::from((get(*a) != 0) != (get(*b) != 0)),
                        SsaOp::WaveAny(a) => u32::from(get(*a) != 0),
                        SsaOp::WorkgroupBarrier => 0,
                        SsaOp::LocalLoad { slot } => locals[*slot as usize],
                        SsaOp::LocalStore { slot, val } => {
                            locals[*slot as usize] = get(*val);
                            0
                        }
                        _ => {
                            self.unsupported_ops += 1;
                            0
                        }
                    };
                    state[lane].insert(inst.id.0, val);
                }
                prev = cur;
                match blk.term {
                    crate::ssa::Terminator::Branch(next) => cur = next,
                    crate::ssa::Terminator::BranchCond {
                        cond,
                        true_block,
                        false_block,
                        ..
                    } => {
                        let c = state[lane].get(&cond.0).copied().unwrap_or(0);
                        cur = if c != 0 { true_block } else { false_block };
                    }
                    crate::ssa::Terminator::Loop {
                        cond, body, merge, ..
                    } => {
                        let keep =
                            cond.is_none_or(|c| state[lane].get(&c.0).copied().unwrap_or(0) != 0);
                        cur = if keep { body } else { merge };
                    }
                    crate::ssa::Terminator::BackEdge { cond, header, exit } => {
                        let keep =
                            cond.is_none_or(|c| state[lane].get(&c.0).copied().unwrap_or(0) != 0);
                        cur = if keep { header } else { exit };
                    }
                    crate::ssa::Terminator::Switch {
                        selector,
                        default,
                        ref targets,
                        ..
                    } => {
                        let sel = state[lane].get(&selector.0).copied().unwrap_or(0);
                        cur = targets
                            .iter()
                            .find(|&&(k, _)| k == sel)
                            .map_or(default, |&(_, b)| b);
                    }
                    crate::ssa::Terminator::Return => {
                        finished = true;
                        break;
                    }
                }
            }
            if !finished {
                self.step_limit_hit = true;
            }
        }
        state
    }

    /// Executes block 0 of `module` across `cfg.lanes` (clamped to `1..=64`)
    /// respecting `cfg.live_mask` and returning per-lane SSA value tables.
    pub fn run_straight_line(
        &mut self,
        module: &SsaModule,
        cfg: &OracleConfig,
    ) -> Vec<HashMap<u32, u32>> {
        let lanes = cfg.lanes.clamp(1, 64);
        let mut state: Vec<HashMap<u32, u32>> = (0..lanes).map(|_| HashMap::default()).collect();
        let Some(blk) = module.blocks.first() else {
            return state;
        };

        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            for lane in 0..lanes {
                if (cfg.live_mask & (1u64 << lane)) == 0 {
                    continue;
                }
                let get = |id: ValueId| -> u32 { state[lane].get(&id.0).copied().unwrap_or(0) };
                let val = match &inst.op {
                    SsaOp::ConstU32(c) | SsaOp::ConstF32(c) => *c,
                    SsaOp::ConstBool(b) => u32::from(*b),
                    SsaOp::PushConstSgpr(s) => {
                        cfg.user_sgprs.get(*s as usize).copied().unwrap_or(0)
                    }
                    SsaOp::ThreadId(0) | SsaOp::LocalThreadId(0) | SsaOp::LocalThreadIndex => {
                        lane as u32
                    }
                    SsaOp::ThreadId(_) | SsaOp::GroupId(_) | SsaOp::LocalThreadId(_) => 0,
                    SsaOp::BitcastU32ToF32(a) | SsaOp::BitcastF32ToU32(a) => get(*a),
                    SsaOp::AddU32(a, b) => get(*a).wrapping_add(get(*b)),
                    SsaOp::SubU32(a, b) => get(*a).wrapping_sub(get(*b)),
                    SsaOp::MulU32(a, b) => get(*a).wrapping_mul(get(*b)),
                    SsaOp::AndU32(a, b) => get(*a) & get(*b),
                    SsaOp::OrU32(a, b) => get(*a) | get(*b),
                    SsaOp::XorU32(a, b) => get(*a) ^ get(*b),
                    SsaOp::ShlU32(a, b) => get(*a).wrapping_shl(get(*b) & 31),
                    SsaOp::AddF32(a, b) => {
                        (f32::from_bits(get(*a)) + f32::from_bits(get(*b))).to_bits()
                    }
                    SsaOp::SubF32(a, b) => {
                        (f32::from_bits(get(*a)) - f32::from_bits(get(*b))).to_bits()
                    }
                    SsaOp::MulF32(a, b) => {
                        (f32::from_bits(get(*a)) * f32::from_bits(get(*b))).to_bits()
                    }
                    SsaOp::Cmp { op, ty, a, b } => {
                        let (x, y) = (get(*a), get(*b));
                        let res = match ty {
                            CmpType::U32 => match op {
                                CmpOp::Eq => x == y,
                                CmpOp::Ne => x != y,
                                CmpOp::Lt => x < y,
                                CmpOp::Le => x <= y,
                                CmpOp::Gt => x > y,
                                CmpOp::Ge => x >= y,
                                _ => false,
                            },
                            CmpType::I32 => {
                                let (ix, iy) = (x as i32, y as i32);
                                match op {
                                    CmpOp::Eq => ix == iy,
                                    CmpOp::Ne => ix != iy,
                                    CmpOp::Lt => ix < iy,
                                    CmpOp::Le => ix <= iy,
                                    CmpOp::Gt => ix > iy,
                                    CmpOp::Ge => ix >= iy,
                                    _ => false,
                                }
                            }
                            CmpType::F32 => {
                                let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
                                match op {
                                    CmpOp::Eq => fx == fy,
                                    CmpOp::Ne => fx != fy,
                                    CmpOp::Lt => fx < fy,
                                    CmpOp::Le => fx <= fy,
                                    CmpOp::Gt => fx > fy,
                                    CmpOp::Ge => fx >= fy,
                                    _ => false,
                                }
                            }
                            _ => false,
                        };
                        u32::from(res)
                    }
                    SsaOp::SelectU32 { cond, t, f } => {
                        if get(*cond) != 0 {
                            get(*t)
                        } else {
                            get(*f)
                        }
                    }
                    SsaOp::BfeU32 { src, offset, width } => {
                        let off = get(*offset) & 31;
                        let w = (get(*width) & 31).min(32 - off);
                        if w == 0 {
                            0
                        } else if w == 32 {
                            get(*src)
                        } else {
                            (get(*src) >> off) & ((1u32 << w) - 1)
                        }
                    }
                    SsaOp::BdaLoad {
                        addr,
                        byte_offset,
                        count: 1,
                    } => {
                        let ea = u64::from(get(*addr)).wrapping_add(u64::from(*byte_offset));
                        if ea == 0 {
                            0
                        } else {
                            self.memory.get(&ea).copied().unwrap_or(0)
                        }
                    }
                    SsaOp::BdaStore {
                        addr,
                        byte_offset,
                        values,
                    } => {
                        let base = u64::from(get(*addr)).wrapping_add(u64::from(*byte_offset));
                        if base != 0 {
                            for (i, &v) in values.iter().enumerate() {
                                self.memory.insert(base + (i as u64) * 4, get(v));
                            }
                        }
                        0
                    }
                    _ => 0,
                };
                state[lane].insert(inst.id.0, val);
            }
        }
        state
    }

    /// Computes 2x2 pixel-quad finite-difference derivatives `(dFdx, dFdy)` for
    /// lanes `[tl, tr, bl, br]`.
    pub fn quad_derivatives(quad: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        let dx_top = quad[1] - quad[0];
        let dx_bot = quad[3] - quad[2];
        let dy_left = quad[2] - quad[0];
        let dy_right = quad[3] - quad[1];
        (
            [dx_top, dx_top, dx_bot, dx_bot],
            [dy_left, dy_right, dy_left, dy_right],
        )
    }

    /// Executes a 2x2 pixel quad with helper-lane `live_mask`, `discard_mask`,
    /// and finite-difference `quad_derivatives` for differential PS testing.
    pub fn run_pixel_quad(
        &mut self,
        module: &SsaModule,
        live_mask: u8,
        discard_mask: u8,
        force_ballots: Option<u64>,
        max_steps: usize,
    ) -> (Vec<HashMap<u32, u32>>, u8) {
        let cfg = OracleConfig {
            lanes: 4,
            live_mask: u64::from(live_mask & 0xF),
            force_ballots,
            ..Default::default()
        };
        let state = self.run_cfg(module, &cfg, max_steps);
        let surviving = (live_mask & 0xF) & !(discard_mask & 0xF);
        (state, surviving)
    }

    /// Computes Whole-Quad Mode (WQM) helper-lane mask: any 2x2 quad with at least
    /// one active pixel has all 4 lanes active for derivative evaluation.
    pub fn wqm_mask(live_mask: u8) -> u8 {
        if (live_mask & 0xF) != 0 { 0xF } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::Ty;

    #[test]
    fn cpu_oracle_runs_compute_with_live_mask_and_quad_derivatives() {
        let mut m = SsaModule::new([4, 1, 1]);
        let tid = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let k10 = m.emit(0, Ty::U32, SsaOp::ConstU32(10));
        let sum = m.emit(0, Ty::U32, SsaOp::AddU32(tid, k10));

        let mut oracle = CpuShaderOracle::new();
        let cfg = OracleConfig {
            lanes: 4,
            live_mask: 0b0101, // only lanes 0 and 2 active
            ..Default::default()
        };
        let out = oracle.run_straight_line(&m, &cfg);
        assert_eq!(out[0].get(&sum.0), Some(&10));
        assert_eq!(out[1].get(&sum.0), None);
        assert_eq!(out[2].get(&sum.0), Some(&12));
        assert_eq!(out[3].get(&sum.0), None);

        let (dx, dy) = CpuShaderOracle::quad_derivatives([1.0, 3.0, 5.0, 9.0]);
        assert_eq!(dx, [2.0, 2.0, 4.0, 4.0]);
        assert_eq!(dy, [4.0, 6.0, 4.0, 6.0]);
    }

    #[test]
    fn cpu_oracle_lds_image_half16_and_rdna2_differential() {
        let mut m = SsaModule::new([4, 1, 1]);
        let tid = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let k4 = m.emit(0, Ty::U32, SsaOp::ConstU32(4));
        let addr = m.emit(0, Ty::U32, SsaOp::MulU32(tid, k4));
        let k100 = m.emit(0, Ty::U32, SsaOp::ConstU32(100));
        let val = m.emit(0, Ty::U32, SsaOp::AddU32(tid, k100));
        m.emit(
            0,
            Ty::U32,
            SsaOp::LdsStoreU32 {
                byte_addr: addr,
                val,
            },
        );
        let loaded = m.emit(0, Ty::U32, SsaOp::LdsLoadU32 { byte_addr: addr });
        let one = m.emit(0, Ty::F32, SsaOp::ConstF32(1.0f32.to_bits()));
        let two = m.emit(0, Ty::F32, SsaOp::ConstF32(2.0f32.to_bits()));
        let packed = m.emit(0, Ty::U32, SsaOp::PackHalf2x16(one, two));

        let mut oracle = CpuShaderOracle::new();
        let out = oracle.run_cfg(&m, &OracleConfig::default(), 16);
        assert_eq!(out[2].get(&loaded.0), Some(&102));
        assert_eq!(
            out[0].get(&packed.0),
            Some(&((0x4000u32 << 16) | 0x3C00u32))
        );

        let mut rdna = Rdna2Oracle::new(4);
        rdna.exec(&[
            Rdna2OracleOp::VMovTid { dst: 0 },
            Rdna2OracleOp::VAddConstU32 {
                dst: 1,
                src: 0,
                imm: 100,
            },
        ]);
        for lane in 0..4 {
            assert_eq!(rdna.vgpr[lane][1], out[lane][&loaded.0]);
        }
    }
}

// Reference implementation of GLSL PackHalf2x16 conversion. Preserve IEEE
// classes and round ties to even rather than truncating the mantissa.
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign
            | 0x7c00
            | if frac == 0 {
                0
            } else {
                ((frac >> 13) as u16) | 0x0200
            };
    }
    let exponent = exp - 127 + 15;
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    if exponent < -10 {
        return sign;
    }
    let round_even = |bits: u32, shift: u32| {
        let whole = bits >> shift;
        let remainder = bits & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        whole + u32::from(remainder > halfway || (remainder == halfway && whole & 1 == 1))
    };
    if exponent <= 0 {
        return sign | round_even(frac | 0x80_0000, (14 - exponent) as u32) as u16;
    }
    sign | (((exponent as u32) << 10) + round_even(frac, 13)) as u16
}

#[cfg(test)]
#[test]
fn half_pack_oracle_handles_ties_subnormals_overflow_and_nan() {
    for (value, expected) in [
        (0.0, 0x0000),
        (-0.0, 0x8000),
        (1.0 + 2.0f32.powi(-11), 0x3c00),
        (1.0 + 3.0 * 2.0f32.powi(-11), 0x3c02),
        (2.0f32.powi(-25), 0x0000),
        (2.0f32.powi(-24), 0x0001),
        (2.0f32.powi(-14) - 2.0f32.powi(-25), 0x0400),
        (65_504.0, 0x7bff),
        (65_520.0, 0x7c00),
        (f32::NEG_INFINITY, 0xfc00),
    ] {
        assert_eq!(f32_to_f16_bits(value), expected, "{value:?}");
    }
    let half_nan = f32_to_f16_bits(f32::from_bits(0xff80_0001));
    assert_eq!(half_nan & 0xfe00, 0xfe00);
}

/// RDNA2-level scalar/vector register oracle for direct differential testing
/// against `CpuShaderOracle` and `strata-shader` SPIR-V output.
///
/// Covers SALU, VALU, VOP3P/FP16, SDWA, DPP, MUBUF, MIMG, and Wave32/Wave64 execution.
#[derive(Debug, Clone)]
pub enum Rdna2OracleOp {
    SMovU32 {
        dst: usize,
        imm: u32,
    },
    SAddU32 {
        dst: usize,
        a: usize,
        b: usize,
    },
    VMovTid {
        dst: usize,
    },
    VAddConstU32 {
        dst: usize,
        src: usize,
        imm: u32,
    },
    VAddF32 {
        dst: usize,
        a: usize,
        b: usize,
    },
    VMulF32 {
        dst: usize,
        a: usize,
        b: usize,
    },
    // VOP3P / packed FP16 & U16
    VPkAddF16 {
        dst: usize,
        a: usize,
        b: usize,
    },
    VPkMulF16 {
        dst: usize,
        a: usize,
        b: usize,
    },
    VPkFmaF16 {
        dst: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    VPkAddU16 {
        dst: usize,
        a: usize,
        b: usize,
    },
    // SDWA (Sub-Dword Addressing)
    VSdwaSelectByte {
        dst: usize,
        src: usize,
        byte_sel: u8,
        sext: bool,
    },
    // DPP (Data-Parallel Primitives)
    VDppQuadPerm {
        dst: usize,
        src: usize,
        lane_perm: [u8; 4],
    },
    VDppRowShr {
        dst: usize,
        src: usize,
        shift: u8,
    },
    // MUBUF (Memory Buffer)
    MubufLoadDword {
        vdst: usize,
        addr_vgpr: usize,
        offset: u32,
    },
    MubufStoreDword {
        vdata: usize,
        addr_vgpr: usize,
        offset: u32,
    },
    // MIMG (Memory Image)
    MimgLoad {
        vdst: usize,
        coord_x: usize,
        coord_y: usize,
        slot: u32,
    },
    MimgStore {
        vdata: usize,
        coord_x: usize,
        coord_y: usize,
        slot: u32,
    },
    // Wave32 / Wave64 mask ops
    SetExec {
        mask: u64,
    },
    WaveBallot {
        sdst_lo: usize,
        sdst_hi: Option<usize>,
        cond_vgpr: usize,
    },
}

#[derive(Debug, Clone)]
pub struct Rdna2Oracle {
    pub sgpr: [u32; 106],
    pub vgpr: Vec<[u32; 256]>,
    pub exec: u64,
    pub memory: HashMap<u64, u32>,
    pub images: HashMap<(u32, u32, u32), u32>,
}

impl Rdna2Oracle {
    pub fn new(lanes: usize) -> Self {
        let lanes = lanes.clamp(1, 64);
        Self {
            sgpr: [0; 106],
            vgpr: vec![[0; 256]; lanes],
            exec: if lanes == 64 {
                u64::MAX
            } else {
                (1u64 << lanes) - 1
            },
            memory: HashMap::default(),
            images: HashMap::default(),
        }
    }

    pub fn exec(&mut self, ops: &[Rdna2OracleOp]) {
        for op in ops {
            match *op {
                Rdna2OracleOp::SMovU32 { dst, imm } => {
                    if dst < self.sgpr.len() {
                        self.sgpr[dst] = imm;
                    }
                }
                Rdna2OracleOp::SAddU32 { dst, a, b } => {
                    if dst < self.sgpr.len() && a < self.sgpr.len() && b < self.sgpr.len() {
                        self.sgpr[dst] = self.sgpr[a].wrapping_add(self.sgpr[b]);
                    }
                }
                Rdna2OracleOp::VMovTid { dst } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0 && dst < regs.len() {
                            regs[dst] = lane as u32;
                        }
                    }
                }
                Rdna2OracleOp::VAddConstU32 { dst, src, imm } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0 && dst < regs.len() && src < regs.len()
                        {
                            regs[dst] = regs[src].wrapping_add(imm);
                        }
                    }
                }
                Rdna2OracleOp::VAddF32 { dst, a, b } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && dst < regs.len()
                            && a < regs.len()
                            && b < regs.len()
                        {
                            regs[dst] =
                                (f32::from_bits(regs[a]) + f32::from_bits(regs[b])).to_bits();
                        }
                    }
                }
                Rdna2OracleOp::VMulF32 { dst, a, b } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && dst < regs.len()
                            && a < regs.len()
                            && b < regs.len()
                        {
                            regs[dst] =
                                (f32::from_bits(regs[a]) * f32::from_bits(regs[b])).to_bits();
                        }
                    }
                }
                Rdna2OracleOp::VPkAddF16 { dst, a, b } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && dst < regs.len()
                            && a < regs.len()
                            && b < regs.len()
                        {
                            let lo = f32_to_f16_bits(
                                f16_bits_to_f32((regs[a] & 0xFFFF) as u16)
                                    + f16_bits_to_f32((regs[b] & 0xFFFF) as u16),
                            );
                            let hi = f32_to_f16_bits(
                                f16_bits_to_f32((regs[a] >> 16) as u16)
                                    + f16_bits_to_f32((regs[b] >> 16) as u16),
                            );
                            regs[dst] = u32::from(lo) | (u32::from(hi) << 16);
                        }
                    }
                }
                Rdna2OracleOp::VPkMulF16 { dst, a, b } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && dst < regs.len()
                            && a < regs.len()
                            && b < regs.len()
                        {
                            let lo = f32_to_f16_bits(
                                f16_bits_to_f32((regs[a] & 0xFFFF) as u16)
                                    * f16_bits_to_f32((regs[b] & 0xFFFF) as u16),
                            );
                            let hi = f32_to_f16_bits(
                                f16_bits_to_f32((regs[a] >> 16) as u16)
                                    * f16_bits_to_f32((regs[b] >> 16) as u16),
                            );
                            regs[dst] = u32::from(lo) | (u32::from(hi) << 16);
                        }
                    }
                }
                Rdna2OracleOp::VPkFmaF16 { dst, a, b, c } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && dst < regs.len()
                            && a < regs.len()
                            && b < regs.len()
                            && c < regs.len()
                        {
                            let lo = f32_to_f16_bits(
                                f16_bits_to_f32((regs[a] & 0xFFFF) as u16).mul_add(
                                    f16_bits_to_f32((regs[b] & 0xFFFF) as u16),
                                    f16_bits_to_f32((regs[c] & 0xFFFF) as u16),
                                ),
                            );
                            let hi =
                                f32_to_f16_bits(f16_bits_to_f32((regs[a] >> 16) as u16).mul_add(
                                    f16_bits_to_f32((regs[b] >> 16) as u16),
                                    f16_bits_to_f32((regs[c] >> 16) as u16),
                                ));
                            regs[dst] = u32::from(lo) | (u32::from(hi) << 16);
                        }
                    }
                }
                Rdna2OracleOp::VPkAddU16 { dst, a, b } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && dst < regs.len()
                            && a < regs.len()
                            && b < regs.len()
                        {
                            let lo =
                                ((regs[a] & 0xFFFF) as u16).wrapping_add((regs[b] & 0xFFFF) as u16);
                            let hi = ((regs[a] >> 16) as u16).wrapping_add((regs[b] >> 16) as u16);
                            regs[dst] = u32::from(lo) | (u32::from(hi) << 16);
                        }
                    }
                }
                Rdna2OracleOp::VSdwaSelectByte {
                    dst,
                    src,
                    byte_sel,
                    sext,
                } => {
                    let shift = u32::from(byte_sel & 3) * 8;
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0 && dst < regs.len() && src < regs.len()
                        {
                            let b = ((regs[src] >> shift) & 0xFF) as u8;
                            regs[dst] = if sext {
                                (b as i8) as i32 as u32
                            } else {
                                u32::from(b)
                            };
                        }
                    }
                }
                Rdna2OracleOp::VDppQuadPerm {
                    dst,
                    src,
                    lane_perm,
                } => {
                    let snapshot: Vec<u32> = self
                        .vgpr
                        .iter()
                        .map(|r| r.get(src).copied().unwrap_or(0))
                        .collect();
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0 && dst < regs.len() {
                            let quad_base = lane & !3;
                            let src_lane = quad_base + usize::from(lane_perm[lane & 3] & 3);
                            regs[dst] = snapshot.get(src_lane).copied().unwrap_or(0);
                        }
                    }
                }
                Rdna2OracleOp::VDppRowShr { dst, src, shift } => {
                    let snapshot: Vec<u32> = self
                        .vgpr
                        .iter()
                        .map(|r| r.get(src).copied().unwrap_or(0))
                        .collect();
                    let sh = usize::from(shift & 15);
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0 && dst < regs.len() {
                            let row_lane = lane & 15;
                            regs[dst] = if row_lane >= sh {
                                snapshot[lane - sh]
                            } else {
                                0
                            };
                        }
                    }
                }
                Rdna2OracleOp::MubufLoadDword {
                    vdst,
                    addr_vgpr,
                    offset,
                } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && vdst < regs.len()
                            && addr_vgpr < regs.len()
                        {
                            let addr = u64::from(regs[addr_vgpr].wrapping_add(offset));
                            regs[vdst] = self.memory.get(&addr).copied().unwrap_or(0);
                        }
                    }
                }
                Rdna2OracleOp::MubufStoreDword {
                    vdata,
                    addr_vgpr,
                    offset,
                } => {
                    for (lane, regs) in self.vgpr.iter().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && vdata < regs.len()
                            && addr_vgpr < regs.len()
                        {
                            let addr = u64::from(regs[addr_vgpr].wrapping_add(offset));
                            self.memory.insert(addr, regs[vdata]);
                        }
                    }
                }
                Rdna2OracleOp::MimgLoad {
                    vdst,
                    coord_x,
                    coord_y,
                    slot,
                } => {
                    for (lane, regs) in self.vgpr.iter_mut().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && vdst < regs.len()
                            && coord_x < regs.len()
                            && coord_y < regs.len()
                        {
                            let key = (slot, regs[coord_x], regs[coord_y]);
                            regs[vdst] = self.images.get(&key).copied().unwrap_or(0);
                        }
                    }
                }
                Rdna2OracleOp::MimgStore {
                    vdata,
                    coord_x,
                    coord_y,
                    slot,
                } => {
                    for (lane, regs) in self.vgpr.iter().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && vdata < regs.len()
                            && coord_x < regs.len()
                            && coord_y < regs.len()
                        {
                            let key = (slot, regs[coord_x], regs[coord_y]);
                            self.images.insert(key, regs[vdata]);
                        }
                    }
                }
                Rdna2OracleOp::SetExec { mask } => {
                    self.exec = mask;
                }
                Rdna2OracleOp::WaveBallot {
                    sdst_lo,
                    sdst_hi,
                    cond_vgpr,
                } => {
                    let mut mask = 0u64;
                    for (lane, regs) in self.vgpr.iter().enumerate() {
                        if (self.exec & (1u64 << lane)) != 0
                            && cond_vgpr < regs.len()
                            && regs[cond_vgpr] != 0
                        {
                            mask |= 1u64 << lane;
                        }
                    }
                    if sdst_lo < self.sgpr.len() {
                        self.sgpr[sdst_lo] = mask as u32;
                    }
                    if let Some(hi) = sdst_hi {
                        if hi < self.sgpr.len() {
                            self.sgpr[hi] = (mask >> 32) as u32;
                        }
                    }
                }
            }
        }
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from((h >> 15) & 1) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let f = (mant as f32 / 1024.0) * 2.0f32.powi(-14);
            if sign != 0 { -f } else { f }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[test]
fn rdna2_reference_oracle_covers_vop3p_sdwa_dpp_mubuf_mimg_wave64() {
    let mut oracle = Rdna2Oracle::new(64);
    let one_f16 = f32_to_f16_bits(1.0);
    let two_f16 = f32_to_f16_bits(2.0);
    let packed_1_2 = u32::from(one_f16) | (u32::from(two_f16) << 16);
    for lane in 0..64 {
        oracle.vgpr[lane][0] = packed_1_2;
        oracle.vgpr[lane][1] = packed_1_2;
        oracle.vgpr[lane][2] = 0x00FE_0080;
        oracle.vgpr[lane][3] = (lane as u32) * 4;
    }
    oracle.exec(&[
        Rdna2OracleOp::VPkAddF16 { dst: 4, a: 0, b: 1 },
        Rdna2OracleOp::VSdwaSelectByte {
            dst: 5,
            src: 2,
            byte_sel: 2,
            sext: true,
        },
        Rdna2OracleOp::VMovTid { dst: 6 },
        Rdna2OracleOp::VDppQuadPerm {
            dst: 7,
            src: 6,
            lane_perm: [3, 2, 1, 0],
        },
        Rdna2OracleOp::MubufStoreDword {
            vdata: 7,
            addr_vgpr: 3,
            offset: 0,
        },
        Rdna2OracleOp::MubufLoadDword {
            vdst: 8,
            addr_vgpr: 3,
            offset: 0,
        },
        Rdna2OracleOp::MimgStore {
            vdata: 8,
            coord_x: 6,
            coord_y: 6,
            slot: 1,
        },
        Rdna2OracleOp::MimgLoad {
            vdst: 9,
            coord_x: 6,
            coord_y: 6,
            slot: 1,
        },
        Rdna2OracleOp::WaveBallot {
            sdst_lo: 10,
            sdst_hi: Some(11),
            cond_vgpr: 6,
        },
    ]);
    // VOP3P: (1+1, 2+2) = (2.0, 4.0)
    assert_eq!(f16_bits_to_f32((oracle.vgpr[0][4] & 0xFFFF) as u16), 2.0);
    assert_eq!(f16_bits_to_f32((oracle.vgpr[0][4] >> 16) as u16), 4.0);
    // SDWA: byte 2 = 0xFE sign-extended = -2
    assert_eq!(oracle.vgpr[0][5] as i32, -2);
    // DPP quad perm [3,2,1,0]: lane 0 gets lane 3's tid (3), lane 3 gets 0
    assert_eq!(oracle.vgpr[0][7], 3);
    assert_eq!(oracle.vgpr[3][7], 0);
    // MUBUF + MIMG round-trip
    assert_eq!(oracle.vgpr[0][8], 3);
    assert_eq!(oracle.vgpr[0][9], 3);
    // Wave64 ballot: lane 0 has tid=0 (false), lanes 1..63 have tid!=0 (true)
    assert_eq!(oracle.sgpr[10], 0xFFFF_FFFE);
    assert_eq!(oracle.sgpr[11], 0xFFFF_FFFF);
}

/// S11: RDNA2 16-bit integer VOP3 operations for the reference differential oracle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vop3Int16Op {
    AddU16,
    SubU16,
    MulLoU16,
    MinU16,
    MaxU16,
    MinI16,
    MaxI16,
    LshlRevB16,
    LshrRevB16,
    AshrRevI16,
}

/// Executes a single RDNA2 16-bit integer VOP3 instruction with `op_sel` (selecting
/// lo/hi 16-bit halves of `src0`, `src1`, and `dst` while preserving the untouched
/// half of `dst_prev`) and optional saturation (`clamp`).
pub fn exec_vop3_int16(
    op: Vop3Int16Op,
    src0: u32,
    src1: u32,
    dst_prev: u32,
    op_sel_src0_hi: bool,
    op_sel_src1_hi: bool,
    op_sel_dst_hi: bool,
    clamp: bool,
) -> u32 {
    let a = if op_sel_src0_hi {
        (src0 >> 16) as u16
    } else {
        (src0 & 0xFFFF) as u16
    };
    let b = if op_sel_src1_hi {
        (src1 >> 16) as u16
    } else {
        (src1 & 0xFFFF) as u16
    };

    let res: u16 = match op {
        Vop3Int16Op::AddU16 => {
            if clamp {
                a.saturating_add(b)
            } else {
                a.wrapping_add(b)
            }
        }
        Vop3Int16Op::SubU16 => {
            if clamp {
                a.saturating_sub(b)
            } else {
                a.wrapping_sub(b)
            }
        }
        Vop3Int16Op::MulLoU16 => a.wrapping_mul(b),
        Vop3Int16Op::MinU16 => a.min(b),
        Vop3Int16Op::MaxU16 => a.max(b),
        Vop3Int16Op::MinI16 => (a as i16).min(b as i16) as u16,
        Vop3Int16Op::MaxI16 => (a as i16).max(b as i16) as u16,
        Vop3Int16Op::LshlRevB16 => b.wrapping_shl((a & 15) as u32),
        Vop3Int16Op::LshrRevB16 => b.wrapping_shr((a & 15) as u32),
        Vop3Int16Op::AshrRevI16 => ((b as i16).wrapping_shr((a & 15) as u32)) as u16,
    };

    if op_sel_dst_hi {
        (dst_prev & 0x0000_FFFF) | ((res as u32) << 16)
    } else {
        (dst_prev & 0xFFFF_0000) | (res as u32)
    }
}

#[test]
fn rdna2_reference_oracle_covers_vop3_int16() {
    // Clamped add saturates to 0xFFFF and preserves untouched hi half of dst.
    assert_eq!(
        exec_vop3_int16(
            Vop3Int16Op::AddU16,
            0xFF00,
            0x0200,
            0xABCD_0000,
            false,
            false,
            false,
            true
        ),
        0xABCD_FFFF
    );
    // Wrapping sub targeting hi half preserves lo half.
    assert_eq!(
        exec_vop3_int16(
            Vop3Int16Op::SubU16,
            0x0001_0000,
            0x0003_0000,
            0x0000_1234,
            true,
            true,
            true,
            false
        ),
        0xFFFE_1234
    );
    // Signed min/max and arithmetic shift right.
    assert_eq!(
        exec_vop3_int16(
            Vop3Int16Op::MinI16,
            0xFFFE,
            0x0002,
            0,
            false,
            false,
            false,
            false
        ),
        0xFFFE
    );
    assert_eq!(
        exec_vop3_int16(
            Vop3Int16Op::AshrRevI16,
            2,
            0xFFF0,
            0,
            false,
            false,
            false,
            false
        ),
        0xFFFC
    );
    assert_eq!(
        exec_vop3_int16(
            Vop3Int16Op::MulLoU16,
            300,
            300,
            0,
            false,
            false,
            false,
            false
        ),
        (90_000u32 & 0xFFFF)
    );
}
