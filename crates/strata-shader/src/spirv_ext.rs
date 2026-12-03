//! SPIR-V for the extended ALU primitives: f64 arithmetic, and
//! read-modify-write helper functions.
//!
//! A compare-and-swap loop is emitted as its own function so that a call can
//! sit anywhere in a block: no labels are added to the entry point, which
//! keeps its phis and structured loops intact.

use super::*;
use crate::alu::F64Prim;
use crate::ext::{AtomicKind, CasOp};

const CAP_FLOAT64: u32 = 10;
const CAP_INT64_ATOMICS: u32 = 12;

const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_CALL: u16 = 57;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_RETURN_VALUE: u16 = 254;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_F_CONVERT: u16 = 115;
const OP_F_ADD_: u16 = 129;
const OP_F_MUL_: u16 = 133;
const OP_F_ORD_EQUAL_: u16 = 180;
const OP_F_ORD_LESS_THAN_: u16 = 184;
const OP_F_ORD_GREATER_THAN_: u16 = 186;
const OP_U_GREATER_THAN_: u16 = 172;
const OP_S_GREATER_THAN_: u16 = 173;
const OP_U_GREATER_THAN_EQUAL_: u16 = 174;
const OP_S_LESS_THAN_: u16 = 177;
const OP_U_CONVERT_: u16 = 113;

/// `(lds, kind, wide)`.
type RmwKey = (bool, AtomicKind, bool);

/// Ids of the types the helper functions and f64 operations share with the
/// entry point.
#[derive(Clone, Copy)]
pub(super) struct SharedTypes {
    pub bool_: u32,
    pub u32_: u32,
    pub u64_: u32,
    pub f32_: u32,
    pub ptr_wg_u32: u32,
    pub ptr_bda_u32_block: u32,
    pub ptr_bda_u32_field: u32,
    pub lds_var: Option<u32>,
}

pub(super) struct ExtEmit {
    t: SharedTypes,
    f64_: Option<u32>,
    ptr_bda_u64: u32,
    /// Constants `0`, `1` in each width, and the two scopes.
    zero: [u32; 2],
    one: [u32; 2],
    shift32: u32,
    scope_device: u32,
    scope_wg: u32,
    semantics: u32,
    /// Helper function ids and their `OpTypeFunction`.
    functions: Vec<(RmwKey, u32, u32)>,
}

fn rmw_keys(module: &SsaModule) -> Vec<RmwKey> {
    let mut keys: Vec<RmwKey> = Vec::new();
    for inst in module.blocks.iter().flat_map(|b| &b.insts) {
        if inst.dead {
            continue;
        }
        let key = match inst.op {
            SsaOp::Alu {
                op: AluOp::Rmw { lds, kind, wide },
                ..
            } => (lds, kind, wide),
            SsaOp::BdaAtomic { op, .. } => (false, AtomicKind::Native(op), false),
            _ => continue,
        };
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys
}

fn uses_f64(module: &SsaModule) -> bool {
    module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| match i.op {
            _ if i.dead => false,
            SsaOp::Alu {
                op: AluOp::F64(_), ..
            } => true,
            SsaOp::Alu {
                op:
                    AluOp::Rmw {
                        kind: AtomicKind::Cas(c),
                        wide: true,
                        ..
                    },
                ..
            } => matches!(c, CasOp::FMin | CasOp::FMax | CasOp::FAdd | CasOp::FCmpSwap),
            _ => false,
        })
}

/// Capabilities the extended primitives need.
pub(super) fn capabilities(module: &SsaModule) -> Vec<u32> {
    let mut caps = Vec::new();
    if uses_f64(module) {
        caps.push(CAP_FLOAT64);
    }
    if rmw_keys(module).iter().any(|k| k.2) {
        caps.push(CAP_INT64_ATOMICS);
    }
    caps
}

impl ExtEmit {
    /// Declares types and constants; must precede the first `OpFunction`.
    pub(super) fn declare(w: &mut Writer, module: &SsaModule, t: SharedTypes) -> Self {
        let f64_ = uses_f64(module).then(|| {
            let id = w.id();
            w.inst(OP_TYPE_FLOAT, &[id, 64]);
            id
        });
        let keys = rmw_keys(module);
        let mut me = Self {
            t,
            f64_,
            ptr_bda_u64: 0,
            zero: [0; 2],
            one: [0; 2],
            shift32: 0,
            scope_device: 0,
            scope_wg: 0,
            semantics: 0,
            functions: Vec::new(),
        };
        if keys.is_empty() {
            return me;
        }
        let k32 = |w: &mut Writer, v: u32| {
            let id = w.id();
            w.inst(OP_CONSTANT, &[t.u32_, id, v]);
            id
        };
        me.zero[0] = k32(w, 0);
        me.one[0] = k32(w, 1);
        me.scope_device = k32(w, 1);
        me.scope_wg = k32(w, 2);
        me.semantics = k32(w, 0);
        if keys.iter().any(|k| !k.0 || k.2) {
            me.zero[1] = w.id();
            w.inst(OP_CONSTANT, &[t.u64_, me.zero[1], 0, 0]);
        }
        if keys.iter().any(|k| k.2) {
            me.one[1] = w.id();
            w.inst(OP_CONSTANT, &[t.u64_, me.one[1], 1, 0]);
            me.shift32 = w.id();
            w.inst(OP_CONSTANT, &[t.u64_, me.shift32, 32, 0]);
            me.ptr_bda_u64 = w.id();
            w.inst(
                OP_TYPE_POINTER,
                &[me.ptr_bda_u64, SC_PHYSICAL_STORAGE_BUFFER, t.u64_],
            );
        }
        // One function type per signature: duplicates are invalid.
        let mut types: Vec<((bool, bool), u32)> = Vec::new();
        for key in keys {
            let sig = (key.0, key.2);
            let fn_ty = match types.iter().find(|(s, _)| *s == sig) {
                Some(&(_, id)) => id,
                None => {
                    let id = w.id();
                    let ret = if sig.1 { t.u64_ } else { t.u32_ };
                    let addr = if sig.0 { t.u32_ } else { t.u64_ };
                    w.inst(OP_TYPE_FUNCTION, &[id, ret, addr, ret, ret]);
                    types.push((sig, id));
                    id
                }
            };
            let id = w.id();
            me.functions.push((key, id, fn_ty));
        }
        me
    }

    /// Calls the helper for `op` with `(address, a, b)`.
    pub(super) fn call(
        &self,
        w: &mut Writer,
        result_ty: u32,
        res: u32,
        key: RmwKey,
        args: [u32; 3],
    ) {
        let f = self
            .functions
            .iter()
            .find(|f| f.0 == key)
            .expect("declared helper")
            .1;
        w.inst(
            OP_FUNCTION_CALL,
            &[result_ty, res, f, args[0], args[1], args[2]],
        );
    }

    /// The helper function bodies, after the entry point's `OpFunctionEnd`.
    pub(super) fn functions(&self, w: &mut Writer, glsl_two: u32) {
        for &((lds, kind, wide), id, fn_ty) in &self.functions {
            let t = self.t;
            let ret = if wide { t.u64_ } else { t.u32_ };
            let addr_ty = if lds { t.u32_ } else { t.u64_ };
            w.inst(OP_FUNCTION, &[ret, id, 0, fn_ty]);
            let (addr, a, b) = (w.id(), w.id(), w.id());
            w.inst(OP_FUNCTION_PARAMETER, &[addr_ty, addr]);
            w.inst(OP_FUNCTION_PARAMETER, &[ret, a]);
            w.inst(OP_FUNCTION_PARAMETER, &[ret, b]);
            let entry = w.id();
            w.inst(OP_LABEL, &[entry]);
            if lds && wide {
                // 64-bit LDS read-modify-write across two adjacent u32 LDS slots.
                let dword = w.id();
                w.inst(OP_SHIFT_RIGHT_LOGICAL, &[t.u32_, dword, addr, glsl_two]);
                let dword1 = w.id();
                w.inst(OP_I_ADD, &[t.u32_, dword1, dword, self.one[0]]);
                let lds_var = t.lds_var.expect("LDS declared");
                let (ptr_lo, ptr_hi) = (w.id(), w.id());
                w.inst(OP_ACCESS_CHAIN, &[t.ptr_wg_u32, ptr_lo, lds_var, dword]);
                w.inst(OP_ACCESS_CHAIN, &[t.ptr_wg_u32, ptr_hi, lds_var, dword1]);
                let (lo, hi) = (w.id(), w.id());
                w.inst(OP_LOAD, &[t.u32_, lo, ptr_lo]);
                w.inst(OP_LOAD, &[t.u32_, hi, ptr_hi]);
                let (lo64, hi64, hi_sh, old) = (w.id(), w.id(), w.id(), w.id());
                w.inst(OP_U_CONVERT_, &[t.u64_, lo64, lo]);
                w.inst(OP_U_CONVERT_, &[t.u64_, hi64, hi]);
                w.inst(OP_SHIFT_LEFT_LOGICAL, &[t.u64_, hi_sh, hi64, self.shift32]);
                w.inst(OP_BITWISE_OR, &[t.u64_, old, lo64, hi_sh]);
                let new = match kind {
                    AtomicKind::Cas(op) => self.combine(w, op, true, old, a, b),
                    AtomicKind::Native(op) => {
                        let bin = |w: &mut Writer, code: u16, rt: u32, x: u32, y: u32| {
                            let id = w.id();
                            w.inst(code, &[rt, id, x, y]);
                            id
                        };
                        match op {
                            AtomicOp::Swap => a,
                            AtomicOp::Add => bin(w, OP_I_ADD, t.u64_, old, a),
                            AtomicOp::Sub => bin(w, OP_I_SUB, t.u64_, old, a),
                            AtomicOp::And => bin(w, OP_BITWISE_AND, t.u64_, old, a),
                            AtomicOp::Or => bin(w, OP_BITWISE_OR, t.u64_, old, a),
                            AtomicOp::Xor => bin(w, OP_BITWISE_XOR, t.u64_, old, a),
                            AtomicOp::CmpSwap => {
                                let eq = bin(w, OP_I_EQUAL, t.bool_, old, b);
                                let id = w.id();
                                w.inst(OP_SELECT, &[t.u64_, id, eq, a, old]);
                                id
                            }
                            AtomicOp::SMin | AtomicOp::SMax | AtomicOp::UMin | AtomicOp::UMax => {
                                let cmp_op = match op {
                                    AtomicOp::SMin => OP_S_LESS_THAN_,
                                    AtomicOp::SMax => OP_S_GREATER_THAN_,
                                    AtomicOp::UMin => OP_U_LESS_THAN,
                                    _ => OP_U_GREATER_THAN_,
                                };
                                let c = bin(w, cmp_op, t.bool_, a, old);
                                let id = w.id();
                                w.inst(OP_SELECT, &[t.u64_, id, c, a, old]);
                                id
                            }
                        }
                    }
                };
                let (new_lo, new_hi64, new_hi) = (w.id(), w.id(), w.id());
                w.inst(OP_U_CONVERT_, &[t.u32_, new_lo, new]);
                w.inst(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[t.u64_, new_hi64, new, self.shift32],
                );
                w.inst(OP_U_CONVERT_, &[t.u32_, new_hi, new_hi64]);
                w.inst(OP_STORE, &[ptr_lo, new_lo]);
                w.inst(OP_STORE, &[ptr_hi, new_hi]);
                w.inst(OP_RETURN_VALUE, &[old]);
                w.inst(OP_FUNCTION_END, &[]);
                continue;
            }
            let atomic_entry = if lds {
                entry
            } else {
                // A resolved null physical address cannot be dereferenced.
                let is_null = w.id();
                let null = w.id();
                let valid = w.id();
                w.inst(OP_I_EQUAL, &[t.bool_, is_null, addr, self.zero[1]]);
                w.inst(OP_SELECTION_MERGE, &[valid, 0]);
                w.inst(OP_BRANCH_CONDITIONAL, &[is_null, null, valid]);
                w.inst(OP_LABEL, &[null]);
                w.inst(OP_RETURN_VALUE, &[self.zero[usize::from(wide)]]);
                w.inst(OP_LABEL, &[valid]);
                valid
            };
            let ptr = w.id();
            let scope = if lds {
                let dword = w.id();
                w.inst(OP_SHIFT_RIGHT_LOGICAL, &[t.u32_, dword, addr, glsl_two]);
                let lds_var = t.lds_var.expect("LDS declared");
                w.inst(OP_ACCESS_CHAIN, &[t.ptr_wg_u32, ptr, lds_var, dword]);
                self.scope_wg
            } else if wide {
                w.inst(OP_CONVERT_U_TO_PTR, &[self.ptr_bda_u64, ptr, addr]);
                self.scope_device
            } else {
                let block = w.id();
                w.inst(OP_CONVERT_U_TO_PTR, &[t.ptr_bda_u32_block, block, addr]);
                w.inst(
                    OP_ACCESS_CHAIN,
                    &[t.ptr_bda_u32_field, ptr, block, self.zero[0]],
                );
                self.scope_device
            };
            let sem = self.semantics;
            match kind {
                AtomicKind::Native(op) => {
                    let res = w.id();
                    if op == AtomicOp::CmpSwap {
                        w.inst(
                            OP_ATOMIC_COMPARE_EXCHANGE,
                            &[ret, res, ptr, scope, sem, sem, a, b],
                        );
                    } else {
                        let spv = match op {
                            AtomicOp::Swap => OP_ATOMIC_EXCHANGE,
                            AtomicOp::Add => OP_ATOMIC_I_ADD,
                            AtomicOp::Sub => OP_ATOMIC_I_SUB,
                            AtomicOp::SMin => OP_ATOMIC_S_MIN,
                            AtomicOp::UMin => OP_ATOMIC_U_MIN,
                            AtomicOp::SMax => OP_ATOMIC_S_MAX,
                            AtomicOp::UMax => OP_ATOMIC_U_MAX,
                            AtomicOp::And => OP_ATOMIC_AND,
                            AtomicOp::Or => OP_ATOMIC_OR,
                            AtomicOp::Xor => OP_ATOMIC_XOR,
                            AtomicOp::CmpSwap => unreachable!(),
                        };
                        w.inst(spv, &[ret, res, ptr, scope, sem, a]);
                    }
                    w.inst(OP_RETURN_VALUE, &[res]);
                }
                AtomicKind::Cas(op) => {
                    let init = w.id();
                    w.inst(OP_ATOMIC_LOAD, &[ret, init, ptr, scope, sem]);
                    let (head, body, cont, merge) = (w.id(), w.id(), w.id(), w.id());
                    let (old, seen) = (w.id(), w.id());
                    w.inst(OP_BRANCH, &[head]);
                    w.inst(OP_LABEL, &[head]);
                    w.inst(OP_PHI, &[ret, old, init, atomic_entry, seen, cont]);
                    w.inst(OP_LOOP_MERGE, &[merge, cont, 0]);
                    w.inst(OP_BRANCH, &[body]);
                    w.inst(OP_LABEL, &[body]);
                    let new = self.combine(w, op, wide, old, a, b);
                    w.inst(
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        &[ret, seen, ptr, scope, sem, sem, new, old],
                    );
                    let same = w.id();
                    w.inst(OP_I_EQUAL, &[t.bool_, same, seen, old]);
                    w.inst(OP_BRANCH_CONDITIONAL, &[same, merge, cont]);
                    w.inst(OP_LABEL, &[cont]);
                    w.inst(OP_BRANCH, &[head]);
                    w.inst(OP_LABEL, &[merge]);
                    w.inst(OP_RETURN_VALUE, &[old]);
                }
            }
            w.inst(OP_FUNCTION_END, &[]);
        }
    }

    /// The value a compare-and-swap operation stores.
    fn combine(&self, w: &mut Writer, op: CasOp, wide: bool, old: u32, a: u32, b: u32) -> u32 {
        let t = self.t;
        let ty = if wide { t.u64_ } else { t.u32_ };
        let (zero, one) = (self.zero[usize::from(wide)], self.one[usize::from(wide)]);
        let bin = |w: &mut Writer, code: u16, rt: u32, x: u32, y: u32| {
            let id = w.id();
            w.inst(code, &[rt, id, x, y]);
            id
        };
        let sel = |w: &mut Writer, c: u32, x: u32, y: u32| {
            let id = w.id();
            w.inst(OP_SELECT, &[ty, id, c, x, y]);
            id
        };
        let cast = |w: &mut Writer, rt: u32, x: u32| {
            let id = w.id();
            w.inst(OP_BITCAST, &[rt, id, x]);
            id
        };
        match op {
            CasOp::Inc => {
                let wrap = bin(w, OP_U_GREATER_THAN_EQUAL_, t.bool_, old, a);
                let next = bin(w, OP_I_ADD, ty, old, one);
                sel(w, wrap, zero, next)
            }
            CasOp::Dec => {
                let is_zero = bin(w, OP_I_EQUAL, t.bool_, old, zero);
                let above = bin(w, OP_U_GREATER_THAN_, t.bool_, old, a);
                let wrap = bin(w, OP_LOGICAL_OR, t.bool_, is_zero, above);
                let next = bin(w, OP_I_SUB, ty, old, one);
                sel(w, wrap, a, next)
            }
            CasOp::RSub => bin(w, OP_I_SUB, ty, a, old),
            CasOp::CSub => {
                let under = bin(w, OP_U_LESS_THAN, t.bool_, old, a);
                let diff = bin(w, OP_I_SUB, ty, old, a);
                sel(w, under, zero, diff)
            }
            CasOp::MskOr => {
                let not = w.id();
                w.inst(OP_NOT, &[ty, not, a]);
                let kept = bin(w, OP_BITWISE_AND, ty, old, not);
                bin(w, OP_BITWISE_OR, ty, kept, b)
            }
            CasOp::Wrap => {
                let wrap = bin(w, OP_U_GREATER_THAN_EQUAL_, t.bool_, old, a);
                let down = bin(w, OP_I_SUB, ty, old, a);
                let up = bin(w, OP_I_ADD, ty, old, b);
                sel(w, wrap, down, up)
            }
            CasOp::FMin | CasOp::FMax | CasOp::FAdd | CasOp::FCmpSwap => {
                let ft = if wide {
                    self.f64_.expect("f64 declared")
                } else {
                    t.f32_
                };
                let fold = cast(w, ft, old);
                match op {
                    CasOp::FAdd => {
                        let fa = cast(w, ft, a);
                        let sum = bin(w, OP_F_ADD_, ft, fold, fa);
                        cast(w, ty, sum)
                    }
                    CasOp::FCmpSwap => {
                        let fb = cast(w, ft, b);
                        let eq = bin(w, OP_F_ORD_EQUAL_, t.bool_, fold, fb);
                        sel(w, eq, a, old)
                    }
                    _ => {
                        let fa = cast(w, ft, a);
                        let code = if op == CasOp::FMin {
                            OP_F_ORD_LESS_THAN_
                        } else {
                            OP_F_ORD_GREATER_THAN_
                        };
                        let take = bin(w, code, t.bool_, fa, fold);
                        sel(w, take, a, old)
                    }
                }
            }
        }
    }

    /// One f64 primitive; doubles arrive and leave as `u64` bits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn f64_op(
        &self,
        w: &mut Writer,
        glsl: u32,
        prim: F64Prim,
        result_ty: u32,
        res: u32,
        args: &[u32],
    ) {
        use F64Prim as P;
        let t = self.t;
        let d = self.f64_.expect("f64 declared");
        let double = |w: &mut Writer, x: u32| {
            let id = w.id();
            w.inst(OP_BITCAST, &[d, id, x]);
            id
        };
        // Results that are doubles come back as bits.
        let bits = |w: &mut Writer, x: u32| w.inst(OP_BITCAST, &[t.u64_, res, x]);
        match prim {
            P::Add | P::Mul | P::Div => {
                let (a, b) = (double(w, args[0]), double(w, args[1]));
                let code = match prim {
                    P::Add => OP_F_ADD_,
                    P::Mul => OP_F_MUL_,
                    _ => OP_F_DIV,
                };
                let r = w.id();
                w.inst(code, &[d, r, a, b]);
                bits(w, r);
            }
            P::Fma
            | P::Min
            | P::Max
            | P::Trunc
            | P::Ceil
            | P::RoundEven
            | P::Floor
            | P::Sqrt
            | P::InverseSqrt
            | P::Ldexp => {
                let number = match prim {
                    P::RoundEven => 2,
                    P::Trunc => 3,
                    P::Floor => 8,
                    P::Ceil => 9,
                    P::Sqrt => 31,
                    P::InverseSqrt => 32,
                    P::Min => 37,
                    P::Max => 40,
                    P::Fma => 50,
                    _ => 53,
                };
                let r = w.id();
                let mut ops = vec![d, r, glsl, number];
                for (i, &a) in args.iter().enumerate() {
                    // `ldexp`'s exponent stays an integer.
                    if prim == P::Ldexp && i == 1 {
                        ops.push(a);
                    } else {
                        ops.push(double(w, a));
                    }
                }
                w.inst(OP_EXT_INST, &ops);
                bits(w, r);
            }
            P::FromI32 | P::FromU32 | P::FromF32 => {
                let code = match prim {
                    P::FromI32 => OP_CONVERT_S_TO_F,
                    P::FromU32 => OP_CONVERT_U_TO_F,
                    _ => OP_F_CONVERT,
                };
                let r = w.id();
                w.inst(code, &[d, r, args[0]]);
                bits(w, r);
            }
            P::ToI32 | P::ToU32 | P::ToF32 => {
                let code = match prim {
                    P::ToI32 => OP_CONVERT_F_TO_S,
                    P::ToU32 => OP_CONVERT_F_TO_U,
                    _ => OP_F_CONVERT,
                };
                let a = double(w, args[0]);
                w.inst(code, &[result_ty, res, a]);
            }
            P::Lt | P::Eq => {
                let (a, b) = (double(w, args[0]), double(w, args[1]));
                let code = if prim == P::Lt {
                    OP_F_ORD_LESS_THAN_
                } else {
                    OP_F_ORD_EQUAL_
                };
                w.inst(code, &[t.bool_, res, a, b]);
            }
            P::IsNan => {
                let a = double(w, args[0]);
                w.inst(OP_IS_NAN, &[t.bool_, res, a]);
            }
        }
    }
}
