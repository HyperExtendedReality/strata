//! Lowering of the extended instruction families ([`crate::ext`]) and of f64
//! vector ALU operations into Strata's SSA IR.

use super::*;
use crate::alu::{F64Op, F64Prim};
use crate::ext::{AtomicKind, ExtInst, Mem, MovRel, PackedMods, PackedOp};

/// `1 / (2 pi)` as an inline constant: the f32 bits and the f64 value they
/// stand for in a double operation.
const INV_2PI_F32: u32 = 0x3e22_f983;
const INV_2PI_F64: u64 = 0x3fc4_5f30_6dc9_c882;
/// Largest double below 1.0.
const BELOW_ONE_F64: u64 = 0x3fef_ffff_ffff_ffff;

enum Addr {
    /// Device address (`u64`).
    Bda(ValueId),
    /// LDS byte address (`u32`).
    Lds(ValueId),
    Scratch(i32),
}

impl Builder {
    pub(super) fn lower_extended(&mut self, pc: usize, x: &ExtInst) -> Result<(), LowerError> {
        match *x {
            ExtInst::Packed { op, dst, src, mods } => self.lower_packed(op, dst, src, mods),
            ExtInst::SubLoad {
                mem,
                dst,
                bytes,
                signed,
                d16,
            } => self.lower_sub_load(mem, dst, bytes, signed, d16),
            ExtInst::SubStore {
                mem,
                vdata,
                bytes,
                high,
            } => self.lower_sub_store(mem, vdata, bytes, high),
            ExtInst::Atomic {
                mem,
                kind,
                wide,
                a,
                b,
                dst,
            } => self.lower_rmw(pc, mem, kind, wide, a, b, dst)?,
            ExtInst::TypedD16 {
                mem,
                store,
                vdata,
                count,
                format,
                high,
            } => self.lower_typed_d16(pc, mem, store, vdata, count, format, high)?,
            ExtInst::GlobalAddTid {
                vreg,
                saddr,
                offset,
                store,
            } => {
                let base = match saddr {
                    Some(s) => {
                        let (lo, hi) = (self.read_sgpr(s), self.read_sgpr(s + 1));
                        self.pack64(lo, hi)
                    }
                    None => self.k64(0),
                };
                let lane = self.alu(Ty::U32, AluOp::LaneId64, &[]);
                let scaled = self.shlk(lane, 2);
                let scaled = self.zext64(scaled);
                let fixed = self.k64(offset as i64 as u64);
                let a = self.e(Ty::U64, SsaOp::AddU64(base, scaled));
                let ea = self.e(Ty::U64, SsaOp::AddU64(a, fixed));
                if store {
                    let v = self.read_vgpr(vreg);
                    self.guarded(|b| b.bda_store_n(ea, 0, vec![v]));
                } else {
                    let v = self.load_where(None, |b| b.bda_load_n(ea, 0, 1))[0];
                    self.write_vgpr(vreg, v);
                }
            }
            ExtInst::DsAddTid {
                vreg,
                offset,
                store,
            } => {
                let m0 = self.read_sgpr(124);
                let base = self.andk(m0, 0xffff);
                let lane = self.alu(Ty::U32, AluOp::LaneId64, &[]);
                let scaled = self.shlk(lane, 2);
                let fixed = self.k(u32::from(offset));
                let a = self.add(base, scaled);
                let ea = self.add(a, fixed);
                if store {
                    let v = self.read_vgpr(vreg);
                    self.guarded(|b| {
                        b.e(
                            Ty::U32,
                            SsaOp::LdsStoreU32 {
                                byte_addr: ea,
                                val: v,
                            },
                        );
                    });
                } else {
                    let v = self.e(Ty::U32, SsaOp::LdsLoadU32 { byte_addr: ea });
                    self.write_vgpr(vreg, v);
                }
            }
            ExtInst::MovRel {
                kind,
                dst,
                src,
                wide,
            } => {
                for k in 0..if wide { 2 } else { 1 } {
                    self.mov_rel(kind, dst.saturating_add(k), src.saturating_add(k));
                }
            }
            ExtInst::InterpF16 {
                dst,
                attr,
                chan,
                attr_high,
                last,
                high,
                mods,
            } => {
                if self.m.stage != Stage::Pixel {
                    return Err(LowerError::Unsupported {
                        pc,
                        desc: "v_interp outside a pixel shader",
                    });
                }
                let (loc, chan) = self.input_place(attr, chan);
                self.m.inputs.entry(loc).or_insert(true);
                // P0 + i (P1 - P0) + j (P2 - P0) of the half each vertex has.
                let [p0, p1, p2] = [0, 1, 2].map(|vertex| {
                    let v = self.e(
                        Ty::U32,
                        SsaOp::StageInput(StageInput::AttrVertex { loc, chan, vertex }),
                    );
                    self.half(v, attr_high)
                });
                let [i, j] = [1, 2].map(|n| {
                    let w = self.e(Ty::U32, SsaOp::StageInput(StageInput::Barycentric(n)));
                    self.u2f(w)
                });
                let p10 = self.e(Ty::F32, SsaOp::SubF32(p1, p0));
                let p20 = self.e(Ty::F32, SsaOp::SubF32(p2, p0));
                let f = self.fma(i, p10, p0);
                let f = self.fma(j, p20, f);
                if last {
                    let f = self.half_mods(f, mods);
                    let f = self.half_rounded(f);
                    let h = self.half_bits(f);
                    self.write_half(dst, h, high);
                } else {
                    // The `p1` half: `p2` interpolates the attribute whole.
                    let v = self.f2u(f);
                    self.write_vgpr(dst, v);
                }
            }
        }
        Ok(())
    }

    // --- Memory -----------------------------------------------------------

    fn ext_addr(&mut self, mem: Mem) -> Addr {
        match mem {
            Mem::Buffer {
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
            } => Addr::Bda(self.build_mubuf_addr(srsrc, vaddr, soffset, offset, offen, idxen)),
            Mem::Global {
                vaddr,
                saddr,
                offset,
            } => {
                let base = self.build_bda_addr(vaddr, saddr);
                if offset == 0 {
                    Addr::Bda(base)
                } else {
                    let off = self.k64(offset as i64 as u64);
                    Addr::Bda(self.e(Ty::U64, SsaOp::AddU64(base, off)))
                }
            }
            Mem::Scratch { offset } => Addr::Scratch(offset),
            Mem::Lds { addr, offset } => Addr::Lds(self.lds_addr(addr, u32::from(offset))),
        }
    }

    /// The V# range check a load through `mem` needs (`None`: not a
    /// buffer).
    fn ext_load_range(&mut self, mem: Mem) -> Option<ValueId> {
        match mem {
            Mem::Buffer {
                vaddr,
                srsrc,
                offset,
                offen,
                idxen,
                ..
            } => Some(self.mubuf_in_range(srsrc, vaddr, offset, offen, idxen)),
            _ => None,
        }
    }

    /// The same for a store or atomic whose first component is `width` bytes.
    fn ext_store_range(&mut self, mem: Mem, width: u32) -> Option<ValueId> {
        match mem {
            Mem::Buffer {
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
            } => {
                let width = self.k(width);
                Some(self.mubuf_store_in_range(srsrc, vaddr, soffset, offset, offen, idxen, width))
            }
            _ => None,
        }
    }

    /// `(dword-aligned device address, bit shift of the field)`. A halfword
    /// ignores address bit 0, so a field never straddles its dword.
    pub(in crate::ssa) fn bda_field(&mut self, ea: ValueId, bytes: u8) -> (ValueId, ValueId) {
        let mask = self.k64(!3);
        let aligned = self.alu(Ty::U64, AluOp::And64, &[ea, mask]);
        let lo = self.lo64(ea);
        let byte = self.andk(lo, 4 - u32::from(bytes));
        (aligned, self.shlk(byte, 3))
    }

    fn scratch_slot(&mut self, offset: i32) -> u32 {
        self.spill_frame.record_access(offset & !3, 1)
    }

    fn lower_sub_load(&mut self, mem: Mem, dst: u8, bytes: u8, signed: bool, d16: Option<bool>) {
        let (word, shift) = match self.ext_addr(mem) {
            Addr::Bda(ea) => {
                let (aligned, shift) = self.bda_field(ea, bytes);
                let inside = self.ext_load_range(mem);
                let word = self.load_where(inside, |b| b.bda_load_n(aligned, 0, 1))[0];
                (word, shift)
            }
            Addr::Lds(ea) => {
                let aligned = self.andk(ea, !3);
                let word = self.e(Ty::U32, SsaOp::LdsLoadU32 { byte_addr: aligned });
                let byte = self.andk(ea, 4 - u32::from(bytes));
                (word, self.shlk(byte, 3))
            }
            Addr::Scratch(offset) => {
                let slot = self.scratch_slot(offset);
                let word = self.e(Ty::U32, SsaOp::SpillLoad { slot });
                let byte = (offset as u32) & (4 - u32::from(bytes));
                (word, self.k(byte * 8))
            }
        };
        let width = self.k(u32::from(bytes) * 8);
        let op = if signed {
            SsaOp::BfeI32 {
                src: word,
                offset: shift,
                width,
            }
        } else {
            SsaOp::BfeU32 {
                src: word,
                offset: shift,
                width,
            }
        };
        let value = self.e(Ty::U32, op);
        match d16 {
            None => self.write_vgpr(dst, value),
            Some(high) => {
                let half = self.andk(value, 0xffff);
                self.write_half(dst, half, high);
            }
        }
    }

    fn lower_sub_store(&mut self, mem: Mem, vdata: u8, bytes: u8, high: bool) {
        let raw = self.read_vgpr(vdata);
        let val = if high { self.shrk(raw, 16) } else { raw };
        match self.ext_addr(mem) {
            Addr::Bda(ea) => {
                let (aligned, _) = self.bda_field(ea, bytes);
                let mask = self.k64(!u64::from(bytes - 1));
                let ea = self.alu(Ty::U64, AluOp::And64, &[ea, mask]);
                let inside = self.ext_store_range(mem, u32::from(bytes));
                self.store_where(inside, |b| b.store_sub_dword(ea, val, bytes, Some(aligned)));
            }
            Addr::Lds(ea) => {
                let ea = self.andk(ea, !u32::from(bytes - 1));
                self.guarded(|b| b.store_sub_dword(ea, val, bytes, None));
            }
            Addr::Scratch(offset) => {
                let slot = self.scratch_slot(offset);
                let shift = ((offset as u32) & (4 - u32::from(bytes))) * 8;
                self.guarded(|b| {
                    let old = b.e(Ty::U32, SsaOp::SpillLoad { slot });
                    let (o, w) = (b.k(shift), b.k(u32::from(bytes) * 8));
                    let new = b.alu(Ty::U32, AluOp::BitFieldInsert, &[old, val, o, w]);
                    b.e(Ty::U32, SsaOp::SpillStore { slot, val: new });
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_rmw(
        &mut self,
        pc: usize,
        mem: Mem,
        kind: AtomicKind,
        wide: bool,
        a: u8,
        b: Option<u8>,
        dst: Option<u8>,
    ) -> Result<(), LowerError> {
        let (lds, addr) = match self.ext_addr(mem) {
            Addr::Bda(ea) => (false, ea),
            Addr::Lds(ea) => (true, ea),
            _ => {
                return Err(LowerError::Unsupported {
                    pc,
                    desc: "64-bit LDS / scratch atomic",
                });
            }
        };
        let read = |s: &mut Self, reg: u8| {
            if wide {
                let (lo, hi) = (s.read_vgpr(reg), s.read_vgpr(reg.wrapping_add(1)));
                s.pack64(lo, hi)
            } else {
                s.read_vgpr(reg)
            }
        };
        let va = read(self, a);
        let vb = match b {
            Some(r) => read(self, r),
            None if wide => self.k64(0),
            None => self.k(0),
        };
        let op = AluOp::Rmw { lds, kind, wide };
        let inside = self.ext_store_range(mem, if wide { 8 } else { 4 });
        let old = if inside.is_some() {
            let v = self.load_where(inside, |s| {
                let r = s.alu(if wide { Ty::U64 } else { Ty::U32 }, op, &[addr, va, vb]);
                if wide {
                    vec![s.lo64(r), s.hi64(r)]
                } else {
                    vec![r]
                }
            });
            (v[0], v[v.len() - 1])
        } else if wide {
            self.guarded_pair(|s| {
                let r = s.alu(Ty::U64, op, &[addr, va, vb]);
                (s.lo64(r), s.hi64(r))
            })
        } else {
            let r = self.guarded_value(|s| s.alu(Ty::U32, op, &[addr, va, vb]));
            (r, r)
        };
        if let Some(d) = dst {
            self.write_vgpr(d, old.0);
            if wide {
                self.write_vgpr(d.wrapping_add(1), old.1);
            }
        }
        Ok(())
    }

    /// [`Builder::guarded_value`] for two values.
    pub(crate) fn guarded_pair(
        &mut self,
        body: impl FnOnce(&mut Self) -> (ValueId, ValueId),
    ) -> (ValueId, ValueId) {
        if self.exec_is_all_true {
            return body(self);
        }
        let zero = self.k(0);
        let head = self.cur_block;
        let then = self.m.new_block();
        let merge = self.m.new_block();
        self.m.blocks[head].term = Terminator::BranchCond {
            cond: self.exec_lane,
            true_block: then,
            false_block: merge,
            merge_block: merge,
        };
        self.cur_block = then;
        let (x, y) = body(self);
        let end = self.cur_block;
        self.m.blocks[end].term = Terminator::Branch(merge);
        self.cur_block = merge;
        let phi = |s: &mut Self, v| {
            s.e(
                Ty::U32,
                SsaOp::Phi {
                    incoming: vec![(end, v), (head, zero)],
                },
            )
        };
        (phi(self, x), phi(self, y))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_typed_d16(
        &mut self,
        pc: usize,
        mem: Mem,
        store: bool,
        vdata: u8,
        count: u8,
        format: u8,
        high: bool,
    ) -> Result<(), LowerError> {
        let unsupported = LowerError::Unsupported {
            pc,
            desc: "tbuffer d16 format (packed / unknown)",
        };
        let Addr::Bda(addr) = self.ext_addr(mem) else {
            return Err(unsupported);
        };
        // The V#'s format (`buffer_*_format_d16_*`), read as the shader runs.
        let vsharp = match mem {
            Mem::Buffer { srsrc, .. } if format == VSHARP_FORMAT => {
                Some(self.vsharp_element(srsrc))
            }
            _ => None,
        };
        let plain = gfx10_format(u16::from(format));
        let packed = gfx10_packed_format(u16::from(format));
        let signed = plain.is_some_and(|f| f.num == NumFormat::Sint)
            || matches!(
                packed,
                Some(PackedFormat::Sint2_10_10_10 | PackedFormat::Sint10_10_10_2)
            );
        let integer = signed
            || plain.is_some_and(|f| f.num == NumFormat::Uint)
            || matches!(
                packed,
                Some(PackedFormat::Uint2_10_10_10 | PackedFormat::Uint10_10_10_2)
            );
        // `_d16_hi_x`'s one component is the register's high half.
        let at = |k: u8| (vdata.wrapping_add(k / 2), high || k % 2 == 1);
        if !store {
            let inside = self.ext_load_range(mem);
            let (vals, runtime_integer) = if let Some(element) = &vsharp {
                let Some(inside) = inside else {
                    return Err(unsupported);
                };
                let (vals, integer) = self.vsharp_load(element, addr, inside, count);
                (vals, Some(integer))
            } else {
                let mut known = true;
                let vals = self.load_where(inside, |b| {
                    if let Some(info) = plain {
                        b.typed_load(addr, info, count)
                    } else if let Some(v) = packed.and_then(|p| b.typed_load_packed(addr, p, count))
                    {
                        v
                    } else {
                        known = false;
                        Vec::new()
                    }
                });
                if !known {
                    return Err(unsupported);
                }
                (vals, None)
            };
            let halves: Vec<_> = vals
                .into_iter()
                .map(|v| match runtime_integer {
                    Some(is_integer) => {
                        let low = self.andk(v, 0xffff);
                        let f = self.u2f(v);
                        let half = self.half_bits(f);
                        self.sel(is_integer, low, half)
                    }
                    None if integer => self.andk(v, 0xffff),
                    None => {
                        let f = self.u2f(v);
                        self.half_bits(f)
                    }
                })
                .collect();
            for (k, half) in (0u8..).zip(halves) {
                let (reg, hi) = at(k);
                self.write_half(reg, half, hi);
            }
            return Ok(());
        }
        let is_integer = vsharp.as_ref().map(|e| self.vsharp_integer(e));
        let vals: Vec<ValueId> = (0..count)
            .map(|k| {
                let (reg, hi) = at(k);
                let raw = self.read_vgpr(reg);
                let low = if hi { self.shrk(raw, 16) } else { raw };
                if let Some((uint, sint)) = is_integer {
                    let zext = self.andk(low, 0xffff);
                    let sext = self.sbfe(low, 0, 16);
                    let f = self.half(raw, hi);
                    let float = self.f2u(f);
                    let v = self.sel(uint, zext, float);
                    self.sel(sint, sext, v)
                } else if integer {
                    if signed {
                        self.sbfe(low, 0, 16)
                    } else {
                        self.andk(low, 0xffff)
                    }
                } else {
                    let f = self.half(raw, hi);
                    self.f2u(f)
                }
            })
            .collect();
        if let Some(element) = &vsharp {
            let width = self.vsharp_store_width(element);
            let Mem::Buffer {
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
            } = mem
            else {
                return Err(unsupported);
            };
            let inside =
                self.mubuf_store_in_range(srsrc, vaddr, soffset, offset, offen, idxen, width);
            self.vsharp_store(element, addr, inside, &vals);
            return Ok(());
        }
        let inside = self.ext_store_range(mem, typed_store_width(format));
        let mut written = true;
        self.store_where(inside, |b| {
            written = b.write_typed_values(addr, format, &vals)
        });
        if !written {
            return Err(unsupported);
        }
        Ok(())
    }

    // --- `M0`-relative moves ----------------------------------------------

    /// `registers[base + offset]`, chosen among the registers from `base` up
    /// that the program has touched.
    fn relative_read(&mut self, scalar: bool, base: u8, offset: ValueId) -> ValueId {
        let direct = |s: &mut Self, r: u8| {
            if scalar {
                s.read_sgpr(r)
            } else {
                s.read_vgpr(r)
            }
        };
        if let Some(k) = self.const_of(offset) {
            let r = base.saturating_add(k.min(255) as u8);
            return direct(self, r);
        }
        let mut value = direct(self, base);
        for r in self.touched_above(scalar, base) {
            let v = direct(self, r);
            let hit = self.eqk(offset, u32::from(r - base));
            value = self.sel(hit, v, value);
        }
        value
    }

    fn relative_write(&mut self, scalar: bool, base: u8, offset: ValueId, value: ValueId) {
        if let Some(k) = self.const_of(offset) {
            let r = base.saturating_add(k.min(255) as u8);
            if scalar {
                self.write_sgpr(r, value);
            } else {
                self.write_vgpr(r, value);
            }
            return;
        }
        let mut regs = vec![base];
        regs.extend(self.touched_above(scalar, base));
        for r in regs {
            let hit = self.eqk(offset, u32::from(r - base));
            if scalar {
                let old = self.read_sgpr(r);
                let v = self.sel(hit, value, old);
                self.write_sgpr(r, v);
            } else {
                let old = self.read_vgpr(r);
                let v = self.sel(hit, value, old);
                self.write_vgpr(r, v);
            }
        }
    }

    fn touched_above(&self, scalar: bool, base: u8) -> Vec<u8> {
        let map = if scalar { &self.sgpr } else { &self.vgpr };
        // SGPRs stop below VCC / M0 / EXEC.
        let limit = if scalar { 106 } else { u8::MAX };
        let later = (!scalar).then_some(&self.relative_vgprs);
        let mut regs: Vec<u8> = map
            .keys()
            .chain(later.into_iter().flatten())
            .copied()
            .filter(|&r| r > base && r < limit)
            .collect();
        regs.sort_unstable();
        regs.dedup();
        regs
    }

    fn mov_rel(&mut self, kind: MovRel, dst: u8, src: u8) {
        let m0 = self.read_sgpr(124);
        let scalar = matches!(
            kind,
            MovRel::ScalarSrc | MovRel::ScalarDst | MovRel::ScalarBoth
        );
        let (src_off, dst_off) = match kind {
            MovRel::VectorSrc | MovRel::ScalarSrc => (Some(m0), None),
            MovRel::VectorDst | MovRel::ScalarDst => (None, Some(m0)),
            MovRel::VectorBoth => (Some(m0), Some(m0)),
            MovRel::VectorSplit | MovRel::ScalarBoth => {
                let s = self.andk(m0, 0x3ff);
                let d = self.bfe(m0, 16, 10);
                (Some(s), Some(d))
            }
        };
        let value = match src_off {
            Some(o) => self.relative_read(scalar, src, o),
            None if scalar => self.read_sgpr(src),
            None => self.read_vgpr(src),
        };
        match dst_off {
            Some(o) => self.relative_write(scalar, dst, o, value),
            None if scalar => self.write_sgpr(dst, value),
            None => self.write_vgpr(dst, value),
        }
    }

    pub(super) fn lower_valu_movrel(&mut self, op: ValuOp, dst: u8, src: Operand) {
        let kind = match op {
            ValuOp::Movrels => MovRel::VectorSrc,
            ValuOp::Movreld => MovRel::VectorDst,
            ValuOp::Movrelsd => MovRel::VectorBoth,
            _ => MovRel::VectorSplit,
        };
        match src {
            Operand::Vgpr(s) => self.mov_rel(kind, dst, s),
            // `v_movreld` may move a constant or scalar.
            other => {
                let value = self.read_op_u32(other);
                if kind == MovRel::VectorDst {
                    let m0 = self.read_sgpr(124);
                    self.relative_write(false, dst, m0, value);
                } else {
                    self.write_vgpr(dst, value);
                }
            }
        }
    }

    // --- Packed (VOP3P) ---------------------------------------------------

    /// One 16-bit lane of a packed integer source, zero-extended.
    fn lane16(&mut self, raw: ValueId, high: bool) -> ValueId {
        let v = if high { self.shrk(raw, 16) } else { raw };
        self.andk(v, 0xffff)
    }

    fn pack16(&mut self, lo: ValueId, hi: ValueId) -> ValueId {
        let lo = self.andk(lo, 0xffff);
        let hi = self.shlk(hi, 16);
        self.or(lo, hi)
    }

    /// 32-bit add that saturates at the type's bounds.
    pub(super) fn add_saturate(&mut self, a: ValueId, b: ValueId, signed: bool) -> ValueId {
        let sum = self.add(a, b);
        if !signed {
            let wrapped = self.cmpu(CmpOp::Lt, sum, a);
            let max = self.k(u32::MAX);
            return self.sel(wrapped, max, sum);
        }
        // Overflow iff both operands' signs differ from the sum's.
        let x = self.xor(a, sum);
        let y = self.xor(b, sum);
        let both = self.and(x, y);
        let zero = self.k(0);
        let over = self.cmps(CmpOp::Lt, both, zero);
        let neg = self.cmps(CmpOp::Lt, a, zero);
        let (min, max) = (self.k(0x8000_0000), self.k(0x7fff_ffff));
        let bound = self.sel(neg, min, max);
        self.sel(over, bound, sum)
    }

    fn int_lane(&mut self, op: PackedOp, v: [ValueId; 3], clamp: bool) -> ValueId {
        use PackedOp as P;
        let [a, b, c] = v;
        let signed = matches!(
            op,
            P::MadI16 | P::AddI16 | P::SubI16 | P::AshrrevI16 | P::MaxI16 | P::MinI16
        );
        // Widen to 32 bits as the operation reads its lanes.
        let ext = |s: &mut Self, v| if signed { s.sbfe(v, 0, 16) } else { v };
        let (x, y, z) = (ext(self, a), ext(self, b), ext(self, c));
        let r = match op {
            P::MadI16 | P::MadU16 => {
                let p = self.mul(x, y);
                self.add(p, z)
            }
            P::MulLoU16 => self.mul(x, y),
            P::AddI16 | P::AddU16 => self.add(x, y),
            P::SubI16 | P::SubU16 => self.sub(x, y),
            P::LshlrevB16 => {
                let s = self.andk(a, 15);
                self.shl(b, s)
            }
            P::LshrrevB16 => {
                let s = self.andk(a, 15);
                self.shr(b, s)
            }
            P::AshrrevI16 => {
                let s = self.andk(a, 15);
                self.sar(y, s)
            }
            P::MaxI16 => self.smax(x, y),
            P::MinI16 => self.smin(x, y),
            P::MaxU16 => self.umax(x, y),
            P::MinU16 => self.umin(x, y),
            _ => unreachable!("not a packed integer op"),
        };
        if !clamp {
            return r;
        }
        match op {
            P::AddI16 | P::SubI16 | P::MadI16 => {
                let (lo, hi) = (self.k(-32768i32 as u32), self.k(32767));
                let r = self.smax(r, lo);
                self.smin(r, hi)
            }
            P::AddU16 | P::MadU16 => {
                let hi = self.k(0xffff);
                self.umin(r, hi)
            }
            P::SubU16 => {
                let under = self.cmpu(CmpOp::Lt, x, y);
                let zero = self.k(0);
                self.sel(under, zero, r)
            }
            _ => r,
        }
    }

    fn lower_packed(&mut self, op: PackedOp, dst: u8, src: [Operand; 3], mods: PackedMods) {
        use PackedOp as P;
        let bit = |m: u8, i: usize| m & (1 << i) != 0;
        // A half float source takes an inline constant as its f16 word, whose
        // high half is 0 where OP_SEL picks it.
        let half_source = |i: usize| match op {
            P::FmaF16 | P::FmacF16 | P::AddF16 | P::MulF16 | P::MinF16 | P::MaxF16 => true,
            P::Dot2F32F16 => i < 2,
            P::FmaMixF32 | P::FmaMixLoF16 | P::FmaMixHiF16 => bit(mods.opsel_hi, i),
            _ => false,
        };
        let raw = [0, 1, 2].map(|i| {
            self.src16 = half_source(i);
            let v = self.read_op_u32(src[i]);
            self.src16 = false;
            v
        });
        match op {
            P::MadI16
            | P::MadU16
            | P::MulLoU16
            | P::AddI16
            | P::SubI16
            | P::AddU16
            | P::SubU16
            | P::LshlrevB16
            | P::LshrrevB16
            | P::AshrrevI16
            | P::MaxI16
            | P::MinI16
            | P::MaxU16
            | P::MinU16 => {
                let lanes = [mods.opsel, mods.opsel_hi].map(|sel| {
                    let v = [0, 1, 2].map(|i| self.lane16(raw[i], bit(sel, i)));
                    self.int_lane(op, v, mods.clamp)
                });
                let r = self.pack16(lanes[0], lanes[1]);
                self.write_vgpr(dst, r);
            }
            P::FmaF16 | P::FmacF16 | P::AddF16 | P::MulF16 | P::MinF16 | P::MaxF16 => {
                let lanes =
                    [(mods.opsel, mods.neg), (mods.opsel_hi, mods.neg_hi)].map(|(sel, neg)| {
                        let v = [0, 1, 2].map(|i| {
                            let f = self.half(raw[i], bit(sel, i));
                            if bit(neg, i) {
                                self.alu(Ty::F32, AluOp::Neg, &[f])
                            } else {
                                f
                            }
                        });
                        let r = match op {
                            P::FmaF16 | P::FmacF16 => self.fma(v[0], v[1], v[2]),
                            P::AddF16 => self.fadd(v[0], v[1]),
                            P::MulF16 => self.fmul(v[0], v[1]),
                            P::MinF16 => self.fmin(v[0], v[1]),
                            _ => self.fmax(v[0], v[1]),
                        };
                        let r = if mods.clamp {
                            self.fclamp(r, 0.0, 1.0)
                        } else {
                            r
                        };
                        self.half_rounded(r)
                    });
                let r = self.e(Ty::U32, SsaOp::PackHalf2x16(lanes[0], lanes[1]));
                self.write_vgpr(dst, r);
            }
            P::Dot2F32F16 => {
                let [a, b] = [0, 1]
                    .map(|i| [mods.opsel, mods.opsel_hi].map(|sel| self.half(raw[i], bit(sel, i))));
                let acc = self.u2f(raw[2]);
                let p = self.fma(a[0], b[0], acc);
                let mut r = self.fma(a[1], b[1], p);
                if mods.clamp {
                    r = self.fclamp(r, 0.0, 1.0);
                }
                let r = self.f2u(r);
                self.write_vgpr(dst, r);
            }
            P::Dot2I32I16
            | P::Dot2U32U16
            | P::Dot4I32I8
            | P::Dot4U32U8
            | P::Dot8I32I4
            | P::Dot8U32U4 => {
                let signed = matches!(op, P::Dot2I32I16 | P::Dot4I32I8 | P::Dot8I32I4);
                let width = match op {
                    P::Dot2I32I16 | P::Dot2U32U16 => 16,
                    P::Dot4I32I8 | P::Dot4U32U8 => 8,
                    _ => 4,
                };
                let mut sum = self.k(0);
                for lane in 0..32 / width {
                    let [x, y] = [raw[0], raw[1]].map(|v| {
                        if signed {
                            self.sbfe(v, lane * width, width)
                        } else {
                            self.bfe(v, lane * width, width)
                        }
                    });
                    let p = self.mul(x, y);
                    sum = self.add(sum, p);
                }
                let r = if mods.clamp {
                    self.add_saturate(raw[2], sum, signed)
                } else {
                    self.add(raw[2], sum)
                };
                self.write_vgpr(dst, r);
            }
            P::FmaMixF32 | P::FmaMixLoF16 | P::FmaMixHiF16 => {
                let v = [0, 1, 2].map(|i| {
                    let mut f = if bit(mods.opsel_hi, i) {
                        self.half(raw[i], bit(mods.opsel, i))
                    } else {
                        self.u2f(raw[i])
                    };
                    if bit(mods.neg_hi, i) {
                        f = self.alu(Ty::F32, AluOp::Abs, &[f]);
                    }
                    if bit(mods.neg, i) {
                        f = self.alu(Ty::F32, AluOp::Neg, &[f]);
                    }
                    f
                });
                let mut r = self.fma(v[0], v[1], v[2]);
                if mods.clamp {
                    r = self.fclamp(r, 0.0, 1.0);
                }
                if op == P::FmaMixF32 {
                    let r = self.f2u(r);
                    self.write_vgpr(dst, r);
                } else {
                    let r = self.half_rounded(r);
                    let h = self.half_bits(r);
                    self.write_half(dst, h, op == P::FmaMixHiF16);
                }
            }
        }
    }

    // --- f64 --------------------------------------------------------------

    /// A double operand as `u64` bits, with the source modifiers applied.
    fn read_f64(&mut self, src: Operand, mods: Vop3Mods, i: u8) -> ValueId {
        let bits = match src {
            Operand::InlineFloat(INV_2PI_F32) => self.k64(INV_2PI_F64),
            Operand::InlineFloat(f) => self.k64(f64::from(f32::from_bits(f)).to_bits()),
            // A literal supplies the high dword.
            Operand::Literal(l) => self.k64(u64::from(l) << 32),
            other => self.read_v64(other),
        };
        let abs = mods.abs & (1 << i) != 0;
        let neg = mods.neg & (1 << i) != 0;
        if !abs && !neg {
            return bits;
        }
        let (lo, mut hi) = (self.lo64(bits), self.hi64(bits));
        if abs {
            hi = self.andk(hi, 0x7fff_ffff);
        }
        if neg {
            let sign = self.k(0x8000_0000);
            hi = self.xor(hi, sign);
        }
        self.pack64(lo, hi)
    }

    fn d(&mut self, prim: F64Prim, args: &[ValueId]) -> ValueId {
        self.alu(Ty::U64, AluOp::F64(prim), args)
    }

    fn write_f64(&mut self, dst: u8, mut v: ValueId, mods: Vop3Mods) {
        let scale = match mods.omod {
            1 => Some(2.0f64),
            2 => Some(4.0),
            3 => Some(0.5),
            _ => None,
        };
        if let Some(s) = scale {
            let s = self.k64(s.to_bits());
            v = self.d(F64Prim::Mul, &[v, s]);
        }
        if mods.clamp {
            let (zero, one) = (self.k64(0), self.k64(1.0f64.to_bits()));
            let nan = self.alu(Ty::Bool, AluOp::F64(F64Prim::IsNan), &[v]);
            let m = self.d(F64Prim::Max, &[v, zero]);
            let m = self.d(F64Prim::Min, &[m, one]);
            v = self.sel64(nan, zero, m);
        }
        self.write_vgpr64(dst, v);
    }

    /// Float to integer, saturating, with NaN giving 0.
    fn f64_to_int(&mut self, x: ValueId, signed: bool) -> ValueId {
        let (lo, hi, prim) = if signed {
            (-2_147_483_648.0f64, 2_147_483_647.0f64, F64Prim::ToI32)
        } else {
            (0.0, 4_294_967_295.0, F64Prim::ToU32)
        };
        let (lo, hi) = (self.k64(lo.to_bits()), self.k64(hi.to_bits()));
        let nan = self.alu(Ty::Bool, AluOp::F64(F64Prim::IsNan), &[x]);
        let zero = self.k64(0);
        let x = self.sel64(nan, zero, x);
        let c = self.d(F64Prim::Max, &[x, lo]);
        let c = self.d(F64Prim::Min, &[c, hi]);
        self.alu(Ty::U32, AluOp::F64(prim), &[c])
    }

    pub(super) fn lower_f64(
        &mut self,
        _pc: usize,
        op: F64Op,
        dst: u8,
        sdst: Option<u8>,
        src: [Operand; 3],
        mods: Vop3Mods,
    ) -> Result<(), LowerError> {
        use F64Op as O;
        // Source modifiers are applied here, not by the 32-bit operand reads.
        let mods = match self.read_mods.take() {
            Some((m, _)) => Vop3Mods {
                abs: m.abs,
                neg: m.neg,
                ..mods
            },
            None => mods,
        };
        match op {
            O::CvtF64I32 | O::CvtF64U32 | O::CvtF64F32 => {
                let raw = self.read_op_u32(src[0]);
                let r = match op {
                    O::CvtF64I32 => self.d(F64Prim::FromI32, &[raw]),
                    O::CvtF64U32 => self.d(F64Prim::FromU32, &[raw]),
                    _ => {
                        let m = self.in_mods(raw, mods, 0);
                        let f = self.u2f(m);
                        self.d(F64Prim::FromF32, &[f])
                    }
                };
                self.write_f64(dst, r, mods);
            }
            O::CvtI32F64 | O::CvtU32F64 => {
                let x = self.read_f64(src[0], mods, 0);
                let r = self.f64_to_int(x, op == O::CvtI32F64);
                self.write_vgpr(dst, r);
            }
            O::CvtF32F64 => {
                let x = self.read_f64(src[0], mods, 0);
                let f = self.alu(Ty::F32, AluOp::F64(F64Prim::ToF32), &[x]);
                let f = self.out_mods(f, mods);
                let r = self.f2u(f);
                self.write_vgpr(dst, r);
            }
            O::Trunc | O::Ceil | O::Rndne | O::Floor | O::Sqrt | O::Rsq => {
                let x = self.read_f64(src[0], mods, 0);
                let prim = match op {
                    O::Trunc => F64Prim::Trunc,
                    O::Ceil => F64Prim::Ceil,
                    O::Rndne => F64Prim::RoundEven,
                    O::Floor => F64Prim::Floor,
                    O::Sqrt => F64Prim::Sqrt,
                    _ => F64Prim::InverseSqrt,
                };
                let r = self.d(prim, &[x]);
                self.write_f64(dst, r, mods);
            }
            O::Rcp => {
                let x = self.read_f64(src[0], mods, 0);
                let one = self.k64(1.0f64.to_bits());
                let r = self.d(F64Prim::Div, &[one, x]);
                self.write_f64(dst, r, mods);
            }
            O::Fract => {
                let x = self.read_f64(src[0], mods, 0);
                let floor = self.d(F64Prim::Floor, &[x]);
                let (lo, hi) = (self.lo64(floor), self.hi64(floor));
                let sign = self.k(0x8000_0000);
                let hi = self.xor(hi, sign);
                let neg = self.pack64(lo, hi);
                let diff = self.d(F64Prim::Add, &[x, neg]);
                let below = self.k64(BELOW_ONE_F64);
                let r = self.d(F64Prim::Min, &[diff, below]);
                let nan = self.alu(Ty::Bool, AluOp::F64(F64Prim::IsNan), &[x]);
                let r = self.sel64(nan, x, r);
                self.write_f64(dst, r, mods);
            }
            O::FrexpExp | O::FrexpMant => {
                let x = self.read_f64(src[0], mods, 0);
                let (lo, hi) = (self.lo64(x), self.hi64(x));
                let exp = self.bfe(hi, 20, 11);
                // Zero, denormal, infinity and NaN pass through / give 0.
                let zero_exp = self.eqk(exp, 0);
                let max_exp = self.eqk(exp, 0x7ff);
                let special = self.lor(zero_exp, max_exp);
                if op == O::FrexpExp {
                    let bias = self.k(1022);
                    let e = self.sub(exp, bias);
                    let zero = self.k(0);
                    let r = self.sel(special, zero, e);
                    self.write_vgpr(dst, r);
                } else {
                    let kept = self.andk(hi, 0x800f_ffff);
                    let half = self.k(1022 << 20);
                    let m = self.or(kept, half);
                    let hi = self.sel(special, hi, m);
                    let r = self.pack64(lo, hi);
                    self.write_f64(dst, r, mods);
                }
            }
            O::Add | O::Mul | O::Min | O::Max => {
                let a = self.read_f64(src[0], mods, 0);
                let b = self.read_f64(src[1], mods, 1);
                let prim = match op {
                    O::Add => F64Prim::Add,
                    O::Mul => F64Prim::Mul,
                    O::Min => F64Prim::Min,
                    _ => F64Prim::Max,
                };
                let mut r = self.d(prim, &[a, b]);
                if matches!(op, O::Min | O::Max) {
                    // One NaN operand yields the other.
                    let an = self.alu(Ty::Bool, AluOp::F64(F64Prim::IsNan), &[a]);
                    let bn = self.alu(Ty::Bool, AluOp::F64(F64Prim::IsNan), &[b]);
                    r = self.sel64(bn, a, r);
                    r = self.sel64(an, b, r);
                }
                self.write_f64(dst, r, mods);
            }
            O::Ldexp => {
                let a = self.read_f64(src[0], mods, 0);
                let e = self.read_op_u32(src[1]);
                let r = self.d(F64Prim::Ldexp, &[a, e]);
                self.write_f64(dst, r, mods);
            }
            O::Fma | O::DivFmas => {
                // `div_fmas`: no pre-scaling happened, so no post-scale.
                let [a, b, c] = [0, 1, 2].map(|i| self.read_f64(src[i], mods, i as u8));
                let r = self.d(F64Prim::Fma, &[a, b, c]);
                self.write_f64(dst, r, mods);
            }
            O::DivFixup => {
                // `src1` denominator, `src2` numerator; IEEE division gives
                // every special-case result the fixup selects.
                let den = self.read_f64(src[1], mods, 1);
                let num = self.read_f64(src[2], mods, 2);
                let r = self.d(F64Prim::Div, &[num, den]);
                self.write_f64(dst, r, mods);
            }
            O::DivScale => {
                let x = self.read_f64(src[0], mods, 0);
                self.write_f64(dst, x, mods);
                let no = self.kb(false);
                self.write_carry(sdst, no);
            }
            O::TrigPreop => {
                let two_over_pi = self.k64(std::f64::consts::FRAC_2_PI.to_bits());
                let shift = self.read_op_u32(src[1]);
                let r = self.d(F64Prim::Ldexp, &[two_over_pi, shift]);
                self.write_f64(dst, r, mods);
            }
        }
        Ok(())
    }

    /// A `v_cmp*_f64` lane bit.
    pub(super) fn cmp_f64(&mut self, op: CmpOp, src0: Operand, src1: Operand) -> ValueId {
        let mods = self.read_mods.take().map(|(m, _)| m).unwrap_or_default();
        let a = self.read_f64(src0, mods, 0);
        if op == CmpOp::Class {
            let mask = self.read_op_u32(src1);
            let (lo, hi) = (self.lo64(a), self.hi64(a));
            // Fold the low mantissa dword into bit 0: classification only
            // needs "mantissa is non-zero" and the quiet bit.
            let any = self.nz(lo);
            let any = self.b2u(any);
            let folded = self.or(hi, any);
            return self.class_test(folded, mask, 11, 20);
        }
        let b = self.read_f64(src1, mods, 1);
        let lt = |s: &mut Self, x, y| s.alu(Ty::Bool, AluOp::F64(F64Prim::Lt), &[x, y]);
        let eq = |s: &mut Self| s.alu(Ty::Bool, AluOp::F64(F64Prim::Eq), &[a, b]);
        let unordered = |s: &mut Self| {
            let an = s.alu(Ty::Bool, AluOp::F64(F64Prim::IsNan), &[a]);
            let bn = s.alu(Ty::Bool, AluOp::F64(F64Prim::IsNan), &[b]);
            s.lor(an, bn)
        };
        use CmpOp as C;
        let (base, negate) = match op {
            C::Nge => (C::Ge, true),
            C::Nlg => (C::Ne, true),
            C::Ngt => (C::Gt, true),
            C::Nle => (C::Le, true),
            C::Neq => (C::Eq, true),
            C::Nlt => (C::Lt, true),
            other => (other, false),
        };
        let r = match base {
            C::Lt => lt(self, a, b),
            C::Gt => lt(self, b, a),
            C::Eq => eq(self),
            C::Le => {
                let (l, e) = (lt(self, a, b), eq(self));
                self.lor(l, e)
            }
            C::Ge => {
                let (g, e) = (lt(self, b, a), eq(self));
                self.lor(g, e)
            }
            // `lg`: ordered and unequal.
            C::Ne => {
                let (l, g) = (lt(self, a, b), lt(self, b, a));
                self.lor(l, g)
            }
            C::U => unordered(self),
            C::O => {
                let u = unordered(self);
                self.lnot(u)
            }
            C::T => self.kb(true),
            _ => self.kb(false),
        };
        if negate { self.lnot(r) } else { r }
    }
}
