//! `buffer_{load,store}_format_*` (MUBUF): the element's format and channel selects are in the V#'s
//! word 3, so they are read as the shader runs.

use super::*;
use crate::alu::AluOp;

/// GFX10 buffer formats as runs of one layout over its number formats:
/// `(first format, formats in the run, channel widths a byte each from the
/// lowest, the run is UINT / SINT / FLOAT only)`.
const RUNS: [(u32, u32, u32, bool); 14] = [
    (1, 6, 0x08, false),
    (7, 7, 0x10, false),
    (14, 6, 0x0808, false),
    (20, 3, 0x20, true),
    (23, 7, 0x1010, false),
    (30, 7, 0x000a_0b0b, false),
    (37, 7, 0x000b_0b0a, false),
    (44, 6, 0x0a0a_0a02, false),
    (50, 6, 0x020a_0a0a, false),
    (56, 6, 0x0808_0808, false),
    (62, 3, 0x2020, true),
    (65, 7, 0x1010_1010, false),
    (72, 3, 0x0020_2020, true),
    (75, 3, 0x2020_2020, true),
];

/// `NumFormat`s in the hardware's order.
const UNORM: u32 = 0;
const SNORM: u32 = 1;
const USCALED: u32 = 2;
const SSCALED: u32 = 3;
const UINT: u32 = 4;
const SINT: u32 = 5;
const FLOAT: u32 = 6;

/// A V#'s element as the shader reads it.
pub(super) struct Element {
    word3: ValueId,
    nf: ValueId,
    /// Each channel's width and first bit (0 wide past the format's last).
    width: [ValueId; 4],
    at: [ValueId; 4],
    bytes: ValueId,
}

impl Builder {
    fn ult(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.cmpu(CmpOp::Lt, a, b)
    }

    fn pick4(&mut self, index: ValueId, v: &[ValueId; 4], otherwise: ValueId) -> ValueId {
        let mut out = otherwise;
        for (i, &x) in v.iter().enumerate() {
            let is = self.eqk(index, i as u32);
            out = self.sel(is, x, out);
        }
        out
    }

    pub(super) fn vsharp_element(&mut self, srsrc: u8) -> Element {
        let word3 = self.read_sgpr(srsrc + 3);
        let fmt = self.bfe(word3, 12, 7);
        let (mut widths, mut base) = (self.k(0), self.k(0));
        for (first, len, w, int_float) in RUNS {
            let (f, n) = (self.k(first), self.k(len));
            let d = self.sub(fmt, f);
            let inside = self.ult(d, n);
            let w = self.k(w);
            widths = self.sel(inside, w, widths);
            let b = self.k(first - if int_float { UINT } else { 0 });
            base = self.sel(inside, b, base);
        }
        let nf = self.sub(fmt, base);
        let width: [ValueId; 4] = std::array::from_fn(|c| self.bfe(widths, 8 * c as u32, 8));
        let mut total = self.k(0);
        let at = std::array::from_fn(|c| {
            let at = total;
            total = self.add(total, width[c]);
            at
        });
        let bytes = self.shrk(total, 3);
        Element {
            word3,
            nf,
            width,
            at,
            bytes,
        }
    }

    /// `(value's bits, low-`width` mask)`.
    fn width_mask(&mut self, width: ValueId) -> ValueId {
        let one = self.k(1);
        let top = self.andk(width, 31);
        let bit = self.shl(one, top);
        let low = self.sub(bit, one);
        let full = self.eqk(width, 32);
        let ones = self.k(u32::MAX);
        self.sel(full, ones, low)
    }

    fn fdiv(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.alu(Ty::F32, AluOp::FDiv, &[a, b])
    }

    fn cvt_u(&mut self, a: ValueId) -> ValueId {
        self.e(Ty::F32, SsaOp::CvtF32U32(a))
    }

    fn cvt_i(&mut self, a: ValueId) -> ValueId {
        self.e(Ty::F32, SsaOp::CvtF32I32(a))
    }

    /// The aligned address, the byte within its dword and that byte's bit.
    fn split_address(&mut self, addr: ValueId) -> (ValueId, ValueId, ValueId) {
        let mask = self.k64(!3);
        let aligned = self.alu(Ty::U64, AluOp::And64, &[addr, mask]);
        let lo = self.lo64(addr);
        let byte = self.andk(lo, 3);
        let shift = self.shlk(byte, 3);
        (aligned, byte, shift)
    }

    fn dword_at(&mut self, aligned: ValueId, i: u32) -> ValueId {
        let off = self.k64(u64::from(4 * i));
        self.e(Ty::U64, SsaOp::AddU64(aligned, off))
    }

    /// `count` channels of the element at `addr` as the V#'s `DST_SEL` picks
    /// them, as dword bits; where `in_range` is false every channel reads 0
    /// but a selected one. Also whether the number format is an integer one.
    pub(super) fn vsharp_load(
        &mut self,
        el: &Element,
        addr: ValueId,
        in_range: ValueId,
        count: u8,
    ) -> (Vec<ValueId>, ValueId) {
        let (aligned, byte, shift) = self.split_address(addr);
        let end = self.add(byte, el.bytes);
        // Only the dwords the element reaches: the next may be unmapped.
        let raw = self.load_where(Some(in_range), |b| {
            (0..4u32)
                .map(|i| {
                    let start = b.k(4 * i);
                    let needed = b.ult(start, end);
                    b.load_where(Some(needed), |b| {
                        let at = b.dword_at(aligned, i);
                        b.bda_load_n(at, 0, 1)
                    })[0]
                })
                .collect()
        });
        let aligned_element = self.eqk(byte, 0);
        let zero = self.k(0);
        let k32 = self.k(32);
        let back = self.sub(k32, shift);
        let back = self.andk(back, 31);
        let elem: [ValueId; 4] = std::array::from_fn(|i| {
            let low = self.shr(raw[i], shift);
            let next = raw.get(i + 1).copied().unwrap_or(zero);
            let high = self.shl(next, back);
            let high = self.sel(aligned_element, zero, high);
            self.or(low, high)
        });

        let is = |b: &mut Self, nf: u32| b.eqk(el.nf, nf);
        let (is_uint, is_sint) = (is(self, UINT), is(self, SINT));
        let integer = self.lor(is_uint, is_sint);
        let (int_one, float_one) = (self.k(1), self.k(1.0f32.to_bits()));
        let one = self.sel(integer, int_one, float_one);
        let channels: [ValueId; 4] = std::array::from_fn(|c| {
            let (width, at) = (el.width[c], el.at[c]);
            let index = self.shrk(at, 5);
            let dword = self.pick4(index, &elem, zero);
            let low = self.andk(at, 31);
            let raw = self.e(
                Ty::U32,
                SsaOp::BfeU32 {
                    src: dword,
                    offset: low,
                    width,
                },
            );
            let signed = self.e(
                Ty::U32,
                SsaOp::BfeI32 {
                    src: dword,
                    offset: low,
                    width,
                },
            );
            let mask = self.width_mask(width);
            let half_mask = self.shrk(mask, 1);

            let unsigned = self.cvt_u(raw);
            let signed_f = self.cvt_i(signed);
            let max = self.cvt_u(mask);
            let unorm = self.fdiv(unsigned, max);
            let smax = self.cvt_u(half_mask);
            let snorm = self.fdiv(signed_f, smax);
            let neg = self.fk(-1.0);
            let snorm = self.fmax(snorm, neg);
            // 16-, 11- and 10-bit floats all have 5 exponent bits: moved up
            // to a half's layout (the short ones have no sign).
            let k15 = self.k(15);
            let up = self.sub(k15, width);
            let sixteen = self.eqk(width, 16);
            let up = self.sel(sixteen, zero, up);
            let up = self.andk(up, 31);
            let half = self.shl(raw, up);
            let half = self.e(Ty::F32, SsaOp::HalfToF32(half));
            let half = self.f2u(half);
            let whole = self.eqk(width, 32);
            let float = self.sel(whole, raw, half);

            let mut v = zero;
            for (nf, x) in [
                (UNORM, self.f2u(unorm)),
                (SNORM, self.f2u(snorm)),
                (USCALED, self.f2u(unsigned)),
                (SSCALED, self.f2u(signed_f)),
                (UINT, raw),
                (SINT, signed),
                (FLOAT, float),
            ] {
                let yes = is(self, nf);
                v = self.sel(yes, x, v);
            }
            let present = self.nz(width);
            let missing = if c == 3 {
                self.sel(in_range, one, zero)
            } else {
                zero
            };
            self.sel(present, v, missing)
        });
        let picked = (0..u32::from(count))
            .map(|k| {
                let sel = self.bfe(el.word3, 3 * k, 3);
                let mut v = zero;
                let selects_one = self.eqk(sel, 1);
                v = self.sel(selects_one, one, v);
                for (c, &x) in channels.iter().enumerate() {
                    let yes = self.eqk(sel, 4 + c as u32);
                    v = self.sel(yes, x, v);
                }
                v
            })
            .collect();
        (picked, integer)
    }

    /// Whether the number format is UINT, and whether SINT.
    pub(super) fn vsharp_integer(&mut self, el: &Element) -> (ValueId, ValueId) {
        (self.eqk(el.nf, UINT), self.eqk(el.nf, SINT))
    }

    /// The width a typed store's range check measures: the element, up to a
    /// dword (as [`typed_store_width`]).
    pub(super) fn vsharp_store_width(&mut self, el: &Element) -> ValueId {
        let four = self.k(4);
        let small = self.ult(el.bytes, four);
        self.sel(small, el.bytes, four)
    }

    /// Stores `data` (dword bits) as the element at `addr`: each value to the
    /// channel `DST_SEL` gives it, channels none reaches 0. A dword the
    /// element fills is stored whole, one it covers in part has only its
    /// bytes replaced.
    pub(super) fn vsharp_store(
        &mut self,
        el: &Element,
        addr: ValueId,
        in_range: ValueId,
        data: &[ValueId],
    ) {
        let zero = self.k(0);
        let channels: [ValueId; 4] = std::array::from_fn(|c| {
            let mut v = zero;
            for (k, &d) in data.iter().enumerate() {
                let sel = self.bfe(el.word3, 3 * k as u32, 3);
                let yes = self.eqk(sel, 4 + c as u32);
                v = self.sel(yes, d, v);
            }
            v
        });
        let mut words = [zero; 4];
        for (c, &value) in channels.iter().enumerate() {
            let (width, at) = (el.width[c], el.at[c]);
            let mask = self.width_mask(width);
            let half_mask = self.shrk(mask, 1);
            let clean = self.nan_to_zero_bits(value);
            let f = self.u2f(clean);
            let max = self.cvt_u(mask);
            let smax = self.cvt_u(half_mask);
            let (low, high, neg) = (self.fk(0.0), self.fk(1.0), self.fk(-1.0));
            let round = |b: &mut Self, x: ValueId| b.e(Ty::F32, SsaOp::RoundEvenF32(x));
            let to_u = |b: &mut Self, x: ValueId| b.e(Ty::U32, SsaOp::CvtU32F32(x));
            let to_i = |b: &mut Self, x: ValueId| b.e(Ty::U32, SsaOp::CvtI32F32(x));

            let x = self.fmax(f, low);
            let x = self.fmin(x, high);
            let x = self.fmul(x, max);
            let x = round(self, x);
            let unorm = to_u(self, x);
            let x = self.fmax(f, neg);
            let x = self.fmin(x, high);
            let x = self.fmul(x, smax);
            let x = round(self, x);
            let snorm = to_i(self, x);
            let x = self.fmax(f, low);
            let x = self.fmin(x, max);
            let x = round(self, x);
            let uscaled = to_u(self, x);
            let one = self.fk(1.0);
            let bottom = self.fadd(smax, one);
            let bottom = self.fmul(bottom, neg);
            let x = self.fmax(f, bottom);
            let x = self.fmin(x, smax);
            let x = round(self, x);
            let sscaled = to_i(self, x);

            let half = self.half_bits(f);
            let eleven = self.f32_to_small_float(clean, 6);
            let ten = self.f32_to_small_float(clean, 5);
            let mut float = value;
            for (w, x) in [(16, half), (11, eleven), (10, ten)] {
                let yes = self.eqk(width, w);
                float = self.sel(yes, x, float);
            }

            let mut v = zero;
            for (nf, x) in [
                (UNORM, unorm),
                (SNORM, snorm),
                (USCALED, uscaled),
                (SSCALED, sscaled),
                (UINT, value),
                (SINT, value),
                (FLOAT, float),
            ] {
                let yes = self.eqk(el.nf, nf);
                v = self.sel(yes, x, v);
            }
            let v = self.and(v, mask);
            let shift = self.andk(at, 31);
            let placed = self.shl(v, shift);
            let index = self.shrk(at, 5);
            for (i, word) in words.iter_mut().enumerate() {
                let here = self.eqk(index, i as u32);
                let part = self.sel(here, placed, zero);
                *word = self.or(*word, part);
            }
        }

        let ones = self.k(u32::MAX);
        let masks: [ValueId; 4] = std::array::from_fn(|i| {
            let (start, end) = (self.k(4 * i as u32), self.k(4 * i as u32 + 4));
            let past = self.ult(start, el.bytes);
            let partial = self.ult(el.bytes, end);
            let low = self.andk(el.bytes, 3);
            let bits = self.shlk(low, 3);
            let one = self.k(1);
            let part = self.shl(one, bits);
            let part = self.sub(part, one);
            let m = self.sel(partial, part, ones);
            self.sel(past, m, zero)
        });
        let (aligned, byte, shift) = self.split_address(addr);
        let aligned_element = self.eqk(byte, 0);
        let k32 = self.k(32);
        let back = self.sub(k32, shift);
        let back = self.andk(back, 31);
        let move_up = |b: &mut Self, v: &[ValueId; 4], i: usize| {
            let here = b.shl(v[i], shift);
            if i == 0 {
                return here;
            }
            let carried = b.shr(v[i - 1], back);
            let carried = b.sel(aligned_element, zero, carried);
            b.or(here, carried)
        };
        let out: Vec<(ValueId, ValueId)> = (0..4)
            .map(|i| (move_up(self, &words, i), move_up(self, &masks, i)))
            .collect();
        self.store_where(Some(in_range), |b| {
            for (i, (value, mask)) in out.into_iter().enumerate() {
                let filled = b.eqk(mask, u32::MAX);
                let touched = b.nz(mask);
                let not_filled = b.lnot(filled);
                let partly = b.land(touched, not_filled);
                b.store_where(Some(filled), |b| {
                    let at = b.dword_at(aligned, i as u32);
                    b.bda_store_n(at, 0, vec![value]);
                });
                b.store_where(Some(partly), |b| {
                    let at = b.dword_at(aligned, i as u32);
                    let set = b.and(value, mask);
                    b.alu(
                        Ty::U32,
                        AluOp::Rmw {
                            lds: false,
                            kind: crate::ext::AtomicKind::Cas(crate::ext::CasOp::MskOr),
                            wide: false,
                        },
                        &[at, mask, set],
                    );
                });
            }
        });
    }
}
