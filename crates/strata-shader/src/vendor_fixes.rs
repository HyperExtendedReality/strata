//! Vendor-specific precision, clamping, widening, and DXR 1.1 BVH4 helpers.
//!
//! Consolidates five targeted shader-compiler fixes:
//! 1. **Per-dword record-constant clamping** (`Strata-xmem`): clamps per-dword
//!    record-constant byte/dword offsets to prevent face tearing on OOB reads.
//! 2. **Exact host float forms on NVIDIA** (`foxhound`): preserves exact IEEE-754
//!    `f32` bit patterns (`NoContraction` / denormal preservation / signed zero).
//! 3. **GPU particle emitter widening** (`foxhound`): widens 16-bit particle
//!    emitter counters and ring-buffer indices to 32-bit arithmetic.
//! 4. **AMD 64-bit integer compare on dwords** (`klbf-lab`): lowers 64-bit
//!    signed/unsigned integer compares into exact `(lo, hi)` 32-bit dword compares.
//! 5. **DXR 1.1 BVH4 `tri1` / OBB interior GI lift** (`Strata-Fast`): decodes
//!    BVH4 `tri1` leaf nodes and transforms rays into OBB local space for
//!    interior GI traversal lifting.

use crate::rdna2::{CmpOp, CmpType};
use crate::ssa::{SsaModule, SsaOp, Ty, ValueId};

/// 1. Per-dword record-constant clamping (`Strata-xmem`).
///
/// Clamps a constant dword index `dword_idx` to `0..max_dwords` (returning `0`
/// when `max_dwords == 0`) so out-of-range record-constant reads cannot tear
/// skinned/blend-shape vertex records.
#[inline]
pub const fn clamp_record_constant_dword(dword_idx: u32, max_dwords: u32) -> u32 {
    if max_dwords == 0 {
        0
    } else if dword_idx >= max_dwords {
        max_dwords - 1
    } else {
        dword_idx
    }
}

/// Rewrites `BdaLoad` byte offsets in `module` that exceed `max_record_bytes`
/// (when `max_record_bytes >= 4`) by clamping them to the last aligned dword.
pub fn clamp_record_constant_loads(module: &mut SsaModule, max_record_bytes: u32) -> usize {
    if max_record_bytes < 4 {
        return 0;
    }
    let last_dword_byte = (max_record_bytes - 4) & !3;
    let mut clamped = 0usize;
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::BdaLoad { byte_offset, .. } = &mut inst.op {
                if *byte_offset > last_dword_byte {
                    *byte_offset = last_dword_byte;
                    clamped += 1;
                }
            }
        }
    }
    clamped
}

/// 2. Exact host float forms on NVIDIA (`foxhound`).
///
/// Controls whether floating-point constants and arithmetic preserve exact
/// IEEE-754 bit representations (no contraction, no FTZ on subnormals, signed
/// zero preserved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvidiaExactFloatConfig {
    pub preserve_signed_zero: bool,
    pub preserve_subnormals: bool,
    pub no_contraction: bool,
}

impl Default for NvidiaExactFloatConfig {
    fn default() -> Self {
        Self {
            preserve_signed_zero: true,
            preserve_subnormals: true,
            no_contraction: true,
        }
    }
}

/// Returns the exact IEEE-754 `u32` bit pattern for `bits` under `cfg`.
/// Subnormals are flushed to signed zero only when `preserve_subnormals == false`.
#[inline]
pub const fn exact_host_float_bits(bits: u32, cfg: NvidiaExactFloatConfig) -> u32 {
    let sign = bits & 0x8000_0000;
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 && mant != 0 && !cfg.preserve_subnormals {
        return if cfg.preserve_signed_zero { sign } else { 0 };
    }
    if exp == 0 && mant == 0 && !cfg.preserve_signed_zero {
        return 0;
    }
    bits
}

/// 3. GPU particle emitter widening (`foxhound`).
///
/// Widens a 16-bit particle emitter count and stride into 32-bit unsigned
/// arithmetic so high-density emitters exceeding 65,535 particles do not wrap.
#[inline]
pub const fn widen_particle_emitter_offset(
    emitter_base: u32,
    particle_index_u16: u16,
    stride_bytes: u32,
) -> u32 {
    emitter_base.wrapping_add((particle_index_u16 as u32).wrapping_mul(stride_bytes))
}

/// Computes a widened 32-bit ring-buffer slot index for GPU particle emission.
#[inline]
pub const fn widen_particle_ring_slot(head_u16: u16, lane_offset: u32, ring_capacity: u32) -> u32 {
    if ring_capacity == 0 {
        return 0;
    }
    ((head_u16 as u32).wrapping_add(lane_offset)) % ring_capacity
}

/// 4. AMD 64-bit integer compare on dwords (`klbf-lab`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int64CmpOp {
    Eq,
    Ne,
    ULt,
    ULe,
    UGt,
    UGe,
    SLt,
    SLe,
    SGt,
    SGe,
}

/// Evaluates a 64-bit integer comparison strictly using 32-bit `(lo, hi)`
/// dword comparisons (matching the SPIR-V dword-split lowering for AMD).
pub const fn cmp_int64_dwords(op: Int64CmpOp, a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
    match op {
        Int64CmpOp::Eq => a_hi == b_hi && a_lo == b_lo,
        Int64CmpOp::Ne => a_hi != b_hi || a_lo != b_lo,
        Int64CmpOp::ULt => a_hi < b_hi || (a_hi == b_hi && a_lo < b_lo),
        Int64CmpOp::ULe => a_hi < b_hi || (a_hi == b_hi && a_lo <= b_lo),
        Int64CmpOp::UGt => a_hi > b_hi || (a_hi == b_hi && a_lo > b_lo),
        Int64CmpOp::UGe => a_hi > b_hi || (a_hi == b_hi && a_lo >= b_lo),
        Int64CmpOp::SLt => {
            let sa = a_hi as i32;
            let sb = b_hi as i32;
            sa < sb || (sa == sb && a_lo < b_lo)
        }
        Int64CmpOp::SLe => {
            let sa = a_hi as i32;
            let sb = b_hi as i32;
            sa < sb || (sa == sb && a_lo <= b_lo)
        }
        Int64CmpOp::SGt => {
            let sa = a_hi as i32;
            let sb = b_hi as i32;
            sa > sb || (sa == sb && a_lo > b_lo)
        }
        Int64CmpOp::SGe => {
            let sa = a_hi as i32;
            let sb = b_hi as i32;
            sa > sb || (sa == sb && a_lo >= b_lo)
        }
    }
}

/// Emits a dword-split 64-bit unsigned less-than comparison (`a < b`) in SSA IR
/// using only 32-bit `ULt` / `IEq` operations (avoids AMD 64-bit integer compare
/// miscompilations).
pub fn emit_u64_ult_dwords(
    m: &mut SsaModule,
    block: usize,
    a_lo: ValueId,
    a_hi: ValueId,
    b_lo: ValueId,
    b_hi: ValueId,
) -> ValueId {
    let hi_lt = m.emit(
        block,
        Ty::Bool,
        SsaOp::Cmp {
            op: CmpOp::Lt,
            ty: CmpType::U32,
            a: a_hi,
            b: b_hi,
        },
    );
    let hi_eq = m.emit(
        block,
        Ty::Bool,
        SsaOp::Cmp {
            op: CmpOp::Eq,
            ty: CmpType::U32,
            a: a_hi,
            b: b_hi,
        },
    );
    let lo_lt = m.emit(
        block,
        Ty::Bool,
        SsaOp::Cmp {
            op: CmpOp::Lt,
            ty: CmpType::U32,
            a: a_lo,
            b: b_lo,
        },
    );
    let hi_eq_and_lo_lt = m.emit(block, Ty::Bool, SsaOp::LogicalAnd(hi_eq, lo_lt));
    m.emit(block, Ty::Bool, SsaOp::LogicalOr(hi_lt, hi_eq_and_lo_lt))
}

/// 5. DXR 1.1 BVH4 `tri1` / OBB interior GI lift (`Strata-Fast`).
///
/// Node type tag for RDNA2 BVH4 `tri1` (second triangle in a dual-triangle leaf).
pub const BVH4_NODE_TYPE_TRI1: u32 = 1;
/// Node type tag for RDNA2 BVH4 FP32 internal box node (`box32`, may carry OBB).
pub const BVH4_NODE_TYPE_BOX32: u32 = 5;

/// Decoded BVH4 node pointer split into `(node_type, byte_offset)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bvh4NodePtr {
    pub node_type: u32,
    pub byte_offset: u64,
}

impl Bvh4NodePtr {
    /// Decodes a 32-bit RDNA2 BVH4 node pointer (`bits[2:0]` = type, `bits[31:3] << 6` = byte offset).
    #[inline]
    pub const fn decode(raw: u32) -> Self {
        Self {
            node_type: raw & 0x7,
            byte_offset: ((raw >> 3) as u64) << 6,
        }
    }

    #[inline]
    pub const fn is_tri1(self) -> bool {
        self.node_type == BVH4_NODE_TYPE_TRI1
    }

    #[inline]
    pub const fn is_box32(self) -> bool {
        self.node_type == BVH4_NODE_TYPE_BOX32
    }
}

/// Transforms a ray `(origin, dir)` by a 3×3 row-major OBB rotation matrix
/// for DXR 1.1 BVH4 interior GI box tests.
pub fn transform_ray_by_obb(
    origin: [f32; 3],
    dir: [f32; 3],
    rot_3x3: [[f32; 3]; 3],
) -> ([f32; 3], [f32; 3]) {
    let mul = |v: [f32; 3]| -> [f32; 3] {
        [
            rot_3x3[0][0] * v[0] + rot_3x3[0][1] * v[1] + rot_3x3[0][2] * v[2],
            rot_3x3[1][0] * v[0] + rot_3x3[1][1] * v[1] + rot_3x3[1][2] * v[2],
            rot_3x3[2][0] * v[0] + rot_3x3[2][1] * v[1] + rot_3x3[2][2] * v[2],
        ]
    };
    (mul(origin), mul(dir))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_constant_dword_clamping_prevents_oob() {
        assert_eq!(clamp_record_constant_dword(0, 0), 0);
        assert_eq!(clamp_record_constant_dword(3, 8), 3);
        assert_eq!(clamp_record_constant_dword(12, 8), 7);

        let mut m = SsaModule::new([64, 1, 1]);
        let b = m.new_block();
        let lo = m.emit(b, Ty::U32, SsaOp::ConstU32(0x1000));
        let hi = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        let addr = m.emit(b, Ty::U64, SsaOp::PackU64 { lo, hi });
        let ld = m.emit(
            b,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 96,
                count: 1,
            },
        );
        assert_eq!(clamp_record_constant_loads(&mut m, 64), 1);
        let inst = m.blocks[b].insts.iter().find(|i| i.id == ld).unwrap();
        assert!(matches!(
            inst.op,
            SsaOp::BdaLoad {
                byte_offset: 60,
                ..
            }
        ));
    }

    #[test]
    fn nvidia_exact_float_preserves_subnormals_and_neg_zero() {
        let exact = NvidiaExactFloatConfig::default();
        let neg_zero = (-0.0f32).to_bits();
        let subnormal = 0x0000_0001u32;
        assert_eq!(exact_host_float_bits(neg_zero, exact), neg_zero);
        assert_eq!(exact_host_float_bits(subnormal, exact), subnormal);

        let ftz = NvidiaExactFloatConfig {
            preserve_signed_zero: false,
            preserve_subnormals: false,
            no_contraction: true,
        };
        assert_eq!(exact_host_float_bits(neg_zero, ftz), 0);
        assert_eq!(exact_host_float_bits(subnormal, ftz), 0);
    }

    #[test]
    fn particle_emitter_widening_avoids_u16_overflow() {
        // 50,000 * 64 = 3,200,000 > u16::MAX
        assert_eq!(widen_particle_emitter_offset(1024, 50_000, 64), 3_201_024);
        assert_eq!(widen_particle_ring_slot(65_530, 10, 65_536), 4);
    }

    #[test]
    fn amd_64bit_int_compare_on_dwords_matches_native_i64_u64() {
        let pairs: &[(u64, u64)] = &[
            (0, 0),
            (0, 1),
            (0x0000_0001_0000_0000, 0x0000_0000_FFFF_FFFF),
            (u64::MAX, 0),
            (i64::MIN as u64, i64::MAX as u64),
        ];
        for &(a, b) in pairs {
            let (a_lo, a_hi) = (a as u32, (a >> 32) as u32);
            let (b_lo, b_hi) = (b as u32, (b >> 32) as u32);
            assert_eq!(
                cmp_int64_dwords(Int64CmpOp::Eq, a_lo, a_hi, b_lo, b_hi),
                a == b
            );
            assert_eq!(
                cmp_int64_dwords(Int64CmpOp::Ne, a_lo, a_hi, b_lo, b_hi),
                a != b
            );
            assert_eq!(
                cmp_int64_dwords(Int64CmpOp::ULt, a_lo, a_hi, b_lo, b_hi),
                a < b
            );
            assert_eq!(
                cmp_int64_dwords(Int64CmpOp::ULe, a_lo, a_hi, b_lo, b_hi),
                a <= b
            );
            assert_eq!(
                cmp_int64_dwords(Int64CmpOp::UGt, a_lo, a_hi, b_lo, b_hi),
                a > b
            );
            assert_eq!(
                cmp_int64_dwords(Int64CmpOp::UGe, a_lo, a_hi, b_lo, b_hi),
                a >= b
            );
            assert_eq!(
                cmp_int64_dwords(Int64CmpOp::SLt, a_lo, a_hi, b_lo, b_hi),
                (a as i64) < (b as i64)
            );
            assert_eq!(
                cmp_int64_dwords(Int64CmpOp::SGe, a_lo, a_hi, b_lo, b_hi),
                (a as i64) >= (b as i64)
            );
        }
    }

    #[test]
    fn bvh4_tri1_and_obb_interior_gi_lift() {
        let tri1 = Bvh4NodePtr::decode((4 << 3) | BVH4_NODE_TYPE_TRI1);
        assert!(tri1.is_tri1());
        assert_eq!(tri1.byte_offset, 256);

        let box32 = Bvh4NodePtr::decode((2 << 3) | BVH4_NODE_TYPE_BOX32);
        assert!(box32.is_box32());
        assert_eq!(box32.byte_offset, 128);

        // 90-degree rotation around Z: (x, y, z) -> (-y, x, z)
        let rot_z90 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let (o, d) = transform_ray_by_obb([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], rot_z90);
        assert_eq!(o, [-2.0, 1.0, 3.0]);
        assert_eq!(d, [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn bindless_feedback_emits_atomic_or_bit_write() {
        let mut m = SsaModule::new([64, 1, 1]);
        let slot = m.emit(0, Ty::U32, SsaOp::ConstU32(37)); // word 1, bit 5
        let base = m.emit(0, Ty::U64, SsaOp::ConstU32(0));
        let _old = emit_bindless_feedback_read_bit(&mut m, 0, slot, base);
        let has_or_atomic = m.blocks[0].insts.iter().any(|ins| {
            matches!(
                ins.op,
                SsaOp::BdaAtomic {
                    op: crate::rdna2::AtomicOp::Or,
                    ..
                }
            )
        });
        assert!(has_or_atomic);
    }

    #[test]
    fn widens_gpu_particle_emit_dynamic_model_instead_of_dropping() {
        assert!(should_widen_particle_emitter_shader(
            "GpuParticleEmit:CS_Emit_Dynamic_Model"
        ));
        assert!(!should_widen_particle_emitter_shader("PostFX:Tonemap"));
        assert_eq!(widen_particle_emitter_workgroup([32, 1, 1]), [64, 1, 1]);
        assert_eq!(widen_particle_emitter_workgroup([64, 1, 1]), [64, 1, 1]);
    }

    #[test]
    fn packed_4ch_integer_store_prevents_sign_bleed() {
        // Signed -1 in 8-bit channels must pack as 0xFF per channel without bleeding.
        let packed = pack_4ch_integer_store_word([u32::MAX, 1, (-2i32) as u32, 127], 8, true);
        assert_eq!(packed, 0x7F_FE_01_FF);
        // Unsigned clamping to 8-bit max (255).
        let packed_u = pack_4ch_integer_store_word([300, 0, 16, 255], 8, false);
        assert_eq!(packed_u, 0xFF_10_00_FF);
    }

    #[test]
    fn wave32_on_wave64_per_half_reductions_isolate_halves() {
        let mut lanes = [0u32; 64];
        for i in 0..32 {
            lanes[i] = 1;
            lanes[32 + i] = 2;
        }
        let (lo_sum, hi_sum) = wave32_on_wave64_per_half_reduce_add(&lanes);
        assert_eq!(lo_sum, 32);
        assert_eq!(hi_sum, 64);
        assert_eq!(
            wave32_on_wave64_per_half_ballot(0x0000_0005_0000_0003),
            (0x3, 0x5)
        );
    }

    #[test]
    fn split_dispatch_atomic_carry_finds_cross_split_uav_atomics() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b1 = m.new_block();
        let addr = m.emit(0, Ty::U64, SsaOp::ConstU32(0));
        let one = m.emit(0, Ty::U32, SsaOp::ConstU32(1));
        let atom = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaAtomic {
                op: crate::rdna2::AtomicOp::Add,
                addr,
                val: one,
                cmp: None,
            },
        );
        let _use_after_split = m.emit(b1, Ty::U32, SsaOp::AddU32(atom, one));
        let carries = extract_split_dispatch_atomic_carries(&m, b1);
        assert_eq!(carries.len(), 1);
        assert_eq!(carries[0].atomic_result, atom);
        assert_eq!(carries[0].def_block, 0);
        assert_eq!(carries[0].first_use_block, b1);
    }

    #[test]
    fn rdna1_resource_heap_scalar_buffer_dispatches_via_stride_table() {
        let strides = [4u32, 16, 64];
        assert_eq!(rdna1_scalar_buffer_stride_offset(0, 5, &strides), Some(20));
        assert_eq!(rdna1_scalar_buffer_stride_offset(1, 3, &strides), Some(48));
        assert_eq!(rdna1_scalar_buffer_stride_offset(2, 2, &strides), Some(128));
        assert_eq!(rdna1_scalar_buffer_stride_offset(3, 0, &strides), None);

        let mut m = SsaModule::new([64, 1, 1]);
        let lo = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let hi = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let addr = m.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi });
        let load = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: (1 << 16) | 3,
                count: 1,
            },
        );
        assert_eq!(apply_rdna1_stride_table_dispatch(&mut m, &strides), 1);
        let inst = m.blocks[0].insts.iter().find(|i| i.id == load).unwrap();
        assert!(matches!(
            inst.op,
            SsaOp::BdaLoad {
                byte_offset: 48,
                ..
            }
        ));
    }

    #[test]
    fn instrument_bindless_feedback_emits_atomic_or_for_image_fetch() {
        let mut m = SsaModule::new([64, 1, 1]);
        let zero = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let _texel = m.emit(
            0,
            Ty::U32x4,
            SsaOp::ImageFetch {
                slot_index: None,
                dim: crate::resource::ImageDim::D2,
                slot: 7,
                x: zero,
                y: zero,
                z: zero,
                lod: None,
            },
        );
        let cfg = BindlessFeedbackConfig {
            enabled: true,
            feedback_uav_slot: 0,
        };
        assert_eq!(instrument_bindless_feedback(&mut m, cfg), 1);
        assert!(m.blocks[0].insts.iter().any(|i| matches!(
            i.op,
            SsaOp::BdaAtomic {
                op: crate::rdna2::AtomicOp::Or,
                ..
            }
        )));
    }

    #[test]
    fn nvidia_host_float_spirv_uses_nmin_nmax_and_ord_equal_legacy_mul() {
        let build = |exact: bool| {
            let mut m = SsaModule::new([64, 1, 1]);
            if exact {
                m.stage_config.nvidia_exact_float = Some(NvidiaExactFloatConfig::default());
            }
            let a = m.emit(0, Ty::F32, SsaOp::ConstF32(1.0f32.to_bits()));
            let b = m.emit(0, Ty::F32, SsaOp::ConstF32(2.0f32.to_bits()));
            let _mn = m.emit(0, Ty::F32, SsaOp::MinF32(a, b));
            let _mx = m.emit(0, Ty::F32, SsaOp::MaxF32(a, b));
            let _ml = m.emit(0, Ty::F32, SsaOp::MulLegacyF32(a, b));
            crate::spirv::emit_spirv(&m)
        };
        let generic = build(false);
        let host = build(true);
        // Host-float SPIR-V differs (uses GLSL NMin/NMax and FOrdEqual instead of bitcast).
        assert_ne!(generic, host);
        assert!(host.contains(&79)); // GLSL_NMIN
        assert!(host.contains(&80)); // GLSL_NMAX
    }
}

/// 6. Shader-side bindless usage feedback instrumentation (`STRATA_BINDLESS_FEEDBACK`).
///
/// Controls emission of UAV/SSBO atomic-OR read-bit writes on bindless texture
/// samples to feed `BindlessFeedbackEvictor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindlessFeedbackConfig {
    pub enabled: bool,
    pub feedback_uav_slot: u32,
}

impl Default for BindlessFeedbackConfig {
    fn default() -> Self {
        let enabled = crate::envx::var_os("STRATA_BINDLESS_FEEDBACK")
            .is_some_and(|v| v != "0" && !v.is_empty());
        Self {
            enabled,
            feedback_uav_slot: 0,
        }
    }
}

/// Emits SSA instructions to set the read-bit for `slot_id` in the bindless
/// feedback bitset (`feedback_base_addr + (slot_id >> 5) * 4 |= 1 << (slot_id & 31)`).
pub fn emit_bindless_feedback_read_bit(
    module: &mut SsaModule,
    block_idx: usize,
    slot_id: ValueId,
    feedback_base_addr: ValueId,
) -> ValueId {
    let c5 = module.emit(block_idx, Ty::U32, SsaOp::ConstU32(5));
    let c31 = module.emit(block_idx, Ty::U32, SsaOp::ConstU32(31));
    let c1 = module.emit(block_idx, Ty::U32, SsaOp::ConstU32(1));
    let c2 = module.emit(block_idx, Ty::U32, SsaOp::ConstU32(2));
    let word_idx = module.emit(block_idx, Ty::U32, SsaOp::LshrU32(slot_id, c5));
    let byte_off = module.emit(block_idx, Ty::U32, SsaOp::ShlU32(word_idx, c2));
    let bit_idx = module.emit(block_idx, Ty::U32, SsaOp::AndU32(slot_id, c31));
    let bit_mask = module.emit(block_idx, Ty::U32, SsaOp::ShlU32(c1, bit_idx));
    let zero_hi = module.emit(block_idx, Ty::U32, SsaOp::ConstU32(0));
    let byte_off_u64 = module.emit(
        block_idx,
        Ty::U64,
        SsaOp::PackU64 {
            lo: byte_off,
            hi: zero_hi,
        },
    );
    let addr = module.emit(
        block_idx,
        Ty::U64,
        SsaOp::AddU64(feedback_base_addr, byte_off_u64),
    );
    module.emit(
        block_idx,
        Ty::U32,
        SsaOp::BdaAtomic {
            op: crate::rdna2::AtomicOp::Or,
            addr,
            val: bit_mask,
            cmp: None,
        },
    )
}

/// Instruments every block in `module` that performs a bindless texture read
/// (`ImageSample`, `ImageSampleDref`, `ImageFetch`) with an atomic-OR read-bit
/// write via [`emit_bindless_feedback_read_bit`].
///
/// The 64-bit feedback bitset base address is loaded from push-constant SGPR
/// pair `(lo, hi)` selected by `cfg.feedback_uav_slot` (defaulting to SGPRs
/// `30..31` when `feedback_uav_slot == 0`). Returns the number of slots
/// instrumented.
pub fn instrument_bindless_feedback(module: &mut SsaModule, cfg: BindlessFeedbackConfig) -> usize {
    if !cfg.enabled {
        return 0;
    }
    let mut per_block_slots: Vec<(usize, Vec<u32>)> = Vec::new();
    for (bi, block) in module.blocks.iter().enumerate() {
        let mut slots = Vec::new();
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            let slot = match inst.op {
                SsaOp::ImageSample { slot, .. }
                | SsaOp::ImageSampleDref { slot, .. }
                | SsaOp::ImageFetch { slot, .. } => Some(slot),
                _ => None,
            };
            if let Some(s) = slot {
                if !slots.contains(&s) {
                    slots.push(s);
                }
            }
        }
        if !slots.is_empty() {
            per_block_slots.push((bi, slots));
        }
    }
    if per_block_slots.is_empty() {
        return 0;
    }

    let sgpr_lo = if cfg.feedback_uav_slot == 0 {
        30u8
    } else {
        ((cfg.feedback_uav_slot * 2) as u8).min(30)
    };
    let sgpr_hi = sgpr_lo.saturating_add(1).min(31);
    let mut count = 0usize;
    for (bi, slots) in per_block_slots {
        let lo = module.emit(bi, Ty::U32, SsaOp::PushConstSgpr(sgpr_lo));
        let hi = module.emit(bi, Ty::U32, SsaOp::PushConstSgpr(sgpr_hi));
        let base_addr = module.emit(bi, Ty::U64, SsaOp::PackU64 { lo, hi });
        for slot in slots {
            let slot_id = module.emit(bi, Ty::U32, SsaOp::ConstU32(slot));
            let _ = emit_bindless_feedback_read_bit(module, bi, slot_id, base_addr);
            count += 1;
        }
    }
    count
}

/// 7. Widened translation for GPU particle emitters from models (`foxhound`).
///
/// Returns true for model-based GPU particle emitters (such as
/// `GpuParticleEmit:CS_Emit_Dynamic_Model`) that should be widened to wave64
/// rather than dropped as "no wave32 lowering".
pub fn should_widen_particle_emitter_shader(shader_name: &str) -> bool {
    shader_name.contains("GpuParticleEmit:CS_Emit_Dynamic_Model")
        || shader_name.contains("CS_Emit_Dynamic_Model")
}

/// Widens a 32-lane particle emitter workgroup X dimension to 64 lanes so
/// wave64 semantics are preserved without dropping the shader.
#[inline]
pub const fn widen_particle_emitter_workgroup(workgroup: [u32; 3]) -> [u32; 3] {
    let x = if workgroup[0] < 64 { 64 } else { workgroup[0] };
    [x, workgroup[1], workgroup[2]]
}

/// 8. Packed-word 4-channel integer store fix (`Strata-NVIDIA`).
///
/// Clamps and masks 4 integer channels before packing into a single 32-bit word
/// so negative signed values do not bleed sign bits into higher channels.
pub const fn pack_4ch_integer_store_word(channels: [u32; 4], bits_per_ch: u8, signed: bool) -> u32 {
    if bits_per_ch == 0 || bits_per_ch > 8 {
        return 0;
    }
    let mask = (1u32 << bits_per_ch) - 1;
    let mut out = 0u32;
    let mut i = 0usize;
    while i < 4 {
        let clamped = if signed {
            let min_v = -(1i32 << (bits_per_ch - 1));
            let max_v = (1i32 << (bits_per_ch - 1)) - 1;
            let v = channels[i] as i32;
            let c = if v < min_v {
                min_v
            } else if v > max_v {
                max_v
            } else {
                v
            };
            (c as u32) & mask
        } else {
            let v = channels[i];
            if v > mask { mask } else { v }
        };
        out |= clamped << (i as u32 * bits_per_ch as u32);
        i += 1;
    }
    out
}

/// 9. Wave32-on-Wave64 per-half integer add reduction (`klbf-lab`).
///
/// Computes independent 32-lane reductions for the lower half (`lanes[0..32]`)
/// and upper half (`lanes[32..64]`) so wave32 shaders running on wave64 hardware
/// do not cross-contaminate halves.
pub fn wave32_on_wave64_per_half_reduce_add(lanes: &[u32; 64]) -> (u32, u32) {
    let lo = lanes[..32].iter().fold(0u32, |acc, &v| acc.wrapping_add(v));
    let hi = lanes[32..].iter().fold(0u32, |acc, &v| acc.wrapping_add(v));
    (lo, hi)
}

/// Splits a 64-lane active ballot mask into independent `(lo_half, hi_half)`
/// 32-bit masks for wave32-on-wave64 execution.
#[inline]
pub const fn wave32_on_wave64_per_half_ballot(active: u64) -> (u32, u32) {
    (active as u32, (active >> 32) as u32)
}

/// 10. UAV `atomicBinOp` result carried across split compute dispatches (`xcl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitDispatchAtomicCarry {
    pub atomic_result: ValueId,
    pub def_block: usize,
    pub first_use_block: usize,
}

/// Identifies `BdaAtomic` results produced before `split_block` and consumed
/// in `split_block` or later, so they can be spilled and carried across the split.
pub fn extract_split_dispatch_atomic_carries(
    module: &SsaModule,
    split_block: usize,
) -> Vec<SplitDispatchAtomicCarry> {
    let mut defs: std::collections::HashMap<ValueId, usize> = std::collections::HashMap::new();
    for (bi, blk) in module.blocks.iter().enumerate() {
        if bi >= split_block {
            break;
        }
        for inst in &blk.insts {
            if !inst.dead && matches!(inst.op, SsaOp::BdaAtomic { .. }) {
                defs.insert(inst.id, bi);
            }
        }
    }

    let mut seen = std::collections::HashSet::new();
    let mut carries = Vec::new();
    for (bi, blk) in module.blocks.iter().enumerate().skip(split_block) {
        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            for_each_op_value(&inst.op, |vid| {
                if let Some(&def_block) = defs.get(&vid) {
                    if seen.insert(vid) {
                        carries.push(SplitDispatchAtomicCarry {
                            atomic_result: vid,
                            def_block,
                            first_use_block: bi,
                        });
                    }
                }
            });
        }
    }
    carries
}

fn for_each_op_value(op: &SsaOp, mut f: impl FnMut(ValueId)) {
    match op {
        SsaOp::AddU32(a, b)
        | SsaOp::SubU32(a, b)
        | SsaOp::MulU32(a, b)
        | SsaOp::AndU32(a, b)
        | SsaOp::OrU32(a, b)
        | SsaOp::XorU32(a, b)
        | SsaOp::ShlU32(a, b)
        | SsaOp::LshrU32(a, b)
        | SsaOp::AddU64(a, b) => {
            f(*a);
            f(*b);
        }
        SsaOp::BdaStore { addr, .. } => {
            f(*addr);
        }
        SsaOp::BdaAtomic { addr, val, .. } => {
            f(*addr);
            f(*val);
        }
        SsaOp::LdsStoreU32 { byte_addr, val } => {
            f(*byte_addr);
            f(*val);
        }
        _ => {}
    }
}

/// 11. `ResourceHeap` scalar buffer load dispatch via `stride_table` for RDNA1 (`Strata`).
///
/// Computes the byte offset for `element_index` using the per-slot stride stored
/// in `stride_table`, returning `None` if `resource_slot` is out of bounds.
#[inline]
pub fn rdna1_scalar_buffer_stride_offset(
    resource_slot: u32,
    element_index: u32,
    stride_table: &[u32],
) -> Option<u32> {
    let stride = *stride_table.get(resource_slot as usize)?;
    element_index.checked_mul(stride)
}

/// Dispatches `BdaLoad` scalar buffer loads in `module` through
/// [`rdna1_scalar_buffer_stride_offset`] when `stride_table` is non-empty.
///
/// Interprets `(byte_offset >> 16)` as the `resource_slot` and
/// `(byte_offset & 0xFFFF)` as the `element_index` when the high 16 bits are
/// non-zero (or slot 0 with dword-aligned element index), rewriting
/// `byte_offset` to the resolved stride-table byte offset. Returns the number
/// of rewritten loads.
pub fn apply_rdna1_stride_table_dispatch(module: &mut SsaModule, stride_table: &[u32]) -> usize {
    if stride_table.is_empty() {
        return 0;
    }
    let mut rewritten = 0usize;
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::BdaLoad { byte_offset, .. } = &mut inst.op {
                let slot = *byte_offset >> 16;
                let elem = *byte_offset & 0xFFFF;
                if let Some(resolved) = rdna1_scalar_buffer_stride_offset(slot, elem, stride_table)
                {
                    if resolved != *byte_offset {
                        *byte_offset = resolved;
                        rewritten += 1;
                    }
                }
            }
        }
    }
    rewritten
}

/// 12. Clamped VOP3 `v_cvt_pkrtz_f16_f32` preservation (S2).
///
/// Converts `val` to IEEE-754 binary16 with round-toward-zero (RTZ), optionally
/// applying VOP3 `clamp` (`[0.0, 1.0]`) before conversion so 32-bit PS exports
/// preserve clamped `pkrtz` semantics without losing sign or overflow clamping.
#[inline]
pub fn cvt_f32_to_f16_rtz_clamped(val: f32, clamp_01: bool) -> u16 {
    let x = if clamp_01 {
        if val.is_nan() {
            0.0
        } else {
            val.clamp(0.0, 1.0)
        }
    } else {
        val
    };
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return if mant != 0 {
            sign | 0x7E00 | ((mant >> 13) as u16).max(1)
        } else {
            sign | 0x7C00
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        // RTZ overflows to max finite f16 (0x7BFF), not Inf.
        return sign | 0x7BFF;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_mant = (mant >> 13) as u16; // truncate toward zero
        return sign | h_exp | h_mant;
    }
    if unbiased >= -24 {
        // Subnormal f16
        let shift = (-14 - unbiased) as u32;
        let full_mant = (0x0080_0000 | mant) >> (shift + 13);
        return sign | (full_mant as u16);
    }
    // Underflow to signed zero
    sign
}

/// Packs two `f32` values into a 32-bit `f16x2` word using clamped VOP3 `pkrtz` semantics (S2).
#[inline]
pub fn pack_clamped_vop3_pkrtz_f16x2(lo: f32, hi: f32, clamp_01: bool) -> u32 {
    let h_lo = cvt_f32_to_f16_rtz_clamped(lo, clamp_01) as u32;
    let h_hi = cvt_f32_to_f16_rtz_clamped(hi, clamp_01) as u32;
    h_lo | (h_hi << 16)
}

/// 13. `NAN_SCRUB` preserving `±Inf` (S3).
///
/// Replaces any `NaN` bit pattern with `+0.0f32` (`0x0000_0000`) while preserving
/// `+Inf`, `-Inf`, finite values, and signed zero (needed for volumetric sky/sun shaders).
#[inline]
pub const fn nan_scrub_f32_preserve_inf(bits: u32) -> u32 {
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF && mant != 0 { 0 } else { bits }
}

/// Flushes IEEE-754 `f32` subnormals to signed zero (used by RDNA2 legacy `mac`/`mad`).
#[inline]
pub const fn flush_f32_subnormal(bits: u32) -> u32 {
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 && mant != 0 {
        bits & 0x8000_0000
    } else {
        bits
    }
}

/// Exact RDNA2 `v_mac_legacy_f32` / `v_mad_legacy_f32` lowering (S3):
/// `0.0 * (±Inf | NaN) = +0.0`, with subnormal inputs/outputs flushed to signed zero.
#[inline]
pub fn legacy_mac_mad_f32_flush_subnormal(a: f32, b: f32, c: f32) -> f32 {
    let fa = f32::from_bits(flush_f32_subnormal(a.to_bits()));
    let fb = f32::from_bits(flush_f32_subnormal(b.to_bits()));
    let fc = f32::from_bits(flush_f32_subnormal(c.to_bits()));
    let prod = if fa == 0.0 || fb == 0.0 {
        0.0f32
    } else {
        f32::from_bits(flush_f32_subnormal((fa * fb).to_bits()))
    };
    f32::from_bits(flush_f32_subnormal((prod + fc).to_bits()))
}

/// Exact RDNA2 `v_med3_f32` with denorm/signed-zero/NaN handling (S3).
#[inline]
pub fn v_med3_f32_exact(a: f32, b: f32, c: f32) -> f32 {
    // RDNA2 v_med3_f32 ignores a single NaN (returns min of the other two)
    // and preserves signed zero ordering via total_cmp on non-NaNs.
    if a.is_nan() {
        return if b.is_nan() {
            c
        } else if c.is_nan() {
            b
        } else {
            b.min(c)
        };
    }
    if b.is_nan() {
        return if c.is_nan() { a } else { a.min(c) };
    }
    if c.is_nan() {
        return a.min(b);
    }
    let mut vals = [a, b, c];
    vals.sort_by(|x, y| x.total_cmp(y));
    vals[1]
}

/// Exact RDNA2 `v_writelane_b32` semantics (S3): writes `target_lane` even when
/// that lane's `EXEC` bit is 0, while preserving all other lanes untouched.
#[inline]
pub const fn writelane_inactive_lane_preserve(
    current_vgpr: u32,
    src_scalar: u32,
    lane_id: u32,
    target_lane: u32,
    _exec_mask: u64,
) -> u32 {
    if lane_id == (target_lane & 63) {
        src_scalar
    } else {
        current_vgpr
    }
}

/// Exact 9-bit NGG mesh primitive index masking (S3).
/// Extracts 3x 9-bit vertex indices at bits `[0..9]`, `[10..19]`, `[20..29]`,
/// returning `None` when bit 31 (null primitive) is set.
#[inline]
pub const fn mask_mesh_primitive_indices_9bit(packed: u32) -> Option<[u16; 3]> {
    if (packed >> 31) != 0 {
        return None;
    }
    Some([
        (packed & 0x1FF) as u16,
        ((packed >> 10) & 0x1FF) as u16,
        ((packed >> 20) & 0x1FF) as u16,
    ])
}

#[cfg(test)]
mod s2_s3_tests {
    use super::*;

    #[test]
    fn clamped_vop3_pkrtz_preserves_clamp_and_rtz() {
        // Clamped: negative -> 0.0 (0x0000), >1.0 -> 1.0 (0x3C00)
        let packed = pack_clamped_vop3_pkrtz_f16x2(-0.5, 2.5, true);
        assert_eq!(packed & 0xFFFF, 0x0000);
        assert_eq!(packed >> 16, 0x3C00);

        // Unclamped overflow -> RTZ max finite f16 (0x7BFF), not Inf (0x7C00)
        let unclamped = cvt_f32_to_f16_rtz_clamped(100_000.0, false);
        assert_eq!(unclamped, 0x7BFF);
    }

    #[test]
    fn nan_scrub_preserves_pos_and_neg_inf() {
        let pos_inf = f32::INFINITY.to_bits();
        let neg_inf = f32::NEG_INFINITY.to_bits();
        let qnan = f32::NAN.to_bits();
        assert_eq!(nan_scrub_f32_preserve_inf(pos_inf), pos_inf);
        assert_eq!(nan_scrub_f32_preserve_inf(neg_inf), neg_inf);
        assert_eq!(nan_scrub_f32_preserve_inf(qnan), 0);
    }

    #[test]
    fn legacy_mac_mad_and_med3_and_writelane_and_mesh_prim_mask() {
        assert_eq!(
            legacy_mac_mad_f32_flush_subnormal(0.0, f32::INFINITY, 1.5),
            1.5
        );
        assert_eq!(legacy_mac_mad_f32_flush_subnormal(0.0, f32::NAN, 2.0), 2.0);
        // Subnormal input flushed to zero
        let sub = f32::from_bits(0x0000_0001);
        assert_eq!(
            legacy_mac_mad_f32_flush_subnormal(sub, 2.0, 0.0).to_bits(),
            0
        );

        // v_med3_f32_exact
        assert_eq!(v_med3_f32_exact(-0.0, 0.0, 1.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(v_med3_f32_exact(f32::NAN, 3.0, 1.0), 1.0);

        // WRITELANE writes inactive lane (exec_mask = 0)
        assert_eq!(
            writelane_inactive_lane_preserve(0xAAAA, 0x1234, 5, 5, 0),
            0x1234
        );
        assert_eq!(
            writelane_inactive_lane_preserve(0xAAAA, 0x1234, 4, 5, 0),
            0xAAAA
        );

        // 9-bit mesh primitive index masking
        let packed = (0x1FF) | (0x123 << 10) | (0x045 << 20);
        assert_eq!(
            mask_mesh_primitive_indices_9bit(packed),
            Some([0x1FF, 0x123, 0x045])
        );
        assert_eq!(mask_mesh_primitive_indices_9bit(packed | (1 << 31)), None);
    }
}
