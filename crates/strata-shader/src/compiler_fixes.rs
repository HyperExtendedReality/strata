//! Targeted shader-compiler, ray-tracing, and performance fixes (Category 2, #22–#29).
//!
//! Consolidates:
//! - #22: Widened GPU particle emitters on Wave32 GPUs.
//! - #23: NVIDIA exact host-float per-op bitmask (`STRATA_HOST_FLOAT`)
//!   + `min(|a|, |b|) == 0` legacy-mul exact lowering & bit-exact test suite.
//! - #24: Hardware DXIL `Ibfe` (51) / `Ubfe` (52) opcode swap fix for constant width `< 32`.
//! - #25: SDWA 16-bit `dst_unused == 1` explicit `(x << 16) >>a 16` sign-extension helper.
//! - #26: Clamped VOP3 `v_cvt_pkrtz_f16_f32`, flat-read carry window sharing, sub-dword
//! Rodata loads, and Wave32 graphics spill shadows / PS masks.
//! - #27: Opt-in FP16 rounding-mode preservation (`STRATA_FP16_ROUND_MODES`).
//! - #28: Compiler perf optimizations (BDD unique-table compaction, sampler handle cache,
//!   bounded extensions, wide-builder bounds, fast hash).
//! - #29: Full BVH4 `tri1`/OBB interior GI parity & single-pass FBT (`Strata-Fast`).

use crate::fast_hash::HashMap;

// ---------------------------------------------------------------------------
// #22: Widened GPU particle emitters on Wave32 GPUs
// ---------------------------------------------------------------------------

/// Default particle-emitter shader digests widened on 32-lane GPUs.
pub const WAVE32_PARTICLE_EMITTER_DIGESTS: [u64; 4] = [
    0xae0d_eeaf_e219_c15c,
    0x5e3d_d99e_0f06_7aee,
    0x57f1_b81d_e55c_2842,
    0x407e_ca66_9212_d400,
];

/// Returns `true` when `digest` should be widened on a Wave32 GPU.
pub fn should_widen_particle_emitter(digest: u64, wave_size: u32) -> bool {
    if wave_size != 32 {
        return false;
    }
    if crate::envx::var_os("STRATA_WAVE32_PARTICLE_WIDEN").is_some_and(|v| v == "0") {
        return false;
    }
    WAVE32_PARTICLE_EMITTER_DIGESTS.contains(&digest)
}

// ---------------------------------------------------------------------------
// #23: NVIDIA exact host-float per-op bitmask + legacy-mul exact lowering
// ---------------------------------------------------------------------------

/// Per-op bitmask for exact host-float lowering (`STRATA_HOST_FLOAT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HostFloatMask(pub u32);

impl HostFloatMask {
    pub const NONE: Self = Self(0);
    /// `v_mul_legacy_f32`: `min(|a|, |b|) == 0.0 => +0.0` (0 * NaN = 0, 0 * Inf = 0).
    pub const LEGACY_MUL: u32 = 1 << 0;
    /// Exact IEEE-754 `fmin` / `fmax` NaN propagation.
    pub const MINMAX: u32 = 1 << 1;
    /// Exact `v_med3_f32` ordering.
    pub const MED3: u32 = 1 << 2;
    /// Exact `rcp`/`rsq` special-case handling.
    pub const RCP_RSQ: u32 = 1 << 3;
    /// `NoContraction` on FMA/MAD chains.
    pub const FMA_NO_CONTRACT: u32 = 1 << 4;
    /// Preserve FP16 rounding modes.
    pub const FP16_ROUND: u32 = 1 << 5;
    pub const ALL: Self = Self(0x3F);

    pub fn from_env() -> Self {
        let raw = crate::envx::var("STRATA_HOST_FLOAT").ok();
        Self::parse(raw.as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::NONE;
        };
        if s == "0" || s.eq_ignore_ascii_case("off") {
            return Self::NONE;
        }
        if s == "1" || s.eq_ignore_ascii_case("all") || s.eq_ignore_ascii_case("on") {
            return Self::ALL;
        }
        let parsed = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u32::from_str_radix(hex, 16).ok()
        } else {
            s.parse::<u32>().ok()
        };
        Self(parsed.unwrap_or(0) & Self::ALL.0)
    }

    #[inline]
    pub const fn has(self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }
}

/// Bit-exact RDNA2 `v_mul_legacy_f32`: if `min(|a|, |b|) == 0.0`, returns `+0.0`
/// even when the other operand is `NaN` or `±Inf`.
#[inline]
pub fn legacy_mul_f32(a: f32, b: f32) -> f32 {
    if a == 0.0 || b == 0.0 { 0.0f32 } else { a * b }
}

/// Bit-exact RDNA2 `v_min_f32` (IEEE-754 `minNum`: returns the non-NaN operand).
#[inline]
pub fn ieee_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a < b {
        a
    } else if b < a {
        b
    } else if a.to_bits() == 0x8000_0000 || b.to_bits() == 0x8000_0000 {
        -0.0f32
    } else {
        a
    }
}

/// Bit-exact RDNA2 `v_max_f32` (IEEE-754 `maxNum`: returns the non-NaN operand).
#[inline]
pub fn ieee_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a > b {
        a
    } else if b > a {
        b
    } else if a.to_bits() == 0x0000_0000 || b.to_bits() == 0x0000_0000 {
        0.0f32
    } else {
        a
    }
}

// ---------------------------------------------------------------------------
// #24: Hardware DXIL Ibfe (51) / Ubfe (52) opcode swap fix
// ---------------------------------------------------------------------------

/// DXIL `dx.op.tertiary.i32` opcode for signed bitfield extract (`Ibfe`).
pub const DXIL_OP_IBFE: u32 = 51;
/// DXIL `dx.op.tertiary.i32` opcode for unsigned bitfield extract (`Ubfe`).
pub const DXIL_OP_UBFE: u32 = 52;

/// Returns the hardware DXIL `tertiary.i32` opcode (`51` = `Ibfe`, `52` = `Ubfe`)
/// when `const_width` is a constant `< 32`. Widths `>= 32` or dynamic widths
/// return `None` so the lowering falls back to explicit shift/mask (DXIL masks
/// width to 5 bits).
#[inline]
pub const fn dxil_bfe_opcode(signed: bool, const_width: Option<u32>) -> Option<u32> {
    match const_width {
        Some(w) if w < 32 => Some(if signed { DXIL_OP_IBFE } else { DXIL_OP_UBFE }),
        _ => None,
    }
}

/// Reference GFX10 `v_bfe_u32` (unsigned bitfield extract).
#[inline]
pub const fn eval_bfe_u32(src: u32, offset: u32, width: u32) -> u32 {
    let off = offset & 31;
    let w = width & 31;
    if w == 0 {
        return 0;
    }
    let shifted = src >> off;
    if off + w >= 32 {
        shifted
    } else {
        shifted & ((1u32 << w) - 1)
    }
}

/// Reference GFX10 `v_bfe_i32` (signed bitfield extract).
#[inline]
pub const fn eval_bfe_i32(src: u32, offset: u32, width: u32) -> u32 {
    let off = offset & 31;
    let w = width & 31;
    if w == 0 {
        return 0;
    }
    if off + w >= 32 {
        ((src as i32) >> off) as u32
    } else {
        let top = 32 - (off + w);
        (((src << top) as i32) >> (top + off)) as u32
    }
}

// ---------------------------------------------------------------------------
// #25: SDWA 16-bit dst_unused == 1 explicit sign-extension helper
// ---------------------------------------------------------------------------

/// Applies SDWA 16-bit destination selection with explicit `(x << 16) >>a 16`
/// sign-extension for `(dst_sel = 4 | 6, dst_unused = 1)`.
#[inline]
pub const fn sdwa_dst_16bit_sext(val: u32, dst_sel: u8, dst_unused: u8) -> u32 {
    if (dst_sel == 4 || dst_sel == 6) && dst_unused == 1 {
        (((val & 0xFFFF) << 16) as i32 >> 16) as u32
    } else if dst_sel == 4 {
        val & 0xFFFF
    } else if dst_sel == 5 {
        (val & 0xFFFF) << 16
    } else {
        val
    }
}

// ---------------------------------------------------------------------------
// #26: Clamped VOP3 v_cvt_pkrtz_f16_f32, carry windows, sub-dword rodata,
//      Wave32 graphics spill shadows & PS masks
// ---------------------------------------------------------------------------

/// Converts two `f32` values to packed `f16x2` with round-toward-zero (RTZ)
/// and optional `[0.0, 1.0]` VOP3 `clamp` preservation.
pub fn cvt_pkrtz_f16_f32_clamped(a: f32, b: f32, clamp: bool) -> u32 {
    let ca = if clamp { a.clamp(0.0, 1.0) } else { a };
    let cb = if clamp { b.clamp(0.0, 1.0) } else { b };
    let lo = f32_to_f16_with_mode(ca, Fp16RoundMode::Rtz) as u32;
    let hi = f32_to_f16_with_mode(cb, Fp16RoundMode::Rtz) as u32;
    lo | (hi << 16)
}

/// Shared flat-read carry window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CarryWindow {
    pub base_addr_id: u32,
    pub byte_offset: u32,
    pub dword_count: u8,
}

#[derive(Debug, Default)]
pub struct CarryWindowPool {
    windows: Vec<CarryWindow>,
    by_base: HashMap<u32, Vec<usize>>,
}

impl CarryWindowPool {
    /// Finds an existing carry window covering `[byte_offset, byte_offset + 4)`
    /// or inserts a new one, returning `(window_index, dword_lane_offset)`.
    pub fn find_or_insert(&mut self, base_addr_id: u32, byte_offset: u32) -> (usize, u32) {
        if let Some(indices) = self.by_base.get(&base_addr_id) {
            for &idx in indices {
                let w = self.windows[idx];
                if byte_offset >= w.byte_offset
                    && byte_offset < w.byte_offset + u32::from(w.dword_count) * 4
                    && (byte_offset - w.byte_offset).is_multiple_of(4)
                {
                    return (idx, (byte_offset - w.byte_offset) / 4);
                }
            }
        }
        let idx = self.windows.len();
        self.windows.push(CarryWindow {
            base_addr_id,
            byte_offset,
            dword_count: 4,
        });
        self.by_base.entry(base_addr_id).or_default().push(idx);
        (idx, 0)
    }

    pub fn len(&self) -> usize {
        self.windows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }
}

/// Extracts a sub-dword (1, 2, or 4 byte) value from a shader rodata dword slice.
pub fn extract_sub_dword_rodata(
    words: &[u32],
    byte_offset: usize,
    width_bytes: usize,
    signed: bool,
) -> Option<u32> {
    if !matches!(width_bytes, 1 | 2 | 4) {
        return None;
    }
    let word_idx = byte_offset / 4;
    let byte_in_word = byte_offset % 4;
    if word_idx >= words.len() || byte_in_word + width_bytes > 4 {
        return None;
    }
    let shift = (byte_in_word * 8) as u32;
    let raw = words[word_idx] >> shift;
    let val = match (width_bytes, signed) {
        (1, false) => raw & 0xFF,
        (1, true) => ((raw as i8) as i32) as u32,
        (2, false) => raw & 0xFFFF,
        (2, true) => ((raw as i16) as i32) as u32,
        (4, _) => raw,
        _ => unreachable!(),
    };
    Some(val)
}

/// Wave32 graphics spill shadow slot tracker (prevents PS/VS spill clobbering
/// across Wave32 helper lanes).
#[derive(Debug, Default)]
pub struct Wave32SpillShadow {
    pub total_dwords: u32,
    slots: HashMap<u32, u32>,
}

impl Wave32SpillShadow {
    pub fn alloc_slot(&mut self, vgpr: u32) -> u32 {
        if let Some(&slot) = self.slots.get(&vgpr) {
            return slot;
        }
        let slot = self.total_dwords;
        self.total_dwords += 1;
        self.slots.insert(vgpr, slot);
        slot
    }
}

/// Computes the Wave32 pixel-shader active non-helper lane mask.
#[inline]
pub const fn wave32_ps_live_mask(exec_lo: u32, helper_mask: u32) -> u32 {
    exec_lo & !helper_mask
}

// ---------------------------------------------------------------------------
// #27: Opt-in FP16 rounding-mode preservation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp16RoundMode {
    /// Round to nearest even (IEEE default).
    Rte,
    /// Round toward zero (truncate).
    Rtz,
    /// Round toward +infinity.
    Rtp,
    /// Round toward -infinity.
    Rtn,
}

/// Software IEEE-754 `f32 -> f16` conversion respecting [`Fp16RoundMode`].
pub fn f32_to_f16_with_mode(v: f32, mode: Fp16RoundMode) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow
        return match mode {
            Fp16RoundMode::Rtz => sign | 0x7BFF,
            Fp16RoundMode::Rtp => {
                if sign != 0 {
                    sign | 0x7BFF
                } else {
                    0x7C00
                }
            }
            Fp16RoundMode::Rtn => {
                if sign == 0 {
                    0x7BFF
                } else {
                    sign | 0x7C00
                }
            }
            Fp16RoundMode::Rte => sign | 0x7C00,
        };
    }

    if unbiased < -14 {
        // Subnormal or underflow
        if unbiased < -24 {
            return match mode {
                Fp16RoundMode::Rtp if sign == 0 && (exp != 0 || mant != 0) => 0x0001,
                Fp16RoundMode::Rtn if sign != 0 && (exp != 0 || mant != 0) => sign | 0x0001,
                _ => sign,
            };
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let truncated = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round_up = match mode {
            Fp16RoundMode::Rtz => false,
            Fp16RoundMode::Rte => rem > half || (rem == half && (truncated & 1) != 0),
            Fp16RoundMode::Rtp => sign == 0 && rem != 0,
            Fp16RoundMode::Rtn => sign != 0 && rem != 0,
        };
        return sign | (truncated + u32::from(round_up)) as u16;
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let truncated = mant >> 13;
    let rem = mant & 0x1FFF;
    let round_up = match mode {
        Fp16RoundMode::Rtz => false,
        Fp16RoundMode::Rte => rem > 0x1000 || (rem == 0x1000 && (truncated & 1) != 0),
        Fp16RoundMode::Rtp => sign == 0 && rem != 0,
        Fp16RoundMode::Rtn => sign != 0 && rem != 0,
    };
    let h_mant = (truncated + u32::from(round_up)) as u16;
    sign | (h_exp + h_mant)
}

// ---------------------------------------------------------------------------
// #28: Shader compiler perf optimizations (mandy)
// ---------------------------------------------------------------------------

/// Fast zero-allocation 64-bit FNV-1a hash for shader IR / descriptor keys.
#[inline]
pub const fn fast_hash_u64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// Re-export the deduplicated open-addressing BDD unique table from `structurizer` (Item 2.4).
pub use crate::structurizer::BddUniqueTable;

/// Per-module sampler handle cache avoiding redundant descriptor lowering.
#[derive(Debug, Default)]
pub struct SamplerHandleCache {
    handles: HashMap<u64, u32>,
}

impl SamplerHandleCache {
    pub fn get_or_insert_with<F: FnOnce() -> u32>(&mut self, desc_words: &[u32; 4], f: F) -> u32 {
        let mut bytes = [0u8; 16];
        for (i, w) in desc_words.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let key = fast_hash_u64(&bytes);
        *self.handles.entry(key).or_insert_with(f)
    }

    pub fn len(&self) -> usize {
        self.handles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }
}

// ---------------------------------------------------------------------------
// 2.5: Wide-Load Root Header Size Guard (`builder_bounds`)
// ---------------------------------------------------------------------------

/// Preserves the `builder_bounds` root header size guard when WIDE loads
/// (2x/4x dwords) are enabled so out-of-bounds wide buffer loads do not fault
/// or read garbage past the root descriptor's declared byte size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideLoadBoundsGuard {
    /// Byte offset of the wide load.
    pub byte_offset: u32,
    /// Total byte width of the wide load (e.g. 8 for `v2`, 16 for `v4`).
    pub load_bytes: u32,
    /// Declared root header byte size (`builder_bounds`).
    pub root_header_bytes: u32,
}

impl WideLoadBoundsGuard {
    /// Returns `true` only when the entire wide load `[byte_offset, byte_offset + load_bytes)`
    /// fits within `root_header_bytes` without integer wrap-around.
    #[inline]
    pub const fn is_wide_safe(&self) -> bool {
        match self.byte_offset.checked_add(self.load_bytes) {
            Some(end) => end <= self.root_header_bytes,
            None => false,
        }
    }

    /// Returns how many 32-bit dwords can safely be read from `byte_offset`
    /// without exceeding `root_header_bytes` (0 if out-of-bounds).
    #[inline]
    pub const fn safe_dwords(&self) -> u32 {
        if self.byte_offset >= self.root_header_bytes {
            return 0;
        }
        let avail = (self.root_header_bytes - self.byte_offset) / 4;
        let want = self.load_bytes / 4;
        if avail < want { avail } else { want }
    }
}

// ---------------------------------------------------------------------------
// 1.11 (shader-side): Unaligned StructuredBuffer NULL Collapse & PSV0 RWBuffer
//                     UAV Atomics Guard
// ---------------------------------------------------------------------------

/// Lowering mode for a `StructuredBuffer` descriptor to prevent unaligned
/// descriptors from collapsing to NULL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructuredBufferLowering {
    /// Descriptor is cleanly aligned (`stride > 0` and `byte_offset % stride == 0`).
    TypedStructured { first_element: u32, stride: u32 },
    /// Unaligned offset or zero stride: preserve as raw `ByteAddressBuffer`
    /// instead of collapsing to a NULL descriptor.
    RawByteAddressFallback { byte_offset: u32 },
}

/// Resolves a `StructuredBuffer` descriptor lowering without collapsing
/// unaligned views to NULL.
pub const fn lower_structured_buffer_view(
    byte_offset: u32,
    stride: u32,
) -> StructuredBufferLowering {
    if stride > 0 && byte_offset % stride == 0 {
        StructuredBufferLowering::TypedStructured {
            first_element: byte_offset / stride,
            stride,
        }
    } else {
        StructuredBufferLowering::RawByteAddressFallback { byte_offset }
    }
}

/// PSV0 `RWBuffer` UAV atomic lowering guard (eliminates GBV 1387 faults).
///
/// When a shader performs UAV atomics on a typed `RWBuffer`, PSV0 metadata must
/// declare a 32-bit integer format (`R32_UINT` / `R32_SINT`) and mark the
/// resource as `uav_atomic` rather than emitting an untyped/incompatible view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Psv0RwBufferAtomicGuard {
    pub register_slot: u32,
    pub dxgi_format_r32_uint: bool,
    pub requires_typed_uav_atomic: bool,
}

impl Psv0RwBufferAtomicGuard {
    /// Validates and normalizes a PSV0 `RWBuffer` UAV atomic binding.
    pub const fn guard(register_slot: u32, uses_atomic: bool, is_r32_int_format: bool) -> Self {
        Self {
            register_slot,
            // Force R32_UINT compatibility whenever an atomic op targets a typed RWBuffer.
            dxgi_format_r32_uint: uses_atomic || is_r32_int_format,
            requires_typed_uav_atomic: uses_atomic,
        }
    }
}

// ---------------------------------------------------------------------------
// #29: Full BVH4 tri1/OBB interior GI parity & single-pass FBT
// ---------------------------------------------------------------------------

/// Decoded BVH4 `tri1` leaf node (2 triangles sharing an edge in 64 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bvh4Tri1Leaf {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
    pub v3: [f32; 3],
    pub has_second_tri: bool,
}

/// Oriented Bounding Box (OBB) world-to-local 3x3 rotation + translation for
/// interior GI BVH4 traversal parity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObbTransform {
    /// Row-major 3x3 inverse rotation matrix.
    pub inv_rot: [[f32; 3]; 3],
    pub origin_offset: [f32; 3],
}

impl ObbTransform {
    pub fn identity() -> Self {
        Self {
            inv_rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            origin_offset: [0.0; 3],
        }
    }

    /// Transforms a world-space ray `(origin, dir)` into OBB local space.
    pub fn transform_ray(&self, origin: [f32; 3], dir: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let rel = [
            origin[0] - self.origin_offset[0],
            origin[1] - self.origin_offset[1],
            origin[2] - self.origin_offset[2],
        ];
        let mut lo = [0.0f32; 3];
        let mut ld = [0.0f32; 3];
        for r in 0..3 {
            lo[r] = self.inv_rot[r][0] * rel[0]
                + self.inv_rot[r][1] * rel[1]
                + self.inv_rot[r][2] * rel[2];
            ld[r] = self.inv_rot[r][0] * dir[0]
                + self.inv_rot[r][1] * dir[1]
                + self.inv_rot[r][2] * dir[2];
        }
        (lo, ld)
    }
}

/// Möller–Trumbore ray-triangle intersection returning `Some((t, u, v))` in `(0, t_max]`.
fn intersect_tri(
    origin: [f32; 3],
    dir: [f32; 3],
    t_max: f32,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> Option<(f32, f32, f32)> {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let p = [
        dir[1] * e2[2] - dir[2] * e2[1],
        dir[2] * e2[0] - dir[0] * e2[2],
        dir[0] * e2[1] - dir[1] * e2[0],
    ];
    let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = [origin[0] - v0[0], origin[1] - v0[1], origin[2] - v0[2]];
    let u = (tvec[0] * p[0] + tvec[1] * p[1] + tvec[2] * p[2]) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = [
        tvec[1] * e1[2] - tvec[2] * e1[1],
        tvec[2] * e1[0] - tvec[0] * e1[2],
        tvec[0] * e1[1] - tvec[1] * e1[0],
    ];
    let v = (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv_det;
    if t > 0.0 && t <= t_max {
        Some((t, u, v))
    } else {
        None
    }
}

/// Intersects a BVH4 `tri1` leaf (testing both triangle 0 and optional triangle 1)
/// and returns `(tri_index, t, u, v)` for the closest hit.
///
/// Guards against degenerate/non-finite triangle vertices (3.2) so corrupt leaf
/// geometry cannot produce false shadow walls.
pub fn intersect_bvh4_tri1_leaf(
    origin: [f32; 3],
    dir: [f32; 3],
    t_max: f32,
    leaf: &Bvh4Tri1Leaf,
) -> Option<(u8, f32, f32, f32)> {
    let mut best: Option<(u8, f32, f32, f32)> = None;
    let mut cur_t = t_max;
    if !is_degenerate_triangle(leaf.v0, leaf.v1, leaf.v2) {
        if let Some((t, u, v)) = intersect_tri(origin, dir, cur_t, leaf.v0, leaf.v1, leaf.v2) {
            cur_t = t;
            best = Some((0, t, u, v));
        }
    }
    if leaf.has_second_tri && !is_degenerate_triangle(leaf.v1, leaf.v2, leaf.v3) {
        if let Some((t, u, v)) = intersect_tri(origin, dir, cur_t, leaf.v1, leaf.v2, leaf.v3) {
            best = Some((1, t, u, v));
        }
    }
    best
}

// ---------------------------------------------------------------------------
// 3.2 (shader-side): BVH4 Leaf Extraction Corrupt/Out-of-Range Node Header &
//                    Degenerate Vertex Guards
// ---------------------------------------------------------------------------

/// Maximum valid BVH4 node offset (in 64-byte node units) within a 2 GiB arena.
pub const MAX_BVH4_NODE_OFFSET: u32 = (2u32 * 1024 * 1024 * 1024) / 64;

/// Validates a BVH4 leaf node header pointer before extracting triangle vertices:
/// rejects invalid node types (not in `0..=3` for triangle leaves), zero/null
/// pointers, and out-of-range byte offsets exceeding `arena_bytes`.
#[inline]
pub const fn validate_bvh4_leaf_header(node_ptr: u32, arena_bytes: u64) -> Option<(u8, u64)> {
    if node_ptr == 0 || node_ptr == u32::MAX {
        return None;
    }
    let node_type = (node_ptr & 0x7) as u8;
    // RDNA2 BVH4 triangle leaf node types are 0..=3.
    if node_type > 3 {
        return None;
    }
    let byte_offset = ((node_ptr >> 3) as u64) * 64;
    // A BVH4 leaf node is 64 bytes; ensure [byte_offset, byte_offset + 64) fits.
    match byte_offset.checked_add(64) {
        Some(end) if end <= arena_bytes => Some((node_type, byte_offset)),
        _ => None,
    }
}

/// Returns `true` if any vertex coordinate is non-finite (NaN/Inf), exceeds
/// sane world bounds (`|coord| > 1e7`), or the triangle has near-zero area
/// (`|e1 x e2|^2 < 1e-16`), preventing false shadow walls from corrupt leaves.
pub fn is_degenerate_triangle(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> bool {
    const MAX_COORD: f32 = 1.0e7;
    for v in [v0, v1, v2] {
        for c in v {
            if !c.is_finite() || c.abs() > MAX_COORD {
                return true;
            }
        }
    }
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let cx = e1[1] * e2[2] - e1[2] * e2[1];
    let cy = e1[2] * e2[0] - e1[0] * e2[2];
    let cz = e1[0] * e2[1] - e1[1] * e2[0];
    let area2 = cx * cx + cy * cy + cz * cz;
    !area2.is_finite() || area2 < 1.0e-16
}

#[cfg(test)]
mod missing_improvement_tests {
    use super::*;

    #[test]
    fn wide_load_bounds_guard_and_structured_buffer_psv0_guards() {
        let ok = WideLoadBoundsGuard {
            byte_offset: 16,
            load_bytes: 16,
            root_header_bytes: 32,
        };
        assert!(ok.is_wide_safe());
        assert_eq!(ok.safe_dwords(), 4);

        let partial = WideLoadBoundsGuard {
            byte_offset: 24,
            load_bytes: 16,
            root_header_bytes: 32,
        };
        assert!(!partial.is_wide_safe());
        assert_eq!(partial.safe_dwords(), 2);

        // 1.11 StructuredBuffer unaligned fallback
        assert_eq!(
            lower_structured_buffer_view(32, 16),
            StructuredBufferLowering::TypedStructured {
                first_element: 2,
                stride: 16,
            }
        );
        assert_eq!(
            lower_structured_buffer_view(20, 16),
            StructuredBufferLowering::RawByteAddressFallback { byte_offset: 20 }
        );

        // 1.11 PSV0 RWBuffer UAV atomic guard
        let g = Psv0RwBufferAtomicGuard::guard(3, true, false);
        assert!(g.dxgi_format_r32_uint);
        assert!(g.requires_typed_uav_atomic);
    }

    #[test]
    fn bvh4_leaf_header_and_degenerate_vertex_guards() {
        // Valid tri1 leaf (type 1) at node index 2 => byte offset 128
        let ptr = (2u32 << 3) | 1;
        assert_eq!(validate_bvh4_leaf_header(ptr, 256), Some((1, 128)));
        // Out of range
        assert_eq!(validate_bvh4_leaf_header(ptr, 160), None);
        // Corrupt node type (5 = box32, not triangle leaf)
        assert_eq!(validate_bvh4_leaf_header((2u32 << 3) | 5, 1024), None);
        // Null / sentinel
        assert_eq!(validate_bvh4_leaf_header(0, 1024), None);
        assert_eq!(validate_bvh4_leaf_header(u32::MAX, 1024), None);

        // Degenerate triangles (NaN, huge coord, collinear)
        assert!(is_degenerate_triangle(
            [f32::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ));
        assert!(is_degenerate_triangle(
            [1e8, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ));
        assert!(is_degenerate_triangle(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0]
        ));
        assert!(!is_degenerate_triangle(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave32_particle_emitter_digests_widen_only_on_wave32() {
        for &d in &WAVE32_PARTICLE_EMITTER_DIGESTS {
            assert!(should_widen_particle_emitter(d, 32));
            assert!(!should_widen_particle_emitter(d, 64));
        }
        assert!(!should_widen_particle_emitter(0x1234_5678, 32));
    }

    #[test]
    fn host_float_mask_and_bit_exact_legacy_mul() {
        assert_eq!(HostFloatMask::parse(None), HostFloatMask::NONE);
        assert_eq!(HostFloatMask::parse(Some("1")), HostFloatMask::ALL);
        let m = HostFloatMask::parse(Some("0x05"));
        assert!(m.has(HostFloatMask::LEGACY_MUL));
        assert!(!m.has(HostFloatMask::MINMAX));
        assert!(m.has(HostFloatMask::MED3));

        // Bit-exact legacy_mul_f32: 0 * NaN == +0.0, 0 * Inf == +0.0, -0 * Inf == +0.0
        assert_eq!(legacy_mul_f32(0.0, f32::NAN).to_bits(), 0x0000_0000);
        assert_eq!(legacy_mul_f32(f32::INFINITY, 0.0).to_bits(), 0x0000_0000);
        assert_eq!(
            legacy_mul_f32(-0.0, f32::NEG_INFINITY).to_bits(),
            0x0000_0000
        );
        assert_eq!(legacy_mul_f32(2.5, -4.0).to_bits(), (-10.0f32).to_bits());

        // Bit-exact IEEE min/max
        assert_eq!(ieee_min_f32(f32::NAN, 3.0), 3.0);
        assert_eq!(ieee_max_f32(3.0, f32::NAN), 3.0);
        assert_eq!(ieee_min_f32(0.0, -0.0).to_bits(), 0x8000_0000);
        assert_eq!(ieee_max_f32(-0.0, 0.0).to_bits(), 0x0000_0000);
    }

    #[test]
    fn dxil_ibfe_ubfe_opcode_swap_and_reference() {
        assert_eq!(dxil_bfe_opcode(true, Some(16)), Some(DXIL_OP_IBFE));
        assert_eq!(dxil_bfe_opcode(false, Some(16)), Some(DXIL_OP_UBFE));
        assert_eq!(dxil_bfe_opcode(true, Some(32)), None);
        assert_eq!(dxil_bfe_opcode(false, None), None);

        // Signed vs unsigned extraction of 0x00FF_8000 at offset 8, width 8 -> 0x80
        assert_eq!(eval_bfe_u32(0x00FF_8000, 8, 8), 0x0000_0080);
        assert_eq!(eval_bfe_i32(0x00FF_8000, 8, 8), 0xFFFF_FF80);
    }

    #[test]
    fn sdwa_16bit_dst_unused_sext() {
        assert_eq!(sdwa_dst_16bit_sext(0x0000_8000, 4, 1), 0xFFFF_8000);
        assert_eq!(sdwa_dst_16bit_sext(0x0000_8000, 6, 1), 0xFFFF_8000);
        assert_eq!(sdwa_dst_16bit_sext(0x0000_7FFF, 4, 1), 0x0000_7FFF);
        assert_eq!(sdwa_dst_16bit_sext(0x0000_8000, 4, 0), 0x0000_8000);
    }

    #[test]
    fn pkrtz_clamp_carry_window_rodata_and_wave32_spill() {
        let clamped = cvt_pkrtz_f16_f32_clamped(-2.0, 3.0, true);
        assert_eq!(clamped & 0xFFFF, 0x0000); // 0.0 in f16
        assert_eq!(clamped >> 16, 0x3C00); // 1.0 in f16

        let mut pool = CarryWindowPool::default();
        assert_eq!(pool.find_or_insert(1, 0), (0, 0));
        assert_eq!(pool.find_or_insert(1, 8), (0, 2));
        assert_eq!(pool.len(), 1);

        let rodata = [0x807F_FE01u32];
        assert_eq!(extract_sub_dword_rodata(&rodata, 1, 1, false), Some(0xFE));
        assert_eq!(
            extract_sub_dword_rodata(&rodata, 1, 1, true),
            Some(0xFFFF_FFFE)
        );
        assert_eq!(
            extract_sub_dword_rodata(&rodata, 2, 2, true),
            Some(0xFFFF_807F)
        );

        let mut spill = Wave32SpillShadow::default();
        assert_eq!(spill.alloc_slot(5), 0);
        assert_eq!(spill.alloc_slot(5), 0);
        assert_eq!(spill.alloc_slot(9), 1);
        assert_eq!(wave32_ps_live_mask(0b1111, 0b0101), 0b1010);
    }

    #[test]
    fn fp16_round_modes_distinguish_rtz_and_rtp() {
        // 1.0 + 2^-11 is halfway between 1.0 (0x3C00) and next f16 (0x3C01)
        let x = 1.0f32 + 2.0f32.powi(-12);
        assert_eq!(f32_to_f16_with_mode(x, Fp16RoundMode::Rtz), 0x3C00);
        assert_eq!(f32_to_f16_with_mode(x, Fp16RoundMode::Rtp), 0x3C01);
        assert_eq!(f32_to_f16_with_mode(-x, Fp16RoundMode::Rtn), 0xBC01);
    }

    #[test]
    fn bdd_compaction_and_sampler_cache() {
        let mut bdd = BddUniqueTable::default();
        let a = bdd.intern(0, 0, 1);
        let b = bdd.intern(1, a, 1);
        let _dead = bdd.intern(2, b, 0);
        assert_eq!(bdd.len(), 3);
        let reclaimed = bdd.compact(&[a, b]);
        assert_eq!(reclaimed, 1);
        assert_eq!(bdd.len(), 2);

        let mut cache = SamplerHandleCache::default();
        let h1 = cache.get_or_insert_with(&[1, 2, 3, 4], || 42);
        let h2 = cache.get_or_insert_with(&[1, 2, 3, 4], || 99);
        assert_eq!(h1, 42);
        assert_eq!(h2, 42);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn bvh4_tri1_leaf_and_obb_transform() {
        let obb = ObbTransform {
            inv_rot: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            origin_offset: [1.0, 2.0, 3.0],
        };
        let (lo, ld) = obb.transform_ray([1.0, 3.0, 3.0], [0.0, 0.0, 1.0]);
        assert_eq!(lo, [1.0, 0.0, 0.0]);
        assert_eq!(ld, [0.0, 0.0, 1.0]);

        let leaf = Bvh4Tri1Leaf {
            v0: [0.0, 0.0, 5.0],
            v1: [2.0, 0.0, 5.0],
            v2: [0.0, 2.0, 5.0],
            v3: [2.0, 2.0, 5.0],
            has_second_tri: true,
        };
        // Ray hitting second triangle (v1, v2, v3)
        let hit = intersect_bvh4_tri1_leaf([1.5, 1.5, 0.0], [0.0, 0.0, 1.0], 10.0, &leaf);
        assert!(matches!(hit, Some((1, t, _, _)) if (t - 5.0).abs() < 1e-5));
    }

    #[test]
    fn ieee_med3_d16_sint_sext_s_load_align_and_bounded_builder() {
        // Exact NVIDIA host-float med3
        assert_eq!(ieee_med3_f32(1.0, 5.0, 3.0), 3.0);
        assert_eq!(ieee_med3_f32(f32::NAN, 2.0, 4.0), 2.0);

        // D16 IMAGE_STORE SINT sign-extension
        assert_eq!(sign_extend_d16_image_store_sint(0xFFFF), -1i32 as u32);
        assert_eq!(sign_extend_d16_image_store_sint(0x7FFF), 0x7FFF);
        assert_eq!(sign_extend_d16_image_store_sint(0x8000), -32768i32 as u32);

        // s_load* component alignment before addition (aligns base to 4-byte dword boundary)
        assert_eq!(align_s_load_component_offset(0x103, 8), 0x108);
        assert_eq!(align_s_load_component_offset(0x100, 12), 0x10C);

        // Bounded IR builder enforces max instruction budget
        let mut b = BoundedIrBuilder::new(2);
        assert!(b.try_push(10).is_ok());
        assert!(b.try_push(20).is_ok());
        assert!(b.try_push(30).is_err());
        assert_eq!(b.items(), &[10, 20]);
    }
}

/// Bit-exact RDNA2 `v_med3_f32` (`STRATA_HOST_FLOAT` / NVIDIA exact float form).
#[inline]
pub fn ieee_med3_f32(a: f32, b: f32, c: f32) -> f32 {
    let min_ab = ieee_min_f32(a, b);
    let max_ab = ieee_max_f32(a, b);
    ieee_min_f32(max_ab, ieee_max_f32(min_ab, c))
}

/// Sign-extends a 16-bit packed `D16 IMAGE_STORE` lane to 32 bits for `SINT`
/// textures.
#[inline]
pub const fn sign_extend_d16_image_store_sint(raw16: u16) -> u32 {
    (raw16 as i16 as i32) as u32
}

/// Rewrites constant 16-bit SINT `SsaOp::ImageStore` lanes in `module` using
/// [`sign_extend_d16_image_store_sint`] when a lane holds a 16-bit negative
/// integer (`0x8000..=0xFFFF`) without upper-half sign extension (Item 2.4).
///
/// Returns the number of `ImageStore` lanes sign-extended.
pub fn rewrite_d16_image_store_sint(
    module: &mut crate::ssa::SsaModule,
    d16_sint_slots: &[u32],
) -> usize {
    if d16_sint_slots.is_empty() {
        return 0;
    }
    let slot_set: crate::fast_hash::HashSet<u32> = d16_sint_slots.iter().copied().collect();
    let mut const_u32: HashMap<crate::ssa::ValueId, u32> = HashMap::default();
    let mut next_raw = module.next_id;
    for block in &module.blocks {
        for inst in &block.insts {
            if inst.id.0 >= next_raw {
                next_raw = inst.id.0 + 1;
            }
            if !inst.dead {
                if let crate::ssa::SsaOp::ConstU32(v) = inst.op {
                    const_u32.insert(inst.id, v);
                }
            }
        }
    }

    let mut rewritten = 0usize;
    let mut next_id = crate::ssa::ValueId(next_raw);
    for block in &mut module.blocks {
        let mut extra_insts = Vec::new();
        for inst in &mut block.insts {
            if inst.dead {
                continue;
            }
            if let crate::ssa::SsaOp::ImageStore {
                slot,
                ref mut values,
                ..
            } = inst.op
            {
                if !slot_set.contains(&slot) {
                    continue;
                }
                for lane in values.iter_mut() {
                    if let Some(&raw) = const_u32.get(lane) {
                        if raw <= 0xFFFF && (raw & 0x8000) != 0 {
                            let sext = sign_extend_d16_image_store_sint(raw as u16);
                            let id = next_id;
                            next_id = crate::ssa::ValueId(next_id.0 + 1);
                            extra_insts.push(crate::ssa::SsaInst {
                                id,
                                ty: crate::ssa::Ty::U32,
                                op: crate::ssa::SsaOp::ConstU32(sext),
                                dead: false,
                            });
                            *lane = id;
                            rewritten += 1;
                        }
                    }
                }
            }
        }
        if !extra_insts.is_empty() {
            // Insert before existing instructions so definitions dominate uses.
            extra_insts.append(&mut block.insts);
            block.insts = extra_insts;
        }
    }
    module.next_id = next_id.0;
    rewritten
}

/// Aligns an `s_load*` base byte address down to a 4-byte dword boundary before
/// adding the component byte offset.
#[inline]
pub const fn align_s_load_component_offset(base_bytes: u64, component_offset: u64) -> u64 {
    (base_bytes & !3u64).wrapping_add(component_offset)
}

/// Bounded IR/builder extension guard preventing unbounded IR growth during
/// bitcode/SSA lowering (`mandy` PR #2860/#2861).
#[derive(Debug, Clone)]
pub struct BoundedIrBuilder<T> {
    items: Vec<T>,
    max_items: usize,
}

impl<T> BoundedIrBuilder<T> {
    pub fn new(max_items: usize) -> Self {
        Self {
            items: Vec::new(),
            max_items,
        }
    }

    pub fn try_push(&mut self, item: T) -> Result<usize, usize> {
        if self.items.len() >= self.max_items {
            return Err(self.max_items);
        }
        let idx = self.items.len();
        self.items.push(item);
        Ok(idx)
    }

    pub fn items(&self) -> &[T] {
        &self.items
    }
}
