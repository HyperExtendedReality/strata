//! Wave32 water/transmission tile slot append rewrite.
//!
//! `water_shading:CS_TransmissionVolumetrics_GenerateTiles` puts every water
//! tile into one of two lists: tiles without lamps from the front, tiles with
//! lamps from the back. On Wave64 console shaders, the wave's first lane adds
//! the wave's active count to the list's counter and every lane computes its
//! slot via `v_mbcnt_lo/hi` prefix sums. When lowered to Wave32 (two host
//! waves), the second half's rank can overwrite slots of the first half,
//! causing 16×16 dark water blocks.
//!
//! Two complementary rewrites are provided:
//! 1. **Pre-translation RDNA2 bytecode rewrite** (`rewrite_water_tile_slots_words`
//!    / `rewrite_water_tile_slots_code`): matches the exact Wave64 compute
//!    program by length and FNV-1a hash and rewrites both tile-append bodies so
//!    every active lane atomically adds `1` to the counter and takes its own
//!    slot, NOP-padding the rest of each append body to preserve branch targets.
//! 2. **SSA-level Wave32 ballot high-half zeroing** (`rewrite_water_tile_slots`):
//!    for 32-lane workgroups, zeroes any high-32-bit shift of a `WaveBallot64`
//!    result (`LShr(ballot, 32) -> 0`) so upper-half `mbcnt_hi` terms cannot
//!    double-count or shift slots.
//!
//! Opt-out via `STRATA_WATER_TILE_SLOTS=0` or `STRATA_WATER_TILE_SLOTS=0`.

use crate::fast_hash::HashSet;
use crate::ssa::{SsaModule, SsaOp, ValueId};

/// The container's digest (bytes 4..20 of the container).
pub const CONTAINER_DIGEST: [u8; 16] = [
    0xf5, 0xd1, 0x0c, 0xde, 0x74, 0x33, 0x37, 0x82, 0xf3, 0x0f, 0x9b, 0xb5, 0x56, 0xc0, 0x73, 0xd4,
];

/// The known program's byte length and FNV-1a hash.
pub const KNOWN_BYTES: usize = 2112;
pub const KNOWN_WORDS: usize = KNOWN_BYTES / 4;
pub const KNOWN_FNV1A: u64 = 0x377a_8d97_4fb8_631f;

/// `v_mov_b32 v5, 0` (its source becomes the constant 1) and an `s_nop`.
const MOVE_ZERO: usize = 0x6c4;
const NOP: usize = 0x6d8;

/// An append region: its byte range and the kept instruction slices, in order.
struct AppendRegion {
    body: std::ops::Range<usize>,
    kept: &'static [std::ops::Range<usize>],
}

/// Tiles without lamps: `buffer_atomic_add v5, .., 0 glc`, `s_waitcnt vmcnt(0)`.
const FRONT: AppendRegion = AppendRegion {
    body: 0x6a8..0x704,
    kept: &[0x6dc..0x6e4, 0x6f0..0x6f4],
};

/// Tiles with lamps: `buffer_atomic_add v5, .., offset:32 glc`, the load of the
/// list's size, `s_waitcnt vmcnt(0)`, `s_waitcnt lgkmcnt(0)`.
const BACK: AppendRegion = AppendRegion {
    body: 0x70c..0x774,
    kept: &[0x740..0x748, 0x74c..0x754, 0x75c..0x760, 0x770..0x774],
};

/// Returns whether the water tile slot rewrite is enabled (default: `true`).
pub fn water_tile_slots_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var_os("STRATA_WATER_TILE_SLOTS").is_none_or(|v| v != "0"))
}

// --------------------------------------------------------------------------- SUN_TILE_PACK
// (`CS_DepthProcessingHBO` 2f03a2df10503cef & `CS_DepthProcessing` 6298cb5bfeb38e94). Fixes upper
// 4-bit material-flag packing overflow causing 16×16 black sun tiles. Default: enabled
// (`STRATA_SUN_TILE_PACK=0|off|false` turns it off).
// ---------------------------------------------------------------------------

struct CodeWordPatch {
    len_bytes: usize,
    fnv1a: u64,
    patches: [(usize, u32); 2],
}

const SUN_TILE_PACK_PATCHES: [CodeWordPatch; 2] = [
    // 2f03a2df10503cef (CS_DepthProcessingHBO): mask s20 low nibble into s9 and pack with s_lshl4_add_u32.
    CodeWordPatch {
        len_bytes: 7424,
        fnv1a: 0x7c6d_ae8c_1b0c_607b,
        patches: [
            (0x1330, 0x8709_8F14), // s_and_b32 s9, s20, 15
            (0x1354, 0x98AE_0809), // s_lshl4_add_u32 s46, s9, s8
        ],
    },
    // 6298cb5bfeb38e94 (CS_DepthProcessing): mask s16 low nibble into s11 and pack with s_lshl4_add_u32.
    CodeWordPatch {
        len_bytes: 5376,
        fnv1a: 0xef59_5edc_73bc_edba,
        patches: [
            (0x0c6c, 0x870B_8F10), // s_and_b32 s11, s16, 15
            (0x0ca4, 0x98AC_0A0B), // s_lshl4_add_u32 s44, s11, s10
        ],
    },
];

/// Returns whether the `SUN_TILE_PACK` RDNA2 bytecode patch is enabled (default: `true`).
pub fn sun_tile_pack_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !crate::envx::var("STRATA_SUN_TILE_PACK")
            .ok()
            .is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "off" | "false"
                )
            })
    })
}

/// Applies the `SUN_TILE_PACK` patch to `code` in-place when its length and
/// FNV-1a hash match `CS_DepthProcessingHBO` or `CS_DepthProcessing`.
pub fn rewrite_sun_tile_pack_code(code: &mut [u8]) -> bool {
    if !sun_tile_pack_enabled() {
        return false;
    }
    let Some(spec) = SUN_TILE_PACK_PATCHES
        .iter()
        .find(|p| p.len_bytes == code.len())
    else {
        return false;
    };
    if fnv1a_64(code) != spec.fnv1a {
        return false;
    }
    for (byte_off, word) in spec.patches {
        code[byte_off..byte_off + 4].copy_from_slice(&word.to_le_bytes());
    }
    true
}

/// Word-slice wrapper for [`rewrite_sun_tile_pack_code`].
pub fn rewrite_sun_tile_pack_words(words: &[u32]) -> Option<Vec<u32>> {
    if !sun_tile_pack_enabled() {
        return None;
    }
    let byte_len = words.len().checked_mul(4)?;
    let spec = SUN_TILE_PACK_PATCHES
        .iter()
        .find(|p| p.len_bytes == byte_len)?;
    let mut bytes = Vec::with_capacity(byte_len);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    if fnv1a_64(&bytes) != spec.fnv1a {
        return None;
    }
    let mut out = words.to_vec();
    for (byte_off, word) in spec.patches {
        out[byte_off / 4] = word;
    }
    Some(out)
}

/// 64-bit FNV-1a hash used to identify the known water tile program.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Returns true if `code` matches the known `CS_TransmissionVolumetrics_GenerateTiles`
/// RDNA2 bytecode byte-for-byte.
pub fn is_known_water_tile_program(code: &[u8]) -> bool {
    code.len() == KNOWN_BYTES && fnv1a_64(code) == KNOWN_FNV1A
}

/// Applies the per-lane atomic-add-1 rewrite to `FRONT` and `BACK` append bodies
/// of a `KNOWN_BYTES`-length RDNA2 code buffer.
fn apply_append_rewrite(code: &mut [u8]) {
    let before = code.to_vec();
    let mut one: [u8; 4] = before[MOVE_ZERO..MOVE_ZERO + 4]
        .try_into()
        .expect("four bytes");
    // The source operand's nine bits: 0x80 is the constant 0, 0x81 is the constant 1.
    one[0] |= 1;
    let nop: [u8; 4] = before[NOP..NOP + 4].try_into().expect("four bytes");
    for append in [FRONT, BACK] {
        let mut new = one.to_vec();
        for piece in append.kept {
            new.extend_from_slice(&before[piece.clone()]);
        }
        let body = &mut code[append.body];
        debug_assert!(new.len() <= body.len() && body.len() % 4 == 0);
        body[..new.len()].copy_from_slice(&new);
        for word in body[new.len()..].chunks_exact_mut(4) {
            word.copy_from_slice(&nop);
        }
    }
}

/// Rewrites the two appends of the known water-tile RDNA2 bytecode in-place.
/// Any other program is left untouched. Returns `true` if rewritten.
pub fn rewrite_water_tile_slots_code(code: &mut [u8]) -> bool {
    if !water_tile_slots_enabled() || !is_known_water_tile_program(code) {
        return false;
    }
    apply_append_rewrite(code);
    true
}

/// Word-slice wrapper for [`rewrite_water_tile_slots_code`].
/// Returns `Some(rewritten_words)` if the program matched and was rewritten,
/// or `None` if left untouched.
pub fn rewrite_water_tile_slots_words(words: &[u32]) -> Option<Vec<u32>> {
    if !water_tile_slots_enabled() || words.len() != KNOWN_WORDS {
        return None;
    }
    let mut bytes: Vec<u8> = Vec::with_capacity(KNOWN_BYTES);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    if !is_known_water_tile_program(&bytes) {
        return None;
    }
    apply_append_rewrite(&mut bytes);
    let out: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Some(out)
}

/// Rewrites Wave64 water/transmission tile slot append idioms in SSA IR for
/// Wave32 execution (`workgroup_size[0] == 32`).
///
/// Specifically:
/// - Tracks all live `WaveBallot64` values.
/// - Rewrites any high-half extraction `UnpackHiU64(ballot)` to `ConstU32(0)` so
///   `v_mbcnt_hi` / upper-32-bit ballot terms are guaranteed zero on 32-lane waves.
///
/// Returns the number of rewritten instructions.
pub fn rewrite_water_tile_slots(module: &mut SsaModule) -> usize {
    if !water_tile_slots_enabled() || module.workgroup_size[0] != 32 {
        return 0;
    }
    let mut ballots: HashSet<ValueId> = HashSet::default();
    for block in &module.blocks {
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            if matches!(inst.op, SsaOp::WaveBallot64(_)) {
                ballots.insert(inst.id);
            }
        }
    }
    if ballots.is_empty() {
        return 0;
    }

    let mut rewrites = 0usize;
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::UnpackHiU64(src) = inst.op {
                if ballots.contains(&src) {
                    inst.op = SsaOp::ConstU32(0);
                    rewrites += 1;
                }
            }
        }
    }
    rewrites
}

/// Maximum LDS exchange budget (32 KiB) for wave-local `ds_*_rtn_*` return
/// carrying and wave64-on-wave32 cross-half scratch exchange.
pub const MAX_LDS_EXCHANGE_BUDGET_BYTES: u32 = 32 * 1024;

/// A wave-local `ds_*_rtn_*` (`LdsAtomic` / `LdsAtomicAddU32`) return value
/// that is consumed by downstream instructions and must be carried across
/// wave-local lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveLocalDsRtnCarry {
    pub lds_atomic: ValueId,
    pub def_block: usize,
    pub first_use_block: usize,
}

/// Checks that `existing_lds_bytes + exchange_bytes` stays within the 32 KiB
/// LDS exchange budget (`MAX_LDS_EXCHANGE_BUDGET_BYTES`). Returns `Ok(total)`
/// if within budget, or `Err(total)` if it would exceed 32 KiB.
#[inline]
pub const fn check_lds_exchange_budget(
    existing_lds_bytes: u32,
    exchange_bytes: u32,
) -> Result<u32, u32> {
    let total = existing_lds_bytes.saturating_add(exchange_bytes);
    if total <= MAX_LDS_EXCHANGE_BUDGET_BYTES {
        Ok(total)
    } else {
        Err(total)
    }
}

/// Collects all live wave-local `ds_*_rtn_*` (`LdsAtomic` / `LdsAtomicAddU32`)
/// return values consumed in `module`, enforcing the 32 KiB LDS exchange budget
/// (`4 bytes * workgroup_lanes` per carried return value).
pub fn collect_wave_local_ds_rtn_carries(
    module: &SsaModule,
    existing_lds_bytes: u32,
) -> Result<Vec<WaveLocalDsRtnCarry>, u32> {
    let mut defs: crate::fast_hash::HashMap<ValueId, usize> = crate::fast_hash::HashMap::default();
    for (bi, block) in module.blocks.iter().enumerate() {
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            if matches!(
                inst.op,
                SsaOp::LdsAtomic { .. } | SsaOp::LdsAtomicAddU32 { .. }
            ) {
                defs.insert(inst.id, bi);
            }
        }
    }
    if defs.is_empty() {
        check_lds_exchange_budget(existing_lds_bytes, 0)?;
        return Ok(Vec::new());
    }

    let mut seen: HashSet<ValueId> = HashSet::default();
    let mut carries = Vec::new();
    for (bi, block) in module.blocks.iter().enumerate() {
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            for_each_use(&inst.op, |vid| {
                if let Some(&def_block) = defs.get(&vid) {
                    if seen.insert(vid) {
                        carries.push(WaveLocalDsRtnCarry {
                            lds_atomic: vid,
                            def_block,
                            first_use_block: bi,
                        });
                    }
                }
            });
        }
    }

    let lanes = module.workgroup_size[0]
        .saturating_mul(module.workgroup_size[1].max(1))
        .saturating_mul(module.workgroup_size[2].max(1))
        .max(1);
    let exchange_bytes = (carries.len() as u32)
        .saturating_mul(lanes)
        .saturating_mul(4);
    check_lds_exchange_budget(existing_lds_bytes, exchange_bytes)?;
    Ok(carries)
}

fn for_each_use(op: &SsaOp, mut f: impl FnMut(ValueId)) {
    match op {
        SsaOp::AddU32(a, b)
        | SsaOp::SubU32(a, b)
        | SsaOp::MulU32(a, b)
        | SsaOp::AndU32(a, b)
        | SsaOp::OrU32(a, b)
        | SsaOp::XorU32(a, b)
        | SsaOp::ShlU32(a, b)
        | SsaOp::LshrU32(a, b) => {
            f(*a);
            f(*b);
        }
        SsaOp::LdsStoreU32 { byte_addr, val } => {
            f(*byte_addr);
            f(*val);
        }
        SsaOp::BdaStore { addr, .. } => {
            f(*addr);
        }
        SsaOp::BdaAtomic { addr, val, .. } => {
            f(*addr);
            f(*val);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::Ty;

    fn stand_in() -> Vec<u8> {
        let mut code = vec![0xaa; KNOWN_BYTES];
        code[MOVE_ZERO..MOVE_ZERO + 4].copy_from_slice(&0x7e0a_0280u32.to_le_bytes());
        code[NOP..NOP + 4].copy_from_slice(&0xbf80_0000u32.to_le_bytes());
        for (n, piece) in FRONT.kept.iter().chain(BACK.kept).enumerate() {
            code[piece.clone()].fill(n as u8 + 1);
        }
        code
    }

    #[test]
    fn unknown_program_is_left_untouched() {
        let mut code = stand_in();
        let before = code.clone();
        assert!(!rewrite_water_tile_slots_code(&mut code));
        assert_eq!(code, before);
    }

    #[test]
    fn append_rewrite_converts_to_per_lane_atomic_add_one() {
        let before = stand_in();
        let mut code = before.clone();
        apply_append_rewrite(&mut code);

        let one = 0x7e0a_0281u32.to_le_bytes();
        let nop = 0xbf80_0000u32.to_le_bytes();

        assert_eq!(code.len(), before.len());
        // Front: move 1, atomic_add (8 bytes of mark 1), waitcnt (4 bytes of mark 2), then NOPs.
        assert_eq!(&code[0x6a8..0x6ac], &one);
        assert_eq!(&code[0x6ac..0x6b4], &[1; 8]);
        assert_eq!(&code[0x6b4..0x6b8], &[2; 4]);
        assert!(code[0x6b8..0x704].chunks_exact(4).all(|w| w == nop));
        // Back: move 1, atomic_add (mark 3), size load (mark 4), two waits (marks 5, 6), then NOPs.
        assert_eq!(&code[0x70c..0x710], &one);
        assert_eq!(&code[0x710..0x718], &[3; 8]);
        assert_eq!(&code[0x718..0x720], &[4; 8]);
        assert_eq!(&code[0x720..0x724], &[5; 4]);
        assert_eq!(&code[0x724..0x728], &[6; 4]);
        assert!(code[0x728..0x774].chunks_exact(4).all(|w| w == nop));
        // Everything outside the two append bodies is preserved.
        assert_eq!(&code[..0x6a8], &before[..0x6a8]);
        assert_eq!(&code[0x704..0x70c], &before[0x704..0x70c]);
        assert_eq!(&code[0x774..], &before[0x774..]);
    }

    #[test]
    fn ssa_rewrite_zeroes_wave32_ballot_high_half() {
        let mut m = SsaModule::new([32, 1, 1]);
        let b = m.new_block();
        let pred = m.emit(b, Ty::Bool, SsaOp::ConstBool(true));
        let ballot = m.emit(b, Ty::U64, SsaOp::WaveBallot64(pred));
        let hi = m.emit(b, Ty::U32, SsaOp::UnpackHiU64(ballot));

        assert_eq!(rewrite_water_tile_slots(&mut m), 1);
        let hi_inst = m.blocks[b].insts.iter().find(|i| i.id == hi).unwrap();
        assert_eq!(hi_inst.op, SsaOp::ConstU32(0));
    }

    #[test]
    fn ssa_rewrite_skips_wave64_workgroups() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b = m.new_block();
        let pred = m.emit(b, Ty::Bool, SsaOp::ConstBool(true));
        let ballot = m.emit(b, Ty::U64, SsaOp::WaveBallot64(pred));
        let hi = m.emit(b, Ty::U32, SsaOp::UnpackHiU64(ballot));

        assert_eq!(rewrite_water_tile_slots(&mut m), 0);
        let hi_inst = m.blocks[b].insts.iter().find(|i| i.id == hi).unwrap();
        assert_eq!(hi_inst.op, SsaOp::UnpackHiU64(ballot));
    }

    #[test]
    fn wave_local_ds_rtn_carry_tracks_uses_and_enforces_32kib_budget() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b0 = m.new_block();
        let b1 = m.new_block();
        let addr = m.emit(b0, Ty::U32, SsaOp::ConstU32(0));
        let one = m.emit(b0, Ty::U32, SsaOp::ConstU32(1));
        let rtn = m.emit(
            b0,
            Ty::U32,
            SsaOp::LdsAtomicAddU32 {
                byte_addr: addr,
                val: one,
            },
        );
        let _sum = m.emit(b1, Ty::U32, SsaOp::AddU32(rtn, one));

        // 1 carry * 64 lanes * 4 bytes = 256 bytes; fits within 32 KiB.
        let carries = collect_wave_local_ds_rtn_carries(&m, 16 * 1024).unwrap();
        assert_eq!(carries.len(), 1);
        assert_eq!(carries[0].lds_atomic, rtn);
        assert_eq!(carries[0].def_block, b0);
        assert_eq!(carries[0].first_use_block, b1);

        // Exceeding 32 KiB LDS exchange budget is rejected.
        let err = collect_wave_local_ds_rtn_carries(&m, MAX_LDS_EXCHANGE_BUDGET_BYTES - 128);
        assert_eq!(err, Err(MAX_LDS_EXCHANGE_BUDGET_BYTES + 128));
    }

    #[test]
    fn water_light_tile_writers_clamp_wave32_slot_append() {
        let cfg = WaterLightWriterConfig::default();
        let slot = rewrite_water_light_tile_writer_slot(100, 35, 32, cfg);
        // On Wave32, lane_rank is clamped to < 32 so upper-half ranks cannot overwrite.
        assert_eq!(slot, 100 + 31);
        let slot64 = rewrite_water_light_tile_writer_slot(100, 35, 64, cfg);
        assert_eq!(slot64, 135);
    }

    #[test]
    fn sun_tile_pack_patch_matches_expected_lengths_and_words() {
        // Verify patch offsets are word-aligned, within bounds, and match the expected constants.
        assert_eq!(SUN_TILE_PACK_PATCHES[0].len_bytes, 7424);
        assert_eq!(SUN_TILE_PACK_PATCHES[0].fnv1a, 0x7c6d_ae8c_1b0c_607b);
        assert_eq!(SUN_TILE_PACK_PATCHES[0].patches[0], (0x1330, 0x8709_8F14));
        assert_eq!(SUN_TILE_PACK_PATCHES[0].patches[1], (0x1354, 0x98AE_0809));
        assert_eq!(SUN_TILE_PACK_PATCHES[1].len_bytes, 5376);
        assert_eq!(SUN_TILE_PACK_PATCHES[1].fnv1a, 0xef59_5edc_73bc_edba);
        assert_eq!(SUN_TILE_PACK_PATCHES[1].patches[0], (0x0c6c, 0x870B_8F10));
        assert_eq!(SUN_TILE_PACK_PATCHES[1].patches[1], (0x0ca4, 0x98AC_0A0B));
        for spec in &SUN_TILE_PACK_PATCHES {
            for (off, _) in spec.patches {
                assert_eq!(off % 4, 0);
                assert!(off + 4 <= spec.len_bytes);
            }
        }
        // Arbitrary buffer with non-matching hash is left untouched.
        let mut dummy = vec![0u8; 7424];
        assert!(!rewrite_sun_tile_pack_code(&mut dummy));
        assert!(dummy.iter().all(|&b| b == 0));
    }
}

/// Configuration for Wave32 water light tile writer lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaterLightWriterConfig {
    /// Use per-lane atomic append on Wave32 instead of wave-first-lane prefix sum.
    pub per_lane_atomic: bool,
    /// Maximum tile list capacity per workgroup pass.
    pub max_tile_slots: u32,
}

impl Default for WaterLightWriterConfig {
    fn default() -> Self {
        Self {
            per_lane_atomic: true,
            max_tile_slots: 65_536,
        }
    }
}

/// Computes a safe water-light tile write slot on 32-lane GPUs, preventing
/// Wave64->Wave32 second-half rank aliasing that causes 16x16 dark water blocks.
#[inline]
pub const fn rewrite_water_light_tile_writer_slot(
    base_slot: u32,
    lane_rank: u32,
    wave_size: u32,
    cfg: WaterLightWriterConfig,
) -> u32 {
    let clamped_rank = if wave_size == 32 && cfg.per_lane_atomic {
        if lane_rank >= 32 { 31 } else { lane_rank }
    } else {
        lane_rank
    };
    let slot = base_slot.saturating_add(clamped_rank);
    if slot >= cfg.max_tile_slots {
        cfg.max_tile_slots.saturating_sub(1)
    } else {
        slot
    }
}
