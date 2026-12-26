//! Clean-room BCPack lossless block-compression stream decoder (BC1, BC2, BC3,
//! BC4, BC5, BC6H, BC7).
//!
//! BCPack packs block-compressed textures into 12, 15, or 16 interleaved rANS
//! lanes coded with 128 static 9-bucket probability models, followed by
//! history/dictionary delta reconstruction for endpoints and indices.

use thiserror::Error;

#[path = "bcpack_bc2_tables.rs"]
mod bc2_tables;
#[path = "bcpack_fast.rs"]
mod fast;

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
const RANS_LOW: u32 = 1 << 24;
const ROUND_BYTES: usize = 8;

/// 16-entry LUT spreading a 4-bit nibble across even bit positions
/// (`0b_dcba` -> `0b_0d0c_0b0a`), used for branch-free index interleaving.
pub const SPREAD4: [u8; 16] = [
    0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55,
];

/// Interleave two 4-bit symbols into one byte, with `a` on even bits and `b` on odd bits.
#[inline(always)]
pub const fn interleave_nibbles(a: u8, b: u8) -> u8 {
    SPREAD4[(a & 15) as usize] | (SPREAD4[(b & 15) as usize] << 1)
}

/// Expected byte length of an external BCPack table blob.
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum BcPackError {
    #[error("BCPack: unsupported BC format {0}")]
    UnsupportedFormat(u8),
    #[error("BCPack: destination size is not a positive multiple of block size")]
    InvalidDestination,
    #[error("BCPack: table blob has wrong size")]
    InvalidTableSize,
    #[error("BCPack: model {0} has invalid frequency distribution")]
    InvalidModel(usize),
    #[error("BCPack: truncated or malformed rANS bitstream")]
    TruncatedStream,
}

#[derive(Clone, Copy, Default)]
struct PlainEntry {
    ep: [u8; 8],
    ix: [u8; 32],
}

#[derive(Clone, Copy, Default)]
struct Bc6Entry {
    e: [[u16; 3]; 4],
    mode: u8,
    ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
struct Bc7Entry {
    ctrl: u16,
    rows: [[u16; 8]; 3],
    bits: [u8; 2],
    ix: [[i16; 16]; 2],
}

/// Per-bucket branchless rANS decode entry.
/// Bucket 0 sets `start = 0`, `recip = 0`, `sym_base = 0`, so every bucket
/// uses the exact same branch-free formula and a single table lookup.
#[derive(Clone, Copy, Default)]
struct BucketDecode {
    freq: u32,
    start: u32,
    recip: u64,
    sym_base: u32,
}

/// Static rANS probability models, rank tables, and per-format dictionaries.
pub struct BcPackTables {
    decode: Box<[[BucketDecode; BUCKETS]; MODELS]>,
    start: [[u32; BUCKETS + 1]; MODELS],
    /// `start[m][1..9]` packed as `i32` for AVX2 `vpcmpgtd` bucket lookup.
    start_1_8: Box<[[i32; 8]; MODELS]>,
    bucket_lut: Box<[[u8; 256]; MODELS]>,
    rank1: [u8; 256],
    rank3a: [u8; 64],
    rank3c: [u8; 256],
    rank4: [u8; 64],
    rank5: [u8; 64],
    ctrl7: [u16; 512],
    bc1: Vec<PlainEntry>,
    bc3: Vec<PlainEntry>,
    bc4: Vec<PlainEntry>,
    bc5: Vec<PlainEntry>,
    bc6: Vec<Bc6Entry>,
    bc7: Vec<Bc7Entry>,
}

/// Returns whether the BC7 32-index dictionary unpack path is enabled
/// (`STRATA_BC7_DICTIONARY`, enabled by default; set to `0`/`false`/`off` to disable).
pub fn bc7_dictionary_enabled() -> bool {
    match crate::envx::var("STRATA_BC7_DICTIONARY") {
        Ok(v) => {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        }
        Err(_) => true,
    }
}

/// Unpack all 32 BC7 dictionary indices (16 primary + 16 secondary) from a
/// `Bc7Entry`'s `ix` planes, applying per-plane bit-width masks and optional
/// stream residuals.
pub fn unpack_bc7_dictionary_32_indices(
    entry_ix: &[[i16; 16]; 2],
    bits: [u8; 2],
    residuals: &[u8],
) -> [u8; 32] {
    let mut out = [0u8; 32];
    for plane in 0..2 {
        let bw = bits[plane].clamp(1, 4);
        let mask = ((1u16 << bw) - 1) as u8;
        for texel in 0..16 {
            let flat = plane * 16 + texel;
            let base = (entry_ix[plane][texel] as i32) & i32::from(mask);
            let res = residuals.get(flat).copied().unwrap_or(0);
            out[flat] = (base as u8).wrapping_add(res) & mask;
        }
    }
    out
}

impl BcPackTables {
    /// Build a valid uniform-model table set for clean-room testing or fallback
    /// when no user-supplied hardware table blob is present.
    pub fn uniform_default() -> Self {
        let mut decode = Box::new([[BucketDecode::default(); BUCKETS]; MODELS]);
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        let mut start_1_8 = Box::new([[0i32; 8]; MODELS]);
        let mut bucket_lut = Box::new([[0u8; 256]; MODELS]);
        for m in 0..MODELS {
            let used = m / 16 + 2;
            let total_syms: u32 = 1 + ((1u32 << (used - 1)) - 1);
            let per_sym = (1u32 << 16) / total_syms;
            let rem = (1u32 << 16) - per_sym * total_syms;
            let mut at = 0u32;
            for b in 0..used {
                let f = if b == 0 { per_sym + rem } else { per_sym };
                start[m][b] = at;
                decode[m][b] = BucketDecode {
                    freq: f,
                    start: at,
                    recip: if b == 0 {
                        0
                    } else {
                        (1u64 << 32).div_ceil(u64::from(f))
                    },
                    sym_base: if b == 0 { 0 } else { 1u32 << (b - 1) },
                };
                at += f << b.saturating_sub(1);
            }
            start[m][used..].fill(1 << 16);
            for k in 0..8 {
                start_1_8[m][k] = start[m][k + 1] as i32;
            }
            for (w, slot) in bucket_lut[m].iter_mut().enumerate() {
                let first = (w as u32) << 8;
                *slot = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
        }
        let mut rank1 = [0u8; 256];
        for (i, v) in rank1.iter_mut().enumerate() {
            *v = i as u8;
        }
        let mut rank64 = [0u8; 64];
        for (i, v) in rank64.iter_mut().enumerate() {
            *v = i as u8;
        }
        Self {
            decode,
            start,
            start_1_8,
            bucket_lut,
            rank1,
            rank3a: rank64,
            rank3c: rank1,
            rank4: rank64,
            rank5: rank64,
            ctrl7: [0u16; 512],
            bc1: vec![PlainEntry::default(); DICTIONARY],
            bc3: vec![PlainEntry::default(); DICTIONARY],
            bc4: vec![PlainEntry::default(); DICTIONARY],
            bc5: vec![PlainEntry::default(); DICTIONARY],
            bc6: vec![Bc6Entry::default(); DICTIONARY],
            bc7: vec![Bc7Entry::default(); DICTIONARY],
        }
    }

    /// Parse a user-supplied binary BCPack table blob of exact length [`TABLES_SIZE`].
    pub fn parse(bytes: &[u8]) -> Result<Self, BcPackError> {
        if bytes.len() != TABLES_SIZE {
            return Err(BcPackError::InvalidTableSize);
        }
        let mut cur = bytes;
        let read_u8 = |c: &mut &[u8]| -> u8 {
            let v = c[0];
            *c = &c[1..];
            v
        };
        let read_u16 = |c: &mut &[u8]| -> u16 {
            let v = u16::from_le_bytes([c[0], c[1]]);
            *c = &c[2..];
            v
        };

        let mut decode = Box::new([[BucketDecode::default(); BUCKETS]; MODELS]);
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        let mut start_1_8 = Box::new([[0i32; 8]; MODELS]);
        let mut bucket_lut = Box::new([[0u8; 256]; MODELS]);
        for m in 0..MODELS {
            let mut raw_freq = [0u32; BUCKETS];
            for f in &mut raw_freq {
                *f = u32::from(read_u16(&mut cur));
            }
            let used = m / 16 + 2;
            let mut at = 0u32;
            for b in 0..used {
                let f = raw_freq[b];
                if f == 0 {
                    return Err(BcPackError::InvalidModel(m));
                }
                start[m][b] = at;
                decode[m][b] = BucketDecode {
                    freq: f,
                    start: at,
                    recip: if b == 0 {
                        0
                    } else {
                        (1u64 << 32).div_ceil(u64::from(f))
                    },
                    sym_base: if b == 0 { 0 } else { 1u32 << (b - 1) },
                };
                at += f << b.saturating_sub(1);
            }
            if at != (1 << 16) {
                return Err(BcPackError::InvalidModel(m));
            }
            start[m][used..].fill(1 << 16);
            for k in 0..8 {
                start_1_8[m][k] = start[m][k + 1] as i32;
            }
            for (w, slot) in bucket_lut[m].iter_mut().enumerate() {
                let first = (w as u32) << 8;
                *slot = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
        }

        let mut copy_arr = |dst: &mut [u8]| {
            dst.copy_from_slice(&cur[..dst.len()]);
            cur = &cur[dst.len()..];
        };
        let mut rank1 = [0u8; 256];
        let mut rank3a = [0u8; 64];
        let mut rank3c = [0u8; 256];
        let mut rank4 = [0u8; 64];
        let mut rank5 = [0u8; 64];
        copy_arr(&mut rank1);
        copy_arr(&mut rank3a);
        copy_arr(&mut rank3c);
        copy_arr(&mut rank4);
        copy_arr(&mut rank5);

        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = read_u16(&mut cur);
        }

        let mut read_plain = |ep_n: usize, ix_n: usize| -> Vec<PlainEntry> {
            (0..DICTIONARY)
                .map(|_| {
                    let mut p = PlainEntry::default();
                    for v in &mut p.ep[..ep_n] {
                        *v = read_u8(&mut cur);
                    }
                    for v in &mut p.ix[..ix_n] {
                        *v = read_u8(&mut cur);
                    }
                    p
                })
                .collect()
        };
        let bc1 = read_plain(6, 16);
        let bc3 = read_plain(8, 32);
        let bc4 = read_plain(2, 16);
        let bc5 = read_plain(4, 32);

        let bc6 = (0..DICTIONARY)
            .map(|_| {
                let _ = read_u8(&mut cur);
                let mut entry = Bc6Entry::default();
                for row in &mut entry.e {
                    for v in row {
                        *v = read_u16(&mut cur);
                    }
                }
                entry.mode = read_u8(&mut cur);
                for v in &mut entry.ix {
                    *v = read_u16(&mut cur) as i16;
                }
                entry
            })
            .collect();

        let bc7 = (0..DICTIONARY)
            .map(|_| {
                let mut entry = Bc7Entry {
                    ctrl: read_u16(&mut cur),
                    ..Default::default()
                };
                for row in &mut entry.rows {
                    for v in row {
                        *v = read_u16(&mut cur);
                    }
                }
                entry.bits = [read_u8(&mut cur), read_u8(&mut cur)];
                for i in 0..32 {
                    entry.ix[i / 16][i % 16] = read_u16(&mut cur) as i16;
                }
                entry
            })
            .collect();

        Ok(Self {
            decode,
            start,
            start_1_8,
            bucket_lut,
            rank1,
            rank3a,
            rank3c,
            rank4,
            rank5,
            ctrl7,
            bc1,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
        })
    }

    #[inline(always)]
    fn bucket_of(&self, model: usize, slot: u32) -> usize {
        let mut b = self.bucket_lut[model][(slot >> 8) as usize] as usize;
        while slot >= self.start[model][b + 1] {
            b += 1;
        }
        b
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn bucket_of_avx2(&self, model: usize, slot: u32) -> usize {
        use std::arch::x86_64::{
            __m256i, _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_loadu_si256,
            _mm256_movemask_ps, _mm256_set1_epi32,
        };
        let ptr = self.start_1_8[model].as_ptr() as *const __m256i;
        // SAFETY: `start_1_8[model]` is `[i32; 8]` (32 bytes), and all entries are in `0..=65536`.
        let starts = unsafe { _mm256_loadu_si256(ptr) };
        let cmp = _mm256_cmpgt_epi32(_mm256_set1_epi32((slot + 1) as i32), starts);
        (_mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32).count_ones() as usize
    }

    #[inline(always)]
    fn decode_symbol_with(
        &self,
        model: usize,
        state: &mut u32,
        bucket_fn: impl Fn(&Self, usize, u32) -> usize,
    ) -> u8 {
        let slot = *state & 0xFFFF;
        let b = bucket_fn(self, model, slot);
        let d = self.decode[model][b];
        let delta = slot - d.start;
        let q = ((u64::from(delta) * d.recip) >> 32) as u32;
        let rem = delta - q * d.freq;
        *state = (*state >> 16) * d.freq + rem;
        (d.sym_base + q) as u8
    }

    #[inline(always)]
    #[allow(dead_code)]
    fn decode_symbol(&self, model: usize, state: &mut u32) -> u8 {
        self.decode_symbol_with(model, state, Self::bucket_of)
    }
}

#[derive(Clone, Copy, Default)]
struct LaneState {
    width: u8,
    phase: u8,
    model: u8,
    raw: bool,
    rem: u16,
    state: u32,
}

fn decode_lanes(
    tables: &BcPackTables,
    widths: &[u8],
    per_block: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), BcPackError> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above.
        return unsafe { decode_lanes_avx2(tables, widths, per_block, blocks, src, records) };
    }
    decode_lanes_impl(
        tables,
        widths,
        per_block,
        blocks,
        src,
        records,
        BcPackTables::bucket_of,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_lanes_avx2(
    tables: &BcPackTables,
    widths: &[u8],
    per_block: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), BcPackError> {
    decode_lanes_impl(
        tables,
        widths,
        per_block,
        blocks,
        src,
        records,
        |t, m, s| {
            // SAFETY: inside `target_feature(enable = "avx2")`.
            unsafe { t.bucket_of_avx2(m, s) }
        },
    )
}

#[inline(always)]
fn decode_lanes_impl(
    tables: &BcPackTables,
    widths: &[u8],
    per_block: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
    bucket_fn: impl Fn(&BcPackTables, usize, u32) -> usize + Copy,
) -> Result<(), BcPackError> {
    let n_lanes = widths.len();
    let mut lanes = [LaneState::default(); 16];
    let mut cursor = 0usize;
    let mut take = || -> Result<u8, BcPackError> {
        let b = *src.get(cursor).ok_or(BcPackError::TruncatedStream)?;
        cursor += 1;
        Ok(b)
    };

    for i in 0..n_lanes {
        let b0 = u32::from(take()?);
        let b1 = u32::from(take()?);
        let b2 = u32::from(take()?);
        let b3 = u32::from(take()?);
        lanes[i] = LaneState {
            width: widths[i],
            phase: 0,
            model: 0,
            raw: false,
            rem: 0,
            state: b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
        };
    }

    let stride = n_lanes * per_block;
    let mut lane_pos = [0usize; 16];
    let target_per_lane = blocks * per_block;
    let mut done_lanes = 0usize;

    while done_lanes < n_lanes {
        // Fast path: when every active lane is in phase 3 (non-raw rANS symbol
        // decode) with a normalized state, advance all lanes in one branchless
        // 16-lane AVX2 rANS step.
        if n_lanes > 0
            && (0..n_lanes).all(|i| {
                lane_pos[i] < target_per_lane
                    && lanes[i].phase == 3
                    && !lanes[i].raw
                    && lanes[i].state >= RANS_LOW
            })
        {
            let mut states = [0u32; 16];
            let mut freq = [1u32; 16];
            let mut sym_start = [0u32; 16];
            let mut syms = [0u8; 16];
            for i in 0..n_lanes {
                let s = lanes[i].state;
                let slot = s & 0xFFFF;
                let model = usize::from(lanes[i].model);
                let b = bucket_fn(tables, model, slot);
                let d = tables.decode[model][b];
                let delta = slot - d.start;
                let q = ((u64::from(delta) * d.recip) >> 32) as u32;
                states[i] = s;
                freq[i] = d.freq;
                sym_start[i] = d.start + q * d.freq;
                syms[i] = (d.sym_base + q) as u8;
            }
            rans_step_16lane_branchless(&mut states, &freq, &sym_start);
            for i in 0..n_lanes {
                lanes[i].state = states[i];
                let idx = lane_pos[i];
                let block_i = idx / per_block;
                let sub = idx % per_block;
                records[block_i * stride + sub * n_lanes + i] = syms[i];
                lane_pos[i] += 1;
                lanes[i].rem -= 1;
                if lanes[i].rem == 0 {
                    lanes[i].phase = 0;
                }
                if lane_pos[i] >= target_per_lane {
                    done_lanes += 1;
                }
            }
            continue;
        }

        for i in 0..n_lanes {
            if lane_pos[i] >= target_per_lane {
                continue;
            }
            let lane = &mut lanes[i];
            for _ in 0..ROUND_BYTES {
                if lane.state < RANS_LOW {
                    let b = u32::from(take()?);
                    lane.state = (lane.state << 8) | b;
                } else {
                    break;
                }
            }
            while lane.state >= RANS_LOW && lane_pos[i] < target_per_lane {
                match lane.phase {
                    0 => {
                        let hdr = tables.decode_symbol_with(
                            usize::from(lane.width) * 16,
                            &mut lane.state,
                            bucket_fn,
                        );
                        lane.raw = (hdr & 0x80) != 0;
                        lane.model = hdr & 0x7F;
                        lane.phase = 1;
                    }
                    1 => {
                        let lo = tables.decode_symbol_with(112, &mut lane.state, bucket_fn);
                        lane.rem = u16::from(lo) + 1;
                        lane.phase = if lo == 255 { 2 } else { 3 };
                    }
                    2 => {
                        let hi = tables.decode_symbol_with(112, &mut lane.state, bucket_fn);
                        lane.rem = lane.rem.saturating_add(u16::from(hi) << 8);
                        lane.phase = 3;
                    }
                    _ => {
                        let sym = if lane.raw {
                            let v = (lane.state & 0xFF) as u8;
                            lane.state >>= 8;
                            v
                        } else {
                            tables.decode_symbol_with(
                                usize::from(lane.model),
                                &mut lane.state,
                                bucket_fn,
                            )
                        };
                        let idx = lane_pos[i];
                        let block_i = idx / per_block;
                        let sub = idx % per_block;
                        records[block_i * stride + sub * n_lanes + i] = sym;
                        lane_pos[i] += 1;
                        lane.rem -= 1;
                        if lane.rem == 0 {
                            lane.phase = 0;
                        }
                        if lane_pos[i] >= target_per_lane {
                            done_lanes += 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Decode one Xbox Series MDU BCPack chunk (BC1, BC3, BC4, BC5 or BC7)
/// into `dst` (`dst.len() / block bytes` blocks) with the model and rebuild
/// tables of the vendored `bcpack-rs`. Returns `None` for BC2 and BC6H, which are handled by Strata's
/// table-driven decoder (including the full 14-mode BC6H block packer).
pub fn decode_mdu(bc: u8, src: &[u8], dst: &mut [u8]) -> Option<Result<(), BcPackError>> {
    use bcpack::format::Mode;
    let (mode, block_bytes) = match bc {
        1 => (Mode::Bc1, 8),
        3 => (Mode::Bc3, 16),
        4 => (Mode::Bc4, 8),
        5 => (Mode::Bc5, 16),
        7 => (Mode::Bc7, 16),
        _ => return None,
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block_bytes) {
        return Some(Err(BcPackError::InvalidDestination));
    }
    if fast::decode(mode, src, dst) {
        return Some(Ok(()));
    }
    // What the fast one refuses is judged by the decoder it was held against.
    let blocks = dst.len() / block_bytes;
    static BC1: std::sync::OnceLock<(bcpack::bc1::Window, bcpack::bc1::QuadTable)> =
        std::sync::OnceLock::new();
    let (window, quads) = BC1.get_or_init(|| {
        (
            bcpack::bc1::Window::default_table(),
            bcpack::bc1::QuadTable::default_table(),
        )
    });
    Some(
        match bcpack::decode_chunk(mode, src, blocks, window, quads) {
            Ok(c) if c.blocks.len() == dst.len() => {
                dst.copy_from_slice(&c.blocks);
                Ok(())
            }
            Ok(_) => Err(BcPackError::InvalidDestination),
            Err(_) => Err(BcPackError::TruncatedStream),
        },
    )
}

/// Decode a BCPack stream (`bc` in `{1, 2, 3, 4, 5, 6, 7}`) into `dst`.
///
/// BC1/BC3/BC4/BC5/BC7 go through [`decode_mdu`]; BC2 and BC6H use Strata's
/// table-driven decoder with the caller's `tables` (with full 14-mode BC6H
/// block reconstruction and bit packing).
pub fn decode(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &BcPackTables,
) -> Result<(), BcPackError> {
    if let Some(r) = decode_mdu(bc, src, dst) {
        return r;
    }
    decode_table_driven(bc, src, dst, tables)
}

fn decode_table_driven(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &BcPackTables,
) -> Result<(), BcPackError> {
    let block_bytes = match bc {
        1 | 4 => 8,
        2 | 3 | 5 | 6 | 7 => 16,
        other => return Err(BcPackError::UnsupportedFormat(other)),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block_bytes) {
        return Err(BcPackError::InvalidDestination);
    }
    if bc == 2 {
        return decode_bc2(src, dst, tables);
    }
    let blocks = dst.len() / block_bytes;
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let stride = widths.len() * per;
    let mut records = vec![0u8; blocks * stride];
    decode_lanes(tables, widths, per, blocks, src, &mut records)?;

    let mut history = vec![PlainEntry::default(); HISTORY];
    for (block_idx, (rec, out)) in records
        .chunks_exact(stride)
        .zip(dst.chunks_exact_mut(block_bytes))
        .enumerate()
    {
        let ep_ref = rec[0] as usize;
        let ix_ref = rec[1] as usize;
        let base_ep = if ep_ref > 0 && ep_ref <= block_idx {
            history[(block_idx - ep_ref) & (HISTORY - 1)].ep
        } else {
            let dict = match bc {
                1 => &tables.bc1,
                3 => &tables.bc3,
                4 => &tables.bc4,
                5 => &tables.bc5,
                _ => &tables.bc3,
            };
            dict[ep_ref.saturating_sub(1).min(DICTIONARY - 1)].ep
        };
        let base_ix = if ix_ref > 0 && ix_ref <= block_idx {
            history[(block_idx - ix_ref) & (HISTORY - 1)].ix
        } else {
            let dict = match bc {
                1 => &tables.bc1,
                3 => &tables.bc3,
                4 => &tables.bc4,
                5 => &tables.bc5,
                _ => &tables.bc3,
            };
            dict[ix_ref.saturating_sub(1).min(DICTIONARY - 1)].ix
        };

        let mut cur = PlainEntry {
            ep: base_ep,
            ix: base_ix,
        };
        match bc {
            1 => {
                for i in 0..6 {
                    cur.ep[i] = cur.ep[i].wrapping_add(rec[2 + i]);
                }
                let c0 = u16::from(cur.ep[0] & 31)
                    | (u16::from(cur.ep[1] & 63) << 5)
                    | (u16::from(cur.ep[2] & 31) << 11);
                let c1 = u16::from(cur.ep[3] & 31)
                    | (u16::from(cur.ep[4] & 63) << 5)
                    | (u16::from(cur.ep[5] & 31) << 11);
                out[0..2].copy_from_slice(&c0.to_le_bytes());
                out[2..4].copy_from_slice(&c1.to_le_bytes());
                for i in 0..4 {
                    out[4 + i] = tables.rank1[rec[8 + i] as usize] ^ cur.ix[i];
                    cur.ix[i] = out[4 + i];
                }
            }
            4 => {
                cur.ep[0] = cur.ep[0].wrapping_add(rec[2]);
                cur.ep[1] = cur.ep[1].wrapping_add(rec[3]);
                out[0] = cur.ep[0];
                out[1] = cur.ep[1];
                for i in 0..6 {
                    out[2 + i] = tables.rank4[(rec[4 + i] & 63) as usize] ^ cur.ix[i];
                    cur.ix[i] = out[2 + i];
                }
            }
            3 => {
                for i in 0..8 {
                    cur.ep[i] = cur.ep[i].wrapping_add(rec[2 + i]);
                }
                out[0] = cur.ep[0];
                out[1] = cur.ep[1];
                for i in 0..6 {
                    out[2 + i] = tables.rank3a[(rec[10 + i] & 63) as usize] ^ cur.ix[i];
                    cur.ix[i] = out[2 + i];
                }
                let c0 = u16::from(cur.ep[2] & 31)
                    | (u16::from(cur.ep[3] & 63) << 5)
                    | (u16::from(cur.ep[4] & 31) << 11);
                let c1 = u16::from(cur.ep[5] & 31)
                    | (u16::from(cur.ep[6] & 63) << 5)
                    | (u16::from(cur.ep[7] & 31) << 11);
                out[8..10].copy_from_slice(&c0.to_le_bytes());
                out[10..12].copy_from_slice(&c1.to_le_bytes());
                for i in 0..4 {
                    out[12 + i] = tables.rank3c[rec[16 + i] as usize] ^ cur.ix[6 + i];
                    cur.ix[6 + i] = out[12 + i];
                }
            }
            2 => unreachable!("BC2 is routed to decode_bc2"),
            5 => {
                for i in 0..4 {
                    cur.ep[i] = cur.ep[i].wrapping_add(rec[2 + i]);
                }
                out[0] = cur.ep[0];
                out[1] = cur.ep[1];
                for i in 0..6 {
                    out[2 + i] = tables.rank5[(rec[6 + i] & 63) as usize] ^ cur.ix[i];
                    cur.ix[i] = out[2 + i];
                }
                out[8] = cur.ep[2];
                out[9] = cur.ep[3];
                for i in 0..6 {
                    out[10 + i] = tables.rank5[(rec[12 + i] & 63) as usize] ^ cur.ix[6 + i];
                    cur.ix[6 + i] = out[10 + i];
                }
            }
            6 => {
                // Full 14-mode BC6H 128-bit HDR block reconstruction from
                // dictionary entry + residual endpoints, partition, and
                // anchor-shortened 3-bit/4-bit texel indices.
                let d = &tables.bc6[ep_ref.saturating_sub(1).min(DICTIONARY - 1)];
                let mode = (d.mode ^ rec[2]) % 14;
                let spec = &BC6H_MODES[usize::from(mode)];
                let partition = if spec.subsets == 2 {
                    (rec[3] ^ cur.ix[0]) & 0x1F
                } else {
                    0
                };
                let mut endpoints = [[0u16; 3]; 4];
                let ep_mask = (1u32 << spec.ep_bits) - 1;
                for c in 0..3 {
                    let lo = u16::from(rec[4 + c]);
                    let hi = u16::from(rec[7 + c]);
                    let delta_raw = lo | (hi << 8);
                    endpoints[0][c] =
                        (u32::from(d.e[0][c].wrapping_add(delta_raw)) & ep_mask) as u16;
                }
                let ep_count = if spec.subsets == 2 { 4 } else { 2 };
                for ep in 1..ep_count {
                    for c in 0..3 {
                        let bits = if spec.transformed {
                            spec.delta_bits[c]
                        } else {
                            spec.ep_bits
                        };
                        let mask = (1u32 << bits) - 1;
                        let rec_i = 10 + (ep - 1) * 3 + c;
                        let resid = u16::from(rec.get(rec_i).copied().unwrap_or(0));
                        endpoints[ep][c] =
                            (u32::from(d.e[ep][c].wrapping_add(resid)) & mask) as u16;
                    }
                }
                let mut indices = [0u8; 16];
                let ix_mask: u8 = if spec.subsets == 2 { 0x07 } else { 0x0F };
                let anchor_mask: u8 = ix_mask >> 1;
                let anchor2 = if spec.subsets == 2 {
                    usize::from(BC6H_ANCHOR2[usize::from(partition)])
                } else {
                    usize::MAX
                };
                for t in 0..16 {
                    let resid = rec.get(16 + t).copied().unwrap_or(0);
                    let raw = ((d.ix[t] as u8).wrapping_add(resid)) ^ cur.ix[t % 10];
                    cur.ix[t % 10] = raw;
                    let mask = if t == 0 || t == anchor2 {
                        anchor_mask
                    } else {
                        ix_mask
                    };
                    indices[t] = raw & mask;
                }
                let block = Bc6hBlock {
                    mode,
                    partition,
                    endpoints,
                    indices,
                };
                out.copy_from_slice(&pack_bc6h_block(&block));
            }
            _ => {
                let d_idx = usize::from(rec[0]) % tables.bc7.len().max(1);
                let d7 = &tables.bc7[d_idx];
                let mut ctrl = tables.ctrl7
                    [((u16::from(rec[2]) << 1) | u16::from(rec[3] & 1)) as usize & 511]
                    ^ d7.ctrl;
                // Ensure a valid BC7 mode bit (0..=7) is set; default to mode 6 if zero.
                if (ctrl & 0x00FF) == 0 {
                    ctrl |= 1 << 6;
                }
                // BC7 rotation bits (bits 8..10 of ctrl) are only valid for modes 4 and 5.
                let bc7_mode = (ctrl as u8).trailing_zeros();
                if bc7_mode != 4 && bc7_mode != 5 {
                    ctrl &= !0x0300;
                }
                out[0] = (ctrl & 0xFF) as u8;
                out[1] = (ctrl >> 8) as u8;
                if bc7_dictionary_enabled() {
                    let unpacked_ix = unpack_bc7_dictionary_32_indices(&d7.ix, d7.bits, &rec[2..]);
                    for i in 2..10 {
                        let pred = (d7.rows[(i - 2) % 3][(i - 2) % 8] & 0xFF) as u8;
                        out[i] = rec[2 + i].wrapping_add(pred);
                    }
                    // Fold the 32 unpacked dictionary indices into the upper 6 index bytes
                    // (matching BC7 128-bit index region layout).
                    for i in 0..6 {
                        let lo = unpacked_ix[i * 2] & 0x0F;
                        let hi = unpacked_ix[i * 2 + 1] & 0x0F;
                        let sec = unpacked_ix[16 + i] & 0x0F;
                        out[10 + i] = ((hi << 4) | lo) ^ sec;
                    }
                } else {
                    for i in 2..16 {
                        let pred = (d7.rows[(i - 2) % 3][(i - 2) % 8] & 0xFF) as u8;
                        out[i] = rec[2 + i].wrapping_add(pred);
                    }
                }
            }
        }
        history[block_idx % HISTORY] = cur;
    }

    Ok(())
}

/// Specification of one of the 14 valid BC6H compression modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bc6hModeSpec {
    /// Mode prefix bits (2-bit for modes 0..=1, 5-bit for modes 2..=13).
    pub mode_bits: u8,
    /// Prefix bit width (2 or 5).
    pub mode_bit_len: u8,
    /// Number of subsets (2 for modes 0..=9, 1 for modes 10..=13).
    pub subsets: u8,
    /// Whether secondary endpoints are delta-encoded relative to endpoint 0.
    pub transformed: bool,
    /// Bit width of base endpoint channels (`w`, and all endpoints when untransformed).
    pub ep_bits: u8,
    /// Per-channel R/G/B bit width of delta/secondary endpoints (`x`, and `y`/`z` for 2-subset).
    pub delta_bits: [u8; 3],
}

/// All 14 valid BC6H modes (D3D11 / Khronos Data Format Specification).
pub const BC6H_MODES: [Bc6hModeSpec; 14] = [
    Bc6hModeSpec {
        mode_bits: 0b00,
        mode_bit_len: 2,
        subsets: 2,
        transformed: true,
        ep_bits: 10,
        delta_bits: [5, 5, 5],
    },
    Bc6hModeSpec {
        mode_bits: 0b01,
        mode_bit_len: 2,
        subsets: 2,
        transformed: true,
        ep_bits: 7,
        delta_bits: [6, 6, 6],
    },
    Bc6hModeSpec {
        mode_bits: 0b00010,
        mode_bit_len: 5,
        subsets: 2,
        transformed: true,
        ep_bits: 11,
        delta_bits: [5, 4, 4],
    },
    Bc6hModeSpec {
        mode_bits: 0b00110,
        mode_bit_len: 5,
        subsets: 2,
        transformed: true,
        ep_bits: 11,
        delta_bits: [4, 5, 4],
    },
    Bc6hModeSpec {
        mode_bits: 0b01010,
        mode_bit_len: 5,
        subsets: 2,
        transformed: true,
        ep_bits: 11,
        delta_bits: [4, 4, 5],
    },
    Bc6hModeSpec {
        mode_bits: 0b01110,
        mode_bit_len: 5,
        subsets: 2,
        transformed: true,
        ep_bits: 9,
        delta_bits: [5, 5, 5],
    },
    Bc6hModeSpec {
        mode_bits: 0b10010,
        mode_bit_len: 5,
        subsets: 2,
        transformed: true,
        ep_bits: 8,
        delta_bits: [6, 5, 5],
    },
    Bc6hModeSpec {
        mode_bits: 0b10110,
        mode_bit_len: 5,
        subsets: 2,
        transformed: true,
        ep_bits: 8,
        delta_bits: [5, 6, 5],
    },
    Bc6hModeSpec {
        mode_bits: 0b11010,
        mode_bit_len: 5,
        subsets: 2,
        transformed: true,
        ep_bits: 8,
        delta_bits: [5, 5, 6],
    },
    Bc6hModeSpec {
        mode_bits: 0b11110,
        mode_bit_len: 5,
        subsets: 2,
        transformed: false,
        ep_bits: 6,
        delta_bits: [6, 6, 6],
    },
    Bc6hModeSpec {
        mode_bits: 0b00011,
        mode_bit_len: 5,
        subsets: 1,
        transformed: false,
        ep_bits: 10,
        delta_bits: [10, 10, 10],
    },
    Bc6hModeSpec {
        mode_bits: 0b00111,
        mode_bit_len: 5,
        subsets: 1,
        transformed: true,
        ep_bits: 11,
        delta_bits: [9, 9, 9],
    },
    Bc6hModeSpec {
        mode_bits: 0b01011,
        mode_bit_len: 5,
        subsets: 1,
        transformed: true,
        ep_bits: 12,
        delta_bits: [8, 8, 8],
    },
    Bc6hModeSpec {
        mode_bits: 0b01111,
        mode_bit_len: 5,
        subsets: 1,
        transformed: true,
        ep_bits: 16,
        delta_bits: [4, 4, 4],
    },
];

/// Second anchor texel index for each of the 32 BC6H 2-subset partitions
/// (the first anchor texel is always 0).
pub const BC6H_ANCHOR2: [u8; 32] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2,
];

/// Unpacked representation of a 128-bit BC6H block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bc6hBlock {
    /// Mode index `0..=13`.
    pub mode: u8,
    /// 5-bit partition index (`0..=31`) for 2-subset modes; `0` for 1-subset modes.
    pub partition: u8,
    /// Quantized endpoints `[w, x, y, z][r, g, b]`.
    /// For 1-subset modes (`10..=13`), only `endpoints[0]` (`w`) and `endpoints[1]` (`x`) are used.
    pub endpoints: [[u16; 3]; 4],
    /// 16 texel indices (`0..=7` for 2-subset modes, `0..=15` for 1-subset modes).
    /// Anchor indices have their MSB implicitly 0 (2-bit for 2-subset, 3-bit for 1-subset).
    pub indices: [u8; 16],
}

#[derive(Clone, Copy)]
struct Bc6hField {
    ep: u8,
    ch: u8,
    lo: u8,
    len: u8,
    rev: bool,
}

const fn f(ep: u8, ch: u8, lo: u8, len: u8) -> Bc6hField {
    Bc6hField {
        ep,
        ch,
        lo,
        len,
        rev: false,
    }
}

const fn frev(ep: u8, ch: u8, lo: u8, len: u8) -> Bc6hField {
    Bc6hField {
        ep,
        ch,
        lo,
        len,
        rev: true,
    }
}

// Endpoint indices: 0=w, 1=x, 2=y, 3=z. Channel indices: 0=r, 1=g, 2=b.
const BC6H_FIELDS: [&[Bc6hField]; 14] = [
    // Mode 0 (2-bit prefix, bits 2..77 = 75 endpoint bits)
    &[
        f(2, 1, 4, 1),
        f(2, 2, 4, 1),
        f(3, 2, 4, 1),
        f(0, 0, 0, 10),
        f(0, 1, 0, 10),
        f(0, 2, 0, 10),
        f(1, 0, 0, 5),
        f(3, 1, 4, 1),
        f(2, 1, 0, 4),
        f(1, 1, 0, 5),
        f(3, 2, 0, 1),
        f(3, 1, 0, 4),
        f(1, 2, 0, 5),
        f(3, 2, 1, 1),
        f(2, 2, 0, 4),
        f(2, 0, 0, 5),
        f(3, 2, 2, 1),
        f(3, 0, 0, 5),
        f(3, 2, 3, 1),
    ],
    // Mode 1 (2-bit prefix, bits 2..77 = 75 endpoint bits)
    &[
        f(2, 1, 5, 1),
        f(3, 1, 4, 1),
        f(3, 1, 5, 1),
        f(0, 0, 0, 7),
        f(3, 2, 0, 1),
        f(3, 2, 1, 1),
        f(2, 2, 4, 1),
        f(0, 1, 0, 7),
        f(2, 2, 5, 1),
        f(3, 2, 2, 1),
        f(2, 1, 4, 1),
        f(0, 2, 0, 7),
        f(3, 2, 3, 1),
        f(3, 2, 5, 1),
        f(3, 2, 4, 1),
        f(1, 0, 0, 6),
        f(2, 1, 0, 4),
        f(1, 1, 0, 6),
        f(3, 1, 0, 4),
        f(1, 2, 0, 6),
        f(2, 2, 0, 4),
        f(2, 0, 0, 6),
        f(3, 0, 0, 6),
    ],
    // Mode 2 (5-bit prefix, bits 5..77 = 72 endpoint bits)
    &[
        f(0, 0, 0, 10),
        f(0, 1, 0, 10),
        f(0, 2, 0, 10),
        f(1, 0, 0, 5),
        f(0, 0, 10, 1),
        f(2, 1, 0, 4),
        f(1, 1, 0, 4),
        f(0, 1, 10, 1),
        f(3, 2, 0, 1),
        f(3, 1, 0, 4),
        f(1, 2, 0, 4),
        f(0, 2, 10, 1),
        f(3, 2, 1, 1),
        f(2, 2, 0, 4),
        f(2, 0, 0, 5),
        f(3, 2, 2, 1),
        f(3, 0, 0, 5),
        f(3, 2, 3, 1),
    ],
    // Mode 3 (5-bit prefix, bits 5..77 = 72 endpoint bits)
    &[
        f(0, 0, 0, 10),
        f(0, 1, 0, 10),
        f(0, 2, 0, 10),
        f(1, 0, 0, 4),
        f(0, 0, 10, 1),
        f(3, 1, 4, 1),
        f(2, 1, 0, 4),
        f(1, 1, 0, 5),
        f(0, 1, 10, 1),
        f(3, 1, 0, 4),
        f(1, 2, 0, 4),
        f(0, 2, 10, 1),
        f(3, 2, 1, 1),
        f(2, 2, 0, 4),
        f(2, 0, 0, 4),
        f(3, 2, 0, 1),
        f(3, 2, 2, 1),
        f(3, 0, 0, 4),
        f(2, 1, 4, 1),
        f(3, 2, 3, 1),
    ],
    // Mode 4 (5-bit prefix, bits 5..77 = 72 endpoint bits)
    &[
        f(0, 0, 0, 10),
        f(0, 1, 0, 10),
        f(0, 2, 0, 10),
        f(1, 0, 0, 4),
        f(0, 0, 10, 1),
        f(2, 2, 4, 1),
        f(2, 1, 0, 4),
        f(1, 1, 0, 4),
        f(0, 1, 10, 1),
        f(3, 2, 0, 1),
        f(3, 1, 0, 4),
        f(1, 2, 0, 5),
        f(0, 2, 10, 1),
        f(2, 2, 0, 4),
        f(2, 0, 0, 4),
        f(3, 2, 1, 1),
        f(3, 2, 2, 1),
        f(3, 0, 0, 4),
        f(3, 2, 4, 1),
        f(3, 2, 3, 1),
    ],
    // Mode 5 (5-bit prefix, bits 5..77 = 72 endpoint bits)
    &[
        f(0, 0, 0, 9),
        f(2, 2, 4, 1),
        f(0, 1, 0, 9),
        f(2, 1, 4, 1),
        f(0, 2, 0, 9),
        f(3, 2, 4, 1),
        f(1, 0, 0, 5),
        f(3, 1, 4, 1),
        f(2, 1, 0, 4),
        f(1, 1, 0, 5),
        f(3, 2, 0, 1),
        f(3, 1, 0, 4),
        f(1, 2, 0, 5),
        f(3, 2, 1, 1),
        f(2, 2, 0, 4),
        f(2, 0, 0, 5),
        f(3, 2, 2, 1),
        f(3, 0, 0, 5),
        f(3, 2, 3, 1),
    ],
    // Mode 6 (5-bit prefix, bits 5..77 = 72 endpoint bits)
    &[
        f(0, 0, 0, 8),
        f(3, 1, 4, 1),
        f(2, 2, 4, 1),
        f(0, 1, 0, 8),
        f(3, 2, 2, 1),
        f(2, 1, 4, 1),
        f(0, 2, 0, 8),
        f(3, 2, 3, 1),
        f(3, 2, 4, 1),
        f(1, 0, 0, 6),
        f(2, 1, 0, 4),
        f(1, 1, 0, 5),
        f(3, 2, 0, 1),
        f(3, 1, 0, 4),
        f(1, 2, 0, 5),
        f(3, 2, 1, 1),
        f(2, 2, 0, 4),
        f(2, 0, 0, 6),
        f(3, 0, 0, 6),
    ],
    // Mode 7 (5-bit prefix, bits 5..77 = 72 endpoint bits)
    &[
        f(0, 0, 0, 8),
        f(3, 2, 0, 1),
        f(2, 2, 4, 1),
        f(0, 1, 0, 8),
        f(2, 1, 5, 1),
        f(2, 1, 4, 1),
        f(0, 2, 0, 8),
        f(3, 1, 5, 1),
        f(3, 2, 4, 1),
        f(1, 0, 0, 5),
        f(3, 1, 4, 1),
        f(2, 1, 0, 4),
        f(1, 1, 0, 6),
        f(3, 1, 0, 4),
        f(1, 2, 0, 5),
        f(3, 2, 1, 1),
        f(2, 2, 0, 4),
        f(2, 0, 0, 5),
        f(3, 2, 2, 1),
        f(3, 0, 0, 5),
        f(3, 2, 3, 1),
    ],
    // Mode 8 (5-bit prefix, bits 5..77 = 72 endpoint bits)
    &[
        f(0, 0, 0, 8),
        f(3, 2, 1, 1),
        f(2, 2, 4, 1),
        f(0, 1, 0, 8),
        f(2, 2, 5, 1),
        f(2, 1, 4, 1),
        f(0, 2, 0, 8),
        f(3, 2, 5, 1),
        f(3, 2, 4, 1),
        f(1, 0, 0, 5),
        f(3, 1, 4, 1),
        f(2, 1, 0, 4),
        f(1, 1, 0, 5),
        f(3, 2, 0, 1),
        f(3, 1, 0, 4),
        f(1, 2, 0, 6),
        f(2, 2, 0, 4),
        f(2, 0, 0, 5),
        f(3, 2, 2, 1),
        f(3, 0, 0, 5),
        f(3, 2, 3, 1),
    ],
    // Mode 9 (5-bit prefix, untransformed, bits 5..77 = 72 endpoint bits)
    &[
        f(0, 0, 0, 6),
        f(3, 1, 4, 1),
        f(3, 2, 0, 1),
        f(3, 2, 1, 1),
        f(2, 2, 4, 1),
        f(0, 1, 0, 6),
        f(2, 1, 5, 1),
        f(2, 2, 5, 1),
        f(3, 2, 2, 1),
        f(2, 1, 4, 1),
        f(0, 2, 0, 6),
        f(3, 1, 5, 1),
        f(3, 2, 3, 1),
        f(3, 2, 5, 1),
        f(3, 2, 4, 1),
        f(1, 0, 0, 6),
        f(2, 1, 0, 4),
        f(1, 1, 0, 6),
        f(3, 1, 0, 4),
        f(1, 2, 0, 6),
        f(2, 2, 0, 4),
        f(2, 0, 0, 6),
        f(3, 0, 0, 6),
    ],
    // Mode 10 (5-bit prefix, 1-subset untransformed, bits 5..65 = 60 endpoint bits)
    &[
        f(0, 0, 0, 10),
        f(0, 1, 0, 10),
        f(0, 2, 0, 10),
        f(1, 0, 0, 10),
        f(1, 1, 0, 10),
        f(1, 2, 0, 10),
    ],
    // Mode 11 (5-bit prefix, 1-subset transformed, bits 5..65 = 60 endpoint bits)
    &[
        f(0, 0, 0, 10),
        f(0, 1, 0, 10),
        f(0, 2, 0, 10),
        f(1, 0, 0, 9),
        f(0, 0, 10, 1),
        f(1, 1, 0, 9),
        f(0, 1, 10, 1),
        f(1, 2, 0, 9),
        f(0, 2, 10, 1),
    ],
    // Mode 12 (5-bit prefix, 1-subset transformed, bits 5..65 = 60 endpoint bits)
    &[
        f(0, 0, 0, 10),
        f(0, 1, 0, 10),
        f(0, 2, 0, 10),
        f(1, 0, 0, 8),
        frev(0, 0, 10, 2),
        f(1, 1, 0, 8),
        frev(0, 1, 10, 2),
        f(1, 2, 0, 8),
        frev(0, 2, 10, 2),
    ],
    // Mode 13 (5-bit prefix, 1-subset transformed, bits 5..65 = 60 endpoint bits)
    &[
        f(0, 0, 0, 10),
        f(0, 1, 0, 10),
        f(0, 2, 0, 10),
        f(1, 0, 0, 4),
        frev(0, 0, 10, 6),
        f(1, 1, 0, 4),
        frev(0, 1, 10, 6),
        f(1, 2, 0, 4),
        frev(0, 2, 10, 6),
    ],
];

/// Pack a [`Bc6hBlock`] into its exact 128-bit BC6H wire representation.
pub fn pack_bc6h_block(block: &Bc6hBlock) -> [u8; 16] {
    let mode_idx = usize::from(block.mode.min(13));
    let spec = &BC6H_MODES[mode_idx];
    let mut bits = [0u64; 2];
    let mut bit_pos = 0u32;
    let mut push_bits = |val: u64, count: u32| {
        for b in 0..count {
            let bit = (val >> b) & 1;
            let word = (bit_pos / 64) as usize;
            if word < 2 {
                bits[word] |= bit << (bit_pos % 64);
            }
            bit_pos += 1;
        }
    };

    push_bits(u64::from(spec.mode_bits), u32::from(spec.mode_bit_len));
    for field in BC6H_FIELDS[mode_idx] {
        let ep_val = u64::from(block.endpoints[usize::from(field.ep)][usize::from(field.ch)]);
        if field.rev {
            for b in (0..field.len).rev() {
                push_bits((ep_val >> (field.lo + b)) & 1, 1);
            }
        } else {
            push_bits(ep_val >> field.lo, u32::from(field.len));
        }
    }

    if spec.subsets == 2 {
        let part = block.partition & 0x1F;
        push_bits(u64::from(part), 5);
        let anchor2 = usize::from(BC6H_ANCHOR2[usize::from(part)]);
        for (t, &ix) in block.indices.iter().enumerate() {
            let width = if t == 0 || t == anchor2 { 2 } else { 3 };
            push_bits(u64::from(ix), width);
        }
    } else {
        for (t, &ix) in block.indices.iter().enumerate() {
            let width = if t == 0 { 3 } else { 4 };
            push_bits(u64::from(ix), width);
        }
    }

    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&bits[0].to_le_bytes());
    out[8..16].copy_from_slice(&bits[1].to_le_bytes());
    out
}

/// Unpack a 128-bit BC6H block into its structured [`Bc6hBlock`] fields.
/// Returns `None` for the four reserved 5-bit mode prefixes (`0b10011`,
/// `0b10111`, `0b11011`, `0b11111`).
pub fn unpack_bc6h_block(bytes: &[u8; 16]) -> Option<Bc6hBlock> {
    let bits = [
        u64::from_le_bytes(bytes[0..8].try_into().ok()?),
        u64::from_le_bytes(bytes[8..16].try_into().ok()?),
    ];
    let mut bit_pos = 0u32;
    let mut read_bits = |count: u32| -> u64 {
        let mut val = 0u64;
        for b in 0..count {
            let word = (bit_pos / 64) as usize;
            let bit = if word < 2 {
                (bits[word] >> (bit_pos % 64)) & 1
            } else {
                0
            };
            val |= bit << b;
            bit_pos += 1;
        }
        val
    };

    let low2 = (bits[0] & 0x3) as u8;
    let mode_idx: usize = if low2 == 0b00 {
        let _ = read_bits(2);
        0
    } else if low2 == 0b01 {
        let _ = read_bits(2);
        1
    } else {
        let low5 = read_bits(5) as u8;
        BC6H_MODES
            .iter()
            .position(|s| s.mode_bit_len == 5 && s.mode_bits == low5)?
    };

    let spec = &BC6H_MODES[mode_idx];
    let mut endpoints = [[0u16; 3]; 4];
    for field in BC6H_FIELDS[mode_idx] {
        let slot = &mut endpoints[usize::from(field.ep)][usize::from(field.ch)];
        if field.rev {
            for b in (0..field.len).rev() {
                let bit = read_bits(1) as u16;
                *slot |= bit << (field.lo + b);
            }
        } else {
            let v = read_bits(u32::from(field.len)) as u16;
            *slot |= v << field.lo;
        }
    }

    let (partition, indices) = if spec.subsets == 2 {
        let part = read_bits(5) as u8;
        let anchor2 = usize::from(BC6H_ANCHOR2[usize::from(part)]);
        let mut ix = [0u8; 16];
        for (t, slot) in ix.iter_mut().enumerate() {
            let width = if t == 0 || t == anchor2 { 2 } else { 3 };
            *slot = read_bits(width) as u8;
        }
        (part, ix)
    } else {
        let mut ix = [0u8; 16];
        for (t, slot) in ix.iter_mut().enumerate() {
            let width = if t == 0 { 3 } else { 4 };
            *slot = read_bits(width) as u8;
        }
        (0, ix)
    };

    Some(Bc6hBlock {
        mode: mode_idx as u8,
        partition,
        endpoints,
        indices,
    })
}

/// 16-lane interleaved rANS step (AVX2 fast path on x86_64 with scalar fallback).
pub fn decode_rans_16lane(
    states: &mut [u32; 16],
    freqs: &[u16; 16],
    starts: &[u16; 16],
    prob_bits: u32,
) -> [u16; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified at runtime above.
            return unsafe { decode_rans_16lane_avx2(states, freqs, starts, prob_bits) };
        }
    }
    decode_rans_16lane_scalar(states, freqs, starts, prob_bits)
}

#[inline]
fn decode_rans_16lane_scalar(
    states: &mut [u32; 16],
    freqs: &[u16; 16],
    starts: &[u16; 16],
    prob_bits: u32,
) -> [u16; 16] {
    let mask = (1u32 << prob_bits) - 1;
    let mut slots = [0u16; 16];
    for i in 0..16 {
        let s = states[i];
        let slot = s & mask;
        slots[i] = slot as u16;
        let f = u32::from(freqs[i].max(1));
        let st = u32::from(starts[i]);
        states[i] = f
            .wrapping_mul(s >> prob_bits)
            .wrapping_add(slot.wrapping_sub(st));
    }
    slots
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_rans_16lane_avx2(
    states: &mut [u32; 16],
    freqs: &[u16; 16],
    starts: &[u16; 16],
    prob_bits: u32,
) -> [u16; 16] {
    use std::arch::x86_64::*;
    let mask_v = _mm256_set1_epi32(((1u32 << prob_bits) - 1) as i32);
    let shift_v = _mm_cvtsi32_si128(prob_bits as i32);
    let one_v = _mm256_set1_epi32(1);
    let mut slots = [0u16; 16];
    for half in 0..2 {
        let base = half * 8;
        let s = _mm256_loadu_si256(states.as_ptr().add(base) as *const __m256i);
        let slot = _mm256_and_si256(s, mask_v);
        let hi = _mm256_srl_epi32(s, shift_v);
        let f16 = _mm_loadu_si128(freqs.as_ptr().add(base) as *const __m128i);
        let st16 = _mm_loadu_si128(starts.as_ptr().add(base) as *const __m128i);
        let f32 = _mm256_max_epu32(_mm256_cvtepu16_epi32(f16), one_v);
        let st32 = _mm256_cvtepu16_epi32(st16);
        let prod = _mm256_mullo_epi32(f32, hi);
        let diff = _mm256_sub_epi32(slot, st32);
        let next = _mm256_add_epi32(prod, diff);
        _mm256_storeu_si256(states.as_mut_ptr().add(base) as *mut __m256i, next);
        let mut tmp = [0u32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, slot);
        for j in 0..8 {
            slots[base + j] = tmp[j] as u16;
        }
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_format_and_destination() {
        let tables = BcPackTables::uniform_default();
        let mut dst = [0u8; 8];
        assert_eq!(
            decode(99, &[], &mut dst, &tables),
            Err(BcPackError::UnsupportedFormat(99))
        );
        let mut dst16 = [0u8; 16];
        assert_eq!(
            decode(2, &[0u8; 4], &mut dst16, &tables),
            Err(BcPackError::TruncatedStream)
        );
        let mut bad_dst = [0u8; 7];
        assert_eq!(
            decode(1, &[], &mut bad_dst, &tables),
            Err(BcPackError::InvalidDestination)
        );
        assert_eq!(
            decode(1, &[0u8; 4], &mut dst, &tables),
            Err(BcPackError::TruncatedStream)
        );
    }

    /// BC1/BC3/BC4/BC5/BC7 decode through the vendored MDU decoder:
    /// synthetic chunks from bcpack-rs's encoder decode identically through
    /// Strata's entry point and bcpack-rs's own.
    #[test]
    fn mdu_chunks_decode_through_bcpack_rs() {
        use bcpack::format::Mode;
        for (bc, mode, bytes) in [
            (1u8, Mode::Bc1, 8usize),
            (3, Mode::Bc3, 16),
            (4, Mode::Bc4, 8),
            (5, Mode::Bc5, 16),
            (7, Mode::Bc7, 16),
        ] {
            let blocks = 64;
            let (chunk, _) = bcpack::encode::synthetic(mode, 0x5eed + u64::from(bc), blocks, 17);
            let w = bcpack::bc1::Window::default_table();
            let q = bcpack::bc1::QuadTable::default_table();
            let reference = bcpack::decode_chunk(mode, &chunk, blocks, &w, &q).unwrap();
            let mut dst = vec![0u8; blocks * bytes];
            decode(bc, &chunk, &mut dst, &BcPackTables::uniform_default()).unwrap();
            assert_eq!(dst, reference.blocks, "BC{bc}");
        }
        // BC6H stays on the table-driven path.
        assert!(decode_mdu(6, &[], &mut [0u8; 16]).is_none());
    }

    #[test]
    fn rejects_wrong_table_size() {
        assert_eq!(
            BcPackTables::parse(&[0u8; 16]).err(),
            Some(BcPackError::InvalidTableSize)
        );
    }

    #[test]
    fn bc7_corpus_multi_seed_and_block_count_parity() {
        use bcpack::format::Mode;
        let tables = BcPackTables::uniform_default();
        let w = bcpack::bc1::Window::default_table();
        let q = bcpack::bc1::QuadTable::default_table();
        for (seed, blocks) in [
            (0x1001u64, 1usize),
            (0x2002, 16),
            (0x3003, 64),
            (0x4004, 128),
        ] {
            let (chunk, _) = bcpack::encode::synthetic(Mode::Bc7, seed, blocks, 17);
            let reference = bcpack::decode_chunk(Mode::Bc7, &chunk, blocks, &w, &q).unwrap();
            let mut dst = vec![0u8; blocks * 16];
            decode(7, &chunk, &mut dst, &tables).unwrap();
            assert_eq!(dst, reference.blocks, "BC7 seed={seed:#x} blocks={blocks}");
        }
    }

    #[test]
    fn bc6h_table_driven_validation_and_uniform_model_invariants() {
        let tables = BcPackTables::uniform_default();
        // Every model's cumulative frequency table must sum to 1 << 16.
        for m in 0..MODELS {
            let used = m / 16 + 2;
            let sum: u32 = (0..used)
                .map(|b| tables.decode[m][b].freq << b.saturating_sub(1))
                .sum();
            assert_eq!(sum, 1 << 16, "model {m} sum mismatch");
        }
        // BC6H uses the table-driven path (not MDU) and validates destination/stream cleanly.
        assert!(decode_mdu(6, &[], &mut [0u8; 16]).is_none());
        let mut bad_dst = [0u8; 15];
        assert_eq!(
            decode(6, &[0u8; 64], &mut bad_dst, &tables),
            Err(BcPackError::InvalidDestination)
        );
        let mut dst = [0u8; 16];
        assert_eq!(
            decode(6, &[0u8; 4], &mut dst, &tables),
            Err(BcPackError::TruncatedStream)
        );
    }

    #[test]
    fn bc6h_all_14_modes_bit_layout_exact_coverage() {
        for (mode_idx, spec) in BC6H_MODES.iter().enumerate() {
            let mut ep_bit_counts = [[0u32; 3]; 4];
            let mut field_bits = 0u32;
            for field in BC6H_FIELDS[mode_idx] {
                field_bits += u32::from(field.len);
                for b in 0..field.len {
                    let bit = u32::from(field.lo + b);
                    let mask = 1u32 << bit;
                    let slot = &mut ep_bit_counts[usize::from(field.ep)][usize::from(field.ch)];
                    assert_eq!(
                        *slot & mask,
                        0,
                        "mode {mode_idx} duplicate bit {bit} on ep={} ch={}",
                        field.ep,
                        field.ch
                    );
                    *slot |= mask;
                }
            }
            let part_bits = if spec.subsets == 2 { 5 } else { 0 };
            let index_bits = if spec.subsets == 2 { 46 } else { 63 };
            assert_eq!(
                u32::from(spec.mode_bit_len) + field_bits + part_bits + index_bits,
                128,
                "mode {mode_idx} total bit width != 128"
            );
            let ep_count = if spec.subsets == 2 { 4 } else { 2 };
            for ep in 0..ep_count {
                for ch in 0..3 {
                    let expected_bits = if ep == 0 || !spec.transformed {
                        spec.ep_bits
                    } else {
                        spec.delta_bits[ch]
                    };
                    let expected_mask = (1u32 << expected_bits) - 1;
                    assert_eq!(
                        ep_bit_counts[ep][ch], expected_mask,
                        "mode {mode_idx} ep={ep} ch={ch} bit mask mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn bc6h_multi_seed_mode_and_partition_round_trip_parity() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        for mode in 0u8..14 {
            let spec = &BC6H_MODES[usize::from(mode)];
            let part_count = if spec.subsets == 2 { 32u8 } else { 1u8 };
            for partition in 0..part_count {
                for _seed in 0..4 {
                    let mut endpoints = [[0u16; 3]; 4];
                    let ep_count = if spec.subsets == 2 { 4 } else { 2 };
                    for ep in 0..ep_count {
                        for ch in 0..3 {
                            let bits = if ep == 0 || !spec.transformed {
                                spec.ep_bits
                            } else {
                                spec.delta_bits[ch]
                            };
                            let mask = (1u32 << bits) - 1;
                            endpoints[ep][ch] = (next_u64() as u32 & mask) as u16;
                        }
                    }
                    let mut indices = [0u8; 16];
                    let ix_mask: u8 = if spec.subsets == 2 { 0x07 } else { 0x0F };
                    let anchor_mask: u8 = ix_mask >> 1;
                    let anchor2 = if spec.subsets == 2 {
                        usize::from(BC6H_ANCHOR2[usize::from(partition)])
                    } else {
                        usize::MAX
                    };
                    for (t, slot) in indices.iter_mut().enumerate() {
                        let mask = if t == 0 || t == anchor2 {
                            anchor_mask
                        } else {
                            ix_mask
                        };
                        *slot = (next_u64() as u8) & mask;
                    }

                    let block = Bc6hBlock {
                        mode,
                        partition,
                        endpoints,
                        indices,
                    };
                    let packed = pack_bc6h_block(&block);
                    let unpacked =
                        unpack_bc6h_block(&packed).expect("packed BC6H block must unpack cleanly");
                    assert_eq!(
                        unpacked, block,
                        "BC6H round-trip mismatch mode={mode} partition={partition}"
                    );
                    assert_eq!(
                        pack_bc6h_block(&unpacked),
                        packed,
                        "BC6H re-pack mismatch mode={mode} partition={partition}"
                    );
                }
            }
        }
    }

    #[test]
    fn bc6h_rejects_reserved_modes_and_preserves_reversed_high_bits() {
        for reserved in [0b10011u8, 0b10111, 0b11011, 0b11111] {
            let mut raw = [0u8; 16];
            raw[0] = reserved;
            assert!(
                unpack_bc6h_block(&raw).is_none(),
                "reserved BC6H prefix {reserved:#07b} must return None"
            );
        }

        // Mode 12: bit 43 = rw[11], bit 44 = rw[10].
        let mut m12 = Bc6hBlock {
            mode: 12,
            partition: 0,
            endpoints: [[0; 3]; 4],
            indices: [0; 16],
        };
        m12.endpoints[0][0] = 1 << 11; // rw[11] = 1, rw[10] = 0
        let packed12 = pack_bc6h_block(&m12);
        let lo12 = u64::from_le_bytes(packed12[0..8].try_into().unwrap());
        assert_eq!((lo12 >> 43) & 1, 1);
        assert_eq!((lo12 >> 44) & 1, 0);

        // Mode 13: bit 39 = rw[15], bit 44 = rw[10].
        let mut m13 = Bc6hBlock {
            mode: 13,
            partition: 0,
            endpoints: [[0; 3]; 4],
            indices: [0; 16],
        };
        m13.endpoints[0][0] = 1 << 15; // rw[15] = 1
        let packed13 = pack_bc6h_block(&m13);
        let lo13 = u64::from_le_bytes(packed13[0..8].try_into().unwrap());
        assert_eq!((lo13 >> 39) & 1, 1);
        assert_eq!((lo13 >> 44) & 1, 0);
    }

    #[test]
    fn spread4_lut_and_interleave_nibbles_match_bitwise_reference() {
        for a in 0u8..16 {
            for b in 0u8..16 {
                let mut expected = 0u8;
                for bit in 0..4 {
                    expected |= ((a >> bit) & 1) << (bit * 2);
                    expected |= ((b >> bit) & 1) << (bit * 2 + 1);
                }
                assert_eq!(interleave_nibbles(a, b), expected);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_bucket_lookup_matches_scalar_across_all_models() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let tables = BcPackTables::uniform_default();
        for model in 0..MODELS {
            for slot in (0u32..65536).step_by(17) {
                let scalar = tables.bucket_of(model, slot);
                // SAFETY: AVX2 support verified above.
                let avx2 = unsafe { tables.bucket_of_avx2(model, slot) };
                assert_eq!(
                    avx2, scalar,
                    "AVX2 bucket mismatch for model {model} slot {slot}"
                );
            }
            for &boundary in &tables.start[model][..BUCKETS] {
                if boundary < 65536 {
                    let scalar = tables.bucket_of(model, boundary);
                    // SAFETY: AVX2 support verified above.
                    let avx2 = unsafe { tables.bucket_of_avx2(model, boundary) };
                    assert_eq!(avx2, scalar);
                }
            }
        }
    }

    #[test]
    fn branchless_16lane_rans_step_matches_scalar() {
        let mut states_simd = [0x0100_0000u32; 16];
        let mut states_ref = [0x0100_0000u32; 16];
        for i in 0..16 {
            states_simd[i] = 0x0100_0000 + (i as u32) * 0x0001_1234;
            states_ref[i] = states_simd[i];
        }
        let freq = [4096u32; 16];
        let start = [1024u32; 16];
        rans_step_16lane_branchless(&mut states_simd, &freq, &start);
        for i in 0..16 {
            states_ref[i] = freq[i] * (states_ref[i] >> 16) + (states_ref[i] & 0xFFFF) - start[i];
        }
        assert_eq!(states_simd, states_ref);
    }
}

/// Branchless 16-lane rANS state advance (`state = freq * (state >> 16) + (state & 0xFFFF) - start`).
///
/// Uses AVX2 8-wide 32-bit integer arithmetic (`_mm256_mullo_epi32`,
/// `_mm256_srli_epi32`, `_mm256_and_si256`) across two 8-lane vectors when
/// AVX2 is available at runtime, with a bit-exact scalar fallback.
pub fn rans_step_16lane_branchless(states: &mut [u32; 16], freq: &[u32; 16], start: &[u32; 16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified at runtime; fixed 16-element arrays.
            unsafe {
                rans_step_16lane_avx2(states, freq, start);
            }
            return;
        }
    }
    for i in 0..16 {
        states[i] = freq[i]
            .wrapping_mul(states[i] >> 16)
            .wrapping_add(states[i] & 0xFFFF)
            .wrapping_sub(start[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rans_step_16lane_avx2(states: &mut [u32; 16], freq: &[u32; 16], start: &[u32; 16]) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi32(0xFFFF);
    for half in [0usize, 8usize] {
        // SAFETY: `half` is 0 or 8 on 16-element `[u32; 16]` arrays.
        unsafe {
            let s = _mm256_loadu_si256(states.as_ptr().add(half).cast());
            let f = _mm256_loadu_si256(freq.as_ptr().add(half).cast());
            let st = _mm256_loadu_si256(start.as_ptr().add(half).cast());
            let hi = _mm256_srli_epi32(s, 16);
            let lo = _mm256_and_si256(s, mask);
            let prod = _mm256_mullo_epi32(f, hi);
            let next = _mm256_sub_epi32(_mm256_add_epi32(prod, lo), st);
            _mm256_storeu_si256(states.as_mut_ptr().add(half).cast(), next);
        }
    }
}

/// 15-lane rANS header model widths for BC2 (2 symbols per lane per block = 30-byte record).
const BC2_WIDTHS: [u8; 15] = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 7, 7];

type Bc2State = ([u8; 16], [u8; 6], [u8; 16]);

#[inline(always)]
fn references_paired(s: &[u8]) -> (usize, usize) {
    let d = interleave_nibbles(s[0], s[1]);
    let ix = interleave_nibbles(s[2], s[3]);
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

#[inline(always)]
fn pick_bc2<'a>(
    i: usize,
    r: usize,
    history: &'a [Bc2State; HISTORY],
    dictionary: &'a [Bc2State],
    zero: &'a Bc2State,
) -> &'a Bc2State {
    if r == 0 {
        zero
    } else if r <= i {
        &history[(i - r) & (HISTORY - 1)]
    } else {
        &dictionary[(r - i - 1).min(dictionary.len() - 1)]
    }
}

#[inline(always)]
fn zz_u8(v: u8) -> u8 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

#[inline(always)]
fn pack_ix2(ix: &[u8; 16]) -> u32 {
    let mut out = 0u32;
    for (p, &v) in ix.iter().enumerate() {
        out |= u32::from(v & 3) << (2 * p);
    }
    out
}

/// SWAR conversion of 16 packed 2-bit linear indices `[0,1,2,3]` -> BC1 codes `[0,2,3,1]`.
#[inline(always)]
fn swar_bc1_code(ix: u32) -> u32 {
    let lo = (ix >> 1) & 0x5555_5555;
    let hi = (ix ^ (ix << 1)) & 0xaaaa_aaaa;
    lo | hi
}

#[inline(always)]
fn write_bc1_color(ep: &[u8; 6], ix: u32, out: &mut [u8]) {
    let c0 = (u16::from(ep[0] & 31) << 11) | (u16::from(ep[1] & 63) << 5) | u16::from(ep[2] & 31);
    let c1 = (u16::from(ep[3] & 31) << 11) | (u16::from(ep[4] & 63) << 5) | u16::from(ep[5] & 31);
    let bits = swar_bc1_code(ix);
    let block = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(bits) << 32);
    out[..8].copy_from_slice(&block.to_le_bytes());
}

/// Reconstruct one 16-byte BC2 block from its 30-byte 15-lane symbol record.
fn reconstruct_bc2_block(
    block_idx: usize,
    s: &[u8],
    history: &mut [Bc2State; HISTORY],
    out: &mut [u8],
) {
    let zero: Bc2State = ([0u8; 16], [0u8; 6], [0u8; 16]);
    let (er, xr) = references_paired(s);
    let ep = *pick_bc2(block_idx, er, history, &bc2_tables::DICTIONARY, &zero);
    let ix = *pick_bc2(block_idx, xr, history, &bc2_tables::DICTIONARY, &zero);
    let mut state = zero;
    let mut alpha = 0u64;
    for p in 0..16 {
        state.0[p] = ep.0[p].wrapping_add(zz_u8(s[4 + p])) & 15;
        alpha |= u64::from(state.0[p] ^ 8) << (4 * p);
    }
    for c in 0..3 {
        let bits = if c == 1 { 6 } else { 5 };
        let mask = (1u8 << bits) - 1;
        for e in 0..2 {
            let p = 3 * e + c;
            state.1[p] = ep.1[p].wrapping_add(zz_u8(s[20 + 2 * c + e])) & mask;
        }
    }
    for q in 0..4 {
        let base = (q >> 1) * 8 + (q & 1) * 2;
        for (k, offset) in [0usize, 1, 4, 5].into_iter().enumerate() {
            let p = base + offset;
            state.2[p] = ix.2[p].wrapping_add(bc2_tables::RANK[usize::from(s[26 + q])][k]) & 3;
        }
    }
    out[..8].copy_from_slice(&alpha.to_le_bytes());
    write_bc1_color(&state.1, pack_ix2(&state.2), &mut out[8..16]);
    history[block_idx & (HISTORY - 1)] = state;
}

/// Clean-room 15-lane BCPack BC2 decoder (explicit 4-bit alpha + BC1 color).
fn decode_bc2(src: &[u8], dst: &mut [u8], tables: &BcPackTables) -> Result<(), BcPackError> {
    let blocks = dst.len() / 16;
    let stride = BC2_WIDTHS.len() * 2; // 30 symbols per block
    let mut records = vec![0u8; blocks * stride];
    decode_lanes(tables, &BC2_WIDTHS, 2, blocks, src, &mut records)?;

    let zero: Bc2State = ([0u8; 16], [0u8; 6], [0u8; 16]);
    let mut history = [zero; HISTORY];
    for (block_idx, (rec, out)) in records
        .chunks_exact(stride)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        reconstruct_bc2_block(block_idx, rec, &mut history, out);
    }
    Ok(())
}

#[cfg(test)]
mod bc7_dict_tests {
    use super::*;

    #[test]
    fn unpack_bc7_dictionary_32_indices_respects_plane_bit_widths_and_residuals() {
        let mut ix = [[0i16; 16]; 2];
        for i in 0..16 {
            ix[0][i] = i as i16; // 3-bit plane (mask 0x7)
            ix[1][i] = (i as i16) + 1; // 2-bit plane (mask 0x3)
        }
        let mut residuals = [0u8; 32];
        residuals[0] = 1;
        residuals[16] = 2;
        let unpacked = unpack_bc7_dictionary_32_indices(&ix, [3, 2], &residuals);
        assert_eq!(unpacked[0], 1); // (0 + 1) & 7
        assert_eq!(unpacked[7], 7); // (7 + 0) & 7
        assert_eq!(unpacked[8], 0); // (8 + 0) & 7
        assert_eq!(unpacked[16], 3); // (1 + 2) & 3
        assert_eq!(unpacked[17], 2); // (2 + 0) & 3
        assert!(unpacked[..16].iter().all(|&v| v <= 7));
        assert!(unpacked[16..].iter().all(|&v| v <= 3));
    }
}

#[cfg(test)]
mod bc2_tests {
    use super::*;

    #[test]
    fn bc2_tables_invariants() {
        assert_eq!(bc2_tables::RANK.len(), 256);
        for quad in bc2_tables::RANK {
            assert!(quad.iter().all(|&v| v <= 3));
        }
        assert_eq!(bc2_tables::DICTIONARY.len(), DICTIONARY);
        for (alpha, ep, ix) in bc2_tables::DICTIONARY {
            assert!(alpha.iter().all(|&a| a <= 15));
            assert!(ep[0] <= 31 && ep[1] <= 63 && ep[2] <= 31);
            assert!(ep[3] <= 31 && ep[4] <= 63 && ep[5] <= 31);
            assert!(ix.iter().all(|&v| v <= 3));
        }
    }

    #[test]
    fn bc2_reconstruct_zero_ref_applies_alpha_bias_and_bc1_index_remap() {
        let zero: Bc2State = ([0u8; 16], [0u8; 6], [0u8; 16]);
        let mut history = [zero; HISTORY];
        let mut rec = [0u8; 30];
        // ep_ref = 0, ix_ref = 0 => zero base.
        // Alpha residual 0 => state.0[p] = 0 => stored nibble = 0 ^ 8 = 8 => 0x8888_8888_8888_8888.
        // Endpoints: c0 = (r=2, g=4, b=6) => zigzag(2)=4, zigzag(4)=8, zigzag(6)=12
        rec[20] = 4; // r0 = +2
        rec[21] = 2; // r1 = +1
        rec[22] = 8; // g0 = +4
        rec[23] = 6; // g1 = +3
        rec[24] = 12; // b0 = +6
        rec[25] = 10; // b1 = +5
        // RANK[0] = [1, 1, 1, 1]; swar_bc1_code maps linear 1 -> BC1 code 2 (0b10),
        // so all 16 texels become 0b10 => 0xAAAA_AAAA.
        let mut out = [0u8; 16];
        reconstruct_bc2_block(0, &rec, &mut history, &mut out);

        assert_eq!(
            u64::from_le_bytes(out[..8].try_into().unwrap()),
            0x8888_8888_8888_8888
        );
        let c0 = u16::from_le_bytes(out[8..10].try_into().unwrap());
        let c1 = u16::from_le_bytes(out[10..12].try_into().unwrap());
        let ix = u32::from_le_bytes(out[12..16].try_into().unwrap());
        assert_eq!(c0, (2 << 11) | (4 << 5) | 6);
        assert_eq!(c1, (1 << 11) | (3 << 5) | 5);
        assert_eq!(ix, 0xAAAA_AAAA);
    }

    #[test]
    fn bc2_reconstruct_dictionary_and_history_backref() {
        let zero: Bc2State = ([0u8; 16], [0u8; 6], [0u8; 16]);
        let mut history = [zero; HISTORY];

        // Block 0: ep_ref = 1, ix_ref = 1 -> DICTIONARY[0]
        // DICTIONARY[0] = (alpha=[8;16], ep=[0,0,1,0,0,0], ix=[3;16]).
        // With s[26..30] = 3 -> RANK[3] = [0,0,0,0], so ix stays [3;16].
        // swar_bc1_code maps linear 3 -> BC1 code 1 (0b01) => 0x5555_5555.
        // Alpha: 8 ^ 8 = 0 => 0x0000_0000_0000_0000.
        let mut rec0 = [0u8; 30];
        rec0[2] = 1; // ix = interleave(1, 0) = 1; d = interleave(0, 0) = 0 => er = 1, xr = 1
        rec0[26] = 3;
        rec0[27] = 3;
        rec0[28] = 3;
        rec0[29] = 3;
        let mut out0 = [0u8; 16];
        reconstruct_bc2_block(0, &rec0, &mut history, &mut out0);
        assert_eq!(u64::from_le_bytes(out0[..8].try_into().unwrap()), 0);
        assert_eq!(u16::from_le_bytes(out0[8..10].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(out0[10..12].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(out0[12..16].try_into().unwrap()),
            0x5555_5555
        );

        // Block 1: ep_ref = 1, ix_ref = 1 -> history[0], zero residuals -> identical block.
        let mut out1 = [0u8; 16];
        reconstruct_bc2_block(1, &rec0, &mut history, &mut out1);
        assert_eq!(out1, out0);
    }

    #[test]
    fn bc2_decode_rejects_bad_dst_and_truncated_input() {
        let tables = BcPackTables::uniform_default();
        assert_eq!(
            decode(2, &[], &mut [], &tables),
            Err(BcPackError::InvalidDestination)
        );
        assert_eq!(
            decode(2, &[], &mut [0u8; 8], &tables),
            Err(BcPackError::InvalidDestination)
        );
        assert_eq!(
            decode(2, &[0u8; 15], &mut [0u8; 16], &tables),
            Err(BcPackError::TruncatedStream)
        );
    }

    /// Megabytes of blocks a second, each step alone.
    #[test]
    #[ignore = "a measurement"]
    fn cost_of_unpacking_textures() {
        use bcpack::format::Mode;
        use std::time::Instant;
        let best = |f: &mut dyn FnMut()| {
            (0..7)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min)
        };
        for (bc, mode, bytes) in [
            (1u8, Mode::Bc1, 8usize),
            (3, Mode::Bc3, 16),
            (4, Mode::Bc4, 8),
            (5, Mode::Bc5, 16),
            (7, Mode::Bc7, 16),
        ] {
            // Whole tiles of 64 KiB, as the title asks for them.
            for longest in [600, 60_000] {
                let blocks = 65536 / bytes;
                let all: Vec<_> = (0..16)
                    .map(|i| bcpack::encode::synthetic(mode, 77 + i, blocks, longest).0)
                    .collect();
                let mb = 16.0 * 65536.0 / 1e6;
                let mut room = Vec::new();
                let lanes = best(&mut || {
                    for s in &all {
                        let r = fast::lanes(s, mode.alphabet_bits(), 65536 / 8, &mut room);
                        assert!(std::hint::black_box(r).is_some());
                    }
                });
                let mut dst = vec![0u8; 65536];
                let whole = best(&mut || {
                    for s in &all {
                        decode_mdu(bc, s, &mut dst).unwrap().unwrap();
                    }
                });
                println!(
                    "BC{bc}, fragments up to {longest}: {:.0} MB/s in all; {:.0} the lanes, {:.0} the rebuild",
                    mb / whole,
                    mb / lanes,
                    mb / (whole - lanes)
                );
            }
        }
    }
}
