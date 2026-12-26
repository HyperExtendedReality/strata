//! BCPack for BC1, BC3, BC4, BC5 and BC7, written for speed.
//!
//! The format, its feeding schedule and its tables are those of `bcpack-rs`
//! (Ahmet Dedeler, MIT OR Apache-2.0, `third_party/bcpack-rs`), whose decoder
//! follows the hardware clock by clock. The tests hold this one against it.
//! What it refuses is given to that decoder again, which says why.
//!
//! What makes the difference:
//! - a model takes 448 bytes instead of 64 KiB, so that those of all sixteen
//!   lanes fit the first-level cache;
//! - a lane's step has no branch that depends on the data;
//! - a block's fields are kept packed in one or two registers and added at
//!   once, and symbols go to packed fields through tables;
//! - the constant tables are made once, not for every request.

use bcpack::format::{self, Mode};
use bcpack::{bc1, bc7, bcn, rans};
use std::sync::OnceLock;

/// The rANS states' lower bound.
const LOW: u32 = rans::L;
/// Bytes the lanes are given a clock.
const FEED: usize = rans::FEED_WINDOW;
/// Clocks without a byte taken or a symbol given after which nothing will come.
const IDLE_CLOCKS: u32 = 64;

// --- The models ---

/// Symbols of one size: `freq` slots each, from `start` on.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Bucket {
    /// 2^32 / `freq`, rounded up.
    recip: u64,
    start: u16,
    freq: u16,
    first: u16,
    _pad: u16,
}

#[repr(C, align(64))]
struct Model {
    /// The bucket the first of each 256 slots is in, or [`SCAN`].
    at: [u8; 256],
    buckets: [Bucket; 11],
    /// Where the bucket after each begins (2^16: nowhere).
    next: [u32; 11],
    exact: &'static rans::Model,
}

/// The bucket of slots to be looked up the long way: 0, which is no symbol's,
/// and 256 in which more than one bucket begins. What it gives has [`ODD`] set.
const SCAN: u8 = 10;
const ODD: u32 = 0x8000;

impl Model {
    fn new(exact: &'static rans::Model) -> Self {
        // The buckets, from what the first symbol of each means.
        let mut buckets = [Bucket::default(); 11];
        let mut next = [1u32 << 16; 11];
        let mut used = 0usize;
        let top = 1u32 << (exact.eab + 1);
        for b in 0..10usize {
            let first = if b == 0 { 0 } else { 1u32 << (b - 1) };
            if first >= top {
                break;
            }
            let (freq, start) = exact.forward(first as u16);
            buckets[b] = Bucket {
                recip: (1u64 << 32).div_ceil(u64::from(freq.max(1))),
                start: start as u16,
                freq: freq as u16,
                first: first as u16,
                _pad: 0,
            };
            if b > 0 {
                next[b - 1] = start;
            }
            used = b + 1;
        }
        buckets[usize::from(SCAN)].first = ODD as u16;
        let mut at = [0u8; 256];
        for (w, at) in at.iter_mut().enumerate() {
            let from = (w as u32) << 8;
            let begin = |n: &&u32| (from + 1..from + 256).contains(*n);
            let more = next[..used - 1].iter().filter(begin).count();
            *at = if more > 1 || w == 0 {
                SCAN
            } else {
                next[..used - 1].iter().filter(|&&n| n <= from).count() as u8
            };
        }
        Self {
            at,
            buckets,
            next,
            exact,
        }
    }

    /// The symbol `x` holds, with [`ODD`] set where [`Self::scan`] is to be
    /// asked, and the state after it.
    #[inline(always)]
    fn step(&self, x: u32) -> (u32, u32) {
        let slot = x & 0xffff;
        let b = usize::from(self.at[(slot >> 8) as usize]);
        // SAFETY: `at` is at most 10, and `next` of 9 and 10 is never reached.
        let bucket = unsafe {
            let b = b + usize::from(slot >= *self.next.get_unchecked(b));
            self.buckets.get_unchecked(b)
        };
        let d = slot.wrapping_sub(u32::from(bucket.start));
        let nth = (u64::from(d).wrapping_mul(bucket.recip) >> 32) as u32;
        (
            u32::from(bucket.first) + nth,
            (x >> 16)
                .wrapping_sub(nth)
                .wrapping_mul(u32::from(bucket.freq))
                .wrapping_add(d),
        )
    }

    #[cold]
    #[inline(never)]
    fn scan(&self, x: u32) -> (u8, u32) {
        let s = self.exact.inverse_exact(x as u16);
        (s as u8, self.exact.advance(x, s))
    }
}

/// The models of alphabets of up to eight bits.
fn models() -> &'static [Model] {
    static ALL: OnceLock<Vec<Model>> = OnceLock::new();
    ALL.get_or_init(|| {
        (0..8u8)
            .flat_map(|eab| (0..16u8).map(move |q| Model::new(rans::model(eab, q))))
            .collect()
    })
}

// --- The lanes ---

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Header,
    Length,
    LongLength,
    /// Decodes and still takes bytes.
    Run,
    /// Decodes what its state holds.
    Drain,
    Done,
}

/// What a lane has between two fragments.
#[derive(Clone, Copy)]
struct Lane {
    phase: Phase,
    flush: bool,
    long: bool,
    bits: u8,
    header: u8,
}

/// A row holds one symbol of each lane: what a block is made of lies together,
/// and the lanes' symbols of a round are written at once.
const ROW: usize = 16;

/// What every clock changes.
#[repr(C, align(32))]
struct Hot<'a> {
    /// The states; after a symbol, already the one that follows it.
    x: [u32; ROW],
    /// Bytes the fragment has left, the one held ready included.
    bytes: [u32; ROW],
    /// The bytes held ready.
    byte: [u8; ROW],
    /// The symbols of this round, and those already made for the next.
    rows: [[u8; ROW]; 2],
    model: [&'a Model; ROW],
}

/// The lanes' symbols, `each` rows of them; `None` for what is not a whole stream.
pub(super) fn lanes<'a>(
    data: &[u8],
    bits: &[u8],
    each: usize,
    room: &'a mut Vec<[u8; ROW]>,
) -> Option<&'a [[u8; ROW]]> {
    if each == 0 || data.is_empty() {
        return None;
    }
    if room.len() < each {
        room.resize(each, [0; ROW]);
    }
    let rows = &mut room[..each];
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        unsafe {
            match bits.len() {
                12 => run_lanes::<12>(data, bits, rows)?,
                16 => run_lanes::<16>(data, bits, rows)?,
                _ => return None,
            }
        }
        return Some(rows);
    }
    let _ = (bits, rows);
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
fn run_lanes<const N: usize>(data: &[u8], bits: &[u8], rows: &mut [[u8; ROW]]) -> Option<()> {
    let models = models();
    let mut lanes: [Lane; N] = std::array::from_fn(|i| Lane {
        phase: Phase::Header,
        flush: false,
        long: false,
        bits: bits[i],
        header: 0,
    });
    let mut hot = Hot {
        x: [0; ROW],
        bytes: [0; ROW],
        byte: [0; ROW],
        rows: [[0; ROW]; 2],
        model: [&models[0]; ROW],
    };
    let all = (1u32 << N) - 1;
    // One bit a lane. Not finished; decoding and taking bytes; decoding what is
    // left; wants a byte; holds a symbol not handed over; has handed one over
    // this round.
    let mut pending = all;
    let mut run = 0u32;
    let mut drain = 0u32;
    let mut wants = pending;
    let mut holds = 0u32;
    let mut given = 0u32;
    let mut row = 0usize;
    let mut pos = 0usize;
    let mut idle = 0u32;
    while pending != 0 {
        // The first eight lanes that want a byte get one, in order. One that
        // gets none, or whose last symbol has nowhere to go, stands still.
        let blocked = holds & given;
        let asks = wants & !blocked;
        let most = FEED.min(data.len() - pos) as u32;
        let mut late = asks;
        if asks.count_ones() > most {
            for _ in 0..most {
                late &= late - 1;
            }
        } else {
            late = 0;
        }
        let served = asks ^ late;
        let still = blocked | late;
        let handed = holds & !still;
        given |= handed;
        wants &= still;
        holds &= still;
        let moves = pending & !still;
        idle = if served | handed == 0 { idle + 1 } else { 0 };
        if idle > IDLE_CLOCKS {
            return None;
        }
        // A lane makes the symbol of this round, or of the next where it has
        // given this one's; none past the last.
        let may = match rows.len() - row {
            0 => 0,
            1 => !given,
            _ => all,
        };
        let turn = Turn {
            served,
            go: moves & (run | drain),
            run,
            may,
            given,
        };
        let did = clock::<N>(&mut hot, &data[pos..], turn);
        pos += served.count_ones() as usize;
        holds |= did.holds;
        wants |= did.takes & !did.ended;
        let mut ended = did.ended;
        // The lanes between two fragments.
        let mut left = moves & !(run | drain);
        while left != 0 {
            let i = left.trailing_zeros() as usize;
            let bit = 1u32 << i;
            left ^= bit;
            let lane = &mut lanes[i];
            let byte = hot.byte[i];
            match lane.phase {
                Phase::Header => {
                    lane.header = byte;
                    lane.long = byte & 0x20 != 0;
                    lane.flush = byte & 0x10 != 0;
                    if byte >> 6 > lane.bits {
                        return None;
                    }
                    lane.phase = Phase::Length;
                    wants |= bit;
                }
                Phase::Length => {
                    let eab = lane.bits - (lane.header >> 6);
                    hot.model[i] =
                        models.get(usize::from(eab) * 16 + usize::from(lane.header & 15))?;
                    hot.bytes[i] = u32::from(byte);
                    if lane.long {
                        lane.phase = Phase::LongLength;
                    } else {
                        hot.bytes[i] += 1;
                        lane.phase = Phase::Run;
                        run |= bit;
                    }
                    wants |= bit;
                }
                Phase::LongLength => {
                    hot.bytes[i] = (hot.bytes[i] | u32::from(byte) << 8) + 257;
                    lane.phase = Phase::Run;
                    run |= bit;
                    wants |= bit;
                }
                Phase::Done => pending &= !bit,
                Phase::Run | Phase::Drain => unreachable!(),
            }
        }
        // The fragments that ended.
        while ended != 0 {
            let i = ended.trailing_zeros() as usize;
            let bit = 1u32 << i;
            ended ^= bit;
            let lane = &mut lanes[i];
            let was_running = run & bit != 0;
            run &= !bit;
            drain &= !bit;
            // The symbols it has made.
            let made = row + usize::from(given & bit != 0) + usize::from(holds & bit != 0);
            if made >= rows.len() {
                if !rans::is_legal_end_state(hot.x[i]) {
                    return None;
                }
                lane.phase = Phase::Done;
                if holds & bit == 0 {
                    pending &= !bit;
                }
            } else if was_running && (hot.x[i] != LOW || holds & bit != 0) {
                lane.phase = Phase::Drain;
                drain |= bit;
            } else {
                lane.phase = Phase::Header;
                wants |= bit;
                if lane.flush {
                    hot.x[i] = 0;
                }
            }
        }
        if given & pending == pending {
            if given != 0
                && let Some(to) = rows.get_mut(row)
            {
                *to = hot.rows[0];
                hot.rows[0] = hot.rows[1];
                row += 1;
            }
            given = 0;
        }
    }
    // What follows the last byte taken is padding.
    (row == rows.len() && data[pos..].iter().all(|&b| b == 0)).then_some(())
}

/// What the lanes do in a clock, one bit each: are given a byte, go on, take
/// bytes, may make a symbol, and make that of the next round.
struct Turn {
    served: u32,
    go: u32,
    run: u32,
    may: u32,
    given: u32,
}

/// What a clock did, one bit a lane: has a symbol, took its byte, and has come
/// to its fragment's end.
struct Clock {
    holds: u32,
    takes: u32,
    ended: u32,
}

/// For eight lanes' bits, which byte each of those set gets; the others 0x80.
static NTH: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut m = 0;
    while m < 256 {
        let (mut i, mut n) = (0, 0);
        while i < 8 {
            t[m] |= if m >> i & 1 != 0 {
                n += 1;
                n - 1
            } else {
                0x80
            } << (8 * i);
            i += 1;
        }
        m += 1;
    }
    t
};

/// Gives the lanes their next bytes from `data`, and takes those that go one
/// clock further.
///
/// Every lane is computed, whether it goes or not, and nothing is asked with
/// an `if`: what a lane does next is as good as random, and a wrong guess
/// costs more than its step.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
fn clock<const N: usize>(hot: &mut Hot<'_>, data: &[u8], turn: Turn) -> Clock {
    use std::arch::x86_64::*;
    // Eight at most, 0 past the end.
    let next = match data.first_chunk::<8>() {
        Some(b) => u64::from_le_bytes(*b),
        None => data.iter().rev().fold(0, |w, &b| w << 8 | u64::from(b)),
    };
    let low = turn.served & 0xff;
    let which = _mm_set_epi64x(
        (NTH[(turn.served >> 8 & 0xff) as usize]
            + u64::from(low.count_ones()) * 0x0101_0101_0101_0101) as i64,
        NTH[low as usize] as i64,
    );
    let fed = _mm_shuffle_epi8(_mm_cvtsi64_si128(next as i64), which);
    // SAFETY: arrays of sixteen bytes and of sixteen words, 32-byte aligned
    // for the latter as the first fields of an aligned struct.
    let (byte, x, bytes) = unsafe {
        (
            _mm_loadu_si128(hot.byte.as_ptr().cast()),
            [
                _mm256_load_si256(hot.x.as_ptr().cast()),
                _mm256_load_si256(hot.x.as_ptr().add(8).cast()),
            ],
            [
                _mm256_load_si256(hot.bytes.as_ptr().cast()),
                _mm256_load_si256(hot.bytes.as_ptr().add(8).cast()),
            ],
        )
    };
    let byte = _mm_blendv_epi8(fed, byte, which);
    let bit = [
        _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
        _mm256_setr_epi32(
            1 << 8,
            1 << 9,
            1 << 10,
            1 << 11,
            1 << 12,
            1 << 13,
            1 << 14,
            1 << 15,
        ),
    ];
    let of = |m: u32, h: usize| {
        _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_set1_epi32(m as i32), bit[h]),
            bit[h],
        )
    };
    let bits = |v: __m256i| _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u32;
    let wide = [
        _mm256_cvtepu8_epi32(byte),
        _mm256_cvtepu8_epi32(_mm_unpackhi_epi64(byte, byte)),
    ];
    let zero = _mm256_setzero_si256();
    let above = _mm256_set1_epi32(LOW as i32 + 1);
    let mut did = Clock {
        holds: 0,
        takes: 0,
        ended: 0,
    };
    let mut states = [zero; 2];
    let mut has = [zero; 2];
    for h in 0..2 {
        let takes = _mm256_and_si256(
            _mm256_cmpeq_epi32(_mm256_srli_epi32::<24>(x[h]), zero),
            of(turn.go & turn.run, h),
        );
        let now = _mm256_blendv_epi8(
            x[h],
            _mm256_or_si256(_mm256_slli_epi32::<8>(x[h]), wide[h]),
            takes,
        );
        let left = _mm256_add_epi32(bytes[h], takes);
        let high = _mm256_cmpeq_epi32(_mm256_max_epu32(now, above), now);
        has[h] = _mm256_and_si256(high, of(turn.go & turn.may, h));
        states[h] = now;
        // A fragment ends with its last byte, or, draining, at the bound.
        let last = bits(_mm256_cmpeq_epi32(left, zero)) << (8 * h);
        let at_bound = !(bits(high) << (8 * h));
        did.ended |= turn.go & (0xff << (8 * h)) & (last & turn.run | at_bound & !turn.run);
        did.takes |= bits(takes) << (8 * h);
        did.holds |= bits(has[h]) << (8 * h);
        // SAFETY: as above.
        unsafe { _mm256_store_si256(hot.bytes.as_mut_ptr().add(8 * h).cast(), left) };
    }
    #[repr(C, align(32))]
    struct Words([u32; ROW]);
    let mut from = Words([0; ROW]);
    // SAFETY: sixteen aligned words.
    unsafe {
        _mm256_store_si256(from.0.as_mut_ptr().cast(), states[0]);
        _mm256_store_si256(from.0.as_mut_ptr().add(8).cast(), states[1]);
    }
    let mut after = Words([0; ROW]);
    let mut symbols = [0u8; ROW];
    let mut odd = 0u32;
    for i in 0..N {
        let (s, x) = hot.model[i].step(from.0[i]);
        after.0[i] = x;
        symbols[i] = s as u8;
        odd |= (s >> 15) << i;
    }
    odd &= did.holds;
    while odd != 0 {
        let i = odd.trailing_zeros() as usize & 15;
        odd &= odd - 1;
        (symbols[i], after.0[i]) = hot.model[i].scan(from.0[i]);
    }
    // SAFETY: as above; the rows are sixteen bytes each.
    unsafe {
        for h in 0..2 {
            let after = _mm256_load_si256(after.0.as_ptr().add(8 * h).cast());
            _mm256_store_si256(
                hot.x.as_mut_ptr().add(8 * h).cast(),
                _mm256_blendv_epi8(states[h], after, has[h]),
            );
        }
        _mm_storeu_si128(hot.byte.as_mut_ptr().cast(), byte);
        let given = [of(turn.given, 0), of(turn.given, 1)];
        let narrow = |v: [__m256i; 2]| {
            let half = |v: __m256i| {
                _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
            };
            _mm_packs_epi16(half(v[0]), half(v[1]))
        };
        let (has, given) = (narrow(has), narrow(given));
        let symbols = _mm_loadu_si128(symbols.as_ptr().cast());
        for (row, take) in hot
            .rows
            .iter_mut()
            .zip([_mm_andnot_si128(given, has), _mm_and_si128(given, has)])
        {
            let to = row.as_mut_ptr().cast();
            _mm_storeu_si128(to, _mm_blendv_epi8(_mm_loadu_si128(to), symbols, take));
        }
    }
    did
}

// --- Packed fields ---

/// Each byte of the sum on its own.
#[inline(always)]
fn add_bytes(a: u64, b: u64) -> u64 {
    const TOP: u64 = 0x8080_8080_8080_8080;
    ((a & !TOP) + (b & !TOP)) ^ ((a ^ b) & TOP)
}

/// Each four bits of the sum on their own.
#[inline(always)]
fn add_nibbles(a: u64, b: u64) -> u64 {
    const TOP: u64 = 0x8888_8888_8888_8888;
    ((a & !TOP) + (b & !TOP)) ^ ((a ^ b) & TOP)
}

/// Each two bits of the sum on their own.
#[inline(always)]
fn add_pairs(a: u32, b: u32) -> u32 {
    const TOP: u32 = 0xaaaa_aaaa;
    ((a & !TOP) + (b & !TOP)) ^ ((a ^ b) & TOP)
}

/// Positions along a colour line to BC1's codes: 0, 1, 2, 3 to 0, 2, 3, 1.
#[inline(always)]
fn line_to_codes(l: u32) -> u32 {
    let (high, low) = (l >> 1 & 0x5555_5555, l & 0x5555_5555);
    (high ^ low) << 1 | high
}

/// Two bytes: the residual a symbol stands for, whole.
#[inline(always)]
fn zigzag(v: u8) -> u8 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

/// A block's two references, from lane 0's and lane 1's value.
#[inline(always)]
fn references(d: u8, x: u8) -> (usize, usize) {
    (usize::from(x.wrapping_add(zigzag(d))), usize::from(x))
}

/// Two four-bit symbols, bit by bit.
#[inline(always)]
fn interleave(even: u8, odd: u8) -> u8 {
    super::interleave_nibbles(even, odd)
}

/// What a reference names: nothing (0), a block of the last 255, or an entry
/// of the dictionary, which stands before the first block.
#[inline(always)]
fn pick<T: Copy + Default>(i: usize, r: usize, past: &[T; 256], dictionary: &[T; 256]) -> T {
    if r == 0 {
        T::default()
    } else if r <= i {
        past[(i - r) & 255]
    } else {
        dictionary[(r - i - 1) & 255]
    }
}

// --- BC1, BC3, BC4 and BC5 ---

/// The endpoints as bytes; the 3-bit positions four bits each, and the 2-bit ones.
#[derive(Clone, Copy, Default)]
struct Plain {
    ep: u64,
    ix: [u64; 2],
    line: u32,
}

struct PlainTables {
    /// The bits of each endpoint field.
    fields: u64,
    /// A symbol of a 3-bit lane: two positions, four bits each.
    pairs: [u8; 64],
    /// A symbol of a 2-bit lane, for each quarter of the block.
    quads: [[u32; 256]; 4],
    dictionary: [Plain; 256],
}

/// Two 3-bit positions along an alpha line, four bits each, to their codes.
fn alpha_codes() -> &'static [u8; 256] {
    static T: OnceLock<[u8; 256]> = OnceLock::new();
    T.get_or_init(|| {
        std::array::from_fn(|b| bcn::ALPHA_CODE[b & 7] | bcn::ALPHA_CODE[b >> 4 & 7] << 3)
    })
}

/// The word of quarter `q`'s four 2-bit positions.
fn quarter(q: usize, four: &[u8; 4]) -> u32 {
    let (left, top) = ((q & 1) * 2, (q >> 1) * 2);
    (0..4).fold(0, |w, k| {
        w | u32::from(four[k] & 3) << (2 * (4 * (top + (k >> 1)) + left + (k & 1)))
    })
}

fn nibbles(values: &[u8]) -> u64 {
    values
        .iter()
        .take(16)
        .enumerate()
        .fold(0, |w, (p, &v)| w | u64::from(v & 15) << (4 * p))
}

fn plain_tables(mode: Mode) -> &'static PlainTables {
    static ALL: [OnceLock<Box<PlainTables>>; 4] = [const { OnceLock::new() }; 4];
    let slot = match mode {
        Mode::Bc1 => 0,
        Mode::Bc3 => 1,
        Mode::Bc4 => 2,
        _ => 3,
    };
    ALL[slot].get_or_init(|| {
        let mut t = Box::new(PlainTables {
            fields: 0,
            pairs: [0; 64],
            quads: [[0; 256]; 4],
            dictionary: [Plain::default(); 256],
        });
        if mode == Mode::Bc1 {
            t.fields = u64::from_le_bytes(std::array::from_fn(|k| {
                bc1::ENDPOINT_WIDTHS
                    .get(k)
                    .map_or(0, |&w| ((1u16 << w) - 1) as u8)
            }));
            let window = bc1::Window::default_table();
            let quads = bc1::QuadTable::default_table();
            for (s, codes) in quads.codes.iter().enumerate() {
                let line = codes.map(|c| bcn::COLOUR_POSITION[usize::from(c & 3)]);
                for q in 0..4 {
                    t.quads[q][s] = quarter(q, &line);
                }
            }
            for k in 0..255 {
                let slot = &window.slots[255 - k];
                t.dictionary[k].ep =
                    u64::from_le_bytes(std::array::from_fn(|k| slot.get(k).copied().unwrap_or(0)));
            }
            return t;
        }
        let from = bcn::Tables::default_for(mode).expect("a mode with tables");
        t.fields = u64::from_le_bytes(from.layout.ep_bits.map(|b| ((1u16 << b) - 1) as u8));
        for (s, p) in from.pairs.pairs.iter().enumerate() {
            t.pairs[s] = p[0] | p[1] << 4;
        }
        for q in 0..4 {
            for (s, four) in from.quads.quads.iter().enumerate() {
                t.quads[q][s] = quarter(q, four);
            }
        }
        for (to, (st, _)) in t.dictionary.iter_mut().zip(&from.dictionary) {
            to.ep = u64::from_le_bytes(st.ep);
            to.ix[0] = nibbles(&st.ix[..16]);
            if mode == Mode::Bc5 {
                to.ix[1] = nibbles(&st.ix[16..]);
            } else if mode == Mode::Bc3 {
                to.line = (0..16).fold(0, |w, p| w | u32::from(st.ix[16 + p] & 3) << (2 * p));
            }
        }
        t
    })
}

/// A half block of two endpoints and sixteen 3-bit codes.
#[inline(always)]
fn alpha_block(e: u64, ix: u64, codes: &[u8; 256]) -> u64 {
    let mut v = 0u64;
    for (k, b) in ix.to_le_bytes().into_iter().enumerate() {
        v |= u64::from(codes[usize::from(b)]) << (6 * k);
    }
    ((e & 0xffff) ^ 0x8080) | v << 16
}

/// A half block of two colours and sixteen 2-bit codes; the endpoints as bytes
/// R0 G0 B0 R1 G1 B1.
#[inline(always)]
fn colour_block(e: u64, line: u32) -> u64 {
    let c = (e & 31) << 11
        | (e >> 8 & 63) << 5
        | (e >> 16 & 31)
        | (e >> 24 & 31) << 27
        | (e >> 32 & 63) << 21
        | (e >> 40 & 31) << 16;
    c | u64::from(line_to_codes(line)) << 32
}

const THREE_BITS: u64 = 0x7777_7777_7777_7777;

fn plain(mode: Mode, s: &[[u8; ROW]], dst: &mut [u8]) {
    let t = plain_tables(mode);
    let codes = alpha_codes();
    let mut past = [Plain::default(); 256];
    let pair = |v: u8| u64::from(t.pairs[usize::from(v & 63)]);
    match mode {
        Mode::Bc1 => {
            let blocks = dst.as_chunks_mut::<8>().0.iter_mut();
            for (i, (out, l)) in blocks.zip(s).enumerate() {
                let (e, x) = references(l[0], l[1]);
                let r = u64::from_le_bytes(std::array::from_fn(|k| {
                    if k < 6 { zigzag(l[2 + k]) } else { 0 }
                }));
                let mut now = Plain {
                    ep: add_bytes(pick(i, e, &past, &t.dictionary).ep, r) & t.fields,
                    ..Plain::default()
                };
                let residual = (0..4).fold(0, |w, q| w | t.quads[q][usize::from(l[8 + q])]);
                // (The dictionary has no positions here.)
                now.line = add_pairs(pick(i, x, &past, &t.dictionary).line, residual);
                past[i & 255] = now;
                *out = colour_block(now.ep, now.line).to_le_bytes();
            }
        }
        Mode::Bc4 => {
            let blocks = dst.as_chunks_mut::<8>().0.iter_mut();
            for (i, (out, l)) in blocks.zip(s).enumerate() {
                let (e, x) = references(l[0], l[1]);
                let r = u64::from(zigzag(l[2])) | u64::from(zigzag(l[3])) << 8;
                let ix = (0..8).fold(0, |w, k| w | pair(l[4 + k]) << (8 * k));
                let now = Plain {
                    ep: add_bytes(pick(i, e, &past, &t.dictionary).ep, r) & t.fields,
                    ix: [
                        (pick(i, x, &past, &t.dictionary).ix[0] + ix) & THREE_BITS,
                        0,
                    ],
                    line: 0,
                };
                past[i & 255] = now;
                *out = alpha_block(now.ep, now.ix[0], codes).to_le_bytes();
            }
        }
        _ => {
            let blocks = dst.as_chunks_mut::<16>().0.iter_mut();
            for (i, (out, l)) in blocks.zip(s.as_chunks::<2>().0).enumerate() {
                let at = |lane: usize| [l[0][lane], l[1][lane]];
                let [d, x] = [at(0), at(1)].map(|[a, b]| interleave(a, b));
                let (e, x) = references(d, x);
                let half = |from: usize| {
                    (0..4).fold(0, |w, k| {
                        let [a, b] = at(from + k);
                        w | (pair(a) | pair(b) << 8) << (16 * k)
                    })
                };
                let two = |lane: usize| at(lane).map(|v| u64::from(zigzag(v)));
                let ends = pick(i, e, &past, &t.dictionary).ep;
                let base = pick(i, x, &past, &t.dictionary);
                let ([a0, a1], mut now) = (two(2), Plain::default());
                let halves = if mode == Mode::Bc5 {
                    let [b0, b1] = two(3);
                    now.ep = add_bytes(ends, a0 | a1 << 8 | b0 << 16 | b1 << 24) & t.fields;
                    now.ix = [
                        (base.ix[0] + half(4)) & THREE_BITS,
                        (base.ix[1] + half(8)) & THREE_BITS,
                    ];
                    [
                        alpha_block(now.ep, now.ix[0], codes),
                        alpha_block(now.ep >> 16, now.ix[1], codes),
                    ]
                } else {
                    let r = (0..3).fold(a0 | a1 << 8, |w, c| {
                        let [a, b] = two(7 + c);
                        w | a << (16 + 8 * c) | b << (40 + 8 * c)
                    });
                    now.ep = add_bytes(ends, r) & t.fields;
                    now.ix[0] = (base.ix[0] + half(3)) & THREE_BITS;
                    let ([tl, tr], [bl, br]) = (at(10), at(11));
                    now.line = add_pairs(
                        base.line,
                        t.quads[0][usize::from(tl)]
                            | t.quads[1][usize::from(tr)]
                            | t.quads[2][usize::from(bl)]
                            | t.quads[3][usize::from(br)],
                    );
                    [
                        alpha_block(now.ep, now.ix[0], codes),
                        colour_block(now.ep >> 16, now.line),
                    ]
                };
                past[i & 255] = now;
                *out.first_chunk_mut::<8>().expect("16 bytes") = halves[0].to_le_bytes();
                *out.last_chunk_mut::<8>().expect("16 bytes") = halves[1].to_le_bytes();
            }
        }
    }
}

// --- BC7 ---

/// A block's state: a subset's endpoints R0 R1 G0 G1 B0 B1 A0 A1 as bytes, and
/// its two index sets, four bits each, all from the top bit down.
#[derive(Clone, Copy, Default)]
struct Seven {
    rows: [u64; 3],
    ix: [u64; 2],
    subsets: usize,
}

/// What a control code selects, worked out.
#[derive(Clone, Copy, Default)]
struct Control {
    subsets: u8,
    /// The state's bits that are the block's, in a row and in each index set.
    row: u64,
    ix: [u64; 2],
    /// Bits of each channel, and of each index set.
    precision: [u8; 4],
    index_bits: [u8; 2],
    /// The lanes of each row's channels (16: none).
    lanes: [[u8; 4]; 3],
    /// What stands before the endpoints, and in how many bits.
    head: u32,
    head_bits: u8,
    order: [u8; 4],
    pbits: bool,
    shared: bool,
    anchors: u16,
    second_first: bool,
}

struct SevenTables {
    control: Vec<Option<Control>>,
    dictionary: [Seven; 256],
    /// A symbol's residual in the top `bits` of a byte.
    ends: [[u8; 256]; 9],
    /// An index symbol's two residuals in the top bits of four each, for the
    /// first three rows and the last.
    pairs: [[[u8; 256]; 2]; 5],
}

fn seven_tables() -> &'static SevenTables {
    static T: OnceLock<Box<SevenTables>> = OnceLock::new();
    T.get_or_init(|| {
        let from = bc7::Tables::default_table();
        let mut dictionary = [Seven::default(); 256];
        for (to, (st, _)) in dictionary.iter_mut().zip(&from.dictionary) {
            *to = Seven {
                rows: st.ep.map(u64::from_le_bytes),
                ix: [nibbles(&st.ix[0]), nibbles(&st.ix[1])],
                subsets: usize::from(st.subsets),
            };
        }
        let mut ends = [[0u8; 256]; 9];
        for (bits, t) in ends.iter_mut().enumerate().skip(1) {
            for (s, v) in t.iter_mut().enumerate() {
                *v = format::residual(s as u16, bits as u32) << (8 - bits);
            }
        }
        let mut pairs = [[[0u8; 256]; 2]; 5];
        for (bits, t) in pairs.iter_mut().enumerate().skip(1) {
            for (last, t) in t.iter_mut().enumerate() {
                for (s, v) in t.iter_mut().enumerate() {
                    let (l, r) = bc7::index_pair(s as u16, 3 * last);
                    let put = |c: u16| format::residual(c, bits as u32) << (4 - bits);
                    *v = put(l) | put(r) << 4;
                }
            }
        }
        let control = from.control.iter().map(|c| c.map(control)).collect();
        Box::new(SevenTables {
            control,
            dictionary,
            ends,
            pairs,
        })
    })
}

fn control(c: bc7::Control) -> Control {
    let mode = u32::from(c.mode);
    let precision = c.precision();
    let index_bits = c.index_bits();
    let subsets = c.subsets();
    let mut row = [0u8; 8];
    for (k, b) in row.iter_mut().enumerate() {
        *b = (0xff00u16 >> precision[k / 2]) as u8;
    }
    let mut lanes = [[16u8; 4]; 3];
    for (row, lanes) in lanes.iter_mut().enumerate().take(subsets) {
        for (ch, lane) in lanes.iter_mut().enumerate() {
            if precision[ch] != 0
                && let Some(l) = bc7::endpoint_lane(subsets, row, ch)
            {
                *lane = l as u8;
            }
        }
    }
    let (mut head, mut at) = (1u32 << mode, mode + 1);
    let mut put = |v: u8, bits: u32| {
        head |= u32::from(v) << at;
        at += bits;
    };
    put(c.partition, u32::from(bc7::PARTITION_BITS[c.mode as usize]));
    if mode == 4 || mode == 5 {
        put(c.rotation, 2);
    }
    if mode == 4 {
        put(c.index_selection, 1);
    }
    let mut order = [0u8, 1, 2, 3];
    if c.rotation != 0 {
        order.swap(3, usize::from(c.rotation) - 1);
    }
    Control {
        subsets: subsets as u8,
        row: u64::from_le_bytes(row),
        ix: index_bits.map(|b| 0x1111_1111_1111_1111 * u64::from((0xf0u8 >> b) & 15)),
        precision,
        index_bits,
        lanes,
        head,
        head_bits: at as u8,
        order,
        pbits: c.has_pbits(),
        shared: mode == 1,
        anchors: c.anchors(),
        second_first: mode == 4,
    }
}

/// Sixteen indices, in the top `bits` of four each, next to each other without
/// the top bit of the pixels of `anchors`; and in how many bits.
#[inline(always)]
fn index_set(ix: u64, bits: u8, anchors: u16) -> (u64, u32) {
    let b = u32::from(bits);
    let mut v = ix >> (4 - b);
    // Two to a byte, four to two bytes, and so on.
    if b < 4 {
        // Two to a byte, four to two bytes, and so on.
        let halves = |v: u64, low: u64, by: u32| v & low | (v & !low) >> by;
        v = halves(v, 0x0f0f_0f0f_0f0f_0f0f, 4 - b);
        v = halves(v, 0x00ff_00ff_00ff_00ff, 8 - 2 * b);
        v = halves(v, 0x0000_ffff_0000_ffff, 16 - 4 * b);
        v = halves(v, 0x0000_0000_ffff_ffff, 32 - 8 * b);
    }
    let mut left = anchors;
    let mut count = 16 * b;
    while left != 0 {
        let p = 15 - left.leading_zeros();
        left ^= 1 << p;
        let at = p * b + b - 1;
        let below = v & ((1u64 << at) - 1);
        v = (v >> at >> 1) << at | below;
        count -= 1;
    }
    (v, count)
}

/// `false` for a control code the format does not use.
fn seven(s: &[[u8; ROW]], dst: &mut [u8]) -> bool {
    let t = seven_tables();
    let mut past = [Seven::default(); 256];
    let blocks = dst.as_chunks_mut::<16>().0.iter_mut();
    for (i, (out, l)) in blocks.zip(s.as_chunks::<2>().0).enumerate() {
        let at = |lane: usize| [l[0][lane & 15], l[1][lane & 15]];
        let [d, x] = [at(0), at(1)].map(|[a, b]| interleave(a, b));
        let (e, x) = references(d, x);
        let [low, high] = at(15);
        let code = usize::from(high & 15) << 5 | usize::from(low & 31);
        let Some(c) = &t.control[code] else {
            return false;
        };
        let ends = pick(i, e, &past, &t.dictionary);
        let base = pick(i, x, &past, &t.dictionary);
        let subsets = usize::from(c.subsets);
        let common = subsets.min(ends.subsets);
        let mut now = Seven {
            subsets,
            ..Seven::default()
        };
        for row in 0..subsets {
            let from = ends.rows[if row < common { row } else { 0 }];
            let mut r = 0u64;
            for ch in 0..4 {
                let lane = usize::from(c.lanes[row][ch]);
                if lane < 16 {
                    let ends = &t.ends[usize::from(c.precision[ch] & 15).min(8)];
                    let [a, b] = at(lane).map(|v| u64::from(ends[usize::from(v)]));
                    r |= (a | b << 8) << (16 * ch);
                }
            }
            now.rows[row] = add_bytes(from & c.row, r);
        }
        for set in 0..2 {
            let bits = c.index_bits[set];
            if bits == 0 {
                continue;
            }
            let pairs = &t.pairs[usize::from(bits).min(4)];
            let r = bc7::INDEX_LANES[set]
                .iter()
                .enumerate()
                .fold(0, |w, (row, &lane)| {
                    let two = at(lane).map(|v| u64::from(pairs[row / 3][usize::from(v)]));
                    w | (two[0] | two[1] << 8) << (16 * row)
                });
            now.ix[set] = add_nibbles(base.ix[set] & c.ix[set], r);
        }
        past[i & 255] = now;
        *out = pack_seven(c, &now).to_le_bytes();
    }
    true
}

fn pack_seven(c: &Control, st: &Seven) -> u128 {
    let subsets = usize::from(c.subsets);
    let (mut v, mut at) = (u128::from(c.head), u32::from(c.head_bits));
    for ch in c.order {
        let p = u32::from(c.precision[usize::from(ch)]);
        if p == 0 {
            continue;
        }
        // Red's lowest bit is the p-bit, which comes after the colours.
        let bits = p - u32::from(ch == 0 && c.pbits);
        for row in &st.rows[..subsets] {
            let two = (row >> (16 * u32::from(ch))) as u32;
            let (a, b) = ((two & 0xff) >> (8 - bits), (two >> 8 & 0xff) >> (8 - bits));
            v |= u128::from(a | b << bits) << at;
            at += 2 * bits;
        }
    }
    if c.pbits {
        let low = 8 - u32::from(c.precision[0]);
        for row in &st.rows[..subsets] {
            v |= u128::from(row >> low & 1) << at;
            at += 1;
            if !c.shared {
                v |= u128::from(row >> (8 + low) & 1) << at;
                at += 1;
            }
        }
    }
    let order = if c.second_first { [1, 0] } else { [0, 1] };
    for set in order {
        if c.index_bits[set] != 0 {
            let (ix, bits) = index_set(st.ix[set], c.index_bits[set], c.anchors);
            v |= u128::from(ix) << at;
            at += bits;
        }
    }
    v
}

/// Decodes a chunk of whole blocks. `false`, with `dst` in no particular
/// state, for one it cannot make sense of.
pub(super) fn decode(mode: Mode, src: &[u8], dst: &mut [u8]) -> bool {
    thread_local! {
        static ROOM: std::cell::RefCell<Vec<[u8; ROW]>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    ROOM.with_borrow_mut(|room| {
        let Some(s) = lanes(src, mode.alphabet_bits(), dst.len() / 8, room) else {
            return false;
        };
        if mode == Mode::Bc7 {
            seven(s, dst)
        } else {
            plain(mode, s, dst);
            true
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODES: [Mode; 5] = [Mode::Bc1, Mode::Bc3, Mode::Bc4, Mode::Bc5, Mode::Bc7];

    fn reference(mode: Mode, src: &[u8], blocks: usize) -> Option<Vec<u8>> {
        static BC1: OnceLock<(bc1::Window, bc1::QuadTable)> = OnceLock::new();
        let (window, quads) = BC1.get_or_init(|| {
            (
                bc1::Window::default_table(),
                bc1::QuadTable::default_table(),
            )
        });
        bcpack::decode_chunk(mode, src, blocks, window, quads)
            .ok()
            .map(|c| c.blocks)
    }

    fn full(model: &Model, x: u32) -> (u8, u32) {
        let (s, after) = model.step(x);
        if s & ODD != 0 {
            model.scan(x)
        } else {
            (s as u8, after)
        }
    }

    #[test]
    fn every_model_gives_every_slot_its_symbol() {
        for (m, model) in models().iter().enumerate() {
            let exact = rans::model((m / 16) as u8, (m % 16) as u8);
            for slot in 0..=0xffffu32 {
                let x = 0x0123_0000 | slot;
                let s = exact.inverse_exact(slot as u16);
                assert_eq!(
                    full(model, x),
                    (s as u8, exact.advance(x, s)),
                    "model {m} slot {slot}"
                );
            }
        }
    }

    /// Streams of every mode, with fragments short and long and few and many
    /// blocks, come out as the reference decodes them.
    #[test]
    fn chunks_decode_as_the_reference_does() {
        for mode in MODES {
            for (seed, blocks, most) in [
                (1, 1, 1),
                (2, 2, 3),
                (3, 37, 1),
                (4, 255, 5),
                (5, 256, 40),
                (6, 700, 300),
                (7, 4096, 900),
                (8, 3000, 60_000),
                (9, 1024, 17),
                (10, 513, 2),
            ] {
                let (src, _) = bcpack::encode::synthetic(mode, seed, blocks, most);
                let want = reference(mode, &src, blocks).expect("a whole stream");
                let mut got = vec![0xa5; want.len()];
                assert!(decode(mode, &src, &mut got), "{mode:?} {seed}");
                assert!(got == want, "{mode:?} {seed}: other blocks");
            }
        }
    }

    /// Cut and damaged streams: never taken where the reference refuses, and
    /// the same blocks where it does not.
    #[test]
    fn damaged_chunks_are_judged_as_the_reference_judges_them() {
        let mut rng = bcpack::encode::Rng(99);
        for mode in MODES {
            for round in 0..150u64 {
                let blocks = 1 + rng.below(90) as usize;
                let (mut src, _) = bcpack::encode::synthetic(mode, 1000 + round, blocks, 50);
                match round % 3 {
                    0 => src.truncate(rng.below(src.len() as u64) as usize),
                    1 => {
                        let at = rng.below(src.len() as u64) as usize;
                        src[at] ^= 1 << rng.below(8);
                    }
                    _ => src.extend([0, 0, (round % 2) as u8]),
                }
                let want = reference(mode, &src, blocks);
                let mut got = vec![0; blocks * mode.block_bytes()];
                let taken = decode(mode, &src, &mut got);
                assert_eq!(taken, want.is_some(), "{mode:?} round {round}");
                if let Some(want) = want {
                    assert!(got == want, "{mode:?} round {round}: other blocks");
                }
            }
        }
    }
}
