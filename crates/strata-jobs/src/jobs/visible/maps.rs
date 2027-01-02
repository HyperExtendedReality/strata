use super::{each, read};
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub(super) const DRAW: usize = 0x528_34d0;
const TARGET: usize = 8;
const TILE: usize = 0x22;

const WIDE: usize = 64;
const TALL: usize = 36;
const TILES: usize = 4;
const TILE_WIDE: usize = WIDE / TILES;
const TILE_TALL: usize = 12;
const WHOLE: u32 = 0xfff;
const KEPT: usize = 8;
const BLOCKS: usize = 8;
const WINDOW: usize = 8;
const BLOCK_TALL: usize = 4;
const MARGIN: f32 = 0.75;
const BELOW: f32 = 1.0;

pub(super) type Draw = unsafe extern "win64" fn(usize, usize, usize);

#[repr(C, align(64))]
struct Depths {
    cells: [[f32; WIDE]; TALL],
    blocks: [[f32; BLOCKS]; TALL / BLOCK_TALL],
}

struct Kept {
    tiles: AtomicU32,
    turn: AtomicU32,
    depths: UnsafeCell<Depths>,
}

unsafe impl Sync for Kept {}

#[repr(C, align(64))]
struct MapKeys([AtomicUsize; KEPT]);

static MAP_KEYS: MapKeys = MapKeys([const { AtomicUsize::new(0) }; KEPT]);

static MAPS: [Kept; KEPT] = [const {
    Kept {
        tiles: AtomicU32::new(0),
        turn: AtomicU32::new(0),
        depths: UnsafeCell::new(Depths {
            cells: [[0.0; WIDE]; TALL],
            blocks: [[0.0; BLOCKS]; TALL / BLOCK_TALL],
        }),
    }
}; KEPT];
static TURN: Mutex<u32> = Mutex::new(0);

#[derive(Clone, Copy)]
pub(super) struct Map(&'static Depths);

pub(super) struct Window {
    x: i32,
    y: i32,
    gaps: u64,
}

pub(super) enum Look {
    Closed,
    Window(Window),
    Wide(Map),
}

struct Room {
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
}

fn begin(target: usize, tile: u32) -> &'static Kept {
    let mut turn = TURN.lock().unwrap();
    let held = MAP_KEYS
        .0
        .iter()
        .position(|key| key.load(Ordering::Relaxed) == target);
    let slot = held.unwrap_or_else(|| {
        MAPS.iter()
            .enumerate()
            .min_by_key(|(_, kept)| kept.turn.load(Ordering::Relaxed))
            .unwrap()
            .0
    });
    let kept = &MAPS[slot];
    if held.is_none() || kept.tiles.load(Ordering::Relaxed) & 1 << tile != 0 {
        *turn += 1;
        kept.tiles.store(0, Ordering::Release);
        MAP_KEYS.0[slot].store(target, Ordering::Release);
        kept.turn.store(*turn, Ordering::Relaxed);
    }
    kept
}

pub(super) unsafe fn drawn(to: usize) {
    unsafe {
        let tile = u32::from(read::<u16>(to + TILE));
        let part = read::<usize>(to + TARGET);
        if part == 0 || tile > 31 || 1 << tile & WHOLE == 0 {
            return;
        }
        let (across, down) = (tile as usize % TILES, tile as usize / TILES);
        let left = across * TILE_WIDE;
        let top = down * TILE_TALL;
        let kept = begin(part - (top * WIDE + left) * size_of::<__m128>(), tile);
        resume(kept.depths.get(), part as *const f32, left, top);
        kept.tiles.fetch_or(1 << tile, Ordering::Release);
    }
}

unsafe fn resume(depths: *mut Depths, part: *const f32, left: usize, top: usize) {
    unsafe {
        for y in 0..TILE_TALL {
            let from = part.add(y * WIDE * 4);
            let to = (&raw mut (*depths).cells[top + y][left]).cast::<f32>();
            for half in 0..TILE_WIDE / 8 {
                _mm256_store_ps(to.add(half * 8), lanes(from.add(half * 32)));
            }
        }
        for row in top / BLOCK_TALL..(top + TILE_TALL) / BLOCK_TALL {
            for block in left / 8..(left + TILE_WIDE) / 8 {
                let line = |y: usize| {
                    let at = &raw const (*depths).cells[row * BLOCK_TALL + y][block * 8];
                    _mm256_load_ps(at.cast())
                };
                let least = _mm256_min_ps(
                    _mm256_min_ps(line(0), line(1)),
                    _mm256_min_ps(line(2), line(3)),
                );
                let least = _mm_min_ps(
                    _mm256_castps256_ps128(least),
                    _mm256_extractf128_ps::<1>(least),
                );
                let least = _mm_min_ps(least, _mm_movehl_ps(least, least));
                let least = _mm_min_ss(least, _mm_movehdup_ps(least));
                (&raw mut (*depths).blocks[row][block]).write(_mm_cvtss_f32(least));
            }
        }
    }
}

#[inline(always)]
unsafe fn lanes(from: *const f32) -> __m256 {
    unsafe {
        let part = |i: usize| {
            _mm256_min_ps(
                _mm256_loadu_ps(from.add(i * 8)),
                _mm256_set1_ps(f32::INFINITY),
            )
        };
        let pair = |a: __m256, b: __m256| {
            _mm256_min_ps(
                _mm256_shuffle_ps::<0x88>(a, b),
                _mm256_shuffle_ps::<0xdd>(a, b),
            )
        };
        let (a, b) = (pair(part(0), part(1)), pair(part(2), part(3)));
        let least = pair(a, b);
        _mm256_permutevar8x32_ps(least, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
    }
}

impl Room {
    #[inline(always)]
    fn of(low: __m128, high: __m128) -> Self {
        unsafe {
            let edge = _mm_setr_ps(MARGIN, MARGIN, MARGIN, BELOW);
            let most = _mm_setr_ps(63.0, 35.0, 63.0, 35.0);
            let turn = _mm_setr_ps(-0.0, -0.0, 0.0, 0.0);
            let ends = _mm_add_ps(_mm_movelh_ps(low, high), _mm_xor_ps(edge, turn));
            let ends = _mm_min_ps(_mm_max_ps(ends, _mm_setzero_ps()), most);
            let [left, top, right, bottom] =
                std::mem::transmute::<__m128i, [u32; 4]>(_mm_cvttps_epi32(ends));
            Self {
                left: left as usize,
                right: right as usize,
                top: top as usize,
                bottom: bottom as usize,
            }
        }
    }
}

#[inline(always)]
fn open(from: *const f32, away: __m256) -> __m256 {
    unsafe { _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_loadu_ps(from), away) }
}

#[inline(always)]
fn gaps<const N: usize>(rows: [*const f32; N], away: __m256) -> u128 {
    rows.into_iter().enumerate().fold(0, |gaps, (i, row)| {
        let seen = unsafe { _mm256_movemask_ps(open(row, away)) };
        gaps | u128::from(seen as u32) << (i * 8)
    })
}

#[inline(always)]
const fn span(left: usize, right: usize, top: usize, bottom: usize) -> u128 {
    const EACH: u128 = u128::MAX / 0xff;
    let columns = (2 << right) - (1 << left);
    let rows = (u128::MAX << (top * 8)) & (u128::MAX >> (120 - bottom * 8));
    (columns * EACH) & rows
}

impl Map {
    #[inline(always)]
    pub(super) fn of(depths: *const __m128) -> Option<Self> {
        let addr = depths.addr();
        for (i, key) in MAP_KEYS.0.iter().enumerate() {
            if key.load(Ordering::Acquire) == addr {
                let kept = &MAPS[i];
                return (kept.tiles.load(Ordering::Acquire) == WHOLE)
                    .then(|| Self(unsafe { &*kept.depths.get() }));
            }
        }
        None
    }

    #[inline(always)]
    pub(super) fn cell(self, at: usize) -> f32 {
        unsafe { *self.0.cells.as_flattened().get_unchecked(at) }
    }

    #[inline(always)]
    pub(super) fn line(self, y: usize) -> *const f32 {
        self.0.cells[y].as_ptr()
    }

    #[inline(always)]
    pub(super) fn look(self, low: __m128, high: __m128, away: __m128) -> Look {
        unsafe {
            let away = _mm256_broadcastss_ps(away);
            let Room {
                left,
                right,
                top,
                bottom,
            } = Room::of(low, high);
            if right - left < WINDOW && bottom - top < WINDOW {
                let (x, y) = (left.min(WIDE - WINDOW), top.min(TALL - WINDOW));
                let from = self.0.cells.as_ptr().cast::<f32>().add(y * WIDE + x);
                let gaps = gaps::<WINDOW>(std::array::from_fn(|i| from.add(i * WIDE)), away);
                let gaps = gaps & span(left - x, right - x, top - y, bottom - y);
                return match gaps as u64 {
                    0 => Look::Closed,
                    gaps => Look::Window(Window {
                        x: x as i32,
                        y: y as i32,
                        gaps,
                    }),
                };
            }
            let gaps = gaps(each(self.0.blocks.each_ref(), |row| row.as_ptr()), away);
            match gaps & span(left / 8, right / 8, top / BLOCK_TALL, bottom / BLOCK_TALL) {
                0 => Look::Closed,
                _ => Look::Wide(self),
            }
        }
    }
}

impl Window {
    #[inline(always)]
    pub(super) fn touches(&self, x: __m256i, y: __m256i, kept: __m256i) -> bool {
        unsafe {
            let across = _mm256_sub_epi32(x, _mm256_set1_epi32(self.x));
            let down = _mm256_sub_epi32(y, _mm256_set1_epi32(self.y));
            let at = _mm256_add_epi32(_mm256_slli_epi32::<3>(down), across);
            let at = _mm256_or_si256(at, _mm256_andnot_si256(kept, _mm256_set1_epi32(-1)));
            let one = _mm256_set1_epi64x(1);
            let of = |half: __m128i| _mm256_sllv_epi64(one, _mm256_cvtepu32_epi64(half));
            let cells = _mm256_or_si256(
                of(_mm256_castsi256_si128(at)),
                of(_mm256_extracti128_si256::<1>(at)),
            );
            _mm256_testz_si256(cells, _mm256_set1_epi64x(self.gaps as i64)) == 0
        }
    }
}
