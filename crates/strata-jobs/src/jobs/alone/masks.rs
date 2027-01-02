use crate::jobs::image::{Code, base, read, same, title, write};
use std::arch::x86_64::*;
use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

const GRIDS: usize = 0x8fe_1078;
const GRID_KIND: usize = 0x788_fb64;
const GRID_METHODS: usize = 0x62e_7a50;

static READY: AtomicBool = AtomicBool::new(false);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Bounds {
    low: __m128,
    high: __m128,
}

#[repr(C, align(32))]
struct Grid {
    cells: [u64; 16],
    corner: [f32; 4],
    cell: [f32; 4],
    size: [i8; 4],
    scale: f32,
    top: f32,
    _end: u32,
}

const _: () = assert!(std::mem::offset_of!(Grid, corner) == 0x80);
const _: () = assert!(std::mem::offset_of!(Grid, cell) == 0x90);
const _: () = assert!(std::mem::offset_of!(Grid, size) == 0xa0);
const _: () = assert!(std::mem::offset_of!(Grid, scale) == 0xa4);

#[repr(C, align(16))]
struct Packed {
    cells: [u64; 16],
    cell: f32,
    size: [i8; 4],
}

struct Shape {
    bounds: Bounds,
    grid: Option<Packed>,
}

#[derive(Clone, Copy)]
struct Spread {
    center: [__m256; 3],
    half: [__m256; 3],
    bare: __m256,
}

impl Spread {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn new(model: usize) -> Self {
        let (low, high): (__m128, __m128) = unsafe { (read(model + 0x30), read(model + 0x40)) };
        let part = _mm_set1_ps(0.5);
        let center = _mm_mul_ps(_mm_add_ps(high, low), part);
        let half = _mm_mul_ps(_mm_sub_ps(high, low), part);
        let each = |all: __m128| {
            [
                _mm256_broadcastss_ps(all),
                _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(all, all)),
                _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(all, all)),
            ]
        };
        Self {
            center: each(center),
            half: each(half),
            bare: _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn pair(&self, one: *const f32, two: *const f32) -> (__m256, __m256) {
        let row = |at: usize| unsafe {
            let first = _mm256_castps128_ps256(_mm_loadu_ps(one.add(at)));
            _mm256_insertf128_ps::<1>(first, _mm_loadu_ps(two.add(at)))
        };
        let (x, y, z) = (row(0), row(4), row(8));
        let ends = _mm256_shuffle_ps::<0x33>(z, x);
        let ends = _mm256_shuffle_ps::<0xe2>(ends, ends);
        let place = _mm256_unpacklo_ps(ends, _mm256_permute_ps::<0xff>(y));
        let bare = |row| _mm256_and_ps(row, self.bare);
        let middle = _mm256_fmadd_ps(x, self.center[0], place);
        let reach = _mm256_mul_ps(self.half[0], bare(x));
        let middle = _mm256_fmadd_ps(self.center[1], y, middle);
        let reach = _mm256_fmadd_ps(self.half[1], bare(y), reach);
        let middle = _mm256_fmadd_ps(self.center[2], z, middle);
        let reach = _mm256_fmadd_ps(self.half[2], bare(z), reach);
        (_mm256_sub_ps(middle, reach), _mm256_add_ps(reach, middle))
    }
}

thread_local! {
    static PLANES: RefCell<Vec<__m256>> = const { RefCell::new(Vec::new()) };
}

type Head = unsafe extern "win64" fn(*mut Grid, *const Bounds);
type Pack = unsafe extern "win64" fn(usize, *const Packed, usize);
type Settle = unsafe extern "win64" fn(usize, usize, usize, u32);
type Notice = unsafe extern "win64" fn(usize);
type Kinds = unsafe extern "win64" fn(usize) -> usize;
type Find = unsafe extern "win64" fn(usize, u32) -> usize;
type Two = unsafe extern "win64" fn(usize, usize);

#[target_feature(enable = "avx2,fma")]
unsafe fn shape(item: usize) -> Option<Shape> {
    const ROW: usize = 16;
    unsafe {
        let list: usize = read(item + 0x110);
        let count = usize::from(read::<u16>(list + 0x98));
        if count == 0 {
            let [low, high]: [[f32; 4]; 2] = read(item + 0xf0);
            if !(0..3).all(|i| low[i] <= high[i]) {
                return None;
            }
        }
        let places: *const f32 = read(list + 0x90);
        let spread = Spread::new(read(item + 0x20));
        let least = _mm_set1_ps(f32::MAX);
        let most = _mm_set1_ps(f32::MIN);
        PLANES.with_borrow_mut(|planes| {
            let pairs = count.div_ceil(2);
            planes.clear();
            planes.reserve(pairs);
            let mut low = _mm256_set1_ps(f32::MAX);
            let mut high = _mm256_set1_ps(f32::MIN);
            for pair in 0..pairs {
                let one = places.add(2 * pair * ROW);
                let two = places.add((2 * pair + 1).min(count - 1) * ROW);
                let (from, to) = spread.pair(one, two);
                low = _mm256_min_ps(from, low);
                high = _mm256_max_ps(to, high);
                let plane = _mm256_castpd_ps(_mm256_unpacklo_pd(
                    _mm256_castps_pd(from),
                    _mm256_castps_pd(to),
                ));
                planes.as_mut_ptr().add(pair).write(plane);
            }
            planes.set_len(pairs);
            let mut bounds = Bounds {
                low: _mm_min_ps(_mm256_extractf128_ps::<1>(low), _mm256_castps256_ps128(low)),
                high: _mm_max_ps(
                    _mm256_extractf128_ps::<1>(high),
                    _mm256_castps256_ps128(high),
                ),
            };
            let nothing = _mm_setzero_ps();
            let level = _mm_or_ps(
                _mm_cmpeq_ps(bounds.low, nothing),
                _mm_cmpeq_ps(bounds.high, nothing),
            );
            if _mm_movemask_ps(level) != 0 {
                bounds = Bounds {
                    low: least,
                    high: most,
                };
                for at in 0..count {
                    let place = places.add(at * ROW);
                    let (from, to) = spread.pair(place, place);
                    bounds.low = _mm_min_ps(_mm256_castps256_ps128(from), bounds.low);
                    bounds.high = _mm_max_ps(_mm256_castps256_ps128(to), bounds.high);
                }
            }
            let grid = (count > 1).then(|| {
                let mut grid = MaybeUninit::<Grid>::uninit();
                title::<Head>(0x4ea_fd10)(grid.as_mut_ptr(), &raw const bounds);
                let grid = &mut *grid.as_mut_ptr();
                fill(grid, planes, count);
                Packed {
                    cells: grid.cells,
                    cell: grid.cell[0],
                    size: [grid.size[0], grid.size[1], grid.size[2], 0],
                }
            });
            Some(Shape { bounds, grid })
        })
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fill(grid: &mut Grid, planes: &[__m256], count: usize) {
    let [x, y, ..] = grid.corner;
    let corner = _mm256_setr_ps(x, y, x, y, x, y, x, y);
    let scale = _mm256_set1_ps(grid.scale);
    let past = _mm256_setr_ps(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0);
    let [across, down, stride, _] = grid.size.map(i32::from);
    let most = _mm256_setr_epi32(
        i32::MAX,
        i32::MAX,
        across,
        down,
        i32::MAX,
        i32::MAX,
        across,
        down,
    );
    let least = _mm256_setr_epi32(0, 0, i32::MIN, i32::MIN, 0, 0, i32::MIN, i32::MIN);
    let stride = stride as usize;
    for (pair, plane) in planes.iter().enumerate() {
        let from = _mm256_sub_ps(*plane, corner);
        let cells = _mm256_cvttps_epi32(_mm256_fmadd_ps(scale, from, past));
        let cells = _mm256_max_epi32(_mm256_min_epi32(cells, most), least);
        let mut spans = [0i32; 8];
        unsafe { _mm256_storeu_si256(spans.as_mut_ptr().cast(), cells) };
        for half in 0..2.min(count - 2 * pair) {
            let &[left, top, right, bottom] = spans[4 * half..][..4].first_chunk::<4>().unwrap();
            if left >= right {
                continue;
            }
            let row = u64::MAX >> (64 - (right - left));
            for down in top..bottom {
                let at = down as usize * stride + left as usize;
                unsafe { *grid.cells.get_unchecked_mut(at >> 6) |= row << (at & 63) };
            }
        }
    }
}

unsafe fn grid(item: usize) -> usize {
    unsafe {
        let kinds = title::<Kinds>(0x4e3_bfa0)(item);
        let found = title::<Find>(0x4e8_f430)(kinds, read(base() + GRID_KIND));
        if found != 0 {
            return found;
        }
        let pool: usize = read(base() + GRIDS);
        let free = &*((pool + 0x20) as *const AtomicU64);
        let links: usize = read(pool + 0x28);
        let mut head = free.load(Ordering::SeqCst);
        let slot = loop {
            let slot = head as u32;
            assert_ne!(slot, 0x1fffe);
            let next = read::<u32>(links + 4 * slot as usize) & 0x1_ffff;
            let next = head & 0xffff_ffff_0000_0000 | u64::from(next);
            match free.compare_exchange(head, next, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => break slot,
                Err(now) => head = now,
            }
        };
        (*((pool + 0x10) as *const AtomicU32)).fetch_add(1, Ordering::SeqCst);
        let link = links + 4 * slot as usize;
        write(link, read::<u32>(link) | read::<u32>(pool + 0x30));
        let first: usize = read(pool);
        assert_ne!(first, 0);
        let own = first + read::<u32>(pool + 8).wrapping_mul(slot) as usize;
        if read::<usize>(pool + 0x18) != 0 {
            title::<Two>(0x4_c030)(pool, own);
        }
        std::ptr::write_bytes(own as *mut u8, 0, 0xc0);
        write(own, base() + GRID_METHODS);
        title::<Two>(0x529_0d80)(title::<Kinds>(0x4e3_bfa0)(item), own);
        own
    }
}

pub(in super::super) fn on() -> bool {
    READY.load(Ordering::Relaxed)
}

pub(in super::super) unsafe fn rebuild(item: usize, notice: bool) {
    unsafe {
        let Some(shape) = shape(item) else {
            return;
        };
        let bounds = item + 0xf0;
        write(bounds, shape.bounds);
        let held = shape.grid.map_or(0, |packed| {
            let held = grid(item) + 0x10;
            title::<Pack>(0x4ea_fc30)(held, &raw const packed, bounds);
            held
        });
        write(item + 0xe0, held);
        title::<Settle>(0x4eb_03b0)(item, bounds, read(item + 0x20), 0);
        if notice {
            let methods: usize = read(item);
            let notice: usize = read(methods + 0x1a0);
            std::mem::transmute::<usize, Notice>(notice)(item);
        }
    }
}

pub(super) fn install() {
    let known = [
        Code(
            0x4ea_f350,
            0x4ea_f781,
            "7043f5a9405b2f03bbe4a43cf6f83fa02e786fe539d439097a1b3bb9a47b60ce",
        ),
        Code(
            0x4ea_f786,
            0x4ea_f9d3,
            "aec2e3026b725596bea2406ff06fe7e88b9c464f9228b92a99d0772a3c99f03b",
        ),
        Code(
            0x4ea_f9e0,
            0x4ea_fbe9,
            "59ef3f4f99d54c32e10c527571cf8cb6da02b039829c0fb55bb424661bab5482",
        ),
        Code(
            0x4d9_d730,
            0x4d9_d766,
            "7f798c3047b440ee4ae3fc6da3bbd250513ec78824f442ca3895352ee347d6f2",
        ),
        Code(
            0x4ea_fbf0,
            0x4ea_fd0f,
            "c9da7f5ea8f6f28fbd5094e11d28fb35e25b44cc50e6210d08a8f6e6e8f6fc26",
        ),
        Code(
            0x4ea_fd10,
            0x4ea_fdf8,
            "879979d55b98e23064cde3c0efec63af520c42d6e6547ae7c3ae0b37ef194b41",
        ),
    ];
    if same("batch masks", &known) {
        READY.store(true, Ordering::Relaxed);
    }
}
