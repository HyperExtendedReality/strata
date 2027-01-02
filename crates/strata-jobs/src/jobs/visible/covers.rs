use super::maps::{Look, Map};
use super::{base, each, read, write};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

pub(super) const HIDDEN: usize = 0x483_4f00;
pub(super) const BOX: usize = 0x483_5f10;
pub(super) const BOX_DISPLACED: [u8; 9] = [0x56, 0x57, 0x48, 0x81, 0xec, 0x18, 0x01, 0x00, 0x00];
const SHAPES: usize = 0x668_0960;
const SHAPE: usize = 17;
const QUADS: usize = 0x668_0c40;
const LOOPS: usize = 0x668_0c60;
const LOOP: usize = 0x34;

const KINDS: usize = 0x2b;
const FACES: usize = 7;
const NEAREST: usize = 0xb;
const LONE: usize = 7;
const WIDE: i32 = 64;
const TALL: i32 = 36;
const ROW: usize = 0x400;
const MOST: usize = 12;
const LOOPED: usize = 11;
const SLACK: f32 = 1e-5;
const THIN: f32 = 0.001;

const SPREAD: [u8; 8] = [0, 1, 4, 5, 16, 17, 20, 21];

pub(super) type Hidden = unsafe extern "win64" fn(
    *mut __m128,
    *const __m128,
    *const __m128,
    f32,
    *const __m128,
    *const __m128,
    u32,
    *const __m128,
    *const __m128,
    *const __m128,
);
pub(super) type Boxed = unsafe extern "win64" fn(
    *mut __m128,
    bool,
    *const __m128,
    *const __m128,
    f32,
    *const __m128,
    *const __m128,
    *const __m128,
    *const __m128,
    *const __m128,
    *const __m128,
    *const __m128,
);

pub(super) struct Box3 {
    pub(super) matrix: *const __m128,
    pub(super) scale: *const __m128,
    pub(super) near: f32,
    pub(super) depths: *const __m128,
    pub(super) map: Option<Map>,
    pub(super) corners: *const __m128,
    pub(super) kind: u32,
    pub(super) shift: *const __m128,
    pub(super) frame: *const __m128,
    pub(super) least: *const __m128,
}

#[derive(Clone, Copy)]
struct Shape {
    order: [u8; 8],
    count: u8,
    faces: u8,
    quads: [[u8; 4]; 3],
}

#[derive(Clone, Copy, PartialEq)]
enum Plane {
    Behind,
    Left,
    Right,
    Top,
    Bottom,
}

#[repr(C, align(32))]
struct Lanes<T, const N: usize = 8>([T; N]);

struct Points {
    x: Lanes<f32, 16>,
    y: Lanes<f32, 16>,
    count: usize,
    low: __m128,
    high: __m128,
}

struct Ring {
    points: [MaybeUninit<__m128>; MOST],
    past: [u8; MOST],
    any: u8,
    count: usize,
}

struct Corners {
    points: [__m128; 8],
    codes: [u8; 8],
}

struct Edge {
    limit: __m256,
    from: __m256,
    step: __m256,
    line: __m256,
}

static SHAPED: OnceLock<[Shape; KINDS]> = OnceLock::new();

pub(super) unsafe fn learn(base: usize) {
    let shapes = std::array::from_fn(|kind| {
        let from = unsafe { read::<[u8; SHAPE]>(base + SHAPES + kind * SHAPE) };
        let mut order = [from[1]; 8];
        let count = usize::from(from[0]).min(6);
        order[..count].copy_from_slice(&from[1..=count]);
        order[LONE] = from[NEAREST];
        let lane = |corner: u8| order.iter().position(|&at| at == corner).unwrap_or(LONE) as u8;
        let quads = std::array::from_fn(|face| {
            let quad = usize::from(from[FACES + 1 + face]) * 4;
            unsafe { read::<[u8; 4]>(base + QUADS + quad) }.map(lane)
        });
        Shape {
            order,
            count: from[0],
            faces: from[FACES],
            quads,
        }
    });
    let _ = SHAPED.set(shapes);
}

#[inline(always)]
fn one() -> __m256 {
    unsafe { _mm256_set1_ps(1.0) }
}

#[inline(always)]
fn below(a: __m128, b: __m128) -> i32 {
    unsafe { _mm_movemask_ps(_mm_cmp_ps::<_CMP_LT_OS>(a, b)) }
}

#[inline(always)]
fn chop(value: __m128) -> __m128 {
    unsafe { _mm_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(value) }
}

#[inline(always)]
fn low(value: __m256) -> __m128 {
    unsafe { _mm256_castps256_ps128(value) }
}

#[inline(always)]
fn high(value: __m256) -> __m128 {
    unsafe { _mm256_extractf128_ps::<1>(value) }
}

#[inline(always)]
fn inverse(value: __m128) -> __m128 {
    unsafe {
        let one = _mm_set1_ps(1.0);
        let near = _mm_rcp_ps(value);
        _mm_fnmadd_ps(_mm_fmsub_ps(near, value, one), near, near)
    }
}

impl Plane {
    #[inline(always)]
    fn away(self, point: __m128, near: f32) -> __m128 {
        unsafe {
            let w = _mm_permute_ps::<0xff>(point);
            match self {
                Self::Behind => _mm_sub_ps(_mm_permute_ps::<0xaa>(point), _mm_set1_ps(near)),
                Self::Left => _mm_permute_ps::<0x00>(point),
                Self::Top => _mm_permute_ps::<0x55>(point),
                Self::Right => _mm_fmsub_ps(w, _mm_set1_ps(64.0), _mm_permute_ps::<0x00>(point)),
                Self::Bottom => _mm_fmsub_ps(w, _mm_set1_ps(36.0), _mm_permute_ps::<0x55>(point)),
            }
        }
    }

    const fn code(self) -> u8 {
        match self {
            Self::Left => 1,
            Self::Top => 2,
            Self::Right => 4,
            Self::Bottom => 8,
            Self::Behind => 16,
        }
    }
}

#[inline(always)]
fn past(point: __m128, near: f32) -> u8 {
    unsafe {
        let w = _mm_permute_ps::<0xff>(point);
        let ends = _mm_fmsub_ps(w, _mm_setr_ps(64.0, 36.0, 0.0, 0.0), point);
        let front = _mm_sub_ps(_mm_permute_ps::<0xaa>(point), _mm_set1_ps(near));
        let starts = _mm_movemask_ps(_mm_shuffle_ps::<0x44>(point, ends));
        (starts | (_mm_movemask_ps(front) & 1) << 4) as u8
    }
}

impl Ring {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            points: [MaybeUninit::uninit(); MOST],
            past: [0; MOST],
            any: 0,
            count: 0,
        }
    }

    #[inline(always)]
    fn add(&mut self, point: __m128, past: u8) {
        if self.count < MOST {
            self.points[self.count].write(point);
            self.past[self.count] = past;
            self.any |= past;
            self.count += 1;
        }
    }

    fn cut(&self, plane: Plane, near: f32) -> Self {
        let mut ring = Self::empty();
        let code = plane.code();
        let mut last = self.count - 1;
        for i in 0..self.count {
            let point = unsafe { self.points[i].assume_init() };
            if (self.past[i] ^ self.past[last]) & code != 0 {
                unsafe {
                    let before = self.points[last].assume_init();
                    let (left, away) = (plane.away(before, near), plane.away(point, near));
                    let at = _mm_fnmadd_ps(point, left, _mm_mul_ps(away, before));
                    let at = _mm_mul_ps(inverse(_mm_sub_ps(away, left)), at);
                    ring.add(at, past(at, near));
                }
            }
            if self.past[i] & code == 0 {
                ring.add(point, self.past[i]);
            }
            last = i;
        }
        ring
    }

    #[inline(always)]
    fn within(mut self, codes: u8, planes: [Plane; 5], near: f32) -> Option<Self> {
        for plane in planes {
            if codes & self.any & plane.code() != 0 {
                self = self.cut(plane, near);
                if self.count < 3 {
                    return None;
                }
            }
        }
        Some(self)
    }

    #[inline(always)]
    fn nearest(&self, scale: __m128, from: f32) -> f32 {
        unsafe {
            let mut depth = _mm_set1_ps(from);
            for point in &self.points[..self.count] {
                depth = _mm_min_ps(depth, _mm_mul_ps(point.assume_init(), scale));
            }
            _mm_cvtss_f32(_mm_movehl_ps(depth, depth))
        }
    }
}

impl Points {
    #[inline(always)]
    unsafe fn of(x: __m256, y: __m256, count: usize) -> Self {
        unsafe {
            let listed = |v: __m256| _mm256_blend_ps::<0x80>(v, _mm256_permute_ps::<0xa4>(v));
            let (a, b) = (listed(x), listed(y));
            let (p, q) = (
                _mm256_shuffle_ps::<0x44>(a, b),
                _mm256_shuffle_ps::<0xee>(a, b),
            );
            let least = _mm256_min_ps(p, q);
            let least = _mm_min_ps(low(least), high(least));
            let least = _mm_min_ps(least, _mm_permute_ps::<0xb1>(least));
            let most = _mm256_max_ps(p, q);
            let most = _mm_max_ps(low(most), high(most));
            let most = _mm_max_ps(most, _mm_permute_ps::<0xb1>(most));
            let mut points = Self {
                x: Lanes([0.0; 16]),
                y: Lanes([0.0; 16]),
                count,
                low: _mm_permute_ps::<0x08>(least),
                high: _mm_permute_ps::<0x08>(most),
            };
            _mm256_store_ps(points.x.0.as_mut_ptr(), x);
            _mm256_store_ps(points.y.0.as_mut_ptr(), y);
            points
        }
    }

    fn cast(ring: &Ring) -> Self {
        unsafe {
            let one = _mm_set1_ps(1.0);
            let mut points = Self {
                x: Lanes([0.0; 16]),
                y: Lanes([0.0; 16]),
                count: ring.count,
                low: _mm_set1_ps(f32::MAX),
                high: _mm_set1_ps(f32::MIN),
            };
            for (i, point) in ring.points[..ring.count].iter().enumerate() {
                let point = point.assume_init();
                let w = _mm_permute_ps::<0xff>(point);
                let near = inverse(w);
                let near = _mm_fnmadd_ps(_mm_fmsub_ps(w, near, one), near, near);
                let at = _mm_mul_ps(near, point);
                points.low = _mm_min_ps(points.low, at);
                points.high = _mm_max_ps(points.high, at);
                points.x.0[i] = _mm_cvtss_f32(at);
                points.y.0[i] = _mm_cvtss_f32(_mm_movehdup_ps(at));
            }
            points
        }
    }

    #[inline(always)]
    fn boxed(&self) -> bool {
        let (x, y) = (&self.x.0, &self.y.0);
        let last = self.count - 1;
        let area = (1..self.count).fold((x[last] - x[0]) * (y[0] + y[last]), |area, i| {
            (x[i - 1] - x[i]).mul_add(y[i] + y[i - 1], area)
        });
        let size = unsafe { _mm_sub_ps(self.high, self.low) };
        let (wide, tall) = unsafe { (_mm_cvtss_f32(size), _mm_cvtss_f32(_mm_movehdup_ps(size))) };
        let area = area * -0.5;
        wide < 1.0 || area < 4.0 || wide.mul_add(tall, -area) < 3.0 || tall < 1.0
    }

    #[inline(always)]
    unsafe fn edges(&self) -> [[__m128; 3]; 2] {
        unsafe {
            let row = self.count.min(LOOPED) - 3;
            let picks = read::<[i32; 7]>(base() + LOOPS + row * LOOP);
            let of = |picks: [usize; 4]| {
                let xs = each(picks, |i| self.x.0[i]);
                let ys = each(picks, |i| self.y.0[i]);
                let xs = _mm_loadu_ps(xs.as_ptr());
                let ys = _mm_loadu_ps(ys.as_ptr());
                let dx = _mm_sub_ps(xs, _mm_permute_ps::<0x39>(xs));
                let dy = _mm_sub_ps(ys, _mm_permute_ps::<0x39>(ys));
                [dx, dy, _mm_fnmadd_ps(dx, ys, _mm_mul_ps(dy, xs))]
            };
            let pick = |i: usize| picks[i] as usize;
            [
                of([0, 1, 2, pick(3)]),
                of([pick(3), pick(4), pick(5), pick(6)]),
            ]
        }
    }
}

#[inline(always)]
fn cells(x: __m256, y: __m256) -> [__m256i; 2] {
    let cell = |at: __m256, most: i32| unsafe {
        let at = _mm256_max_epi32(_mm256_cvttps_epi32(at), _mm256_setzero_si256());
        _mm256_min_epi32(at, _mm256_set1_epi32(most))
    };
    [cell(x, WIDE - 1), cell(y, TALL - 1)]
}

#[inline(always)]
fn indexes([x, y]: [__m256i; 2]) -> Lanes<u32> {
    let mut cells = Lanes([0; 8]);
    unsafe {
        let at = _mm256_add_epi32(x, _mm256_slli_epi32::<6>(y));
        _mm256_store_si256(cells.0.as_mut_ptr().cast(), at);
    }
    cells
}

#[inline(always)]
unsafe fn touches(
    points: &Points,
    depths: *const __m128,
    look: Option<&Look>,
    away: __m128,
) -> bool {
    unsafe {
        let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut first = 0;
        while first < points.count {
            let left = points.count - first;
            let x = _mm256_load_ps(points.x.0.as_ptr().add(first));
            let y = _mm256_load_ps(points.y.0.as_ptr().add(first));
            let cells = cells(x, y);
            let mut shown = false;
            if let Some(Look::Window(window)) = look {
                let kept = _mm256_cmpgt_epi32(_mm256_set1_epi32(left as i32), lanes);
                shown = window.touches(cells[0], cells[1], kept);
            } else {
                let cells = indexes(cells);
                for &at in &cells.0[..left.min(8)] {
                    let at = at as usize;
                    shown |= match look {
                        Some(Look::Wide(map)) => map.cell(at) < _mm_cvtss_f32(away),
                        _ => below(depths.add(at).read(), away) != 0,
                    };
                }
            }
            if shown {
                return true;
            }
            first += 8;
        }
        false
    }
}

unsafe fn fills(points: &Points, depths: *const __m128, away: __m128) -> bool {
    unsafe {
        let half = _mm_set1_ps(0.5);
        let two = _mm_set1_ps(2.0);
        let zero = _mm_setzero_ps();
        let from = chop(_mm_mul_ps(points.low, half));
        let to = _mm_ceil_ps(points.high);
        let range = _mm_unpacklo_ps(_mm_add_ps(from, from), to);
        let range = _mm_max_ps(range, zero);
        let range = _mm_min_ps(range, _mm_setr_ps(64.0, 64.0, 36.0, 36.0));
        let [left, right, top, bottom] =
            std::mem::transmute::<__m128i, [i32; 4]>(_mm_cvttps_epi32(range));
        if right <= left || bottom <= top {
            return false;
        }
        let most = _mm_setr_ps(64.0, 36.0, 36.0, 36.0);
        let edge = _mm_set1_ps(-0.25);
        let first = _mm_min_ps(_mm_max_ps(points.low, zero), most);
        let last = _mm_min_ps(_mm_max_ps(points.high, zero), most);
        let first = chop(_mm_fmadd_ps(first, two, edge));
        let last = _mm_ceil_ps(_mm_fmsub_ps(last, two, edge));
        let (first, last) = (_mm_mul_ps(first, half), _mm_mul_ps(last, half));
        let middle = _mm_mul_ps(_mm_add_ps(last, first), half);
        let reach = _mm_mul_ps(_mm_sub_ps(last, first), half);
        let plain = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let splat = |value: __m128| _mm256_broadcastss_ps(value);
        let x = _mm256_add_ps(
            _mm256_set1_ps(left as f32),
            _mm256_setr_ps(0.0, 0.5, 0.0, 0.5, 1.0, 1.5, 1.0, 1.5),
        );
        let x = _mm256_sub_ps(x, splat(middle));
        let y = _mm256_add_ps(
            _mm256_set1_ps(top as f32),
            _mm256_setr_ps(0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5),
        );
        let mut y = _mm256_sub_ps(y, splat(_mm_movehdup_ps(middle)));
        let (wide, tall) = (splat(reach), splat(_mm_movehdup_ps(reach)));
        let away = _mm256_broadcast_ps(&away);
        let inside = |a: __m256, b: __m256| _mm256_cmp_ps::<_CMP_LE_OS>(_mm256_and_ps(a, plain), b);
        let mut row = depths.add((top * WIDE + left) as usize).cast::<f32>();
        let mut seen = _mm256_setzero_ps();
        let mut done = 0;
        while done < bottom - top {
            let lines = [inside(y, tall), inside(_mm256_add_ps(y, one()), tall)];
            let mut x = x;
            for at in (0..right - left).step_by(2) {
                let from = row.add(at as usize * 4);
                let open = |depth: *const f32, line: __m256| {
                    let depth = _mm256_loadu_ps(depth);
                    let open = _mm256_cmp_ps::<_CMP_LT_OS>(depth, away);
                    _mm256_and_ps(open, inside(x, _mm256_and_ps(line, wide)))
                };
                let first = _mm256_and_ps(open(from, lines[0]), lines[0]);
                let second = open(from.byte_add(ROW), lines[1]);
                seen = _mm256_or_ps(seen, _mm256_or_ps(first, second));
                x = _mm256_add_ps(x, _mm256_set1_ps(2.0));
            }
            y = _mm256_add_ps(y, _mm256_set1_ps(2.0));
            row = row.byte_add(2 * ROW);
            done += 2;
        }
        let seen = _mm256_castps_si256(seen);
        _mm256_testz_si256(seen, seen) == 0
    }
}

impl Edge {
    #[inline(always)]
    unsafe fn read(edges: &[__m128; 3], left: __m128, top: __m128) -> [Self; 3] {
        unsafe {
            let [dx, dy, base] = *edges;
            let half = _mm_set1_ps(0.5);
            let zero = _mm_setzero_ps();
            let turn = |value: __m128| _mm_xor_ps(value, _mm_set1_ps(-0.0));
            let base = _mm_fnmadd_ps(dy, left, _mm_fmadd_ps(top, dx, base));
            let over = _mm_and_ps(_mm_cmp_ps::<_CMP_LT_OS>(dx, zero), half);
            let down = _mm_and_ps(_mm_cmp_ps::<_CMP_NLT_US>(turn(dy), dy), half);
            let limit = _mm_add_ps(base, _mm_fnmsub_ps(dy, down, _mm_mul_ps(over, dx)));
            let twice = _mm_mul_ps(_mm_set1_ps(-2.0), dy);
            let of = |limit: __m128, dx: __m128, dy: __m128, step: __m128| {
                let rows = _mm_setr_ps(0.0, 0.0, 0.5, 0.5);
                let cells = _mm_setr_ps(0.0, 0.5, 0.0, 0.5);
                let slope = _mm_fnmadd_ps(dy, cells, _mm_mul_ps(rows, dx));
                Self {
                    limit: _mm256_set_m128(limit, limit),
                    from: _mm256_set_m128(_mm_sub_ps(dy, slope), turn(slope)),
                    step: _mm256_set_m128(step, step),
                    line: _mm256_set_m128(dx, dx),
                }
            };
            [
                of(
                    _mm_permute_ps::<0x00>(limit),
                    _mm_permute_ps::<0x00>(dx),
                    _mm_permute_ps::<0x00>(dy),
                    _mm_permute_ps::<0x00>(twice),
                ),
                of(
                    _mm_permute_ps::<0x55>(limit),
                    _mm_permute_ps::<0x55>(dx),
                    _mm_permute_ps::<0x55>(dy),
                    _mm_permute_ps::<0x55>(twice),
                ),
                of(
                    _mm_permute_ps::<0xaa>(limit),
                    _mm_permute_ps::<0xaa>(dx),
                    _mm_permute_ps::<0xaa>(dy),
                    _mm_permute_ps::<0xaa>(twice),
                ),
            ]
        }
    }
}

#[inline(always)]
unsafe fn gaps(from: *const f32, wide: usize, away: __m256) -> u64 {
    unsafe {
        let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let (mut gaps, mut at) = (0, 0);
        while at < wide {
            let kept = _mm256_cmpgt_epi32(_mm256_set1_epi32((wide - at) as i32), lanes);
            let depth = _mm256_maskload_ps(from.add(at), kept);
            let seen = _mm256_cmp_ps::<_CMP_LT_OS>(depth, away);
            let seen = _mm256_and_ps(seen, _mm256_castsi256_ps(kept));
            gaps |= (_mm256_movemask_ps(seen) as u64) << at;
            at += 8;
        }
        gaps
    }
}

unsafe fn traces(points: &Points, depths: *const __m128, map: Option<Map>, away: __m128) -> bool {
    unsafe {
        let half = _mm_set1_ps(0.5);
        let range = _mm_unpacklo_ps(chop(points.low), _mm_ceil_ps(points.high));
        let range = _mm_max_ps(range, _mm_setzero_ps());
        let range = _mm_min_ps(range, _mm_setr_ps(64.0, 64.0, 36.0, 36.0));
        let [left, right, top, bottom] =
            std::mem::transmute::<__m128i, [i32; 4]>(_mm_cvttps_epi32(range));
        if right <= left || bottom <= top {
            return false;
        }
        let first = chop(_mm_add_ps(points.low, points.low));
        let last = _mm_ceil_ps(_mm_add_ps(points.high, points.high));
        let (first, last) = (_mm_mul_ps(first, half), _mm_mul_ps(last, half));
        let middle = _mm_mul_ps(_mm_add_ps(last, first), half);
        let reach = _mm_mul_ps(_mm_sub_ps(last, first), half);
        let plain = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
        let inside = |value: __m128, reach: __m128| {
            _mm_cmp_ps::<_CMP_LE_OS>(_mm_and_ps(value, plain), reach)
        };
        let across = |cell: i32| {
            let at = _mm_add_ps(
                _mm_set1_ps((left + cell) as f32),
                _mm_setr_ps(0.25, 0.75, 0.25, 0.75),
            );
            let at = _mm_sub_ps(at, _mm_permute_ps::<0x00>(middle));
            inside(at, _mm_permute_ps::<0x00>(reach))
        };
        let wide = right - left;
        let pairs = (wide as usize).div_ceil(2);
        let whole = wide as usize / 2;
        let mut sides = [MaybeUninit::<__m256>::uninit(); WIDE as usize / 2];
        for (pair, side) in sides[..pairs].iter_mut().enumerate() {
            let cell = pair as i32 * 2;
            let next = if cell + 1 < wide {
                across(cell + 1)
            } else {
                _mm_setzero_ps()
            };
            side.write(_mm256_set_m128(next, across(cell)));
        }
        let away = _mm256_broadcast_ps(&away);
        let mut row = depths.add((top * WIDE + left) as usize).cast::<f32>();
        let mut edges: Option<[Edge; 6]> = None;
        let mut behind = 0;
        for y in top..bottom {
            let at = _mm_add_ps(_mm_set1_ps(y as f32), _mm_setr_ps(0.25, 0.25, 0.75, 0.75));
            let at = _mm_sub_ps(at, _mm_permute_ps::<0x55>(middle));
            let line = inside(at, _mm_permute_ps::<0x55>(reach));
            let mut open = 0u32;
            if _mm_movemask_ps(line) == 0 {
            } else if let Some(map) = map {
                let from = map.line(y as usize).add(left as usize);
                let cells = gaps(from, wide as usize, away);
                let pairs = (cells | cells >> 1) & 0x5555_5555_5555_5555;
                open = _pext_u64(pairs, 0x5555_5555_5555_5555) as u32;
            } else {
                let seen = |pair: usize| {
                    let side = sides[pair].assume_init();
                    let from = row.add(pair * 8);
                    let depth = if pair < whole {
                        _mm256_loadu_ps(from)
                    } else {
                        _mm256_zextps128_ps256(_mm_loadu_ps(from))
                    };
                    _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OS>(depth, away), side)
                };
                let mut any = _mm256_setzero_ps();
                for pair in 0..pairs {
                    any = _mm256_or_ps(any, seen(pair));
                }
                if _mm256_movemask_ps(any) != 0 {
                    for pair in 0..pairs {
                        open |= u32::from(_mm256_movemask_ps(seen(pair)) != 0) << pair;
                    }
                }
            }
            if open != 0 {
                let edges = edges.get_or_insert_with(|| {
                    let [a, b] = points.edges();
                    let left = _mm_permute_ps::<0x00>(range);
                    let top = _mm_permute_ps::<0xaa>(range);
                    let [a, c, e] = Edge::read(&a, left, top);
                    let [b, d, f] = Edge::read(&b, left, top);
                    [a, b, c, d, e, f]
                });
                for edge in edges.iter_mut() {
                    for _ in 0..behind {
                        edge.from = _mm256_sub_ps(edge.from, edge.line);
                    }
                }
                behind = 0;
                let mut at = each(edges.each_ref(), |edge| edge.from);
                let last = 32 - open.leading_zeros() as usize;
                for (pair, side) in sides[..last].iter().enumerate() {
                    if open >> pair & 1 != 0 {
                        let from = row.add(pair * 8);
                        let depth = if pair as i32 * 2 + 1 < wide {
                            _mm256_loadu_ps(from)
                        } else {
                            _mm256_zextps128_ps256(_mm_loadu_ps(from))
                        };
                        let seen = _mm256_cmp_ps::<_CMP_LT_OS>(depth, away);
                        let mut seen = _mm256_and_ps(seen, side.assume_init());
                        for i in 0..6 {
                            let within = _mm256_cmp_ps::<_CMP_LT_OS>(at[i], edges[i].limit);
                            seen = _mm256_and_ps(seen, within);
                        }
                        if _mm256_movemask_ps(seen) != 0 {
                            return true;
                        }
                    }
                    for i in 0..6 {
                        at[i] = _mm256_sub_ps(at[i], edges[i].step);
                    }
                }
            }
            behind += 1;
            row = row.byte_add(ROW);
        }
        false
    }
}

pub(super) struct Face {
    at: __m128,
    along: bool,
}

impl Face {
    pub(super) const fn of(eye: __m128) -> Self {
        Self {
            at: eye,
            along: false,
        }
    }

    pub(super) const fn along(way: __m128) -> Self {
        Self {
            at: way,
            along: true,
        }
    }

    #[inline(always)]
    pub(super) fn corners(&self, low: __m128, high: __m128) -> Option<(u32, [__m128; 8])> {
        unsafe {
            let high = _mm_max_ps(high, _mm_add_ps(low, _mm_set1_ps(THIN)));
            let (from, to) = if self.along {
                (_mm_set1_ps(THIN), _mm_set1_ps(-THIN))
            } else {
                (high, low)
            };
            let before = _mm_movemask_ps(_mm_cmplt_ps(self.at, to)) as usize & 7;
            let after = _mm_movemask_ps(_mm_cmplt_ps(from, self.at)) as usize & 7;
            let kind = if self.along {
                usize::from(SPREAD[after] | SPREAD[before] << 1)
            } else {
                usize::from(SPREAD[before] | SPREAD[after] << 1)
            };
            let shape = SHAPED.get()?.get(kind)?;
            if shape.count == 0 {
                return None;
            }
            let corners = [
                low,
                _mm_blend_ps::<1>(low, high),
                _mm_blend_ps::<3>(low, high),
                _mm_blend_ps::<2>(low, high),
                _mm_blend_ps::<4>(low, high),
                _mm_blend_ps::<5>(low, high),
                high,
                _mm_blend_ps::<6>(low, high),
            ];
            Some((u32::from(shape.count) << 8 | kind as u32, corners))
        }
    }
}

impl Box3 {
    #[inline(always)]
    unsafe fn corners(&self, order: &[u8; 8]) -> [__m256; 3] {
        unsafe {
            let at = |i: usize| self.corners.add(usize::from(order[i])).read();
            let pair = |i: usize| _mm256_set_m128(at(i + 4), at(i));
            let (a, b, c, d) = (pair(0), pair(1), pair(2), pair(3));
            let (ab, cd) = (_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, d));
            let (tops, ends) = (_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, d));
            [
                _mm256_shuffle_ps::<0x44>(ab, cd),
                _mm256_shuffle_ps::<0xee>(ab, cd),
                _mm256_shuffle_ps::<0x44>(tops, ends),
            ]
        }
    }

    pub(super) unsafe fn shown(&self) -> Option<bool> {
        unsafe {
            let shape = SHAPED.get()?.get((self.kind & 0xff) as usize)?;
            let count = usize::from(shape.count);
            if !matches!(count, 4 | 6) || self.kind >> 8 != u32::from(shape.count) {
                return None;
            }
            let [x, y, z] = self.corners(&shape.order);
            let matrix = self.matrix.cast::<f32>();
            let clip = |axis: usize| {
                let part = |row: usize| _mm256_broadcast_ss(&*matrix.add(row * 4 + axis));
                let at = _mm256_fmadd_ps(x, part(0), part(3));
                _mm256_fmadd_ps(z, part(2), _mm256_fmadd_ps(y, part(1), at))
            };
            let (x, y, z, w) = (clip(0), clip(1), clip(2), clip(3));
            let turn = |value: __m256| _mm256_xor_ps(value, _mm256_set1_ps(-0.0));
            let beyond = |edge: f32, value: __m256| {
                let edge = _mm256_mul_ps(w, _mm256_set1_ps(edge));
                _mm256_cmp_ps::<_CMP_LE_OS>(edge, value)
            };
            let sides = [
                beyond(0.0, turn(x)),
                beyond(0.0, turn(y)),
                beyond(64.0, x),
                beyond(36.0, y),
            ];
            let behind = _mm256_cmp_ps::<_CMP_GE_OS>(_mm256_set1_ps(self.near), z);
            let crossed = sides.into_iter().fold(behind, |a, b| _mm256_or_ps(a, b));
            let scale = _mm256_broadcast_ss(&*self.scale.cast::<f32>().add(2));
            let depths = _mm256_mul_ps(z, scale);
            if _mm256_movemask_ps(crossed) != 0 {
                let marks = |side: __m256| _mm256_movemask_ps(side) as u32;
                let [a, b, c, d] = each(sides, marks);
                return Some(self.cut(shape, [x, y, z, w], depths, [a, b, c, d, marks(behind)]));
            }
            let near = _mm256_rcp_ps(w);
            let near = _mm256_fnmadd_ps(_mm256_fmsub_ps(w, near, one()), near, near);
            let near = _mm256_fnmadd_ps(_mm256_fmsub_ps(w, near, one()), near, near);
            let points = Points::of(_mm256_mul_ps(near, x), _mm256_mul_ps(near, y), count);
            let depth = _mm_min_ps(low(depths), high(depths));
            let depth = _mm_min_ps(depth, _mm_permute_ps::<0x4e>(depth));
            let depth = _mm_min_ps(depth, _mm_permute_ps::<0xb1>(depth));
            Some(self.judge(&points, depth))
        }
    }

    unsafe fn cut(
        &self,
        shape: &Shape,
        [x, y, z, w]: [__m256; 4],
        depths: __m256,
        marks: [u32; 5],
    ) -> bool {
        unsafe {
            let count = usize::from(shape.count);
            let listed = (1 << count) - 1;
            let every = |mark: u32| mark & listed == listed;
            if marks[..4].iter().copied().any(every) {
                return false;
            }
            if every(marks[4]) {
                return true;
            }
            let outer = marks.into_iter().fold(0, |any, mark| any | mark);
            let inner = !outer & listed != 0;
            if inner && marks[4] == 0 && self.shut([x, y, w], depths) {
                return false;
            }
            if inner && self.peeks([x, y, w], depths, outer, listed) {
                return true;
            }
            let (xy, zw) = (_mm256_unpacklo_ps(x, y), _mm256_unpacklo_ps(z, w));
            let (xys, zws) = (_mm256_unpackhi_ps(x, y), _mm256_unpackhi_ps(z, w));
            let rows = [
                _mm256_shuffle_ps::<0x44>(xy, zw),
                _mm256_shuffle_ps::<0xee>(xy, zw),
                _mm256_shuffle_ps::<0x44>(xys, zws),
                _mm256_shuffle_ps::<0xee>(xys, zws),
            ];
            let corners = Corners {
                points: std::array::from_fn(|i| match i {
                    0..4 => low(rows[i]),
                    _ => high(rows[i & 3]),
                }),
                codes: std::array::from_fn(|i| {
                    (0..5).fold(0, |code, bit| code | ((marks[bit] >> i & 1) as u8) << bit)
                }),
            };
            let codes = (0..5).fold(0, |codes, bit| {
                codes | u8::from(marks[bit] & listed != 0) << bit
            });
            let mut ring = Ring::empty();
            for &point in &corners.points[..count] {
                ring.add(point, past(point, self.near));
            }
            let planes = [
                Plane::Behind,
                Plane::Left,
                Plane::Right,
                Plane::Top,
                Plane::Bottom,
            ];
            let Some(ring) = ring.within(codes, planes, self.near) else {
                return true;
            };
            let mut least = Lanes([0.0f32; 8]);
            _mm256_store_ps(least.0.as_mut_ptr(), depths);
            let nearest =
                (0..count).fold(LONE, |at, i| if least.0[i] < least.0[at] { i } else { at });
            let points = Points::cast(&ring);
            let nearer = least.0[nearest];
            if corners.codes[nearest] == 0 {
                return self.judge(&points, _mm_set1_ps(nearer));
            }
            let nearer = nearer * (1.0 - SLACK);
            if inner && nearer > 0.0 && !self.judge(&points, _mm_set1_ps(nearer)) {
                return false;
            }
            let scale = _mm_permute_ps::<0xaa>(self.scale.read());
            if shape.faces == 1 {
                return self.judge(&points, _mm_set1_ps(ring.nearest(scale, f32::MAX)));
            }
            let depth = self.front(shape, &corners, scale);
            self.judge(&points, _mm_set1_ps(depth))
        }
    }

    unsafe fn shut(&self, [x, y, w]: [__m256; 3], depths: __m256) -> bool {
        unsafe {
            let depth = _mm_min_ps(low(depths), high(depths));
            let depth = _mm_min_ps(depth, _mm_permute_ps::<0x4e>(depth));
            let depth = _mm_min_ps(depth, _mm_permute_ps::<0xb1>(depth));
            let depth = _mm_mul_ps(depth, _mm_set1_ps(1.0 - SLACK));
            let zero = _mm_setzero_ps();
            let ahead = _mm256_cmp_ps::<_CMP_GT_OQ>(w, _mm256_set1_ps(f32::MIN_POSITIVE));
            if _mm256_movemask_ps(ahead) != 0xff
                || _mm_comigt_ss(depth, zero) == 0
                || below(depth, self.least.read()) == 0xf
            {
                return false;
            }
            let near = _mm256_div_ps(one(), w);
            let points = Points::of(_mm256_mul_ps(near, x), _mm256_mul_ps(near, y), 8);
            let most = _mm_setr_ps(64.0, 36.0, 64.0, 64.0);
            let first = _mm_min_ps(_mm_max_ps(points.low, zero), most);
            let last = _mm_min_ps(_mm_max_ps(points.high, zero), most);
            let frame = self.frame.read();
            if (below(first, frame) | below(_mm_permute_ps::<0xfe>(frame), last)) & 3 != 0 {
                return false;
            }
            let away = self.reach(depth);
            self.map(away)
                .is_some_and(|map| matches!(map.look(first, last, away), Look::Closed))
        }
    }

    unsafe fn peeks(
        &self,
        [x, y, w]: [__m256; 3],
        depths: __m256,
        outer: u32,
        listed: u32,
    ) -> bool {
        unsafe {
            let whole = !outer & 0xff;
            let lanes = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let kept = _mm256_and_si256(_mm256_set1_epi32(whole as i32), lanes);
            let kept = _mm256_castsi256_ps(_mm256_cmpeq_epi32(kept, lanes));
            let depth = _mm256_blendv_ps(_mm256_set1_ps(f32::MAX), depths, kept);
            let depth = _mm_min_ps(low(depth), high(depth));
            let depth = _mm_min_ps(depth, _mm_permute_ps::<0x4e>(depth));
            let depth = _mm_min_ps(depth, _mm_permute_ps::<0xb1>(depth));
            if below(depth, self.least.read()) == 0xf {
                return true;
            }
            let near = _mm256_rcp_ps(w);
            let near = _mm256_fnmadd_ps(_mm256_fmsub_ps(w, near, one()), near, near);
            let near = _mm256_fnmadd_ps(_mm256_fmsub_ps(w, near, one()), near, near);
            let away = _mm_mul_ps(depth, _mm_set1_ps(1.0 + SLACK));
            let cells = indexes(cells(_mm256_mul_ps(near, x), _mm256_mul_ps(near, y)));
            let mut left = whole & listed;
            let away = self.reach(away);
            let map = self.map(away);
            if let Some(map) = map {
                let away = _mm_cvtss_f32(away);
                while left != 0 {
                    let at = cells.0[left.trailing_zeros() as usize] as usize;
                    left &= left - 1;
                    if map.cell(at) < away {
                        return true;
                    }
                }
            } else {
                while left != 0 {
                    let at = cells.0[left.trailing_zeros() as usize] as usize;
                    left &= left - 1;
                    if below(self.depths.add(at).read(), away) != 0 {
                        return true;
                    }
                }
            }
            false
        }
    }

    #[inline(always)]
    unsafe fn reach(&self, depth: __m128) -> __m128 {
        unsafe {
            let away = _mm_sub_ps(depth, self.shift.read());
            inverse(_mm_max_ps(away, _mm_set1_ps(f32::MIN_POSITIVE)))
        }
    }

    #[inline(always)]
    unsafe fn map(&self, away: __m128) -> Option<Map> {
        let even =
            unsafe { _mm_movemask_ps(_mm_cmpeq_ps(_mm_permute_ps::<0x00>(away), away)) == 0xf };
        if even { self.map } else { None }
    }

    unsafe fn front(&self, shape: &Shape, corners: &Corners, scale: __m128) -> f32 {
        let planes = [
            Plane::Behind,
            Plane::Left,
            Plane::Right,
            Plane::Bottom,
            Plane::Top,
        ];
        let mut depth = None;
        for quad in shape.quads.iter().take(usize::from(shape.faces)) {
            let codes = each(*quad, |at| corners.codes[usize::from(at)]);
            if codes.into_iter().fold(!0, |all, code| all & code) != 0 {
                continue;
            }
            let codes = codes.into_iter().fold(0, |any, code| any | code);
            let mut face = Ring::empty();
            for &at in quad {
                let point = corners.points[usize::from(at)];
                face.add(point, past(point, self.near));
            }
            if let Some(face) = face.within(codes, planes, self.near) {
                depth = Some(face.nearest(scale, depth.unwrap_or(f32::MAX)));
            }
        }
        depth.unwrap_or(0.0)
    }

    unsafe fn judge(&self, points: &Points, depth: __m128) -> bool {
        unsafe {
            let zero = _mm_setzero_ps();
            let most = _mm_setr_ps(64.0, 36.0, 64.0, 64.0);
            let first = _mm_min_ps(_mm_max_ps(points.low, zero), most);
            let last = _mm_min_ps(_mm_max_ps(points.high, zero), most);
            let frame = self.frame.read();
            if (below(first, frame) | below(_mm_permute_ps::<0xfe>(frame), last)) & 3 != 0 {
                return true;
            }
            if below(depth, self.least.read()) == 0xf {
                return true;
            }
            let away = self.reach(depth);
            let map = self.map(away);
            let look = map.map(|map| map.look(first, last, away));
            if matches!(look, Some(Look::Closed)) {
                return false;
            }
            if touches(points, self.depths, look.as_ref(), away) {
                return true;
            }
            if points.boxed() {
                fills(points, self.depths, away)
            } else {
                traces(points, self.depths, map, away)
            }
        }
    }
}

pub(super) unsafe fn tell(out: *mut __m128, shown: bool) {
    unsafe { write(out as usize, _mm_set1_ps(f32::from(u8::from(shown)))) }
}
