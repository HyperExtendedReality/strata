use super::{Rows, VIEW_ID, each, read};
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;

const FLAGS: usize = 0x708;
const EDGES: usize = 0x80;
const PLANES: usize = 0x90;
const NEAR: usize = 0x580;
const REACH: usize = 0x5d0;

const SHAPED: u64 = 1;
const ROUND: u64 = 1 << 1;
const LIMITED: u64 = 1 << 20;
const BLENDED: u64 = 1 << 11;
const APART: u64 = 1 << 2 | 1 << 17 | 1 << 18 | 1 << 19;
const CASCADED: u64 = 1 << 17;
const SLACK: f32 = 1e-3;
const VIEWS: usize = 56;
const IDS: usize = 64;
const CHUNKS: usize = VIEWS / 8;
const SIDES: usize = 8;
const GROUPS: usize = 40;
const FINE: f32 = 1e-5;

const SUN: usize = 0x2_7a60;
const SUN_SIDES: usize = 0x2_7b60;
const SUN_KEPT: usize = 0x2_7f65;
const SUN_PLAIN: usize = 0x2_7f67;
const SUN_NEAR: usize = 0x2_7f6a;
const SUN_SPLIT: usize = 0x2_7f6b;
const SUN_FEW: usize = 0x2_7f6c;

pub(super) type Lanes = [__m256; 3];

pub(super) struct Plane {
    normal: Lanes,
    turn: Lanes,
    edge: __m256,
}

pub(super) struct Ball {
    pub(super) center: Lanes,
    pub(super) reach: __m256,
}

pub(super) struct Lamp {
    id: u32,
    shaped: bool,
    near: Option<Ball>,
    limit: Option<Ball>,
    planes: usize,
    sides: usize,
}

pub(super) struct Boxes {
    pub(super) center: Lanes,
    pub(super) extent: Lanes,
}

struct Space {
    low: Lanes,
    high: Lanes,
}

struct Sun {
    id: u32,
    sides: usize,
    count: usize,
    axes: [Lanes; 3],
    steep: [Lanes; 3],
    place: [[__m256; 4]; 2],
    depth: [__m256; 4],
    radius: [__m256; 4],
    inner: [__m256; 4],
    range: [__m256; 4],
    used: [bool; 4],
    prior: [bool; 4],
    corners: [([__m256; 3], Lanes); 3],
    split: bool,
    any: bool,
    few: [bool; 4],
    eye: Lanes,
    scale: __m256,
}

#[inline(always)]
fn all(value: f32) -> __m256 {
    unsafe { _mm256_set1_ps(value) }
}

#[inline(always)]
unsafe fn splat(at: usize) -> __m256 {
    unsafe { _mm256_broadcast_ss(&*(at as *const f32)) }
}

#[inline(always)]
fn absolute(value: __m256) -> __m256 {
    unsafe { _mm256_andnot_ps(all(-0.0), value) }
}

#[inline(always)]
fn none() -> __m256 {
    unsafe { _mm256_setzero_ps() }
}

#[inline(always)]
fn every() -> __m256 {
    unsafe { _mm256_castsi256_ps(_mm256_set1_epi32(-1)) }
}

#[inline(always)]
fn or(a: __m256, b: __m256) -> __m256 {
    unsafe { _mm256_or_ps(a, b) }
}

#[inline(always)]
fn and(a: __m256, b: __m256) -> __m256 {
    unsafe { _mm256_and_ps(a, b) }
}

#[inline(always)]
fn sum(of: impl Fn(usize) -> __m256) -> __m256 {
    unsafe { _mm256_add_ps(_mm256_add_ps(of(0), of(1)), of(2)) }
}

#[inline(always)]
fn along(axis: &Lanes, at: &Lanes) -> __m256 {
    unsafe {
        let far = _mm256_mul_ps(axis[0], at[0]);
        let far = _mm256_fmadd_ps(at[1], axis[1], far);
        _mm256_fmadd_ps(at[2], axis[2], far)
    }
}

#[inline(always)]
fn full(mask: __m256) -> bool {
    unsafe { _mm256_testc_ps(mask, every()) != 0 }
}

impl Ball {
    pub(super) unsafe fn read(at: usize) -> Self {
        unsafe {
            let reach = splat(at + 0x30);
            Self {
                center: each([0, 0x10, 0x20], |axis| splat(at + axis)),
                reach: _mm256_mul_ps(reach, reach),
            }
        }
    }

    #[inline(always)]
    pub(super) fn away(&self, boxes: &Boxes) -> __m256 {
        let gap: Lanes = std::array::from_fn(|i| unsafe {
            let away = absolute(_mm256_sub_ps(self.center[i], boxes.center[i]));
            _mm256_max_ps(_mm256_sub_ps(away, boxes.extent[i]), none())
        });
        unsafe {
            let away = _mm256_mul_ps(gap[0], gap[0]);
            let away = _mm256_fmadd_ps(gap[1], gap[1], away);
            _mm256_fmadd_ps(gap[2], gap[2], away)
        }
    }

    fn misses(&self, space: &Space) -> bool {
        let gap: Lanes = std::array::from_fn(|i| unsafe {
            let below = _mm256_sub_ps(space.low[i], self.center[i]);
            let above = _mm256_sub_ps(self.center[i], space.high[i]);
            let size = _mm256_add_ps(absolute(space.low[i]), absolute(self.center[i]));
            let size = _mm256_add_ps(size, absolute(space.high[i]));
            let gap = _mm256_max_ps(_mm256_max_ps(below, above), none());
            _mm256_max_ps(_mm256_fnmadd_ps(size, all(1e-5), gap), none())
        });
        unsafe {
            let away = sum(|i| _mm256_mul_ps(gap[i], gap[i]));
            let reach = _mm256_mul_ps(self.reach, all(1.0 + SLACK));
            full(_mm256_cmp_ps::<_CMP_GT_OQ>(away, reach))
        }
    }
}

impl Plane {
    #[inline(always)]
    pub(super) unsafe fn read(at: usize) -> Self {
        unsafe {
            let normal = each([0, 0x10, 0x20], |axis| splat(at + axis));
            Self {
                normal,
                turn: each(normal, |axis| _mm256_andnot_ps(axis, all(-0.0))),
                edge: _mm256_xor_ps(all(-0.0), splat(at + 0x30)),
            }
        }
    }

    #[inline(always)]
    pub(super) fn hides(&self, boxes: &Boxes) -> __m256 {
        let corner: Lanes = std::array::from_fn(|i| unsafe {
            _mm256_add_ps(
                boxes.center[i],
                _mm256_xor_ps(boxes.extent[i], self.turn[i]),
            )
        });
        unsafe {
            let far = _mm256_mul_ps(corner[1], self.normal[1]);
            let far = _mm256_fmadd_ps(corner[0], self.normal[0], far);
            let far = _mm256_fmadd_ps(corner[2], self.normal[2], far);
            _mm256_cmp_ps::<_CMP_LT_OS>(self.edge, far)
        }
    }
}

impl Lamp {
    pub(super) unsafe fn of(view: usize, blended: bool) -> Option<Self> {
        unsafe {
            let flags = read::<u64>(view + FLAGS);
            let sides = read::<u32>(view + EDGES) as usize;
            let known = flags & APART == 0 && !(blended && flags & BLENDED != 0) && sides <= SIDES;
            known.then(|| Self {
                id: read::<u32>(view + VIEW_ID) & 63,
                shaped: flags & SHAPED != 0,
                near: (flags & ROUND != 0).then(|| Ball::read(view + NEAR)),
                limit: (flags & LIMITED != 0).then(|| Ball::read(view + REACH)),
                planes: view + PLANES,
                sides,
            })
        }
    }

    #[inline(always)]
    pub(super) const fn sifted(&self) -> bool {
        self.limit.is_some() || self.shaped
    }

    unsafe fn misses(&self, space: &Space) -> bool {
        let far = self.near.as_ref().is_none_or(|near| near.misses(space));
        let beside = || {
            !self.shaped || (0..self.sides).any(|i| unsafe { space.beside(self.planes + i * 0x40) })
        };
        self.limit.as_ref().is_some_and(|limit| limit.misses(space)) || far && beside()
    }

    #[inline(always)]
    pub(super) unsafe fn hides(&self, boxes: &Boxes) -> __m256 {
        unsafe {
            let past = self.limit.as_ref().map_or(none(), |limit| {
                _mm256_cmp_ps::<_CMP_NLE_US>(limit.away(boxes), limit.reach)
            });
            if full(past) {
                return past;
            }
            let mut shown = none();
            if self.shaped {
                let hidden = (0..self.sides).fold(none(), |hidden, i| {
                    or(hidden, Plane::read(self.planes + i * 0x40).hides(boxes))
                });
                shown = _mm256_xor_ps(hidden, every());
            }
            if let Some(near) = &self.near {
                let close = _mm256_cmp_ps::<_CMP_LE_OS>(near.away(boxes), near.reach);
                shown = or(shown, close);
            }
            or(past, _mm256_xor_ps(shown, every()))
        }
    }
}

impl Boxes {
    #[inline(always)]
    pub(super) unsafe fn of(rows: &Rows, at: usize) -> Self {
        unsafe {
            Self {
                center: each(rows.center, |row| _mm256_loadu_ps(row.add(at))),
                extent: each(rows.extent, |row| _mm256_loadu_ps(row.add(at))),
            }
        }
    }

    unsafe fn first(rows: &Rows, at: usize, count: usize) -> Self {
        let part = |row: *const f32| unsafe {
            let lanes: [f32; 8] = std::array::from_fn(|i| row.add(at + i.min(count - 1)).read());
            _mm256_loadu_ps(lanes.as_ptr())
        };
        Self {
            center: each(rows.center, part),
            extent: each(rows.extent, part),
        }
    }
}

impl Space {
    unsafe fn of(rows: &Rows, count: usize) -> Self {
        unsafe {
            let mut low = [all(f32::INFINITY); 3];
            let mut high = [all(f32::NEG_INFINITY); 3];
            let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            for at in (0..count).step_by(8) {
                let boxes = Boxes::of(rows, at);
                let live = _mm256_cmpgt_epi32(_mm256_set1_epi32((count - at) as i32), lanes);
                let live = _mm256_castsi256_ps(live);
                for i in 0..3 {
                    let extent = absolute(boxes.extent[i]);
                    let from = _mm256_sub_ps(boxes.center[i], extent);
                    let to = _mm256_add_ps(boxes.center[i], extent);
                    low[i] = _mm256_blendv_ps(low[i], _mm256_min_ps(low[i], from), live);
                    high[i] = _mm256_blendv_ps(high[i], _mm256_max_ps(high[i], to), live);
                }
            }
            let turn = |value: __m256| {
                let other = _mm256_permute2f128_ps::<1>(value, value);
                (value, other)
            };
            let least = |value: __m256| {
                let (a, b) = turn(value);
                let value = _mm256_min_ps(a, b);
                let value = _mm256_min_ps(value, _mm256_permute_ps::<0x4e>(value));
                _mm256_min_ps(value, _mm256_permute_ps::<0xb1>(value))
            };
            let most = |value: __m256| {
                let (a, b) = turn(value);
                let value = _mm256_max_ps(a, b);
                let value = _mm256_max_ps(value, _mm256_permute_ps::<0x4e>(value));
                _mm256_max_ps(value, _mm256_permute_ps::<0xb1>(value))
            };
            Self {
                low: each(low, least),
                high: each(high, most),
            }
        }
    }

    #[inline(always)]
    unsafe fn beside(&self, plane: usize) -> bool {
        unsafe {
            let part = |i: usize| read::<f32>(plane + i * 0x10);
            let (mut away, mut size) = (part(3), part(3).abs());
            for i in 0..3 {
                let axis = part(i);
                let low = axis * _mm256_cvtss_f32(self.low[i]);
                let high = axis * _mm256_cvtss_f32(self.high[i]);
                away += low.min(high);
                size += low.abs().max(high.abs());
            }
            away > size * 1e-5
        }
    }
}

impl Sun {
    unsafe fn of(view: usize, world: usize) -> Option<Self> {
        unsafe {
            let flags = read::<u64>(view + FLAGS);
            let sides = read::<u32>(world + SUN_SIDES) as usize;
            let known = flags & CASCADED != 0
                && flags & (1 << 2) == 0
                && flags >> 45 & 1 == 0
                && sides <= 16
                && read::<u8>(world + SUN_KEPT) == 0
                && read::<u8>(world + SUN_PLAIN) != 0;
            if !known {
                return None;
            }
            let at = |at: usize| world + at;
            let lanes = |from: usize| each([0, 4, 8], |axis| splat(at(from + axis)));
            let steps = |from: usize| each([0, 4, 8, 0xc], |step| splat(at(from + step)));
            let axes = each([0x2_79f0, 0x2_7a00, 0x2_7a10], lanes);
            let radius = steps(0x2_7c20);
            let ratio = steps(0x2_7f50);
            let marks = |from: usize| each([0, 4, 8, 0xc], |step| read::<i32>(at(from + step)));
            let corner = |by: usize, reach: usize| (lanes(by), lanes(reach));
            Some(Self {
                id: read::<u32>(view + VIEW_ID) & 63,
                sides: at(SUN),
                count: sides,
                axes,
                steep: each(axes, |axis| each(axis, absolute)),
                place: [steps(0x2_7bf0), steps(0x2_7c00)],
                depth: steps(0x2_7ce0),
                radius,
                inner: std::array::from_fn(|i| _mm256_mul_ps(radius[i], ratio[i])),
                range: steps(0x2_7cd0),
                used: each([0, 4, 8, 0xc], |step| {
                    read::<f32>(at(0x2_7c20 + step)) != 0.0
                }),
                prior: each(marks(0x2_7cf0), |mark| mark != 0),
                corners: [
                    corner(0x2_7c30, 0x2_7c60),
                    corner(0x2_7c40, 0x2_7c70),
                    corner(0x2_7c50, 0x2_7c80),
                ],
                split: read::<u8>(at(SUN_SPLIT)) != 0,
                any: read::<u8>(at(SUN_NEAR)) != 1,
                few: match read::<u8>(at(SUN_FEW)) & 1 {
                    0 => [false; 4],
                    _ => [false, false, false, true],
                },
                eye: lanes(0x2_79c0),
                scale: splat(at(0x2_79dc)),
            })
        }
    }
}

impl Sun {
    unsafe fn misses(&self, space: &Space) -> bool {
        (0..self.count).any(|i| unsafe { space.beside(self.side(i)) })
    }

    #[inline(always)]
    const fn side(&self, i: usize) -> usize {
        self.sides + (i >> 2) * 0x40 + (i & 3) * 4
    }

    #[inline(always)]
    unsafe fn hides(&self, rows: &Rows, at: usize, boxes: &Boxes) -> __m256 {
        unsafe {
            let hidden = (0..self.count).fold(none(), |hidden, i| {
                or(hidden, Plane::read(self.side(i)).hides(boxes))
            });
            if full(hidden) {
                return hidden;
            }
            let (center, extent) = (&boxes.center, &boxes.extent);
            let ids = _mm256_loadu_si256(rows.ids.add(at).cast());
            let kept = _mm256_castsi256_ps(_mm256_slli_epi32::<29>(ids));
            let size = sum(|i| _mm256_mul_ps(extent[i], extent[i]));
            let away: Lanes = std::array::from_fn(|i| _mm256_sub_ps(self.eye[i], center[i]));
            let away = sum(|i| _mm256_mul_ps(away[i], away[i]));
            let near = _mm256_cmp_ps::<_CMP_LE_OS>(_mm256_mul_ps(away, self.scale), size);
            let near = or(
                near,
                _mm256_castsi256_ps(_mm256_srai_epi32::<31>(_mm256_castps_si256(kept))),
            );
            let near = if self.any { every() } else { near };
            let place = each(self.axes.each_ref(), |axis| along(axis, center));
            let half = each(self.steep.each_ref(), |axis| {
                sum(|i| _mm256_mul_ps(extent[i], axis[i]))
            });
            let less = each(half, |half| _mm256_xor_ps(half, all(-0.0)));
            let reach: [__m256; 3] = std::array::from_fn(|k| {
                let by = &self.corners[k].1;
                sum(|i| _mm256_mul_ps(extent[i], by[i]))
            });
            let mut covered = none();
            let mut shown = none();
            for step in 0..4 {
                let x = _mm256_sub_ps(self.place[0][step], place[0]);
                let y = _mm256_sub_ps(self.place[1][step], place[1]);
                let z = _mm256_sub_ps(self.depth[step], place[2]);
                let (wide, tall, deep) = (absolute(x), absolute(y), absolute(z));
                let radius = self.radius[step];
                if self.used[step] {
                    let at_most = |a: __m256, b: __m256| _mm256_cmp_ps::<_CMP_LE_OS>(a, b);
                    let mut seen = and(
                        at_most(_mm256_sub_ps(wide, radius), half[0]),
                        at_most(_mm256_sub_ps(tall, radius), half[1]),
                    );
                    for (k, reach) in reach.iter().enumerate() {
                        let by = &self.corners[k].0;
                        let lean = _mm256_mul_ps(by[0], x);
                        let lean = absolute(_mm256_fmadd_ps(y, by[1], lean));
                        let lean = _mm256_fnmadd_ps(radius, by[2], lean);
                        seen = and(seen, at_most(lean, *reach));
                    }
                    if self.prior[step] {
                        seen = _mm256_andnot_ps(covered, seen);
                    }
                    if !self.few[step] {
                        seen = and(seen, near);
                    }
                    shown = or(shown, seen);
                }
                if step != 0 || !self.split {
                    let inner = self.inner[step];
                    let inside = |a: __m256, b: __m256| _mm256_cmp_ps::<_CMP_LE_OS>(a, b);
                    let within = and(
                        inside(_mm256_sub_ps(wide, inner), less[0]),
                        inside(_mm256_sub_ps(tall, inner), less[1]),
                    );
                    let within = and(
                        within,
                        inside(_mm256_sub_ps(deep, self.range[step]), less[2]),
                    );
                    covered = or(covered, within);
                }
            }
            or(hidden, _mm256_xor_ps(shown, every()))
        }
    }
}

struct Gone {
    whole: u64,
    halves: [__m256i; 2],
}

impl Gone {
    #[inline(always)]
    fn add(&mut self, id: u32, hidden: __m256) -> bool {
        unsafe {
            if full(hidden) {
                self.whole |= 1 << id;
                return false;
            }
            let bit = _mm256_set1_epi64x(1i64 << id);
            let hidden = _mm256_castps_si256(hidden);
            let add = |half: __m256i, lanes: __m128i| {
                _mm256_or_si256(half, _mm256_and_si256(_mm256_cvtepi32_epi64(lanes), bit))
            };
            self.halves = [
                add(self.halves[0], _mm256_castsi256_si128(hidden)),
                add(self.halves[1], _mm256_extracti128_si256::<1>(hidden)),
            ];
            true
        }
    }

    #[inline(always)]
    unsafe fn put(&self, rows: &Rows, at: usize, count: usize) {
        unsafe {
            let whole = _mm256_set1_epi64x(self.whole as i64);
            for (i, &half) in self.halves.iter().enumerate() {
                if at + i * 4 < count {
                    let to = rows.hidden.add(at + i * 4).cast::<__m256i>();
                    let old = _mm256_loadu_si256(to);
                    _mm256_storeu_si256(to, _mm256_or_si256(old, _mm256_or_si256(half, whole)));
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Left {
    context: usize,
    known: u64,
    groups: [u64; IDS],
}

thread_local! {
    static LEFT: UnsafeCell<Left> = const {
        UnsafeCell::new(Left {
            context: 0,
            known: 0,
            groups: [0; IDS],
        })
    };
}

pub(super) fn left(context: usize, id: u32) -> Option<u64> {
    LEFT.with(|left| {
        let left = unsafe { &*left.get() };
        (left.context == context && left.known >> id & 1 != 0).then(|| left.groups[id as usize])
    })
}

#[repr(C, align(32))]
struct Limits {
    center: [[f32; VIEWS]; 3],
    reach: [f32; VIEWS],
    slack: [f32; VIEWS],
}

struct Walls {
    normal: [[MaybeUninit<Chunk>; CHUNKS]; 3],
    edge: [MaybeUninit<Chunk>; CHUNKS],
    fine: [MaybeUninit<Chunk>; CHUNKS],
}

type Chunk = [__m256; SIDES];

struct Group {
    low: Lanes,
    high: Lanes,
    size: __m256,
}

impl Group {
    #[inline(always)]
    fn of(boxes: &Boxes) -> Self {
        unsafe {
            let mut group = Self {
                low: [none(); 3],
                high: [none(); 3],
                size: none(),
            };
            for i in 0..3 {
                let extent = absolute(boxes.extent[i]);
                let from = _mm256_sub_ps(boxes.center[i], extent);
                let to = _mm256_add_ps(boxes.center[i], extent);
                group.low[i] = spread(from, |a, b| _mm256_min_ps(a, b));
                group.high[i] = spread(to, |a, b| _mm256_max_ps(a, b));
                let size = _mm256_max_ps(absolute(group.low[i]), absolute(group.high[i]));
                group.size = _mm256_max_ps(group.size, size);
            }
            group
        }
    }
}

impl Group {
    fn whole(space: &Space) -> Self {
        let size = (0..3).fold(none(), |size, i| unsafe {
            let far = _mm256_max_ps(absolute(space.low[i]), absolute(space.high[i]));
            _mm256_max_ps(size, far)
        });
        Self {
            low: space.low,
            high: space.high,
            size,
        }
    }
}

impl Walls {
    const fn new() -> Self {
        Self {
            normal: [const { [const { MaybeUninit::uninit() }; CHUNKS] }; 3],
            edge: [const { MaybeUninit::uninit() }; CHUNKS],
            fine: [const { MaybeUninit::uninit() }; CHUNKS],
        }
    }

    unsafe fn set(&mut self, i: usize, lamp: &Lamp) {
        unsafe {
            let (chunk, lane) = (i / 8, i % 8);
            if lane == 0 {
                for part in &mut self.normal {
                    part[chunk].write([none(); SIDES]);
                }
                self.edge[chunk].write([none(); SIDES]);
                self.fine[chunk].write([none(); SIDES]);
            }
            if !lamp.shaped || lamp.near.is_some() {
                return;
            }
            let put = |to: &mut MaybeUninit<Chunk>, side: usize, value: f32| {
                to.as_mut_ptr()
                    .cast::<f32>()
                    .add(side * 8 + lane)
                    .write(value);
            };
            for side in 0..lamp.sides {
                let part = |axis: usize| read::<f32>(lamp.planes + side * 0x40 + axis * 0x10);
                let normal = [part(0), part(1), part(2)];
                for (to, axis) in self.normal.iter_mut().zip(normal) {
                    put(&mut to[chunk], side, axis);
                }
                let steep: f32 = each(normal, f32::abs).iter().sum();
                put(&mut self.edge[chunk], side, part(3) - part(3).abs() * FINE);
                put(&mut self.fine[chunk], side, steep * FINE);
            }
        }
    }

    #[inline(always)]
    unsafe fn beyond(&self, group: &Group, count: usize, sides: usize) -> u64 {
        unsafe {
            (0..count.div_ceil(8)).fold(0, |beyond, chunk| {
                let normal = each(self.normal.each_ref(), |part| part[chunk].assume_init_ref());
                let edge = self.edge[chunk].assume_init_ref();
                let fine = self.fine[chunk].assume_init_ref();
                let out = (0..sides).fold(none(), |out, side| {
                    let near =
                        |i: usize| _mm256_blendv_ps(group.low[i], group.high[i], normal[i][side]);
                    let away = _mm256_fmadd_ps(normal[0][side], near(0), edge[side]);
                    let away = _mm256_fmadd_ps(normal[1][side], near(1), away);
                    let away = _mm256_fmadd_ps(normal[2][side], near(2), away);
                    let least = _mm256_mul_ps(fine[side], group.size);
                    or(out, _mm256_cmp_ps::<_CMP_GT_OQ>(away, least))
                });
                beyond | (_mm256_movemask_ps(out) as u64) << (chunk * 8)
            })
        }
    }
}

impl Limits {
    fn set(&mut self, i: usize, ball: &Ball) {
        let first = |lanes: __m256| unsafe { _mm256_cvtss_f32(lanes) };
        let center = each(ball.center, first);
        for (to, axis) in self.center.iter_mut().zip(center) {
            to[i] = axis;
        }
        self.reach[i] = first(ball.reach) * (1.0 + SLACK);
        self.slack[i] = center
            .into_iter()
            .fold(0.0, |most: f32, axis| most.max(axis.abs()))
            * FINE;
    }

    #[inline(always)]
    unsafe fn past(&self, group: &Group, count: usize) -> u64 {
        unsafe {
            let (low, high) = (&group.low, &group.high);
            let size = _mm256_mul_ps(group.size, all(FINE));
            let mut past = 0;
            for at in (0..count).step_by(8) {
                let part = |from: &[f32; VIEWS]| _mm256_load_ps(from.as_ptr().add(at));
                let slack = _mm256_add_ps(size, part(&self.slack));
                let gap = |i: usize| {
                    let center = part(&self.center[i]);
                    let gap = _mm256_max_ps(
                        _mm256_sub_ps(low[i], center),
                        _mm256_sub_ps(center, high[i]),
                    );
                    _mm256_max_ps(_mm256_sub_ps(gap, slack), none())
                };
                let (x, y, z) = (gap(0), gap(1), gap(2));
                let away = _mm256_mul_ps(x, x);
                let away = _mm256_fmadd_ps(y, y, away);
                let away = _mm256_fmadd_ps(z, z, away);
                let far = _mm256_cmp_ps::<_CMP_GT_OQ>(away, part(&self.reach));
                past |= (_mm256_movemask_ps(far) as u64) << at;
            }
            past
        }
    }
}

#[inline(always)]
fn spread(value: __m256, of: impl Fn(__m256, __m256) -> __m256) -> __m256 {
    unsafe {
        let value = of(value, _mm256_permute2f128_ps::<1>(value, value));
        let value = of(value, _mm256_permute_ps::<0x4e>(value));
        of(value, _mm256_permute_ps::<0xb1>(value))
    }
}

pub(super) unsafe fn sift(context: usize, rows: &Rows, count: usize) {
    LEFT.with(|left| unsafe {
        let left = &mut *left.get();
        left.context = 0;
        if count != 0 && count <= GROUPS * 8 {
            filter(context, rows, count, left);
            left.context = context;
        }
    });
}

unsafe fn filter(context: usize, rows: &Rows, count: usize, left: &mut Left) {
    unsafe {
        let world = read::<usize>(context);
        let blended = read::<u32>(context + 0x264) & 1 != 0;
        let views = read::<u32>(context + 0x1d0) as usize;
        let space = Space::of(rows, count);
        let mut lamps = [const { MaybeUninit::<Lamp>::uninit() }; VIEWS];
        let mut limits = Limits {
            center: [[0.0; VIEWS]; 3],
            reach: [f32::INFINITY; VIEWS],
            slack: [0.0; VIEWS],
        };
        let mut walls = Walls::new();
        let (mut ids, mut sides) = (0u64, 0);
        let (mut lit, mut whole, mut sun) = (0, 0, None::<Sun>);
        left.known = 0;
        for i in 0..views.min(VIEWS) {
            let view = read::<usize>(context + 0x10 + i * 8);
            if let Some(lamp) = Lamp::of(view, blended) {
                if !lamp.sifted() {
                    continue;
                }
                left.known |= 1 << lamp.id;
                left.groups[lamp.id as usize] = 0;
                if lamp.near.is_some() && lamp.misses(&space) {
                    whole |= 1 << lamp.id;
                } else if ids >> lamp.id != 0 {
                    left.known &= !(1 << lamp.id);
                } else {
                    if let Some(limit) = &lamp.limit {
                        limits.set(lit, limit);
                    }
                    walls.set(lit, &lamp);
                    ids |= 1 << lamp.id;
                    sides = sides.max(lamp.sides);
                    lamps[lit].write(lamp);
                    lit += 1;
                }
            } else if let Some(found) = Sun::of(view, world) {
                left.known |= 1 << found.id;
                left.groups[found.id as usize] = 0;
                if found.misses(&space) {
                    whole |= 1 << found.id;
                } else if let Some(other) = sun.replace(found) {
                    left.known &= !(1 << other.id);
                }
            }
        }
        if whole == 0 && lit == 0 && sun.is_none() {
            return;
        }
        let block = Group::whole(&space);
        let out = limits.past(&block, lit) | walls.beyond(&block, lit, sides);
        let listed = ((1u64 << lit) - 1) & !out;
        whole |= ids & !_pdep_u64(listed, ids);
        for at in (0..count).step_by(8) {
            let mut gone = Gone {
                whole,
                halves: [_mm256_setzero_si256(); 2],
            };
            let boxes = Boxes::of(rows, at);
            let ended = (count - at < 8).then(|| Boxes::first(rows, at, count - at));
            let group = Group::of(ended.as_ref().unwrap_or(&boxes));
            let past = limits.past(&group, lit) | walls.beyond(&group, lit, sides);
            let mut near = !past & listed;
            gone.whole |= ids & !_pdep_u64(near, ids);
            while near != 0 {
                let lamp = lamps[near.trailing_zeros() as usize].assume_init_ref();
                near &= near - 1;
                if gone.add(lamp.id, lamp.hides(&boxes)) {
                    left.groups[lamp.id as usize] |= 1 << (at / 8);
                }
            }
            if let Some(sun) = &sun
                && gone.add(sun.id, sun.hides(rows, at, &boxes))
            {
                left.groups[sun.id as usize] |= 1 << (at / 8);
            }
            gone.put(rows, at, count);
        }
    }
}

pub(super) unsafe fn closed(rows: &Rows, count: usize, bit: u64) -> bool {
    unsafe {
        let whole = count & !3;
        let wanted = _mm256_set1_epi64x(bit as i64);
        (0..whole).step_by(4).all(|at| {
            let row = _mm256_loadu_si256(rows.hidden.add(at).cast());
            _mm256_testc_si256(row, wanted) != 0
        }) && (whole..count).all(|at| rows.hidden.add(at).read() & bit != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_answered_as_empty_has_every_object_hidden() {
        if !is_x86_feature_detected!("fma") || !is_x86_feature_detected!("avx2") {
            return;
        }
        // Two sun views of one block, whose cascades reach none of its objects.
        let mut world = vec![0u64; 0x2_8000 / 8];
        let world_at = world.as_mut_ptr() as usize;
        let views = [3u64, 9].map(|id| {
            let mut view = vec![0u64; 0x800 / 8];
            view[FLAGS / 8] = CASCADED;
            view[VIEW_ID / 8] = id;
            view
        });
        let mut context = [0u64; 0x280 / 8];
        context[0] = world_at as u64;
        context[2] = views[0].as_ptr() as u64;
        context[3] = views[1].as_ptr() as u64;
        context[0x1d0 / 8] = 2;
        let context = context.as_ptr() as usize;

        let count = 11;
        let ones = [1.0f32; 16];
        let ids = [0u32; 16];
        let mut hidden = [0u64; 16];
        // SAFETY: the columns not set here are not read by the filter.
        let mut rows = unsafe { std::mem::zeroed::<Rows>() };
        rows.center = [ones.as_ptr(); 3];
        rows.extent = [ones.as_ptr(); 3];
        rows.ids = ids.as_ptr();
        rows.hidden = hidden.as_mut_ptr();
        // SAFETY: made up title memory that spans every field the filter reads.
        unsafe {
            ((world_at + SUN_PLAIN) as *mut u8).write(1);
            sift(context, &rows, count);
        }
        let empty = |id: u32| left(context, id) == Some(0);
        let shown = |id: u32| hidden[..count].iter().any(|row| row >> id & 1 == 0);
        assert!(
            !(empty(3) && shown(3)),
            "objects of the first sun view are never tested"
        );
        assert!(empty(9) && !shown(9));
        assert_eq!(left(context, 3), None);
    }
}
