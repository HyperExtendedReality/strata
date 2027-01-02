use super::emit::MirrorZone;
use super::plain::{BLOCK, FLAGS, Filter, LISTS, bits, hide, shown};
use super::sift::{Ball, Boxes};
use super::{Rows, VIEW_ID, base, each, read};
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::cmp::Ordering;

const ARCTANGENT: usize = 0x679_4620;
const LEAST_TALL: usize = 0x855_0ab0;
const LEAST_AWAY: usize = 0x855_0ac0;
const LEAST_WIDE: usize = 0x855_0ac4;

const BLOCK_EYE: usize = 0x240;
const SPREAD: usize = 0x250;
const NEARS: usize = 0x72c;
const FARS: usize = 0x730;
const TIERS: usize = 0x726;
const REACHES: usize = 0x764;
const ANGLES: usize = 0x7a0;
const EYE: usize = 0x610;
const NEAR: usize = 0x580;

const IDLE: u64 = 1 << 3 | 1 << 4 | 1 << 7;
const WANTED: u64 = 1 << 1 | 1 << 12 | 1 << 13 | 1 << 18 | 1 << 40 | 1 << 41 | 1 << 44;
const CHANNELS: u32 = 1 << 2;
const APART: u32 = 1 << 11;
const OPEN: u32 = 1 << 12;
const RANGED: u32 = 1 << 13;

const TIER: i32 = 0x70_0000;
const CLASS: i32 = 0xf_0000;
const GROUP: i32 = 0x3800_0000;
const TAGS: i32 = 0x07ff_f000;
const PLAIN: i32 = 0x7fff_ffff;
const DEGREES: f32 = 57.295_776;
const AROUND: f32 = 6.283_185_5;
const SURE: f64 = 1e-4;

type Arctangent = unsafe extern "win64" fn(f32, f32) -> f32;

struct Slopes {
    angles: [u32; 16],
    low: [f32; 16],
    high: [f32; 16],
}

thread_local! {
    static SLOPES: UnsafeCell<Slopes> = const {
        UnsafeCell::new(Slopes {
            angles: [0; 16],
            low: [0.0; 16],
            high: [f32::INFINITY; 16],
        })
    };
}

struct Distant {
    view: usize,
    block: u32,
    channels: __m256i,
    eye: [__m256; 3],
    from: [__m256; 3],
    near: Ball,
    around: __m256,
    nears: __m256,
    fars: __m256,
    always: __m256i,
    tall: __m256,
    wide: __m256,
    away: __m256,
    zone: MirrorZone,
}

#[inline(always)]
fn all(value: f32) -> __m256 {
    unsafe { _mm256_set1_ps(value) }
}

#[inline(always)]
fn is(value: __m256i, mask: i32, wanted: i32) -> __m256i {
    unsafe {
        let part = _mm256_and_si256(value, _mm256_set1_epi32(mask));
        _mm256_cmpeq_epi32(part, _mm256_set1_epi32(wanted))
    }
}

#[inline(always)]
fn either(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_or_si256(a, b) }
}

#[inline(always)]
fn past(a: __m256, b: __m256) -> __m256 {
    unsafe { _mm256_cmp_ps::<_CMP_NLE_US>(a, b) }
}

#[inline(always)]
fn square(at: [__m256; 3]) -> __m256 {
    unsafe {
        let sum = _mm256_mul_ps(at[0], at[0]);
        let sum = _mm256_fmadd_ps(at[1], at[1], sum);
        _mm256_fmadd_ps(at[2], at[2], sum)
    }
}

#[inline(always)]
unsafe fn pick(table: *const f32, index: __m256i) -> __m256 {
    unsafe {
        let low = _mm256_permutevar8x32_ps(_mm256_loadu_ps(table), index);
        let high = _mm256_permutevar8x32_ps(_mm256_loadu_ps(table.add(8)), index);
        let upper = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(index));
        _mm256_blendv_ps(low, high, upper)
    }
}

#[inline(always)]
fn topmost(tags: __m256i) -> __m256i {
    unsafe {
        let class = _mm256_and_si256(tags, _mm256_set1_epi32(TAGS));
        let class = _mm256_cvtepi32_ps(_mm256_srli_epi32::<12>(class));
        let index = _mm256_srli_epi32::<23>(_mm256_castps_si256(class));
        _mm256_sub_epi32(index, _mm256_set1_epi32(127))
    }
}

#[inline(always)]
fn length(square: __m256) -> __m256 {
    unsafe {
        let half = all(-0.5);
        let near = _mm256_rsqrt_ps(square);
        let off = _mm256_mul_ps(_mm256_mul_ps(near, near), square);
        let off = _mm256_fmsub_ps(off, half, half);
        let near = _mm256_fmadd_ps(off, near, near);
        let some = _mm256_cmp_ps::<_CMP_LE_OS>(all(f32::MIN_POSITIVE), square);
        _mm256_and_ps(some, _mm256_mul_ps(near, square))
    }
}

impl Slopes {
    #[inline(always)]
    unsafe fn learn(&mut self, view: usize) {
        let angles = unsafe { read::<[u32; 16]>(view + ANGLES) };
        if angles != self.angles {
            self.angles = angles;
            for (i, angle) in each(angles, f32::from_bits).into_iter().enumerate() {
                let sure = angle > 0.001 && angle < 89.0;
                let slope = f64::from(angle).to_radians().tan();
                self.low[i] = if sure {
                    (slope * (1.0 - SURE)) as f32
                } else {
                    0.0
                };
                self.high[i] = if sure {
                    (slope * (1.0 + SURE)) as f32
                } else {
                    f32::INFINITY
                };
            }
        }
    }
}

unsafe fn narrow(size: f32, away: f32, least: f32) -> bool {
    unsafe {
        let arctangent = read::<usize>(base() + ARCTANGENT);
        let arctangent = std::mem::transmute::<usize, Arctangent>(arctangent);
        let turn = if 0.0 <= size { 0.0 } else { AROUND };
        least >= (arctangent(size, away) + turn) * DEGREES
    }
}

impl Distant {
    unsafe fn of(context: usize, view: usize, block: u32, channels: u32, tall: f32) -> Self {
        unsafe {
            let part = |at: usize, tier: usize| read::<f32>(view + at + tier.min(6) * 8);
            let row = |at: usize| std::array::from_fn::<f32, 8, _>(|tier| part(at, tier));
            let tiers = i32::from(read::<u8>(view + TIERS)) << 23;
            let always = tiers == 0x7f80_0000 || tiers < 0x4000_0000;
            let away = read::<f32>(base() + LEAST_AWAY);
            let eye = |at: usize| each(read::<[f32; 3]>(at), all);
            let bit = 1u64 << (read::<u8>(view + VIEW_ID) & 63);
            let zone = if bit & MirrorZone::mirror_view_bit() != 0 {
                MirrorZone::now()
            } else {
                MirrorZone::inactive()
            };
            Self {
                view,
                block,
                channels: _mm256_set1_epi32(channels as i32),
                eye: eye(context + BLOCK_EYE),
                from: eye(view + EYE),
                near: Ball::read(view + NEAR),
                around: all(read(view + NEAR + 0x30)),
                nears: _mm256_loadu_ps(row(NEARS).as_ptr()),
                fars: _mm256_loadu_ps(row(FARS).as_ptr()),
                always: _mm256_set1_epi32(-i32::from(always)),
                tall: all(tall),
                wide: all(read(base() + LEAST_WIDE)),
                away: all(away * away),
                zone,
            }
        }
    }

    #[inline(always)]
    unsafe fn protected(&self, boxes: &Boxes, radius: __m256) -> __m256i {
        if !self.zone.active {
            return unsafe { _mm256_setzero_si256() };
        }
        unsafe {
            let dx = _mm256_sub_ps(boxes.center[0], all(self.zone.origin[0]));
            let dy = _mm256_sub_ps(boxes.center[1], all(self.zone.origin[1]));
            let dz = _mm256_sub_ps(boxes.center[2], all(self.zone.origin[2]));
            let h2 = _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx));
            let d2 = _mm256_fmadd_ps(dz, dz, h2);
            let g = _mm256_add_ps(all(self.zone.globe_m), radius);
            let mut keep = _mm256_cmp_ps::<_CMP_LE_OS>(d2, _mm256_mul_ps(g, g));
            if self.zone.has_rear {
                let c = _mm256_add_ps(all(self.zone.cone_m), radius);
                let within_cone_r = _mm256_cmp_ps::<_CMP_LE_OS>(d2, _mm256_mul_ps(c, c));
                let dot = _mm256_fmadd_ps(
                    dy,
                    all(self.zone.rear_xy[1]),
                    _mm256_mul_ps(dx, all(self.zone.rear_xy[0])),
                );
                let r_sin = _mm256_mul_ps(radius, all(self.zone.cone_sin));
                let behind =
                    _mm256_cmp_ps::<_CMP_GE_OS>(_mm256_add_ps(dot, r_sin), _mm256_setzero_ps());
                let cos_sq = all(self.zone.cone_cos * self.zone.cone_cos);
                let rhs = _mm256_fmadd_ps(
                    _mm256_add_ps(dot, _mm256_add_ps(r_sin, r_sin)),
                    dot,
                    _mm256_mul_ps(radius, radius),
                );
                let in_angle = _mm256_cmp_ps::<_CMP_GE_OS>(rhs, _mm256_mul_ps(h2, cos_sq));
                let in_cone = _mm256_and_ps(within_cone_r, _mm256_and_ps(behind, in_angle));
                keep = _mm256_or_ps(keep, in_cone);
            }
            _mm256_castps_si256(keep)
        }
    }

    #[inline(always)]
    unsafe fn ranged(
        &self,
        shapes: __m256i,
        tags: __m256i,
        ids: __m256i,
        boxes: &Boxes,
        radius: __m256,
        protected: __m256i,
    ) -> __m256i {
        unsafe {
            let zero = _mm256_setzero_ps();
            let tier = _mm256_and_si256(_mm256_srli_epi32::<20>(shapes), _mm256_set1_epi32(7));
            let near = _mm256_permutevar8x32_ps(self.nears, tier);
            let far = _mm256_permutevar8x32_ps(self.fars, tier);
            let raw_away = square(std::array::from_fn(|i| {
                _mm256_sub_ps(boxes.center[i], self.eye[i])
            }));
            let away = _mm256_blendv_ps(
                raw_away,
                _mm256_mul_ps(raw_away, all(self.zone.away_scale_sq)),
                _mm256_castsi256_ps(protected),
            );
            let reach = _mm256_add_ps(far, radius);
            let least = _mm256_sub_ps(near, radius);
            let unset = _mm256_or_ps(past(zero, near), past(zero, far));
            let within = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LE_OS>(raw_away, _mm256_mul_ps(least, least)),
                _mm256_cmp_ps::<_CMP_LE_OS>(zero, least),
            );
            let out = _mm256_or_ps(unset, past(away, _mm256_mul_ps(reach, reach)));
            let out = _mm256_castps_si256(_mm256_or_ps(out, within));
            let judged = either(is(shapes, TIER, 0), is(shapes, TIER, 0x50_0000));
            let apart = _mm256_andnot_si256(judged, is(shapes, CLASS, 0x4_0000));
            let fixed = _mm256_andnot_si256(self.always, is(shapes, CLASS, 0x9_0000));
            let out = _mm256_and_si256(out, is(ids, 0x4000, 0));
            let out = _mm256_andnot_si256(fixed, out);
            let reach = pick((self.view + REACHES) as *const f32, topmost(tags));
            let reach = _mm256_add_ps(reach, radius);
            let beyond = past(away, _mm256_mul_ps(reach, reach));
            _mm256_andnot_si256(apart, either(out, _mm256_castps_si256(beyond)))
        }
    }

    #[inline(always)]
    unsafe fn far(&self, shapes: __m256i, tags: __m256i, boxes: &Boxes, radius: __m256) -> __m256i {
        unsafe {
            let far = past(self.near.away(boxes), self.near.reach);
            let away = square(std::array::from_fn(|i| {
                _mm256_sub_ps(boxes.center[i], self.near.center[i])
            }));
            let reach = _mm256_add_ps(radius, self.around);
            let round = past(away, _mm256_mul_ps(reach, reach));
            let fourth = _mm256_castsi256_ps(is(shapes, TIER, 0x40_0000));
            let far = _mm256_blendv_ps(far, round, fourth);
            let kept = _mm256_and_si256(tags, _mm256_set1_epi32(0x0401_e000));
            let kept = _mm256_cmpgt_epi32(kept, _mm256_setzero_si256());
            let kept = either(kept, is(tags, GROUP, 0x2000_0000));
            let kept = either(kept, is(tags, GROUP, 0x1800_0000));
            let least = _mm256_andnot_ps(_mm256_castsi256_ps(kept), self.tall);
            let tall = _mm256_add_ps(boxes.extent[2], boxes.extent[2]);
            let low = _mm256_cmp_ps::<_CMP_LT_OS>(tall, least);
            _mm256_castps_si256(_mm256_or_ps(far, low))
        }
    }

    #[inline(always)]
    unsafe fn slight(
        &self,
        tags: __m256i,
        boxes: &Boxes,
        gap: __m256,
        size: __m256,
        ranged: bool,
    ) -> __m256i {
        unsafe {
            let away = if ranged {
                gap
            } else {
                let off: [__m256; 3] =
                    std::array::from_fn(|i| _mm256_sub_ps(self.from[2 - i], boxes.center[2 - i]));
                square(off)
            };
            let small = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OS>(size, self.wide),
                _mm256_cmp_ps::<_CMP_LT_OS>(self.away, away),
            );
            _mm256_and_si256(is(tags, GROUP, 0x1000_0000), _mm256_castps_si256(small))
        }
    }
}

pub(super) unsafe fn test(
    context: usize,
    rows: &Rows,
    count: usize,
    view: usize,
    channels: u32,
) -> bool {
    unsafe {
        let flags = read::<u64>(view + FLAGS);
        let block = read::<u32>(context + BLOCK);
        let known = flags & !IDLE == WANTED
            && block & APART == 0
            && read::<usize>(view + LISTS) == 0
            && read::<f32>(context + SPREAD).partial_cmp(&0.0) != Some(Ordering::Greater);
        if !known || rows.radius.is_null() || rows.distance.is_null() {
            return false;
        }
        let tall = read::<[f32; 4]>(base() + LEAST_TALL);
        if block & RANGED != 0 && rows.ranges.is_null() || tall != [tall[0]; 4] {
            return false;
        }
        let bit = 1u64 << (read::<u8>(view + VIEW_ID) & 63);
        let wide = _mm256_set1_epi64x(bit as i64);
        let filter = Filter::of(view);
        let distant = Distant::of(context, view, block, channels, tall[0]);
        SLOPES.with(|slopes| {
            let slopes = &mut *slopes.get();
            slopes.learn(view);
            for at in (0..count).step_by(8) {
                let left = shown(rows, at, count, wide);
                if left == 0 {
                    continue;
                }
                let shapes = _mm256_loadu_si256(rows.shapes.add(at).cast());
                let tags = _mm256_loadu_si256(rows.tags.add(at).cast());
                let mut gone = filter.drops(shapes, tags);
                if bits(gone) & left != left {
                    gone = distant.hides(rows, at, left, gone, [shapes, tags], slopes);
                }
                hide(rows, at, bits(gone) & left, bit);
            }
        });
        true
    }
}

impl Distant {
    #[inline(always)]
    unsafe fn hides(
        &self,
        rows: &Rows,
        at: usize,
        left: u32,
        gone: __m256i,
        [shapes, tags]: [__m256i; 2],
        slopes: &Slopes,
    ) -> __m256i {
        unsafe {
            let boxes = Boxes::of(rows, at);
            let radius = _mm256_loadu_ps(rows.radius.add(at));
            let ids = _mm256_loadu_si256(rows.ids.add(at).cast());
            let protected = self.protected(&boxes, radius);
            let gone = either(
                gone,
                self.ranged(shapes, tags, ids, &boxes, radius, protected),
            );
            let gone = either(
                gone,
                _mm256_andnot_si256(protected, self.far(shapes, tags, &boxes, radius)),
            );
            let gone = if self.block & (CHANNELS | OPEN) == CHANNELS {
                let has = _mm256_loadu_si256(rows.channels.add(at).cast());
                let has = _mm256_and_si256(has, self.channels);
                either(gone, _mm256_cmpeq_epi32(has, _mm256_setzero_si256()))
            } else {
                gone
            };
            if bits(gone) & left == left {
                return gone;
            }
            let plain = _mm256_castsi256_ps(_mm256_set1_epi32(PLAIN));
            let gap = square(std::array::from_fn(|i| {
                let away = _mm256_sub_ps(self.from[i], boxes.center[i]);
                let away = _mm256_sub_ps(_mm256_and_ps(away, plain), boxes.extent[i]);
                _mm256_max_ps(_mm256_setzero_ps(), away)
            }));
            let ranged = !rows.ranges.is_null();
            let ranges = if ranged {
                _mm256_loadu_ps(rows.ranges.add(at))
            } else {
                radius
            };
            let gone = either(
                gone,
                _mm256_andnot_si256(protected, self.slight(tags, &boxes, gap, ranges, ranged)),
            );
            let (size, away, index, spared) = if self.block & RANGED != 0 {
                let twelfth = is(tags, TAGS, 0x0100_0000);
                let index =
                    _mm256_blendv_epi8(_mm256_set1_epi32(10), _mm256_set1_epi32(12), twelfth);
                let last = is(shapes, 0x1f, 0x1f);
                let index = _mm256_blendv_epi8(index, _mm256_set1_epi32(15), last);
                (ranges, length(gap), index, protected)
            } else {
                let judged = either(is(shapes, TIER, 0), is(shapes, TIER, 0x50_0000));
                let spared = either(
                    _mm256_andnot_si256(judged, is(shapes, CLASS, 0x4_0000)),
                    protected,
                );
                let away = _mm256_loadu_ps(rows.distance.add(at));
                (radius, away, topmost(tags), spared)
            };
            let low = _mm256_mul_ps(away, pick(slopes.low.as_ptr(), index));
            let high = _mm256_mul_ps(away, pick(slopes.high.as_ptr(), index));
            let zero = _mm256_setzero_ps();
            let ahead = _mm256_cmp_ps::<_CMP_LE_OQ>(zero, _mm256_min_ps(size, away));
            let slim = _mm256_and_ps(ahead, _mm256_cmp_ps::<_CMP_LT_OQ>(size, low));
            let broad = _mm256_and_ps(ahead, _mm256_cmp_ps::<_CMP_GT_OQ>(size, high));
            let sure = _mm256_castps_si256(_mm256_or_ps(slim, broad));
            let slim = _mm256_andnot_si256(spared, _mm256_castps_si256(slim));
            let gone = either(gone, slim);
            let mut unsure = left & !bits(either(either(gone, sure), spared));
            if unsure == 0 {
                return gone;
            }
            let lanes = |value: __m256| std::mem::transmute::<__m256, [f32; 8]>(value);
            let (size, away) = (lanes(size), lanes(away));
            let index = std::mem::transmute::<__m256i, [i32; 8]>(index);
            let mut found = [0i32; 8];
            while unsure != 0 {
                let i = unsure.trailing_zeros() as usize;
                unsure &= unsure - 1;
                let least = f32::from_bits(slopes.angles[index[i] as usize & 15]);
                found[i] = -i32::from(narrow(size[i], away[i], least));
            }
            either(gone, _mm256_loadu_si256(found.as_ptr().cast()))
        }
    }
}
