use super::emit::{Line, MirrorZone};
use super::{Block, Rows, VIEW_ID, each, read};
use std::arch::x86_64::*;

const LINES: usize = 320;
const PARTED: i32 = 0x7ff_f000;
const TORN: i32 = 0x8_0000;
const VIEWS: u32 = 56;
const FADES: i32 = 0x3800_0000;
const EITHER: u32 = 1 << 2 | 1 << 3;

#[repr(C, align(32))]
struct Lanes([u32; 8]);

struct Table {
    near: [f32; 6],
    tiers: [__m256; 4],
    order: [u64; 8],
    asked: u64,
    open: u32,
}

#[repr(C)]
struct Torn {
    objects: *const usize,
    count: u32,
}

#[derive(Clone, Copy)]
pub(super) enum Objects {
    Listed(usize),
    Packed(usize),
}

impl Objects {
    pub(super) unsafe fn of(block: &Block) -> Self {
        let shape = block.shape;
        let first = block.first as usize;
        unsafe {
            if read::<u8>(shape + 0x28) & 1 != 0 {
                Self::Listed(read::<usize>(shape + 0x50) + first * 8)
            } else {
                Self::Packed(read::<usize>(shape + 8) + first * 0x50)
            }
        }
    }

    #[inline(always)]
    unsafe fn get(self, index: usize) -> usize {
        unsafe {
            match self {
                Self::Listed(at) => read(at + index * 8),
                Self::Packed(at) => read(at + index * 0x50),
            }
        }
    }
}

impl Table {
    unsafe fn of(world: usize) -> Self {
        unsafe {
            let near = [0x2_8624, 0x2_8628, 0x2_862c, 0x2_8630, 0x2_8634, 0x2_8638];
            Self {
                near: each(near, |at| read(world + at)),
                tiers: each([0x2_863c, 0x2_8658, 0x2_85c8, 0x2_85e4], |at| {
                    read(world + at)
                }),
                order: std::array::from_fn(|tier| {
                    u64::from(read::<u32>(world + 0x2_8600 + tier * 4) & 7) << 30
                }),
                asked: read(world + 0x2_8680),
                open: read(world + 0x2_8678),
            }
        }
    }

    #[inline(always)]
    unsafe fn far(&self, rows: &Rows, at: usize) -> (__m256, __m256i) {
        unsafe {
            let words = |from: *const u32| _mm256_loadu_si256(from.add(at).cast());
            let all = |value: f32| _mm256_set1_ps(value);
            let is = |value: __m256i, wanted: i32| {
                _mm256_castsi256_ps(_mm256_cmpeq_epi32(value, _mm256_set1_epi32(wanted)))
            };
            let (shape, tags, ids) = (words(rows.shapes), words(rows.tags), words(rows.ids));
            let near = _mm256_loadu_ps(rows.near.add(at));
            let distance = _mm256_loadu_ps(rows.distance.add(at));
            let class = _mm256_and_si256(_mm256_srli_epi32::<16>(shape), _mm256_set1_epi32(15));
            let tier = _mm256_and_si256(_mm256_srli_epi32::<20>(shape), _mm256_set1_epi32(7));
            let whole = _mm256_and_si256(shape, _mm256_set1_epi32(0xffff));
            let reach = _mm256_cvtepi32_ps(whole);
            let fades = _mm256_and_si256(tags, _mm256_set1_epi32(FADES));
            let by = |i: usize| _mm256_permutevar8x32_ps(self.tiers[i], tier);
            let one = all(1.0);
            let kept = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ids));
            let plain = _mm256_blendv_ps(all(self.near[0]), one, kept);
            let scale = _mm256_blendv_ps(one, plain, is(class, 13));
            let bit24 = _mm256_castsi256_ps(_mm256_slli_epi32::<7>(tags));
            let bit25 = _mm256_castsi256_ps(_mm256_slli_epi32::<6>(tags));
            let scale = _mm256_blendv_ps(scale, all(self.near[4]), bit24);
            let scale = _mm256_blendv_ps(scale, all(self.near[5]), bit25);
            let scale = _mm256_blendv_ps(scale, all(self.near[1]), is(fades, 0x1800_0000));
            let scale = _mm256_blendv_ps(scale, all(self.near[2]), is(fades, 0x0800_0000));
            let scale = _mm256_blendv_ps(scale, all(self.near[3]), is(fades, 0x1000_0000));
            let scale = _mm256_blendv_ps(scale, by(0), is(fades, 0x2000_0000));
            let scale = _mm256_blendv_ps(scale, by(1), is(fades, 0x2800_0000));
            let base = by(2);
            let base = _mm256_blendv_ps(base, _mm256_max_ps(one, base), is(class, 12));
            let scale = _mm256_mul_ps(scale, base);
            let short = _mm256_fmadd_ps(scale, _mm256_sub_ps(reach, near), near);
            let long = _mm256_mul_ps(scale, reach);
            let less = _mm256_cmp_ps::<_CMP_LT_OS>(scale, one);
            let start = _mm256_blendv_ps(long, short, less);
            let few = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(0x15), whole));
            let small = _mm256_and_ps(is(tier, 5), few);
            let width = _mm256_blendv_ps(by(3), all(5.0), small);
            let end = _mm256_add_ps(width, start);
            let inside = _mm256_cmp_ps::<_CMP_LT_OS>(distance, start);
            let place = _mm256_blendv_ps(_mm256_min_ps(end, distance), start, inside);
            let left = _mm256_mul_ps(_mm256_sub_ps(end, place), all(255.0));
            let left = _mm256_add_ps(all(0.0255), _mm256_div_ps(left, width));
            let fade = _mm256_cvttps_epi32(left);
            let lost = _mm256_cmpeq_epi32(fade, _mm256_set1_epi32(i32::MIN));
            (distance, _mm256_andnot_si256(lost, fade))
        }
    }
}

pub(super) unsafe fn record(
    block: &Block,
    rows: &Rows,
    count: usize,
    lines: *mut Line,
    first: usize,
) -> usize {
    unsafe {
        let objects = Objects::of(block);
        let table = Table::of(block.world);
        let zone = MirrorZone::now();
        let mirror_bit = if zone.active {
            MirrorZone::mirror_view_bit()
        } else {
            0
        };
        let has_bounds = zone.active
            && mirror_bit != 0
            && !rows.radius.is_null()
            && !rows.center[0].is_null()
            && !rows.center[1].is_null()
            && !rows.center[2].is_null();
        let seen = block.seen;
        let (loaders, reserved) = (block.loaders, block.reserved);
        let main = 1u64 << (read::<u32>(block.main + VIEW_ID) & 63);
        let marked = u64::from(block.flags & 1);
        let watched = block.flags & 2 != 0;
        let mut broken = [const { std::mem::MaybeUninit::<usize>::uninit() }; LINES];
        let (mut lost, mut made) = (0, first);
        for start in (0..count).step_by(8) {
            let end = (start + 8).min(count);
            let hidden = rows.hidden.add(start);
            let row = |i: usize| _mm256_loadu_si256(hidden.add(i).cast());
            let all = _mm256_set1_epi64x(seen as i64);
            let wide = |i: usize| {
                let same = _mm256_cmpeq_epi64(row(i), all);
                _mm256_movemask_pd(_mm256_castsi256_pd(same)) as u32
            };
            let gone = wide(0) | wide(4) << 4;
            let valid = (1u32 << (end - start)) - 1;
            if gone & valid != 0 {
                let tags = _mm256_loadu_si256(rows.tags.add(start).cast());
                let tags = _mm256_and_si256(tags, _mm256_set1_epi32(PARTED));
                let tags = _mm256_cmpeq_epi32(tags, _mm256_set1_epi32(TORN));
                let mut left = _mm256_movemask_ps(_mm256_castsi256_ps(tags)) as u32 & gone & valid;
                while left != 0 {
                    let at = start + left.trailing_zeros() as usize;
                    left &= left - 1;
                    if block.flags & 1 != 0 {
                        let shape = rows.shapes.add(at).read() as u16;
                        let distance = rows.distance.add(at).read();
                        if f32::from(shape) > distance {
                            let index = rows.local.add(at).read() as usize;
                            broken[lost].write(objects.get(index));
                            lost += 1;
                        }
                    }
                }
            }
            let mut left = !gone & valid;
            if left == 0 {
                continue;
            }
            let (distance, fade) = table.far(rows, start);
            let mut fades = Lanes([0; 8]);
            let mut distances = Lanes([0; 8]);
            _mm256_store_si256(fades.0.as_mut_ptr().cast(), fade);
            _mm256_store_ps(distances.0.as_mut_ptr().cast(), distance);
            while left != 0 {
                let lane = left.trailing_zeros() as usize;
                let at = start + lane;
                left &= left - 1;
                let hits = if block.answers {
                    rows.hits.add(at).read()
                } else {
                    0
                };
                let shown = seen & !rows.hidden.add(at).read();
                let clear = shown & !hits;
                let loads = loaders & shown;
                let draws = clear & !reserved;
                let shape = rows.shapes.add(at).read();
                if loads | draws == 0 && EITHER >> (shape >> 16 & 15) & 1 == 0 {
                    continue;
                }
                let plain = clear & ((1 << VIEWS) - 1);
                let tier = (shape >> 20 & 7) as usize;
                if table.asked & plain == 0 && table.open >> tier & 1 == 0 {
                    continue;
                }
                let flags = u64::from(rows.flags.add(at).read() as u16) << 14;
                let kind = flags
                    | marked
                    | u64::from(hits & shown & main != 0) << 8
                    | u64::from(loads != 0) << 1
                    | u64::from(draws == 0) << 2
                    | u64::from(watched && plain & main != 0) << 3;
                let ids = u64::from(rows.ids.add(at).read()) << 37;
                let whole = u64::from(shape >> 16 & 15) << 33
                    | table.order[tier]
                    | (ids | kind) & 0xffff_ffe0_3fff_ffff;
                let mut fade = fades.0[lane];
                if fade < 255 && plain & main == 0 && plain & mirror_bit != 0 && has_bounds {
                    let pos = [
                        rows.center[0].add(at).read(),
                        rows.center[1].add(at).read(),
                        rows.center[2].add(at).read(),
                    ];
                    let radius = rows.radius.add(at).read();
                    if zone.contains_radius(pos, radius) {
                        fade = 255;
                    }
                }
                let whole = if fade != 0 {
                    whole
                } else {
                    (kind & 0x3ffb) + (whole & !0x3fff) + 4
                };
                let object = objects.get(rows.local.add(at).read() as usize);
                lines.add(made).write(Line {
                    object,
                    distance: f32::from_bits(distances.0[lane]),
                    flags: u32::from(object != 0),
                    views: clear << 8 | u64::from(fade as u8),
                    kind: whole,
                });
                made += 1;
            }
        }
        if lost != 0 {
            let tell: unsafe extern "win64" fn(*const Torn) =
                std::mem::transmute(read::<usize>(block.world + 0x2_8568));
            tell(&Torn {
                objects: broken.as_ptr().cast(),
                count: lost as u32,
            });
        }
        made
    }
}
