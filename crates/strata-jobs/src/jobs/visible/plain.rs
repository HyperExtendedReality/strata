use super::sift::{Boxes, Lamp, left};
use super::{Rows, VIEW_ID, each, read, title};
use std::arch::x86_64::*;

pub(super) const LAMPS: usize = 0x23e_01c0;
pub(super) const PORTAL: usize = 0x4f3_2970;

pub(super) const FLAGS: usize = 0x708;
pub(super) const LISTS: usize = 0x710;
const TAGGED: usize = 0x720;
const CLASS: usize = 0x722;
const TIERS: usize = 0x726;
const PORTALS: usize = 0x727;
const RANGES: usize = 0x72c;
const SHAPE: usize = 0x7e0;
const EYE: usize = 0x240;
pub(super) const BLOCK: usize = 0x264;

const APART: u64 = 1 << 2
    | 1 << 6
    | 1 << 15
    | 1 << 17
    | 1 << 18
    | 1 << 19
    | 1 << 21
    | 1 << 22
    | 1 << 32
    | 1 << 39
    | 1 << 40
    | 1 << 42
    | 1 << 45;
const RANGED: [u64; 2] = [1 << 12, 1 << 13];
const LIT: u64 = 1 << 33;
const FRAMED: u64 = 1 << 16;
const SHAPED: u64 = 1;
const BLENDED: u32 = 1;
const CHANNELS: u32 = 1 << 2;
const PORTALED: u32 = 1 << 8;

pub(super) const ROWS: usize = 320;
const BATCH: usize = 64;

type Lamps = unsafe extern "win64" fn(usize, *const Rows, u32, u32, u32, *const Scene);
type Portal = unsafe extern "win64" fn(usize, usize) -> bool;

#[repr(C, align(32))]
struct Scene {
    matrix: [__m256; 2],
    wide: f32,
    tall: f32,
    more: usize,
}

#[repr(C, align(32))]
struct Column<T>([T; BATCH]);

struct Batch {
    index: [u16; BATCH],
    tags: Column<u32>,
    ids: Column<u32>,
    space: [Column<f32>; 7],
    local: Column<u32>,
    hidden: Column<u64>,
}

pub(super) struct Filter {
    tier: __m256i,
    class: __m256i,
    tag: __m256i,
}

struct Range {
    eye: [__m256; 3],
    near: __m256,
    far: __m256,
    always: __m256i,
}

const _: () = {
    assert!(std::mem::offset_of!(Scene, wide) == 0x40);
    assert!(std::mem::offset_of!(Scene, more) == 0x48);
};

impl Filter {
    pub(super) unsafe fn of(view: usize) -> Self {
        unsafe {
            let tier = u32::from(read::<u8>(view + TIERS)) << 23;
            let class = 1u32 << (read::<u8>(view + CLASS) & 31);
            let tag = u32::from(read::<u16>(view + TAGGED)) << 12;
            Self {
                tier: _mm256_set1_epi32(tier as i32),
                class: _mm256_set1_epi32(class as i32),
                tag: _mm256_set1_epi32(tag as i32),
            }
        }
    }

    #[inline(always)]
    pub(super) fn drops(&self, shapes: __m256i, tags: __m256i) -> __m256i {
        unsafe {
            let zero = _mm256_setzero_si256();
            let lacks = |value: __m256i, wanted: __m256i| {
                _mm256_cmpeq_epi32(_mm256_and_si256(value, wanted), zero)
            };
            let open = _mm256_cmpgt_epi32(tags, _mm256_set1_epi32(-1));
            _mm256_or_si256(
                _mm256_or_si256(open, lacks(shapes, self.tier)),
                _mm256_or_si256(lacks(tags, self.class), lacks(tags, self.tag)),
            )
        }
    }
}

impl Range {
    unsafe fn of(context: usize, view: usize) -> Self {
        unsafe {
            let eye = read::<[f32; 3]>(context + EYE);
            let part = |tier: usize, at: usize| read::<f32>(view + RANGES + tier.min(6) * 8 + at);
            let near: [f32; 8] = std::array::from_fn(|tier| part(tier, 0));
            let far: [f32; 8] = std::array::from_fn(|tier| part(tier, 4));
            let tiers = i32::from(read::<u8>(view + TIERS)) << 23;
            let always = tiers == 0x7f80_0000 || tiers < 0x4000_0000;
            Self {
                eye: each(eye, |axis| _mm256_set1_ps(axis)),
                near: _mm256_loadu_ps(near.as_ptr()),
                far: _mm256_loadu_ps(far.as_ptr()),
                always: _mm256_set1_epi32(-i32::from(always)),
            }
        }
    }

    #[inline(always)]
    fn drops(&self, shapes: __m256i, boxes: &Boxes) -> __m256i {
        unsafe {
            let zero = _mm256_setzero_ps();
            let class = _mm256_and_si256(shapes, _mm256_set1_epi32(0xf_0000));
            let fixed = _mm256_cmpeq_epi32(class, _mm256_set1_epi32(0x9_0000));
            let fixed = _mm256_andnot_si256(self.always, fixed);
            let tier = _mm256_and_si256(_mm256_srli_epi32::<20>(shapes), _mm256_set1_epi32(7));
            let near = _mm256_permutevar8x32_ps(self.near, tier);
            let far = _mm256_permutevar8x32_ps(self.far, tier);
            let plain = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
            let away: [__m256; 3] =
                std::array::from_fn(|i| _mm256_sub_ps(self.eye[i], boxes.center[i]));
            let least: [__m256; 3] = std::array::from_fn(|i| {
                let away = _mm256_and_ps(plain, away[i]);
                _mm256_max_ps(_mm256_sub_ps(away, boxes.extent[i]), zero)
            });
            let most: [__m256; 3] =
                std::array::from_fn(|i| _mm256_add_ps(boxes.extent[i], away[i]));
            let square = |at: &[__m256; 3]| {
                let sum = _mm256_mul_ps(at[0], at[0]);
                let sum = _mm256_fmadd_ps(at[1], at[1], sum);
                _mm256_fmadd_ps(at[2], at[2], sum)
            };
            let unset = _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_NLE_US>(zero, near),
                _mm256_cmp_ps::<_CMP_NLE_US>(zero, far),
            );
            let within = _mm256_cmp_ps::<_CMP_LE_OS>(square(&most), _mm256_mul_ps(near, near));
            let beyond = _mm256_cmp_ps::<_CMP_NLE_US>(square(&least), _mm256_mul_ps(far, far));
            let hidden = _mm256_or_ps(_mm256_or_ps(unset, within), beyond);
            _mm256_andnot_si256(fixed, _mm256_castps_si256(hidden))
        }
    }
}

#[inline(always)]
pub(super) fn bits(mask: __m256i) -> u32 {
    unsafe { _mm256_movemask_ps(_mm256_castsi256_ps(mask)) as u32 }
}

#[inline(always)]
pub(super) unsafe fn shown(rows: &Rows, at: usize, count: usize, bit: __m256i) -> u32 {
    unsafe {
        let part = |i: usize| {
            if at + i >= count {
                return 0;
            }
            let row = _mm256_loadu_si256(rows.hidden.add(at + i).cast());
            let clear = _mm256_cmpeq_epi64(_mm256_and_si256(row, bit), _mm256_setzero_si256());
            _mm256_movemask_pd(_mm256_castsi256_pd(clear)) as u32
        };
        let valid = if count - at >= 8 {
            0xff
        } else {
            (1 << (count - at)) - 1
        };
        (part(0) | part(4) << 4) & valid
    }
}

#[inline(always)]
pub(super) unsafe fn hide(rows: &Rows, at: usize, mut gone: u32, bit: u64) {
    while gone != 0 {
        unsafe { *rows.hidden.add(at + gone.trailing_zeros() as usize) |= bit };
        gone &= gone - 1;
    }
}

pub(super) unsafe fn exclude(
    context: usize,
    view: usize,
    rows: &Rows,
    list: &mut [u16; ROWS],
    kept: usize,
    bit: u64,
) -> usize {
    unsafe {
        let lists = read::<usize>(view + LISTS);
        if lists == 0 {
            return kept;
        }
        let shape = read::<usize>(context + 0x1e0);
        let first = read::<u32>(context + 0x1ec);
        let entries = read::<usize>(lists);
        let mut left = kept;
        for i in 0..usize::from(read::<u16>(lists + 8)) {
            let entry = entries + i * 0x10;
            let index = read::<u32>(entry + 8);
            if read::<usize>(entry) != shape || index < first {
                continue;
            }
            let before = left;
            left = 0;
            for at in 0..before {
                let row = list[at];
                if rows.local.add(usize::from(row)).read() == index - first {
                    *rows.hidden.add(usize::from(row)) |= bit;
                } else {
                    list[left] = row;
                    left += 1;
                }
            }
        }
        left
    }
}

unsafe fn lamps(
    context: usize,
    rows: &Rows,
    view: usize,
    channels: u32,
    block: u32,
    list: &mut [u16; ROWS],
    kept: usize,
) -> usize {
    unsafe {
        let scene = read::<usize>(context + 8);
        let setup = Scene {
            matrix: [read(scene), read(scene + 0x20)],
            wide: read(scene + 0xc0),
            tall: read(scene + 0xc8),
            more: read(context + 0x270),
        };
        let id = read::<u8>(view + VIEW_ID) & 63;
        let mut left = 0;
        for start in (0..kept).step_by(BATCH) {
            let taken = (kept - start).min(BATCH);
            let mut batch = Batch {
                index: [0; BATCH],
                tags: Column([0; BATCH]),
                ids: Column([0; BATCH]),
                space: [const { Column([0.0; BATCH]) }; 7],
                local: Column([0; BATCH]),
                hidden: Column([!0; BATCH]),
            };
            batch.index[..taken].copy_from_slice(&list[start..start + taken]);
            let from = [
                rows.center[0],
                rows.center[1],
                rows.center[2],
                rows.extent[0],
                rows.extent[1],
                rows.extent[2],
                rows.radius,
            ];
            for (i, &row) in batch.index[..taken].iter().enumerate() {
                let row = usize::from(row);
                batch.tags.0[i] = rows.tags.add(row).read();
                batch.ids.0[i] = rows.ids.add(row).read();
                for (to, from) in batch.space.iter_mut().zip(from) {
                    to.0[i] = from.add(row).read();
                }
                if block & CHANNELS != 0 {
                    batch.local.0[i] = rows.channels.add(row).read();
                }
                batch.hidden.0[i] = rows.hidden.add(row).read();
            }
            let axis = |i: usize| batch.space[i].0.as_ptr();
            let table = Rows {
                tags: batch.tags.0.as_ptr(),
                ids: batch.ids.0.as_ptr(),
                center: [axis(0), axis(1), axis(2)],
                extent: [axis(3), axis(4), axis(5)],
                radius: axis(6),
                channels: batch.local.0.as_ptr(),
                hidden: batch.hidden.0.as_mut_ptr(),
                ..*rows
            };
            let groups = taken.div_ceil(4) as u32;
            title::<Lamps>(LAMPS)(view, &table, groups, channels, block, &setup);
            for (i, &row) in batch.index[..taken].iter().enumerate() {
                let now = std::ptr::read_volatile(&batch.hidden.0[i]);
                if now >> id & 1 != 0 {
                    *rows.hidden.add(usize::from(row)) |= 1 << id;
                } else {
                    list[left] = row;
                    left += 1;
                }
            }
        }
        left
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
        let blended = block & BLENDED != 0;
        let framed = block & PORTALED != 0 && flags & FRAMED != 0;
        let known = flags & APART == 0
            && count <= ROWS
            && !(framed && (flags & SHAPED == 0 || read::<u8>(view + PORTALS) & 2 == 0));
        if !known {
            return false;
        }
        let Some(lamp) = Lamp::of(view, blended) else {
            return false;
        };
        let id = u32::from(read::<u8>(view + VIEW_ID) & 63);
        let bit = 1u64 << id;
        let wide = _mm256_set1_epi64x(bit as i64);
        let filter = Filter::of(view);
        let ranged = flags & RANGED[usize::from(blended)] != 0;
        let range = ranged.then(|| Range::of(context, view));
        let known = left(context, id);
        let sifted = known.is_some();
        let wanted = _mm256_set1_epi32(channels as i32);
        let mut list = [0u16; ROWS];
        let mut kept = 0;
        let mut groups = known.unwrap_or(!0) & ((1 << count.div_ceil(8)) - 1);
        while groups != 0 {
            let at = groups.trailing_zeros() as usize * 8;
            groups &= groups - 1;
            let left = shown(rows, at, count, wide);
            if left == 0 {
                continue;
            }
            let shapes = _mm256_loadu_si256(rows.shapes.add(at).cast());
            let tags = _mm256_loadu_si256(rows.tags.add(at).cast());
            let mut gone = bits(filter.drops(shapes, tags));
            if gone & left != left {
                let boxes = Boxes::of(rows, at);
                if !sifted {
                    gone |= _mm256_movemask_ps(lamp.hides(&boxes)) as u32;
                }
                if let Some(range) = &range {
                    gone |= bits(range.drops(shapes, &boxes));
                }
                if block & CHANNELS != 0 {
                    let has = _mm256_loadu_si256(rows.channels.add(at).cast());
                    let has = _mm256_and_si256(has, wanted);
                    gone |= bits(_mm256_cmpeq_epi32(has, _mm256_setzero_si256()));
                }
            }
            hide(rows, at, gone & left, bit);
            let mut left = left & !gone;
            while left != 0 {
                list[kept] = (at + left.trailing_zeros() as usize) as u16;
                kept += 1;
                left &= left - 1;
            }
        }
        if kept == 0 {
            return true;
        }
        let kept = exclude(context, view, rows, &mut list, kept, bit);
        if framed && !rows.handles.is_null() {
            let portal = title::<Portal>(PORTAL);
            for &row in &list[..kept] {
                let row = usize::from(row);
                let handle = rows.handles.add(row).read() as usize;
                if handle != 0
                    && rows.hidden.add(row).read() & bit == 0
                    && !portal(handle, view + SHAPE)
                {
                    *rows.hidden.add(row) |= bit;
                }
            }
        }
        if flags & LIT != 0 {
            let mut left = 0;
            for i in 0..kept {
                let row = list[i];
                if rows.hidden.add(usize::from(row)).read() & bit == 0 {
                    list[left] = row;
                    left += 1;
                }
            }
            lamps(context, rows, view, channels, block, &mut list, left);
        }
        true
    }
}
