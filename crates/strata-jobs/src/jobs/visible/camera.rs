use super::covers::{Box3, Face};
use super::maps::Map;
use super::plain::{BLOCK, FLAGS, Filter, ROWS, bits, exclude, hide, shown};
use super::sift::{Boxes, Plane};
use super::{Rows, VIEW_ID, fetch, grids, read};
use std::arch::x86_64::*;

const FRUSTUM: usize = 0x724;
const EYE: usize = 0x610;
const SHAPE: usize = 0x7e0;
const PLANES: usize = 0x280;
const KINDS: usize = 0x288;
const DEPTHS: usize = 0x270;
const HIDING: usize = 0x230;
const REACH: usize = 0x2_861c;
const SIDES: usize = 5;
const AHEAD: usize = 4;

const FRAMED: u64 = 1 << 2;
const HIDDEN: u64 = 1 << 15;
const LOADED: u64 = 1 << 21;
const GRIDDED: u64 = 1 << 22;
const APART: u64 = 1 << 6
    | 1 << 12
    | 1 << 13
    | 1 << 16
    | 1 << 17
    | 1 << 18
    | 1 << 19
    | 1 << 32
    | 1 << 33
    | 1 << 39
    | 1 << 40
    | 1 << 42
    | 1 << 45;
const CHANNELS: u32 = 1 << 2;
const TIERED: u32 = 1 << 1;
const NEARBY: u32 = 1 << 8;

pub(super) unsafe fn frame(context: usize, view: usize) -> Option<usize> {
    unsafe {
        let kind = isize::from(read::<i16>(view + FRUSTUM));
        let known = read::<u64>(view + FLAGS) & FRAMED != 0
            && read::<u32>(context + BLOCK) & CHANNELS == 0
            && read::<[u8; 2]>(read::<usize>(context + KINDS).wrapping_add_signed(kind * 2))
                == [1, 0];
        known.then(|| read::<usize>(context + PLANES).wrapping_add_signed(kind * 0x120))
    }
}

#[inline(always)]
pub(super) unsafe fn outside(frame: usize, boxes: &Boxes) -> __m256 {
    unsafe {
        (0..SIDES).fold(_mm256_setzero_ps(), |hidden, i| {
            let plane = Plane::read(frame + (i >> 2) * 0x40 + (i & 3) * 4);
            _mm256_or_ps(hidden, plane.hides(boxes))
        })
    }
}

pub(super) unsafe fn test(context: usize, rows: &Rows, count: usize, view: usize) -> bool {
    unsafe {
        let flags = read::<u64>(view + FLAGS);
        let block = read::<u32>(context + BLOCK);
        if flags & APART != 0 || count > ROWS {
            return false;
        }
        let Some(frame) = frame(context, view) else {
            return false;
        };
        let id = u32::from(read::<u8>(view + VIEW_ID) & 63);
        let bit = 1u64 << id;
        let wide = _mm256_set1_epi64x(bit as i64);
        let filter = Filter::of(view);
        let mut list = [0u16; ROWS];
        let mut kept = 0;
        for at in (0..count).step_by(8) {
            let left = shown(rows, at, count, wide);
            if left == 0 {
                continue;
            }
            let shapes = _mm256_loadu_si256(rows.shapes.add(at).cast());
            let tags = _mm256_loadu_si256(rows.tags.add(at).cast());
            let mut gone = filter.drops(shapes, tags);
            if block & TIERED != 0 {
                let tier = _mm256_and_si256(shapes, _mm256_set1_epi32(0x70_0000));
                let first = _mm256_cmpeq_epi32(tier, _mm256_setzero_si256());
                let sixth = _mm256_cmpeq_epi32(tier, _mm256_set1_epi32(0x50_0000));
                gone = _mm256_or_si256(gone, _mm256_or_si256(first, sixth));
            }
            let mut gone = bits(gone);
            if gone & left != left {
                let outside = outside(frame, &Boxes::of(rows, at));
                gone |= _mm256_movemask_ps(outside) as u32;
            }
            hide(rows, at, gone & left, bit);
            let mut left = left & !gone;
            while left != 0 {
                list[kept] = (at + left.trailing_zeros() as usize) as u16;
                kept += 1;
                left &= left - 1;
            }
        }
        let kept = exclude(context, view, rows, &mut list, kept, bit);
        let list = &list[..kept];
        let gridded = !rows.handles.is_null();
        let nearby = gridded && block & NEARBY != 0 && flags & LOADED != 0;
        let hiding = read::<u8>(context + HIDING) == 1 && flags & HIDDEN != 0;
        if !nearby && !hiding {
            return true;
        }
        let eye = read::<__m128>(view + EYE);
        let scale = read::<f32>(read::<usize>(context) + REACH);
        let scene = read::<usize>(context + 8);
        let splat = |at: usize| _mm_set1_ps(read(scene + at));
        let (depth, shift) = (splat(0xc0), splat(0xd0));
        let face = Face::of(eye);
        let clipped = gridded && flags & GRIDDED != 0;
        let handle = |row: u16| match gridded {
            true => rows.handles.add(usize::from(row)).read() as usize,
            false => 0,
        };
        let depths = if hiding {
            read::<*const __m128>(context + DEPTHS)
        } else {
            std::ptr::null()
        };
        let cached_map = if hiding { Map::of(depths) } else { None };
        let near = if hiding { read(scene + 0xc8) } else { 0.0 };
        for (i, &row) in list.iter().enumerate() {
            let grid = handle(row);
            let next = list.get(i + AHEAD).map_or(0, |&row| handle(row));
            if next != 0 {
                fetch(next);
                fetch(next + 0x40);
                fetch(next + 0x80);
            }
            let row = usize::from(row);
            if nearby && grid != 0 {
                let reach = rows.links.add(row).cast::<f32>().read() * scale;
                let around = _mm_insert_ps::<0x30>(eye, _mm_set_ss(reach));
                if !grids::touches(grid, &around) {
                    *rows.hidden.add(row) |= bit;
                    continue;
                }
            }
            if !hiding {
                continue;
            }
            let part = |axes: &[*const f32; 3]| {
                let at = |i: usize| axes[i].add(row).read();
                _mm_setr_ps(at(0), at(1), at(2), at(0))
            };
            let [low, high] = if clipped && grid != 0 {
                grids::within(grid, view + SHAPE)
            } else {
                let (center, extent) = (part(&rows.center), part(&rows.extent));
                [_mm_sub_ps(center, extent), _mm_add_ps(extent, center)]
            };
            let flat = clipped && _mm_movemask_ps(_mm_cmpeq_ps(low, high)) & 7 == 7;
            let covered = flat
                || face.corners(low, high).is_some_and(|(kind, corners)| {
                    let shape = Box3 {
                        matrix: scene as *const __m128,
                        scale: &depth,
                        near,
                        depths,
                        map: cached_map,
                        corners: corners.as_ptr(),
                        kind,
                        shift: &shift,
                        frame: (scene + 0x80) as *const __m128,
                        least: (scene + 0xa0) as *const __m128,
                    };
                    shape.shown() == Some(false)
                });
            if covered {
                *rows.hits.add(row).cast_mut() |= bit;
            }
        }
        true
    }
}
