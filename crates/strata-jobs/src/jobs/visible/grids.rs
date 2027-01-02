use super::{read, title};
use std::arch::x86_64::*;

pub(super) const BOUNDS: usize = 0x4ef_de00;
pub(super) const TOUCHED: usize = 0x4e9_a620;

const ORIGIN: usize = 0x80;
const CELL: usize = 0x90;
const COLUMNS: usize = 0xa0;
const LINES: usize = 0xa1;
const WIDTH: usize = 0xa2;
const TOP: usize = 0xa8;

const LEFT: [usize; 2] = [0x10, 0x90];
const RIGHT: [usize; 2] = [0xa0, 0x120];
const EDGE: usize = 0x20;
const COLUMN_SPANS: [usize; 2] = [0x130, 0x190];
const LINE_SPANS: [usize; 2] = [0x1f0, 0x250];
const SPANNED: usize = 0x50;
const WORDS: usize = 16;
const SURE: f32 = 0.99;

pub(super) type Bounds = unsafe extern "win64" fn(usize, *mut [__m128; 2], usize);
pub(super) type Touched = unsafe extern "win64" fn(usize, *const __m128) -> bool;

struct Cells {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
}

#[inline(always)]
unsafe fn span(grid: usize, at: usize) -> (f32, f32) {
    unsafe {
        let part = |i: usize| _mm_load_ps((at + i * 0x10) as *const f32);
        let (base, first, last, slope) = (part(0), part(1), part(2), part(3));
        let low = _mm_broadcast_ss(&*((grid + ORIGIN + 8) as *const f32));
        let high = _mm_broadcast_ss(&*((grid + TOP) as *const f32));
        let meets = _mm_and_ps(_mm_cmple_ps(low, last), _mm_cmple_ps(first, high));
        let meets = _mm_and_ps(meets, part(4));
        let place = |at: __m128| {
            let at = _mm_min_ps(_mm_max_ps(at, low), high);
            _mm_fmadd_ps(slope, _mm_sub_ps(at, first), base)
        };
        let (a, b) = (place(first), place(last));
        let least = _mm_blendv_ps(_mm_set1_ps(f32::INFINITY), _mm_min_ps(a, b), meets);
        let least = _mm_min_ps(least, _mm_movehl_ps(least, least));
        let least = _mm_min_ss(least, _mm_movehdup_ps(least));
        let most = _mm_blendv_ps(_mm_set1_ps(f32::NEG_INFINITY), _mm_max_ps(a, b), meets);
        let most = _mm_max_ps(most, _mm_movehl_ps(most, most));
        let most = _mm_max_ss(most, _mm_movehdup_ps(most));
        (_mm_cvtss_f32(least), _mm_cvtss_f32(most))
    }
}

impl Cells {
    #[inline(always)]
    unsafe fn of(grid: usize) -> Option<Option<Self>> {
        unsafe {
            let part = |i: usize| _mm256_loadu_si256((grid + i * 0x20) as *const __m256i);
            let parts = [part(0), part(1), part(2), part(3)];
            let zero = _mm256_setzero_si256();
            let filled = |part: __m256i| {
                let empty = _mm256_castsi256_pd(_mm256_cmpeq_epi64(part, zero));
                (_mm256_movemask_pd(empty) ^ 0xf) as u32
            };
            let used = filled(parts[0])
                | filled(parts[1]) << 4
                | filled(parts[2]) << 8
                | filled(parts[3]) << 12;
            if used == 0 {
                return Some(None);
            }
            let any = _mm256_or_si256(
                _mm256_or_si256(parts[0], parts[1]),
                _mm256_or_si256(parts[2], parts[3]),
            );
            let any = _mm_or_si128(
                _mm256_castsi256_si128(any),
                _mm256_extracti128_si256::<1>(any),
            );
            let any = _mm_cvtsi128_si64(_mm_or_si128(any, _mm_unpackhi_epi64(any, any))) as u64;
            let width = u32::from(read::<u8>(grid + WIDTH));
            let any = match width {
                0x10 => {
                    let any = any | any >> 32;
                    (any | any >> 16) & 0xffff
                }
                0x20 => (any | any >> 32) & 0xffff_ffff,
                0x40 => any,
                _ => return None,
            };
            let (first, last) = (used.trailing_zeros(), 31 - used.leading_zeros());
            let word = |at: u32| read::<u64>(grid + at as usize * 8);
            let shift = width.trailing_zeros();
            let lines = 64 >> shift;
            let cells = Self {
                left: any.trailing_zeros(),
                top: first * lines + (word(first).trailing_zeros() >> shift),
                right: 64 - any.leading_zeros(),
                bottom: (last + 1) * lines - (word(last).leading_zeros() >> shift),
            };
            let known = cells.right <= u32::from(read::<u8>(grid + COLUMNS))
                && cells.bottom <= u32::from(read::<u8>(grid + LINES));
            known.then_some(Some(cells))
        }
    }

    #[inline(always)]
    unsafe fn within(&self, grid: usize, shape: usize) -> bool {
        unsafe {
            let cell = read::<f32>(grid + CELL);
            let (x, y) = (read::<f32>(grid + ORIGIN), read::<f32>(grid + ORIGIN + 4));
            let at = |cells: f32, from: f32| cells.mul_add(cell, from);
            let (left, right) = (
                at(self.left as f32 - 1.0, x),
                at(self.right as f32 + 1.0, x),
            );
            let (top, bottom) = (
                at(self.top as f32 - 1.0, y),
                at(self.bottom as f32 + 1.0, y),
            );
            if !(read::<f32>(shape + 4) <= top && read::<f32>(shape + 0xc) >= bottom) {
                return false;
            }
            let count = |[from, to]: [usize; 2]| {
                read::<i32>(shape + from + SPANNED) + read::<i32>(shape + to + SPANNED)
            };
            if count(COLUMN_SPANS) > 0 && count(LINE_SPANS) > 0 {
                let spans = |[from, to]: [usize; 2], first: f32, last: f32| {
                    let (least, _) = span(grid, shape + from);
                    let (_, most) = span(grid, shape + to);
                    least <= first && most >= last
                };
                if !(spans(COLUMN_SPANS, left, right) && spans(LINE_SPANS, top, bottom)) {
                    return false;
                }
            }
            let lines = _mm_setr_ps(top, bottom, top, bottom);
            let place = |from: usize, i: u32| {
                let edge = shape + from + i as usize * EDGE;
                let slope = _mm_broadcast_ss(&*((edge + 0x10) as *const f32));
                let away = _mm_sub_ps(lines, _mm_broadcast_ss(&*((edge + 4) as *const f32)));
                _mm_fmadd_ps(slope, away, _mm_broadcast_ss(&*(edge as *const f32)))
            };
            let (left, right) = (_mm_set1_ps(left), _mm_set1_ps(right));
            for i in 0..read::<u32>(shape + LEFT[1]) {
                let before = _mm_cmp_ps::<_CMP_LE_OS>(place(LEFT[0], i), left);
                if _mm_movemask_ps(before) != 0xf {
                    return false;
                }
            }
            for i in 0..read::<u32>(shape + RIGHT[1]) {
                let after = _mm_cmp_ps::<_CMP_GE_OS>(place(RIGHT[0], i), right);
                if _mm_movemask_ps(after) != 0xf {
                    return false;
                }
            }
            true
        }
    }
}

pub(super) unsafe fn bounds(grid: usize, shape: usize) -> Option<[__m128; 2]> {
    unsafe {
        let Some(cells) = Cells::of(grid)? else {
            return Some([_mm_set1_ps(f32::MAX), _mm_set1_ps(f32::MIN)]);
        };
        if !cells.within(grid, shape) {
            return None;
        }
        let corner = |x: u32, y: u32, z: f32| {
            let at = _mm_setr_ps(x as f32, y as f32, z, x as f32);
            _mm_fmadd_ps(at, read(grid + CELL), read(grid + ORIGIN))
        };
        Some([
            corner(cells.left, cells.top, 0.0),
            corner(cells.right, cells.bottom, 1.0),
        ])
    }
}

pub(super) unsafe fn covers(grid: usize, around: *const __m128) -> bool {
    unsafe {
        let around = around.read();
        let cell = read::<f32>(grid + CELL);
        let origin = read::<__m128>(grid + ORIGIN);
        let columns = f32::from(read::<u8>(grid + COLUMNS));
        let lines = f32::from(read::<u8>(grid + LINES));
        let size = _mm_setr_ps(columns * cell, lines * cell, 0.0, 0.0);
        let end = _mm_insert_ps::<0x20>(
            _mm_add_ps(origin, size),
            _mm_load_ss((grid + TOP) as *const f32),
        );
        let plain = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
        let away = |from: __m128| _mm_and_ps(_mm_sub_ps(from, around), plain);
        let far = _mm_max_ps(away(origin), away(end));
        let far = _mm_add_ps(far, _mm_setr_ps(2.0 * cell, 2.0 * cell, 0.0, 0.0));
        let reach = _mm_mul_ps(around, around);
        let far = _mm_dp_ps::<0x71>(far, far);
        let near = _mm_mul_ss(_mm_permute_ps::<0xff>(reach), _mm_set_ss(SURE));
        if _mm_comile_ss(far, near) == 0
            || _mm_comigt_ss(_mm_permute_ps::<0xff>(around), _mm_setzero_ps()) == 0
        {
            return false;
        }
        let width = u32::from(read::<u8>(grid + WIDTH));
        if !matches!(width, 0x10 | 0x20 | 0x40) {
            return false;
        }
        for i in 0..WORDS {
            let word = read::<u64>(grid + i * 8);
            if word != 0 {
                let at = i as u32 * 64 + word.trailing_zeros();
                return ((at & (width - 1)) as f32) < columns
                    && ((at >> width.trailing_zeros()) as f32) < lines;
            }
        }
        false
    }
}

#[inline(always)]
pub(super) unsafe fn within(grid: usize, shape: usize) -> [__m128; 2] {
    unsafe {
        bounds(grid, shape).unwrap_or_else(|| {
            let mut found = [_mm_setzero_ps(); 2];
            title::<Bounds>(BOUNDS)(grid, &mut found, shape);
            found
        })
    }
}

#[inline(always)]
pub(super) unsafe fn touches(grid: usize, around: &__m128) -> bool {
    unsafe { covers(grid, around) || title::<Touched>(TOUCHED)(grid, around) }
}
