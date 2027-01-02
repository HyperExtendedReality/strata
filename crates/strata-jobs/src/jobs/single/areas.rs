use super::{Pool, call, entry, fetch, global, place, read, title};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::*;

type Contains = unsafe extern "win64" fn(*const Shape, *const Point) -> u8;
type Task = unsafe extern "win64" fn();

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Point([f32; 4]);

#[repr(C)]
struct Shape {
    form: *const Form,
    turn: [f32; 3],
    shift: [f32; 3],
    grown: [f32; 3],
    _rest: u32,
}

#[repr(C)]
struct Form {
    kind: u8,
    _gap: [u8; 3],
    at: [f32; 3],
    size: [f32; 3],
    turn: [f32; 3],
    corners: u8,
    _tail: [u8; 3],
    corner: [[f32; 2]; 0],
}

const _: () = {
    assert!(size_of::<Shape>() == 0x30);
    assert!(std::mem::offset_of!(Shape, shift) == 0x14);
    assert!(std::mem::offset_of!(Form, corner) == 0x2c);
};

const BOX: u8 = 0;
const PRISM: u8 = 4;

#[inline(always)]
unsafe fn reach(shape: &Shape, form: *const Form) -> Option<f32> {
    unsafe {
        let height = |axis: usize| {
            let size = (*form).size[axis] + shape.grown[axis];
            size * size * 0.25
        };
        match (*form).kind {
            BOX => Some(height(0) + height(1) + height(2)),
            PRISM => {
                let corner = (&raw const (*form).corner).cast::<[f32; 2]>();
                let mut widest = 0f32;
                for i in 0..usize::from((*form).corners) {
                    let [x, y] = corner.add(i).read();
                    widest = widest.max(x * x + y * y);
                }
                Some(widest + height(2))
            }
            _ => None,
        }
    }
}

#[inline(always)]
unsafe fn beyond(shape: &Shape, point: &Point) -> bool {
    unsafe {
        let form = shape.form;
        let Some(reach) = reach(shape, form) else {
            return false;
        };
        let mut away = 0.0;
        for axis in 0..3 {
            let off = point.0[axis] - ((*form).at[axis] + shape.shift[axis]);
            away += off * off;
        }
        away > reach * 1.02 + 0.05
    }
}

unsafe extern "win64" fn contains(count: u32, shapes: *const Shape, point: *const Point) -> u8 {
    unsafe {
        let inside = title::<Contains>(0x4e9_76e0);
        let point = *point;
        for i in 0..count as usize {
            let shape = &*shapes.add(i);
            if beyond(shape, &point) {
                continue;
            }
            let point = point;
            let found = inside(shape, &point);
            if found != 0 {
                return found;
            }
        }
    }
    0
}

const NONE: u32 = 0x1_ffff;
const ROW: usize = 0x168;
const LEAD: usize = 8;

unsafe fn handle(pool: usize, index: u32, lines: &[usize]) {
    if pool == 0 || index == NONE {
        return;
    }
    unsafe {
        let pool = Pool::at(pool);
        fetch(pool.mark(index as usize));
        for line in lines {
            fetch(pool.item(index as usize) + line);
        }
    }
}

unsafe fn gather() {
    unsafe {
        let owner = global::<usize>(0xa9f_48e8);
        if owner == 0 {
            return;
        }
        let table = read::<usize>(owner + 8);
        if table == 0 {
            return;
        }
        let rows = read::<usize>(table + 0x18);
        let count = read::<u32>(table + 0x14) as usize;
        let places = global::<usize>(0x9e8_e208);
        for i in 0..count + 2 * LEAD {
            if i < count {
                fetch(rows + i * ROW + 0xe0);
                fetch(rows + i * ROW + 0x120);
            }
            if let Some(i) = i.checked_sub(LEAD).filter(|&i| i < count) {
                let entity = read::<u32>(rows + i * ROW + 0x120);
                let kind = (entity >> 17) as usize & 0x1f;
                handle(
                    global(0xabb_e7c0 + kind * 8),
                    entity & NONE,
                    &[0x30, 0x70, 0xa0],
                );
                match read::<usize>(rows + i * ROW + 0x100) {
                    0 => {}
                    link => fetch(link + 0x18),
                }
            }
            if let Some(i) = i.checked_sub(2 * LEAD) {
                match read::<usize>(rows + i * ROW + 0x100) {
                    0 => {}
                    link => handle(places, read::<u32>(link + 0x18) & NONE, &[0]),
                }
            }
        }
    }
}

unsafe extern "win64" fn rooms() {
    unsafe {
        gather();
        title::<Task>(0x6e_3c90)();
    }
}

const LINK: usize = 0x20;

unsafe extern "win64" fn links() {
    unsafe {
        let links = global::<usize>(0xa9f_3f90);
        let count = global::<u32>(0xa9f_3f8c) as usize;
        for i in 0..count {
            let entity = read::<usize>(links + i * LINK + 0x18);
            if entity != 0 {
                fetch(entity + 0x14);
            }
            fetch(read::<usize>(links + i * LINK + 8) + 0xe4);
        }
        title::<Task>(0x4fd_0db0)();
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn position(list: *const usize, count: usize, wanted: usize) -> Option<usize> {
    unsafe {
        let key = _mm256_set1_epi64x(wanted as i64);
        let same = |i: usize| _mm256_cmpeq_epi64(_mm256_loadu_si256(list.add(i).cast()), key);
        let mut i = 0;
        while i + 16 <= count {
            let (a, b, c, d) = (same(i), same(i + 4), same(i + 8), same(i + 12));
            let any = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
            if _mm256_testz_si256(any, any) == 0 {
                let bits = |v| _mm256_movemask_pd(_mm256_castsi256_pd(v)) as u32;
                let found = bits(a) | bits(b) << 4 | bits(c) << 8 | bits(d) << 12;
                return Some(i + found.trailing_zeros() as usize);
            }
            i += 16;
        }
        while i < count {
            if list.add(i).read() == wanted {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

unsafe extern "win64" fn matching(owner: usize, wanted: usize, out: *mut [u8; 0x50]) -> u8 {
    unsafe {
        let count = read::<u32>(owner + 0xe4) as usize;
        let list = read::<*const usize>(owner + 0xe8);
        let found = position(list, count, wanted);
        match found {
            Some(i) if i >> 31 == 0 => {
                let row = read::<usize>(owner + 0xf8) + i * 0x50;
                out.write_unaligned(read(row));
                1
            }
            _ => 0,
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    place(
        "areas",
        &[
            entry(
                "areas_contain",
                0x4e9_7680,
                &[0x41, 0x56, 0x56, 0x57, 0x53],
                contains as *const () as usize,
            ),
            entry(
                "areas_matching",
                0x4fd_0eb0,
                &[0x8b, 0x81, 0xe4, 0x00, 0x00, 0x00],
                matching as *const () as usize,
            ),
        ],
        &[
            call(
                "areas_rooms",
                0x6e_3c71,
                0x6e_3c90,
                rooms as *const () as usize,
            ),
            call(
                "areas_links",
                0x8c_4f61,
                0x4fd_0db0,
                links as *const () as usize,
            ),
        ],
    )?;
    Ok(())
}
