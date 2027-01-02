use super::areas::position;
use super::{base, call, entry, fetch, global, place, read, title};
use crate::patching::replace::ReplaceError;

type Find = unsafe extern "win64" fn(usize, u32) -> usize;
type Clear = unsafe extern "win64" fn(usize);
type Sort = unsafe extern "win64" fn(usize, usize, usize, usize) -> usize;
type Grow = unsafe extern "win64" fn(*mut Entries, u32, u32);

const OWNER: usize = 0xab4_68c0;
const LIST: usize = 0xab4_6930;
const COUNT: usize = 0xab4_6938;
const FIRST: usize = 0xab4_7f60;
const SECOND: usize = 0xab4_7f70;

#[repr(C)]
struct Entries {
    items: *mut Wanted,
    count: u16,
    capacity: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Wanted {
    state: usize,
    weight: f32,
    order: u32,
    from: u32,
    to: u32,
}

const _: () = {
    assert!(std::mem::offset_of!(Entries, count) == 8);
    assert!(size_of::<Wanted>() == 24);
};

unsafe fn push(list: usize, wanted: Wanted) {
    unsafe {
        let list = (base() + list) as *mut Entries;
        let count = (*list).count;
        if count == (*list).capacity {
            title::<Grow>(0x49_b720)(list, u32::from(count) + 16, u32::from(count));
        }
        let count = (*list).count;
        (*list).count = count.wrapping_add(1);
        (*list).items.add(usize::from(count)).write(wanted);
    }
}

unsafe fn index(modifier: usize) -> u32 {
    unsafe {
        let count = usize::from(global::<u16>(COUNT));
        let list = global::<*const usize>(LIST);
        let found = position(list, count, modifier);
        found.map_or(u32::MAX, |i| i as u32)
    }
}

unsafe extern "win64" fn blend(state: usize, from: u32, to: u32, weight: f32, order: u32) {
    unsafe {
        let find = title::<Find>(0x49_4d20);
        let from = find(base() + OWNER, from);
        let to = find(base() + OWNER, to);
        if from | to == 0 {
            return;
        }
        title::<Clear>(0x52a_a980)(state);
        let flags = |modifier: usize| read::<u32>(modifier + 0x48);
        let keyed = |modifier: usize| read::<u32>(modifier + 0x20);
        let (flags, keyed, weight, from, to) = match (from, to) {
            (from, 0) => {
                let left = 1.0 - weight;
                let left = if left < 0.0 {
                    0.0
                } else if 1.0 < left {
                    1.0
                } else {
                    left
                };
                (flags(from), keyed(from), left, index(from), u32::MAX)
            }
            (0, to) => (flags(to), keyed(to), weight, index(to), u32::MAX),
            (from, to) => (
                flags(from) | flags(to),
                keyed(from) | keyed(to),
                weight,
                index(from),
                index(to),
            ),
        };
        let wanted = Wanted {
            state,
            weight,
            order,
            from,
            to,
        };
        let second = flags & 0x80 != 0;
        if !second {
            push(FIRST, wanted);
        }
        if second || keyed != 0 {
            push(SECOND, wanted);
        }
    }
}

const CURVE: usize = 0x70;
const ACTIVE: usize = 64;

unsafe fn curves(first: usize, end: usize) {
    unsafe {
        let active = || (first..end).step_by(size_of::<Wanted>()).take(ACTIVE);
        for wanted in active() {
            let state = read::<usize>(wanted);
            fetch(state);
            fetch(state + 0x40);
        }
        let table = global::<usize>(0xab4_6968);
        let mut rows = [0usize; ACTIVE];
        let mut count = 0;
        for wanted in active() {
            let curve = read::<u32>(read::<usize>(wanted) + 0x54);
            if curve != u32::MAX {
                rows[count] = table + curve as usize * CURVE;
                fetch(rows[count]);
                fetch(rows[count] + 0x40);
                count += 1;
            }
        }
        let list = global::<usize>(LIST);
        let owner = |row: usize| list + read::<u32>(row) as usize * 8;
        let inputs = |row: usize| match read::<i32>(row + 0xc) {
            ..=0 => 0,
            _ => read::<i32>(row + 4).clamp(0, 4) as usize,
        };
        for &row in &rows[..count] {
            fetch(owner(row));
            fetch(read(row + 0x40));
            fetch(read(row + 0x50));
            fetch(global::<usize>(0xab4_6958) + read::<u32>(row + 0x10) as usize * 4);
            if inputs(row) != 0 {
                fetch(read(row + 0x60));
            }
        }
        for &row in &rows[..count] {
            let owner = read::<usize>(owner(row));
            fetch(owner + 8);
            fetch(owner + 0x48);
            for input in 0..inputs(row) {
                fetch(read(read::<usize>(row + 0x60) + input * 16));
            }
        }
        for &row in &rows[..count] {
            fetch(read(read::<usize>(owner(row)) + 8));
        }
    }
}

unsafe extern "win64" fn sorted(first: usize, end: usize, c: usize, d: usize) -> usize {
    unsafe {
        let result = title::<Sort>(0x52a_b6f0)(first, end, c, d);
        curves(first, end);
        result
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    place(
        "modifiers",
        &[entry(
            "modifiers_blend",
            0x434_28e0,
            &[0x41, 0x57, 0x41, 0x56, 0x56],
            blend as *const () as usize,
        )],
        &[call(
            "modifiers_sorted",
            0x52a_9a24,
            0x52a_b6f0,
            sorted as *const () as usize,
        )],
    )?;
    Ok(())
}
