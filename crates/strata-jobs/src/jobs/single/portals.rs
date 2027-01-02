use super::{Pool, call, fetch, global, place, read, title};
use crate::patching::replace::ReplaceError;

type Refresh = unsafe extern "win64" fn();
type Settle = unsafe extern "win64" fn(usize);

const POOL: usize = 0xa9e_c960;
const WINDOW: usize = 32;

const HELD: usize = 0xf4;
const OWNER: usize = 0x100;
const FLAGS: usize = 0x10c;

unsafe fn instance(handle: u32) -> Option<usize> {
    if handle & 0x3e_0000 != 0x8_0000 {
        return None;
    }
    unsafe {
        let column = (handle & 0x1_ffff)
            .wrapping_mul(global(0xabb_e024))
            .wrapping_add(10);
        Some(global::<usize>(0xabb_e030) + column as usize * 2)
    }
}

unsafe fn placed(index: usize) -> Option<usize> {
    unsafe {
        let index = usize::from(read::<u16>(index));
        if index == 0xffff {
            return None;
        }
        let table = global::<usize>(0xabb_e040);
        Some(read::<usize>(table + 0xa0).wrapping_add(index.wrapping_mul(read(table + 0xa8))))
    }
}

unsafe fn prepare(pool: &Pool, first: usize, end: usize) {
    unsafe {
        let mut at = [0usize; WINDOW];
        let mut count = 0;
        for i in first..end {
            if pool.holds(i) {
                at[count] = pool.item(i);
                fetch(at[count] + HELD);
                fetch(at[count] + FLAGS);
                count += 1;
            }
        }
        for at in &mut at[..count] {
            *at = read(*at + OWNER);
            if *at != 0 {
                fetch(*at + 0x30);
                fetch(*at + 0x9c);
            }
        }
        for at in &mut at[..count] {
            if *at == 0 || read::<u8>(*at + 0x30) != 4 {
                *at = 0;
                continue;
            }
            *at = instance(read(*at + 0x9c)).unwrap_or(0);
            if *at != 0 {
                fetch(*at);
            }
        }
        for &at in at[..count].iter().filter(|at| **at != 0) {
            if let Some(at) = placed(at) {
                fetch(at + 0x205);
            }
        }
    }
}

unsafe fn idle(object: usize, wanted: bool) -> bool {
    unsafe {
        let flags = read::<u8>(object + FLAGS);
        if flags & 0x42 != 0
            || (wanted && flags & 0x30 == 0x30)
            || (flags & 1 != 0 && read::<u32>(object + HELD) != 0)
        {
            return false;
        }
        let owner = read::<usize>(object + OWNER);
        read::<u8>(owner + 0x30) != 4
            || instance(read(owner + 0x9c))
                .and_then(|index| placed(index))
                .is_none_or(|part| part == 0 || read::<u8>(part + 0x205) & 4 == 0)
    }
}

unsafe extern "win64" fn refresh() {
    unsafe {
        let count = read::<u32>(global::<usize>(POOL) + 0xc) as usize;
        let settle = title::<Settle>(0x4f8_0f00);
        for first in (0..count).step_by(WINDOW) {
            let end = count.min(first + WINDOW);
            prepare(&Pool::at(global(POOL)), first, end);
            for i in first..end {
                let pool = Pool::at(global(POOL));
                if !pool.holds(i) {
                    continue;
                }
                let object = pool.item(i);
                if read::<usize>(object + OWNER) != 0
                    && !idle(object, global::<u8>(0x896_8174) != 0)
                {
                    settle(object);
                }
            }
        }
        title::<Refresh>(0x1c9_2f80)();
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    place(
        "portals",
        &[],
        &[call(
            "portals_refresh",
            0x3e5_edf4,
            0x35c_b090,
            refresh as *const () as usize,
        )],
    )?;
    Ok(())
}
