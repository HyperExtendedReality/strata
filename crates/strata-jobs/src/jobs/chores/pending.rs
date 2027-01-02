use crate::jobs::image::{base, call, fetch, place, read, title, unchanged};
use crate::patching::replace::ReplaceError;

const UPDATES: usize = 0x77a_e3d8;
const CHECKS: usize = 0x77a_e3e8;
const GROUP: usize = 0x110;
const EMPTY: u8 = 0x80;
const MOST: usize = 64;

unsafe fn owners(table: usize, found: &mut [usize; MOST], mut count: usize) -> usize {
    unsafe {
        let groups = read::<u32>(table) as usize;
        let first = read::<usize>(table + 8);
        for group in (0..groups).map(|group| first + group * GROUP) {
            for slot in 0..16 {
                if count == MOST {
                    return count;
                }
                if read::<u8>(group + slot) != EMPTY {
                    let owner = read::<usize>(group + 0x10 + slot * 0x10);
                    fetch(owner + 0x28);
                    found[count] = owner;
                    count += 1;
                }
            }
        }
        count
    }
}

unsafe fn ahead(base: usize) {
    unsafe {
        let mut found = [0; MOST];
        let count = owners(base + UPDATES, &mut found, 0);
        let count = owners(base + CHECKS, &mut found, count);
        for owner in &mut found[..count] {
            *owner = read(*owner + 0x28);
            if *owner != 0 {
                fetch(*owner);
            }
        }
        for &handler in &found[..count] {
            if handler != 0 {
                fetch(read::<usize>(handler) + 0x10);
            }
        }
    }
}

unsafe extern "win64" fn pending() {
    unsafe {
        let base = base();
        ahead(base);
        title::<unsafe extern "win64" fn()>(0x52d_f8f0)();
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = unchanged(
        0x52d_f8f0,
        0x52d_fb90,
        "954e3f60247a1b5ecb3cfe32f52b02e4b1c3892350f97f0411f98b48dcf741e3",
    ) && unchanged(
        0x52d_fb90,
        0x52d_fc36,
        "f2570a0f5413ab25984ab68469db00afd3acefa3d287db1695d08e836a453d67",
    );
    if !same {
        crate::log::warn!("chores: another pending update, keeping it");
        return Ok(());
    }
    let calls = [call(
        "pending_updates",
        0x50_074e,
        0x52d_f8f0,
        pending as *const () as usize,
    )];
    place("pending_updates", &[], &calls)?;
    Ok(())
}
