use super::view::Seen;
use crate::jobs::image::{base, fetch, over, read, unchanged};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

static WALK: AtomicUsize = AtomicUsize::new(0);
static BASE: OnceLock<usize> = OnceLock::new();

type Walk = unsafe extern "win64" fn(*const Seen, *const Seen);
type Visit = unsafe extern "win64" fn(usize, usize);

const LOCAL: u32 = 0x3f_ffff;
const GLOBAL: u32 = 0xfff_ffff;

struct Mark {
    word: usize,
}

impl Mark {
    #[inline(always)]
    unsafe fn of(table: usize, id: u32) -> Self {
        let id = match id & GLOBAL {
            GLOBAL => u32::MAX,
            id => id,
        };
        let (row, column) = (id / 503, id % 503);
        let bits = unsafe { read::<usize>(table + 0x58 + column as usize * 0xa0) };
        Self {
            word: bits + (row >> 5) as usize * 4,
        }
    }
}

unsafe extern "win64" fn walk(first: *const Seen, end: *const Seen) {
    unsafe {
        if first == end {
            let original = std::mem::transmute::<usize, Walk>(WALK.load(Ordering::Acquire));
            return original(first, end);
        }
        let base = *BASE.get().unwrap();
        let table = read::<usize>(base + 0x764_b240);
        let kinds = read::<usize>(base + 0xabc_d210);
        let kind = read::<u32>(base + 0xab5_d128) as usize;
        let ids = read::<u32>(read::<usize>(kinds + kind * 8) + 8);
        let seen = std::slice::from_raw_parts(first, end.offset_from(first) as usize);
        let held = |i: usize| seen.get(i).map_or(0, Seen::held);
        for i in 0..12 {
            match held(i) {
                0 => {}
                at => fetch(at + 0x20),
            }
        }
        for i in 0..seen.len() {
            match held(i + 12) {
                0 => {}
                at => fetch(at + 0x20),
            }
            match held(i + 7) {
                0 => {}
                at => {
                    fetch(read(at + 0x28));
                    let shape = read::<usize>(at + 0x20);
                    fetch(shape + 0x5c);
                    fetch(shape + 0x84);
                }
            }
            match held(i + 3) {
                0 => {}
                at => {
                    let shape = read::<usize>(at + 0x20);
                    let local = match read::<u32>(shape + 0x5c) & LOCAL {
                        LOCAL => u32::MAX,
                        local => local,
                    };
                    fetch(Mark::of(table, local.wrapping_add(ids)).word);
                }
            }
            let entity = held(i);
            if entity == 0 {
                continue;
            }
            let model = read::<usize>(entity + 0x28);
            let visit = read::<usize>(read::<usize>(model) + 0x20);
            std::mem::transmute::<usize, Visit>(visit)(model, entity);
        }
    }
}

pub(super) fn install() {
    let same = unchanged(
        0x2678660,
        0x26786bd,
        "4afc6cfcfc94c468cf723742c29673806b283ff3496551c779a090b0258cbbfb",
    ) && unchanged(
        0x4d9ecc0,
        0x4d9ed1f,
        "c0df144b517069731702b15abfb468d9613355abdc6674fc4a03d274b38e48e1",
    ) && unchanged(
        0x4d9edf0,
        0x4d9ee4d,
        "6f2079516f4cdbce24defac0ef3a1e0c3eb8c98bc6509cc78f8ef6ef486a09a2",
    );
    if !same || BASE.set(base()).is_err() {
        return;
    }
    over(
        "models",
        0x267_8660,
        &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28],
        &[],
        walk as *const () as usize,
        &WALK,
    );
}
