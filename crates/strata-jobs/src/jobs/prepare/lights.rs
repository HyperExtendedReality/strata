use super::Trust;
use crate::jobs::image::{Code, base, read, same, unchanged};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static TRUST: Trust = Trust::new("object lights");
static READY: AtomicBool = AtomicBool::new(false);

const NONE: u32 = 0x3f_ffff;
const WHOLE: u32 = 0xfff_ffff;
const SHARDS: u32 = 503;
const SHARD: usize = 0xa0;
const STREAMER: usize = 0x764_b240;
const RESIDENT: usize = 0x1_6850;
const LISTED: usize = 0x842_0878;
const ROOM: usize = 0x842_0880;
const COUNT: usize = 0x842_0884;
const LIST: usize = 0x842_0888;
const NOTES: usize = 62;
const KINDS: usize = 0x620_8618;
const MARK: usize = 0x4d9_edf0;
const SETTLED: u16 = 2;

struct Store {
    at: usize,
    table: usize,
    refused: usize,
}

const STORES: [Store; 2] = [
    Store {
        at: 0x842_0980,
        table: 0x61c_fb10,
        refused: 0x842_0a30,
    },
    Store {
        at: 0x842_08c0,
        table: 0x61c_f8d0,
        refused: 0x842_0970,
    },
];

struct Notes {
    open: bool,
    len: usize,
    held: [u32; NOTES],
}

thread_local! {
    static NOTED: UnsafeCell<Notes> = const {
        UnsafeCell::new(Notes { open: false, len: 0, held: [0; NOTES] })
    };
}

unsafe fn list(base: usize, notes: &[u32]) {
    unsafe {
        let count = AtomicU32::from_ptr((base + COUNT) as *mut u32);
        let room = read::<u32>(base + ROOM);
        let mut first = count.load(Ordering::Relaxed);
        let taken = loop {
            let taken = room.saturating_sub(first).min(notes.len() as u32);
            if taken == 0 {
                return;
            }
            match count.compare_exchange_weak(
                first,
                first + taken,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => break taken as usize,
                Err(now) => first = now,
            }
        };
        let to = read::<*mut u32>(base + LIST).add(first as usize);
        to.copy_from_nonoverlapping(notes.as_ptr(), taken);
    }
}

#[inline(always)]
unsafe fn note(base: usize, whole: u32) {
    NOTED.with(|notes| unsafe {
        let notes = &mut *notes.get();
        if !notes.open {
            return list(base, &[whole]);
        }
        notes.held[notes.len] = whole;
        notes.len += 1;
        if notes.len == NOTES {
            notes.len = 0;
            list(base, &notes.held);
        }
    });
}

pub(in crate::jobs) unsafe fn gather<T>(run: impl FnOnce() -> T) -> T {
    let open = READY.load(Ordering::Relaxed);
    if !open || NOTED.with(|notes| unsafe { (*notes.get()).open }) {
        return run();
    }
    NOTED.with(|notes| unsafe { (*notes.get()).open = true });
    let done = run();
    NOTED.with(|notes| unsafe {
        let notes = &mut *notes.get();
        notes.open = false;
        let len = std::mem::take(&mut notes.len);
        if len != 0 {
            list(base(), &notes.held[..len]);
        }
    });
    done
}

#[inline(always)]
unsafe fn bit(words: usize, at: u32) -> bool {
    unsafe { read::<u32>(words + (at >> 5) as usize * 4) >> (at & 31) & 1 != 0 }
}

#[inline(always)]
unsafe fn ask(base: usize, model: usize) -> Option<(usize, bool)> {
    unsafe {
        let local = read::<u32>(model + 0x78) & NONE;
        let [high, low] = read::<[u8; 2]>(model + 0x83);
        let kind = if high == 0xfd && low & 7 == 3 {
            2
        } else {
            low & 7
        };
        if local == NONE || !(1..=3).contains(&kind) {
            return Some((0, false));
        }
        let store = STORES.get(usize::from(kind) - 1)?;
        let at = base + store.at;
        if read::<usize>(at) != base + store.table || local >= read::<u32>(at + 0x48) {
            return None;
        }
        if bit(read(base + store.refused), local) {
            return Some((0, false));
        }
        let whole = (read::<u32>(at + 8) + local) & WHOLE;
        if whole == WHOLE {
            return None;
        }
        let streamer = read::<usize>(base + STREAMER);
        let row = whole / SHARDS;
        let shard = streamer + (whole % SHARDS) as usize * SHARD;
        if !bit(read(shard + 0x68), row) || !bit(read(streamer + RESIDENT), whole) {
            return Some((0, true));
        }
        if read::<u8>(read::<usize>(at + 0x60) + local as usize / 8) >> (local & 7) & 1 == 0 {
            return None;
        }
        let place = local.wrapping_mul(read(at + 0x40)) as usize;
        let light = read::<usize>(read::<usize>(at + 0x38) + place);
        if light == 0 || low & 8 == 0 {
            return Some((0, true));
        }
        if read::<u16>(light + 0x12) & 6 != SETTLED {
            return None;
        }
        let used = read::<usize>(shard + 0x58) + (row >> 5) as usize * 4;
        let used = AtomicU32::from_ptr(used as *mut u32);
        let mark = 1 << (row & 31);
        if used.load(Ordering::Relaxed) & mark == 0 {
            used.fetch_or(mark, Ordering::SeqCst);
        }
        if read::<u8>(base + LISTED) == 1 {
            note(base, whole);
        }
        Some((light, true))
    }
}

#[inline(always)]
pub(in crate::jobs) unsafe fn light(
    model: usize,
    title: impl FnOnce() -> (usize, bool),
) -> Option<(usize, bool)> {
    if !READY.load(Ordering::Relaxed) || !TRUST.holds() {
        return None;
    }
    let found = unsafe { ask(base(), model) };
    if found.is_some() && TRUST.sampled() {
        let title = title();
        if found != Some(title) && unsafe { ask(base(), model) } != Some(title) {
            TRUST.differs(model);
        }
        return Some(title);
    }
    found
}

pub(super) fn install() {
    let code = [
        Code(
            0x3_7b90,
            0x3_7dd6,
            "abb348f510f5c98e5733010d3549dfcab6e5c298a96bfeada7896dd9f1c952ad",
        ),
        Code(
            0x556_5e70,
            0x556_5ed2,
            "a98eafef29daa438829665e807b5ff50891bba11444d5a92107df11552c7545c",
        ),
        Code(
            0x4e5_1f40,
            0x4e5_1fb3,
            "171fbe7611452907320763b9684063d2986274e6ea60e0feb8c268d5a303f1a6",
        ),
        Code(
            0x4da_2360,
            0x4da_242e,
            "b2e976863734aeebdad70936c0c1eb4d6858be455c8bc5f75276c82b98a1caca",
        ),
        Code(
            0x556_5ee0,
            0x556_5f89,
            "4e99241b6453796e1e8cf334ac0068429c6173b4dd7bac70f7436be54ad6e675",
        ),
        Code(
            0x4d9_ed60,
            0x4d9_ed95,
            "f1b4627b5218832acd0cbb5b18ced464fd5654a5f7902ecbbbe067b63ae63356",
        ),
        Code(
            0x4d9_eda0,
            0x4d9_eda8,
            "dede96f6887ce1083ee36fd98133b5bd5635a3101fc0f8a5c63232e3294b536f",
        ),
        Code(
            0x4d9_edb0,
            0x4d9_edd6,
            "15806a433f9c49052e6a537e6ad4dd9a33559563e7e31fd892c35f33383c2ad6",
        ),
        Code(
            0x4d9_ed20,
            0x4d9_ed39,
            "e04ef57e72be6f45ac7288b6b024f7e22618077de0acc15f7f5c2c235802b60f",
        ),
        Code(
            0x4d9_ede0,
            0x4d9_ede9,
            "3ef63405013ad310c2128319cab9ed1df835a29676172fcafd2f31ae7d2b95f0",
        ),
        Code(
            0x4da_2430,
            0x4da_2441,
            "35d9105aa11298593221d9c70dacdde54f96773cb27c57eb9a6937ad98d18a76",
        ),
        Code(
            0x4da_24e0,
            0x4da_2566,
            "590ef72e70e3ed1b58fe30bf87400f67f2ddb477039d52b04a52f8539935d75e",
        ),
        Code(
            0x4da_2470,
            0x4da_249b,
            "0ae0b95967b1726efbe4e29b7bc50f19c64c3f5480a986aedfb3dbe02d087c11",
        ),
        Code(
            0x4da_2450,
            0x4da_2461,
            "4eb564c37a8fd08b4d34ec57aaaf1c3b30932753bca994c6f2f66b6f0d3f2845",
        ),
        Code(
            0x4da_24a0,
            0x4da_24de,
            "fd4ab6234b7b1d95a4f7e80f6ebab9776b6c4f30c3d919cb5a33df74e99bc7b2",
        ),
    ];
    if !same("object lights", &code) {
        return;
    }
    let marks = unsafe { std::slice::from_raw_parts((base() + MARK) as *const u8, 5) };
    let title = unchanged(
        MARK,
        0x4d9_ee4d,
        "6f2079516f4cdbce24defac0ef3a1e0c3eb8c98bc6509cc78f8ef6ef486a09a2",
    );
    if !title && marks[0] != 0xe9 && marks[..2] != [0xff, 0x25] {
        crate::log::warn!("prepare: every object asks the title for its light, the marks differ");
        return;
    }
    let kinds = unsafe { read::<[usize; 2]>(base() + KINDS) };
    if kinds != STORES.map(|store| base() + store.at) {
        crate::log::warn!("prepare: every object asks the title for its light, the stores moved");
        return;
    }
    READY.store(true, Ordering::Release);
}
