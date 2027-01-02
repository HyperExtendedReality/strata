use super::order;
use super::twin::{Array, LATE, Shape, Twin};
use crate::jobs::image::{Code, base, call, place, read, same};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const CHOSEN: usize = 0x957_f1a8;
const KNOWN: usize = 0x957_f190;
const SCORES: usize = 0x957_f1a0;
const SLOTS: usize = 0x765_b060;
const TAKEN: usize = 0x765_b17c;
const UNLIT: usize = 0x5fc_6f48;

const CLEAR: usize = 0x555_70c0;
const LET_GO: usize = 0x4e3_af50;
const RESET: usize = 0x4e3_ad10;
const REACH: usize = 0x54b_f970;
const EFFECT: usize = 0x6_0170;

const COUNT: usize = 0xf8;
const SIZE: usize = 0x3e0;
const POWER: usize = 0x3d0;
const NEAR: usize = 8;

type Job = unsafe extern "win64" fn();
type Act = unsafe extern "win64" fn(usize);
type Find = unsafe extern "win64" fn(u32) -> usize;

static CLEARED: AtomicUsize = AtomicUsize::new(0);

struct Reach {
    busy: AtomicBool,
    twin: Twin,
}

unsafe impl Send for Reach {}
unsafe impl Sync for Reach {}

static REACHED: OnceLock<Reach> = OnceLock::new();

static REACH_CODE: Shape = Shape {
    start: 0x54b_f970,
    end: 0x54b_fbb1,
    digest: "73822ee5896d7e45b17faa77d49051f06f78044b5cdcc8a264dc2bd3ca2dac75",
    fields: &[
        0x31, 0x43, 0x4b, 0x52, 0x59, 0x8a, 0x91, 0xd0, 0xf0, 0x163, 0x16e, 0x17d, 0x190, 0x1af,
        0x206,
    ],
    slots: &[(0x31, 0x957_f1ac, LATE + 4), (0x52, 0x957_f1b0, LATE + 8)],
};

#[inline(always)]
fn fetch(at: usize) {
    unsafe { _mm_prefetch::<_MM_HINT_T0>(at as *const i8) };
}

unsafe fn array(at: usize) -> &'static mut Array {
    unsafe { &mut *((base() + at) as *mut Array) }
}

unsafe fn chosen() -> &'static mut [u32] {
    unsafe {
        let Array { count, items, .. } = array(CHOSEN);
        if *count == 0 {
            return &mut [];
        }
        std::slice::from_raw_parts_mut(items.cast(), *count as usize)
    }
}

unsafe extern "win64" fn clear() {
    unsafe {
        let base = base();
        let slots = array(SLOTS);
        let first = slots.items as usize;
        let full = slots.count as usize == COUNT && first != 0;
        if !full || CLEARED.load(Ordering::Relaxed) != first {
            std::mem::transmute::<usize, Job>(base + CLEAR)();
            CLEARED.store(slots.items as usize, Ordering::Relaxed);
            return;
        }
        let scores = read::<usize>(base + SCORES);
        order::descending(chosen(), |light| read(scores + light as usize * 12 + 4));
        let let_go = std::mem::transmute::<usize, Act>(base + LET_GO);
        let reset = std::mem::transmute::<usize, Act>(base + RESET);
        let unlit = u64::from(read::<u32>(base + UNLIT));
        for slot in (0..COUNT).map(|index| first + index * SIZE) {
            fetch(slot + NEAR * SIZE + POWER);
            if read::<u64>(slot + POWER) != unlit {
                let_go(slot + 0x2c0);
                reset(slot);
                ((slot + POWER) as *mut u64).write(unlit);
            }
        }
        ((base + TAKEN) as *mut u32).write(0);
    }
}

unsafe extern "win64" fn reach() {
    unsafe {
        let base = base();
        let reach = REACHED
            .get()
            .filter(|reach| !reach.busy.swap(true, Ordering::Acquire));
        let Some(reach) = reach else {
            return std::mem::transmute::<usize, Job>(base + REACH)();
        };
        let find = std::mem::transmute::<usize, Find>(base + EFFECT);
        let known = read::<usize>(base + KNOWN);
        let list = chosen();
        let entity = |at: usize| match list.get(at) {
            Some(&light) => read::<usize>(known + light as usize * 24),
            None => 0,
        };
        let part = |at: usize| match entity(at) {
            0 => 0,
            entity => read::<usize>(entity + 0xe0),
        };
        let effect = |at: usize| match part(at) {
            0 => 0,
            part => read::<usize>(part + 0x48),
        };
        let own = &mut (*reach.twin.own).late;
        let mut kept = 0;
        super::marks::grow(&mut own.room, 0, &mut own.items, list.len() as u32, 4);
        for at in 0..list.len() + 3 * NEAR {
            match entity(at) {
                0 => {}
                entity => fetch(entity + 0xe0),
            }
            let next = |lag: usize| at.wrapping_sub(lag * NEAR);
            match part(next(1)) {
                0 => {}
                part => fetch(part + 0x48),
            }
            match effect(next(2)) {
                0 => {}
                effect => fetch(effect + 0x30),
            }
            let now = next(3);
            let held = effect(now);
            if held == 0 {
                continue;
            }
            let made = find(read(held + 0x30));
            if made != 0 && read::<u32>(made + 8) != 0 {
                own.items.cast::<u32>().add(kept).write(list[now]);
                kept += 1;
            }
        }
        own.count = kept as u32;
        std::mem::transmute::<usize, Job>(reach.twin.code)();
        reach.busy.store(false, Ordering::Release);
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = same(
        "lights in reach",
        &[
            Code(
                0x555_70c0,
                0x555_72c0,
                "d183e9f48f3508f39b56262e34a804844c58e95cb45c6f818dd3687b34edae0c",
            ),
            Code(
                0x4e3_ad10,
                0x4e3_af32,
                "eebceaf576e14e84d72c7281dbceec183c7bdde79449d4a44ffe71ff9326edd7",
            ),
            Code(
                0x4e3_af50,
                0x4e3_af9f,
                "c02191c966523a38ee0187d44e484c482b22e6e092621269e6e300dba4004db5",
            ),
            Code(
                0x4ff_5220,
                0x4ff_54a0,
                "aada859cbcdf9725e872c18a98a23f9ab4dcb7dbe49e378a8eddcf6c7b34822b",
            ),
            Code(
                0x542_f4a0,
                0x542_fbf7,
                "185f32350c8a4083cfd943aff743512c314451c8dd6a64bb439c2a38e341e534",
            ),
            Code(
                0x6_0170,
                0x6_01d6,
                "6de840dc462f704de13965e2907ed240a3b120e3311c8663bdb3d7805c2fab39",
            ),
        ],
    );
    let twin = REACH_CODE.twins(1).and_then(|mut twins| twins.pop());
    let Some(twin) = twin.filter(|_| known) else {
        return Ok(());
    };
    let reached = Reach {
        busy: AtomicBool::new(false),
        twin,
    };
    let calls = [
        call(
            "clear lights",
            0x3d7_5fc4,
            CLEAR,
            clear as *const () as usize,
        ),
        call(
            "lights reached",
            0xd7_fbd4,
            REACH,
            reach as *const () as usize,
        ),
    ];
    if REACHED.set(reached).is_ok() {
        place("lights in reach", &[], &calls)?;
    }
    Ok(())
}
