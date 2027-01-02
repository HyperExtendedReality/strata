use crate::jobs::fan::{hands, offer};
use crate::jobs::image::{Code, base, call, place, read, same};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::_rdtsc;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

const SHARE_TICKS: u32 = 80_000;
const MOST: usize = 8;

const REMOVED: u8 = 1;
const FAILED: u8 = 2;
const LONE: u8 = 4;
const APART: u8 = 8;

const LOCK: usize = 0x4b40;
const UNLOCK: usize = 0x4d9_dab0;
const CHECK: usize = 0x4e7_b240;
const PRUNE: usize = 0x4e7_b820;
const FAILS: usize = 0x4e7_b5b0;
const HOLDS: usize = 0x4e7_b620;
const TOUCH: usize = 0x4e7_b4f0;
const GROW: usize = 0x5_4850;

const ALIVE: usize = 0x4e7_b680;
const PLACED: usize = 0x4e7_b730;
const ALWAYS: usize = 0x4f6_f700;
const LIVES: usize = 0x4e7_b6b0;
const SORT: usize = 0x4f8_a680;
const SORT_OF: usize = 0x4f8_a720;
const ASK: usize = 0x4e7_b7b0;
const ANSWER: usize = 0x4e7_b8f0;
const INSIDE: [usize; 2] = [0x4e7_ba70, 0x4e7_bac0];
const KINDS: [usize; 3] = [0x510_05c0, 0x55_2f00, 0x49_3a20];
const MANAGER: usize = 0xab7_ef10;

type Act = unsafe extern "win64" fn(usize);
type Test = unsafe extern "win64" fn(usize) -> bool;
type Grow = unsafe extern "win64" fn(*mut Marked, u32);

#[repr(C)]
struct Marked {
    room: u32,
    count: u32,
    items: *mut u32,
}

struct Verdicts(UnsafeCell<Vec<AtomicU8>>);

unsafe impl Sync for Verdicts {}

static VERDICTS: Verdicts = Verdicts(UnsafeCell::new(Vec::new()));
static COST: AtomicU32 = AtomicU32::new(0);

unsafe fn act(at: usize, on: usize) {
    unsafe { std::mem::transmute::<usize, Act>(base() + at)(on) }
}

unsafe fn test(at: usize, on: usize) -> bool {
    unsafe { std::mem::transmute::<usize, Test>(base() + at)(on) }
}

unsafe fn method(object: usize, slot: usize) -> usize {
    unsafe { read::<usize>(read::<usize>(object) + slot).wrapping_sub(base()) }
}

unsafe fn known(rule: usize) -> bool {
    unsafe {
        if read::<usize>(rule + 0x18) != 0 {
            return false;
        }
        let check = read::<usize>(rule + 0x20).wrapping_sub(base());
        if check == ALWAYS {
            return true;
        }
        if check != ALIVE && check != PLACED {
            return false;
        }
        let node = read::<usize>(rule + 8);
        let target = read::<usize>(node + 0x18);
        if method(target, 0xe8) != LIVES {
            return false;
        }
        if check == ALIVE {
            return true;
        }
        let place = read::<usize>(node + 0x40);
        if place == 0 {
            return true;
        }
        let area = read::<usize>(place + 0x30);
        method(place, 0x18) == ASK
            && method(place, 0x40) == ANSWER
            && KINDS.contains(&method(place, 8))
            && (area == 0 || INSIDE.contains(&method(area, 0x28)))
            && (read::<u32>(place + 0x40) != 0 || method(target, 0xd0) == SORT)
    }
}

unsafe fn judge(set: usize) -> u8 {
    unsafe {
        if read::<u8>(set + 0x88) & 4 != 0 {
            return APART;
        }
        let mut verdict = 0;
        if read::<usize>(set + 0x70) != 0 || read::<i32>(set + 0x7c) > 0 {
            verdict |= REMOVED;
        }
        act(LOCK, set + 0x50);
        let rules = read::<*const usize>(set + 0x28);
        for index in 0..read::<u32>(set + 0x24) as usize {
            let rule = rules.add(index).read();
            if !known(rule) {
                verdict = APART;
                break;
            }
            if !test(HOLDS, rule) {
                verdict |= FAILED;
                break;
            }
        }
        act(UNLOCK, set + 0x50);
        if verdict != APART && read::<u32>(set + 0x10) == 1 {
            verdict |= LONE;
        }
        verdict
    }
}

unsafe fn mark(list: usize, index: usize) {
    unsafe {
        let list = list as *mut Marked;
        if (*list).count == (*list).room {
            let room = (*list).room;
            std::mem::transmute::<usize, Grow>(base() + GROW)(list, room + (room / 2).max(1));
        }
        (*list)
            .items
            .add((*list).count as usize)
            .write(index as u32);
        (*list).count += 1;
    }
}

unsafe fn settle(manager: usize, index: usize, verdict: u8) {
    unsafe {
        let set = || read::<*const usize>(manager + 0x10).add(index).read();
        let mut verdict = verdict;
        if verdict == APART {
            act(PRUNE, set());
            act(LOCK, manager + 0x48);
            let held = read::<usize>(set() + 0x70) != 0 || read::<i32>(set() + 0x7c) > 0;
            verdict = REMOVED * u8::from(held) + FAILED * u8::from(test(FAILS, set()));
            act(UNLOCK, manager + 0x48);
            verdict += LONE * u8::from(read::<u32>(set() + 0x10) == 1);
        }
        for (flag, list) in [(REMOVED, 0x68), (FAILED, 0x78), (LONE, 0x88)] {
            if verdict & flag != 0 {
                mark(manager + list, index);
            }
        }
    }
}

unsafe fn ours(manager: usize) -> bool {
    unsafe {
        let whole = read::<usize>(base() + MANAGER);
        whole != 0 && read::<usize>(whole + 0x10) == manager && method(whole, 0xa8) == SORT_OF
    }
}

unsafe extern "win64" fn check(manager: usize) {
    unsafe {
        let pieces = (COST.load(Ordering::Relaxed) / SHARE_TICKS) as usize;
        let began = _rdtsc();
        let spent = || _rdtsc().wrapping_sub(began).min(u64::from(u32::MAX)) as u32;
        if pieces < 2 || hands() < 2 || !ours(manager) {
            act(CHECK, manager);
            COST.store(spent(), Ordering::Relaxed);
            return;
        }
        let pieces = pieces.min(MOST);
        act(LOCK, manager + 0x28);
        for count in [0x6c, 0x7c, 0x8c] {
            ((manager + count) as *mut u32).write(0);
        }
        let count = read::<i32>(manager + 0xc).max(0) as usize;
        let verdicts = &mut *VERDICTS.0.get();
        if verdicts.len() < count {
            verdicts.resize_with(count, || AtomicU8::new(0));
        }
        let verdicts = &verdicts[..count];
        let sets = std::slice::from_raw_parts(read::<*const usize>(manager + 0x10), count);
        let work = AtomicU32::new(0);
        offer(pieces as u32, &|piece| {
            let piece = piece as usize;
            let began = _rdtsc();
            let range = count * piece / pieces..count * (piece + 1) / pieces;
            for (&set, verdict) in sets[range.clone()].iter().zip(&verdicts[range]) {
                verdict.store(judge(set), Ordering::Relaxed);
            }
            let ticks = _rdtsc().wrapping_sub(began).min(u64::from(u32::MAX / 16));
            work.fetch_add(ticks as u32, Ordering::Relaxed);
        });
        for index in (0..count).rev() {
            let verdict = verdicts[index].load(Ordering::Relaxed);
            if verdict != 0 {
                settle(manager, index, verdict);
            }
        }
        act(LOCK, manager + 0x48);
        ((manager + 0x9c) as *mut u32).write(0);
        for index in (0..read::<i32>(manager + 0x1c).max(0) as usize).rev() {
            let set = read::<*const usize>(manager + 0x20).add(index).read();
            if read::<u32>(set + 0x10) == 1 {
                mark(manager + 0x98, index);
            } else {
                act(TOUCH, set);
            }
        }
        act(UNLOCK, manager + 0x48);
        act(UNLOCK, manager + 0x28);
        COST.store(work.into_inner(), Ordering::Relaxed);
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = same(
        "object rules",
        &[
            Code(
                0x4e7_b020,
                0x4e7_b4e0,
                "8b06251cb15f25e508577aa10253c9bc8b808732e2f9fcff0efff8788642046b",
            ),
            Code(
                0x4e7_b4e0,
                0x4e7_b7b0,
                "0307d934aa8278e0bae5693182b84e8a3ad09378b1952d9dafced35f5450c5e5",
            ),
            Code(
                0x4e7_b7b0,
                0x4e7_bb07,
                "74a69367c86ba14dab854fd0e92da7fb9161b332b9b74036aafdf94aa1d0e0c3",
            ),
            Code(
                0x4f8_a680,
                0x4f8_a744,
                "b500d7abd028cb4dc42afd36b3e6b777cb197cd00d0f6a3930d64b278031a14a",
            ),
            Code(
                0x5_4850,
                0x5_48c0,
                "6392621c204618fac5481be61a3bbf905b716d1833c98a9375e3ec643a4f8925",
            ),
        ],
    );
    if known {
        place(
            "object rules",
            &[],
            &[call(
                "rules",
                0x4e7_b033,
                CHECK,
                check as *const () as usize,
            )],
        )?;
    }
    Ok(())
}
