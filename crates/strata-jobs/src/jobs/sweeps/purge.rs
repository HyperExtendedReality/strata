use crate::jobs::image::{Code, base, call, global, place, read, same, title, write};
use crate::patching::replace::ReplaceError;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const JOB: usize = 0x55a_b1f0;
const LIST: usize = 0xa02_42e8;
const COUNT: usize = 0xa02_42f0;
const POOL: usize = 0x752_87e0;

const DROPPED: u32 = 4;
const TURN: u32 = 0x7f00_0000;
const SLOT: u32 = 0xff_ffff;

const HIGHEST: u32 = 3;
const STATES: usize = 4;

type Purge = unsafe extern "win64" fn();
type Dropped = unsafe extern "win64" fn(usize, usize);

thread_local! {
    static LATE: RefCell<[Vec<usize>; STATES]> = RefCell::default();
}

unsafe fn give_back(item: usize) {
    unsafe {
        let pool = global::<usize>(POOL);
        let offset = item.wrapping_sub(read(pool)) as u64;
        let slot = (offset / u64::from(read::<u32>(pool + 8))) as u32;
        let marks = read::<usize>(pool + 0x28);
        let next = (read::<u32>(marks + slot as usize * 4) & TURN | slot).wrapping_add(SLOT + 1);
        let mark = if next & TURN != 0 {
            next
        } else {
            slot & SLOT | SLOT + 1
        };
        let slot = mark & SLOT;
        let free = &*((pool + 0x20) as *const AtomicU64);
        let mut head = free.load(Ordering::Relaxed);
        (*((pool + 0x10) as *const AtomicU32)).fetch_sub(1, Ordering::SeqCst);
        loop {
            let marks = read::<usize>(pool + 0x28);
            write(marks + slot as usize * 4, head as u32 & SLOT | mark & TURN);
            let first = (head & !u64::from(u32::MAX) | u64::from(slot)).wrapping_add(1 << 32);
            match free.compare_exchange(head, first, Ordering::SeqCst, Ordering::Relaxed) {
                Ok(_) => break,
                Err(now) => head = now,
            }
        }
        if read::<usize>(pool + 0x18) != 0 {
            title::<Dropped>(0x18_9080)(pool, item);
        }
    }
}

unsafe fn close(at: usize) {
    unsafe {
        write(global::<usize>(LIST) + at * 8, 0usize);
        let last = global::<u16>(COUNT).wrapping_sub(1);
        write(base() + COUNT, last);
        let items = global::<usize>(LIST);
        let moved = read::<usize>(items + usize::from(last) * 8);
        write(items + at * 8, moved);
    }
}

#[inline(always)]
unsafe fn state(item: usize) -> u32 {
    unsafe { read::<u32>(item + 4) & (DROPPED | HIGHEST) }
}

unsafe fn once() -> (usize, usize) {
    LATE.with_borrow_mut(|late| unsafe {
        late.iter_mut().for_each(Vec::clear);
        let mut items = global::<*mut usize>(LIST);
        let mut count = usize::from(global::<u16>(COUNT));
        if count == 0 {
            return (0, 0);
        }
        let mut ends = [0; STATES + 1];
        let mut last = HIGHEST;
        let (mut at, mut out) = (0, 0);
        loop {
            let left = std::slice::from_raw_parts(items.add(at), count - at);
            let kept = left
                .iter()
                .take_while(|&&item| item != 0 && state(item) == last)
                .count();
            if at != out {
                std::ptr::copy(items.add(at), items.add(out), kept);
            }
            at += kept;
            out += kept;
            if at == count {
                break;
            }
            let item = *items.add(at);
            if item == 0 && at == out {
                title::<Purge>(JOB)();
                return (count, 0);
            }
            let state = state(item);
            if state & DROPPED != 0 {
                give_back(item);
                close(at);
                items = global(LIST);
                count = usize::from(global::<u16>(COUNT));
            } else if state > last {
                late[state as usize].push(item);
                at += 1;
            } else {
                while last > state {
                    ends[last as usize] = out;
                    last -= 1;
                }
            }
        }
        ends[..=last as usize].fill(out);
        let moved = count - out;
        let mut to = count;
        for (state, late) in late.iter().enumerate() {
            let run = ends[state + 1]..ends[state];
            to -= late.len();
            std::ptr::copy_nonoverlapping(late.as_ptr(), items.add(to), late.len());
            to -= run.len();
            if to == run.start {
                break;
            }
            std::ptr::copy(items.add(run.start), items.add(to), run.len());
        }
        (count, moved)
    })
}

unsafe extern "win64" fn purge() {
    unsafe { once() };
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = [
        Code(
            0x55ab1d0,
            0x55ab1e5,
            "2fa0591b720f5b5e0b11f10b550630ccde027187fff971721095ce7413d62959",
        ),
        Code(
            0x55ab1f0,
            0x55ab34d,
            "9c5c5c3e0ad9bcdc93f2e8efce04c442e7eca4061ed3c14a56b61469a1474d5a",
        ),
    ];
    let with = purge as *const () as usize;
    if same("resource purge", &known) {
        place(
            "sweeps_purge",
            &[],
            &[call("sweeps_purge", 0x22a_1bb4, JOB, with)],
        )?;
    }
    Ok(())
}
