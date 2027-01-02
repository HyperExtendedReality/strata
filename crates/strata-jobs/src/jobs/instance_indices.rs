use super::image::{Code, base, over, read, same};
use std::cell::Cell;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);
static RESET: AtomicUsize = AtomicUsize::new(0);
static EPOCH: AtomicU32 = AtomicU32::new(1);

const BLOCK: u16 = 16;
const SPARE: u32 = 64 * BLOCK as u32;
const NONE: u32 = 0xffff;

#[derive(Clone, Copy)]
struct Held {
    epoch: u32,
    next: u16,
    end: u16,
}

thread_local! {
    static HELD: Cell<Held> = const { Cell::new(Held { epoch: 0, next: 0, end: 0 }) };
}

type Next = unsafe extern "win64" fn() -> u32;
type Reset = unsafe extern "win64" fn();

unsafe extern "win64" fn next() -> u32 {
    unsafe {
        let epoch = EPOCH.load(Ordering::Acquire);
        let mut held = HELD.get();
        if held.epoch != epoch || held.next == held.end {
            let base = base();
            let used = AtomicU16::from_ptr((base + 0x840_6478) as *mut u16);
            let limit = read::<u32>(base + 0x840_643c).min(NONE);
            if u32::from(used.load(Ordering::Relaxed)) + SPARE < limit {
                let first = used.fetch_add(BLOCK, Ordering::SeqCst);
                held = Held {
                    epoch,
                    next: first,
                    end: first + BLOCK,
                };
            }
        }
        if held.epoch == epoch && held.next != held.end {
            let index = held.next;
            held.next += 1;
            HELD.set(held);
            return u32::from(index);
        }
        std::mem::transmute::<usize, Next>(NEXT.load(Ordering::Acquire))()
    }
}

unsafe extern "win64" fn reset() {
    unsafe { std::mem::transmute::<usize, Reset>(RESET.load(Ordering::Acquire))() };
    EPOCH.fetch_add(1, Ordering::AcqRel);
}

pub(super) fn install() {
    let code = [
        Code(
            0x4e4_62a0,
            0x4e4_62c1,
            "cfa25e41a39b8c925b43f3afad56db763e2ddfcb13fbec9115d05ef731c82238",
        ),
        Code(
            0x30_71d0,
            0x30_71ef,
            "d783680ded7a14e5c20bf3cec21e1155469931435ec1cde7590a9bb11d61357f",
        ),
    ];
    if !same("instance indices", &code) {
        return;
    }
    let follows = over(
        "instance index reset",
        0x30_71d0,
        &[0x31, 0xc0, 0x66, 0x89, 0x05, 0xa5, 0xf2, 0x0f, 0x08],
        &[5],
        reset as *const () as usize,
        &RESET,
    );
    if follows {
        over(
            "instance indices",
            0x4e4_62a0,
            &[
                0x66, 0xb8, 0x01, 0x00, 0x66, 0xf0, 0x0f, 0xc1, 0x05, 0xcb, 0x01, 0x5c, 0x03,
            ],
            &[9],
            next as *const () as usize,
            &NEXT,
        );
    }
}
