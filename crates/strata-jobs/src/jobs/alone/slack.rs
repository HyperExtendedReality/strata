use crate::jobs::image::{Code, base, read, same, title, write};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

const HEAP: usize = 0x9e4_e9d8;
const OUTSIDE: usize = 0x9e4_ea60;
const END: usize = 0x8;
const CURSOR: usize = 0x10;
const FREE: usize = 0x18;
const NEXT: usize = 0x18;
const DEEP: usize = 512;

static READY: OnceLock<()> = OnceLock::new();
static SWEEPING: AtomicBool = AtomicBool::new(false);

type Unlink = unsafe extern "win64" fn(usize, usize);
type Push = unsafe extern "win64" fn(usize, usize, usize);

fn size(head: u64) -> usize {
    (head >> 16) as usize & 0xffff_ffff_fff0
}

unsafe fn roomy(heap: usize, least: usize) -> bool {
    let mut hole = unsafe { read::<usize>(heap + FREE) };
    for depth in 0..DEEP {
        if hole == 0 {
            return false;
        }
        let bytes = size(unsafe { read(hole) });
        if bytes >= least {
            if depth != 0 {
                unsafe {
                    title::<Unlink>(0x4dd_64b0)(heap, hole);
                    title::<Push>(0x4dd_6480)(heap, hole, bytes);
                }
            }
            return true;
        }
        hole = unsafe { read(hole + NEXT) };
    }
    false
}

pub(in super::super) unsafe fn compact(sweep: impl FnOnce()) {
    if READY.get().is_none() {
        return sweep();
    }
    let heap = base() + HEAP;
    let (start, end) = unsafe { (read::<usize>(heap), read::<usize>(heap + END)) };
    let outside = unsafe { read::<usize>(base() + OUTSIDE) };
    if !SWEEPING.load(Ordering::Relaxed) {
        if outside == 0 && unsafe { roomy(heap, (end - start) / 4) } {
            return;
        }
        SWEEPING.store(true, Ordering::Relaxed);
        unsafe { write(heap + CURSOR, end) };
    }
    sweep();
    if unsafe { read::<usize>(heap + CURSOR) } >= end {
        SWEEPING.store(false, Ordering::Relaxed);
    }
}

pub(super) fn install() {
    let known = [
        Code(
            0x4dd_62a0,
            0x4dd_6447,
            "1a3e09f228524fbd6b6177949b0fa7e3e68b5bd9f742387dd2c09cfc02748ca7",
        ),
        Code(
            0x4dd_6480,
            0x4dd_64b0,
            "35ae3fab1d72b8750fe64751fbfadc9eafc6835cee5bc601a248590c085a1b36",
        ),
        Code(
            0x4dd_64b0,
            0x4dd_64f2,
            "0866df857dafb47bbec559da7afad028bbb3fca55ede991e1b6cb0fb65fad5c8",
        ),
        Code(
            0x4dd_6500,
            0x4dd_667a,
            "53132a465d60be8dd5e5c8841ce9039dfd2d788864a954c0c9b565faef083992",
        ),
        Code(
            0x47a_e0a0,
            0x47a_e0cd,
            "e07a1709cc057a68f96969bfc00444600ca45d08d33ca81066bbe1919a05d9e5",
        ),
    ];
    if same("heap slack", &known) {
        let _ = READY.set(());
    }
}
