use crate::jobs::image::{base, over, unchanged};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const PIECES: usize = 0x9a6_2720;
const OWN: [u8; 8] = [1, 5, 3, 1, 3, 10, 10, 5];
const FINER: [u8; 8] = [1, 10, 10, 1, 10, 10, 10, 5];

type Spread = unsafe extern "win64" fn(*mut u8, u32, *mut u8);

static BASE: OnceLock<usize> = OnceLock::new();
static SPREAD: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn spread(stages: *mut u8, stage: u32, group: *mut u8) {
    let pieces = if !group.is_null() { FINER } else { OWN };
    unsafe {
        let table = &*((BASE.get().unwrap() + PIECES) as *const AtomicU64);
        let pieces = u64::from_le_bytes(pieces);
        let now = table.load(Ordering::Relaxed);
        if now != 0 && now != pieces {
            table.store(pieces, Ordering::Relaxed);
        }
        std::mem::transmute::<usize, Spread>(SPREAD.load(Ordering::Acquire))(stages, stage, group);
    }
}

pub(super) fn install() {
    let same = unchanged(
        0x73_c5a0,
        0x73_c72d,
        "93ed433552b12d4205f4ab9b26b76e282bd146533afca2783a6ee759c849d1f4",
    ) && unchanged(
        0x22_51e0,
        0x22_52b6,
        "1908e963bfcd504a9b9b4e4332d3ad230fabb51353e455a9ffb3760c57dc3a4a",
    );
    if !same {
        crate::log::warn!("body: keeping the title's condition pieces, instructions differ");
        return;
    }
    if BASE.set(base()).is_err() {
        return;
    }
    over(
        "condition pieces",
        0x73_c5a0,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        &[],
        spread as *const () as usize,
        &SPREAD,
    );
}
