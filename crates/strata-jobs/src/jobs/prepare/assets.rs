use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const PAGE: u32 = 12;
const PAGES: usize = 4096;
const TURN: u64 = (1 << 28) - 1;

static ARENA: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static TURNS: [AtomicU32; PAGES] = [const { AtomicU32::new(0) }; PAGES];

pub fn open(arena: Range<usize>) {
    if arena.end >> 40 == 0 {
        ARENA[0].store(arena.start, Ordering::Relaxed);
        ARENA[1].store(arena.end, Ordering::Release);
    }
}

pub fn released(at: usize, len: usize) {
    let start = ARENA[0].load(Ordering::Relaxed);
    let Some(offset) = at.checked_sub(start).filter(|_| len != 0) else {
        return;
    };
    let first = offset >> PAGE;
    let last = (offset + len - 1) >> PAGE;
    for page in first..=last.min(first + PAGES - 1) {
        TURNS[page % PAGES].fetch_add(1, Ordering::Release);
    }
}

#[inline(always)]
fn turn(offset: usize) -> u32 {
    TURNS[(offset >> PAGE) % PAGES].load(Ordering::Acquire)
}

#[inline(always)]
pub(in crate::jobs) fn seal(at: usize) -> Option<u64> {
    let end = ARENA[1].load(Ordering::Acquire);
    let start = ARENA[0].load(Ordering::Relaxed);
    ((start..end).contains(&at) && at.is_multiple_of(16))
        .then(|| (at as u64 >> 4) << 28 | u64::from(turn(at - start)) << 1 & TURN)
}

#[inline(always)]
pub(super) fn spread(seal: u64) -> u64 {
    (seal >> 28).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}
