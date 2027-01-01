//! Small pools (`STRATA_FIX_EVENT_POOL`): the title's two pools that a 64-bit word
//! keeps the free places of, 40 events that a thread waits on until its batch of
//! jobs is done, and 16 locks.
//!
//! Both allocators (`+0x55D43A0` and `+0xAD5DB0`) take the lowest set bit of the
//! word and clear it with a mask they rotate in 32 bits and widen with its sign.
//! That goes wrong in three ways:
//!
//! - taking place 31 clears bits 32 to 63 too: events 32 to 39 are never given
//!   out again;
//! - taking a place from 32 on clears another bit and not its own: two batches
//!   wait on one event;
//! - with no place free the answer is place 64, past the end of the pool. What
//!   lies there is no event, so the wait for it fails at once, the batch is thrown
//!   away while its jobs still run, and one of them calls through a null pointer.
//!
//! Both are replaced whole by [`take`], which clears the bit it took and waits for
//! a place when there is none. The title gives a place back with a 64-bit
//! `lock or` (`+0x5030CD0`), which goes with it as it is. GPL-3.0-or-later.

use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed,
};
use std::time::Duration;

use super::{Change, Guard};
use crate::detour::far_jump;

/// The allocator of the events, whole.
#[rustfmt::skip]
const TAKE_EVENT: (usize, &[u8]) = (
    0x55D_43A0,
    &[
        0x48, 0x8B, 0x05, 0x59, 0x1B, 0xA1, 0x04, // mov rax, [title+9FE5F00h]
        0xF3, 0x48, 0x0F, 0xBC, 0xC8, // tzcnt rcx, rax
        0xBA, 0xFE, 0xFF, 0xFF, 0xFF, // mov edx, 0FFFFFFFEh
        0xD3, 0xC2, // rol edx, cl
        0x48, 0x63, 0xD2, // movsxd rdx, edx
        0x48, 0x21, 0xC2, // and rdx, rax
        0xF0, 0x48, 0x0F, 0xB1, 0x15, 0x3E, 0x1B, 0xA1, 0x04, // lock cmpxchg [title+9FE5F00h], rdx
        0x75, 0xE3, // jne to the tzcnt
        0x48, 0x8D, 0x05, 0xF5, 0x17, 0xA1, 0x04, // lea rax, [title+9FE5BC0h]
        0x48, 0x8D, 0x04, 0xC8, // lea rax, [rax+rcx*8]
        0xC3, // ret
    ],
);
/// The allocator of the locks, whole.
#[rustfmt::skip]
const TAKE_LOCK: (usize, &[u8]) = (
    0xAD_5DB0,
    &[
        0x48, 0x8B, 0x05, 0x51, 0x01, 0x51, 0x09, // mov rax, [title+9FE5F08h]
        0xF3, 0x48, 0x0F, 0xBC, 0xC8, // tzcnt rcx, rax
        0xBA, 0xFE, 0xFF, 0xFF, 0xFF, // mov edx, 0FFFFFFFEh
        0xD3, 0xC2, // rol edx, cl
        0x48, 0x63, 0xD2, // movsxd rdx, edx
        0x48, 0x21, 0xC2, // and rdx, rax
        0xF0, 0x48, 0x0F, 0xB1, 0x15, 0x36, 0x01, 0x51, 0x09, // lock cmpxchg [title+9FE5F08h], rdx
        0x75, 0xE3, // jne to the tzcnt
        0xC1, 0xE1, 0x05, // shl ecx, 5
        0x48, 0x8D, 0x05, 0xE2, 0xFD, 0x50, 0x09, // lea rax, [title+9FE5BC0h]
        0x48, 0x8D, 0x84, 0x01, 0x40, 0x01, 0x00, 0x00, // lea rax, [rcx+rax+140h]
        0xC3, // ret
    ],
);
/// The first instruction of each, which the jump to ours goes over.
const FIRST: usize = 7;

/// One pool: the word of its free places and its first place (offsets in the image), a place's bytes, and how many there are.
struct Pool {
    free: usize,
    first: usize,
    bytes: usize,
    places: u32,
}

const EVENTS: Pool = Pool {
    free: 0x9FE_5F00,
    first: 0x9FE_5BC0,
    bytes: 8,
    places: 40,
};
const LOCKS: Pool = Pool {
    free: 0x9FE_5F08,
    first: 0x9FE_5D00,
    bytes: 0x20,
    places: 16,
};
// The places of the two and their words lie one behind the other: neither count can be larger.
const _: () = assert!(EVENTS.first + EVENTS.bytes * EVENTS.places as usize == LOCKS.first);
const _: () = assert!(LOCKS.first + LOCKS.bytes * LOCKS.places as usize == EVENTS.free);

/// The image's base, set before the replacements go in.
static BASE: AtomicUsize = AtomicUsize::new(0);
/// Whether the log has said that a pool was empty.
static SAID: AtomicBool = AtomicBool::new(false);

/// Takes the lowest of the `places` that `free` has a bit set for, and clears that bit alone. Waits while there is none.
fn take(free: &AtomicU64, places: u32) -> usize {
    let ours = (1u64 << places) - 1;
    let mut waits = 0u32;
    let mut now = free.load(Acquire);
    loop {
        if now & ours == 0 {
            wait(waits);
            waits = waits.saturating_add(1);
            now = free.load(Acquire);
            continue;
        }
        let place = (now & ours).trailing_zeros();
        match free.compare_exchange_weak(now, now & !(1u64 << place), AcqRel, Acquire) {
            Ok(_) => return place as usize,
            Err(other) => now = other,
        }
    }
}

/// One step of a wait after `waits` others: short at first, then it lets other threads run, those of a lower priority too.
fn wait(waits: u32) {
    match waits {
        0..64 => std::hint::spin_loop(),
        64..1024 => std::thread::yield_now(),
        _ => {
            if !SAID.swap(true, Relaxed) {
                crate::log::warn!(
                    "guards: every place of a pool of the title was in use; a thread waited for one (said once)"
                );
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Pool {
    /// The address of the place taken.
    fn take(&self) -> usize {
        let base = BASE.load(Relaxed);
        // SAFETY: the pool's word in the mapped image, aligned; the title changes it with locked instructions only.
        let free = unsafe { AtomicU64::from_ptr((base + self.free) as *mut u64) };
        base + self.first + take(free, self.places) * self.bytes
    }
}

/// In place of the events' allocator.
extern "system" fn take_event() -> usize {
    EVENTS.take()
}

/// In place of the locks' allocator.
extern "system" fn take_lock() -> usize {
    LOCKS.take()
}

/// The places and what goes there.
pub(super) fn guard(base: usize) -> Guard {
    BASE.store(base, Relaxed);
    let whole = |(at, old): (usize, &'static [u8]), ours: usize| {
        // The rest of each function is not reached any more.
        Change::jump(at, old, far_jump(ours).to_vec())
    };
    Guard {
        switch: "STRATA_FIX_EVENT_POOL",
        what: "too many batches of jobs at once",
        anchors: Vec::new(),
        changes: vec![
            whole(TAKE_EVENT, take_event as *const () as usize),
            whole(TAKE_LOCK, take_lock as *const () as usize),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::SeqCst;
    use std::sync::mpsc;

    fn full(pool: &Pool) -> u64 {
        (1 << pool.places) - 1
    }

    #[test]
    fn every_place_is_taken_and_only_its_bit_goes() {
        for pool in [&EVENTS, &LOCKS] {
            // Bits past the pool, as the title's own allocator left them, are neither taken nor changed.
            for past in [0, !full(pool)] {
                for place in 0..pool.places {
                    let bit = 1u64 << place;
                    let above = full(pool) & !(bit - 1);
                    for (before, after) in [(bit, 0), (above, above & !bit)] {
                        let free = AtomicU64::new(before | past);
                        assert_eq!(take(&free, pool.places), place as usize);
                        assert_eq!(
                            free.load(SeqCst),
                            after | past,
                            "place {place} of {}",
                            pool.places
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_full_pool_gives_each_place_once() {
        for pool in [&EVENTS, &LOCKS] {
            let free = AtomicU64::new(full(pool));
            let taken: Vec<usize> = (0..pool.places).map(|_| take(&free, pool.places)).collect();
            assert_eq!(taken, (0..pool.places as usize).collect::<Vec<_>>());
            assert_eq!(free.load(SeqCst), 0);
        }
    }

    #[test]
    fn with_no_place_free_it_waits_for_one() {
        for (pool, given) in [(&EVENTS, 35), (&EVENTS, 0), (&LOCKS, 15)] {
            // A bit past the pool is no place.
            let past = 1u64 << pool.places;
            let free = AtomicU64::new(past);
            let (said, answer) = mpsc::channel();
            std::thread::scope(|s| {
                s.spawn(|| said.send(take(&free, pool.places)).unwrap());
                assert!(
                    answer.recv_timeout(Duration::from_millis(50)).is_err(),
                    "a place where there is none"
                );
                free.fetch_or(1 << given, SeqCst);
                assert_eq!(answer.recv(), Ok(given));
            });
            assert_eq!(free.load(SeqCst), past);
        }
    }

    /// Threads that take places with `take`, hold them for a moment and give them back as the title does. `free` is the
    /// pool's word.
    fn crowd(pool: &Pool, free: &AtomicU64, take: impl Fn() -> usize + Sync) {
        const THREADS: usize = 12;
        let held: Vec<AtomicBool> = (0..pool.places).map(|_| AtomicBool::new(false)).collect();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    // Up to four places at once. Another one is asked for only while there are more than threads, so
                    // that those which hold some never wait for each other.
                    for round in 0..2_000 {
                        let mut mine = vec![take()];
                        for _ in 0..round % 4 {
                            if (free.load(SeqCst) & full(pool)).count_ones() as usize > THREADS {
                                mine.push(take());
                            }
                        }
                        for &place in &mine {
                            assert!(!held[place].swap(true, SeqCst), "place {place} given twice");
                        }
                        for place in mine {
                            held[place].store(false, SeqCst);
                            free.fetch_or(1 << place, SeqCst);
                        }
                    }
                });
            }
        });
        assert_eq!(free.load(SeqCst), full(pool), "a place lost");
    }

    #[test]
    fn threads_never_share_a_place_and_lose_none() {
        for pool in [&EVENTS, &LOCKS] {
            let free = AtomicU64::new(full(pool));
            crowd(pool, &free, || take(&free, pool.places));
        }
        // Fewer places than threads: some always wait.
        let few = Pool { places: 3, ..LOCKS };
        let free = AtomicU64::new(full(&few));
        crowd(&few, &free, || take(&free, few.places));
    }
}
