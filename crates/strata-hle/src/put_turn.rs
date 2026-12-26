//! A thread that puts an entry into one of the title's queues waits for the
//! one ahead of it without holding its core.
//!
//! GPL-3.0-or-later. The title's put (`+0x2425d0`, `(queue, entry)`) takes a
//! place with one counter (`queue+0x12`), writes the entry there, and opens
//! the places in order with a second (`queue+0x14`): it waits until the place
//! before its own is open, with `lock cmpxchg` again and again and no pause.
//! When the thread ahead loses its core between the two, all behind it spin
//! on the cores there are and the one they wait for does not run. A console
//! gives each worker its core; eight cores that also translate the title's
//! graphics do not.
//!
//! The wait is a jump to ours, which does the same exchange: it spins with a
//! pause at first, then yields the core, then sleeps until the thread that
//! opens the place before wakes it. The places, their order and the entries
//! are the title's. `STRATA_PUT_TURN=0` leaves the spin.

use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

/// The put: `push r14; push rsi; push rdi; push rbp; push rbx; sub rsp, 20h`.
const PUT: usize = 0x0024_25d0;
const PUT_ENTRY: [u8; 10] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20];
/// `mov eax, edi; lock cmpxchg [rsi+14h], dx; jne` back, and the epilogue:
/// `add rsp, 20h; pop rbx; pop rbp; pop rdi; pop rsi; pop r14; ret`.
const WAIT: usize = 0x0024_26c3;
const WAIT_CODE: [u8; 21] = [
    0x89, 0xf8, 0x66, 0xf0, 0x0f, 0xb1, 0x56, 0x14, 0x75, 0xf6, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0x5d,
    0x5f, 0x5e, 0x41, 0x5e, 0xc3,
];
/// A far jump's length: the wait and the epilogue's first instruction.
const REPLACED: usize = 14;

/// Turns spun with a pause, then turns yielded, before a turn sleeps.
const SPINS: u32 = 64;
const YIELDS: u32 = 16;
/// The longest sleep without being woken (ms): only a bound, for a counter
/// other code than the put moves.
const LONGEST_MS: u32 = 2;

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use std::sync::atomic::AtomicU32;

    #[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
    unsafe extern "system" {
        fn WaitOnAddress(at: *const c_void, was: *const c_void, size: usize, ms: u32) -> i32;
        fn WakeByAddressAll(at: *const c_void);
    }

    pub fn wait(at: &AtomicU32, was: u32, ms: u32) {
        // SAFETY: both addresses are of live 4-byte values, only read.
        unsafe { WaitOnAddress(at.as_ptr().cast(), (&raw const was).cast(), 4, ms) };
    }

    pub fn wake(at: &AtomicU32) {
        // SAFETY: the address is only looked up.
        unsafe { WakeByAddressAll(at.as_ptr().cast()) };
    }
}

#[cfg(not(windows))]
mod os {
    use std::sync::atomic::AtomicU32;

    pub fn wait(_at: &AtomicU32, _was: u32, ms: u32) {
        std::thread::sleep(std::time::Duration::from_millis(u64::from(ms.min(1))));
    }

    pub fn wake(_at: &AtomicU32) {}
}

/// Where threads sleep until the place they wait for opens.
#[repr(align(64))]
struct Bed {
    /// Changed by each waking.
    call: AtomicU32,
    /// Threads in it or about to be.
    sleepers: AtomicU32,
}

/// By queue and place: who opens a place wakes only the thread whose turn it
/// is, and any that shares its bed, which looks again and goes back.
struct Beds([Bed; 256]);

static BEDS: Beds = Beds::new();

impl Beds {
    const fn new() -> Self {
        Self(
            [const {
                Bed {
                    call: AtomicU32::new(0),
                    sleepers: AtomicU32::new(0),
                }
            }; 256],
        )
    }

    fn of(&self, counter: &AtomicU16, place: u16) -> &Bed {
        let at = counter.as_ptr() as usize;
        &self.0[((at >> 4) ^ (at >> 12)).wrapping_add(usize::from(place)) % 256]
    }

    /// Sleeps until `mine` is woken for, unless it is open already.
    fn sleep(&self, counter: &AtomicU16, mine: u16, most_ms: u32) {
        let bed = self.of(counter, mine);
        // Said before the counter is read again, both in the one order of
        // `SeqCst`: an opener sees this thread, or this thread the opening.
        bed.sleepers.fetch_add(1, Ordering::SeqCst);
        let call = bed.call.load(Ordering::SeqCst);
        if counter.load(Ordering::SeqCst) != mine {
            os::wait(&bed.call, call, most_ms);
        }
        bed.sleepers.fetch_sub(1, Ordering::SeqCst);
    }

    fn wake(&self, counter: &AtomicU16, place: u16) {
        let bed = self.of(counter, place);
        if bed.sleepers.load(Ordering::SeqCst) != 0 {
            bed.call.fetch_add(1, Ordering::SeqCst);
            os::wake(&bed.call);
        }
    }
}

/// Waits that slept, and the longest of them (us).
static SLEPT: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);

/// In place of the wait: `counter` is the queue's second counter, `mine` the
/// place before this thread's, `next` its own.
extern "system" fn open_in_turn(counter: usize, mine: u32, next: u32) {
    // SAFETY: the 16-bit counter the title's `lock cmpxchg` changes.
    let counter = unsafe { &*(counter as *const AtomicU16) };
    let (mine, next) = (mine as u16, next as u16);
    let open = || {
        counter
            .compare_exchange(mine, next, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    };
    let mut turn = 0u32;
    let mut slept: Option<Instant> = None;
    while !open() {
        if turn < SPINS {
            std::hint::spin_loop();
        } else if turn < SPINS + YIELDS {
            std::thread::yield_now();
        } else {
            slept.get_or_insert_with(Instant::now);
            BEDS.sleep(counter, mine, LONGEST_MS);
        }
        turn = turn.saturating_add(1);
    }
    BEDS.wake(counter, next);
    if let Some(at) = slept {
        let us = at.elapsed().as_micros() as u64;
        let n = SLEPT.fetch_add(1, Ordering::Relaxed) + 1;
        let longest = LONGEST_US.fetch_max(us, Ordering::Relaxed).max(us);
        if n.is_power_of_two() {
            crate::title_fixes::say(&format!(
                "{n} puts into the title's queues slept behind the one ahead of them, the longest {:.2} ms",
                longest as f64 / 1000.0
            ));
        }
    }
}

/// What the wait jumps to: [`open_in_turn`] in the put's own frame (its
/// 20h bytes are the callee's), then the put's epilogue.
fn stub() -> Vec<u8> {
    let mut s = vec![
        0x44, 0x0f, 0xb7, 0xc2, // movzx r8d, dx
        0x0f, 0xb7, 0xd7, // movzx edx, di
        0x48, 0x8d, 0x4e, 0x14, // lea rcx, [rsi+14h]
        0x48, 0xb8, // mov rax, open_in_turn
    ];
    s.extend_from_slice(&(open_in_turn as *const () as u64).to_le_bytes());
    s.extend_from_slice(&[0xff, 0xd0, 0x89, 0xf8]); // call rax; mov eax, edi
    s.extend_from_slice(&WAIT_CODE[10..]);
    s
}

/// Places the jump in the title's image at `base`, before its code runs.
pub fn hook(base: usize, size: usize) {
    use crate::title_fixes::{far_jump, place_code, say};
    if crate::envx::var("STRATA_PUT_TURN").is_ok_and(|v| v.trim() == "0") {
        say("waits in the title's queues left as they are (STRATA_PUT_TURN=0)");
        return;
    }
    if WAIT + WAIT_CODE.len() > size {
        return;
    }
    // SAFETY: inside the mapped image (checked above).
    let entry = unsafe { std::slice::from_raw_parts((base + PUT) as *const u8, PUT_ENTRY.len()) };
    let done = entry == PUT_ENTRY
        && place_code(&stub()).is_some_and(|to| {
            let mut code = WAIT_CODE;
            code[..REPLACED].copy_from_slice(&far_jump(to));
            // SAFETY: the bytes compared first; the loop's own `jne` and the
            // test before it go to the first of them and nothing else into
            // them; no title code has run yet.
            let wrote =
                unsafe { crate::patch::write_code((base + WAIT) as *mut u8, &WAIT_CODE, &code) };
            wrote == crate::patch::PatchResult::Applied
        });
    say(if done {
        "a thread waiting its turn in one of the title's queues gives up its core"
    } else {
        "waits in the title's queues not changed: not the known build's bytes"
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_places_open_in_order_whatever_threads_put() {
        let (taken, open) = (AtomicU16::new(0), AtomicU16::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..500 {
                        let mine = taken.fetch_add(1, Ordering::SeqCst);
                        open_in_turn(
                            open.as_ptr() as usize,
                            u32::from(mine),
                            u32::from(mine.wrapping_add(1)),
                        );
                    }
                });
            }
        });
        assert_eq!(open.load(Ordering::SeqCst), 4000);
    }

    #[cfg(windows)]
    #[test]
    fn a_sleeper_is_woken_by_the_opening_and_not_by_the_clock() {
        const MOST_MS: u32 = 60_000;
        let (beds, counter) = (Beds::new(), AtomicU16::new(u16::MAX));
        let began = Instant::now();
        std::thread::scope(|s| {
            for mine in 0..8u16 {
                let (beds, counter) = (&beds, &counter);
                s.spawn(move || {
                    while counter
                        .compare_exchange(mine, mine + 1, Ordering::SeqCst, Ordering::SeqCst)
                        .is_err()
                    {
                        beds.sleep(counter, mine, MOST_MS);
                    }
                    beds.wake(counter, mine + 1);
                });
            }
            let sleepers = || {
                let count = |b: &Bed| b.sleepers.load(Ordering::SeqCst);
                beds.0.iter().map(count).sum::<u32>()
            };
            while sleepers() < 8 {
                std::thread::yield_now();
            }
            counter.store(0, Ordering::SeqCst);
            beds.wake(&counter, 0);
        });
        assert_eq!(counter.load(Ordering::SeqCst), 8);
        assert!(began.elapsed().as_millis() < u128::from(MOST_MS) / 2);
    }

    /// The put's frame and wait, run as patched: the counter moves on and the
    /// registers it saved come back.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn the_patched_wait_runs_and_returns() {
        use crate::title_fixes::{far_jump, place_code};
        let mut code = PUT_ENTRY.to_vec();
        // mov rsi, rcx; mov edi, edx; mov edx, r8d
        code.extend_from_slice(&[0x48, 0x89, 0xce, 0x89, 0xd7, 0x44, 0x89, 0xc2]);
        let mut wait = WAIT_CODE;
        wait[..REPLACED].copy_from_slice(&far_jump(place_code(&stub()).unwrap()));
        code.extend_from_slice(&wait);
        let at = place_code(&code).unwrap();
        // SAFETY: the code just placed, `(queue, mine, next)`.
        let put: extern "system" fn(*mut u16, u32, u32) -> u32 = unsafe { std::mem::transmute(at) };
        let mut queue = [0u16; 16];
        queue[10] = 7;
        assert_eq!(put(queue.as_mut_ptr(), 7, 8), 7);
        assert_eq!(put(queue.as_mut_ptr(), 8, 9), 8);
        assert_eq!(queue[10], 9);
    }
}
