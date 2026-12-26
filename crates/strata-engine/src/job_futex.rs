//! The title's job workers sleep on a word of memory instead of an event.
//! GPL-3.0-or-later.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const RETAIL_BUILD: &str = crate::RETAIL_BUILD;

/// `SysDependency::WakeWorkers(pool, count)` (`Job_PoolWakeWorkers`).
const SYSDEP_WAKE: usize = 0x4DA_4240;
/// `push r14, rsi, rdi, rbp, rbx; sub rsp, 20h; mov esi, [rcx+14h]; test rsi, rsi`.
const SYSDEP_WAKE_ENTRY: [u8; 16] = [
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x8B, 0x71, 0x14, 0x48, 0x85, 0xF6,
];
/// The worker's sleep: `mov rcx, [rsi+18h]; call 0x1784d0` (the title's
/// `WaitForSingleObject(event, INFINITE)` thunk), with the worker slot in `rsi`.
const SYSDEP_WAIT: usize = 0x221_C3B9;
const SYSDEP_WAIT_OLD: [u8; 9] = [0x48, 0x8B, 0x4E, 0x18, 0xE8, 0x0E, 0xC1, 0xF5, 0xFD];
#[cfg(test)]
const SYSDEP_WAIT_THUNK: usize = 0x17_84D0;
/// A worker slot: 0x40 bytes, its awake word at +0x10, its event at +0x18.
const SYSDEP_SLOT_STRIDE: usize = 0x40;
const SYSDEP_SLOT_AWAKE: usize = 0x10;
/// A sleeper re-checks its queues at least this often, as a lost wake's
/// backstop (the title's own wait has none).
const SYSDEP_WAIT_TIMEOUT_MS: u32 = 50;

static ORIG_SYSDEP_WAKE: AtomicUsize = AtomicUsize::new(0);
static SYSDEP_FUTEX_READY: AtomicBool = AtomicBool::new(false);

#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const std::ffi::c_void,
        compare_address: *const std::ffi::c_void,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32;
    fn WakeByAddressSingle(address: *const std::ffi::c_void);
}

/// `STRATA_JOB_FUTEX` (default on; `0`/`off`/`false`/`no` keeps the title's
/// kernel events).
fn job_futex_requested(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|o| v.eq_ignore_ascii_case(o))
    })
}

fn job_futex_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| job_futex_requested(std::env::var("STRATA_JOB_FUTEX").ok().as_deref()))
}

/// The awake word of worker `i` of the slots at `slots`.
///
/// # Safety
/// `slots` is a live SysDependency worker array with more than `i` slots.
unsafe fn sysdep_awake<'a>(slots: usize, i: usize) -> &'a std::sync::atomic::AtomicU32 {
    unsafe {
        &*((slots + i * SYSDEP_SLOT_STRIDE + SYSDEP_SLOT_AWAKE)
            as *const std::sync::atomic::AtomicU32)
    }
}

/// In place of `Job_PoolWakeWorkers(pool, count)`: `WakeByAddressSingle` on
/// the awake word of each sleeper claimed (0 -> 1) instead of `SetEvent` on
/// its kernel event. With `STRATA_SYSDEP_EXACT_WAKE` exactly `count` minus
/// those awake are claimed (`crate::thread_policy::wake_exact`).
extern "system" fn sysdep_wake_workers(pool: usize, mut count: i32) {
    if !SYSDEP_FUTEX_READY.load(Ordering::Acquire) || pool == 0 {
        // SAFETY: the function as it was, stored by the detour.
        let original: extern "system" fn(usize, i32) =
            unsafe { std::mem::transmute(ORIG_SYSDEP_WAKE.load(Ordering::Acquire)) };
        original(pool, count);
        return;
    }
    // SAFETY: `pool` is the title's SysDependency pool: its worker array at
    // +0, its worker count at +0x14 (what the original reads).
    unsafe {
        let n = ((pool + 0x14) as *const u32).read() as usize;
        if n == 0 {
            return;
        }
        let slots = (pool as *const usize).read();
        if slots == 0 {
            return;
        }
        if crate::thread_policy::exact_wake_enabled() {
            if count == 1 {
                // Same publication fence and first-sleeper order as wake_exact.
                // One awake worker satisfies the request. If none is awake,
                // a lost CAS on slot zero also means demand was covered.
                std::sync::atomic::fence(Ordering::SeqCst);
                for i in 0..n {
                    if sysdep_awake(slots, i).load(Ordering::SeqCst) != 0 {
                        return;
                    }
                }
                let first = sysdep_awake(slots, 0);
                if first
                    .compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok()
                {
                    WakeByAddressSingle((first as *const std::sync::atomic::AtomicU32).cast());
                }
                return;
            }
            if crate::thread_policy::wake_exact(
                n,
                count,
                |i| sysdep_awake(slots, i),
                |i| {
                    WakeByAddressSingle(
                        (sysdep_awake(slots, i) as *const std::sync::atomic::AtomicU32).cast(),
                    )
                },
            )
            .is_some()
            {
                return;
            }
        }
        if count > n as i32 {
            count = n as i32;
        }
        for i in 0..n {
            count -= sysdep_awake(slots, i).load(Ordering::Acquire) as i32;
            // Awake flags are 0/1. Once covered, no later slot can
            // increase demand. Avoid touching the remaining worker lines.
            if count <= 0 {
                return;
            }
        }
        for i in 0..n {
            let awake = sysdep_awake(slots, i);
            if awake.load(Ordering::Relaxed) == 0
                && awake
                    .compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok()
            {
                WakeByAddressSingle((awake as *const std::sync::atomic::AtomicU32).cast());
                count -= 1;
                if count <= 0 {
                    break;
                }
            }
        }
    }
}

/// In place of the worker's `WaitForSingleObject(slot.event, INFINITE)` at
/// `0x221C3B9` (`rcx` = the slot, from the call stub): a short spin on the
/// awake word (`crate::thread_policy::sysdep_spin_iters`, by render phase),
/// a last look at the linked pool, then `WaitOnAddress` on it.
extern "system" fn sysdep_worker_wait(slot: usize) {
    // The wait stub is installed only when the immutable futex switch is on.
    // SAFETY: `slot` is the waiting worker's own slot.
    unsafe {
        let awake = &*((slot + SYSDEP_SLOT_AWAKE) as *const std::sync::atomic::AtomicU32);
        // A producer may already have claimed us before we reach the stub.
        if awake.load(Ordering::Acquire) != 0 {
            return;
        }
        for _ in 0..crate::thread_policy::sysdep_spin_iters() {
            std::hint::spin_loop();
            if awake.load(Ordering::Acquire) != 0 {
                return;
            }
        }
        if crate::thread_policy::linked_recheck_enabled() {
            if crate::thread_policy::linked_job_waiting(slot) {
                awake.store(1, Ordering::SeqCst);
                crate::thread_policy::note_linked_recheck_hit();
                return;
            }
            // The fence and linked queue walk can overlap a wake. Avoid
            // entering WaitOnAddress if the waker has already claimed us.
            if awake.load(Ordering::Acquire) != 0 {
                return;
            }
        }
        let zero: u32 = 0;
        let _ = WaitOnAddress(
            (awake as *const std::sync::atomic::AtomicU32).cast(),
            (&zero as *const u32).cast(),
            4,
            SYSDEP_WAIT_TIMEOUT_MS,
        );
    }
}

/// `mov rcx, rsi; jmp [rip+0]` and the wait's address: what the call at
/// `0x221C3B9` runs in place of `mov rcx, [rsi+18h]; call 0x1784d0`.
fn sysdep_wait_stub(wait: usize) -> Vec<u8> {
    let mut stub = vec![0x48, 0x89, 0xF1, 0xFF, 0x25, 0, 0, 0, 0];
    stub.extend((wait as u64).to_le_bytes());
    stub
}

/// Replaces the title's SysDependency worker events with a user-space futex
/// (`STRATA_JOB_FUTEX`, default on) in the retail image at `base`: the wake
/// at `0x4DA4240` and the wait at `0x221C3B9`, both or neither (the wake
/// falls back to the title's `SetEvent` while the wait is not placed). Call
/// after `crate::joinwake::install` (it checks the wake's bytes) and
/// before the title runs.
pub fn sysdep_futex(blake3_hex: &str, base: usize) {
    crate::thread_policy::start();
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        crate::log::debug!("SysDependency futex: none for this build");
        return;
    }
    if !job_futex_enabled() {
        crate::log::info!("SysDependency futex: off (STRATA_JOB_FUTEX=0)");
        return;
    }
    let stub = sysdep_wait_stub(sysdep_worker_wait as *const () as usize);
    // SAFETY: the retail image (its hash) mapped at `base`, before any title
    // thread runs; both the detour and the stub compare their bytes first.
    unsafe {
        if let Err(e) = crate::detour::detour(
            base + SYSDEP_WAKE,
            &SYSDEP_WAKE_ENTRY,
            &[],
            sysdep_wake_workers as *const () as usize,
            &ORIG_SYSDEP_WAKE,
        ) {
            crate::log::warn!("SysDependency futex: wake detour not placed: {e}");
            return;
        }
        if let Err(e) = crate::detour::call_stub(base + SYSDEP_WAIT, &SYSDEP_WAIT_OLD, &stub) {
            crate::log::warn!(
                "SysDependency futex: wait stub not placed ({e}); wakes stay on the title's events"
            );
            return;
        }
    }
    SYSDEP_FUTEX_READY.store(true, Ordering::Release);
    crate::log::info!(
        exact_wake = crate::thread_policy::exact_wake_enabled(),
        linked_recheck = crate::thread_policy::linked_recheck_enabled(),
        "SysDependency futex: installed (STRATA_JOB_FUTEX=1)"
    );
}
