//! A batch of the frame task graph that finds every context of its pool taken
//! waits for one, where the title asserts and the process ends.
//!
//! The take (title+0x8f65b0) jumps to an `int3` when the pool's free list is
//! empty. The vectored handler then waits until another thread has given a
//! context back, and lets the take go on at its own load of the list's head.
//! Takes that wait side by side still settle it with the title's
//! `lock cmpxchg`: nothing is taken, changed or skipped here. After
//! [`WAIT_MOST`] the crash is reported as before.
//!
//! The interrupted thread can hold any lock, the allocator's and the log's
//! too, so the handler only sleeps and reads the pool through the kernel. How
//! often it waited is for others to say ([`frame_batch_waits`]).
// GPL-3.0-or-later.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, GetLastError, SetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};
use windows_sys::Win32::System::Threading::Sleep;

use crate::host::diagnostic_bytes;

/// The image this is written for.
const TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The image's pointer to the pool, and in the pool the free list's head: the
/// first free context's index in the low half ([`FREE_NONE`]: none is free),
/// a count of the changes in the high half.
const POOL_POINTER: usize = 0x99a_ad38;
const FREE_HEAD: usize = 0x20;
const FREE_NONE: u32 = 0x1_fffe;

/// The take's load and test of the head, and the `int3` it jumps to when no
/// context is free. The code between them changes only registers that the load
/// and what follows set again.
const RETEST_RVA: usize = 0x8f_6607;
const RETEST_CODE: [u8; 22] = [
    0x48, 0x8b, 0x0d, 0x2a, 0x47, 0x0b, 0x09, 0x48, 0x8b, 0x41, 0x20, 0x3d, 0xfe, 0xff, 0x01, 0x00,
    0x0f, 0x84, 0xca, 0x01, 0x00, 0x00,
];
const BREAK_RVA: usize = 0x8f_67e7;

/// `rsi` on the way from the test (set at title+0x8f65d6). The take's other
/// jump to the same `int3`, for a pool without storage after a context was
/// taken, comes with 0 and is left alone.
const EMPTY_RSI: u64 = 0xffff_ffff_0000_0000;

/// A pool that stays empty this long is stuck, and the crash is reported.
const WAIT_MOST: Duration = Duration::from_secs(5);

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static EMPTY_TAKES: AtomicU64 = AtomicU64::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);

/// Turns the wait on for one mapped image. Call before running title code,
/// with the original title hash and the mapped base.
pub fn enable_frame_batch_take(hash: &str, base: usize) -> bool {
    let enabled = hash == TITLE_HASH && matches_image(base);
    TITLE_BASE.store(if enabled { base } else { 0 }, Ordering::Relaxed);
    enabled
}

/// The takes so far that found every context taken, and the µs they waited
/// in all (a wait is added when it ends, with 1 at least).
pub fn frame_batch_waits() -> (u64, u64) {
    (
        EMPTY_TAKES.load(Ordering::Relaxed),
        WAITED_US.load(Ordering::Relaxed),
    )
}

fn matches_image(base: usize) -> bool {
    base != 0
        && base.checked_add(RETEST_RVA).and_then(diagnostic_bytes) == Some(RETEST_CODE)
        && base.checked_add(BREAK_RVA).and_then(diagnostic_bytes) == Some([0xcc])
}

/// Whether the title's test of the head would pass now; `None` without a pool.
fn free(base: usize) -> Option<bool> {
    let pool = usize::from_le_bytes(diagnostic_bytes(base.checked_add(POOL_POINTER)?)?);
    if pool == 0 {
        return None;
    }
    let head = u32::from_le_bytes(diagnostic_bytes(pool.checked_add(FREE_HEAD)?)?);
    Some(head != FREE_NONE)
}

pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = TITLE_BASE.load(Ordering::Relaxed);
    base != 0
        && recover_within(base, fault, ctx, WAIT_MOST, || {
            // SAFETY: a time in milliseconds, no pointers.
            unsafe { Sleep(1) };
        })
}

fn recover_within(
    base: usize,
    fault: &EXCEPTION_RECORD,
    ctx: &mut CONTEXT,
    most: Duration,
    mut pause: impl FnMut(),
) -> bool {
    // Windows can report the `int3` itself or the byte after it.
    let at_break = |pc: usize| pc == base + BREAK_RVA || pc == base + BREAK_RVA + 1;
    if fault.ExceptionCode != EXCEPTION_BREAKPOINT
        || fault.ExceptionFlags != 0
        || !at_break(fault.ExceptionAddress as usize)
        || !at_break(ctx.Rip as usize)
        || ctx.Rax as u32 != FREE_NONE
        || ctx.Rsi != EMPTY_RSI
    {
        return false;
    }
    // The title's code goes on as if nothing had happened: its last error too.
    // SAFETY: this thread's last error only.
    let last = unsafe { GetLastError() };
    let retry = matches_image(base) && {
        EMPTY_TAKES.fetch_add(1, Ordering::Relaxed);
        let start = Instant::now();
        let given_back = loop {
            match free(base) {
                Some(true) => break true,
                Some(false) if start.elapsed() < most => pause(),
                _ => break false,
            }
        };
        WAITED_US.fetch_add(
            (start.elapsed().as_micros() as u64).max(1),
            Ordering::Relaxed,
        );
        given_back
    };
    // SAFETY: as above.
    unsafe { SetLastError(last) };
    if retry {
        ctx.Rip = (base + RETEST_RVA) as u64;
    }
    retry
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    /// The tests share [`TITLE_BASE`] and the counts.
    static ONE: Mutex<()> = Mutex::new(());

    fn one() -> MutexGuard<'static, ()> {
        ONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn the_checked_code_reads_the_pool_and_branches_to_the_breakpoint() {
        let displacement =
            |at: usize| i32::from_le_bytes(RETEST_CODE[at..at + 4].try_into().unwrap()) as isize;
        assert_eq!(
            (RETEST_RVA + 7).wrapping_add_signed(displacement(3)),
            POOL_POINTER
        );
        assert_eq!(RETEST_CODE[10] as usize, FREE_HEAD);
        assert_eq!(displacement(12) as u32, FREE_NONE);
        assert_eq!(
            (RETEST_RVA + RETEST_CODE.len()).wrapping_add_signed(displacement(18)),
            BREAK_RVA
        );
    }

    #[test]
    fn only_the_take_from_the_empty_pool_goes_on() {
        let _one = one();
        let mut image = vec![0u8; POOL_POINTER + size_of::<usize>()];
        let base = image.as_mut_ptr() as usize;
        image[RETEST_RVA..RETEST_RVA + RETEST_CODE.len()].copy_from_slice(&RETEST_CODE);
        assert!(!enable_frame_batch_take(TITLE_HASH, base)); // no int3 there
        image[BREAK_RVA] = 0xcc;
        image[RETEST_RVA] ^= 1;
        assert!(!enable_frame_batch_take(TITLE_HASH, base));
        image[RETEST_RVA] ^= 1;
        assert!(!enable_frame_batch_take("another build", base));
        assert!(!enable_frame_batch_take(TITLE_HASH, usize::MAX));
        assert!(enable_frame_batch_take(TITLE_HASH, base));

        // SAFETY: the Windows records contain only integers, pointers and byte arrays.
        let (mut ctx, mut fault): (CONTEXT, EXCEPTION_RECORD) = unsafe { std::mem::zeroed() };
        let pc = base + BREAK_RVA;
        ctx.Rip = pc as u64;
        ctx.Rax = 0x1234_5678_0000_0000 | u64::from(FREE_NONE);
        ctx.Rsi = EMPTY_RSI;
        fault.ExceptionCode = EXCEPTION_BREAKPOINT;
        fault.ExceptionAddress = pc as *mut _;
        let no_wait = || panic!("waited");
        assert!(!recover_within(base, &fault, &mut ctx, WAIT_MOST, no_wait)); // no pool yet
        // A pool that cannot be read: no wait, and the last error is kept.
        image[POOL_POINTER..].copy_from_slice(&1usize.to_le_bytes());
        // SAFETY: this thread's last error only, here and below.
        unsafe { SetLastError(42) };
        assert!(!recover_within(base, &fault, &mut ctx, WAIT_MOST, no_wait));
        assert_eq!(unsafe { GetLastError() }, 42);

        let mut pool = [0u64; FREE_HEAD / 8 + 1];
        image[POOL_POINTER..].copy_from_slice(&(pool.as_mut_ptr() as usize).to_le_bytes());
        let head = &mut pool[FREE_HEAD / 8];
        *head = 0x1234_0000_0000 | u64::from(FREE_NONE);
        assert!(!recover_within(
            base,
            &fault,
            &mut ctx,
            Duration::ZERO,
            no_wait
        )); // still empty
        assert_eq!(ctx.Rip, pc as u64);

        // A context comes back during the first pause.
        unsafe { SetLastError(0x1234_5678) };
        let before = frame_batch_waits();
        assert!(recover_within(base, &fault, &mut ctx, WAIT_MOST, || {
            assert_eq!(*head as u32, FREE_NONE);
            *head = 2;
            unsafe { SetLastError(0xdead_beef) };
        }));
        assert_eq!(unsafe { GetLastError() }, 0x1234_5678);
        assert_eq!(ctx.Rip, (base + RETEST_RVA) as u64);
        assert_eq!(frame_batch_waits().0, before.0 + 1);

        // A free context excuses nothing else that ends at the same place.
        ctx.Rip = (pc + 1) as u64;
        fault.ExceptionFlags = 1;
        assert!(!recover(&fault, &mut ctx));
        fault.ExceptionFlags = 0;
        fault.ExceptionAddress = (pc - 1) as *mut _;
        assert!(!recover(&fault, &mut ctx));
        fault.ExceptionAddress = (pc + 1) as *mut _;
        ctx.Rsi = 0; // the pool has no storage
        assert!(!recover(&fault, &mut ctx));
        ctx.Rsi = EMPTY_RSI;
        ctx.Rax = u64::from(FREE_NONE | 0x2_0000);
        assert!(!recover(&fault, &mut ctx));
        ctx.Rax = u64::from(FREE_NONE);
        image[BREAK_RVA] = 0x90;
        assert!(!recover(&fault, &mut ctx));
        image[BREAK_RVA] = 0xcc;
        assert_eq!(ctx.Rip, (pc + 1) as u64);
        assert!(recover(&fault, &mut ctx));
        assert_eq!(ctx.Rip, (base + RETEST_RVA) as u64);
        assert!(!recover(&fault, &mut ctx)); // no longer at the int3
        assert!(!enable_frame_batch_take("another build", base));
        ctx.Rip = pc as u64;
        assert!(!recover(&fault, &mut ctx));
    }

    /// The title's own load, test and jump, run into a real `int3`: Windows,
    /// our handler, the wait and the way back.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_real_breakpoint_waits_for_the_context_another_thread_gives_back() {
        use std::ptr::null;
        use std::sync::atomic::AtomicU64;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, RemoveVectoredExceptionHandler,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS,
            PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const PAGE: usize = 0x1000;

        let _one = one();
        let pool: [AtomicU64; FREE_HEAD / 8 + 1] =
            [const { AtomicU64::new(7 << 32 | FREE_NONE as u64) }; FREE_HEAD / 8 + 1];
        // SAFETY: an address range of our own with two pages in it: the
        // take's code with its `int3`, and the pointer to the pool.
        let image = unsafe {
            let image =
                VirtualAlloc(null(), POOL_POINTER + PAGE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!image.is_null());
            for (at, protection) in [
                (RETEST_RVA, PAGE_EXECUTE_READWRITE),
                (POOL_POINTER, PAGE_READWRITE),
            ] {
                let page = image.add(at & !(PAGE - 1));
                assert!(!VirtualAlloc(page.cast(), PAGE, MEM_COMMIT, protection).is_null());
            }
            let code = image.add(RETEST_RVA);
            std::ptr::copy_nonoverlapping(RETEST_CODE.as_ptr(), code, RETEST_CODE.len());
            code.add(RETEST_CODE.len()).write(0xc3); // the title's cmpxchg follows here
            image.add(BREAK_RVA).write(0xcc);
            image
                .add(POOL_POINTER)
                .cast::<usize>()
                .write(pool.as_ptr() as usize);
            image
        };
        assert!(enable_frame_batch_take(TITLE_HASH, image as usize));
        // SAFETY: the handler the runtime installs, taken out again below.
        let handler = unsafe { AddVectoredExceptionHandler(0, Some(crate::host::handler)) };
        assert!(!handler.is_null());

        let before = frame_batch_waits();
        let given_back = 8 << 32 | 5;
        let head = std::thread::scope(|scope| {
            scope.spawn(|| {
                while frame_batch_waits().0 == before.0 {
                    std::thread::yield_now();
                }
                std::thread::sleep(Duration::from_millis(5));
                pool[FREE_HEAD / 8].store(given_back, Ordering::Release);
            });
            let head: u64;
            // SAFETY: the code above: it reads the pool, and returns with the
            // head in `rax` or stops at the `int3`; `rsi` as the take has it.
            unsafe {
                std::arch::asm!(
                    "call {take}",
                    take = in(reg) image.add(RETEST_RVA),
                    inout("rsi") EMPTY_RSI => _,
                    out("rax") head,
                    clobber_abi("system"),
                );
            }
            head
        });
        let after = frame_batch_waits();
        assert!(!enable_frame_batch_take("", 0));
        // SAFETY: the handler and the range from above, both out of use.
        unsafe {
            RemoveVectoredExceptionHandler(handler);
            VirtualFree(image.cast(), 0, MEM_RELEASE);
        }
        assert_eq!(head, given_back);
        assert_eq!(after.0, before.0 + 1);
        assert!(
            after.1 - before.1 >= 1_000,
            "waited {} µs",
            after.1 - before.1
        );
    }
}
