//! The title's lock, job-queue pop and frame heap, without their busy loops.
//! GPL-3.0-or-later.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const RETAIL_BUILD: &str = crate::RETAIL_BUILD;

/// The owner word of a free `sysCriticalSectionToken` (no owner, count 0).
const CS_FREE_OWNER: u64 = 0xFFFF_FFFF_0000_0000;
/// Probes of a held lock before the title's slow waiter (a lock's own spin
/// count at `+0x1C`, at most this, unless `STRATA_TTAS_SPIN_CAP` says).
const CS_TTAS_SPIN_CAP_DEFAULT: u32 = 1024;
const MPMC_RING_MASK: u32 = 0x7FF;
const MPMC_RING_STRIDE: u32 = 0x800;

/// `STRATA_TTAS_SPIN_CAP`: 0..=16384 probes, in place of the default cap.
fn cs_ttas_spin_cap() -> Option<u32> {
    static CAP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("STRATA_TTAS_SPIN_CAP")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v <= 16_384)
    })
}

/// `STRATA_TTAS_SPINFIX` (default on; `0`/`off`/`false`/`no` keeps the title's three functions).
fn ttas_spinfix_requested(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|o| v.eq_ignore_ascii_case(o))
    })
}

struct SpinFixState {
    fixes: crate::sites::SpinFixes,
    base: usize,
    tls_index: Option<u32>,
}

static SPIN_FIX_STATE: std::sync::OnceLock<SpinFixState> = std::sync::OnceLock::new();
static FRAMEHEAP_ALLOC_ORIG: AtomicUsize = AtomicUsize::new(0);

/// The calling thread's TLS array (`gs:[0x58]`).
#[inline]
fn current_tls_array() -> usize {
    let array: usize;
    // SAFETY: reads ThreadLocalStoragePointer from the Win64 TEB.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags))
    };
    array
}

/// The title's thread id for this thread, as `0x4B40` gets it: the title's
/// TLS cache of it (`+0x1454`, filled on first use), else its
/// `GetCurrentThreadId` thunk.
#[inline]
fn resolve_title_tid(state: &SpinFixState) -> u32 {
    // SAFETY: the title's `GetCurrentThreadId` IAT thunk at `base + get_current_tid`.
    let get_tid: extern "system" fn() -> u32 =
        unsafe { std::mem::transmute(state.base + state.fixes.get_current_tid) };
    let Some(tls_index) = state.tls_index else {
        return get_tid();
    };
    let array = current_tls_array();
    if array != 0 {
        // SAFETY: `tls_index` is the slot the loader gave the title's static TLS.
        let block = unsafe { *((array as *const usize).add(tls_index as usize)) };
        if block != 0 {
            // SAFETY: the title's cached `u32` thread id in its TLS block.
            let slot = (block + state.fixes.tls_tid_at) as *mut u32;
            let cached = unsafe { *slot };
            if cached != u32::MAX {
                return cached;
            }
            let tid = get_tid();
            // SAFETY: as above; this thread's own block.
            unsafe { *slot = tid };
            return tid;
        }
    }
    get_tid()
}

/// Recursive acquisition of a `sysCriticalSectionToken` (32 bytes: owner
/// word `tid << 32 | 1` at +0, recursion at +0x10, spin count at +0x1C) as
/// `0x4B40` does it, but test-and-test-and-set: a held lock is watched with
/// plain loads and `PAUSE` (backing off to four) instead of a `LOCK
/// CMPXCHG` per probe, so the owner keeps its line. Past the spin budget
/// the title's slow waiter takes over; it returns non-zero with the lock
/// taken.
#[inline]
fn acquire_critical_section_ttas(
    lock: usize,
    tid: u32,
    mut slow_wait: impl FnMut(usize, u32, u64) -> u64,
) {
    // SAFETY: `lock` is a live, 8-aligned critical section of the title.
    let owner_word = unsafe { &*(lock as *const AtomicU64) };
    let recursion = (lock + 0x10) as *mut u32;
    let mut observed = owner_word.load(Ordering::Relaxed);
    if (observed >> 32) as u32 == tid {
        // SAFETY: this thread holds it: only it writes the count.
        unsafe { *recursion = (*recursion).wrapping_add(1) };
        return;
    }
    let desired = (u64::from(tid) << 32) | 1;
    if observed == CS_FREE_OWNER {
        match owner_word.compare_exchange(
            CS_FREE_OWNER,
            desired,
            Ordering::Acquire,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                // SAFETY: taken just now by this thread.
                unsafe { *recursion = 1 };
                return;
            }
            Err(current) => observed = current,
        }
    }
    // SAFETY: the live lock's spin count is only needed after contention.
    let spin_cap = unsafe { *((lock + 0x1C) as *const u32) };
    let mut remaining = spin_cap.min(cs_ttas_spin_cap().unwrap_or(CS_TTAS_SPIN_CAP_DEFAULT));
    let mut backoff = 1u32;
    while remaining > 0 {
        if observed == CS_FREE_OWNER {
            match owner_word.compare_exchange_weak(
                CS_FREE_OWNER,
                desired,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // SAFETY: taken just now by this thread.
                    unsafe { *recursion = 1 };
                    return;
                }
                Err(current) => observed = current,
            }
        } else {
            for _ in 0..backoff {
                std::hint::spin_loop();
            }
            if backoff < 4 {
                backoff <<= 1;
            }
            observed = owner_word.load(Ordering::Relaxed);
            remaining -= 1;
        }
    }
    loop {
        while observed != CS_FREE_OWNER {
            if slow_wait(lock, tid, observed) as u8 != 0 {
                return;
            }
            observed = owner_word.load(Ordering::Relaxed);
        }
        match owner_word.compare_exchange(
            CS_FREE_OWNER,
            desired,
            Ordering::Acquire,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                // SAFETY: taken just now by this thread.
                unsafe { *recursion = 1 };
                return;
            }
            Err(current) => observed = current,
        }
    }
}

/// In place of `sysCriticalSectionToken::Lock(lock)` (`0x4B40`).
extern "system" fn critical_lock_hook(lock: usize) {
    let state = SPIN_FIX_STATE
        .get()
        .expect("published before the replacement");
    let tid = resolve_title_tid(state);
    // SAFETY: the title's slow waiter `0xA7C330(lock, tid, observed) -> al`.
    let slow_wait: extern "system" fn(usize, u32, u64) -> u64 =
        unsafe { std::mem::transmute(state.base + state.fixes.critical_slow_wait) };
    acquire_critical_section_ttas(lock, tid, |l, t, o| slow_wait(l, t, o));
}

/// In place of the bounded 2048-slot Vyukov MPMC pop `0x4D9DA60(queue)`
/// (dequeue cursor +4, sequences +8, items +0x2008): the same pop, with
/// `PAUSE` on its retries. 0 when empty.
extern "system" fn mpmc_pop_hook(queue: usize) -> u64 {
    // SAFETY: `queue` is the title's job queue, laid out as above.
    let dequeue_pos = unsafe { &*((queue + 0x04) as *const std::sync::atomic::AtomicU32) };
    let seqs = (queue + 0x08) as *const std::sync::atomic::AtomicU32;
    let items = (queue + 0x2008) as *const u64;
    let mut pos = dequeue_pos.load(Ordering::Relaxed);
    loop {
        let idx = (pos & MPMC_RING_MASK) as usize;
        // SAFETY: `idx < 2048`.
        let seq_cell = unsafe { &*seqs.add(idx) };
        let expected = pos.wrapping_add(1);
        let seq = seq_cell.load(Ordering::Acquire);
        let diff = seq.wrapping_sub(expected) as i32;
        if diff == 0 {
            match dequeue_pos.compare_exchange_weak(
                pos,
                expected,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // SAFETY: slot `idx` is this consumer's until the sequence store.
                    let item = unsafe { *items.add(idx) };
                    seq_cell.store(pos.wrapping_add(MPMC_RING_STRIDE), Ordering::Release);
                    return item;
                }
                Err(new_pos) => {
                    std::hint::spin_loop();
                    pos = new_pos;
                }
            }
        } else if diff < 0 {
            return 0;
        } else {
            std::hint::spin_loop();
            pos = dequeue_pos.load(Ordering::Relaxed);
        }
    }
}

#[inline]
fn binary_gcd_u64(mut u: u64, mut v: u64) -> u64 {
    if u == 0 {
        return v;
    }
    if v == 0 {
        return u;
    }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v {
            std::mem::swap(&mut u, &mut v);
        }
        v -= u;
        if v == 0 {
            return u << shift;
        }
    }
}

/// The alignment an allocation takes: the least common multiple of its
/// class's and its caller's, without a `DIV` for powers of two or the
/// 0x30 class.
#[inline]
fn frameheap_lcm_exact(table_align: u64, caller_align: u64) -> Option<u64> {
    if table_align == 0 || caller_align == 0 {
        return None;
    }
    if table_align.is_power_of_two()
        && caller_align.is_power_of_two()
        && table_align.trailing_zeros() + caller_align.trailing_zeros() < 64
    {
        return Some(table_align.max(caller_align));
    }
    if table_align == 0x30 && caller_align.is_power_of_two() && caller_align <= (1u64 << 57) {
        return Some(if caller_align <= 16 {
            0x30
        } else {
            caller_align * 3
        });
    }
    let g = binary_gcd_u64(table_align, caller_align);
    let lcm = table_align.wrapping_mul(caller_align) / g;
    (lcm != 0).then_some(lcm)
}

#[inline]
fn rem_fast_u64(x: u64, align: u64) -> u64 {
    if align.is_power_of_two() {
        x & (align - 1)
    } else if align == 0x30 {
        x % 0x30
    } else if align == 0x60 {
        x % 0x60
    } else if align == 0xC0 {
        x % 0xC0
    } else {
        x % align
    }
}

#[inline]
fn frameheap_align_up_exact(off: u64, delta: u64, align: u64) -> u64 {
    let sum = delta.wrapping_add(off);
    if align.is_power_of_two() {
        // Padding modulo a power of two, including a wrapped heap bias.
        return off.wrapping_add(sum.wrapping_neg() & (align - 1));
    }
    let remainder = rem_fast_u64(sum, align);
    if remainder == 0 {
        off
    } else if sum <= u64::MAX - (align - 1) {
        off.wrapping_add(align - remainder)
    } else {
        // The title rounds the wrapped numerator down. For non-powers
        // of two a wrap changes the remainder, so retain its second mod.
        let a = align.wrapping_add(sum).wrapping_sub(1);
        let b = align.wrapping_add(off).wrapping_sub(1);
        b.wrapping_sub(rem_fast_u64(a, align))
    }
}

#[inline]
fn frameheap_align_down_exact(off: u64, delta: u64, align: u64) -> u64 {
    off.wrapping_sub(rem_fast_u64(delta.wrapping_add(off), align))
}

/// The frame heap's bump (state word: low 32 bits the front, high 32 the
/// back), from the front or, `is_reverse`, the back; `None` when full.
#[inline]
fn frameheap_bump_cas(
    state_slot: &AtomicU64,
    size32: u32,
    is_reverse: bool,
    delta: u64,
    lcm: u64,
) -> Option<u32> {
    let mut state = state_slot.load(Ordering::Relaxed);
    if !is_reverse {
        loop {
            let low32 = u64::from(state as u32);
            let high32 = (state >> 32) as u32;
            let aligned = frameheap_align_up_exact(low32, delta, lcm) as u32;
            let end = aligned.wrapping_add(size32);
            if (end as i32) > (high32 as i32) {
                return None;
            }
            let next = (end as i32 as i64 as u64) | (state & 0xFFFF_FFFF_0000_0000);
            match state_slot.compare_exchange_weak(state, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return Some(aligned),
                Err(current) => {
                    std::hint::spin_loop();
                    state = current;
                }
            }
        }
    } else {
        loop {
            let top = ((state >> 32) as u32).wrapping_sub(size32) & 0xFFFF_FF80;
            let aligned = frameheap_align_down_exact(u64::from(top), delta, lcm) as u32;
            if (state as i32) > (aligned as i32) {
                return None;
            }
            let next = (state as i32 as i64 as u64) | (u64::from(aligned) << 32);
            match state_slot.compare_exchange_weak(state, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return Some(aligned),
                Err(current) => {
                    std::hint::spin_loop();
                    state = current;
                }
            }
        }
    }
}

/// [`frameheap_bump_cas`]'s bytes, as an address. The heap's base is read
/// after the exchange, as the title does (`0x320C7`): the state then says
/// which frame's buffer the bytes are in. Read before it, a flip in between
/// gave the last frame's buffer with an offset into the new one, over bytes
/// the card may still read and where nothing of the new frame is looked for.
#[inline]
fn frameheap_take(
    base: &AtomicU64,
    state: &AtomicU64,
    size32: u32,
    is_reverse: bool,
    delta: u64,
    lcm: u64,
) -> Option<u64> {
    let offset = frameheap_bump_cas(state, size32, is_reverse, delta, lcm)?;
    Some(u64::from(offset).wrapping_add(base.load(Ordering::Relaxed)))
}

/// In place of the frame heap's allocator `0x31E30(size, is_reverse,
/// class, caller_align, heap)`: the same bump without the `DIV`s; anything
/// it does not cover (a full heap, a zero alignment) goes to the original.
extern "system" fn frameheap_alloc_hook(
    size: u64,
    is_reverse: u64,
    class_idx: u64,
    caller_align: u64,
    heap_idx: u64,
) -> u64 {
    let fallback = || {
        // SAFETY: the trampoline the detour stored before the title ran.
        let original: extern "system" fn(u64, u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(FRAMEHEAP_ALLOC_ORIG.load(Ordering::Acquire)) };
        original(size, is_reverse, class_idx, caller_align, heap_idx)
    };
    let Some(state) = SPIN_FIX_STATE.get() else {
        return fallback();
    };
    let f = &state.fixes;
    let class = (class_idx as u32) as usize;
    // SAFETY: the title's table of `u64` alignments by class.
    let table_align =
        unsafe { *((state.base + f.frameheap_align_table + class * 8) as *const u64) };
    let Some(lcm) = frameheap_lcm_exact(table_align, caller_align) else {
        return fallback();
    };
    let heap = (heap_idx as u32) as usize;
    // SAFETY: the title's `g_frameheap` arrays, indexed by heap.
    let (delta, base_slot, state_slot) = unsafe {
        let bias = u64::from(*((state.base + f.frameheap_bias + heap * 4) as *const u32));
        let base_slot = &*((state.base + f.frameheap_base + heap * 8) as *const AtomicU64);
        let buf_base =
            *((state.base + f.frameheap_buffers + heap * f.frameheap_buffer_stride) as *const u64);
        let state_slot = &*((state.base + f.frameheap_state + heap * 8) as *const AtomicU64);
        (
            bias.wrapping_add(base_slot.load(Ordering::Relaxed))
                .wrapping_sub(buf_base),
            base_slot,
            state_slot,
        )
    };
    frameheap_take(
        base_slot,
        state_slot,
        size as u32,
        (is_reverse as u8) != 0,
        delta,
        lcm,
    )
    .unwrap_or_else(fallback)
}

/// Places the three spin fixes (`STRATA_TTAS_SPINFIX`, default on) in the
/// retail image at `base`. Call last among the hooks, right before the
/// title runs: other hooks check the lock's entry bytes, which this
/// replaces (the range allocator, native actions, the weather), and join
/// wake checks the queue pop's. Each site is placed on its own and only
/// when its entry bytes are what the table names.
pub fn spin_fixes(blake3_hex: &str, base: usize) {
    if !ttas_spinfix_requested(std::env::var("STRATA_TTAS_SPINFIX").ok().as_deref()) {
        crate::log::info!(
            "hook: STRATA_TTAS_SPINFIX=0: the title's lock, job pop and frame heap stay its own"
        );
        return;
    }
    let Some(fixes) = crate::sites::hooks(blake3_hex).and_then(|h| h.spin_fixes) else {
        crate::log::debug!("hook: none for this build (STRATA_TTAS_SPINFIX)");
        return;
    };
    if crate::host::title_tls_index().is_none() {
        crate::log::info!(
            "hook: STRATA_TTAS_SPINFIX: no title TLS slot, the lock reads the thread id from the title's thunk"
        );
    }
    let state = SpinFixState {
        fixes,
        base,
        tls_index: crate::host::title_tls_index(),
    };
    if SPIN_FIX_STATE.set(state).is_err() {
        crate::log::warn!("hook: STRATA_TTAS_SPINFIX already placed");
        return;
    }
    // SAFETY: the retail image mapped at `base`, before any title thread
    // runs; the state is published above.
    let [lock, mpmc, heap] = unsafe { install_spin_sites(base, &fixes, &FRAMEHEAP_ALLOC_ORIG) };
    match (&lock, &mpmc, &heap) {
        (Ok(()), Ok(()), Ok(())) => crate::log::info!(
            "hook: STRATA_TTAS_SPINFIX active ({:#x} TTAS lock, {:#x} MPMC pause, {:#x} DIV-free frame heap)",
            fixes.critical_lock.rva,
            fixes.mpmc_pop.rva,
            fixes.frameheap_alloc.rva
        ),
        _ => crate::log::warn!(
            "hook: STRATA_TTAS_SPINFIX partly placed: lock={lock:?}, mpmc={mpmc:?}, frameheap={heap:?}"
        ),
    }
}

/// Each loader call compares its own site's entry bytes before writing: a
/// mismatch leaves that site the title's (`OtherCode`) and the other two
/// are placed on their own.
///
/// # Safety
/// The three sites are mapped and no thread runs them; the hook state and
/// the frame heap's trampoline slot are published before title code runs.
unsafe fn install_spin_sites(
    base: usize,
    fixes: &crate::sites::SpinFixes,
    original: &AtomicUsize,
) -> [Result<(), crate::detour::DetourError>; 3] {
    // SAFETY: as this function's contract; the hooks have the sites' signatures.
    unsafe {
        [
            crate::detour::replace(
                base + fixes.critical_lock.rva,
                fixes.critical_lock.entry,
                critical_lock_hook as *const () as usize,
            ),
            crate::detour::replace(
                base + fixes.mpmc_pop.rva,
                fixes.mpmc_pop.entry,
                mpmc_pop_hook as *const () as usize,
            ),
            crate::detour::detour(
                base + fixes.frameheap_alloc.rva,
                fixes.frameheap_alloc.entry,
                fixes.frameheap_alloc.rip_relative,
                frameheap_alloc_hook as *const () as usize,
                original,
            ),
        ]
    }
}
