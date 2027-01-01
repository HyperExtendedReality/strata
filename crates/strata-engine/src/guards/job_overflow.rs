//! Retail `1.0.2.1` overflow fallback for the title's lock-free async job pool (`+0x764_A8F0`).
//!
//! `+0x54_8C0` allocates a `0x130`-byte async job from `[+0x764_A8F0]` (empty sentinel `0x1fffe`)
//! and submits it to `QUEUES[job->queue].rings[job->priority]` (`+0x50F_6BB0`). Every allocated
//! slot is freed only when a worker finishes executing `+0x256_FA70`.
//!
//! Several high-priority simulation jobs (notably Ped AI `aiTaskTree::Process` at `+0x257_06F0`,
//! priority 4 on `QUEUES[0]`) delete finished tasks via `+0x482_540 -> +0x5D1_DA0 -> +0x54_8C0`,
//! queuing `+0x256_F900` cleanup jobs onto `QUEUES[0].rings[0]` at priority 0. Because workers
//! strictly drain priorities `6..=0`, those priority-0 jobs cannot run while priority 1..6 jobs
//! remain queued. If `[+0x764_A8F0]` runs out of free slots while worker threads are inside
//! `+0x54_8C0`, every worker enters the blind `pause`/`Sleep(1)` retry loop at `+0x54_982`
//! (10,000 tries, ~664 ms) and traps with `int3` at `+0x54_A19` — leaving zero workers free to
//! drain `QUEUES[0]` and release any slot back to the pool.
//!
//! This patch leaves the lock-free fast path (`+0x54_907..+0x54_97C`) untouched and replaces only:
//! - the empty-pool slow path (`+0x54_982..+0x54_A45`) to briefly retry the retail pool and then
//!   hand out a reusable 64-byte-aligned `0x130`-byte overflow slot when no pool-index handle is
//!   requested (`flags & 0x10 == 0`, true for all 292 retail call sites), so workers never block
//!   and immediately finish their current job and drain the queue; and
//! - the slot release block in `+0x256_FA70` (`+0x256_FD63..+0x256_FDF5`) to return retail pool
//!   slots with the title's exact generation-tagged Treiber push and return overflow slots to the
//!   overflow free list.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use super::{Change, Guard};

/// Global holding the pointer to the title's `0x130`-byte async job pool.
const POOL_GLOBAL_RVA: usize = 0x764_A8F0;

/// Fast-path empty check (`mov rax, [r12+0x20]; cmp eax, 0x1fffe; je +0x54982`).
const EMPTY_CHECK_RVA: usize = 0x54_907;
const EMPTY_CHECK_BYTES: [u8; 12] = [
    0x49, 0x8B, 0x44, 0x24, 0x20, 0x3D, 0xFE, 0xFF, 0x01, 0x00, 0x74, 0x6F,
];

/// Empty-pool retry/trap block (`+0x54_982..+0x54_A45`, 195 bytes) inside `+0x54_8C0`.
const ALLOC_SLOW_RVA: usize = 0x54_982;
const ALLOC_CONT_RVA: usize = 0x54_A45;
#[rustfmt::skip]
const ALLOC_SLOW_BYTES: [u8; 195] = [
    0x4C, 0x89, 0x74, 0x24, 0x28, 0x48, 0x89, 0x7C, 0x24, 0x30, 0x31, 0xFF, 0x44, 0x8D, 0x77, 0x01,
    0x41, 0xF6, 0xC6, 0x0F, 0x74, 0x07, 0xE8, 0x83, 0x6C, 0xEF, 0x04, 0xEB, 0x0A, 0xB9, 0x01, 0x00,
    0x00, 0x00, 0xE8, 0xF7, 0xA2, 0x8D, 0x00, 0x49, 0x8B, 0x44, 0x24, 0x20, 0x3D, 0xFE, 0xFF, 0x01,
    0x00, 0x74, 0x55, 0x4D, 0x8B, 0x4C, 0x24, 0x28, 0x89, 0xC2, 0x49, 0x89, 0xC0, 0x89, 0xC1, 0x4D,
    0x21, 0xE8, 0x45, 0x8B, 0x0C, 0x91, 0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x01, 0x00, 0x4D, 0x09, 0xC1,
    0xF0, 0x4D, 0x0F, 0xB1, 0x4C, 0x24, 0x20, 0x75, 0xD3, 0xF0, 0x41, 0xFF, 0x44, 0x24, 0x10, 0x41,
    0x8B, 0x44, 0x24, 0x30, 0x4D, 0x8B, 0x44, 0x24, 0x28, 0x41, 0x09, 0x04, 0x90, 0x49, 0x8B, 0x1C,
    0x24, 0x41, 0x8B, 0x44, 0x24, 0x08, 0x48, 0x85, 0xDB, 0x74, 0x08, 0x49, 0x83, 0x7C, 0x24, 0x18,
    0x00, 0x75, 0x1D, 0x48, 0x85, 0xDB, 0x75, 0x2B, 0x81, 0xFF, 0x10, 0x27, 0x00, 0x00, 0x44, 0x89,
    0xF7, 0x0F, 0x82, 0x75, 0xFF, 0xFF, 0xFF, 0xCC, 0x44, 0x89, 0xF7, 0xE9, 0x6C, 0xFF, 0xFF, 0xFF,
    0x0F, 0xAF, 0xC1, 0x4C, 0x89, 0xE1, 0x48, 0x01, 0xC3, 0x48, 0x89, 0xDA, 0xE8, 0xFD, 0x75, 0xFF,
    0xFF, 0xEB, 0x06, 0x0F, 0xAF, 0xC1, 0x48, 0x01, 0xC3, 0x48, 0x8B, 0x7C, 0x24, 0x30, 0x4C, 0x8B,
    0x74, 0x24, 0x28,
];

/// Pool-release block (`+0x256_FD63..+0x256_FDF5`, 146 bytes) inside `+0x256_FA70`.
const RELEASE_POOL_RVA: usize = 0x256_FD63;
const RELEASE_CONT_RVA: usize = 0x256_FDF5;
#[rustfmt::skip]
const RELEASE_POOL_BYTES: [u8; 146] = [
    0x48, 0x8B, 0x0D, 0x86, 0xAB, 0x0D, 0x05, 0x48, 0x89, 0xF0, 0x31, 0xD2, 0x41, 0xB9, 0x00, 0x00,
    0xFE, 0xFF, 0x48, 0x2B, 0x01, 0x44, 0x8B, 0x41, 0x08, 0x49, 0xF7, 0xF0, 0x48, 0x89, 0xC2, 0x48,
    0x8B, 0x41, 0x28, 0x41, 0x89, 0xD0, 0x46, 0x23, 0x0C, 0x80, 0x41, 0x09, 0xD1, 0x81, 0xE2, 0xFF,
    0xFF, 0x01, 0x00, 0x81, 0xCA, 0x00, 0x00, 0x02, 0x00, 0x41, 0x8D, 0x81, 0x00, 0x00, 0x02, 0x00,
    0x41, 0x81, 0xF9, 0x00, 0x00, 0xFE, 0xFF, 0x0F, 0x42, 0xD0, 0x48, 0x8B, 0x41, 0x20, 0xF0, 0xFF,
    0x49, 0x10, 0x41, 0x89, 0xD0, 0x81, 0xE2, 0xFF, 0xFF, 0x01, 0x00, 0x41, 0x81, 0xE0, 0x00, 0x00,
    0xFE, 0xFF, 0x4C, 0x8B, 0x59, 0x28, 0x49, 0x89, 0xC1, 0x41, 0x89, 0xC2, 0x41, 0x81, 0xE2, 0xFF,
    0xFF, 0x01, 0x00, 0x4D, 0x21, 0xF1, 0x4D, 0x01, 0xF9, 0x45, 0x09, 0xC2, 0x49, 0x09, 0xD1, 0x45,
    0x89, 0x14, 0x93, 0xF0, 0x4C, 0x0F, 0xB1, 0x49, 0x20, 0x75, 0xD7, 0x48, 0x83, 0x79, 0x18, 0x00,
    0x75, 0x2A,
];

/// Optional pool-tracking callbacks (only invoked when `pool.tracker != 0`).
const TRACK_ALLOC_RVA: usize = 0x4_C030;
const TRACK_FREE_RVA: usize = 0x18_9080;

const JOB_SIZE: usize = 0x130;
const EMPTY_SLOT: u32 = 0x1_FFFE;
const SLOT_MASK: u32 = 0x1_FFFF;
const GEN_MASK: u32 = 0xFFFE_0000;
const GEN_STEP: u32 = 0x0002_0000;
const TAG_MASK: u64 = 0xFFFF_FFFF_0000_0000;
const TAG_STEP: u64 = 1u64 << 32;
const FLAG_RETURN_HANDLE: u32 = 0x10;

const BRIEF_SPINS: u32 = 16;
const SLAB_SLOTS: usize = 256;
const MAX_OVERFLOW_SLOTS: usize = 65_536;

type TrackFn = unsafe extern "win64" fn(*mut AsyncJobPool, *mut u8);

#[repr(C)]
struct AsyncJobPool {
    base: usize,
    stride: u32,
    count: u32,
    used: AtomicU32,
    _pad14: u32,
    tracker: usize,
    head: AtomicU64,
    links: *mut AtomicU32,
    live_mask: u32,
    _pad34: u32,
}

const _: () = {
    assert!(size_of::<AsyncJobPool>() == 0x38);
    assert!(std::mem::offset_of!(AsyncJobPool, stride) == 0x08);
    assert!(std::mem::offset_of!(AsyncJobPool, count) == 0x0C);
    assert!(std::mem::offset_of!(AsyncJobPool, used) == 0x10);
    assert!(std::mem::offset_of!(AsyncJobPool, tracker) == 0x18);
    assert!(std::mem::offset_of!(AsyncJobPool, head) == 0x20);
    assert!(std::mem::offset_of!(AsyncJobPool, links) == 0x28);
    assert!(std::mem::offset_of!(AsyncJobPool, live_mask) == 0x30);
    assert!(ALLOC_CONT_RVA - ALLOC_SLOW_RVA == ALLOC_SLOW_BYTES.len());
    assert!(RELEASE_CONT_RVA - RELEASE_POOL_RVA == RELEASE_POOL_BYTES.len());
};

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct OverflowSlot {
    bytes: [u8; JOB_SIZE],
}

struct OverflowPool {
    free: Vec<usize>,
    allocated: usize,
    in_use: usize,
    peak: usize,
    total_allocs: u64,
}

impl OverflowPool {
    const fn new() -> Self {
        Self {
            free: Vec::new(),
            allocated: 0,
            in_use: 0,
            peak: 0,
            total_allocs: 0,
        }
    }

    fn alloc(&mut self) -> Option<(*mut u8, usize, usize, u64, bool)> {
        let mut grew = false;
        if self.free.is_empty() {
            if self.allocated >= MAX_OVERFLOW_SLOTS {
                return None;
            }
            let slab = Box::leak(
                vec![
                    const {
                        OverflowSlot {
                            bytes: [0; JOB_SIZE],
                        }
                    };
                    SLAB_SLOTS
                ]
                .into_boxed_slice(),
            );
            self.free.reserve(SLAB_SLOTS);
            for slot in slab.iter_mut().rev() {
                self.free.push(slot.bytes.as_mut_ptr() as usize);
            }
            self.allocated += SLAB_SLOTS;
            grew = true;
        }
        let ptr = self.free.pop()?;
        self.in_use += 1;
        self.peak = self.peak.max(self.in_use);
        self.total_allocs += 1;
        Some((
            ptr as *mut u8,
            self.in_use,
            self.peak,
            self.total_allocs,
            grew,
        ))
    }

    fn free(&mut self, job: *mut u8) {
        self.free.push(job as usize);
        self.in_use = self.in_use.saturating_sub(1);
    }
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static OVERFLOW: Mutex<OverflowPool> = Mutex::new(OverflowPool::new());

unsafe fn try_pop_pool(pool: *mut AsyncJobPool) -> *mut u8 {
    if pool.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `pool` is the title's live `AsyncJobPool` at `[base + 0x764_A8F0]`.
    unsafe {
        let base = (*pool).base;
        if base == 0 {
            return std::ptr::null_mut();
        }
        let links = (*pool).links;
        let mut head = (*pool).head.load(Ordering::Acquire);
        loop {
            let slot = head as u32;
            if slot == EMPTY_SLOT {
                return std::ptr::null_mut();
            }
            let next = (*links.add(slot as usize)).load(Ordering::Relaxed) & SLOT_MASK;
            let new_head = (head & TAG_MASK) | u64::from(next);
            match (*pool).head.compare_exchange_weak(
                head,
                new_head,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    (*pool).used.fetch_add(1, Ordering::AcqRel);
                    let live = (*pool).live_mask;
                    (*links.add(slot as usize)).fetch_or(live, Ordering::Relaxed);
                    let job =
                        (base + ((*pool).stride as usize).wrapping_mul(slot as usize)) as *mut u8;
                    if (*pool).tracker != 0 {
                        let track: TrackFn =
                            std::mem::transmute(BASE.load(Ordering::Relaxed) + TRACK_ALLOC_RVA);
                        track(pool, job);
                    }
                    return job;
                }
                Err(now) => head = now,
            }
        }
    }
}

extern "win64" fn alloc_slow(pool: *mut AsyncJobPool, flags: u32) -> *mut u8 {
    for _ in 0..BRIEF_SPINS {
        std::hint::spin_loop();
        // SAFETY: `pool` comes directly from `r12` (`[base + 0x764_A8F0]`) in `+0x54_8C0`.
        let job = unsafe { try_pop_pool(pool) };
        if !job.is_null() {
            return job;
        }
    }

    if flags & FLAG_RETURN_HANDLE == 0 {
        let allocated = {
            let mut guard = OVERFLOW.lock().unwrap_or_else(|e| e.into_inner());
            guard.alloc()
        };
        if let Some((job, in_use, peak, total, grew)) = allocated {
            if total == 1 || grew || total.is_power_of_two() {
                // SAFETY: `pool` is valid when non-null.
                let (pool_used, pool_count) = if pool.is_null() {
                    (0, 0)
                } else {
                    unsafe { ((*pool).used.load(Ordering::Relaxed), (*pool).count) }
                };
                crate::log::info!(
                    pool_used,
                    pool_count,
                    overflow_in_use = in_use,
                    overflow_peak = peak,
                    overflow_total = total,
                    "async job pool: full, continuing in overflow slot"
                );
            }
            return job;
        }
    }

    // Only reached if a caller requests a pool-index handle (`flags & 0x10`, unused in retail)
    // or all 65,536 overflow slots are simultaneously live. Wait for a retail slot to free.
    let mut tries = 0u32;
    loop {
        tries = tries.wrapping_add(1);
        if tries & 0xf == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        } else {
            std::hint::spin_loop();
        }
        // SAFETY: as above.
        let job = unsafe { try_pop_pool(pool) };
        if !job.is_null() {
            return job;
        }
    }
}

extern "win64" fn release_job(pool: *mut AsyncJobPool, job: *mut u8) {
    if job.is_null() {
        return;
    }
    if !pool.is_null() {
        // SAFETY: `pool` is `[base + 0x764_A8F0]` loaded at `+0x256_FD63`.
        unsafe {
            let base = (*pool).base;
            let stride = (*pool).stride as usize;
            let count = (*pool).count as usize;
            let off = (job as usize).wrapping_sub(base);
            if base != 0 && stride != 0 && off < stride.saturating_mul(count) && off % stride == 0 {
                let slot = (off / stride) as u32;
                let links = (*pool).links;
                let link = &*links.add(slot as usize);
                let old_gen = link.load(Ordering::Relaxed) & GEN_MASK;
                let new_gen = if old_gen < GEN_MASK {
                    old_gen.wrapping_add(GEN_STEP)
                } else {
                    GEN_STEP
                };
                (*pool).used.fetch_sub(1, Ordering::AcqRel);
                let mut head = (*pool).head.load(Ordering::Acquire);
                loop {
                    let head_idx = (head as u32) & SLOT_MASK;
                    let new_tag = (head & TAG_MASK).wrapping_add(TAG_STEP);
                    let new_head = new_tag | u64::from(slot);
                    link.store(new_gen | head_idx, Ordering::Relaxed);
                    match (*pool).head.compare_exchange_weak(
                        head,
                        new_head,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(now) => head = now,
                    }
                }
                if (*pool).tracker != 0 {
                    let track: TrackFn =
                        std::mem::transmute(BASE.load(Ordering::Relaxed) + TRACK_FREE_RVA);
                    track(pool, job);
                }
                return;
            }
        }
    }

    let mut guard = OVERFLOW.lock().unwrap_or_else(|e| e.into_inner());
    guard.free(job);
}

fn alloc_slow_patch() -> [u8; ALLOC_SLOW_BYTES.len()] {
    let mut patch = [0x90u8; ALLOC_SLOW_BYTES.len()];
    let mut i = 0;
    // mov rcx, r12
    patch[i..i + 3].copy_from_slice(&[0x4C, 0x89, 0xE1]);
    i += 3;
    // mov edx, dword ptr [rsi + 0x8]
    patch[i..i + 3].copy_from_slice(&[0x8B, 0x56, 0x08]);
    i += 3;
    // movabs rax, alloc_slow
    patch[i..i + 2].copy_from_slice(&[0x48, 0xB8]);
    i += 2;
    patch[i..i + 8].copy_from_slice(&(alloc_slow as *const () as usize).to_le_bytes());
    i += 8;
    // call rax
    patch[i..i + 2].copy_from_slice(&[0xFF, 0xD0]);
    i += 2;
    // mov rbx, rax
    patch[i..i + 3].copy_from_slice(&[0x48, 0x89, 0xC3]);
    i += 3;
    // jmp +0x54A45 (rel32)
    let rel = (ALLOC_CONT_RVA as isize) - ((ALLOC_SLOW_RVA + i + 5) as isize);
    let rel = i32::try_from(rel).expect("alloc continuation lies within rel32");
    patch[i] = 0xE9;
    patch[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
    patch
}

fn release_pool_patch() -> [u8; RELEASE_POOL_BYTES.len()] {
    let mut patch = [0x90u8; RELEASE_POOL_BYTES.len()];
    let mut i = 0;
    // mov rcx, qword ptr [rip + 0x50dab86] (+0x764_A8F0)
    patch[i..i + 7].copy_from_slice(&RELEASE_POOL_BYTES[..7]);
    i += 7;
    // mov rdx, rsi
    patch[i..i + 3].copy_from_slice(&[0x48, 0x89, 0xF2]);
    i += 3;
    // movabs rax, release_job
    patch[i..i + 2].copy_from_slice(&[0x48, 0xB8]);
    i += 2;
    patch[i..i + 8].copy_from_slice(&(release_job as *const () as usize).to_le_bytes());
    i += 8;
    // call rax
    patch[i..i + 2].copy_from_slice(&[0xFF, 0xD0]);
    i += 2;
    // jmp +0x256_FDF5 (rel8)
    let rel = (RELEASE_CONT_RVA as isize) - ((RELEASE_POOL_RVA + i + 2) as isize);
    let rel = i8::try_from(rel).expect("release continuation lies within rel8");
    patch[i] = 0xEB;
    patch[i + 1] = rel as u8;
    patch
}

/// The places and what goes there.
pub(super) fn guard(base: usize) -> Guard {
    BASE.store(base, Ordering::Relaxed);
    Guard {
        switch: "STRATA_FIX_JOB_OVERFLOW",
        what: "room for more jobs than the title has places for",
        anchors: vec![(EMPTY_CHECK_RVA, &EMPTY_CHECK_BYTES)],
        changes: vec![
            Change::patch(ALLOC_SLOW_RVA, &ALLOC_SLOW_BYTES, alloc_slow_patch()),
            Change::patch(RELEASE_POOL_RVA, &RELEASE_POOL_BYTES, release_pool_patch()),
        ],
    }
}
