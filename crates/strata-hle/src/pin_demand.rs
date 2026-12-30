//! Pinning title memory for the GPU only when the GPU uses it.
//!
//! A demand-committed XMem chunk the CPU touches first is committed for the
//! CPU only (`on_demand_commit_fault`): importing it into Vulkan pins every
//! page of it, which on a 32 GB PC left the title's 13.5 GB console budget
//! pinned whole, the rest of the system paging, and the driver refusing more
//! imports. The GPU paths that name title memory (placed resources, physical
//! page mappings, page-mapping copies, DirectStorage) materialize it as
//! before, and so import it. Any other GPU-side lookup that misses
//! ([`strata_gpu::pin_demand::missed`]) queues the chunk, and the next
//! `ExecuteCommandLists` imports it before the lists run ([`drain`]).
//!
//! `STRATA_EAGER_PIN=1` imports on the first CPU touch, as before.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static QUEUE: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
/// Chunks the GPU will reach that hold no memory of the title's yet: imported
/// once it puts some there ([`slot_filled`]).
static WAITING: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
static WAITING_COUNT: AtomicU64 = AtomicU64::new(0);
static CPU_ONLY: AtomicU64 = AtomicU64::new(0);
static LOGGED_CPU_ONLY_GIB: AtomicU64 = AtomicU64::new(0);
static PINNED_LATE: AtomicU64 = AtomicU64::new(0);
static SKIPPED_EMPTY: AtomicU64 = AtomicU64::new(0);

/// Whether CPU-first chunks are imported at once (the old behaviour).
pub fn eager() -> bool {
    static EAGER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EAGER.get_or_init(|| crate::envx::var("STRATA_EAGER_PIN").is_ok_and(|v| v.trim() == "1"))
}

/// Installs the miss hook (idempotent).
pub fn install() {
    strata_gpu::pin_demand::set_hook(on_miss);
}

/// Imports `chunk` once the title puts memory in it.
pub fn wait_for_memory(chunk: u64, len: u64) {
    let mut w = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    w.insert(chunk, len);
    WAITING_COUNT.store(w.len() as u64, std::sync::atomic::Ordering::Release);
}

/// The title put memory at `at`: a chunk that waited for it is imported
/// before the next submission.
pub fn slot_filled(at: u64) {
    if WAITING_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let ready = {
        let mut w = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let hit = w
            .range(..=at)
            .next_back()
            .map(|(&c, &l)| (c, l))
            .filter(|&(c, l)| at < c + l);
        if let Some((chunk, _)) = hit {
            w.remove(&chunk);
            WAITING_COUNT.store(w.len() as u64, std::sync::atomic::Ordering::Release);
        }
        hit
    };
    if let Some((chunk, len)) = ready {
        QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(chunk, len);
    }
}

/// A resource was created over `[va, va + len)` of a range the title only
/// reserved: imports its first chunk, and of the others those that hold
/// memory; the rest wait until they do. Run G254 imported 9.7 GiB for resources
/// placed over streaming windows, 6.2 GiB of it with nothing behind it. False
/// when the range is not such a reservation (the caller imports it all).
pub fn import_filled(va: u64, len: u64) -> bool {
    let chunks = crate::xmem_reserve::with_table(|t| {
        t.is_reserve_only(va)
            .then(|| t.pending_chunks(va, len))
            .flatten()
    });
    let Some(chunks) = chunks else {
        return false;
    };
    if !crate::phys_section::enabled() || !crate::phys_section::managed(va) {
        return false;
    }
    install();
    for (chunk, clen) in chunks {
        let first = chunk <= va;
        if !first {
            // Waiting before the look, so memory put there meanwhile counts.
            wait_for_memory(chunk, clen);
            if !crate::phys_section::has_real_slot(chunk, clen) {
                continue;
            }
            slot_filled(chunk);
        }
        let _ = crate::thunks::ensure_xmem_reserved_committed(chunk, clen);
    }
    true
}

/// Bytes of title memory committed for the CPU only so far.
pub fn cpu_only_bytes() -> u64 {
    CPU_ONLY.load(Relaxed)
}

/// Records a CPU-only demand-commit from inside a fault handler (VEH):
/// lock-free and allocation-free. Deferred logging runs in
/// [`flush_cpu_only_log`].
pub fn note_cpu_only_from_fault(len: u64) {
    CPU_ONLY.fetch_add(len, Relaxed);
}

/// Logs CPU-only committed GiB progress when the total crosses a new GiB
/// boundary. Safe outside fault handlers.
pub fn flush_cpu_only_log() {
    let total = CPU_ONLY.load(Relaxed);
    let gib_count = total >> 30;
    let prev = LOGGED_CPU_ONLY_GIB.fetch_max(gib_count, Relaxed);
    if gib_count > prev {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        crate::crash::log_line(&format!(
            "UMA: {:.1} GiB of title memory committed for the CPU only, {:.2} GiB pinned later for the GPU",
            gib(total),
            gib(PINNED_LATE.load(Relaxed))
        ));
    }
}

/// A chunk was committed for the CPU only.
pub fn note_cpu_only(len: u64) {
    install();
    CPU_ONLY.fetch_add(len, Relaxed);
    flush_cpu_only_log();
}

fn on_miss(addr: u64) {
    if addr < 0x1_0000 {
        return;
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if (0xf_0000_0000..0x10_0000_0000).contains(&addr) && LOGGED.fetch_add(1, Relaxed) < 8 {
        crate::crash::log_line(&format!(
            "UMA: GPU miss at {addr:#x}: chunk {:?}",
            crate::xmem_reserve::unpinned_chunk_at(addr)
        ));
    }
    if let Some((chunk, len)) = crate::xmem_reserve::unpinned_chunk_at(addr)
        && let Ok(mut q) = QUEUE.try_lock()
    {
        q.insert(chunk, len);
    }
}

/// The GPU will reach `[base, base + len)` through an address a shader
/// builds itself (a V# it loads from a descriptor table, which no CPU-side
/// lookup ever translates): queues every chunk of it not yet imported, so the
/// next `ExecuteCommandLists` imports it.
///
/// Without this, memory only shaders name stayed CPU-only for the whole run
/// and the GPU's stores to it were lost: the meshlet culls' count atomics
/// (`CS_BatchCull*Meshlets`, a V# at table+160 into the 0x5_0000_0000
/// reservation, 0 MiB imported all run), so every indirect mesh draw kept
/// its reset `[0, 1, 1]` and the world drew nothing (G195/G196).
pub fn want_range(base: u64, len: u64) {
    // The smallest chunk: a longer step passes over chunks not yet imported.
    const CHUNK_STEP: u64 = 4 << 20;
    // Cap per-range proactive pinning to 32 MiB so large virtual/arena V#
    // descriptors do not sweep hundreds of MiB of unmapped filler slots.
    const MAX_LEN: u64 = 32 << 20;
    if base < 0x1_0000 || len == 0 {
        return;
    }
    install();
    let end = base.saturating_add(len.min(MAX_LEN));
    let mut va = base;
    while va < end {
        let next = match crate::xmem_reserve::unpinned_chunk_at(va) {
            Some((chunk, clen)) => {
                // Not `try_lock`: the queue is only ever held for a moment,
                // and a chunk dropped here loses the GPU's stores to it.
                QUEUE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(chunk, clen);
                chunk.saturating_add(clen.max(1))
            }
            None => (va & !(CHUNK_STEP - 1)).saturating_add(CHUNK_STEP),
        };
        if next <= va {
            break;
        }
        va = next;
    }
}

/// Whether `pin_demand::drain()` should skip a queued chunk because it has no
/// real mapped/committed slots in a `phys_section`-managed reservation.
fn skip_empty_managed_chunk(managed: bool, has_real_slot: bool) -> bool {
    managed && !has_real_slot
}

/// Imports every chunk the GPU missed since the last call. Call with no
/// layer lock held (it takes the UMA lock).
pub fn drain() {
    flush_cpu_only_log();
    let chunks = {
        let Ok(mut q) = QUEUE.try_lock() else { return };
        if q.is_empty() {
            return;
        }
        std::mem::take(&mut *q)
    };
    for (chunk, len) in chunks {
        // Skip chunks already materialized since they were queued so we avoid
        // redundant materializer calls and double-counting `PINNED_LATE`.
        // Use `with_table` + `needs_materialize_at` so lock contention or an
        // `in_flight` import on another thread never silently drops a chunk.
        if !crate::xmem_reserve::with_table(|t| t.needs_materialize_at(chunk).is_some()) {
            continue;
        }
        // Do not fill and pin an entirely unmapped 16 MiB `phys_section` chunk
        // into Vulkan heap 1: on console those slots hold no memory.
        let managed = crate::phys_section::enabled() && crate::phys_section::managed(chunk);
        if skip_empty_managed_chunk(managed, crate::phys_section::has_real_slot(chunk, len)) {
            wait_for_memory(chunk, len);
            if crate::phys_section::has_real_slot(chunk, len) {
                slot_filled(chunk);
            }
            let skipped = SKIPPED_EMPTY.fetch_add(len, Relaxed) + len;
            let prev = skipped - len;
            if (skipped >> 30) != (prev >> 30) || prev == 0 {
                crate::crash::log_line(&format!(
                    "UMA: pin_demand skipped {:.2} GiB of empty phys_section chunks (no mapped/private slots)",
                    skipped as f64 / (1u64 << 30) as f64
                ));
            }
            continue;
        }
        let ok = crate::thunks::ensure_xmem_reserved_committed(chunk, len);
        if ok {
            PINNED_LATE.fetch_add(len, Relaxed);
        }
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Relaxed) < 16 {
            crate::crash::log_line(&format!(
                "UMA: GPU missed chunk {chunk:#x}+{len:#x}: {}",
                if ok { "imported" } else { "not imported" }
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_chunk_that_held_nothing_is_queued_when_memory_comes() {
        let chunk = 0x7_2000_0000_0000u64;
        super::wait_for_memory(chunk, 4 << 20);
        super::slot_filled(chunk + (4 << 20));
        assert!(!super::QUEUE.lock().unwrap().contains_key(&chunk));
        super::slot_filled(chunk + 0x1_0000);
        assert_eq!(super::QUEUE.lock().unwrap().remove(&chunk), Some(4 << 20));
        assert!(!super::WAITING.lock().unwrap().contains_key(&chunk));
    }

    #[test]
    fn a_wanted_range_outside_any_reservation_queues_nothing() {
        super::want_range(0x7_0000_2000_0000, 64 << 20);
        let q = super::QUEUE.lock().unwrap();
        assert!(
            q.range(0x7_0000_2000_0000..0x7_0000_2400_0000)
                .next()
                .is_none()
        );
    }

    #[test]
    fn a_wanted_range_with_a_wild_length_ends() {
        // Walks at most 32 MiB in 16 MiB steps, then returns.
        super::want_range(0x7_1000_0000_0000, u64::MAX);
    }

    #[test]
    fn empty_managed_section_chunks_are_skipped_by_drain() {
        assert!(super::skip_empty_managed_chunk(true, false));
        assert!(!super::skip_empty_managed_chunk(true, true));
        assert!(!super::skip_empty_managed_chunk(false, false));
        assert!(!super::skip_empty_managed_chunk(false, true));
    }

    #[test]
    fn a_miss_outside_any_reservation_queues_nothing() {
        super::on_miss(0x7_0000_1234_0000);
        assert!(
            super::QUEUE
                .lock()
                .unwrap()
                .get(&0x7_0000_1234_0000)
                .is_none()
        );
    }

    #[test]
    fn note_cpu_only_from_fault_updates_total_and_advances_watermark_once() {
        use std::sync::atomic::Ordering::Relaxed;
        let before = super::cpu_only_bytes();
        let before_gib = super::LOGGED_CPU_ONLY_GIB.load(Relaxed);
        let one_gib = 1u64 << 30;
        super::note_cpu_only_from_fault(one_gib);
        assert_eq!(super::cpu_only_bytes(), before + one_gib);
        // Watermark has not advanced until `flush_cpu_only_log` runs outside VEH.
        assert_eq!(super::LOGGED_CPU_ONLY_GIB.load(Relaxed), before_gib);
        super::flush_cpu_only_log();
        let after_first = super::LOGGED_CPU_ONLY_GIB.load(Relaxed);
        assert!(after_first > before_gib);
        // Calling again with no new GiB crossed does not advance further.
        super::flush_cpu_only_log();
        assert_eq!(super::LOGGED_CPU_ONLY_GIB.load(Relaxed), after_first);
        // Restore counters so other tests observe clean state.
        super::CPU_ONLY.store(before, Relaxed);
        super::LOGGED_CPU_ONLY_GIB.store(before_gib, Relaxed);
    }
}
