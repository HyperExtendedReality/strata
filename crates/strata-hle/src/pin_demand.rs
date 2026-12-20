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
static CPU_ONLY: AtomicU64 = AtomicU64::new(0);
static PINNED_LATE: AtomicU64 = AtomicU64::new(0);

/// Whether CPU-first chunks are imported at once (the old behaviour).
pub fn eager() -> bool {
    static EAGER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EAGER.get_or_init(|| crate::envx::var("STRATA_EAGER_PIN").is_ok_and(|v| v.trim() == "1"))
}

/// Installs the miss hook (idempotent).
pub fn install() {
    strata_gpu::pin_demand::set_hook(on_miss);
}

/// Bytes of title memory committed for the CPU only so far.
pub fn cpu_only_bytes() -> u64 {
    CPU_ONLY.load(Relaxed)
}

/// A chunk was committed for the CPU only.
pub fn note_cpu_only(len: u64) {
    install();
    let total = CPU_ONLY.fetch_add(len, Relaxed) + len;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    if (total >> 30) != ((total - len) >> 30) {
        crate::crash::log_line(&format!(
            "UMA: {:.1} GiB of title memory committed for the CPU only, {:.2} GiB pinned later for the GPU",
            gib(total),
            gib(PINNED_LATE.load(Relaxed))
        ));
    }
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

/// Imports every chunk the GPU missed since the last call. Call with no
/// layer lock held (it takes the UMA lock).
pub fn drain() {
    let chunks = {
        let Ok(mut q) = QUEUE.try_lock() else { return };
        if q.is_empty() {
            return;
        }
        std::mem::take(&mut *q)
    };
    for (chunk, len) in chunks {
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
}
