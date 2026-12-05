//! Direct title heap-write hooks (`STRATA_HEAP_HOOKS=1`).
//!
//! Intercepts shader-visible descriptor heap writes at the call site so Strata
//! can update bindless slots directly without full-heap write-watch scans.

use std::sync::atomic::{AtomicU64, Ordering};

/// Kind of descriptor written at a hooked heap-write site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeapWriteKind {
    Cbv,
    Srv,
    Uav,
    Sampler,
    Null,
}

/// One intercepted heap slot write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapWriteEvent {
    pub heap_id: u32,
    pub slot_index: u32,
    pub kind: HeapWriteKind,
    pub resource_va: u64,
    pub sequence: u64,
}

/// Call-site heap-write hook registry and event ring (`STRATA_HEAP_HOOKS`).
#[derive(Debug)]
pub struct HeapWriteHookTable {
    pub enabled: bool,
    next_seq: AtomicU64,
    events: Vec<HeapWriteEvent>,
    pub total_hooked_writes: AtomicU64,
    pub coalesced_overwrites: AtomicU64,
}

impl Default for HeapWriteHookTable {
    fn default() -> Self {
        Self::new(crate::envx::var("STRATA_HEAP_HOOKS").is_ok_and(|v| v.trim() != "0"))
    }
}

impl HeapWriteHookTable {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            next_seq: AtomicU64::new(1),
            events: Vec::new(),
            total_hooked_writes: AtomicU64::new(0),
            coalesced_overwrites: AtomicU64::new(0),
        }
    }

    /// Record a hooked heap write, coalescing consecutive writes to the same `(heap_id, slot_index)`.
    pub fn on_heap_write(
        &mut self,
        heap_id: u32,
        slot_index: u32,
        kind: HeapWriteKind,
        resource_va: u64,
    ) -> u64 {
        if !self.enabled {
            return 0;
        }
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        self.total_hooked_writes.fetch_add(1, Ordering::Relaxed);
        if let Some(last) = self.events.last_mut() {
            if last.heap_id == heap_id && last.slot_index == slot_index {
                last.kind = kind;
                last.resource_va = resource_va;
                last.sequence = seq;
                self.coalesced_overwrites.fetch_add(1, Ordering::Relaxed);
                return seq;
            }
        }
        self.events.push(HeapWriteEvent {
            heap_id,
            slot_index,
            kind,
            resource_va,
            sequence: seq,
        });
        seq
    }

    /// Flush all accumulated hooked writes for submit-time bindless sync.
    pub fn flush(&mut self) -> Vec<HeapWriteEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn pending_len(&self) -> usize {
        self.events.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_consecutive_writes_to_same_slot() {
        let mut hooks = HeapWriteHookTable::new(true);
        let s1 = hooks.on_heap_write(1, 10, HeapWriteKind::Srv, 0x1000);
        let s2 = hooks.on_heap_write(1, 10, HeapWriteKind::Srv, 0x2000);
        let s3 = hooks.on_heap_write(1, 11, HeapWriteKind::Cbv, 0x3000);
        assert!(s1 < s2 && s2 < s3);
        assert_eq!(hooks.pending_len(), 2);
        assert_eq!(hooks.coalesced_overwrites.load(Ordering::Relaxed), 1);

        let flushed = hooks.flush();
        assert_eq!(flushed.len(), 2);
        assert_eq!(flushed[0].resource_va, 0x2000);
        assert_eq!(flushed[1].slot_index, 11);
    }
}
