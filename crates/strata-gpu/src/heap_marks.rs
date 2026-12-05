//! Indexed heap buffer spans (`STRATA_INDEX_HEAP_SPANS`) and deferred
//! heap-record synchronization at submit (`STRATA_HEAP_SYNC_AT_SUBMIT`).

use std::collections::BTreeMap;

/// A contiguous span of descriptor slots backing a buffer range in a heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapBufferSpan {
    pub heap_id: u32,
    pub start_slot: u32,
    pub slot_count: u32,
    pub buffer_va: u64,
    pub buffer_bytes: u64,
}

/// Maintains an index of heap buffer spans as descriptor slots change and
/// defers heap record synchronization to submit time.
#[derive(Debug)]
pub struct HeapSpanIndex {
    pub index_spans_enabled: bool,
    pub sync_at_submit_enabled: bool,
    /// Keyed by `(heap_id, start_slot)` for ordered range lookups.
    spans: BTreeMap<(u32, u32), HeapBufferSpan>,
    /// Dirty `(heap_id, slot_index)` marks deferred until submit.
    dirty_marks: Vec<(u32, u32)>,
    pub submits_synced: u64,
}

impl Default for HeapSpanIndex {
    fn default() -> Self {
        let index_spans = crate::envx::var("STRATA_INDEX_HEAP_SPANS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let sync_at_submit = crate::envx::var("STRATA_HEAP_SYNC_AT_SUBMIT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(index_spans, sync_at_submit)
    }
}

impl HeapSpanIndex {
    pub fn new(index_spans_enabled: bool, sync_at_submit_enabled: bool) -> Self {
        Self {
            index_spans_enabled,
            sync_at_submit_enabled,
            spans: BTreeMap::new(),
            dirty_marks: Vec::new(),
            submits_synced: 0,
        }
    }

    /// Register or update a heap buffer span and mark its start slot dirty.
    pub fn upsert_span(&mut self, span: HeapBufferSpan) {
        if self.index_spans_enabled {
            self.spans.insert((span.heap_id, span.start_slot), span);
        }
        if self.sync_at_submit_enabled {
            self.dirty_marks.push((span.heap_id, span.start_slot));
        }
    }

    /// Mark an individual heap slot dirty for submit-time sync.
    pub fn mark_dirty(&mut self, heap_id: u32, slot_index: u32) {
        if self.sync_at_submit_enabled {
            self.dirty_marks.push((heap_id, slot_index));
        }
    }

    /// Look up the span covering `(heap_id, slot_index)` in O(log N).
    pub fn find_span(&self, heap_id: u32, slot_index: u32) -> Option<HeapBufferSpan> {
        if !self.index_spans_enabled {
            return None;
        }
        let (&(h, _), &span) = self
            .spans
            .range(..=(heap_id, slot_index))
            .next_back()?;
        if h == heap_id && slot_index < span.start_slot.saturating_add(span.slot_count) {
            Some(span)
        } else {
            None
        }
    }

    /// Deduplicate and drain all dirty heap marks at submit time.
    pub fn sync_at_submit(&mut self) -> Vec<(u32, u32)> {
        self.dirty_marks.sort_unstable();
        self.dirty_marks.dedup();
        self.submits_synced += 1;
        std::mem::take(&mut self.dirty_marks)
    }

    pub fn span_count(&self) -> usize {
        self.spans.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexes_spans_and_dedups_submit_marks() {
        let mut idx = HeapSpanIndex::new(true, true);
        idx.upsert_span(HeapBufferSpan {
            heap_id: 0,
            start_slot: 100,
            slot_count: 16,
            buffer_va: 0x10000,
            buffer_bytes: 4096,
        });
        idx.mark_dirty(0, 100);
        idx.mark_dirty(0, 105);

        let found = idx.find_span(0, 107).expect("span found");
        assert_eq!(found.buffer_va, 0x10000);
        assert!(idx.find_span(0, 116).is_none());

        let marks = idx.sync_at_submit();
        assert_eq!(marks, vec![(0, 100), (0, 105)]);
        assert_eq!(idx.submits_synced, 1);
    }
}
