//! Renderer Ports (#2/#5/#7/RT) and direct descriptor-copy site hooks.
//!
//! Eliminates per-frame dirty-page scanning of shader-visible descriptor heaps
//! by recording title descriptor copies and reading CBVs in-place.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Renderer port identifier matching the title's D3D12.X descriptor/CBV/RT ports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RendererPortId {
    /// Port #2: primary shader-visible CBV/SRV/UAV descriptor copy stream.
    Port2Descriptors,
    /// Port #5: in-place constant buffer view (CBV) ring reader.
    Port5InPlaceCbv,
    /// Port #7: transient journal / submit-lane barrier bypass.
    Port7Journal,
    /// RT Port: raytracing TLAS/BLAS descriptor binding port.
    PortRt,
}

/// Recorded descriptor copy site emitted by a hooked title call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorCopySite {
    pub site_id: u32,
    pub src_heap_va: u64,
    pub src_slot: u32,
    pub dst_heap_va: u64,
    pub dst_slot: u32,
    pub count: u32,
}

/// In-place CBV view descriptor read directly from guest memory without staging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InPlaceCbvEntry {
    pub gpu_va: u64,
    pub size_bytes: u32,
    pub generation: u64,
}

/// Descriptor-copy site hook table and in-place CBV cache for Renderer Ports.
#[derive(Debug)]
pub struct PortDescriptorRouter {
    pub enabled: bool,
    pending_copies: Vec<DescriptorCopySite>,
    cbv_cache: HashMap<u64, InPlaceCbvEntry>,
    pub copies_routed: AtomicU64,
    pub dirty_scans_avoided: AtomicU64,
    pub cbv_hits: AtomicU64,
}

impl Default for PortDescriptorRouter {
    fn default() -> Self {
        Self::new(crate::envx::var("STRATA_PORT_DESCRIPTORS").is_ok_and(|v| v.trim() != "0"))
    }
}

impl PortDescriptorRouter {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            pending_copies: Vec::new(),
            cbv_cache: HashMap::new(),
            copies_routed: AtomicU64::new(0),
            dirty_scans_avoided: AtomicU64::new(0),
            cbv_hits: AtomicU64::new(0),
        }
    }

    /// Record a descriptor copy directly from a hooked title site.
    pub fn record_copy_site(&mut self, site: DescriptorCopySite) {
        if !self.enabled || site.count == 0 {
            return;
        }
        self.pending_copies.push(site);
        self.copies_routed
            .fetch_add(u64::from(site.count), Ordering::Relaxed);
        self.dirty_scans_avoided.fetch_add(1, Ordering::Relaxed);
    }

    /// Drain all queued descriptor copies for submit-time application.
    pub fn drain_copies(&mut self) -> Vec<DescriptorCopySite> {
        std::mem::take(&mut self.pending_copies)
    }

    /// Register or update an in-place CBV entry (Port #5).
    pub fn register_inplace_cbv(
        &mut self,
        slot_key: u64,
        gpu_va: u64,
        size_bytes: u32,
        generation: u64,
    ) {
        self.cbv_cache.insert(
            slot_key,
            InPlaceCbvEntry {
                gpu_va,
                size_bytes: (size_bytes + 255) & !255,
                generation,
            },
        );
    }

    /// Look up an in-place CBV without triggering a dirty-page scan.
    pub fn lookup_inplace_cbv(&self, slot_key: u64) -> Option<InPlaceCbvEntry> {
        let entry = self.cbv_cache.get(&slot_key).copied();
        if entry.is_some() {
            self.cbv_hits.fetch_add(1, Ordering::Relaxed);
        }
        entry
    }

    pub fn pending_count(&self) -> usize {
        self.pending_copies.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_descriptor_copies_and_caches_inplace_cbvs() {
        let mut router = PortDescriptorRouter::new(true);
        router.record_copy_site(DescriptorCopySite {
            site_id: 2,
            src_heap_va: 0x1000,
            src_slot: 4,
            dst_heap_va: 0x2000,
            dst_slot: 16,
            count: 8,
        });
        assert_eq!(router.pending_count(), 1);
        assert_eq!(router.copies_routed.load(Ordering::Relaxed), 8);

        let drained = router.drain_copies();
        assert_eq!(drained.len(), 1);
        assert_eq!(router.pending_count(), 0);

        router.register_inplace_cbv(0x55, 0x8000_0000, 300, 1);
        let cbv = router.lookup_inplace_cbv(0x55).expect("cbv present");
        assert_eq!(cbv.size_bytes, 512);
        assert_eq!(router.cbv_hits.load(Ordering::Relaxed), 1);
    }
}
