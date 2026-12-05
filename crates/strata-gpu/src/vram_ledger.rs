//! Per-owner VRAM & shared-system-memory ledger (`STRATA_VRAM_LEDGER`) with
//! explicit residency priorities for render-target arenas and window pools.

use std::collections::HashMap;

/// Logical owner bucket for VRAM and shared memory accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VramOwner {
    RenderTargetArena,
    WindowPool,
    TextureStream,
    RaytracingBvh,
    StagingUpload,
    DescriptorHeap,
    PipelineCache,
    Other,
}

/// Explicit hardware residency priority (mirrors DXGI/Vulkan memory priority).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ResidencyPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Maximum = 3,
}

impl ResidencyPriority {
    /// Maps to `VK_EXT_memory_priority` `[0.0, 1.0]` float priority.
    pub const fn vk_memory_priority(self) -> f32 {
        match self {
            Self::Low => 0.25,
            Self::Normal => 0.50,
            Self::High => 0.75,
            Self::Maximum => 1.0,
        }
    }

    /// Maps to `ResidencyManager`'s `0..=255` integer priority scale.
    pub const fn as_u8_priority(self) -> u8 {
        match self {
            Self::Low => 64,
            Self::Normal => 128,
            Self::High => 192,
            Self::Maximum => 255,
        }
    }
}

impl VramOwner {
    /// Default residency priority for each owner class.
    pub const fn default_priority(self) -> ResidencyPriority {
        match self {
            Self::RenderTargetArena | Self::DescriptorHeap => ResidencyPriority::Maximum,
            Self::WindowPool | Self::RaytracingBvh => ResidencyPriority::High,
            Self::TextureStream | Self::PipelineCache => ResidencyPriority::Normal,
            Self::StagingUpload | Self::Other => ResidencyPriority::Low,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OwnerAccounting {
    pub dedicated_vram_bytes: u64,
    pub shared_sysmem_bytes: u64,
    pub allocation_count: u64,
}

/// Per-owner VRAM/shared-memory ledger checked against the local VRAM reservation.
#[derive(Debug)]
pub struct VramLedger {
    pub enabled: bool,
    pub local_reservation_bytes: u64,
    owners: HashMap<VramOwner, OwnerAccounting>,
    priorities: HashMap<VramOwner, ResidencyPriority>,
}

impl Default for VramLedger {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_VRAM_LEDGER")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(enabled, 8 * 1024 * 1024 * 1024)
    }
}

impl VramLedger {
    pub fn new(enabled: bool, local_reservation_bytes: u64) -> Self {
        Self {
            enabled,
            local_reservation_bytes,
            owners: HashMap::new(),
            priorities: HashMap::new(),
        }
    }

    pub fn set_priority(&mut self, owner: VramOwner, priority: ResidencyPriority) {
        self.priorities.insert(owner, priority);
    }

    pub fn priority_of(&self, owner: VramOwner) -> ResidencyPriority {
        self.priorities
            .get(&owner)
            .copied()
            .unwrap_or_else(|| owner.default_priority())
    }

    pub fn record_alloc(&mut self, owner: VramOwner, dedicated_bytes: u64, shared_bytes: u64) {
        if !self.enabled {
            return;
        }
        let e = self.owners.entry(owner).or_default();
        e.dedicated_vram_bytes = e.dedicated_vram_bytes.saturating_add(dedicated_bytes);
        e.shared_sysmem_bytes = e.shared_sysmem_bytes.saturating_add(shared_bytes);
        e.allocation_count = e.allocation_count.saturating_add(1);
    }

    pub fn record_free(&mut self, owner: VramOwner, dedicated_bytes: u64, shared_bytes: u64) {
        if !self.enabled {
            return;
        }
        if let Some(e) = self.owners.get_mut(&owner) {
            e.dedicated_vram_bytes = e.dedicated_vram_bytes.saturating_sub(dedicated_bytes);
            e.shared_sysmem_bytes = e.shared_sysmem_bytes.saturating_sub(shared_bytes);
            e.allocation_count = e.allocation_count.saturating_sub(1);
        }
    }

    pub fn total_dedicated_bytes(&self) -> u64 {
        self.owners.values().map(|a| a.dedicated_vram_bytes).sum()
    }

    pub fn total_shared_bytes(&self) -> u64 {
        self.owners.values().map(|a| a.shared_sysmem_bytes).sum()
    }

    pub fn over_reservation_bytes(&self) -> u64 {
        self.total_dedicated_bytes()
            .saturating_sub(self.local_reservation_bytes)
    }

    pub fn owner_stats(&self, owner: VramOwner) -> OwnerAccounting {
        self.owners.get(&owner).copied().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_per_owner_vram_and_residency_priorities() {
        let mut ledger = VramLedger::new(true, 1024);
        assert_eq!(
            ledger.priority_of(VramOwner::RenderTargetArena),
            ResidencyPriority::Maximum
        );
        assert_eq!(
            ledger.priority_of(VramOwner::WindowPool),
            ResidencyPriority::High
        );

        ledger.record_alloc(VramOwner::RenderTargetArena, 600, 0);
        ledger.record_alloc(VramOwner::TextureStream, 700, 200);
        assert_eq!(ledger.total_dedicated_bytes(), 1300);
        assert_eq!(ledger.total_shared_bytes(), 200);
        assert_eq!(ledger.over_reservation_bytes(), 276);

        ledger.record_free(VramOwner::TextureStream, 700, 200);
        assert_eq!(ledger.over_reservation_bytes(), 0);
    }
}
