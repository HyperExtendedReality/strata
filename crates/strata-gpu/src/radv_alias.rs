//! Mesa/RADV `VkMemoryAliasInfoRADV` unified memory extension FFI (Item 57).
//!
//! Allows passing `VkMemoryAliasInfoRADV` (`sType = 1000999001`) in the `pNext`
//! chain of `vkMapMemory2KHR` / `vkUnmapMemory2KHR` on patched Linux/Mesa RADV
//! for zero-copy CPU-GPU VA aliasing and per-page lazy migration.

use std::ffi::c_void;

/// Patched Mesa/RADV structure type for `VkMemoryAliasInfoRADV`.
pub const VK_STRUCTURE_TYPE_MEMORY_ALIAS_INFO_RADV: i32 = 1_000_999_001;

/// FFI layout matching Mesa/RADV's `VkMemoryAliasInfoRADV`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryAliasInfoRADV {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub host_address: *mut c_void,
}

impl VkMemoryAliasInfoRADV {
    pub const fn new(host_address: *mut c_void) -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALIAS_INFO_RADV,
            p_next: std::ptr::null(),
            host_address,
        }
    }
}

/// Environment variable checked for RADV `bvh64` experimental/perftest opt-in.
pub const RADV_PERFTEST_ENV: &str = "RADV_PERFTEST";

/// `RADV.bvh64` capability descriptor for 64-byte BVH node layout probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadvBvh64Capability {
    /// True when the active Vulkan driver identifies as Mesa RADV.
    pub driver_is_radv: bool,
    /// True when `RADV.bvh64` is enabled and verified by the ray-query probe.
    pub bvh64_supported: bool,
    /// Active BVH node stride in bytes (64 when `bvh64_supported`, 128 otherwise).
    pub bvh_node_bytes: u32,
}

impl RadvBvh64Capability {
    /// Evaluates `RADV.bvh64` capability from the Vulkan driver name, optional `RADV_PERFTEST`
    /// string, and whether the runtime ray-query node probe passed.
    pub fn detect(driver_name: &str, perftest_env: Option<&str>, probe_passed: bool) -> Self {
        let driver_is_radv = driver_name.to_ascii_lowercase().contains("radv");
        let perftest_has_bvh64 = perftest_env.is_some_and(|v| {
            v.split([',', ':', ';', ' '])
                .any(|tok| tok.eq_ignore_ascii_case("bvh64"))
        });
        let bvh64_supported = driver_is_radv && perftest_has_bvh64 && probe_passed;
        Self {
            driver_is_radv,
            bvh64_supported,
            bvh_node_bytes: if bvh64_supported { 64 } else { 128 },
        }
    }

    /// Evaluates `RADV.bvh64` capability reading `RADV_PERFTEST` from the process environment.
    pub fn detect_from_env(driver_name: &str, probe_passed: bool) -> Self {
        let env_val = crate::envx::var(RADV_PERFTEST_ENV).ok();
        Self::detect(driver_name, env_val.as_deref(), probe_passed)
    }
}

/// Chained `vkMapMemory2KHR` / `vkUnmapMemory2KHR` request carrying a
/// `VkMemoryAliasInfoRADV` pNext node for zero-copy CPU-GPU VA aliasing (M2).
#[derive(Debug, Clone, Copy)]
pub struct RadvAliasMapRequest {
    pub console_va: u64,
    pub offset: u64,
    pub size: u64,
    pub alias_info: VkMemoryAliasInfoRADV,
}

impl RadvAliasMapRequest {
    /// Constructs a map request with `VkMemoryAliasInfoRADV` chained at `host_address`.
    pub fn new(console_va: u64, offset: u64, size: u64, host_address: *mut c_void) -> Self {
        Self {
            console_va,
            offset,
            size,
            alias_info: VkMemoryAliasInfoRADV::new(host_address),
        }
    }

    /// Returns the raw `pNext` pointer to attach to `VkMemoryMapInfoKHR` / `VkMemoryUnmapInfoKHR`.
    pub fn p_next_ptr(&self) -> *const c_void {
        (&self.alias_info as *const VkMemoryAliasInfoRADV).cast()
    }
}

/// Strategy selected by [`adaptive_safecopy`] (M2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeCopyStrategy {
    /// Standard `rep movsb` / `memcpy` path (fast for cached RAM or small transfers).
    RepMovsb,
    /// Streaming-load 64-byte cache-line chunked copy (avoids WC/BAR read stalls).
    StreamingLoad64,
}

/// Result summary from [`adaptive_safecopy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafeCopyStats {
    pub bytes_copied: usize,
    pub strategy: SafeCopyStrategy,
}

/// Minimum transfer size (4 KiB) to prefer streaming 64-byte loads when reading WC/BAR memory.
pub const SAFECOPY_STREAM_THRESHOLD_BYTES: usize = 4096;

/// Adaptive `safecopy` (M2): selects `RepMovsb` vs `StreamingLoad64` based on
/// whether the source is write-combined (WC/BAR) and transfer size, copying
/// `min(dst.len(), src.len())` bytes safely.
pub fn adaptive_safecopy(dst: &mut [u8], src: &[u8], src_is_wc: bool) -> SafeCopyStats {
    let len = dst.len().min(src.len());
    let strategy = if src_is_wc && len >= SAFECOPY_STREAM_THRESHOLD_BYTES {
        SafeCopyStrategy::StreamingLoad64
    } else {
        SafeCopyStrategy::RepMovsb
    };
    match strategy {
        SafeCopyStrategy::RepMovsb => {
            dst[..len].copy_from_slice(&src[..len]);
        }
        SafeCopyStrategy::StreamingLoad64 => {
            // Process in 64-byte cache-line chunks to maximize WC combine-buffer throughput.
            let mut off = 0usize;
            while off + 64 <= len {
                dst[off..off + 64].copy_from_slice(&src[off..off + 64]);
                off += 64;
            }
            if off < len {
                dst[off..len].copy_from_slice(&src[off..len]);
            }
        }
    }
    SafeCopyStats {
        bytes_copied: len,
        strategy,
    }
}

/// Pending card-side readback pull request (`pull.rs` equivalent, M2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardPullRange {
    pub console_va: u64,
    pub size: u64,
    pub fence_value: u64,
}

/// Card-side readback pull queue (M2): batches and coalesces VRAM->host pull
/// ranges so readbacks complete asynchronously without stalling graphics.
#[derive(Debug, Default)]
pub struct CardSidePullQueue {
    pending: Vec<CardPullRange>,
    pub total_pulled_bytes: u64,
}

impl CardSidePullQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues a card-side pull range, coalescing with an adjacent/overlapping
    /// range sharing the same `fence_value`.
    pub fn enqueue(&mut self, console_va: u64, size: u64, fence_value: u64) {
        if size == 0 {
            return;
        }
        if let Some(last) = self.pending.last_mut()
            && last.fence_value == fence_value
            && console_va >= last.console_va
            && console_va <= last.console_va.saturating_add(last.size)
        {
            let new_end = console_va
                .saturating_add(size)
                .max(last.console_va.saturating_add(last.size));
            last.size = new_end - last.console_va;
            return;
        }
        self.pending.push(CardPullRange {
            console_va,
            size,
            fence_value,
        });
    }

    /// Drains all pull ranges whose GPU fence `<= completed_fence`.
    pub fn drain_completed(&mut self, completed_fence: u64) -> Vec<CardPullRange> {
        let mut ready = Vec::new();
        let mut remaining = Vec::new();
        for item in self.pending.drain(..) {
            if item.fence_value <= completed_fence {
                self.total_pulled_bytes = self.total_pulled_bytes.saturating_add(item.size);
                ready.push(item);
            } else {
                remaining.push(item);
            }
        }
        self.pending = remaining;
        ready
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radv_alias_struct_has_expected_stype_and_alignment() {
        let mut dummy = 0u64;
        let info = VkMemoryAliasInfoRADV::new((&mut dummy as *mut u64).cast());
        assert_eq!(info.s_type, 1_000_999_001);
        assert!(info.p_next.is_null());
        assert!(!info.host_address.is_null());
        assert_eq!(std::mem::size_of::<VkMemoryAliasInfoRADV>(), 24);
    }

    #[test]
    fn radv_bvh64_capability_requires_radv_driver_flag_and_probe() {
        let ok = RadvBvh64Capability::detect("Mesa RADV (RDNA3)", Some("gpl,bvh64"), true);
        assert!(ok.driver_is_radv);
        assert!(ok.bvh64_supported);
        assert_eq!(ok.bvh_node_bytes, 64);

        let no_probe = RadvBvh64Capability::detect("Mesa RADV (RDNA3)", Some("bvh64"), false);
        assert!(no_probe.driver_is_radv);
        assert!(!no_probe.bvh64_supported);
        assert_eq!(no_probe.bvh_node_bytes, 128);

        let non_radv = RadvBvh64Capability::detect("NVIDIA GeForce", Some("bvh64"), true);
        assert!(!non_radv.driver_is_radv);
        assert!(!non_radv.bvh64_supported);
        assert_eq!(non_radv.bvh_node_bytes, 128);
    }

    #[test]
    fn radv_alias_map_request_and_adaptive_safecopy_work() {
        let mut buf = vec![0xABu8; 8192];
        let req = RadvAliasMapRequest::new(0x1000_0000, 0, 8192, buf.as_mut_ptr().cast());
        assert_eq!(
            req.alias_info.s_type,
            VK_STRUCTURE_TYPE_MEMORY_ALIAS_INFO_RADV
        );
        assert!(!req.p_next_ptr().is_null());

        let mut dst = vec![0u8; 8192];
        let wc_stats = adaptive_safecopy(&mut dst, &buf, true);
        assert_eq!(wc_stats.strategy, SafeCopyStrategy::StreamingLoad64);
        assert_eq!(wc_stats.bytes_copied, 8192);
        assert_eq!(dst, buf);

        let mut small_dst = vec![0u8; 256];
        let rep_stats = adaptive_safecopy(&mut small_dst, &buf[..256], true);
        assert_eq!(rep_stats.strategy, SafeCopyStrategy::RepMovsb);
        assert_eq!(small_dst, &buf[..256]);
    }

    #[test]
    fn card_side_pull_queue_coalesces_and_drains_by_fence() {
        let mut q = CardSidePullQueue::new();
        q.enqueue(0x1000, 4096, 5);
        q.enqueue(0x2000, 4096, 5); // adjacent, same fence -> coalesced
        q.enqueue(0x8000, 4096, 7);
        assert_eq!(q.pending_count(), 2);

        let ready = q.drain_completed(5);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].console_va, 0x1000);
        assert_eq!(ready[0].size, 8192);
        assert_eq!(q.total_pulled_bytes, 8192);
        assert_eq!(q.pending_count(), 1);
    }
}
