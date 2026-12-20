//! Live `VkDeviceMemory` count. Windows drivers cap it
//! (`maxMemoryAllocationCount`, 4096 on AMD); past the cap every
//! allocation fails as "out of host memory" whatever the heaps hold
//! (run G35: refusals at 152 s with heap 1 at 6.6 of 15.5 GB, then a
//! device loss).

use ash::vk;
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

/// Live allocations now, and the most there have been.
pub fn live() -> (i64, i64) {
    (LIVE.load(Relaxed), PEAK.load(Relaxed))
}

/// `allocate_memory` / `free_memory` that keep the count.
pub trait Counted {
    unsafe fn allocate_memory_counted(
        &self,
        info: &vk::MemoryAllocateInfo,
        cb: Option<&vk::AllocationCallbacks>,
    ) -> ash::prelude::VkResult<vk::DeviceMemory>;
    unsafe fn free_memory_counted(
        &self,
        memory: vk::DeviceMemory,
        cb: Option<&vk::AllocationCallbacks>,
    );
}

impl Counted for ash::Device {
    unsafe fn allocate_memory_counted(
        &self,
        info: &vk::MemoryAllocateInfo,
        cb: Option<&vk::AllocationCallbacks>,
    ) -> ash::prelude::VkResult<vk::DeviceMemory> {
        let r = unsafe { self.allocate_memory(info, cb) };
        if r.is_ok() {
            let n = LIVE.fetch_add(1, Relaxed) + 1;
            PEAK.fetch_max(n, Relaxed);
        }
        r
    }

    unsafe fn free_memory_counted(
        &self,
        memory: vk::DeviceMemory,
        cb: Option<&vk::AllocationCallbacks>,
    ) {
        if memory != vk::DeviceMemory::null() {
            LIVE.fetch_sub(1, Relaxed);
        }
        unsafe { self.free_memory(memory, cb) }
    }
}
