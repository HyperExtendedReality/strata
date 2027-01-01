//! Device memory for images, in blocks many images share.
//!
//! Every image had a `VkDeviceMemory` of its own: 16,193 allocations live in
//! run G261, and half of the title's render thread went to the driver making
//! and mapping them (`NtGdiDdDDICreateAllocation`, `MapGpuVirtualAddress`)
//! while the world's textures came in. `crate::image_pool` had planned slots
//! for small images, and nothing was ever placed in them.
//!
//! Only optimally tiled images live here, so `bufferImageGranularity` does
//! not come into it. An image is destroyed once the work using it is done
//! (`ComputeRunner::destroy_image_now`), so its place is free at once; what
//! was there is garbage to the next image, as fresh memory is.

use std::collections::BTreeMap;

use ash::vk;

use crate::context::GpuError;
use crate::memcount::Counted;
use crate::runner::ComputeRunner;

const BLOCK: u64 = 64 << 20;
/// Images larger than this keep an allocation of their own.
const LARGEST: u64 = 16 << 20;

/// An image's place in a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapSlot {
    block: u64,
    offset: u64,
    size: u64,
}

/// The free ranges of one block, by offset, neighbours joined.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Self {
        Self(BTreeMap::from([(0, size)]))
    }

    /// The tightest free range that takes `size` at `align`: where it goes,
    /// and what is left over.
    fn fit(&self, size: u64, align: u64) -> Option<(u64, u64)> {
        self.0
            .iter()
            .filter_map(|(&at, &len)| {
                let offset = at.next_multiple_of(align.max(1));
                let rest = (at + len).checked_sub(offset.checked_add(size)?)?;
                Some((offset, rest))
            })
            .min_by_key(|&(offset, rest)| (rest, offset))
    }

    fn take(&mut self, offset: u64, size: u64) {
        let (&at, &len) = self
            .0
            .range(..=offset)
            .next_back()
            .expect("a range `fit` gave");
        self.0.remove(&at);
        if offset > at {
            self.0.insert(at, offset - at);
        }
        let (end, taken) = (at + len, offset + size);
        if end > taken {
            self.0.insert(taken, end - taken);
        }
    }

    fn give(&mut self, mut offset: u64, mut size: u64) {
        if let Some((&at, &len)) = self.0.range(..offset).next_back()
            && at + len == offset
        {
            self.0.remove(&at);
            offset = at;
            size += len;
        }
        if let Some(len) = self.0.remove(&(offset + size)) {
            size += len;
        }
        self.0.insert(offset, size);
    }

    fn all_free(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

struct Block {
    memory: vk::DeviceMemory,
    kind: u32,
    free: Ranges,
}

#[derive(Default)]
pub struct ImageHeap {
    blocks: BTreeMap<u64, Block>,
    made: u64,
}

impl ImageHeap {
    fn place(&mut self, req: &vk::MemoryRequirements, kind: u32) -> Option<HeapSlot> {
        for (&block, b) in self.blocks.iter_mut().filter(|(_, b)| b.kind == kind) {
            if let Some((offset, _)) = b.free.fit(req.size, req.alignment) {
                b.free.take(offset, req.size);
                return Some(HeapSlot {
                    block,
                    offset,
                    size: req.size,
                });
            }
        }
        None
    }

    fn add(&mut self, memory: vk::DeviceMemory, kind: u32) {
        self.made += 1;
        self.blocks.insert(
            self.made,
            Block {
                memory,
                kind,
                free: Ranges::new(BLOCK),
            },
        );
    }

    /// Takes the blocks with nothing in them, but `keep` of each kind.
    fn empty(&mut self, keep: usize) -> Vec<vk::DeviceMemory> {
        let mut kept: BTreeMap<u32, usize> = BTreeMap::new();
        let gone: Vec<u64> = self
            .blocks
            .iter()
            .filter(|(_, b)| b.free.all_free(BLOCK))
            .filter(|(_, b)| {
                let n = kept.entry(b.kind).or_default();
                *n += 1;
                *n > keep
            })
            .map(|(&id, _)| id)
            .collect();
        gone.iter()
            .filter_map(|id| self.blocks.remove(id))
            .map(|b| b.memory)
            .collect()
    }

    /// Every block's memory (the device is going).
    pub(crate) fn take_all(&mut self) -> Vec<vk::DeviceMemory> {
        std::mem::take(&mut self.blocks)
            .into_values()
            .map(|b| b.memory)
            .collect()
    }
}

/// An image's memory: of its own (freed with it), or a place in a block.
pub(crate) struct ImageMemory {
    pub own: vk::DeviceMemory,
    pub slot: Option<HeapSlot>,
}

impl ComputeRunner {
    fn heap(&self) -> std::sync::MutexGuard<'_, ImageHeap> {
        self.image_heap.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Gives `image` memory of type `kind` and binds it.
    ///
    /// # Safety
    /// `image` was just made on this device, with optimal tiling, and `req`
    /// is what it asks for.
    pub(crate) unsafe fn bind_new_image(
        &self,
        image: vk::Image,
        req: &vk::MemoryRequirements,
        kind: u32,
    ) -> Result<ImageMemory, GpuError> {
        let alloc = |size| {
            self.alloc_memory_with_retry(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(size)
                    .memory_type_index(kind),
                &mut || self.emergency_reclaim(),
            )
        };
        if req.size <= LARGEST {
            let mut placed = self.heap().place(req, kind);
            if placed.is_none()
                // With no room for a block, the image alone may still fit.
                // SAFETY: a plain allocation.
                && let Ok(memory) = unsafe {
                    self.device.allocate_memory_counted(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(BLOCK)
                            .memory_type_index(kind),
                        None,
                    )
                }
            {
                let mut heap = self.heap();
                heap.add(memory, kind);
                placed = heap.place(req, kind);
            }
            if let Some(slot) = placed {
                let memory = self.heap().blocks[&slot.block].memory;
                // SAFETY: the range is this image's alone, and aligned.
                if let Err(e) = unsafe { self.device.bind_image_memory(image, memory, slot.offset) }
                {
                    self.free_image_memory(vk::DeviceMemory::null(), Some(slot));
                    return Err(e.into());
                }
                return Ok(ImageMemory {
                    own: vk::DeviceMemory::null(),
                    slot: Some(slot),
                });
            }
        }
        let own = alloc(req.size)?;
        // SAFETY: made for this image.
        if let Err(e) = unsafe { self.device.bind_image_memory(image, own, 0) } {
            self.free_image_memory(own, None);
            return Err(e.into());
        }
        Ok(ImageMemory { own, slot: None })
    }

    /// Takes back the memory of an image that was destroyed.
    pub(crate) fn free_image_memory(&self, own: vk::DeviceMemory, slot: Option<HeapSlot>) {
        let mut gone = vec![own];
        if let Some(s) = slot {
            let mut heap = self.heap();
            if let Some(b) = heap.blocks.get_mut(&s.block) {
                b.free.give(s.offset, s.size);
                if b.free.all_free(BLOCK) {
                    gone.extend(heap.empty(2));
                }
            }
        }
        for m in gone {
            // SAFETY: nothing is bound to it any more; null is ignored.
            unsafe { self.device.free_memory_counted(m, None) };
        }
    }

    /// The blocks' bytes, and how many of them images use.
    pub(crate) fn image_heap_use(&self) -> (u64, u64) {
        let heap = self.heap();
        let free: u64 = heap.blocks.values().flat_map(|b| b.free.0.values()).sum();
        let all = heap.blocks.len() as u64 * BLOCK;
        (all, all - free)
    }

    /// Gives back every block with nothing in it.
    pub(crate) fn trim_image_heap(&self) {
        let gone = self.heap().empty(0);
        for m in gone {
            // SAFETY: as above.
            unsafe { self.device.free_memory_counted(m, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_never_overlap_and_join_again() {
        let mut free = Ranges::new(BLOCK);
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut x = 0x9E37_79B9u64;
        for round in 0..4000 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            if round % 3 == 2 && !live.is_empty() {
                let (at, size) = live.swap_remove((x >> 33) as usize % live.len());
                free.give(at, size);
                continue;
            }
            let size = ((x >> 40) % 700 + 1) * 1024;
            let align = 1u64 << ((x >> 20) % 5 + 12);
            let Some((at, _)) = free.fit(size, align) else {
                continue;
            };
            assert_eq!(at % align, 0);
            assert!(at + size <= BLOCK);
            assert!(live.iter().all(|&(b, n)| at + size <= b || b + n <= at));
            free.take(at, size);
            live.push((at, size));
        }
        for (at, size) in live {
            free.give(at, size);
        }
        assert!(free.all_free(BLOCK));
    }

    #[test]
    fn small_buffers_have_a_second_place_to_go() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let small = vk::MemoryRequirements {
            size: 1 << 20,
            alignment: 256,
            memory_type_bits: u32::MAX,
        };
        // A card without such a window has no second place.
        let Some(memory) = runner.window_memory(&small) else {
            return;
        };
        // SAFETY: just made, and nothing is bound to it.
        unsafe { runner.device.free_memory_counted(memory, None) };
        let large = vk::MemoryRequirements {
            size: 64 << 20,
            ..small
        };
        assert!(runner.window_memory(&large).is_none());
    }

    #[test]
    fn images_share_blocks_and_give_them_back() {
        use crate::images::{ImageShape, ImageSpec};
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let spec = |side| ImageSpec {
            format: vk::Format::R8G8B8A8_UNORM,
            width: side,
            height: side,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: false,
            components: vk::ComponentMapping::default(),
        };
        let before = runner.heap().blocks.len();
        let images: Vec<_> = (0..256)
            .map(|_| runner.create_image(&spec(256)).unwrap())
            .collect();
        assert!(images.iter().all(|i| i.pooled_slot.is_some()));
        assert!(runner.heap().blocks.len() <= before + 2, "64 MiB of texels");
        // Too large for a block.
        let large = runner.create_image(&spec(4096)).unwrap();
        assert!(large.pooled_slot.is_none());
        for i in images.into_iter().chain([large]) {
            runner.destroy_image(i);
        }
        runner.wait_in_flight().unwrap();
        // Those kept for the next image of their size hold their places.
        let spares = runner.image_spares.lock().unwrap().drain_all();
        for i in spares {
            runner.destroy_image_raw(i);
        }
        runner.trim_image_heap();
        assert!(runner.heap().blocks.len() <= before);
    }
}
