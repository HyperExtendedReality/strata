//! One unbroken device range per title reservation.
//!
//! Title memory is imported in 16 MiB chunks, and each import is a Vulkan
//! buffer at a device address of the driver's choosing. A title buffer that
//! crosses from one chunk into the next is unbroken for the title but was not
//! for the GPU: past the chunk's end its stores went to whatever import sat
//! there. In run G250 the light cluster buffer (`CS_ClusterLights*`, 1.5 MiB)
//! wrote 0x8d2e0 bytes over the start of an unrelated chunk of the main heap,
//! which had crashed or hung the title in runs G247 to G250.
//!
//! A span is a sparse buffer over the reservation, with each chunk's imported
//! memory bound at the chunk's own offset. Still zero-copy, and a renewed import
//! keeps its address. Where nothing is bound, `residencyNonResidentStrict` makes
//! reads zero and drops stores.

use ash::vk;

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};

/// The most one sparse buffer covers; chunks are powers of two below it.
const PART: u64 = 1 << 31;

/// The sparse buffers over one reservation, each made when first needed.
#[derive(Default)]
pub struct Span {
    pub len: u64,
    /// By part index.
    parts: std::collections::BTreeMap<u64, BdaBuffer>,
}

impl Span {
    pub fn new(len: u64) -> Self {
        Self {
            len,
            parts: Default::default(),
        }
    }

    /// The offset into the reservation the device address `addr` stands for.
    pub fn offset_of(&self, addr: u64) -> Option<u64> {
        self.parts.iter().find_map(|(i, p)| {
            let off = addr.checked_sub(p.bda)?;
            // A part may be larger than what is left of the reservation.
            (off < p.size && i * PART + off < self.len).then_some(i * PART + off)
        })
    }

    /// The buffer holding `offset`, the offset into it and the bytes left.
    pub fn buffer_at(&self, offset: u64) -> Option<(vk::Buffer, u64, u64)> {
        let p = self.parts.get(&(offset / PART))?;
        let at = offset % PART;
        Some((p.buffer, at, p.size.checked_sub(at)?))
    }

    /// Whether binding at `offset` makes a buffer first.
    pub(crate) fn needs_part(&self, offset: u64) -> bool {
        !self.parts.contains_key(&(offset / PART))
    }

    /// Binds `chunk`'s memory at `offset`, or nothing when `None`, and returns
    /// the device address there. Waits until the binding holds.
    ///
    /// `title` are the title's address ranges: a device address is not told
    /// from a title address where the two share numbers, so a new buffer is
    /// not placed on one.
    pub(crate) fn bind(
        &mut self,
        runner: &ComputeRunner,
        offset: u64,
        size: u64,
        chunk: Option<&BdaBuffer>,
        title: &[(u64, u64)],
    ) -> Result<u64, GpuError> {
        let (index, at) = (offset / PART, offset % PART);
        if size == 0 || offset.checked_add(size).is_none_or(|e| e > self.len) || at + size > PART {
            return Err(GpuError::HostMemory);
        }
        if self.needs_part(offset) {
            let part = runner.create_span_buffer((self.len - index * PART).min(PART), title)?;
            self.parts.insert(index, part);
        }
        let part = &self.parts[&index];
        runner.bind_span_memory(
            part.buffer,
            at,
            size,
            chunk.map_or(vk::DeviceMemory::null(), |c| c.memory),
        )?;
        Ok(part.bda + at)
    }

    /// Frees the buffers once no GPU work uses them.
    pub(crate) fn free(self, runner: &ComputeRunner) {
        for part in self.parts.into_values() {
            runner.free_bda_buffer(part);
        }
    }
}

static RESERVED: std::sync::OnceLock<fn() -> Vec<(u64, u64)>> = std::sync::OnceLock::new();

/// Installs what lists every address range the title reserved (once), with or
/// without memory in it: a device range put there is in the way later.
pub fn set_reserved_hook(hook: fn() -> Vec<(u64, u64)>) {
    let _ = RESERVED.set(hook);
}

pub(crate) fn reserved() -> Vec<(u64, u64)> {
    RESERVED.get().map_or_else(Vec::new, |hook| hook())
}

/// The bytes asked for at the `n`th try for a device range of `len`: a small
/// one fits the gaps between the title's ranges, and the driver offers those
/// one after the other (run G254: four tries, all refused); a larger one does
/// not. Only address space is used.
fn try_len(len: u64, n: u32) -> u64 {
    const SECOND: u64 = 64 << 20;
    if n == 0 {
        len
    } else {
        len.max((SECOND << (n - 1)).min(PART))
    }
}

/// Whether `[base, base + len)` shares numbers with one of `ranges`.
fn meets(base: u64, len: u64, ranges: &[(u64, u64)]) -> bool {
    ranges
        .iter()
        .any(|&(b, l)| base < b.saturating_add(l) && b < base.saturating_add(len))
}

impl ComputeRunner {
    /// Whether title reservations can have a [`Span`] here
    /// (`STRATA_SPANS=0` turns them off).
    pub fn spans(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.sparse_buffers
            && !*OFF.get_or_init(|| crate::envx::var("STRATA_SPANS").is_ok_and(|v| v.trim() == "0"))
    }

    fn create_span_buffer(&self, len: u64, title: &[(u64, u64)]) -> Result<BdaBuffer, GpuError> {
        const TRIES: u32 = 10;
        // Kept until the end: the driver gives a freed range out again.
        let mut refused = Vec::new();
        let mut made = Err(GpuError::HostMemory);
        for n in 0..TRIES {
            let len = try_len(len, n);
            made = self.create_span_buffer_anywhere(len);
            match made {
                Ok(b) if meets(b.bda, len, title) => {
                    refused.push(b);
                    made = Err(GpuError::HostMemory);
                }
                _ => break,
            }
        }
        for b in refused {
            self.destroy_bda_buffer_now(b);
        }
        if let Ok(b) = &made {
            eprintln!("[strata-gpu] span: {len:#x} bytes at device {:#x}", b.bda);
        }
        made
    }

    fn create_span_buffer_anywhere(&self, len: u64) -> Result<BdaBuffer, GpuError> {
        let mut external = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let families = self
            .async_compute_queue
            .map(|(family, _)| [self.queue_family, family]);
        let mut info = vk::BufferCreateInfo::default()
            .flags(
                vk::BufferCreateFlags::SPARSE_BINDING
                    | vk::BufferCreateFlags::SPARSE_RESIDENCY
                    | vk::BufferCreateFlags::SPARSE_ALIASED,
            )
            .size(len)
            .usage(self.host_import_usage())
            .push_next(&mut external);
        if let Some(families) = families.as_ref() {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }
        // SAFETY: valid create info; the buffer is owned by the result.
        unsafe {
            let buffer = self.device.create_buffer(&info, None)?;
            let bda = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            if bda == 0 {
                self.device.destroy_buffer(buffer, None);
                return Err(GpuError::HostMemory);
            }
            Ok(BdaBuffer::unbacked(buffer, bda, len))
        }
    }

    fn bind_span_memory(
        &self,
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
        memory: vk::DeviceMemory,
    ) -> Result<(), GpuError> {
        if self.is_device_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST.into());
        }
        crate::gpu_stall::note(format!(
            "{} {size:#x} bytes at {offset:#x} of a span",
            if memory == vk::DeviceMemory::null() {
                "took away"
            } else {
                "bound"
            }
        ));
        // SAFETY: `buffer` is a sparse buffer, the range is inside it, and
        // `memory` (when any) is a whole imported allocation of `size` bytes.
        unsafe {
            let need = self.device.get_buffer_memory_requirements(buffer);
            if !offset.is_multiple_of(need.alignment) || !size.is_multiple_of(need.alignment) {
                return Err(GpuError::HostMemory);
            }
            let binds = [vk::SparseMemoryBind::default()
                .resource_offset(offset)
                .size(size)
                .memory(memory)];
            let buffers = [vk::SparseBufferMemoryBindInfo::default()
                .buffer(buffer)
                .binds(&binds)];
            let info = [vk::BindSparseInfo::default().buffer_binds(&buffers)];
            let cached = self
                .idle_fences
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop();
            let fence = match cached {
                Some(f) => f,
                None => self
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)?,
            };
            // On the copy queue when it can: a bind on the graphics queue
            // waits behind every pass submitted before it.
            let bound = match self.transfer.as_ref().filter(|t| t.binds_sparse) {
                Some(t) => {
                    let queue = t.queue.lock().unwrap_or_else(|e| e.into_inner());
                    self.device.queue_bind_sparse(*queue, &info, fence)
                }
                None => {
                    let _queue = self.lock_queue();
                    self.device.queue_bind_sparse(self.queue, &info, fence)
                }
            };
            if bound == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.log_device_fault();
            }
            let done = bound.and_then(|()| self.wait_fence_sliced(fence));
            let mut idle = self.idle_fences.lock().unwrap_or_else(|e| e.into_inner());
            if done.is_ok() && idle.len() < 8 && self.device.reset_fences(&[fence]).is_ok() {
                idle.push(fence);
            } else {
                self.device.destroy_fence(fence, None);
            }
            done.map_err(Into::into)
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_refused_device_range_is_asked_for_larger() {
        assert_eq!(super::try_len(0x26_0000, 0), 0x26_0000);
        assert_eq!(super::try_len(0x26_0000, 1), 64 << 20);
        assert_eq!(super::try_len(0x26_0000, 2), 128 << 20);
        assert_eq!(super::try_len(0x26_0000, 9), super::PART);
        assert_eq!(super::try_len(super::PART, 3), super::PART);
    }

    #[test]
    fn a_device_range_on_title_numbers_is_refused() {
        let title = [(0x9_0000_0000u64, 0x48a0_0000u64)];
        assert!(super::meets(0x8_f000_0000, 0x2000_0000, &title));
        assert!(super::meets(0x9_1000_0000, 1, &title));
        assert!(!super::meets(0x8_f000_0000, 0x1000_0000, &title));
        assert!(!super::meets(0x9_48a0_0000, 0x1000, &title));
    }
}
