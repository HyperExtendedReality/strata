//! Hardware descriptor buffers (`VK_EXT_descriptor_buffer`) and push-descriptor
//! (`VK_KHR_push_descriptor`) helpers (`STRATA_DESCRIPTOR_BUFFER`).

use ash::vk;

/// Policy for `STRATA_DESCRIPTOR_BUFFER` (`auto` | `1` | `0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DescriptorBufferPolicy {
    #[default]
    Auto,
    ForceOn,
    Off,
}

impl DescriptorBufferPolicy {
    pub fn from_env() -> Self {
        Self::parse(crate::envx::var("STRATA_DESCRIPTOR_BUFFER").ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "false" | "off" | "no") => Self::Off,
            Some("1" | "true" | "on" | "yes") => Self::ForceOn,
            _ => Self::Auto,
        }
    }

    pub fn is_active(self, device_supported: bool) -> bool {
        match self {
            Self::Off => false,
            Self::Auto | Self::ForceOn => device_supported,
        }
    }
}

/// Queried `VK_EXT_descriptor_buffer` sizes and alignment constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorBufferCaps {
    pub offset_alignment: u64,
    pub sampled_image_size: usize,
    pub storage_image_size: usize,
    pub sampler_size: usize,
    pub uniform_buffer_size: usize,
    pub storage_buffer_size: usize,
    pub max_resource_address_space: u64,
    pub max_sampler_address_space: u64,
}

impl DescriptorBufferCaps {
    /// Queries `vk::PhysicalDeviceDescriptorBufferPropertiesEXT` from `pdev`.
    ///
    /// # Safety
    /// `pdev` must advertise `VK_EXT_descriptor_buffer`.
    pub unsafe fn query(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Self {
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
        Self {
            offset_alignment: props.descriptor_buffer_offset_alignment.max(1),
            sampled_image_size: props.sampled_image_descriptor_size,
            storage_image_size: props.storage_image_descriptor_size,
            sampler_size: props.sampler_descriptor_size,
            uniform_buffer_size: props.uniform_buffer_descriptor_size,
            storage_buffer_size: props.storage_buffer_descriptor_size,
            max_resource_address_space: props.resource_descriptor_buffer_address_space_size,
            max_sampler_address_space: props.sampler_descriptor_buffer_address_space_size,
        }
    }
}

/// Per-frame aligned bump allocator for descriptor-buffer slices.
#[derive(Debug, Clone)]
pub struct DescriptorRingAllocator {
    capacity: u64,
    alignment: u64,
    frames: usize,
    frame_stride: u64,
    current_frame: usize,
    cursor: u64,
}

impl DescriptorRingAllocator {
    pub fn new(total_capacity: u64, alignment: u64, frames_in_flight: usize) -> Self {
        let align = alignment.max(1);
        let frames = frames_in_flight.max(1);
        let frame_stride = (total_capacity / frames as u64) & !(align - 1);
        Self {
            capacity: frame_stride * frames as u64,
            alignment: align,
            frames,
            frame_stride,
            current_frame: 0,
            cursor: 0,
        }
    }

    pub fn align_up(&self, value: u64) -> u64 {
        let rem = value % self.alignment;
        if rem == 0 {
            value
        } else {
            value + (self.alignment - rem)
        }
    }

    /// Advances to the next frame-in-flight slot and resets its bump cursor.
    pub fn begin_frame(&mut self, frame_slot: usize) {
        self.current_frame = frame_slot % self.frames;
        self.cursor = 0;
    }

    /// Allocates an aligned byte range within the current frame's slice.
    pub fn alloc(&mut self, bytes: u64) -> Option<u64> {
        let aligned_len = self.align_up(bytes.max(1));
        let next = self.cursor.checked_add(aligned_len)?;
        if next > self.frame_stride {
            return None;
        }
        let base = (self.current_frame as u64) * self.frame_stride + self.cursor;
        self.cursor = next;
        Some(base)
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn used_in_frame(&self) -> u64 {
        self.cursor
    }
}

/// Safe wrapper around `ash::khr::push_descriptor::Device` for zero-pool
/// internal compute dispatches.
pub struct PushDescriptorDispatch {
    loader: ash::khr::push_descriptor::Device,
}

impl PushDescriptorDispatch {
    pub fn new(instance: &ash::Instance, device: &ash::Device) -> Self {
        Self {
            loader: ash::khr::push_descriptor::Device::new(instance, device),
        }
    }

    /// Pushes descriptor writes directly into `cmd` without allocating a descriptor set.
    ///
    /// # Safety
    /// `cmd`, `layout`, and all handles in `writes` must be valid for the duration of recording.
    pub unsafe fn push_compute(
        &self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        set: u32,
        writes: &[vk::WriteDescriptorSet<'_>],
    ) {
        unsafe {
            self.loader.cmd_push_descriptor_set(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                set,
                writes,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_and_ring_allocator_alignment_and_reset() {
        assert_eq!(
            DescriptorBufferPolicy::parse(None),
            DescriptorBufferPolicy::Auto
        );
        assert_eq!(
            DescriptorBufferPolicy::parse(Some("off")),
            DescriptorBufferPolicy::Off
        );
        assert!(DescriptorBufferPolicy::Auto.is_active(true));
        assert!(!DescriptorBufferPolicy::Off.is_active(true));

        let mut ring = DescriptorRingAllocator::new(4096, 64, 2);
        assert_eq!(ring.capacity(), 4096);
        ring.begin_frame(0);
        assert_eq!(ring.alloc(32), Some(0));
        assert_eq!(ring.alloc(65), Some(64));
        assert_eq!(ring.used_in_frame(), 192);

        ring.begin_frame(1);
        assert_eq!(ring.alloc(64), Some(2048));
        assert_eq!(ring.alloc(2048), None);
    }

    #[test]
    fn runner_initializes_push_desc_and_desc_ring_when_supported() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        assert_eq!(runner.push_desc.is_some(), runner.push_descriptor_active());
        assert_eq!(
            runner.desc_ring.is_some(),
            runner.descriptor_buffer_active()
        );
        if let Some(ring) = &runner.desc_ring {
            let mut r = ring.lock().unwrap();
            r.begin_frame(0);
            assert!(r.alloc(64).is_some());
        }
    }
}
