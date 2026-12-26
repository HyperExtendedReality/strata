//! Set 2: all memory the card can address, as uniform buffers.
//!
//! A shader reads what is the same for a whole wave (constants, descriptors)
//! by the address it works out. Through a pointer AMD's Windows driver for
//! this generation makes that a vector load, one read a lane, and all that is
//! worked out from it is done a lane at a time too: a character's pixel
//! shader hashed each of its 72 texture descriptors 64 times over. A read of
//! a uniform buffer at an index that is the same for the wave it makes a
//! scalar load, and scalar arithmetic after it.
//!
//! So [`COUNT`] uniform buffers cover the address space, one starting every
//! [`STEP`] bytes and each twice that long, so a read never crosses an end.
//! They are written once: a buffer descriptor on this hardware is an address
//! and a length, whatever is mapped there. No `VkBuffer` starts at a window's
//! address, so the offset into the one they are written from counts modulo
//! 2^64 (the driver adds it to that buffer's address): only AMD's driver is
//! asked for this ([`supported`]), and only after a read through a window
//! gave the right words ([`crate::runner::ComputeRunner::windows_work`]).

use ash::vk;
use strata_shader::scalar_reads::{WINDOW_BITS, WINDOWS as COUNT};

use crate::layout::PUSH_STAGES;

/// The window that shows Strata's own words instead of memory: the title has
/// nothing between 2 and 4 GiB. First of them the address of the table of
/// [`crate::store_marks`].
pub(crate) const OWN: u32 = 1;
const OWN_LEN: u64 = 16;

pub(crate) const STEP: u64 = 1 << WINDOW_BITS;
/// The longest a multiple of 16 bytes can be here.
const LEN: u64 = 0xffff_fff0;

#[derive(Default)]
pub(crate) struct Windows {
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
}

/// `STRATA_SCALAR_READS=0` turns the windows off.
pub(crate) fn supported(
    vendor: u32,
    core: &vk::PhysicalDeviceFeatures,
    f: &vk::PhysicalDeviceVulkan12Features<'_>,
    limits: &vk::PhysicalDeviceLimits,
) -> bool {
    const AMD: u32 = 0x1002;
    cfg!(windows)
        && vendor == AMD
        && !crate::envx::var("STRATA_SCALAR_READS").is_ok_and(|v| v.trim() == "0")
        && core.shader_uniform_buffer_array_dynamic_indexing == vk::TRUE
        && core.shader_int64 == vk::TRUE
        && f.uniform_buffer_standard_layout == vk::TRUE
        && f.buffer_device_address == vk::TRUE
        && u64::from(limits.max_uniform_buffer_range) >= LEN
        && limits.max_per_stage_descriptor_uniform_buffers > COUNT
        && limits.max_descriptor_set_uniform_buffers > COUNT
}

impl Windows {
    /// # Safety
    /// `device` is live; the caller calls [`Self::destroy`].
    pub(crate) unsafe fn create(device: &ash::Device) -> Result<Self, vk::Result> {
        // SAFETY: what is made is destroyed on every failure after it.
        unsafe {
            let mut made = Self {
                set_layout: device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(0)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .descriptor_count(COUNT)
                            .stage_flags(PUSH_STAGES),
                    ]),
                    None,
                )?,
                ..Self::default()
            };
            let mut rest = || -> Result<(), vk::Result> {
                made.pool = device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&[vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::UNIFORM_BUFFER,
                            descriptor_count: COUNT,
                        }]),
                    None,
                )?;
                made.set = device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(made.pool)
                        .set_layouts(&[made.set_layout]),
                )?[0];
                Ok(())
            };
            if let Err(e) = rest() {
                made.destroy(device);
                return Err(e);
            }
            Ok(made)
        }
    }

    /// Writes the windows, from a buffer at device address `at` that lives as
    /// long as they do and holds what [`OWN`] shows.
    pub(crate) fn write(&self, device: &ash::Device, buffer: vk::Buffer, at: u64) {
        let infos: Vec<_> = (0..u64::from(COUNT))
            .map(|n| {
                let info = vk::DescriptorBufferInfo::default().buffer(buffer);
                if n == u64::from(OWN) {
                    info.offset(0).range(OWN_LEN)
                } else {
                    info.offset((n * STEP).wrapping_sub(at)).range(LEN)
                }
            })
            .collect();
        // SAFETY: the set is not in use yet.
        unsafe {
            device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&infos)],
                &[],
            );
        }
    }

    /// # Safety
    /// Nothing uses the set any more.
    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded; null handles are ignored.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
