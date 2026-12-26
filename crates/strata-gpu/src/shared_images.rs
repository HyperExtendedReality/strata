//! The shared image table (set 1): one descriptor set for the device's life
//! with [`SHARED_IMAGES`] sampled images of each class, bound with every
//! translated pipeline and updated in place, which shaders index with what
//! they find a T# under in the looked-up table
//! (`strata_shader::resource::dynamic`, `crate::texture::LookupRef`).
//!
//! Ported: slot 0 of every array is the zero image, a view keeps its slot while
//! it lives, and a slot is given to another view only once nothing names it, and
//! its view is gone or the work that could read it is done (views are destroyed
//! only after the work using them has finished). Before, each draw wrote the
//! looked-up images into a set of its own, 128 at most: that was most of the
//! binding time of a world frame, and every T# past the 128th read as zeros.

use std::sync::Mutex;

use ash::vk;
use ash::vk::Handle;
use strata_shader::fast_hash::HashMap;
use strata_shader::resource::{ImageDim, SHARED_IMAGES};
use strata_shader::spirv::IMAGE_DIMS;

use crate::context::GpuError;
use crate::layout::{PUSH_STAGES, push_bytes};
use crate::runner::ComputeRunner;

/// The slot of a T# the host knows and has no image for: the zero image,
/// without the request a miss (slot 0) makes.
pub(crate) const NULL_SLOT: u32 = 1;
const FIRST_SLOT: u32 = 2;

fn class_of(dim: ImageDim) -> usize {
    strata_shader::resource::dynamic::bank_of(dim) as usize
}

/// Whether the device can hold the table: sampled images updated while
/// bound, most of them unwritten, indexed per lane.
pub(crate) fn supported(
    f: &vk::PhysicalDeviceVulkan12Features<'_>,
    p: &vk::PhysicalDeviceVulkan12Properties<'_>,
) -> bool {
    let own = SHARED_IMAGES * IMAGE_DIMS.len() as u32;
    // Set 0's arrays count against the same limits.
    let all = own + 8 * strata_shader::spirv::IMAGE_ARRAY_LEN;
    f.descriptor_binding_partially_bound == vk::TRUE
        && f.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
        && f.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
        && p.max_per_stage_descriptor_update_after_bind_sampled_images >= all
        && p.max_descriptor_set_update_after_bind_sampled_images >= all
        && p.max_per_stage_update_after_bind_resources >= all
        && p.max_update_after_bind_descriptors_in_all_pools >= own
}

#[derive(Default, Clone, Copy)]
struct Slot {
    /// The view written there (0: none).
    view: u64,
    /// How many table entries name the slot.
    refs: u32,
    /// The submission being recorded when the last of them let go.
    mark: u64,
}

#[derive(Default)]
struct Class {
    next: u32,
    free: Vec<u32>,
    /// Slots nothing names any more whose view still lives, by the
    /// submission that may still read them: named again they are kept, else
    /// given away when no other slot is left (run G261: views of 2,000
    /// dropped entries a quarter minute filled the array).
    idle: std::collections::VecDeque<(u32, u64)>,
    slots: Vec<Slot>,
}

#[derive(Default)]
struct Slots {
    by_view: HashMap<(u64, usize), u32>,
    classes: [Class; IMAGE_DIMS.len()],
    zero: [vk::ImageView; IMAGE_DIMS.len()],
}

/// Set 1 and the pipeline layout of shaders that read it.
pub(crate) struct SharedImages {
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    /// Set 0 as in the global layout, then this set: compatible with the
    /// global layout for set 0 and the push constants.
    pub(crate) pipe_layout: vk::PipelineLayout,
    /// Both sets and the windows on memory after them (set 2,
    /// [`crate::windows`]), and the pipeline layout of shaders that read
    /// through those; null where the device cannot.
    pub(crate) windows: crate::windows::Windows,
    pub(crate) windows_layout: vk::PipelineLayout,
    slots: Mutex<Slots>,
}

impl SharedImages {
    /// # Safety
    /// `device` is live and has the features [`supported`] asks for; the
    /// caller calls [`Self::destroy`].
    pub(crate) unsafe fn create(
        device: &ash::Device,
        set0: vk::DescriptorSetLayout,
        with_windows: bool,
    ) -> Result<Self, vk::Result> {
        let bindings: [_; IMAGE_DIMS.len()] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(SHARED_IMAGES)
                .stage_flags(PUSH_STAGES)
        });
        let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::PARTIALLY_BOUND; IMAGE_DIMS.len()];
        let mut flags =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        // SAFETY: forwarded from the caller; what is made is destroyed on
        // every failure after it.
        unsafe {
            let set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&bindings)
                    .push_next(&mut flags),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: SHARED_IMAGES * IMAGE_DIMS.len() as u32,
            }];
            let mut made = Self {
                set_layout,
                pool: vk::DescriptorPool::null(),
                set: vk::DescriptorSet::null(),
                pipe_layout: vk::PipelineLayout::null(),
                windows: crate::windows::Windows::default(),
                windows_layout: vk::PipelineLayout::null(),
                slots: Mutex::default(),
            };
            let mut rest = || -> Result<(), vk::Result> {
                made.pool = device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )?;
                made.set = device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(made.pool)
                        .set_layouts(&[set_layout]),
                )?[0];
                let layout = |sets: &[vk::DescriptorSetLayout]| {
                    device.create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(sets)
                            .push_constant_ranges(&[vk::PushConstantRange::default()
                                .stage_flags(PUSH_STAGES)
                                .offset(0)
                                .size(push_bytes())]),
                        None,
                    )
                };
                made.pipe_layout = layout(&[set0, set_layout])?;
                if with_windows {
                    made.windows = crate::windows::Windows::create(device)?;
                    made.windows_layout = layout(&[set0, set_layout, made.windows.set_layout])?;
                }
                Ok(())
            };
            match rest() {
                Ok(()) => Ok(made),
                Err(e) => {
                    made.destroy(device);
                    Err(e)
                }
            }
        }
    }

    /// # Safety
    /// Nothing uses the set or a pipeline of the layout any more.
    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded; null handles are ignored.
        unsafe {
            device.destroy_pipeline_layout(self.windows_layout, None);
            self.windows.destroy(device);
            device.destroy_pipeline_layout(self.pipe_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Slots> {
        self.slots.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self, device: &ash::Device, class: usize, slot: u32, view: vk::ImageView) {
        let info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)];
        // SAFETY: the binding is update-after-bind, `view` is live, and the
        // caller holds the lock of the set's slots.
        unsafe {
            device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(class as u32)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&info)],
                &[],
            );
        }
    }

    /// The zero image of each class, in the slots that name it.
    pub(crate) fn set_zero(&self, device: &ash::Device, zero: [vk::ImageView; IMAGE_DIMS.len()]) {
        let mut s = self.lock();
        s.zero = zero;
        for (class, view) in zero.into_iter().enumerate() {
            for slot in 0..FIRST_SLOT {
                self.write(device, class, slot, view);
            }
            s.classes[class].next = FIRST_SLOT;
            s.classes[class].slots = vec![Slot::default(); FIRST_SLOT as usize];
        }
    }

    /// The slot of `view` in class `dim`'s array, named once more; `None`
    /// when all are taken.
    pub(crate) fn acquire(
        &self,
        runner: &ComputeRunner,
        view: vk::ImageView,
        dim: ImageDim,
    ) -> Option<u32> {
        let class = class_of(dim);
        // Asking what work is done may destroy images, and so call `forget`:
        // never with the lock held. Two threads may both ask; no harm.
        let mut done_before = 0;
        loop {
            let mut guard = self.lock();
            let s = &mut *guard;
            let c = &mut s.classes[class];
            if let Some(&slot) = s.by_view.get(&(view.as_raw(), class)) {
                c.slots[slot as usize].refs += 1;
                return Some(slot);
            }
            let slot = if let Some(slot) = c.free.pop() {
                slot
            } else if c.next < SHARED_IMAGES {
                c.next += 1;
                c.slots.push(Slot::default());
                c.next - 1
            } else {
                let &(slot, mark) = c.idle.front()?;
                let old = &c.slots[slot as usize];
                if old.refs != 0 || old.view == 0 || old.mark != mark {
                    // Named again since, or freed with its view.
                    c.idle.pop_front();
                    continue;
                }
                if mark >= done_before {
                    drop(guard);
                    if runner.submission_mark() <= mark || !runner.submissions_done_before(mark + 1)
                    {
                        return None;
                    }
                    done_before = mark + 1;
                    continue;
                }
                c.idle.pop_front();
                s.by_view.remove(&(old.view, class));
                slot
            };
            c.slots[slot as usize] = Slot {
                view: view.as_raw(),
                refs: 1,
                mark: 0,
            };
            s.by_view.insert((view.as_raw(), class), slot);
            self.write(&runner.device, class, slot, view);
            return Some(slot);
        }
    }

    /// Names `slot` of class `dim` once more; `false` when its view is gone.
    pub(crate) fn again(&self, dim: ImageDim, slot: u32) -> bool {
        if slot < FIRST_SLOT {
            return false;
        }
        let mut s = self.lock();
        let e = &mut s.classes[class_of(dim)].slots[slot as usize];
        if e.view == 0 {
            return false;
        }
        e.refs += 1;
        true
    }

    /// `slot` of class `dim` is named once less.
    pub(crate) fn release(&self, runner: &ComputeRunner, dim: ImageDim, slot: u32) {
        if slot < FIRST_SLOT {
            return;
        }
        let mut s = self.lock();
        let c = &mut s.classes[class_of(dim)];
        let e = &mut c.slots[slot as usize];
        e.refs = e.refs.saturating_sub(1);
        if e.refs != 0 {
            return;
        }
        if e.view == 0 {
            c.free.push(slot);
            return;
        }
        e.mark = runner.submission_mark();
        c.idle.push_back((slot, e.mark));
        if c.idle.len() > 4 * SHARED_IMAGES as usize {
            let slots = &c.slots;
            c.idle.retain(|&(slot, mark)| {
                let e = &slots[slot as usize];
                e.refs == 0 && e.view != 0 && e.mark == mark
            });
        }
    }

    /// The views `handles` are about to be destroyed (no work uses them):
    /// their slots read zeros, and are free once no entry names them.
    pub(crate) fn forget(&self, device: &ash::Device, handles: &[u64]) {
        let mut s = self.lock();
        let s = &mut *s;
        for &h in handles {
            for class in 0..IMAGE_DIMS.len() {
                if let Some(slot) = s.by_view.remove(&(h, class)) {
                    self.write(device, class, slot, s.zero[class]);
                    let c = &mut s.classes[class];
                    c.slots[slot as usize].view = 0;
                    if c.slots[slot as usize].refs == 0 {
                        c.free.push(slot);
                    }
                }
            }
        }
    }
}

/// What a set without a table of its own points shaders at: an empty table,
/// and a ring nothing reads.
pub(crate) struct EmptyLookup {
    addresses: vk::Buffer,
}

impl EmptyLookup {
    pub(crate) fn new(runner: &ComputeRunner) -> Result<Self, GpuError> {
        use strata_shader::resource::dynamic::{GROUP_BYTES, REQUEST_BYTES};
        let groups = runner.alloc_bda_buffer(u64::from(GROUP_BYTES))?;
        let requests = runner.alloc_bda_buffer(u64::from(REQUEST_BYTES))?;
        let addresses =
            runner.alloc_bda_buffer_with_usage(256, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        // SAFETY: all three are mapped for at least these sizes.
        unsafe {
            groups.ptr.write_bytes(0, GROUP_BYTES as usize);
            requests.ptr.write_bytes(0, REQUEST_BYTES as usize);
            let a = addresses.ptr.cast::<u64>();
            a.write_volatile(groups.bda);
            a.add(1).write_volatile(requests.bda);
        }
        // All three live as long as the device.
        Ok(Self {
            addresses: addresses.buffer,
        })
    }

    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.addresses
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::images::{ImageShape, ImageSpec};

    #[test]
    fn slots_nothing_names_are_given_away_when_all_are_taken() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let Some(shared) = &runner.shared else {
            eprintln!("no shared table: skipped");
            return;
        };
        let image = || {
            let spec = ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: 4,
                height: 4,
                shape: ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: false,
                components: vk::ComponentMapping::default(),
            };
            runner.create_image(&spec).unwrap()
        };
        let (a, b, c) = (image(), image(), image());
        let dim = IMAGE_DIMS[0];
        let first = shared.acquire(&runner, a.view, dim).unwrap();
        let second = shared.acquire(&runner, b.view, dim).unwrap();
        // The rest are taken, by views that never go.
        {
            let mut s = shared.lock();
            let class = &mut s.classes[class_of(dim)];
            class.free.clear();
            class.next = SHARED_IMAGES;
            let taken = Slot {
                view: 1,
                refs: 1,
                mark: 0,
            };
            class.slots.resize(SHARED_IMAGES as usize, taken);
        }
        assert_eq!(shared.acquire(&runner, c.view, dim), None);
        shared.release(&runner, dim, first);
        // Named again: kept, though it was let go before.
        assert_eq!(shared.acquire(&runner, a.view, dim), Some(first));
        shared.release(&runner, dim, second);
        // The submission being recorded may still read it.
        assert_eq!(shared.acquire(&runner, c.view, dim), None);
        runner
            .next_submission_id
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        assert_eq!(shared.acquire(&runner, c.view, dim), Some(second));
        // The view it had before is no longer there.
        assert_eq!(shared.acquire(&runner, b.view, dim), None);
        for i in [a, b, c] {
            runner.destroy_image(i);
        }
    }

    #[test]
    fn a_cube_array_address_reads_its_own_cube() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        use strata_shader::ssa::{SampleExt, SsaBlock, SsaModule, SsaOp, Stage, Terminator, Ty};
        let cubes = runner
            .create_image(&ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: 1,
                height: 1,
                shape: ImageShape::Cube { cubes: 2 },
                mips: 1,
                storage: false,
                components: vk::ComponentMapping::default(),
            })
            .unwrap();
        // Each face holds its layer.
        let texels: Vec<u8> = (0..12u8).flat_map(|layer| [layer, 0, 0, 0]).collect();
        runner.upload_image_levels(&cubes, &texels, 1).unwrap();

        let mut m = SsaModule::new([1, 1, 1]);
        m.stage = Stage::Compute;
        m.texture_slots = 1;
        m.blocks.push(SsaBlock {
            id: 0,
            insts: Vec::new(),
            term: Terminator::Return,
        });
        let lo = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
        let hi = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(1));
        let addr = m.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi });
        // The face's middle; face 2 of cube 1.
        let middle = m.emit(0, Ty::F32, SsaOp::ConstF32(1.5f32.to_bits()));
        let w = m.emit(0, Ty::F32, SsaOp::ConstF32(10f32.to_bits()));
        let texel = m.emit(
            0,
            Ty::U32x4,
            SsaOp::ImageSample {
                slot_index: None,
                slot: 0,
                dim: ImageDim::Cube,
                u: middle,
                v: middle,
                w,
                lod: None,
                bias: None,
                implicit: false,
                ext: SampleExt::default(),
            },
        );
        let red = m.emit(0, Ty::U32, SsaOp::ExtractLane(texel, 0));
        m.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 0,
                values: vec![red],
            },
        );
        let words = strata_shader::spirv::emit_spirv(&m);
        let out = runner.alloc_bda_buffer(16).unwrap();
        let mut images = crate::images::ImageBindings::default();
        images.set_texture_dim(0, cubes.view, None, ImageDim::Cube);
        runner
            .dispatch_spirv_bound(&words, &out.bda.to_le_bytes(), [1, 1, 1], None, &images)
            .unwrap();
        // SAFETY: 16 bytes, written by a dispatch that was waited on.
        let got = f32::from_bits(unsafe { out.as_slice::<u32>(4)[0] });
        assert_eq!((got * 255.0).round() as u32, 8);
        runner.free_bda_buffer(out);
        runner.destroy_image(cubes);
    }
}
