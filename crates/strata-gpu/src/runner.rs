//! Live No-API Vulkan 1.3+ BDA Compute Runner (`ash`).
//!
//! Creates a minimal Vulkan 1.3 compute device with `bufferDeviceAddress` enabled,
//! allocates host-visible BDA buffers, pushes 64-bit GPU pointers via Push Constants,
//! dispatches arbitrary SPIR-V 1.6 compute shaders (both direct-emitted RDNA2->SPIR-V
//! and build-time Slang shaders), and reads back results on real GPU hardware.

#[allow(unused_imports)]
use crate::memcount::Counted as _;
use std::ffi::CString;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use strata_shader::fast_hash::HashMap;

use ash::vk;

use crate::batch::{Touch, Transfer};
use crate::context::GpuError;

/// Image descriptor sets the pool holds at once: every draw or dispatch
/// still pending in a batch keeps one. The pool comes from a small driver
/// heap: at twice the size an RX 580 made fewer devices side by side.
const IMAGE_SETS: u32 = 4096;

/// Debounces background driver-cache saves to at most once every 20 seconds so
/// bursts of cold compute compiles don't serialize `driver.bin` on every build.
fn should_save_bg_driver_cache() -> bool {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now_ms = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let prev = LAST_MS.load(std::sync::atomic::Ordering::Relaxed);
    if prev != 0 && now_ms.saturating_sub(prev) < 20_000 {
        return false;
    }
    LAST_MS
        .compare_exchange(
            prev,
            now_ms.max(1),
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Relaxed,
        )
        .is_ok()
}

thread_local! {
    static QUEUE_LOCK_OWNER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) struct QueueLockGuard<'a> {
    _guard: std::sync::MutexGuard<'a, ()>,
    prev_owner: usize,
}

impl Drop for QueueLockGuard<'_> {
    fn drop(&mut self) {
        QUEUE_LOCK_OWNER.with(|owner| owner.set(self.prev_owner));
    }
}

pub struct BdaBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub bda: u64,
    pub size: u64,
    pub(crate) ptr: *mut u8,
    /// True if backed by an imported CPU host pointer (`VK_EXT_external_memory_host`)
    /// rather than `vkMapMemory` (must NOT call `vkUnmapMemory` on drop).
    pub(crate) imported_host: bool,
}

impl BdaBuffer {
    /// A sparse buffer: its memory belongs to others.
    pub(crate) fn unbacked(buffer: vk::Buffer, bda: u64, size: u64) -> Self {
        Self {
            buffer,
            memory: vk::DeviceMemory::null(),
            bda,
            size,
            ptr: std::ptr::null_mut(),
            imported_host: true,
        }
    }

    #[inline]
    pub(crate) fn is_host_staging(&self) -> bool {
        !self.ptr.is_null() && !self.imported_host
    }

    pub unsafe fn as_slice<T: Copy>(&self, count: usize) -> &[T] {
        debug_assert!(count * std::mem::size_of::<T>() <= self.size as usize);
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, count) }
    }

    pub unsafe fn as_mut_slice<T: Copy>(&mut self, count: usize) -> &mut [T] {
        debug_assert!(count * std::mem::size_of::<T>() <= self.size as usize);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, count) }
    }
}

/// Stages that see the 128 bytes of push constants (user SGPRs).
pub use crate::layout::PUSH_STAGES;

/// CPU-isolation diagnostic switch (`STRATA_SKIP_DRAWS=1`): when enabled,
/// draw/dispatch submissions can be short-circuited to isolate CPU/HLE
/// bottlenecks from GPU execution.
pub fn skip_draws_enabled() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| {
        matches!(
            crate::envx::var("STRATA_SKIP_DRAWS")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

/// Submission-prelude texture upload hook: drains pending ahead-of-time texture
/// upload tickets before a command-buffer submission so dependent draws see
/// resident images without mid-pass stalls.
pub fn run_submission_prelude_uploads<F>(
    queue: &crate::async_submit::TextureAheadQueue,
    max_items: usize,
    mut on_upload: F,
) -> usize
where
    F: FnMut(&crate::async_submit::TextureUploadTicket),
{
    let batch = queue.drain_ready(max_items);
    for ticket in &batch {
        on_upload(ticket);
    }
    batch.len()
}

/// Submit a zero-alloc parallel texback readback ticket through
/// [`crate::readback::ParallelTexbackPool`].
pub fn submit_parallel_texback(
    pool: &crate::readback::ParallelTexbackPool,
    ticket: crate::readback::TexbackTicket,
) {
    pool.enqueue(ticket);
}

/// Drain bounded-reaper retirements (`BoundedReaperQueue`) up to `completed_fence`.
pub fn reap_bounded_retirements<T>(
    reaper: &mut crate::async_submit::BoundedReaperQueue<T>,
    completed_fence: u64,
) -> Vec<T> {
    reaper.reap(completed_fence)
}

/// Check whether two host memory/resource read/write range sets are joinable.
pub fn are_host_parts_joinable(
    prev_reads: &[(u64, u64)],
    prev_writes: &[(u64, u64)],
    next_reads: &[(u64, u64)],
    next_writes: &[(u64, u64)],
) -> bool {
    crate::async_submit::host_parts_joinable(prev_reads, prev_writes, next_reads, next_writes)
}

/// One image-free compute dispatch of a list recorded by
/// [`ComputeRunner::dispatch_lists_parallel`].
#[derive(Clone, Copy, Debug)]
pub struct ListDispatch<'a> {
    pub spirv: &'a [u32],
    pub push: &'a [u8],
    pub groups: [u32; 3],
}

#[derive(Debug, thiserror::Error)]
pub enum ParallelDispatchError {
    /// None of the list dispatches reached the queue, so serial replay is safe.
    #[error("parallel recording failed: {0}")]
    Recording(#[from] GpuError),
    /// The driver may have executed part or all of the submitted batch.
    #[error("parallel submission failed: {0}")]
    Submission(GpuError),
}

impl From<ParallelDispatchError> for GpuError {
    fn from(error: ParallelDispatchError) -> Self {
        match error {
            ParallelDispatchError::Recording(error) | ParallelDispatchError::Submission(error) => {
                error
            }
        }
    }
}

/// Vendor-specific Vulkan driver quirk guards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriverQuirks {
    /// Intel Arc (`0x8086`): bind a minimal dummy vertex ("rest") pipeline
    /// before non-mesh commands/list close (`leave_mesh`) to prevent `DEVICE_HUNG`.
    pub intel_arc_mesh_rest: bool,
    /// AMD RDNA 4 (`0x1002`): isolate `getDimensions` descriptor handles via
    /// `OpGroupNonUniformBroadcastFirst` to avoid driver compiler AVs.
    pub amd_rdna4_get_dimensions_split: bool,
    /// AMD/RADV: emulate `D24_UNORM_S8_UINT` on `D32_SFLOAT_S8_UINT` + compute convert.
    pub emulate_d24s8: bool,
    /// AMD Windows: fall back to `VkRenderPass`+`VkFramebuffer` for single-plane depth
    /// resolves at array layer > 0.
    pub amd_depth_array_layer_fallback: bool,
    /// Intel Arc: emit virtual-wave LDS barriers in mesh shaders without subgroup size control.
    pub intel_virtual_wave_lds_barrier: bool,
}

impl DriverQuirks {
    pub fn for_vendor(vendor_id: u32) -> Self {
        Self::for_adapter(vendor_id, "", true)
    }

    /// Feature- and architecture-aware quirk detection (prefers probes over
    /// blanket vendor IDs where device name / extension info is available).
    pub fn for_adapter(vendor_id: u32, device_name: &str, has_mesh_shader: bool) -> Self {
        let lower = device_name.to_ascii_lowercase();
        let is_intel_arc = vendor_id == 0x8086 && has_mesh_shader;
        let is_amd = vendor_id == 0x1002;
        let is_amd_rdna4 = is_amd
            && (lower.is_empty()
                || lower.contains("rx 90")
                || lower.contains("rdna 4")
                || lower.contains("gfx12"));
        Self {
            intel_arc_mesh_rest: is_intel_arc,
            amd_rdna4_get_dimensions_split: is_amd_rdna4,
            emulate_d24s8: is_amd,
            amd_depth_array_layer_fallback: is_amd,
            intel_virtual_wave_lds_barrier: is_intel_arc,
        }
    }
}

/// Slice duration for bounded Vulkan fence waits (1.5 s, within the 1-2 s budget).
pub const FENCE_WAIT_SLICE_NS: u64 = 1_500_000_000;

/// Elapsed wait threshold (10 s) before dumping unfinished in-flight
/// submissions/pipelines and checking `collect_device_fault_diagnostic()`.
pub const FENCE_HANG_WARN_SECS: u64 = 10;

/// Metadata for an in-flight Vulkan submission tracked for hang diagnostics.
#[derive(Debug, Clone)]
pub struct InFlightSubmission {
    pub submission_id: u64,
    pub cmd_count: usize,
    pub started_at: std::time::Instant,
    pub pipeline_hint: Option<u64>,
}

/// Pure, deterministic driver for sliced fence waits: waits in `slice_ns`
/// increments, stops immediately if `is_device_lost()` becomes true, and
/// invokes `on_hang_warn(elapsed_ns)` once elapsed time crosses `warn_after_ns`
/// (and periodically every `warn_after_ns` thereafter). If `on_hang_warn`
/// returns `true`, aborts with `VK_ERROR_DEVICE_LOST`.
pub fn wait_fence_sliced_driver<FWait, FCheckLost, FDiag>(
    slice_ns: u64,
    warn_after_ns: u64,
    mut wait_slice: FWait,
    mut is_device_lost: FCheckLost,
    mut on_hang_warn: FDiag,
) -> Result<(), vk::Result>
where
    FWait: FnMut(u64) -> Result<(), vk::Result>,
    FCheckLost: FnMut() -> bool,
    FDiag: FnMut(u64) -> bool,
{
    let slice_ns = slice_ns.max(1);
    let warn_after_ns = warn_after_ns.max(slice_ns);
    let mut elapsed_ns: u64 = 0;
    let mut next_warn_ns: u64 = warn_after_ns;

    loop {
        match wait_slice(slice_ns) {
            Ok(()) => return Ok(()),
            Err(vk::Result::TIMEOUT) => {
                if is_device_lost() {
                    return Err(vk::Result::ERROR_DEVICE_LOST);
                }
                elapsed_ns = elapsed_ns.saturating_add(slice_ns);
                if elapsed_ns >= next_warn_ns {
                    next_warn_ns = elapsed_ns.saturating_add(warn_after_ns);
                    if on_hang_warn(elapsed_ns) {
                        return Err(vk::Result::ERROR_DEVICE_LOST);
                    }
                }
            }
            Err(err) => return Err(err),
        }
    }
}

/// A buffer kept between uses on one runner (`ComputeRunner::detile_scratch`).
pub(crate) struct KeptBuffer(pub(crate) BdaBuffer);
// SAFETY: only reached under the runner's mutex; the mapping it points at
// lives as long as the buffer.
unsafe impl Send for KeptBuffer {}
// SAFETY: as for Send; what is shared is read through volatile reads only.
unsafe impl Sync for KeptBuffer {}

pub struct ComputeRunner {
    /// Process-unique instance id so thread-local pipeline L1 caches never alias
    /// across runner lifecycles in tests.
    pub(crate) runner_id: u64,
    /// Lock-free flag indicating whether `self.barriers` has pending barriers.
    pub(crate) has_pending_barriers: AtomicBool,
    /// The GPU detile upload's staging and packed buffers, kept and grown
    /// (`upload_image_detiled_gpu`): each upload allocated and freed both,
    /// two `vkAllocateMemory` calls (milliseconds for a 4K plane) per
    /// texture, every frame of a movie.
    pub(crate) detile_scratch: Mutex<[Option<KeptBuffer>; 2]>,
    /// The widening copies' two buffers ([`Self::copy_stencil_to_r32`]).
    pub(crate) widen_scratch: Mutex<[Option<KeptBuffer>; 2]>,
    /// Reusable VRAM scratch buffers for `display::upscale_image` (src, mid, dst).
    pub(crate) upscale_scratch: Mutex<[Option<KeptBuffer>; 3]>,
    /// Queried `VK_EXT_descriptor_buffer` limits when the physical device advertises it.
    pub descriptor_buffer_caps: Option<crate::desc_buffer::DescriptorBufferCaps>,
    /// Policy for `STRATA_DESCRIPTOR_BUFFER` (`auto` | `1` | `0`).
    pub descriptor_buffer_policy: crate::desc_buffer::DescriptorBufferPolicy,
    /// Policy for `STRATA_SHADER_OBJECT` (`auto` | `1` | `0`).
    pub shader_object_policy: crate::shader_object::ShaderObjectPolicy,
    /// `VK_KHR_push_descriptor` dispatcher when enabled on this device.
    pub(crate) push_desc: Option<crate::desc_buffer::PushDescriptorDispatch>,
    /// Per-frame ring allocator for `VK_EXT_descriptor_buffer` slices when active.
    pub(crate) desc_ring: Option<Mutex<crate::desc_buffer::DescriptorRingAllocator>>,
    /// The arenas image uploads are cut from (`crate::upload_arena`).
    pub(crate) upload_arenas: Mutex<crate::upload_arena::Arenas<KeptBuffer>>,
    pub(crate) copy_tables: Mutex<crate::copy_tables::CopyTables>,
    /// Idle host buffers, each with when it became idle, longest first.
    pub(crate) staging_pool: Mutex<Vec<(KeptBuffer, std::time::Instant)>>,
    /// Idle buffers in CPU-cached memory, for read-backs
    /// ([`Self::alloc_readback_buffer`]).
    cached_reads: Mutex<Vec<KeptBuffer>>,
    /// Same-description idle [`GpuImage`]s recycled before calling `vkCreateImage`.
    pub(crate) image_spares: Mutex<crate::images::ImageSpares>,
    pub(crate) _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) pdev: vk::PhysicalDevice,
    memory_budget: bool,
    pub(crate) device: ash::Device,
    ext_host_mem: Option<ash::ext::external_memory_host::Device>,
    pub min_host_pointer_alignment: u64,
    pub(crate) queue: vk::Queue,
    pub(crate) queue_lock: Mutex<()>,
    device_lost: AtomicBool,
    pub(crate) in_flight_submissions: Mutex<std::collections::VecDeque<InFlightSubmission>>,
    pub(crate) next_submission_id: std::sync::atomic::AtomicU64,
    gpu_markers: crate::tdr::GpuMarkerEmitter,
    /// Reads `gpu_markers`' buffer: stopped before that is destroyed.
    stall_watch: crate::gpu_stall::StallWatch,
    aftermath: Mutex<crate::tdr::AftermathBridge>,
    pub(crate) cmd_pool: vk::CommandPool,
    pub(crate) cmd_pool_lock: crate::pool_lock::PoolLock,
    /// [`Self::select_ahead`].
    pub(crate) select_step: std::sync::atomic::AtomicBool,
    pub(crate) idle_fences: Mutex<Vec<vk::Fence>>,
    pub(crate) async_batches: Mutex<std::collections::VecDeque<crate::batch::AsyncBatch>>,
    pub(crate) async_in_flight_count: std::sync::atomic::AtomicUsize,
    /// Optional Vulkan 1.2 timeline semaphore for O(1) batch reaping and waiting.
    pub(crate) batch_timeline: Option<(vk::Semaphore, AtomicU64)>,
    /// Monotonic timestamp (ns) of the last unsuccessful non-blocking fence reap poll.
    pub(crate) reap_poll_ns: AtomicU64,
    /// Number of threads with an open thread-local `BATCH` slot.
    pub(crate) open_batches: std::sync::atomic::AtomicUsize,
    /// Freed objects until nothing can use them.
    pub(crate) yard: Mutex<crate::bury::Yard>,
    /// Batches taken from their thread and not running yet.
    pub(crate) sending: std::sync::atomic::AtomicU32,
    pub(crate) card_back: crate::card_back::CardBack,
    /// Command buffers of completed batches, freed under `cmd_pool_lock`.
    pub(crate) retired_cmds: Mutex<Vec<vk::CommandBuffer>>,
    idle_recording: Mutex<Vec<(vk::CommandPool, vk::CommandBuffer)>>,
    /// Push constants + set 0 (images); shared by every translated pipeline.
    pub(crate) pipe_layout: vk::PipelineLayout,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    desc_pool: Mutex<vk::DescriptorPool>,
    /// Written set-0 sets kept across draws, by contents.
    set_cache: Mutex<crate::desc_cache::SetCache>,
    /// 1x1 image and sampler bound to every slot a dispatch leaves empty.
    pub(crate) default_image: Option<crate::images::GpuImage>,
    /// 1-texel 3D and 1-cube (storage-capable) defaults for empty slots of
    /// the 3D, cube and array classes.
    pub(crate) default_3d: Option<crate::images::GpuImage>,
    pub(crate) default_cube: Option<crate::images::GpuImage>,
    default_cube_view: vk::ImageView,
    pub(crate) empty_image_set: vk::DescriptorSet,
    default_sampler: vk::Sampler,
    pub(crate) sampler_mirror_clamp_to_edge: bool,
    pub(crate) sampler_anisotropy_limit: f32,
    pub(crate) sampler_lod_bias_limit: f32,
    /// `depthClamp` is enabled (D3D12 `DepthClipEnable = FALSE`).
    pub(crate) depth_clamp: bool,
    /// `depthBounds` is enabled (D3D12 `OMSetDepthBounds`).
    pub(crate) depth_bounds: bool,
    pub(crate) multi_viewport: bool,
    timestamp_calibration: Mutex<Option<(u64, std::time::Instant)>>,
    /// `tessellationShader` is enabled (Hull / Domain shaders).
    pub tessellation_shader: bool,
    /// `geometryShader` is enabled (Geometry shaders).
    pub geometry_shader: bool,
    /// `pipelineStatisticsQuery` is enabled (`VkQueryPool` pipeline stats).
    pub pipeline_statistics_query: bool,
    /// `VK_EXT_mesh_shader` device loader + feature flags.
    pub(crate) ext_mesh_shader: Option<ash::ext::mesh_shader::Device>,
    pub mesh_shader: bool,
    pub mesh_output_limits: Option<[u32; 2]>,
    /// Per-axis and total workgroup limits for mesh-only and task-led draws.
    pub mesh_group_limits: [([u32; 3], u32); 2],
    pub task_shader: bool,
    /// `VK_KHR_fragment_shading_rate` device loader + feature flag.
    pub(crate) khr_fragment_shading_rate: Option<ash::khr::fragment_shading_rate::Device>,
    /// `VK_EXT_conditional_rendering` device loader + feature flag.
    pub(crate) ext_conditional_rendering: Option<ash::ext::conditional_rendering::Device>,
    pub conditional_rendering: bool,
    pub fragment_shading_rate: bool,
    /// `VK_EXT_transform_feedback` device loader + feature flag.
    #[allow(dead_code)]
    pub(crate) ext_transform_feedback: Option<ash::ext::transform_feedback::Device>,
    pub transform_feedback: bool,
    /// `VK_KHR_ray_tracing_pipeline` device loader + feature flag.
    #[allow(dead_code)]
    pub(crate) khr_ray_tracing_pipeline: Option<ash::khr::ray_tracing_pipeline::Device>,
    pub ray_tracing_pipeline: bool,
    pub(crate) acceleration_structure: Option<ash::khr::acceleration_structure::Device>,
    pub(crate) acceleration_scratch_alignment: u64,
    pub ray_query: bool,
    pub sparse_aliased_images: bool,
    /// Sparse buffers that read zero and drop stores where nothing is bound
    /// ([`crate::span`]).
    pub(crate) sparse_buffers: bool,
    /// Surfaces and swapchains are available (presenting to a window).
    pub wsi: bool,
    /// HDR swapchain colour spaces (`VK_EXT_swapchain_colorspace`).
    pub hdr_colorspaces: bool,
    pub(crate) hdr_metadata: Option<ash::ext::hdr_metadata::Device>,
    pub(crate) queue_family: u32,
    /// `VK_KHR_shader_quad_control` is enabled: pixel shaders may require full quads.
    pub quad_control: bool,
    /// Optional device extensions enabled when the device has them.
    pub optional: OptionalFeatures,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub quirks: DriverQuirks,
    pub driver_version: u32,
    pub image_slots: u32,
    pub shader_float64: bool,
    pub buffer_int64_atomics: bool,
    pub draw_indirect_count: bool,
    float_controls_32: [bool; 4],
    pub(crate) timestamp_period: f32,
    pub(crate) timestamp_bits: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub native_wave64: bool,
    pub native_wave64_stages: vk::ShaderStageFlags,
    pub subgroup_size_control: bool,
    /// Per-axis `maxComputeWorkGroupCount` of the selected adapter.
    pub max_workgroup_count: [u32; 3],
    /// Maximum 2D, 3D, cube dimensions and array layers.
    pub(crate) image_limits: [u32; 4],
    pub(crate) framebuffer_limits: [u32; 2],
    pipeline_cache: vk::PipelineCache,
    /// Shared by pipeline creation and cache reads (the driver synchronizes
    /// those itself), exclusive for `vkMergePipelineCaches`, the one cache
    /// call Vulkan requires the caller to synchronize. A shared lock lets
    /// pipelines compile side by side: one slow compile (a pre-warm of a
    /// title's largest shader) held every draw's new pipeline before.
    pub(crate) pipeline_cache_lock: std::sync::RwLock<()>,
    pub(crate) pipeline_usage: Mutex<crate::pipeline_usage::Usage>,
    /// `(FNV-1a of the SPIR-V, required subgroup size or 0)` -> pipeline.
    pipelines: Mutex<HashMap<(u64, u32), (vk::ShaderModule, vk::Pipeline)>>,
    pub(crate) gfx_pipelines:
        Mutex<HashMap<crate::graphics::GfxKey, (Vec<vk::ShaderModule>, vk::Pipeline)>>,
    /// Per-key singleflight deduplicator for concurrent graphics PSO compiles.
    pub(crate) gfx_singleflight: crate::graphics::PipelineSingleflight<crate::graphics::GfxKey>,
    /// Graphics pipelines being built in the background (draws skip them).
    pub(crate) gfx_async: crate::graphics::AsyncBuilds<crate::graphics::GfxKey>,
    /// What each pair of shaders was made for ahead of its draws.
    pub(crate) gfx_ahead: Mutex<HashMap<(u64, u64), String>>,
    /// Draws of each pixel shader that can be built without its requests for
    /// descriptors, by hash (`None`: it cannot).
    pub(crate) asking_shaders: Mutex<HashMap<u64, Option<u32>>>,
    /// Compute pipelines being built in the background (dispatches skip them).
    pub(crate) cs_async: crate::graphics::AsyncBuilds<(u64, u32)>,
    pub(crate) title_build_wait: crate::pso_async::SharedPipelineWaitBudget,
    /// Non-blocking missing-pipeline frame wait cap (80 ms warmup -> 8 ms steady).
    pub(crate) pipeline_wait_budget: Mutex<crate::graphics::PipelineWaitBudget>,
    /// Intel Arc (`0x8086`) dummy vertex "rest" pipeline bound after mesh draws.
    pub(crate) mesh_rest_pipeline: Mutex<Option<(vk::ShaderModule, vk::Pipeline)>>,
    /// Hysteresis VRAM/shared/commit pressure tracker (`VK_EXT_memory_budget`).
    pub(crate) pressure_guard: Mutex<crate::residency::PressureGuard>,
    /// OOM circuit breakers, one for each memory heap: a full heap says
    /// nothing of the others. With one for all, refused imports of title
    /// memory (system heap) stopped allocations of depth targets in video
    /// memory with 2 GiB of it free: 16,000 draws of run G282 were lost.
    pub(crate) oom_breakers: [Mutex<crate::residency::OomCircuitBreaker>; vk::MAX_MEMORY_HEAPS],
    /// BMA traversal-shortcut table (created on first instrumented pipeline).
    pub(crate) bma: Mutex<Option<crate::bma::BmaTable>>,
    /// The shared image table (`crate::shared_images`), where the device can
    /// index one.
    pub(crate) shared: Option<crate::shared_images::SharedImages>,
    /// What sets without a looked-up table point at, made on first use
    /// and kept for the device's life: shaders hold its address.
    pub(crate) empty_lookup: std::sync::OnceLock<crate::shared_images::EmptyLookup>,
    empty_lookup_init: Mutex<()>,
    /// Dedicated transfer queue for asynchronous uploads, if the device has one.
    pub(crate) transfer: Option<crate::images::TransferQueue>,
    /// Dedicated async compute queue (`COMPUTE && !GRAPHICS`), if the device has one.
    pub(crate) async_compute_queue: Option<(u32, vk::Queue)>,
    /// Async compute cross-queue hazard tracker and retirement scheduler.
    pub(crate) async_compute: Mutex<crate::queues::AsyncComputeScheduler>,
    /// Deferred Synchronization2 barrier coalescer flushed before draws/dispatches.
    pub(crate) barriers: Mutex<crate::barriers::BarrierCoalescer>,
    /// Multi-queue timeline scheduler across Graphics, AsyncCompute, and TransferCopy.
    pub(crate) scheduler: Mutex<crate::queues::TimelineScheduler>,
    pub(crate) upload_retirement: Mutex<crate::queues::UploadRetirement>,
    /// Transient upload/detile ring trimmer.
    pub(crate) ring_trimmer: Mutex<crate::memory_stack::TransientRingTrimmer>,
    /// Periodic 30s command-pool trim tracker.
    pub(crate) cmd_pool_trim: Mutex<crate::memory_stack::CommandPoolTrimTracker>,
    /// Background object retirement thread (`bury`).
    pub(crate) retire_queue: crate::queues::RetireQueue,
    /// Configurable CPU-ahead-of-GPU frame pacer (`STRATA_FRAMES_AHEAD`).
    pub(crate) frames_ahead: crate::queues::FramesAheadPacer,
    /// Live Tier-3 sparse aliased images keyed by console VA.
    pub(crate) sparse_images: Mutex<HashMap<u64, crate::sparse_alias::LiveSparseImage>>,
    pub(crate) sparse_heap_tiles:
        Mutex<HashMap<(u64, u32), std::sync::Arc<crate::sparse_alias::SparseTile>>>,
    /// Small optimal-tiled `VkImage` suballocator (`<= 8 MiB`).
    pub(crate) image_heap: Mutex<crate::image_heap::ImageHeap>,
    /// Zero-alloc cross-process shared-memory stats ring.
    pub(crate) shm_stats: Mutex<Box<crate::shm_stats::ShmStatsRing>>,
    /// Placed-copy render-target and buffer forwarding table (`port_rt`).
    pub(crate) placed_copies: Mutex<crate::port_rt::PlacedCopyForwarder>,
    /// Draw-order pipeline forecaster (`exec_opt`).
    pub(crate) draw_order_forecaster: Mutex<crate::exec_opt::DrawOrderForecaster>,
    /// Non-RT pass skip list checked before pipeline compilation (`exec_opt`).
    pub(crate) non_rt_skip_list: crate::exec_opt::NonRtPassSkipList,
    /// Queue signal wait-vs-landing latency profiler (`exec_opt`).
    pub(crate) queue_signal_profiler: crate::exec_opt::QueueSignalProfiler,
    /// Copy-back synchronization mode (disables UNIFIED under hardware RT).
    pub copy_back_mode: crate::exec_opt::CopyBackMode,
    /// Smart BC texture mip capping & VRAM pressure step-down config (`render_fixes`).
    pub bc_mip_cap: crate::render_fixes::BcMipCapConfig,
    /// Ambient probe sanitization config (`render_fixes`).
    pub ambient_probe_cfg: crate::render_fixes::AmbientProbeConfig,
    /// Reusable texture readback staging buffer pool (`render_fixes`).
    pub(crate) readback_pool: Mutex<crate::render_fixes::ReadbackBufferPool>,
    /// On-demand file-triggered frame target dump controller (`render_fixes`).
    pub(crate) frame_dump_trigger: Mutex<crate::render_fixes::FrameTargetDumpTrigger>,
    /// Live unified GPU submission runtime coordinator (Item 1.1).
    pub(crate) submission_runtime: Mutex<GpuSubmissionRuntime>,
    /// Per-frame cached `VK_EXT_memory_budget` snapshot honoring `STRATA_CARD_BUDGET`.
    pub(crate) cached_budget: Mutex<crate::residency::CachedBudgetSnapshot>,
    /// Session-long working-set trimmer for read-only mapped Vulkan driver shader caches.
    pub(crate) driver_cache_trimmer: std::sync::Arc<Mutex<crate::mem_defense::DriverCacheTrimmer>>,
    driver_cache_trimmed_at: Mutex<Option<std::time::Instant>>,
    /// Process memory census for periodic 60s attribution.
    pub(crate) procmem: Mutex<crate::procmem::ProcMemCensus>,
    /// Once-a-minute `ProcMemCensus` + Tier 0–3 UMA delta attribution emitter.
    pub(crate) mem_attribution: Mutex<crate::procmem::PeriodicMemAttribution>,
    /// Pressure-aware idle CPU snapshot return pool (`trim_policy::SnapshotReturnPool`).
    pub(crate) snapshot_return_pool: Mutex<crate::trim_policy::SnapshotReturnPool>,
    /// Monotonic frame/present counter for cached budget refresh & periodic maintenance.
    pub(crate) frame_counter: AtomicU64,
    /// Most recently bound Vulkan pipeline handle (raw `u64`) for 10s hang dumps.
    pub(crate) last_bound_pipeline: AtomicU64,
    /// Most recently bound shader hash for slow-wait diagnostics.
    pub last_bound_shader_hash: AtomicU64,
    /// Optimal-tiling attachment+sampled capability probes.
    pub e5b9g9r9_color_attachment: bool,
    pub d16_s8_depth_attachment: bool,
    /// Fast-path flag avoiding `submission_runtime` lock on completion when no misses exist.
    has_lost_work_misses: AtomicBool,
}

/// FNV-1a over SPIR-V words: the pipeline table's key.
/// `VK_EXT_memory_priority` of Tier 2 mirrors (default allocations are 0.5).
pub const VRAM_MIRROR_PRIORITY: f32 = 0.75;

pub fn spirv_hash(words: &[u32]) -> u64 {
    words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        })
}

/// In the place of a required subgroup size (no device has one of 1): the
/// pipeline that runs two of the module's groups side by side.
const PAIRED_GROUPS: u32 = 1;

/// Whether one more paired pipeline may be built beside those `building`
/// (their subgroup size keys).
fn paired_may_start(mut building: impl Iterator<Item = u32>) -> bool {
    let mut paired = 0;
    building.all(|size| {
        paired += 1;
        size == PAIRED_GROUPS && paired < 2
    })
}

/// The axis a module's groups can be paired along, by its specialization id.
pub fn pair_groups_axis(words: &[u32]) -> Option<usize> {
    let mut rest = words.get(5..)?;
    while let Some(&first) = rest.first() {
        let (len, op) = ((first >> 16) as usize, first & 0xffff);
        match op {
            // OpDecorate <id> SpecId <n>
            71 if len == 4 && rest.get(2) == Some(&1) => {
                let ids = strata_shader::spirv::SPEC_ID_PAIR_GROUPS;
                if let Some(axis) = ids.iter().position(|id| rest.get(3) == Some(id)) {
                    return Some(axis);
                }
            }
            // Decorations come before the first type.
            19..=39 => return None,
            _ => {}
        }
        rest = rest.get(len.max(1)..)?;
    }
    None
}

/// Objects created during device bring-up, torn down in reverse on failure.
enum OwnedInit {
    CommandPool(vk::CommandPool),
    SetLayout(vk::DescriptorSetLayout),
    Shared(crate::shared_images::SharedImages),
    PipelineLayout(vk::PipelineLayout),
    DescriptorPool(vk::DescriptorPool),
}

fn destroy_owned_init(device: &ash::Device, owned: &mut Vec<OwnedInit>) {
    while let Some(item) = owned.pop() {
        unsafe {
            match item {
                OwnedInit::CommandPool(h) => device.destroy_command_pool(h, None),
                OwnedInit::SetLayout(h) => device.destroy_descriptor_set_layout(h, None),
                OwnedInit::Shared(s) => s.destroy(device),
                OwnedInit::PipelineLayout(h) => device.destroy_pipeline_layout(h, None),
                OwnedInit::DescriptorPool(h) => device.destroy_descriptor_pool(h, None),
            }
        }
    }
}

/// Pure tier selection with demotion logging (no GPU needed; tests feed synthetic tables).
/// Returns `NoDevice` when no acceptable type exists, never panics.
pub(crate) fn pick_tier_memory_type(
    topo: &crate::memory::HeapTopology,
    tier: crate::memory::MemoryTier,
    type_bits: u32,
    site: &'static str,
) -> Result<u32, GpuError> {
    match topo.select(tier, type_bits) {
        Some(c) => {
            if c.demoted {
                static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if !seen.contains(&site) {
                    seen.push(site);
                    eprintln!(
                        "[strata-gpu] {site}: {tier:?} demoted to memory type {} (heap {})",
                        c.type_index, c.heap_index
                    );
                }
            }
            Ok(c.type_index)
        }
        None => {
            eprintln!("[strata-gpu] {site}: no memory type for {tier:?} (bits {type_bits:#x})");
            Err(GpuError::NoDevice)
        }
    }
}

thread_local! {
    /// Set while [`ComputeRunner::draw_pass_made`] asks: start the build, do not wait.
    static ONLY_IF_MADE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl ComputeRunner {
    pub fn new() -> Result<Self, GpuError> {
        Self::new_on(None)
    }

    pub fn new_on(selector: Option<&str>) -> Result<Self, GpuError> {
        let _one = DeviceChange::begin();
        // Preflight Windows TDR registry settings (warns on TdrLevel 0 / 1).
        let _ = crate::tdr::run_tdr_preflight_check();
        // One-shot sentinel: auto-arm hardware fault markers for this single run
        // if the previous run hit VK_ERROR_DEVICE_LOST without markers, or if
        // explicitly forced via STRATA_FAULT_MARKERS=1.
        let fault_markers_armed = crate::tdr::FaultMarkerSentinel::default_location()
            .consume_on_boot()
            || crate::tdr::fault_markers_forced_by_env();
        if fault_markers_armed {
            eprintln!(
                "[strata] hardware fault markers armed for this run (one-shot sentinel or env override)"
            );
        }
        // Per-device rejection reasons, reported if every adapter fails.
        let mut rejected_devices: Vec<String> = Vec::new();
        let (entry, instance, candidates, wsi_inst, hdr_colorspaces, surface_maintenance1_inst) = unsafe {
            let entry = ash::Entry::load()?;
            let app_name = CString::new("StrataRunner").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .api_version(vk::API_VERSION_1_3);
            // Window-system integration when the loader offers it (presenting
            // is optional: compute-only use works without).
            let avail_inst = entry.enumerate_instance_extension_properties(None)?;
            let has_inst = |n: &std::ffi::CStr| {
                avail_inst
                    .iter()
                    .any(|e| std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) == n)
            };
            let mut inst_exts: Vec<*const i8> = Vec::new();
            #[cfg(windows)]
            let wsi_inst =
                has_inst(ash::khr::surface::NAME) && has_inst(ash::khr::win32_surface::NAME);
            #[cfg(target_os = "linux")]
            let wsi_inst =
                has_inst(ash::khr::surface::NAME) && has_inst(ash::khr::xlib_surface::NAME);
            #[cfg(not(any(windows, target_os = "linux")))]
            let wsi_inst = false;
            if wsi_inst {
                inst_exts.push(ash::khr::surface::NAME.as_ptr());
                #[cfg(windows)]
                inst_exts.push(ash::khr::win32_surface::NAME.as_ptr());
                #[cfg(target_os = "linux")]
                inst_exts.push(ash::khr::xlib_surface::NAME.as_ptr());
            }
            let hdr_colorspaces = wsi_inst && has_inst(ash::ext::swapchain_colorspace::NAME);
            if hdr_colorspaces {
                inst_exts.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
            }
            // Swapchain maintenance needs these on the instance.
            let surface_maintenance1_inst = wsi_inst
                && has_inst(ash::khr::get_surface_capabilities2::NAME)
                && has_inst(ash::ext::surface_maintenance1::NAME);
            if surface_maintenance1_inst {
                inst_exts.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
                inst_exts.push(ash::ext::surface_maintenance1::NAME.as_ptr());
            }
            // Retry without optional extensions (HDR colour spaces, surface
            // maintenance), then without WSI at all, before giving up.
            let wsi_only: Vec<*const i8> = if wsi_inst {
                inst_exts.iter().copied().take(2).collect()
            } else {
                Vec::new()
            };
            let mut tiers = vec![inst_exts.clone()];
            if wsi_only.len() != inst_exts.len() {
                tiers.push(wsi_only.clone());
            }
            if !wsi_only.is_empty() {
                tiers.push(Vec::new());
            }
            let (instance, tier) =
                crate::context::create_instance_with_fallback(&entry, &app_info, &tiers)?;
            let instance = crate::record_thread::hooked(instance);
            let used = tiers[tier].len();
            let wsi_inst = wsi_inst && used >= wsi_only.len() && used > 0;
            let hdr_colorspaces = hdr_colorspaces && used == inst_exts.len();
            let surface_maintenance1_inst = surface_maintenance1_inst && used == inst_exts.len();

            let candidates = match crate::context::physical_device_candidates(
                &instance,
                selector,
                &mut rejected_devices,
            ) {
                Ok(candidates) => candidates,
                Err(error) => {
                    instance.destroy_instance(None);
                    return Err(error);
                }
            };
            (
                entry,
                instance,
                candidates,
                wsi_inst,
                hdr_colorspaces,
                surface_maintenance1_inst,
            )
        };
        if crate::envx::var("STRATA_LOG_GPUS").map_or(true, |v| v != "0") {
            for (idx, &pdev) in candidates.iter().enumerate() {
                unsafe {
                    let props = instance.get_physical_device_properties(pdev);
                    let name =
                        std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                    let mem = instance.get_physical_device_memory_properties(pdev);
                    let vram_mib: u64 = mem.memory_heaps[..mem.memory_heap_count as usize]
                        .iter()
                        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                        .map(|h| h.size / (1024 * 1024))
                        .sum();
                    eprintln!(
                        "[strata-gpu] GPU[{idx}]: {name} ({:?}, {vram_mib} MiB VRAM)",
                        props.device_type
                    );
                }
            }
        }
        let mut last_error = GpuError::NoDevice;
        for pdev in candidates {
            unsafe {
                let props = instance.get_physical_device_properties(pdev);
                let mut floats = vk::PhysicalDeviceFloatControlsProperties::default();
                let mut extended_props =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut floats);
                instance.get_physical_device_properties2(pdev, &mut extended_props);
                let device_name = std::ffi::CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();

                let qprops = instance.get_physical_device_queue_family_properties(pdev);
                let Some(qfamily) = qprops
                    .iter()
                    .position(|q| {
                        q.queue_flags.contains(
                            vk::QueueFlags::GRAPHICS
                                | vk::QueueFlags::COMPUTE
                                | vk::QueueFlags::SPARSE_BINDING,
                        )
                    })
                    .or_else(|| {
                        qprops.iter().position(|q| {
                            q.queue_flags
                                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                        })
                    })
                    .or_else(|| {
                        qprops.iter().position(|q| {
                            q.queue_flags
                                .contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::SPARSE_BINDING)
                        })
                    })
                    .or_else(|| {
                        qprops
                            .iter()
                            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    })
                else {
                    rejected_devices
                        .push(format!("{device_name}: no graphics/compute queue family"));
                    continue;
                };
                let qfamily = qfamily as u32;

                let prio = [1.0f32];
                // A dedicated transfer family (copy engine) for asynchronous
                // texture uploads, when its copy granularity is one texel.
                // `STRATA_ASYNC_TEXTURE_UPLOAD=0` keeps everything on one queue.
                let async_off =
                    crate::envx::var("STRATA_ASYNC_TEXTURE_UPLOAD").is_ok_and(|v| v.trim() == "0");
                let tfamily = (!async_off)
                    .then(|| {
                        qprops.iter().position(|q| {
                            q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                                && !q
                                    .queue_flags
                                    .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                                && q.min_image_transfer_granularity.width == 1
                                && q.min_image_transfer_granularity.height == 1
                                && q.min_image_transfer_granularity.depth == 1
                        })
                    })
                    .flatten()
                    .map(|f| f as u32)
                    .filter(|&f| f != qfamily);
                let cfamily = qprops
                    .iter()
                    .position(|q| {
                        q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    })
                    .map(|f| f as u32)
                    .filter(|&f| f != qfamily && Some(f) != tfamily);
                let mut q_ci = vec![
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(qfamily)
                        .queue_priorities(&prio),
                ];
                if let Some(tf) = tfamily {
                    q_ci.push(
                        vk::DeviceQueueCreateInfo::default()
                            .queue_family_index(tf)
                            .queue_priorities(&prio),
                    );
                }
                if let Some(cf) = cfamily {
                    q_ci.push(
                        vk::DeviceQueueCreateInfo::default()
                            .queue_family_index(cf)
                            .queue_priorities(&prio),
                    );
                }

                let exts = match instance.enumerate_device_extension_properties(pdev) {
                    Ok(extensions) => extensions,
                    Err(error) => {
                        rejected_devices.push(format!(
                            "{device_name}: extension enumeration failed ({error})"
                        ));
                        last_error = error.into();
                        continue;
                    }
                };
                let has_ext = |name: &std::ffi::CStr| {
                    exts.iter()
                        .any(|e| std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) == name)
                };
                let has_ext_host = has_ext(ash::ext::external_memory_host::NAME);
                let memory_budget = has_ext(ash::ext::memory_budget::NAME);
                let has_mesh_ext = has_ext(ash::ext::mesh_shader::NAME);
                let has_vrs_ext = has_ext(ash::khr::fragment_shading_rate::NAME);
                let has_cr_ext = has_ext(ash::ext::conditional_rendering::NAME);
                let has_xfb_ext = has_ext(ash::ext::transform_feedback::NAME);
                let has_as_ext = has_ext(ash::khr::acceleration_structure::NAME)
                    && has_ext(ash::khr::deferred_host_operations::NAME);
                let has_rt_ext = has_as_ext && has_ext(ash::khr::ray_tracing_pipeline::NAME);
                let has_ray_query_ext = has_as_ext && has_ext(ash::khr::ray_query::NAME);

                let mut host_mem_props =
                    vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
                let mut subgroup_size_props =
                    vk::PhysicalDeviceSubgroupSizeControlProperties::default();
                let mut props12 = vk::PhysicalDeviceVulkan12Properties::default();
                let mut props2 = vk::PhysicalDeviceProperties2::default()
                    .push_next(&mut props12)
                    .push_next(&mut subgroup_props)
                    .push_next(&mut subgroup_size_props);
                let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
                if has_as_ext {
                    props2 = props2.push_next(&mut as_props);
                }
                if has_ext_host {
                    props2 = props2.push_next(&mut host_mem_props);
                }
                instance.get_physical_device_properties2(pdev, &mut props2);
                let min_host_pointer_alignment = host_mem_props.min_imported_host_pointer_alignment;

                let mut avail_f12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut avail_f13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut avail_quad = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
                let mut avail_bary =
                    vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
                let has_bary_ext = has_ext(ash::khr::fragment_shader_barycentric::NAME);
                let mut avail_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
                let mut avail_vrs = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
                let mut avail_cr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
                let mut avail_xfb = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
                let mut avail_rt = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
                let mut avail_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
                let mut avail_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
                let has_quad_ext = has_ext(ash::khr::shader_quad_control::NAME);
                let mut avail_f11 = vk::PhysicalDeviceVulkan11Features::default();
                let mut avail_feats2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut avail_f11)
                    .push_next(&mut avail_f12)
                    .push_next(&mut avail_f13);
                if has_quad_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_quad);
                }
                if has_bary_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_bary);
                }
                if has_mesh_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_mesh);
                }
                if has_vrs_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_vrs);
                }
                if has_cr_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_cr);
                }
                if has_xfb_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_xfb);
                }
                if has_rt_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_rt);
                }
                if has_as_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_as);
                }
                if has_ray_query_ext {
                    avail_feats2 = avail_feats2.push_next(&mut avail_ray_query);
                }
                // Optional extensions: each with the features Strata uses.
                let mut av_clock = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
                let mut av_rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
                let mut av_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
                let mut av_u8 = vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default();
                let mut av_prio = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
                let mut av_pageable =
                    vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
                let mut av_fatomic = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
                let mut av_image64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
                let mut av_lines = vk::PhysicalDeviceLineRasterizationFeaturesKHR::default();
                let mut av_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
                let mut av_pid = vk::PhysicalDevicePresentIdFeaturesKHR::default();
                let mut av_pwait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
                let mut av_scm1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
                let mut av_m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
                let mut av_omm = vk::PhysicalDeviceOpacityMicromapFeaturesEXT::default();
                let mut av_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
                let mut av_sobj = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
                let mut av_dbuf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
                let x = OptionalExtensions::probe(&has_ext);
                if x.shader_clock {
                    avail_feats2 = avail_feats2.push_next(&mut av_clock);
                }
                if x.robustness2 {
                    avail_feats2 = avail_feats2.push_next(&mut av_rob2);
                }
                if x.custom_border_color {
                    avail_feats2 = avail_feats2.push_next(&mut av_border);
                }
                if x.index_type_uint8 {
                    avail_feats2 = avail_feats2.push_next(&mut av_u8);
                }
                if x.memory_priority {
                    avail_feats2 = avail_feats2.push_next(&mut av_prio);
                }
                if x.pageable_device_local_memory {
                    avail_feats2 = avail_feats2.push_next(&mut av_pageable);
                }
                if x.shader_atomic_float {
                    avail_feats2 = avail_feats2.push_next(&mut av_fatomic);
                }
                if x.shader_image_int64 {
                    avail_feats2 = avail_feats2.push_next(&mut av_image64);
                }
                if x.line_rasterization {
                    avail_feats2 = avail_feats2.push_next(&mut av_lines);
                }
                if x.device_fault {
                    avail_feats2 = avail_feats2.push_next(&mut av_fault);
                }
                if x.present_id {
                    avail_feats2 = avail_feats2.push_next(&mut av_pid);
                }
                if x.present_wait {
                    avail_feats2 = avail_feats2.push_next(&mut av_pwait);
                }
                if x.swapchain_maintenance1 {
                    avail_feats2 = avail_feats2.push_next(&mut av_scm1);
                }
                if x.maintenance5 {
                    avail_feats2 = avail_feats2.push_next(&mut av_m5);
                }
                if x.opacity_micromap {
                    avail_feats2 = avail_feats2.push_next(&mut av_omm);
                }
                if x.cooperative_matrix {
                    avail_feats2 = avail_feats2.push_next(&mut av_coop);
                }
                if x.shader_object {
                    avail_feats2 = avail_feats2.push_next(&mut av_sobj);
                }
                if x.descriptor_buffer {
                    avail_feats2 = avail_feats2.push_next(&mut av_dbuf);
                }
                instance.get_physical_device_features2(pdev, &mut avail_feats2);
                let t = |b: vk::Bool32| b == vk::TRUE;
                let optional = OptionalFeatures {
                    shader_clock: x.shader_clock && t(av_clock.shader_subgroup_clock),
                    shader_device_clock: x.shader_clock && t(av_clock.shader_device_clock),
                    null_descriptor: x.robustness2 && t(av_rob2.null_descriptor),
                    custom_border_color: x.custom_border_color
                        && t(av_border.custom_border_colors)
                        && t(av_border.custom_border_color_without_format),
                    index_type_uint8: x.index_type_uint8 && t(av_u8.index_type_uint8),
                    memory_priority: x.memory_priority && t(av_prio.memory_priority),
                    pageable_device_local_memory: x.pageable_device_local_memory
                        && x.memory_priority
                        && t(av_pageable.pageable_device_local_memory),
                    buffer_float32_atomics: x.shader_atomic_float
                        && t(av_fatomic.shader_buffer_float32_atomics),
                    image_int64_atomics: x.shader_image_int64
                        && t(av_image64.shader_image_int64_atomics),
                    buffer_float32_atomic_add: x.shader_atomic_float
                        && t(av_fatomic.shader_buffer_float32_atomic_add),
                    line_rasterization: x.line_rasterization
                        && t(av_lines.rectangular_lines)
                        && t(av_lines.bresenham_lines),
                    conservative_rasterization: x.conservative_rasterization,
                    sample_locations: x.sample_locations,
                    // Always enable `VK_EXT_device_fault` when supported (zero
                    // steady-state overhead; preserves fault info on unexpected
                    // device loss in normal runs). Keep per-draw markers gated.
                    device_fault: x.device_fault && t(av_fault.device_fault),
                    nv_device_diagnostic_checkpoints: fault_markers_armed
                        && x.nv_device_diagnostic_checkpoints,
                    amd_buffer_marker: fault_markers_armed && x.amd_buffer_marker,
                    present_wait: x.present_id
                        && x.present_wait
                        && t(av_pid.present_id)
                        && t(av_pwait.present_wait),
                    swapchain_maintenance1: x.swapchain_maintenance1
                        && t(av_scm1.swapchain_maintenance1),
                    maintenance5: x.maintenance5 && t(av_m5.maintenance5),
                    extended_dynamic_state3: x.extended_dynamic_state3,
                    shader_object: x.shader_object && t(av_sobj.shader_object),
                    descriptor_buffer: x.descriptor_buffer && t(av_dbuf.descriptor_buffer),
                    push_descriptor: x.push_descriptor,
                    unified_image_layouts: x.unified_image_layouts,
                    amd_anti_lag: x.amd_anti_lag,
                    present_timing: x.present_timing,
                    opacity_micromap: x.opacity_micromap && t(av_omm.micromap),
                    cooperative_matrix: x.cooperative_matrix && t(av_coop.cooperative_matrix),
                    coop_matrix_16x16x16_f16: x.cooperative_matrix
                        && t(av_coop.cooperative_matrix)
                        && crate::rt_ext::probe_coop_matrix_16x16x16_f16(&entry, &instance, pdev),
                    nv_partitioned_acceleration_structure: x.nv_partitioned_acceleration_structure,
                    nv_cluster_acceleration_structure: x.nv_cluster_acceleration_structure,
                };
                let sampler_mirror_clamp_to_edge =
                    avail_f12.sampler_mirror_clamp_to_edge == vk::TRUE;
                // Quad control rides on maximal reconvergence in the spec.
                let has_reconv_ext = has_ext(ash::khr::shader_maximal_reconvergence::NAME);
                let quad_control =
                    has_quad_ext && has_reconv_ext && avail_quad.shader_quad_control == vk::TRUE;
                let mesh_shader = has_mesh_ext && avail_mesh.mesh_shader == vk::TRUE;
                let task_shader = mesh_shader && avail_mesh.task_shader == vk::TRUE;
                let mut mesh_group_limits = [([0; 3], 0); 2];
                let mesh_output_limits = mesh_shader.then(|| {
                    let mut limits = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
                    let mut properties =
                        vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
                    instance.get_physical_device_properties2(pdev, &mut properties);
                    mesh_group_limits = [
                        (
                            limits.max_mesh_work_group_count,
                            limits.max_mesh_work_group_total_count,
                        ),
                        (
                            limits.max_task_work_group_count,
                            limits.max_task_work_group_total_count,
                        ),
                    ];
                    [
                        limits.max_mesh_output_vertices,
                        limits.max_mesh_output_primitives,
                    ]
                });
                let fragment_shading_rate =
                    has_vrs_ext && avail_vrs.pipeline_fragment_shading_rate == vk::TRUE;
                let conditional_rendering =
                    has_cr_ext && avail_cr.conditional_rendering == vk::TRUE;
                let mut cr_feats = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default()
                    .conditional_rendering(conditional_rendering);
                let transform_feedback = has_xfb_ext && avail_xfb.transform_feedback == vk::TRUE;
                let can_build_as = avail_as.acceleration_structure == vk::TRUE;
                let has_ray_query = can_build_as && avail_ray_query.ray_query == vk::TRUE;
                crate::raytracing::note_card(
                    has_ray_query && crate::raytracing::in_hardware(props.vendor_id, &device_name),
                );
                // Off (`STRATA_RT_MODE`, or no hardware for it), the device
                // stands for one without ray tracing everywhere.
                let rt_on = crate::raytracing::enabled();
                strata_shader::cache::note_ray_tracing(rt_on);
                let ray_tracing_pipeline =
                    rt_on && can_build_as && avail_rt.ray_tracing_pipeline == vk::TRUE;
                let ray_query = rt_on && has_ray_query;
                let use_as = ray_tracing_pipeline || ray_query;
                let subgroup_size_control_enabled = avail_f13.subgroup_size_control == vk::TRUE;
                let subgroup_size_control = subgroup_size_control_enabled
                    && subgroup_size_props
                        .required_subgroup_size_stages
                        .contains(vk::ShaderStageFlags::COMPUTE);

                let mut enabled_exts: Vec<*const i8> = Vec::new();
                if memory_budget {
                    enabled_exts.push(ash::ext::memory_budget::NAME.as_ptr());
                }
                if has_ext_host {
                    enabled_exts.push(ash::ext::external_memory_host::NAME.as_ptr());
                }
                let wsi = wsi_inst && has_ext(ash::khr::swapchain::NAME);
                if wsi {
                    enabled_exts.push(ash::khr::swapchain::NAME.as_ptr());
                }
                let hdr_metadata = wsi && hdr_colorspaces && has_ext(ash::ext::hdr_metadata::NAME);
                if hdr_metadata {
                    enabled_exts.push(ash::ext::hdr_metadata::NAME.as_ptr());
                }
                let mut quad_feats = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default()
                    .shader_quad_control(true);
                let mut reconv_feats =
                    vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
                        .shader_maximal_reconvergence(true);
                // Pixel shaders interpolate packed halves themselves.
                let barycentric =
                    has_bary_ext && avail_bary.fragment_shader_barycentric == vk::TRUE;
                let mut bary_feats =
                    vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
                        .fragment_shader_barycentric(true);
                if barycentric {
                    enabled_exts.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr());
                }
                if quad_control {
                    enabled_exts.push(ash::khr::shader_quad_control::NAME.as_ptr());
                    enabled_exts.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr());
                }
                let mut mesh_feats = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
                    .mesh_shader(mesh_shader)
                    .task_shader(task_shader);
                if mesh_shader {
                    enabled_exts.push(ash::ext::mesh_shader::NAME.as_ptr());
                }
                let mut vrs_feats = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
                    .pipeline_fragment_shading_rate(true)
                    .attachment_fragment_shading_rate(
                        avail_vrs.attachment_fragment_shading_rate == vk::TRUE,
                    );
                if fragment_shading_rate {
                    enabled_exts.push(ash::khr::fragment_shading_rate::NAME.as_ptr());
                }
                if conditional_rendering {
                    enabled_exts.push(ash::ext::conditional_rendering::NAME.as_ptr());
                }
                let mut xfb_feats = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default()
                    .transform_feedback(true);
                if transform_feedback {
                    enabled_exts.push(ash::ext::transform_feedback::NAME.as_ptr());
                }
                let mut rt_feats = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
                    .ray_tracing_pipeline(true);
                let mut as_feats = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                    .acceleration_structure(true);
                let mut ray_query_feats =
                    vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
                if ray_tracing_pipeline {
                    enabled_exts.push(ash::khr::ray_tracing_pipeline::NAME.as_ptr());
                }
                if ray_query {
                    enabled_exts.push(ash::khr::ray_query::NAME.as_ptr());
                }
                if use_as {
                    enabled_exts.push(ash::khr::acceleration_structure::NAME.as_ptr());
                    enabled_exts.push(ash::khr::deferred_host_operations::NAME.as_ptr());
                }

                // Slang's `SV_VertexID` lowering declares the DrawParameters capability.
                // Slang's 8/16-bit integer and half-float code (detile, BVH
                // oracle) declares Int8 / Int16 / Float16 and 8/16-bit storage.
                let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
                    .shader_draw_parameters(avail_f11.shader_draw_parameters == vk::TRUE)
                    .storage_buffer16_bit_access(avail_f11.storage_buffer16_bit_access == vk::TRUE);
                let timeline_batch_wanted =
                    !crate::envx::var("STRATA_TIMELINE_BATCH").is_ok_and(|v| v.trim() == "0");
                let timeline_semaphore_enabled =
                    avail_f12.timeline_semaphore == vk::TRUE && timeline_batch_wanted;
                let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                    .buffer_device_address(true)
                    .timeline_semaphore(avail_f12.timeline_semaphore == vk::TRUE)
                    .draw_indirect_count(avail_f12.draw_indirect_count == vk::TRUE)
                    .shader_buffer_int64_atomics(avail_f12.shader_buffer_int64_atomics == vk::TRUE)
                    .shader_shared_int64_atomics(avail_f12.shader_shared_int64_atomics == vk::TRUE)
                    .scalar_block_layout(true)
                    .uniform_buffer_standard_layout(
                        avail_f12.uniform_buffer_standard_layout == vk::TRUE,
                    )
                    .sampler_mirror_clamp_to_edge(sampler_mirror_clamp_to_edge)
                    .shader_int8(avail_f12.shader_int8 == vk::TRUE)
                    .shader_float16(avail_f12.shader_float16 == vk::TRUE)
                    .storage_buffer8_bit_access(avail_f12.storage_buffer8_bit_access == vk::TRUE)
                    .host_query_reset(avail_f12.host_query_reset == vk::TRUE)
                    .runtime_descriptor_array(avail_f12.runtime_descriptor_array == vk::TRUE)
                    .descriptor_binding_partially_bound(
                        avail_f12.descriptor_binding_partially_bound == vk::TRUE,
                    )
                    .descriptor_binding_sampled_image_update_after_bind(
                        avail_f12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE,
                    )
                    .shader_sampled_image_array_non_uniform_indexing(
                        avail_f12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE,
                    )
                    .shader_storage_image_array_non_uniform_indexing(
                        avail_f12.shader_storage_image_array_non_uniform_indexing == vk::TRUE,
                    )
                    .shader_uniform_buffer_array_non_uniform_indexing(
                        avail_f12.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE,
                    )
                    .shader_storage_buffer_array_non_uniform_indexing(
                        avail_f12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE,
                    );
                crate::gpu_times::USABLE.store(
                    avail_f12.host_query_reset == vk::TRUE,
                    std::sync::atomic::Ordering::Relaxed,
                );
                let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                    .synchronization2(true)
                    .dynamic_rendering(true)
                    .subgroup_size_control(subgroup_size_control_enabled)
                    .shader_demote_to_helper_invocation(
                        avail_f13.shader_demote_to_helper_invocation == vk::TRUE,
                    );
                // Fixed-function state D3D12 titles use: per-MRT blend, wireframe,
                // depth clamp (DepthClipEnable = FALSE), depth bounds, tessellation,
                // geometry shaders, pipeline statistics, cube arrays, and format-less
                // storage writes (translated shaders declare images without a format).
                let av = instance.get_physical_device_features(pdev);
                let on = |b: vk::Bool32| b == vk::TRUE;
                let depth_clamp = on(av.depth_clamp);
                let depth_bounds = on(av.depth_bounds);
                let multi_viewport = on(av.multi_viewport);
                let tessellation_shader = on(av.tessellation_shader);
                let geometry_shader = on(av.geometry_shader);
                let pipeline_statistics_query = on(av.pipeline_statistics_query);
                let sparse_binding = on(av.sparse_binding)
                    && qprops[qfamily as usize]
                        .queue_flags
                        .contains(vk::QueueFlags::SPARSE_BINDING);
                let sparse_image_2d = sparse_binding && on(av.sparse_residency_image2_d);
                let sparse_aliased_images = sparse_image_2d && on(av.sparse_residency_aliased);
                let sparse_buffers = sparse_binding
                    && on(av.sparse_residency_buffer)
                    && on(av.sparse_residency_aliased)
                    && instance
                        .get_physical_device_properties(pdev)
                        .sparse_properties
                        .residency_non_resident_strict
                        == vk::TRUE;
                let core_feats = vk::PhysicalDeviceFeatures::default()
                    .shader_int64(true)
                    .shader_float64(on(av.shader_float64))
                    .shader_int16(on(av.shader_int16))
                    .sample_rate_shading(on(av.sample_rate_shading))
                    .texture_compression_bc(on(av.texture_compression_bc))
                    .multi_viewport(multi_viewport)
                    .multi_draw_indirect(on(av.multi_draw_indirect))
                    .draw_indirect_first_instance(on(av.draw_indirect_first_instance))
                    .shader_clip_distance(on(av.shader_clip_distance))
                    .shader_cull_distance(on(av.shader_cull_distance))
                    .shader_image_gather_extended(on(av.shader_image_gather_extended))
                    .shader_storage_image_extended_formats(on(
                        av.shader_storage_image_extended_formats
                    ))
                    .sparse_binding(sparse_binding)
                    .sparse_residency_buffer(sparse_buffers)
                    .sparse_residency_image2_d(sparse_image_2d)
                    .sparse_residency_aliased(sparse_aliased_images || sparse_buffers)
                    .independent_blend(on(av.independent_blend))
                    .dual_src_blend(on(av.dual_src_blend))
                    .fill_mode_non_solid(on(av.fill_mode_non_solid))
                    .depth_clamp(depth_clamp)
                    .depth_bounds(depth_bounds)
                    .depth_bias_clamp(on(av.depth_bias_clamp))
                    .tessellation_shader(tessellation_shader)
                    .geometry_shader(geometry_shader)
                    .pipeline_statistics_query(pipeline_statistics_query)
                    .occlusion_query_precise(on(av.occlusion_query_precise))
                    .image_cube_array(on(av.image_cube_array))
                    .shader_storage_image_write_without_format(on(
                        av.shader_storage_image_write_without_format
                    ))
                    .shader_storage_image_read_without_format(on(
                        av.shader_storage_image_read_without_format
                    ))
                    // Images picked from a descriptor table at run time
                    // (`strata_shader::resource::Origin::Table`).
                    .shader_sampled_image_array_dynamic_indexing(on(
                        av.shader_sampled_image_array_dynamic_indexing
                    ))
                    .shader_storage_image_array_dynamic_indexing(on(
                        av.shader_storage_image_array_dynamic_indexing
                    ))
                    // Pixel and vertex-pipeline shaders write memory: the
                    // title's UAVs, and the requests of T#s looked up by
                    // their words (`strata_shader::resource::dynamic`).
                    .fragment_stores_and_atomics(on(av.fragment_stores_and_atomics))
                    .vertex_pipeline_stores_and_atomics(on(av.vertex_pipeline_stores_and_atomics));

                let o = optional;
                let mut on_clock = vk::PhysicalDeviceShaderClockFeaturesKHR::default()
                    .shader_subgroup_clock(o.shader_clock)
                    .shader_device_clock(o.shader_device_clock);
                let mut on_rob2 =
                    vk::PhysicalDeviceRobustness2FeaturesEXT::default().null_descriptor(true);
                let mut on_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
                    .custom_border_colors(true)
                    .custom_border_color_without_format(true);
                let mut on_u8 =
                    vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default().index_type_uint8(true);
                let mut on_prio =
                    vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
                let mut on_pageable =
                    vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default()
                        .pageable_device_local_memory(true);
                let mut on_fatomic = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
                    .shader_buffer_float32_atomics(o.buffer_float32_atomics)
                    .shader_buffer_float32_atomic_add(o.buffer_float32_atomic_add);
                let mut on_image64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
                    .shader_image_int64_atomics(true);
                let mut on_lines = vk::PhysicalDeviceLineRasterizationFeaturesKHR::default()
                    .rectangular_lines(true)
                    .bresenham_lines(true);
                let mut on_fault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
                let mut on_pid = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
                let mut on_pwait =
                    vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
                let mut on_scm1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default()
                    .swapchain_maintenance1(true);
                let mut on_m5 =
                    vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
                let mut on_omm =
                    vk::PhysicalDeviceOpacityMicromapFeaturesEXT::default().micromap(true);
                let mut on_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
                    .cooperative_matrix(true);
                if o.shader_clock || o.shader_device_clock {
                    enabled_exts.push(ash::khr::shader_clock::NAME.as_ptr());
                }
                // For `crate::shader_info`: what the driver made of a shader.
                if crate::shader_info::wanted() && has_ext(ash::amd::shader_info::NAME) {
                    enabled_exts.push(ash::amd::shader_info::NAME.as_ptr());
                }
                if o.null_descriptor {
                    enabled_exts.push(ash::ext::robustness2::NAME.as_ptr());
                }
                if o.custom_border_color {
                    enabled_exts.push(ash::ext::custom_border_color::NAME.as_ptr());
                }
                if o.index_type_uint8 {
                    enabled_exts.push(ash::khr::index_type_uint8::NAME.as_ptr());
                }
                if o.memory_priority {
                    enabled_exts.push(ash::ext::memory_priority::NAME.as_ptr());
                }
                if o.pageable_device_local_memory {
                    enabled_exts.push(ash::ext::pageable_device_local_memory::NAME.as_ptr());
                }
                if o.buffer_float32_atomics {
                    enabled_exts.push(ash::ext::shader_atomic_float::NAME.as_ptr());
                }
                if o.image_int64_atomics {
                    enabled_exts.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr());
                }
                if o.line_rasterization {
                    enabled_exts.push(ash::khr::line_rasterization::NAME.as_ptr());
                }
                if o.conservative_rasterization {
                    enabled_exts.push(ash::ext::conservative_rasterization::NAME.as_ptr());
                }
                if o.sample_locations {
                    enabled_exts.push(ash::ext::sample_locations::NAME.as_ptr());
                }
                if o.device_fault {
                    enabled_exts.push(ash::ext::device_fault::NAME.as_ptr());
                }
                if o.nv_device_diagnostic_checkpoints {
                    enabled_exts.push(ash::nv::device_diagnostic_checkpoints::NAME.as_ptr());
                }
                if o.amd_buffer_marker {
                    enabled_exts.push(ash::amd::buffer_marker::NAME.as_ptr());
                }
                let present_wait = o.present_wait && wsi;
                if present_wait {
                    enabled_exts.push(ash::khr::present_id::NAME.as_ptr());
                    enabled_exts.push(ash::khr::present_wait::NAME.as_ptr());
                }
                let swapchain_maintenance1 =
                    o.swapchain_maintenance1 && wsi && surface_maintenance1_inst;
                if swapchain_maintenance1 {
                    enabled_exts.push(ash::ext::swapchain_maintenance1::NAME.as_ptr());
                }
                if o.maintenance5 {
                    enabled_exts.push(ash::khr::maintenance5::NAME.as_ptr());
                }
                if use_as && o.opacity_micromap {
                    enabled_exts.push(ash::ext::opacity_micromap::NAME.as_ptr());
                }
                if o.cooperative_matrix {
                    enabled_exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
                }
                if o.push_descriptor {
                    enabled_exts.push(ash::khr::push_descriptor::NAME.as_ptr());
                }
                if o.amd_anti_lag && wsi {
                    enabled_exts.push(crate::pacing::VK_AMD_ANTI_LAG_NAME.as_ptr());
                }
                let amd_anti_lag = o.amd_anti_lag && wsi;
                let optional = OptionalFeatures {
                    present_wait,
                    swapchain_maintenance1,
                    amd_anti_lag,
                    ..o
                };

                let supported_core = instance.get_physical_device_features(pdev);
                let mut core_feats = core_feats;
                if supported_core.sampler_anisotropy != 0 {
                    core_feats.sampler_anisotropy = vk::TRUE;
                }
                let mut dev_ci = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&q_ci)
                    .enabled_extension_names(&enabled_exts)
                    .enabled_features(&core_feats)
                    .push_next(&mut f11)
                    .push_next(&mut f12)
                    .push_next(&mut f13);
                if quad_control {
                    dev_ci = dev_ci
                        .push_next(&mut quad_feats)
                        .push_next(&mut reconv_feats);
                }
                if barycentric {
                    dev_ci = dev_ci.push_next(&mut bary_feats);
                }
                if mesh_shader {
                    dev_ci = dev_ci.push_next(&mut mesh_feats);
                }
                if fragment_shading_rate {
                    dev_ci = dev_ci.push_next(&mut vrs_feats);
                }
                if transform_feedback {
                    dev_ci = dev_ci.push_next(&mut xfb_feats);
                }
                if ray_tracing_pipeline {
                    dev_ci = dev_ci.push_next(&mut rt_feats);
                }
                if ray_query {
                    dev_ci = dev_ci.push_next(&mut ray_query_feats);
                }
                if use_as {
                    dev_ci = dev_ci.push_next(&mut as_feats);
                }
                if use_as && o.opacity_micromap {
                    dev_ci = dev_ci.push_next(&mut on_omm);
                }
                if o.cooperative_matrix {
                    dev_ci = dev_ci.push_next(&mut on_coop);
                }
                if o.shader_clock || o.shader_device_clock {
                    dev_ci = dev_ci.push_next(&mut on_clock);
                }
                if o.null_descriptor {
                    dev_ci = dev_ci.push_next(&mut on_rob2);
                }
                if o.custom_border_color {
                    dev_ci = dev_ci.push_next(&mut on_border);
                }
                if o.index_type_uint8 {
                    dev_ci = dev_ci.push_next(&mut on_u8);
                }
                if o.memory_priority {
                    dev_ci = dev_ci.push_next(&mut on_prio);
                }
                if o.pageable_device_local_memory {
                    dev_ci = dev_ci.push_next(&mut on_pageable);
                }
                if o.buffer_float32_atomics {
                    dev_ci = dev_ci.push_next(&mut on_fatomic);
                }
                if o.image_int64_atomics {
                    dev_ci = dev_ci.push_next(&mut on_image64);
                }
                if o.line_rasterization {
                    dev_ci = dev_ci.push_next(&mut on_lines);
                }
                if o.device_fault {
                    dev_ci = dev_ci.push_next(&mut on_fault);
                }
                if optional.present_wait {
                    dev_ci = dev_ci.push_next(&mut on_pid).push_next(&mut on_pwait);
                }
                if optional.swapchain_maintenance1 {
                    dev_ci = dev_ci.push_next(&mut on_scm1);
                }
                if optional.maintenance5 {
                    dev_ci = dev_ci.push_next(&mut on_m5);
                }
                if conditional_rendering {
                    dev_ci = dev_ci.push_next(&mut cr_feats);
                }

                let device = match instance.create_device(pdev, &dev_ci, None) {
                    Ok(device) => device,
                    Err(error) => {
                        eprintln!(
                            "[strata] Vulkan device creation failed on {device_name}: {error}"
                        );
                        rejected_devices
                            .push(format!("{device_name}: vkCreateDevice failed ({error})"));
                        last_error = error.into();
                        continue;
                    }
                };
                let e5b9g9r9_color_attachment = crate::images::format_optimal_attachment_capable(
                    instance.get_physical_device_format_properties(
                        pdev,
                        vk::Format::E5B9G9R9_UFLOAT_PACK32,
                    ),
                    false,
                );
                let d16_s8_depth_attachment = crate::images::format_optimal_attachment_capable(
                    instance
                        .get_physical_device_format_properties(pdev, vk::Format::D16_UNORM_S8_UINT),
                    true,
                );
                crate::compilemem::note_budget_device(&instance, pdev);
                let ext_host_mem = has_ext_host
                    .then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
                let ext_mesh_shader =
                    mesh_shader.then(|| ash::ext::mesh_shader::Device::new(&instance, &device));
                let khr_fragment_shading_rate = fragment_shading_rate
                    .then(|| ash::khr::fragment_shading_rate::Device::new(&instance, &device));
                let ext_conditional_rendering = conditional_rendering
                    .then(|| ash::ext::conditional_rendering::Device::new(&instance, &device));
                let ext_transform_feedback = transform_feedback
                    .then(|| ash::ext::transform_feedback::Device::new(&instance, &device));
                let khr_ray_tracing_pipeline = ray_tracing_pipeline
                    .then(|| ash::khr::ray_tracing_pipeline::Device::new(&instance, &device));
                let acceleration_structure = use_as
                    .then(|| ash::khr::acceleration_structure::Device::new(&instance, &device));
                let queue = device.get_device_queue(qfamily, 0);
                let async_compute_queue = cfamily.map(|cf| (cf, device.get_device_queue(cf, 0)));

                let pool_ci = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfamily)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
                let mut owned: Vec<OwnedInit> = Vec::new();
                // Any failure from here until the runner exists tears down what was
                // built (reverse order), destroys the device, and tries the next adapter.
                macro_rules! step {
                    ($e:expr) => {
                        match $e {
                            Ok(v) => v,
                            Err(error) => {
                                eprintln!(
                                    "[strata] device bring-up failed on {device_name}: {error}"
                                );
                                destroy_owned_init(&device, &mut owned);
                                device.destroy_device(None);
                                rejected_devices
                                    .push(format!("{device_name}: bring-up failed ({error})"));
                                last_error = GpuError::from(error);
                                continue;
                            }
                        }
                    };
                }
                let cmd_pool = step!(device.create_command_pool(&pool_ci, None));
                owned.push(OwnedInit::CommandPool(cmd_pool));
                let transfer = match tfamily {
                    Some(tf) => {
                        let pool = step!(
                            device.create_command_pool(
                                &vk::CommandPoolCreateInfo::default()
                                    .queue_family_index(tf)
                                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                                None,
                            )
                        );
                        owned.push(OwnedInit::CommandPool(pool));
                        Some(crate::images::TransferQueue {
                            family: tf,
                            binds_sparse: qprops[tf as usize]
                                .queue_flags
                                .contains(vk::QueueFlags::SPARSE_BINDING),
                            queue: Mutex::new(device.get_device_queue(tf, 0)),
                            pool: Mutex::new(pool),
                        })
                    }
                    None => None,
                };

                let n = crate::layout::image_capacity(&props.limits);
                if n == 0 {
                    destroy_owned_init(&device, &mut owned);
                    device.destroy_device(None);
                    last_error = GpuError::ImageSlots {
                        required: 1,
                        available: 0,
                    };
                    continue;
                }
                crate::layout::set_push_limit(props.limits.max_push_constants_size);
                eprintln!(
                    "[strata] push block: {} bytes (device limit {})",
                    crate::layout::push_bytes(),
                    props.limits.max_push_constants_size
                );
                let crate::layout::GlobalLayout {
                    set_layout,
                    pipeline_layout: pipe_layout,
                } = step!(crate::layout::GlobalLayout::create(&device, n));
                owned.push(OwnedInit::SetLayout(set_layout));
                owned.push(OwnedInit::PipelineLayout(pipe_layout));
                let has_shared = crate::shared_images::supported(&avail_f12, &props12);
                if has_shared {
                    let shared = step!(crate::shared_images::SharedImages::create(
                        &device,
                        set_layout,
                        crate::windows::supported(
                            props.vendor_id,
                            &instance.get_physical_device_features(pdev),
                            &avail_f12,
                            &props.limits
                        ),
                    ));
                    owned.push(OwnedInit::Shared(shared));
                } else {
                    eprintln!("[strata] no descriptor indexing: T#s are not looked up by words");
                    strata_shader::resource::disable_lookup();
                }
                let pool_sizes =
                    crate::layout::SET0_BINDINGS.map(|(_, ty)| vk::DescriptorPoolSize {
                        ty,
                        descriptor_count: crate::layout::binding_count(ty, n) * IMAGE_SETS,
                    });
                let desc_pool = step!(
                    device.create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                            .max_sets(IMAGE_SETS)
                            .pool_sizes(&pool_sizes),
                        None,
                    )
                );
                owned.push(OwnedInit::DescriptorPool(desc_pool));

                let subgroup_size = subgroup_props.subgroup_size;
                let min_subgroup_size = subgroup_size_props.min_subgroup_size;
                let max_subgroup_size = subgroup_size_props.max_subgroup_size;
                let native_wave64 = max_subgroup_size >= 64;
                let native_wave64_stages = if native_wave64
                    && subgroup_props
                        .supported_operations
                        .contains(vk::SubgroupFeatureFlags::SHUFFLE)
                {
                    if subgroup_size == 64 {
                        subgroup_props.supported_stages
                    } else if subgroup_size_control_enabled {
                        subgroup_props.supported_stages
                            & subgroup_size_props.required_subgroup_size_stages
                    } else {
                        vk::ShaderStageFlags::empty()
                    }
                } else {
                    vk::ShaderStageFlags::empty()
                };
                let max_workgroup_count = props.limits.max_compute_work_group_count;
                // Translated modules size their LDS to what this device allows.
                strata_shader::spirv::set_host_shared_memory_bytes(
                    props.limits.max_compute_shared_memory_size,
                );
                let pipeline_cache = step!(
                    device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                );

                let hdr_metadata =
                    hdr_metadata.then(|| ash::ext::hdr_metadata::Device::new(&instance, &device));
                let gpu_markers = crate::tdr::GpuMarkerEmitter::new(
                    &instance,
                    pdev,
                    &device,
                    optional.nv_device_diagnostic_checkpoints,
                    optional.amd_buffer_marker,
                );
                let stall_watch = crate::gpu_stall::StallWatch::start(
                    gpu_markers
                        .marks_work()
                        .then(|| gpu_markers.work_marks())
                        .flatten(),
                );
                crate::pipeline_in_flight::set_driver_job_cap(
                    if crate::pso_async::cap_windows_pipeline_workers(props.vendor_id) {
                        crate::pso_async::AMD_WINDOWS_MAX_PIPELINE_WORKERS
                    } else {
                        0
                    },
                );
                let batch_timeline = if timeline_semaphore_enabled {
                    let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                        .semaphore_type(vk::SemaphoreType::TIMELINE)
                        .initial_value(0);
                    let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
                    device
                        .create_semaphore(&create_info, None)
                        .ok()
                        .map(|sem| (sem, AtomicU64::new(0)))
                } else {
                    None
                };
                let descriptor_buffer_caps = if optional.descriptor_buffer {
                    // SAFETY: `pdev` advertises `VK_EXT_descriptor_buffer`.
                    Some(crate::desc_buffer::DescriptorBufferCaps::query(
                        &instance, pdev,
                    ))
                } else {
                    None
                };
                let descriptor_buffer_policy =
                    crate::desc_buffer::DescriptorBufferPolicy::from_env();
                let shader_object_policy = crate::shader_object::ShaderObjectPolicy::from_env();
                let push_desc = optional
                    .push_descriptor
                    .then(|| crate::desc_buffer::PushDescriptorDispatch::new(&instance, &device));
                let desc_ring = descriptor_buffer_caps
                    .filter(|_| descriptor_buffer_policy.is_active(optional.descriptor_buffer))
                    .map(|caps| {
                        Mutex::new(crate::desc_buffer::DescriptorRingAllocator::new(
                            16 << 20,
                            caps.offset_alignment,
                            3,
                        ))
                    });
                let mut runner = Self {
                    _entry: entry,
                    instance,
                    pdev,
                    device,
                    ext_host_mem,
                    memory_budget,
                    min_host_pointer_alignment,
                    queue,
                    cmd_pool,
                    cmd_pool_lock: Default::default(),
                    select_step: Default::default(),
                    idle_fences: Mutex::default(),
                    async_batches: Mutex::default(),
                    async_in_flight_count: std::sync::atomic::AtomicUsize::new(0),
                    batch_timeline,
                    reap_poll_ns: AtomicU64::new(0),
                    open_batches: std::sync::atomic::AtomicUsize::new(0),
                    yard: Mutex::default(),
                    sending: Default::default(),
                    card_back: Default::default(),
                    retired_cmds: Mutex::default(),
                    idle_recording: Mutex::default(),
                    queue_lock: Mutex::new(()),
                    device_lost: AtomicBool::new(false),
                    in_flight_submissions: Mutex::new(std::collections::VecDeque::new()),
                    next_submission_id: std::sync::atomic::AtomicU64::new(1),
                    gpu_markers,
                    stall_watch,
                    aftermath: Mutex::new(crate::tdr::AftermathBridge::probe()),
                    transfer,
                    async_compute_queue,
                    barriers: Mutex::new(crate::barriers::BarrierCoalescer::new()),
                    scheduler: Mutex::new(crate::queues::TimelineScheduler::new()),
                    upload_retirement: Mutex::new(crate::queues::UploadRetirement::default()),
                    ring_trimmer: Mutex::new(crate::memory_stack::TransientRingTrimmer::new(
                        64 << 20,
                        60,
                    )),
                    cmd_pool_trim: Mutex::new(
                        crate::memory_stack::CommandPoolTrimTracker::default(),
                    ),
                    retire_queue: crate::queues::RetireQueue::new(),
                    frames_ahead: crate::queues::FramesAheadPacer::from_env(),
                    sparse_images: Mutex::new(HashMap::default()),
                    sparse_heap_tiles: Mutex::new(HashMap::default()),
                    pipe_layout,
                    set_layout,
                    desc_pool: Mutex::new(desc_pool),
                    set_cache: Mutex::new(Default::default()),
                    default_image: None,
                    default_3d: None,
                    default_cube: None,
                    default_cube_view: vk::ImageView::null(),
                    empty_image_set: vk::DescriptorSet::null(),
                    default_sampler: vk::Sampler::null(),
                    sampler_mirror_clamp_to_edge,
                    sampler_anisotropy_limit: if core_feats.sampler_anisotropy == vk::TRUE {
                        props.limits.max_sampler_anisotropy
                    } else {
                        1.0
                    },
                    sampler_lod_bias_limit: props.limits.max_sampler_lod_bias,
                    depth_clamp,
                    depth_bounds,
                    multi_viewport,
                    timestamp_calibration: Mutex::new(None),
                    tessellation_shader,
                    geometry_shader,
                    pipeline_statistics_query,
                    ext_mesh_shader,
                    mesh_shader,
                    mesh_output_limits,
                    mesh_group_limits,
                    task_shader,
                    khr_fragment_shading_rate,
                    ext_conditional_rendering,
                    conditional_rendering,
                    fragment_shading_rate,
                    ext_transform_feedback,
                    transform_feedback,
                    khr_ray_tracing_pipeline,
                    ray_tracing_pipeline,
                    acceleration_structure,
                    acceleration_scratch_alignment: u64::from(
                        as_props.min_acceleration_structure_scratch_offset_alignment,
                    ),
                    ray_query,
                    sparse_aliased_images,
                    sparse_buffers,
                    wsi,
                    hdr_colorspaces,
                    hdr_metadata,
                    queue_family: qfamily,
                    quad_control,
                    optional,
                    device_name,
                    vendor_id: props.vendor_id,
                    device_id: props.device_id,
                    quirks: DriverQuirks::for_vendor(props.vendor_id),
                    driver_version: props.driver_version,
                    image_slots: n,
                    shader_float64: on(av.shader_float64),
                    buffer_int64_atomics: on(avail_f12.shader_buffer_int64_atomics),
                    float_controls_32: [
                        floats.shader_denorm_preserve_float32,
                        floats.shader_denorm_flush_to_zero_float32,
                        floats.shader_rounding_mode_rte_float32,
                        floats.shader_rounding_mode_rtz_float32,
                    ]
                    .map(on),
                    draw_indirect_count: avail_f12.draw_indirect_count == vk::TRUE,
                    timestamp_period: props.limits.timestamp_period,
                    timestamp_bits: qprops[qfamily as usize].timestamp_valid_bits,
                    subgroup_size,
                    min_subgroup_size,
                    max_subgroup_size,
                    native_wave64,
                    native_wave64_stages,
                    subgroup_size_control,
                    max_workgroup_count,
                    framebuffer_limits: [
                        props.limits.max_framebuffer_width,
                        props.limits.max_framebuffer_height,
                    ],
                    image_limits: [
                        props.limits.max_image_dimension2_d,
                        props.limits.max_image_dimension3_d,
                        props.limits.max_image_dimension_cube,
                        props.limits.max_image_array_layers,
                    ],
                    pipeline_cache,
                    runner_id: {
                        static NEXT_RUNNER_ID: AtomicU64 = AtomicU64::new(1);
                        NEXT_RUNNER_ID.fetch_add(1, Ordering::Relaxed)
                    },
                    has_pending_barriers: AtomicBool::new(false),
                    pipeline_cache_lock: std::sync::RwLock::new(()),
                    pipeline_usage: Mutex::default(),
                    mesh_rest_pipeline: Mutex::new(None),
                    pressure_guard: Mutex::new(crate::residency::PressureGuard::default()),
                    oom_breakers: Default::default(),
                    detile_scratch: Mutex::new([None, None]),
                    widen_scratch: Mutex::new([None, None]),
                    upscale_scratch: Mutex::new([None, None, None]),
                    descriptor_buffer_caps,
                    descriptor_buffer_policy,
                    shader_object_policy,
                    push_desc,
                    desc_ring,
                    upload_arenas: Default::default(),
                    copy_tables: Default::default(),
                    staging_pool: Mutex::new(Vec::new()),
                    cached_reads: Mutex::new(Vec::new()),
                    image_spares: Mutex::new(crate::images::ImageSpares::default()),
                    pipelines: Mutex::new(HashMap::default()),
                    gfx_pipelines: Mutex::new(HashMap::default()),
                    gfx_singleflight: crate::graphics::PipelineSingleflight::default(),
                    gfx_async: crate::graphics::AsyncBuilds::default(),
                    gfx_ahead: Mutex::new(HashMap::default()),
                    asking_shaders: Mutex::new(HashMap::default()),
                    cs_async: crate::graphics::AsyncBuilds::default(),
                    // One shared allowance per present.
                    title_build_wait: crate::pso_async::SharedPipelineWaitBudget::new(
                        std::time::Duration::from_millis(500),
                        std::time::Duration::ZERO,
                    ),
                    pipeline_wait_budget: Mutex::new(crate::graphics::PipelineWaitBudget::default()),
                    bma: Mutex::new(None),
                    shared: owned.into_iter().find_map(|o| match o {
                        OwnedInit::Shared(s) => Some(s),
                        _ => None,
                    }),
                    empty_lookup: std::sync::OnceLock::new(),
                    empty_lookup_init: Mutex::new(()),
                    image_heap: Mutex::default(),
                    shm_stats: Mutex::new(crate::shm_stats::ShmStatsRing::new_boxed()),
                    placed_copies: Mutex::new(crate::port_rt::PlacedCopyForwarder::new()),
                    async_compute: Mutex::new(crate::queues::AsyncComputeScheduler::new()),
                    draw_order_forecaster: Mutex::new(crate::exec_opt::DrawOrderForecaster::new(
                        crate::exec_opt::ForecastConfig::from_env(),
                    )),
                    non_rt_skip_list: crate::exec_opt::NonRtPassSkipList::default(),
                    queue_signal_profiler: crate::exec_opt::QueueSignalProfiler::default(),
                    copy_back_mode: crate::exec_opt::resolve_copy_back_mode(
                        ray_query || ray_tracing_pipeline,
                        true,
                    ),
                    bc_mip_cap: crate::render_fixes::BcMipCapConfig::from_env(),
                    ambient_probe_cfg: crate::render_fixes::AmbientProbeConfig::from_env(),
                    readback_pool: Mutex::new(crate::render_fixes::ReadbackBufferPool::new()),
                    frame_dump_trigger: Mutex::new(
                        crate::render_fixes::FrameTargetDumpTrigger::from_env(
                            1,
                            1,
                            std::time::Duration::ZERO,
                        ),
                    ),
                    submission_runtime: Mutex::new(GpuSubmissionRuntime::new()),
                    cached_budget: Mutex::new(crate::residency::CachedBudgetSnapshot::default()),
                    driver_cache_trimmer: std::sync::Arc::new(Mutex::new(
                        crate::mem_defense::DriverCacheTrimmer::default(),
                    )),
                    driver_cache_trimmed_at: Mutex::new(None),
                    procmem: Mutex::new(crate::procmem::ProcMemCensus::default()),
                    mem_attribution: Mutex::new(crate::procmem::PeriodicMemAttribution::default()),
                    snapshot_return_pool: Mutex::new(crate::trim_policy::SnapshotReturnPool::new(
                        128,
                    )),
                    frame_counter: AtomicU64::new(0),
                    last_bound_pipeline: AtomicU64::new(0),
                    last_bound_shader_hash: AtomicU64::new(0),
                    e5b9g9r9_color_attachment,
                    d16_s8_depth_attachment,
                    has_lost_work_misses: AtomicBool::new(false),
                };
                runner.init_defaults()?;
                runner.open_windows();
                // Start the 1 Hz lock-free stall watchdog monitor thread once per process.
                static STALL_WATCHDOG_MONITOR: std::sync::OnceLock<
                    crate::stall::StallMonitorHandle,
                > = std::sync::OnceLock::new();
                let _ = STALL_WATCHDOG_MONITOR
                    .get_or_init(|| crate::stall::StallWatchdog::global().start_monitor());
                return Ok(runner);
            }
        }
        unsafe { instance.destroy_instance(None) };
        if matches!(last_error, GpuError::NoDevice) {
            return Err(crate::context::no_device_error(&rejected_devices));
        }
        if !rejected_devices.is_empty() {
            eprintln!(
                "[strata] rejected adapters: {}",
                rejected_devices.join("; ")
            );
        }
        Err(last_error)
    }

    /// Enqueues a fence-gated host destruction job on `submission_runtime.bury_aside`.
    pub fn retire_after(&self, fence: u64, job: Box<dyn FnOnce() + Send>) -> bool {
        self.submission_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bury_aside
            .bury_after(fence, job)
            .is_ok()
    }

    /// Live frame-boundary hook wired to [`GpuSubmissionRuntime::on_frame_begin`] (Item 1.1).
    pub fn on_frame_begin(&self, frame_num: u64, completed_fence: u64) {
        self.submission_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_frame_begin(frame_num, completed_fence);
    }

    /// Access the live [`GpuSubmissionRuntime`] coordinator under lock (Item 1.1).
    pub fn with_submission_runtime<R, F: FnOnce(&mut GpuSubmissionRuntime) -> R>(&self, f: F) -> R {
        let mut rt = self
            .submission_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f(&mut rt)
    }

    /// Publish a zero-alloc frame telemetry sample into the cross-process SHM stats ring.
    pub fn publish_shm_stats(&self, sample: crate::shm_stats::ShmFrameSample) {
        self.shm_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(sample);
    }

    /// Read the most recently published SHM stats sample, if any.
    pub fn latest_shm_stats(&self) -> Option<crate::shm_stats::ShmFrameSample> {
        self.shm_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .latest()
    }

    /// Record a GPU-to-GPU placed copy (`src_va -> dst_va`) for RT/buffer forwarding.
    pub fn record_placed_copy(&self, dst_va: u64, src_va: u64, size: u64) {
        self.placed_copies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_copy(dst_va, src_va, size);
    }

    /// Resolve a GPU read through any active placed-copy forwarding chain.
    pub fn resolve_placed_copy(&self, va: u64, size: u64) -> (u64, usize) {
        self.placed_copies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolve_read(va, size)
    }

    /// Invalidate placed-copy forwarding entries overlapping `[va, va + size)`.
    pub fn invalidate_placed_copies(&self, va: u64, size: u64) -> usize {
        self.placed_copies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_range(va, size)
    }

    /// Plan a dedicated Async Compute submission with cross-queue RAW/WAR/WAW hazard tracking.
    pub fn plan_async_compute_submit(
        &self,
        accesses: &[(u64, bool)],
        wait_upload: bool,
    ) -> crate::queues::QueueSubmitPlan {
        self.async_compute
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .submit_compute_with_hazards(accesses, wait_upload)
    }

    /// Observe GPU completion on `queue` and retire completed async compute submissions.
    pub fn retire_async_compute(
        &self,
        queue: crate::queues::QueueKind,
        completed_value: u64,
    ) -> usize {
        self.async_compute
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retire_completed(queue, completed_value)
    }

    /// Returns `Some(PassSkipReason)` if a non-RT pass should be skipped before
    /// pipeline compilation when hardware ray tracing is inactive.
    pub fn should_skip_non_rt_pass(
        &self,
        pass_name: &str,
        shader_hash: u64,
    ) -> Option<crate::exec_opt::PassSkipReason> {
        let rt_enabled = self.ray_query || self.ray_tracing_pipeline;
        self.non_rt_skip_list
            .should_skip(pass_name, shader_hash, rt_enabled)
    }

    /// Records a draw pipeline key into the draw-order forecaster and returns
    /// how many lookahead pipelines were speculatively queued.
    pub fn note_draw_order(
        &self,
        pipeline_key: &str,
        pipeline_ready: bool,
        anything_started: bool,
        family_siblings: &[String],
    ) -> usize {
        self.draw_order_forecaster
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_draw(
                pipeline_key,
                pipeline_ready,
                anything_started,
                family_siblings,
            )
    }

    /// Evaluates at frame end whether this frame's render targets should be dumped.
    pub fn note_present_frame(&self, frame_work: u64, elapsed: std::time::Duration) -> bool {
        self.frame_dump_trigger
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_frame_end(frame_work, elapsed)
    }

    /// Records a queue signal wait vs. landing latency sample.
    pub fn record_queue_signal_timing(
        &self,
        signal_wait: std::time::Duration,
        landing: std::time::Duration,
    ) {
        self.queue_signal_profiler.record(signal_wait, landing);
    }

    /// Returns a snapshot of queue signal wait vs. landing latency statistics.
    pub fn queue_signal_profile(&self) -> crate::exec_opt::QueueSignalProfileSnapshot {
        self.queue_signal_profiler.snapshot()
    }

    /// Computes the capped base mip level for a BC texture under the active
    /// `BcMipCapConfig` and current VRAM pressure percentage.
    pub fn capped_bc_mip_base(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        mip_levels: u32,
        is_ui_hud: bool,
        vram_usage_pct: f32,
    ) -> u32 {
        let class = crate::render_fixes::classify_bc_texture(format, width, height, is_ui_hud);
        crate::render_fixes::compute_capped_mip_base(
            &self.bc_mip_cap,
            class,
            width,
            height,
            mip_levels,
            vram_usage_pct,
        )
    }

    /// Acquires a reusable texture readback staging buffer entry.
    pub fn acquire_readback_buffer(
        &self,
        min_bytes: u64,
        current_frame: u64,
    ) -> crate::render_fixes::ReadbackBufferEntry {
        self.readback_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire(min_bytes, current_frame)
    }

    /// Returns a completed texture readback staging buffer entry to the pool.
    pub fn release_readback_buffer(
        &self,
        entry: crate::render_fixes::ReadbackBufferEntry,
        current_frame: u64,
    ) {
        self.readback_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(entry, current_frame);
    }

    /// Dispatch a compute shader on the dedicated `VK_QUEUE_COMPUTE_BIT` queue
    /// (falling back to the graphics queue when no dedicated compute family exists),
    /// with full cross-queue RAW/WAR/WAW hazard planning and post-completion retirement.
    pub fn dispatch_async_compute_with_hazards(
        &self,
        spirv_words: &[u32],
        push_bytes: &[u8],
        groups: [u32; 3],
        accesses: &[(u64, bool)],
        wait_upload: bool,
    ) -> Result<crate::queues::QueueSubmitPlan, GpuError> {
        self.validate_dispatch_groups(groups)?;
        let plan = self.plan_async_compute_submit(accesses, wait_upload);
        if self.async_compute_queue.is_some() {
            self.dispatch_dedicated_bda_batch(spirv_words, [(push_bytes, groups)])?;
        } else {
            self.dispatch_spirv(spirv_words, push_bytes, groups)?;
        }
        self.retire_async_compute(plan.signal.queue, plan.signal.value);
        Ok(plan)
    }

    /// Run the built-in PCIe / BAR / VRAM / ReBAR bus bandwidth microbenchmark.
    pub fn run_bus_bench(&self, bytes: usize) -> crate::bus_bench::BusBenchReport {
        let mut report = crate::bus_bench::run_cpu_memory_bench(bytes);
        let n = report.bytes_tested;
        if let Ok(buf) = self.alloc_bda_buffer(n as u64) {
            let gb = (n as f64) / (1024.0 * 1024.0 * 1024.0);
            let t0 = std::time::Instant::now();
            unsafe {
                let slice = std::slice::from_raw_parts_mut(buf.ptr.cast::<u8>(), n);
                for (i, b) in slice.iter_mut().enumerate() {
                    *b = (i as u8).wrapping_mul(31);
                }
            }
            let write_s = t0.elapsed().as_secs_f64().max(1e-9);
            let t1 = std::time::Instant::now();
            let mut acc = 0u64;
            unsafe {
                let slice = std::slice::from_raw_parts(buf.ptr.cast::<u8>(), n);
                for chunk in slice.chunks_exact(8) {
                    acc = acc.wrapping_add(u64::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            std::hint::black_box(acc);
            let read_s = t1.elapsed().as_secs_f64().max(1e-9);
            report.cpu_write_rebar_gb_s = gb / write_s;
            report.cpu_read_rebar_gb_s = gb / read_s;
            self.free_bda_buffer(buf);
        }
        report
    }

    /// Usage and budget of the device-local heap selected for textures.
    pub fn texture_heap_budget(&self) -> Option<(u64, u64)> {
        if !self.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.pdev, &mut properties)
        };
        let memory = properties.memory_properties;
        let heap = memory.memory_types[..memory.memory_type_count as usize]
            .iter()
            .find(|ty| {
                ty.property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })?
            .heap_index as usize;
        (budget.heap_budget[heap] != 0)
            .then_some((budget.heap_usage[heap], budget.heap_budget[heap]))
    }

    /// Queries both `DEVICE_LOCAL` and shared/non-`DEVICE_LOCAL` heap budgets
    /// via `VK_EXT_memory_budget` along with OS physical/commit headroom,
    /// cached per frame through [`crate::residency::CachedBudgetSnapshot`].
    pub fn memory_budget_snapshot(&self) -> Option<crate::residency::HeapBudgetSnapshot> {
        if !self.memory_budget {
            return None;
        }
        let frame = self.frame_counter.load(Ordering::Relaxed);
        let mut cache = self.cached_budget.lock().unwrap_or_else(|e| e.into_inner());
        let snap = cache.get_or_refresh(frame, frame == 0, std::time::Instant::now(), || {
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut properties =
                vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self.pdev, &mut properties)
            };
            let memory = properties.memory_properties;
            let mut snap = crate::residency::HeapBudgetSnapshot::from_vk(
                &memory,
                Some((&budget.heap_budget, &budget.heap_usage)),
                0,
                0,
            );
            if let Some((phys, commit)) = crate::residency::os_memory_status() {
                snap.os_phys_avail = Some(phys);
                snap.os_commit_avail = Some(commit);
            } else {
                snap.os_commit_avail = crate::residency::available_commit_bytes();
            }
            snap
        });
        Some(snap)
    }

    /// Polls `VK_EXT_memory_budget` + OS commit headroom and updates the
    /// hysteresis [`crate::residency::PressureGuard`] (72%/65%/82% and `< 2.5 GiB` commit).
    pub fn poll_pressure(&self) -> crate::residency::PressureTier {
        if let Some(snap) = self.memory_budget_snapshot() {
            self.pressure_guard
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .update(&snap)
        } else {
            crate::residency::PressureTier::Normal
        }
    }

    /// Returns a completed submission's CPU snapshot buffer to the pressure-aware
    /// [`crate::trim_policy::SnapshotReturnPool`], immediately releasing it under
    /// memory pressure instead of refilling the pool between sweeps.
    pub fn give_back_cpu_snapshot(&self, snapshot_id: u64, bytes: u64) -> bool {
        let under_pressure = self.poll_pressure() != crate::residency::PressureTier::Normal;
        self.snapshot_return_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .give_back(snapshot_id, bytes, under_pressure)
    }

    /// Whether the driver cache was last trimmed at least `every` ago; if so,
    /// it counts as trimmed now.
    fn driver_cache_trim_due(&self, every: std::time::Duration) -> bool {
        let mut last = self
            .driver_cache_trimmed_at
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let due = last.is_none_or(|at| at.elapsed() >= every);
        if due {
            *last = Some(std::time::Instant::now());
        }
        due
    }

    /// Runs periodic frame-boundary maintenance: advances the frame counter,
    /// refreshes `CachedBudgetSnapshot` / pressure tier, trims excess CPU
    /// snapshots and read-only driver shader-cache mappings under RAM pressure,
    /// emits the 60s `PeriodicMemAttribution` delta line, and incrementally
    /// checkpoints `driver.bin` via `maybe_checkpoint_pipeline_cache`.
    pub fn on_frame_boundary(&self) {
        let frame = self.frame_counter.fetch_add(1, Ordering::Relaxed) + 1;
        self.title_build_wait.reset_frame_monotonic(frame);
        let tier = self.poll_pressure();
        let under_pressure = tier != crate::residency::PressureTier::Normal;
        if under_pressure {
            let _ = self
                .snapshot_return_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .excess_snapshots(true);
        }
        // Check driver shader-cache working-set trimming periodically or under pressure.
        // It walks every mapping of the process, hundreds of milliseconds in a
        // title's world: beside the frame, and once in a while. Under pressure
        // it ran inside every present (21% of run G260's world frames).
        if (under_pressure || frame.is_multiple_of(60))
            && self.driver_cache_trim_due(std::time::Duration::from_secs(15))
        {
            let trimmer = std::sync::Arc::clone(&self.driver_cache_trimmer);
            let _ = std::thread::Builder::new()
                .name("strata-cache-trim".into())
                .spawn(move || {
                    // A walk still under way does this one's work.
                    if let Ok(mut trimmer) = trimmer.try_lock() {
                        let avail_ram = crate::mem_defense::query_available_ram_bytes();
                        let _ = trimmer.trim_if_needed(avail_ram, true);
                    }
                });
        }
        // Emit once-a-minute ProcMemCensus + Tier 0–3 UMA delta attribution line.
        let uma_snap = {
            let snap = self.memory_budget_snapshot().unwrap_or_default();
            crate::procmem::UmaTierSnapshot {
                tier0_rebar_bytes: 0,
                tier1_zerocopy_bytes: snap.shared_used,
                tier2_vram_mirror_bytes: snap.device_local_used,
                tier3_sparse_bytes: self
                    .sparse_heap_tiles
                    .lock()
                    .map(|m| (m.len() as u64).saturating_mul(64 * 1024))
                    .unwrap_or(0),
            }
        };
        if let Ok(census) = self.procmem.lock()
            && let Some(line) = self
                .mem_attribution
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .poll_emit(&census, uma_snap)
        {
            eprintln!("[strata-gpu] {line}");
        }
        let _ = self.maybe_checkpoint_pipeline_cache();
    }

    /// Minimum VRAM required to enable direct ReBAR placement (16 GiB; never 8 GiB GPUs).
    pub const MIN_REBAR_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

    /// Returns `true` only when a ReBAR heap `>= 16 GiB` is present.
    pub fn supports_direct_rebar(&self) -> bool {
        self.rebar_heap_bytes()
            .is_some_and(|b| b >= Self::MIN_REBAR_VRAM_BYTES)
    }

    /// Computes non-fatal fetch-buffer allocation step-down sizes:
    /// `desired.min(16 MiB) -> 1 MiB -> exact min_bytes` (strictly descending, deduplicated).
    pub fn fetch_buffer_stepdown_sizes(desired: u64, min_bytes: u64) -> Vec<u64> {
        const SIXTEEN_MIB: u64 = 16 * 1024 * 1024;
        const ONE_MIB: u64 = 1024 * 1024;
        let floor = min_bytes.max(1);
        let mut sizes = Vec::with_capacity(3);
        let top = desired.clamp(floor, SIXTEEN_MIB);
        sizes.push(top);
        if ONE_MIB < top && ONE_MIB > floor {
            sizes.push(ONE_MIB);
        }
        if floor < *sizes.last().unwrap() {
            sizes.push(floor);
        }
        sizes
    }

    /// Whether `VK_EXT_descriptor_buffer` is both supported and permitted by policy.
    pub fn descriptor_buffer_active(&self) -> bool {
        self.descriptor_buffer_policy
            .is_active(self.optional.descriptor_buffer)
    }

    /// Whether `VK_EXT_shader_object` is both supported and permitted by policy.
    pub fn shader_object_active(&self) -> bool {
        self.shader_object_policy
            .is_active(self.optional.shader_object)
    }

    /// Whether `VK_KHR_push_descriptor` is enabled on this device.
    pub fn push_descriptor_active(&self) -> bool {
        self.optional.push_descriptor
    }

    /// Whether Vulkan 1.2 timeline-semaphore async batching is active.
    pub fn timeline_batch_active(&self) -> bool {
        self.batch_timeline.is_some()
    }

    /// Whether `VK_EXT_mesh_shader` is enabled on this device.
    pub fn mesh_shader_active(&self) -> bool {
        self.mesh_shader
    }

    /// Reclaims idle command buffers and trims transient rings under OOM pressure.
    pub fn emergency_reclaim(&self) {
        self.unbury(true);
        let spared = self
            .image_spares
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain_all();
        for img in spared {
            self.destroy_image_raw(img);
        }
        let upscale = std::mem::take(
            &mut *self
                .upscale_scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        for k in upscale.into_iter().flatten() {
            self.destroy_bda_buffer_now(k.0);
        }
        self.trim_image_heap();
        self.free_idle_upload_arenas();
        let idle =
            std::mem::take(&mut *self.staging_pool.lock().unwrap_or_else(|e| e.into_inner()));
        for (b, _) in idle {
            self.destroy_bda_buffer_now(b.0);
        }
        let _ = self.let_go_idle_chunked(usize::MAX);
        let _ = self.trim_transient_rings(0, u64::MAX);
        let _ = self
            .snapshot_return_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .excess_snapshots(true);
        // Finding the driver's mapped cache files looks at every region of the
        // address space, tens of thousands of them here, and gives back no
        // Vulkan memory: only when RAM is short, and not at every refused
        // allocation (once the import heap was full in run G270 this was 89%
        // of the replay thread, and the picture stood still).
        static NEXT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now = std::time::Instant::now();
        let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
        if next.is_some_and(|t| now < t) {
            return;
        }
        *next = Some(now + std::time::Duration::from_secs(10));
        drop(next);
        let _ = self
            .driver_cache_trimmer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .trim_if_needed(crate::mem_defense::query_available_ram_bytes(), false);
    }

    /// Chunked `let_go_idle`: destroys up to `max_chunks` idle command pools per call
    /// so frame pacing is preserved while releasing WDDM/Vulkan memory.
    pub fn let_go_idle_chunked(&self, max_chunks: usize) -> usize {
        let mut freed = 0usize;
        if let Ok(mut idle) = self.idle_recording.lock() {
            while freed < max_chunks {
                let Some((pool, _cmd)) = idle.pop() else {
                    break;
                };
                unsafe {
                    self.device.destroy_command_pool(pool, None);
                }
                freed += 1;
            }
        }
        freed
    }

    /// ReBAR-safe BAR eviction sweep: skips aggressive BAR eviction when a >= 16 GiB
    /// ReBAR heap is active, otherwise trims transient rings and idle pools.
    pub fn rebar_safe_bar_eviction_sweep(&self) -> usize {
        if self.supports_direct_rebar() {
            return 0;
        }
        let freed = self.let_go_idle_chunked(16);
        let _ = self.trim_transient_rings(0, 64 * 1024 * 1024);
        freed
    }

    /// Allocates a staging/fetch buffer via `alloc_fetch_buffer_with_stepdown` and
    /// triggers a ReBAR-safe eviction sweep if the initial attempt fails.
    pub fn alloc_staging_with_rebar_fallback(
        &self,
        desired: u64,
        min_bytes: u64,
    ) -> Result<BdaBuffer, GpuError> {
        match self.alloc_fetch_buffer_with_stepdown(desired, min_bytes) {
            Ok(buf) => Ok(buf),
            Err(_) => {
                let _ = self.rebar_safe_bar_eviction_sweep();
                self.alloc_fetch_buffer_with_stepdown(desired, min_bytes)
            }
        }
    }

    /// Allocates a fetch/staging BDA buffer with non-fatal step-down on OOM:
    /// `desired.min(16 MiB) -> 1 MiB -> exact min_bytes`.
    pub fn alloc_fetch_buffer_with_stepdown(
        &self,
        desired: u64,
        min_bytes: u64,
    ) -> Result<BdaBuffer, GpuError> {
        let mut last_err = GpuError::NoDevice;
        for size in Self::fetch_buffer_stepdown_sizes(desired, min_bytes) {
            match self.alloc_bda_buffer_with_usage(size, vk::BufferUsageFlags::empty()) {
                Ok(buf) => return Ok(buf),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    /// Tier-aware memory-type pick for `type_bits` via [`HeapTopology::select`];
    /// logs (once per site) when the tier was demoted. `site` names the caller.
    pub(crate) fn tier_memory_type(
        &self,
        tier: crate::memory::MemoryTier,
        type_bits: u32,
        site: &'static str,
    ) -> Result<u32, GpuError> {
        // SAFETY: property queries.
        let (mp, integrated) = unsafe {
            (
                self.instance
                    .get_physical_device_memory_properties(self.pdev),
                self.instance
                    .get_physical_device_properties(self.pdev)
                    .device_type
                    == vk::PhysicalDeviceType::INTEGRATED_GPU,
            )
        };
        pick_tier_memory_type(
            &crate::memory::HeapTopology::new(mp, integrated),
            tier,
            type_bits,
            site,
        )
    }

    /// Allocates device memory with emergency-reclaim + 25 ms backoff retry
    /// (up to 4 s) on `ERROR_OUT_OF_DEVICE_MEMORY` / `ERROR_OUT_OF_HOST_MEMORY`,
    /// gated by the 32-OOM [`crate::residency::OomCircuitBreaker`].
    pub fn alloc_memory_with_retry(
        &self,
        info: &vk::MemoryAllocateInfo,
        reclaim: &mut dyn FnMut(),
    ) -> Result<vk::DeviceMemory, GpuError> {
        // SAFETY: a query of a live physical device.
        let heap = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.pdev)
        }
        .memory_types_as_slice()
        .get(info.memory_type_index as usize)
        .map_or(0, |t| t.heap_index as usize);
        let breaker = &self.oom_breakers[heap];
        if breaker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_tripped()
        {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into());
        }
        let start = std::time::Instant::now();
        let max_total = std::time::Duration::from_secs(4);
        loop {
            match unsafe { self.device.allocate_memory_counted(info, None) } {
                Ok(mem) => {
                    breaker
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record_success();
                    return Ok(mem);
                }
                Err(
                    e @ (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                ) => {
                    {
                        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
                        static SAID: AtomicU32 = AtomicU32::new(0);
                        if SAID.fetch_add(1, Relaxed) < 12 {
                            let import = !info.p_next.is_null();
                            eprintln!(
                                "[strata-gpu] memory allocation refused: {e}; {} MiB, type {}, {}{}; live allocations {} (peak {})",
                                info.allocation_size >> 20,
                                info.memory_type_index,
                                if import {
                                    "with extensions (import or dedicated)"
                                } else {
                                    "plain"
                                },
                                crate::compilemem::heap_budget_note(),
                                crate::memcount::live().0,
                                crate::memcount::live().1
                            );
                        }
                    }
                    let tripped = breaker
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record_oom();
                    reclaim();
                    if tripped {
                        if crate::envx::var("STRATA_OOM_ABORT").is_ok_and(|v| v == "1") {
                            eprintln!(
                                "[strata-gpu] OOM circuit breaker tripped after 32 consecutive failures (STRATA_OOM_ABORT=1); aborting cleanly."
                            );
                            std::process::abort();
                        }
                        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into());
                    }
                    // A heap at its budget stays there while this thread, the
                    // one that would free, waits: a few tries are enough.
                    let full = crate::compilemem::heap_figures(Some(info.memory_type_index))
                        .is_some_and(|(used, budget)| {
                            used.saturating_add(info.allocation_size) > budget
                        });
                    let max_total = if full {
                        std::time::Duration::from_millis(100)
                    } else {
                        max_total
                    };
                    if start.elapsed() >= max_total {
                        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into());
                    }
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// The 1x1 image (storage-capable) and sampler empty slots are bound to.
    /// Lets the translator read through the windows on memory
    /// ([`crate::windows`]) if a read through them gives the right words.
    fn open_windows(&self) {
        if !self
            .shared
            .as_ref()
            .is_some_and(|s| s.windows_layout != vk::PipelineLayout::null())
        {
            return;
        }
        let works = self.windows_work();
        if matches!(works, Ok(true)) {
            strata_shader::scalar_reads::enable();
            eprintln!("[strata] scalar reads: constants are read once a wave");
        } else {
            eprintln!("[strata] scalar reads: off, the check read {works:?}");
        }
    }

    fn windows_work(&self) -> Result<bool, GpuError> {
        use strata_shader::scalar_reads::{CHECK_DWORDS, check_module};
        let spirv = check_module();
        let from = self.alloc_bda_buffer(4096)?;
        let to = self.alloc_bda_buffer(4096)?;
        let mut right = true;
        // Dword addresses, as the console's.
        for at in [0usize, 5, 1000] {
            // SAFETY: both are mapped for 1,024 dwords and no work uses them.
            unsafe {
                for k in 0..CHECK_DWORDS {
                    let word = 0x5ca1_0000 + (at + k) as u32;
                    from.ptr.cast::<u32>().add(at + k).write_volatile(word);
                    to.ptr.cast::<u32>().add(k).write_volatile(0);
                }
            }
            let push: Vec<u8> = [from.bda + 4 * at as u64, to.bda]
                .iter()
                .flat_map(|a| a.to_le_bytes())
                .collect();
            self.dispatch_spirv(&spirv, &push, [1, 1, 1])?;
            for (k, word) in [1u32, 2, 3, 4, 0].into_iter().enumerate() {
                // SAFETY: as above; the dispatch has finished.
                let got = unsafe { to.ptr.cast::<u32>().add(k).read_volatile() };
                right &= got == 0x5ca1_0000 + at as u32 + word;
            }
        }
        self.free_bda_buffer(from);
        self.free_bda_buffer(to);
        Ok(right)
    }

    fn init_defaults(&mut self) -> Result<(), GpuError> {
        let img = self.create_image_2d(
            vk::Format::R8G8B8A8_UNORM,
            1,
            1,
            true,
            vk::ComponentMapping::default(),
        )?;
        self.upload_image(&img, &[0, 0, 0, 0])?;
        self.default_image = Some(img);
        use crate::images::{ImageShape, ImageSpec};
        for (shape, is_3d) in [
            (ImageShape::D3 { depth: 1 }, true),
            (ImageShape::Cube { cubes: 1 }, false),
        ] {
            let img = self.create_image(&ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: 1,
                height: 1,
                shape,
                mips: 1,
                storage: true,
                components: vk::ComponentMapping::default(),
            })?;
            let zeros = vec![0u8; 4 * shape.slices() as usize];
            self.upload_image_levels(&img, &zeros, 1)?;
            if is_3d {
                self.default_3d = Some(img);
            } else {
                // SAFETY: a view of an image we own, destroyed with the runner.
                let cube_range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(6);
                crate::images::validate_image_view_bounds(
                    1,
                    6,
                    1,
                    vk::ImageViewType::CUBE_ARRAY,
                    cube_range,
                    0,
                    0,
                )?;
                self.default_cube_view = unsafe {
                    self.device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(img.image)
                            .view_type(vk::ImageViewType::CUBE_ARRAY)
                            .format(img.format)
                            .subresource_range(cube_range),
                        None,
                    )?
                };
                self.default_cube = Some(img);
            }
        }
        self.default_sampler = self.create_sampler(
            &strata_shader::descriptor::SamplerDescriptor::decode([0; 4]),
        )?;
        if let (Some(shared), Some(d2), Some(d3), Some(cube)) = (
            &self.shared,
            &self.default_image,
            &self.default_3d,
            &self.default_cube,
        ) {
            let array = cube.alt_views[1].unwrap_or(d2.view);
            shared.set_zero(
                &self.device,
                [d2.view, d3.view, self.default_cube_view, array],
            );
        }
        if let Some(s) = &self.shared
            && s.windows_layout != vk::PipelineLayout::null()
        {
            // It lives as long as the device.
            let from =
                self.alloc_bda_buffer_with_usage(256, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
            let table = self.marks_table().unwrap_or(0);
            // SAFETY: mapped, and no work reads it yet.
            unsafe { from.ptr.cast::<u64>().write_volatile(table) };
            s.windows.write(&self.device, from.buffer, from.bda);
        }
        // Pre-allocate a persistent descriptor set for image-less dispatches
        // and draws so they bypass descriptor-cache hashing, locking, and
        // pool traffic.
        self.empty_image_set = unsafe { self.image_set(&crate::images::ImageBindings::default())? };
        Ok(())
    }

    /// Allocates and fills a set-0 descriptor set for `b` (defaults elsewhere).
    ///
    /// # Safety
    /// The caller frees the set (after the submission using it completes).
    pub(crate) unsafe fn image_set(
        &self,
        b: &crate::images::ImageBindings,
    ) -> Result<vk::DescriptorSet, GpuError> {
        if b.textures.is_empty()
            && b.storage.is_empty()
            && b.lookup.is_none()
            && self.empty_image_set != vk::DescriptorSet::null()
        {
            return Ok(self.empty_image_set);
        }
        use strata_shader::resource::ImageDim;
        use strata_shader::spirv::{storage_binding, texture_binding};
        let d2 = self.default_image.as_ref().expect("defaults initialised");
        let d3 = self.default_3d.as_ref().expect("defaults initialised");
        let cube = self.default_cube.as_ref().expect("defaults initialised");
        let cube_array = cube.alt_views[1].expect("a cube has an array view");
        // Storage-capable images have identity views; the cube's main view
        // is its array view (a cube cannot be a storage view), so sampled
        // cube slots use a dedicated cube view made at init.
        let default_view = |dim: ImageDim, storage: bool| match dim {
            ImageDim::D2 => d2.view,
            ImageDim::D3 => d3.view,
            ImageDim::Cube if !storage => self.default_cube_view,
            ImageDim::Cube | ImageDim::D2Array => cube_array,
        };
        let n = self.image_slots as usize;
        // The key is built where the last one was: most draws find their set
        // and keep nothing.
        std::thread_local! {
            static KEY: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut key = None;
        let mut cache_epoch = None;
        if crate::desc_cache::enabled() {
            let found = KEY.with_borrow_mut(|k| {
                crate::desc_cache::key_into(b, n, k);
                let mut cache = self.set_cache.lock().unwrap_or_else(|e| e.into_inner());
                let found = cache.acquire(k);
                if found.is_none() {
                    cache_epoch = Some(cache.invalidation_epoch());
                    key = Some(Box::<[u64]>::from(k.as_slice()));
                }
                found
            });
            if let Some(set) = found {
                return Ok(set);
            }
        }
        let info = |view: vk::ImageView| {
            vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
        };
        let layouts = [self.set_layout];
        let allocate = || {
            let pool = self.desc_pool.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the pool lock serialises its use.
            unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(*pool)
                        .set_layouts(&layouts),
                )
            }
        };
        let exhausted = |r: &Result<Vec<vk::DescriptorSet>, vk::Result>| {
            matches!(
                r,
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL)
            )
        };
        let mut got = allocate();
        // Reap any completed async batches first so their descriptor sets can
        // be recycled without blocking the CPU.
        if exhausted(&got) {
            self.reap_completed_async_batches();
            if self.evict_unused_sets() {
                got = allocate();
            }
        }
        if exhausted(&got) && (self.batch_pending() || self.has_in_flight()) {
            self.flush_batch()?;
            self.evict_unused_sets();
            got = allocate();
        }
        let set = got?[0];
        let (addresses, at) = match &b.lookup {
            Some(l) => (l.buffer, l.offset),
            None => (self.empty_lookup()?.buffer(), 0),
        };
        let dyn_address = [vk::DescriptorBufferInfo::default()
            .buffer(addresses)
            .offset(at)
            .range(16)];
        let _pool = self.desc_pool.lock().unwrap_or_else(|e| e.into_inner());
        std::thread_local! {
            static DESC_SCRATCH: std::cell::RefCell<(
                Vec<Vec<vk::DescriptorImageInfo>>,
                Vec<vk::DescriptorImageInfo>,
                Vec<Vec<vk::DescriptorImageInfo>>,
                Vec<vk::WriteDescriptorSet<'static>>,
            )> = std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        }
        DESC_SCRATCH.with(|cell| {
            let (tex_bufs, samp_buf, stor_bufs, _) = &mut *cell.borrow_mut();
            let tex_dims = strata_shader::spirv::IMAGE_DIMS;
            if tex_bufs.len() != tex_dims.len() {
                tex_bufs.resize_with(tex_dims.len(), || Vec::with_capacity(n));
            }
            for (slot, &dim) in tex_dims.iter().enumerate() {
                let buf = &mut tex_bufs[slot];
                buf.clear();
                let def = info(default_view(dim, false));
                buf.resize(n, def);
                for &s in &b.tex_slots {
                    let i = s as usize;
                    if i >= n {
                        break;
                    }
                    if let Some(t) = b.textures[i]
                        && t.2 == dim
                    {
                        buf[i] = info(t.0);
                    }
                }
            }
            samp_buf.clear();
            let def_samp = vk::DescriptorImageInfo::default().sampler(self.default_sampler);
            samp_buf.resize(n, def_samp);
            for &s in &b.tex_slots {
                let i = s as usize;
                if i >= n {
                    break;
                }
                if let Some(samp) = b.textures[i].and_then(|t| t.1) {
                    samp_buf[i] = vk::DescriptorImageInfo::default().sampler(samp);
                }
            }
            let stor_dims = [ImageDim::D2, ImageDim::D3, ImageDim::D2Array];
            if stor_bufs.len() != stor_dims.len() {
                stor_bufs.resize_with(stor_dims.len(), || Vec::with_capacity(n));
            }
            for (slot, &dim) in stor_dims.iter().enumerate() {
                let buf = &mut stor_bufs[slot];
                buf.clear();
                let def = info(default_view(dim, true));
                buf.resize(n, def);
                for &s in &b.stor_slots {
                    let i = s as usize;
                    if i >= n {
                        break;
                    }
                    if let Some(t) = b.storage[i]
                        && t.1 == dim
                    {
                        buf[i] = info(t.0);
                    }
                }
            }
            let mut writes = Vec::with_capacity(2 + tex_dims.len() + stor_dims.len());
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(strata_shader::spirv::BINDING_SAMPLERS)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(samp_buf),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(strata_shader::spirv::BINDING_DYN_TABLE)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&dyn_address),
            );
            for (slot, &dim) in tex_dims.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(texture_binding(dim))
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&tex_bufs[slot]),
                );
            }
            for (slot, &dim) in stor_dims.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(storage_binding(dim))
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&stor_bufs[slot]),
                );
            }
            // SAFETY: forwarded from the caller; the pool lock serialises its use.
            unsafe {
                self.device.update_descriptor_sets(&writes, &[]);
            }
        });
        drop(_pool);
        if let (Some(key), Some(epoch)) = (key, cache_epoch) {
            let mut evicted = Vec::new();
            self.set_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert_if_current(epoch, key, set, &mut evicted);
            // SAFETY: evicted sets are unused.
            unsafe { self.free_sets_now(&evicted) };
        }
        Ok(set)
    }

    /// Frees cached sets no submission uses; whether there were any.
    fn evict_unused_sets(&self) -> bool {
        let mut idle = Vec::new();
        self.set_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evict_unused(&mut idle);
        // SAFETY: unused sets.
        unsafe { self.free_sets_now(&idle) };
        !idle.is_empty()
    }

    /// Drops cached sets naming any of these view or sampler handles, about
    /// to be destroyed; sets still in use are freed after their last use.
    pub(crate) fn forget_descriptors(&self, handles: &[u64]) {
        let mut free = Vec::new();
        self.set_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate(handles, &mut free);
        if let Some(shared) = &self.shared {
            shared.forget(&self.device, handles);
        }
        // SAFETY: the cache gives back only unused sets.
        unsafe { self.free_sets_now(&free) };
    }

    /// Cached set-0 sets.
    pub fn persistent_set_count(&self) -> usize {
        self.set_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// # Safety
    /// Distinct sets of this pool, unused.
    unsafe fn free_sets_now(&self, sets: &[vk::DescriptorSet]) {
        if sets.is_empty() {
            return;
        }
        let pool = self.desc_pool.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: forwarded from the caller; the pool lock serialises access.
        unsafe {
            let _ = self.device.free_descriptor_sets(*pool, sets);
        }
    }

    /// # Safety
    /// No submission still uses `set`.
    pub(crate) unsafe fn free_image_set(&self, set: vk::DescriptorSet) {
        if set == self.empty_image_set {
            return;
        }
        // A batched submission may still use it: freed when that is done.
        let Some(set) = self.keep_set_while_pending(set) else {
            return;
        };
        // SAFETY: forwarded from the caller.
        unsafe { self.free_completed_image_sets(&[set]) };
    }

    /// Releases descriptor-set acquisitions after their submissions complete.
    ///
    /// # Safety
    /// Each entry is one acquisition from this pool that completed or was
    /// never submitted. Cached sets can appear once per acquisition.
    pub(crate) unsafe fn free_completed_image_sets(&self, sets: &[vk::DescriptorSet]) {
        if sets.is_empty() {
            return;
        }
        // Cached sets only end a use (and may repeat); the rest are freed.
        let mut free = Vec::with_capacity(sets.len());
        self.set_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(sets, &mut free);
        // SAFETY: forwarded from the caller.
        unsafe { self.free_sets_now(&free) };
    }

    /// The device address of a zero-filled scratch buffer ([`NULL_BUFFER_BYTES`]) that game
    /// addresses Strata cannot translate are pointed at, made on the first call. A raw console
    /// address handed to the GPU is no device address: on AMD a shader reading it page-faults and
    /// the device is lost (runs 101, 104, 105). This is the null slot for raw addresses. Writes
    /// land there harmlessly.
    pub fn ensure_null_buffer(&self) -> Option<u64> {
        if let Some(&bda) = NULL_BUFFER_BDA.get() {
            return Some(bda);
        }
        let buf = self.alloc_bda_buffer(NULL_BUFFER_BYTES).ok()?;
        // SAFETY: host-visible, mapped for `size` bytes by `alloc_bda_buffer`.
        unsafe { std::ptr::write_bytes(buf.ptr, 0, buf.size as usize) };
        let bda = buf.bda;
        // Kept for the process's life: shaders may hold its address.
        std::mem::forget(buf);
        Some(*NULL_BUFFER_BDA.get_or_init(|| bda))
    }

    /// What a set without a looked-up table points at, made on first use.
    fn empty_lookup(&self) -> Result<&crate::shared_images::EmptyLookup, GpuError> {
        if let Some(t) = self.empty_lookup.get() {
            return Ok(t);
        }
        let _init = self
            .empty_lookup_init
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(t) = self.empty_lookup.get() {
            return Ok(t);
        }
        let made = crate::shared_images::EmptyLookup::new(self)?;
        Ok(self.empty_lookup.get_or_init(|| made))
    }

    /// The pipeline layout for a pipeline of these modules: with the shared
    /// image table where one reads it. The others keep the layout they always
    /// had, so what the driver compiled for them still counts.
    pub(crate) fn layout_of(&self, modules: &[&[u32]]) -> vk::PipelineLayout {
        match &self.shared {
            Some(s)
                if s.windows_layout != vk::PipelineLayout::null()
                    && modules
                        .iter()
                        .any(|m| strata_shader::scalar_reads::uses_windows(m)) =>
            {
                s.windows_layout
            }
            Some(s)
                if modules
                    .iter()
                    .any(|m| strata_shader::spirv::uses_shared_images(m)) =>
            {
                s.pipe_layout
            }
            _ => self.pipe_layout,
        }
    }

    /// Binds `set` as set 0 and the shared image table as set 1. A pipeline
    /// without set 1 ignores it, and either layout does for the push
    /// constants: the two agree on set 0 and the push constant range.
    ///
    /// # Safety
    /// `cmd` is being recorded and `set` is one of this runner's.
    pub(crate) unsafe fn bind_image_sets(
        &self,
        cmd: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        set: vk::DescriptorSet,
    ) {
        let (layout, sets, n) = match &self.shared {
            Some(s) if s.windows_layout != vk::PipelineLayout::null() => {
                (s.windows_layout, [set, s.set, s.windows.set], 3)
            }
            Some(s) => (s.pipe_layout, [set, s.set, s.set], 2),
            None => (self.pipe_layout, [set; 3], 1),
        };
        // SAFETY: forwarded from the caller.
        unsafe {
            self.device
                .cmd_bind_descriptor_sets(cmd, point, layout, 0, &sets[..n], &[]);
        }
    }

    pub fn alloc_bda_buffer(&self, size: u64) -> Result<BdaBuffer, GpuError> {
        const MAX_POOLED_SIZE: u64 = 32 * 1024 * 1024;
        if size <= MAX_POOLED_SIZE {
            self.reap_completed_async_batches();
            let max_fit = size.saturating_mul(2).max(256 * 1024);
            let mut pool = self.staging_pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((idx, _)) = pool
                .iter()
                .enumerate()
                .filter(|(_, (b, _))| b.0.size >= size && b.0.size <= max_fit)
                .min_by_key(|(_, (b, _))| b.0.size)
            {
                return Ok(pool.remove(idx).0.0);
            }
        }
        self.alloc_bda_buffer_with_usage(size, vk::BufferUsageFlags::empty())
    }

    /// A buffer the CPU reads GPU results from: in cached memory.
    /// [`Self::alloc_bda_buffer`]'s is write-combined, which the CPU reads
    /// tens of times slower. Give it back to [`Self::free_readback_buffer`].
    pub(crate) fn alloc_readback_buffer(&self, size: u64) -> Result<BdaBuffer, GpuError> {
        {
            let mut pool = self.cached_reads.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = (0..pool.len())
                .filter(|&i| pool[i].0.size >= size)
                .min_by_key(|&i| pool[i].0.size)
            {
                return Ok(pool.swap_remove(i).0);
            }
        }
        self.alloc_bda_buffer_in(
            size.max(256 * 1024),
            vk::BufferUsageFlags::empty(),
            crate::memory::MemoryTier::HostReadback,
        )
    }

    /// Keeps a read-back buffer for the next one, unless pending work may
    /// still write it (then it goes as any buffer does).
    pub(crate) fn free_readback_buffer(&self, buf: BdaBuffer) {
        const MOST: usize = 4;
        let Some(buf) = self.keep_buffer_while_pending(buf) else {
            return;
        };
        if buf.size <= Self::MAX_POOLED_SIZE {
            let mut pool = self.cached_reads.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MOST {
                pool.push(KeptBuffer(buf));
                return;
            }
        }
        self.bury(crate::bury::Grave::Buffer(buf));
    }

    /// What a buffer over imported title memory may be used as.
    pub(crate) fn host_import_usage(&self) -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | self.predicate_usage()
    }

    /// The usage a buffer needs to hold a `SetPredication` value the GPU
    /// reads (`VK_EXT_conditional_rendering`).
    fn predicate_usage(&self) -> vk::BufferUsageFlags {
        if self.conditional_rendering {
            vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT
        } else {
            vk::BufferUsageFlags::empty()
        }
    }

    pub(crate) fn alloc_bda_buffer_with_usage(
        &self,
        size: u64,
        extra_usage: vk::BufferUsageFlags,
    ) -> Result<BdaBuffer, GpuError> {
        self.alloc_bda_buffer_in(size, extra_usage, crate::memory::MemoryTier::HostUpload)
    }

    /// Memory for a small CPU-written buffer in the part of video memory the
    /// CPU sees, for when system memory is at its budget: title memory is
    /// imported there, and in run G291 it was full for a moment, so uploads had
    /// no buffer and their textures read as zeros with that window all but
    /// empty (26 of 231 MiB).
    pub(crate) fn window_memory(&self, req: &vk::MemoryRequirements) -> Option<vk::DeviceMemory> {
        const LARGEST: u64 = 4 << 20;
        if req.size > LARGEST {
            return None;
        }
        let kind = self.window_memory_type(req.memory_type_bits)?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(kind)
            .push_next(&mut flags);
        // SAFETY: a plain allocation of a type the buffer takes.
        unsafe { self.device.allocate_memory_counted(&info, None) }.ok()
    }

    fn window_memory_type(&self, type_bits: u32) -> Option<u32> {
        // SAFETY: a query of a live physical device.
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.pdev)
        };
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        (0..props.memory_type_count).find(|&i| {
            type_bits & (1 << i) != 0
                && props.memory_types[i as usize].property_flags.contains(want)
        })
    }

    fn alloc_bda_buffer_in(
        &self,
        size: u64,
        extra_usage: vk::BufferUsageFlags,
        tier: crate::memory::MemoryTier,
    ) -> Result<BdaBuffer, GpuError> {
        unsafe {
            let families = self.mirror_compute_families();
            let mut buf_ci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::INDEX_BUFFER
                        | vk::BufferUsageFlags::VERTEX_BUFFER
                        | vk::BufferUsageFlags::INDIRECT_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | self.predicate_usage()
                        | extra_usage,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            if let Some(families) = families.as_ref() {
                buf_ci = buf_ci
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(families);
            }

            let buffer = self.device.create_buffer(&buf_ci, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);

            let picked = self
                .tier_memory_type(tier, req.memory_type_bits, "alloc_bda_buffer")
                .and_then(|t| {
                    // Nothing here invalidates or flushes mapped ranges, and a
                    // freed buffer may end up in the upload pool.
                    let flags = self
                        .instance
                        .get_physical_device_memory_properties(self.pdev)
                        .memory_types[t as usize]
                        .property_flags;
                    if flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT) {
                        return Ok(t);
                    }
                    self.tier_memory_type(
                        crate::memory::MemoryTier::HostUpload,
                        req.memory_type_bits,
                        "alloc_bda_buffer",
                    )
                });
            let mem_type = match picked {
                Ok(t) => t,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };

            let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type)
                .push_next(&mut alloc_flags);
            let memory = match self
                .alloc_memory_with_retry(&alloc_ci, &mut || self.emergency_reclaim())
                .or_else(|e| self.window_memory(&req).ok_or(e))
            {
                Ok(memory) => memory,
                Err(error) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(error);
                }
            };
            let mapped = self
                .device
                .bind_buffer_memory(buffer, memory, 0)
                .and_then(|()| {
                    self.device
                        .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                });
            let ptr = match mapped {
                Ok(ptr) => ptr.cast(),
                Err(error) => {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory_counted(memory, None);
                    return Err(error.into());
                }
            };
            let bda = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));

            Ok(BdaBuffer {
                buffer,
                memory,
                bda,
                size,
                ptr,
                imported_host: false,
            })
        }
    }

    /// Zero-copy import of an existing CPU allocation (e.g. Windows `VirtualAlloc` /
    /// console `XMemVirtualAlloc`) directly into a 64-bit GPU BDA pointer via
    /// `VK_EXT_external_memory_host`.
    ///
    /// # Safety
    /// `host_ptr` must be valid for `size` bytes, aligned to `min_host_pointer_alignment`,
    /// and remain allocated until `free_bda_buffer` is called.
    pub unsafe fn import_host_bda_buffer(
        &self,
        host_ptr: *mut u8,
        size: u64,
    ) -> Result<BdaBuffer, GpuError> {
        let ext = self.ext_host_mem.as_ref().ok_or(GpuError::NoDevice)?;
        // Pages left read-only by a watch are opened first: a driver may
        // refuse to pin them for the GPU's writes.
        if let Some(open) = BEFORE_HOST_IMPORT.get() {
            open(host_ptr as u64, size);
        }
        let align = self.min_host_pointer_alignment.max(1);
        if !valid_host_import_range(host_ptr as usize, size, align, 0) {
            return Err(GpuError::HostMemory);
        }
        crate::gpu_stall::note(format!(
            "imported {size:#x} bytes at {:#x}",
            host_ptr as u64
        ));
        unsafe {
            let mut ext_buf_ci = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let compute_families = self
                .async_compute_queue
                .map(|(family, _)| [self.queue_family, family]);
            let mut buf_ci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(self.host_import_usage())
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .push_next(&mut ext_buf_ci);
            if let Some(families) = compute_families.as_ref() {
                buf_ci = buf_ci
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(families);
            }

            let buffer = self.device.create_buffer(&buf_ci, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);

            let mut ptr_props = vk::MemoryHostPointerPropertiesEXT::default();
            if let Err(error) = (ext.fp().get_memory_host_pointer_properties_ext)(
                self.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host_ptr as *const std::ffi::c_void,
                &mut ptr_props,
            )
            .result()
            {
                self.device.destroy_buffer(buffer, None);
                return Err(error.into());
            }

            let valid_bits = req.memory_type_bits & ptr_props.memory_type_bits;
            let mem_type = match self.tier_memory_type(
                crate::memory::MemoryTier::HostUpload,
                valid_bits,
                "import_host_pointer",
            ) {
                Ok(t) => t,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };

            // Vulkan may require more backing memory than the buffer size.
            // The caller only guarantees `size` bytes, so do not import beyond it.
            if !valid_host_import_range(host_ptr as usize, size, align, req.size) {
                self.device.destroy_buffer(buffer, None);
                return Err(GpuError::HostMemory);
            }
            let alloc_size = size;

            let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
                .host_pointer(host_ptr as *mut std::ffi::c_void);
            let alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(alloc_size)
                .memory_type_index(mem_type)
                .push_next(&mut alloc_flags)
                .push_next(&mut import_info);

            let memory = match self.alloc_memory_with_retry(&alloc_ci, &mut || {
                self.emergency_reclaim();
            }) {
                Ok(memory) => memory,
                Err(error) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(error);
                }
            };
            if let Err(error) = self.device.bind_buffer_memory(buffer, memory, 0) {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory_counted(memory, None);
                return Err(error.into());
            }

            let bda = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));

            Ok(BdaBuffer {
                buffer,
                memory,
                bda,
                size,
                ptr: host_ptr,
                imported_host: true,
            })
        }
    }

    /// The largest `DEVICE_LOCAL | HOST_VISIBLE` heap (resizable BAR when it
    /// is more than the legacy 256 MiB window), if any: Tier 0 of the UMA.
    pub fn rebar_heap_bytes(&self) -> Option<u64> {
        unsafe {
            let mp = self
                .instance
                .get_physical_device_memory_properties(self.pdev);
            let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            (0..mp.memory_type_count as usize)
                .filter(|&i| mp.memory_types[i].property_flags.contains(want))
                .map(|i| mp.memory_heaps[mp.memory_types[i].heap_index as usize].size)
                .max()
                .filter(|&b| b > 256 << 20)
        }
    }

    /// Tier 0 (ReBAR Direct): Allocate a persistently mapped `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`
    /// BDA buffer in the resizable BAR heap for zero-copy CPU writes at native GDDR6 GPU read speed.
    pub fn alloc_rebar_bda_buffer(&self, size: u64) -> Result<BdaBuffer, GpuError> {
        self.alloc_mapped_vram(size, 256 << 20)
    }

    /// A small buffer the host writes and shaders read all the time: in the
    /// mapped part of GPU memory, however small it is (256 MiB without
    /// resizable BAR), else in host memory.
    pub(crate) fn alloc_small_mapped(&self, size: u64) -> Result<BdaBuffer, GpuError> {
        self.alloc_mapped_vram(size, 0)
            .or_else(|_| self.alloc_bda_buffer_with_usage(size, vk::BufferUsageFlags::empty()))
    }

    /// A mapped `DEVICE_LOCAL` buffer from a heap larger than `min_heap`.
    fn alloc_mapped_vram(&self, size: u64, min_heap: u64) -> Result<BdaBuffer, GpuError> {
        unsafe {
            let families = self.mirror_compute_families();
            let mut buf_ci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::INDEX_BUFFER
                        | vk::BufferUsageFlags::VERTEX_BUFFER
                        | vk::BufferUsageFlags::INDIRECT_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | self.predicate_usage(),
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            if let Some(families) = families.as_ref() {
                buf_ci = buf_ci
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(families);
            }

            let buffer = self.device.create_buffer(&buf_ci, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mp = self
                .instance
                .get_physical_device_memory_properties(self.pdev);
            let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem_type = (0..mp.memory_type_count)
                .find(|&i| {
                    (req.memory_type_bits & (1u32 << i)) != 0
                        && mp.memory_types[i as usize].property_flags.contains(want)
                        && mp.memory_heaps[mp.memory_types[i as usize].heap_index as usize].size
                            > min_heap
                })
                .ok_or_else(|| {
                    self.device.destroy_buffer(buffer, None);
                    GpuError::HostMemory
                })?;

            let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type)
                .push_next(&mut alloc_flags);
            let memory = match self.alloc_memory_with_retry(&alloc_ci, &mut || {
                self.emergency_reclaim();
            }) {
                Ok(memory) => memory,
                Err(error) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(error);
                }
            };
            let mapped = self
                .device
                .bind_buffer_memory(buffer, memory, 0)
                .and_then(|()| {
                    self.device
                        .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                });
            let ptr = match mapped {
                Ok(ptr) => ptr.cast(),
                Err(error) => {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory_counted(memory, None);
                    return Err(error.into());
                }
            };
            let bda = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));

            Ok(BdaBuffer {
                buffer,
                memory,
                bda,
                size,
                ptr,
                imported_host: false,
            })
        }
    }

    /// Tier 2: Allocate a `DEVICE_LOCAL` GDDR6 BDA buffer and upload `initial_bytes` via GPU copy.
    pub fn alloc_vram_bda_buffer(
        &self,
        size: u64,
        initial_bytes: &[u8],
    ) -> Result<BdaBuffer, GpuError> {
        unsafe {
            let families = self.mirror_compute_families();
            let mut buf_ci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::INDEX_BUFFER
                        | vk::BufferUsageFlags::VERTEX_BUFFER
                        | vk::BufferUsageFlags::INDIRECT_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | self.predicate_usage(),
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            if let Some(families) = families.as_ref() {
                buf_ci = buf_ci
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(families);
            }

            let buffer = self.device.create_buffer(&buf_ci, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);

            let mem_type = match self.tier_memory_type(
                crate::memory::MemoryTier::VramMirror,
                req.memory_type_bits,
                "alloc_vram_bda_buffer",
            ) {
                Ok(t) => t,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };

            let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            // Mirrors are read every frame: keep them resident over
            // default-priority allocations when VRAM runs short.
            let mut priority =
                vk::MemoryPriorityAllocateInfoEXT::default().priority(VRAM_MIRROR_PRIORITY);
            let mut alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type)
                .push_next(&mut alloc_flags);
            if self.optional.memory_priority {
                alloc_ci = alloc_ci.push_next(&mut priority);
            }
            let memory = self.alloc_memory_with_retry(&alloc_ci, &mut || {
                self.emergency_reclaim();
            })?;
            self.device.bind_buffer_memory(buffer, memory, 0)?;

            // Upload initial bytes through a short-lived staging buffer
            if !initial_bytes.is_empty() {
                let stage_ci = vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                let stage_buf = self.device.create_buffer(&stage_ci, None)?;
                let stage_req = self.device.get_buffer_memory_requirements(stage_buf);
                let stage_mem_type = self.tier_memory_type(
                    crate::memory::MemoryTier::HostUpload,
                    stage_req.memory_type_bits,
                    "vram_bda_stage",
                )?;
                let stage_mem = self.device.allocate_memory_counted(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(stage_req.size)
                        .memory_type_index(stage_mem_type),
                    None,
                )?;
                self.device.bind_buffer_memory(stage_buf, stage_mem, 0)?;
                let stage_ptr =
                    self.device
                        .map_memory(stage_mem, 0, size, vk::MemoryMapFlags::empty())?
                        as *mut u8;
                std::ptr::copy_nonoverlapping(
                    initial_bytes.as_ptr(),
                    stage_ptr,
                    initial_bytes.len(),
                );
                self.device.unmap_memory(stage_mem);

                let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
                let cmd = self.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )?[0];
                self.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let region = [vk::BufferCopy::default().size(initial_bytes.len() as u64)];
                self.device.cmd_copy_buffer(cmd, stage_buf, buffer, &region);
                self.device.end_command_buffer(cmd)?;

                let result = self.submit_and_wait(cmd);
                self.device.destroy_buffer(stage_buf, None);
                self.device.free_memory_counted(stage_mem, None);
                result?;
            }

            let bda = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Ok(BdaBuffer {
                buffer,
                memory,
                bda,
                size,
                ptr: std::ptr::null_mut(),
                imported_host: true, // not mapped -> skip vkUnmapMemory
            })
        }
    }

    /// No-API `VK_KHR_dynamic_rendering` live test: renders a vertex-less Slang
    /// fullscreen triangle (`present_blit.slang`) with ZERO `VkRenderPass`, ZERO
    /// `VkFramebuffer`, and ZERO vertex buffers, reading RGBA8 pixels from a 64-bit
    /// BDA pointer and returning the rendered top-left pixel RGBA8.
    pub fn render_no_api_present_blit(
        &self,
        vs_words: &[u32],
        fs_words: &[u32],
        src_rgba8_bda: u64,
        width: u32,
        height: u32,
        exposure: f32,
    ) -> Result<[u8; 4], GpuError> {
        unsafe {
            // 1. Create RGBA8 color target image + view
            let img_ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let img = self.device.create_image(&img_ci, None)?;
            let req = self.device.get_image_memory_requirements(img);
            let mem_type = self.tier_memory_type(
                crate::memory::MemoryTier::VramMirror,
                req.memory_type_bits,
                "present_blit_target",
            )?;
            let img_mem = self.device.allocate_memory_counted(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )?;
            self.device.bind_image_memory(img, img_mem, 0)?;

            let blit_range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            crate::images::validate_image_view_bounds(
                1,
                1,
                1,
                vk::ImageViewType::TYPE_2D,
                blit_range,
                0,
                0,
            )?;
            let view = self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(blit_range),
                None,
            )?;

            // 2. Build No-API graphics pipeline using VK_KHR_dynamic_rendering (NO RenderPass!)
            let vs_mod = self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(vs_words),
                None,
            )?;
            let fs_mod = self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(fs_words),
                None,
            )?;
            let vs_name = CString::new("main_vs").unwrap();
            let fs_name = CString::new("main_fs").unwrap();
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vs_mod)
                    .name(&vs_name),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fs_mod)
                    .name(&fs_name),
            ];

            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default(); // ZERO vertex inputs!
            let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let scissor = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            }];
            let vp_state = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewport)
                .scissors(&scissor);
            let rast = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend_att = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);

            let color_fmts = [vk::Format::R8G8B8A8_UNORM];
            let mut dyn_info =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmts);

            let pipe_ci = [vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_asm)
                .viewport_state(&vp_state)
                .rasterization_state(&rast)
                .multisample_state(&ms)
                .color_blend_state(&blend)
                .layout(self.pipe_layout)
                .push_next(&mut dyn_info)];
            let _in_flight = crate::pipeline_in_flight::PipelineInFlightGuard::enter(
                crate::pipeline_in_flight::PipelineKind::Graphics,
                stages.len() as u32,
                0,
                0,
            );
            crate::pipeline_usage::note_compiled();
            let pipeline = self
                .device
                .create_graphics_pipelines(self.pipeline_cache, &pipe_ci, None)
                .map_err(|(_, e)| e)?[0];

            // 3. Readback buffer (1 pixel = 4 bytes, padded to 256)
            let readback = self.alloc_bda_buffer(256)?;

            // 4. Record dynamic rendering pass + copy pixel (0,0) to readback
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            let to_att = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(img)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_att),
            );

            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                })];
            let render_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                })
                .layer_count(1)
                .color_attachments(&att);

            self.device.cmd_begin_rendering(cmd, &render_info);
            self.last_bound_pipeline
                .store(vk::Handle::as_raw(pipeline), Ordering::Relaxed);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);

            let mut pc = Vec::with_capacity(20);
            pc.extend_from_slice(&src_rgba8_bda.to_le_bytes());
            pc.extend_from_slice(&width.to_le_bytes());
            pc.extend_from_slice(&height.to_le_bytes());
            pc.extend_from_slice(&exposure.to_le_bytes());
            self.device
                .cmd_push_constants(cmd, self.pipe_layout, PUSH_STAGES, 0, &pc);
            self.device.cmd_draw(cmd, 3, 1, 0, 0); // Fullscreen triangle (ZERO vertex buffers!)
            self.device.cmd_end_rendering(cmd);

            let to_src = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(img)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_src),
            );

            let copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                })];
            self.device.cmd_copy_image_to_buffer(
                cmd,
                img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &copy,
            );
            self.device.end_command_buffer(cmd)?;

            let pixel = self
                .submit_and_wait(cmd)
                .map(|()| readback.as_slice::<u8>(4).try_into().unwrap());
            self.free_bda_buffer(readback);
            self.device.destroy_pipeline(pipeline, None);
            self.device.destroy_shader_module(vs_mod, None);
            self.device.destroy_shader_module(fs_mod, None);
            self.device.destroy_image_view(view, None);
            self.device.destroy_image(img, None);
            self.device.free_memory_counted(img_mem, None);

            pixel
        }
    }

    pub fn free_bda_buffer(&self, buf: BdaBuffer) {
        // A pending batch or in-flight async submission may still use it:
        // freed once that GPU work finishes.
        if let Some(buf) = self.keep_buffer_while_pending(buf) {
            self.bury(crate::bury::Grave::Buffer(buf));
        }
    }

    /// The largest buffer `staging_pool` keeps.
    pub(crate) const MAX_POOLED_SIZE: u64 = 32 * 1024 * 1024;

    /// Keeps an idle host buffer for reuse, freeing the longest held ones
    /// over budget. Turning the new one away instead left a full pool holding
    /// sizes no upload asked for, and every upload allocated and freed (run
    /// G272).
    ///
    /// While textures stream in, a frame's uploads hold more than the pool
    /// keeps in quiet times: it grows to `MOST`, and shrinks to `QUIET` as
    /// buffers lie idle.
    pub(crate) fn pool_idle_buffer(&self, buf: BdaBuffer) {
        const QUIET: (usize, u64) = (64, 64 << 20);
        // Most uploads are small: at 256 buffers a busy frame's thousands
        // each waited for the driver to make memory and to take it back, a
        // third of the replay thread's time (run G301).
        const MOST: (usize, u64) = (4096, 256 << 20);
        const IDLE: std::time::Duration = std::time::Duration::from_secs(10);
        let over =
            |n: usize, bytes: u64, (most, most_bytes): (usize, u64)| n > most || bytes > most_bytes;
        let mut out = Vec::new();
        {
            let mut pool = self.staging_pool.lock().unwrap_or_else(|e| e.into_inner());
            let mut total_bytes: u64 = pool.iter().map(|(b, _)| b.0.size).sum();
            total_bytes += buf.size;
            pool.push((KeptBuffer(buf), std::time::Instant::now()));
            while over(pool.len(), total_bytes, MOST)
                || over(pool.len(), total_bytes, QUIET) && pool[0].1.elapsed() > IDLE
            {
                let old = pool.remove(0).0.0;
                total_bytes -= old.size;
                out.push(old);
            }
        }
        // Pooled buffers are idle: nothing to wait for.
        for old in out {
            self.destroy_bda_buffer_now(old);
        }
    }

    pub(crate) fn destroy_bda_buffer_now(&self, buf: BdaBuffer) {
        if buf.imported_host {
            crate::gpu_stall::note(format!("dropped an import of {:#x} bytes", buf.size));
        }
        unsafe {
            if !buf.imported_host && !buf.ptr.is_null() {
                self.device.unmap_memory(buf.memory);
            }
            self.device.destroy_buffer(buf.buffer, None);
            self.device.free_memory_counted(buf.memory, None);
        }
    }

    /// Dispatch a SPIR-V 1.6 compute shader with raw push constants and wait for completion.
    pub fn dispatch_spirv(
        &self,
        spirv_words: &[u32],
        push_bytes: &[u8],
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        self.dispatch_spirv_with_subgroup_size(spirv_words, push_bytes, groups, None)
    }

    /// Dispatch an image-free shader using coherent imported host memory.
    /// Each dedicated-queue dispatch is fenced before returning to the host.
    ///
    /// # Safety
    /// The shader may access only live BDA spans imported by this runner,
    /// each exclusively owned by the caller for this dispatch. Prior writes
    /// from a different queue need a host-visible dependency before use.
    pub unsafe fn dispatch_imported_host_compute(
        &self,
        spirv_words: &[u32],
        push_bytes: &[u8],
        groups: [u32; 3],
        dedicated: bool,
    ) -> Result<(), GpuError> {
        if !dedicated || self.async_compute_queue.is_none() {
            return self.dispatch_spirv(spirv_words, push_bytes, groups);
        }
        self.dispatch_dedicated_bda_batch(spirv_words, [(push_bytes, groups)])
    }

    fn mirror_compute_families(&self) -> Option<[u32; 2]> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.async_compute_queue
            .filter(|_| {
                *ENABLED.get_or_init(|| {
                    crate::envx::var("STRATA_ASYNC_MIRROR_DIFF").is_ok_and(|v| v == "1")
                })
            })
            .map(|(family, _)| [self.queue_family, family])
    }

    /// Schedule a mirror diff on dedicated compute when its allocations were
    /// created for both families. The CPU waits once, after the graphics acquire.
    pub(crate) fn dispatch_mirror_diff_batch<'a>(
        &self,
        spirv_words: &[u32],
        dispatches: impl IntoIterator<Item = (&'a [u8], [u32; 3])>,
    ) -> Result<(), GpuError> {
        if self.mirror_compute_families().is_some() {
            self.dispatch_dedicated_bda_batch(spirv_words, dispatches)
        } else {
            self.dispatch_bda_batch(spirv_words, dispatches)
        }
    }

    fn dispatch_dedicated_bda_batch<'a>(
        &self,
        spirv_words: &[u32],
        dispatches: impl IntoIterator<Item = (&'a [u8], [u32; 3])>,
    ) -> Result<(), GpuError> {
        let dispatches = self.validate_dispatch_batch(dispatches)?;
        let (family, queue) = self.async_compute_queue.expect("dedicated queue checked");
        let pipeline = self.pipeline_for(spirv_words, None)?;
        let pool = unsafe {
            self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )?
        };
        let result = unsafe {
            (|| -> Result<(), GpuError> {
                let [cmd] = self.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )?[..] else {
                    unreachable!("one Vulkan command buffer requested")
                };
                self.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let host_writes = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::HOST)
                    .src_access_mask(vk::AccessFlags2::HOST_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ
                            | vk::AccessFlags2::UNIFORM_READ
                            | vk::AccessFlags2::SHADER_WRITE,
                    )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&host_writes),
                );
                self.last_bound_pipeline
                    .store(vk::Handle::as_raw(pipeline), Ordering::Relaxed);
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                for (push_bytes, groups) in dispatches {
                    if !push_bytes.is_empty() {
                        self.device.cmd_push_constants(
                            cmd,
                            self.pipe_layout,
                            PUSH_STAGES,
                            0,
                            push_bytes,
                        );
                    }
                    if !groups.contains(&0) {
                        let seq = self.begin_work(cmd, pipeline, "dispatch");
                        if let Some(q) = seq {
                            crate::pipeline_refused::work::note_groups(q, groups);
                        }
                        self.device
                            .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                        self.end_work(cmd, seq);
                    }
                    let next_dispatch = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(
                            vk::AccessFlags2::SHADER_READ
                                | vk::AccessFlags2::UNIFORM_READ
                                | vk::AccessFlags2::SHADER_WRITE,
                        )];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&next_dispatch),
                    );
                }
                let cpu_read = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&cpu_read),
                );
                self.device.end_command_buffer(cmd)?;
                self.submit_compute_handoff(queue, cmd)
            })()
        };
        unsafe { self.device.destroy_command_pool(pool, None) };
        result
    }

    fn submit_compute_handoff(
        &self,
        compute: vk::Queue,
        cmd: vk::CommandBuffer,
    ) -> Result<(), GpuError> {
        // Work batched on this thread goes to the queue first.
        let _ = self.flush_batch();
        let _queue = self.lock_queue();
        if self.is_device_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST.into());
        }
        let dev = &self.device;
        unsafe {
            let semaphore = vk::SemaphoreCreateInfo::default();
            let ready = dev.create_semaphore(&semaphore, None)?;
            let done = match dev.create_semaphore(&semaphore, None) {
                Ok(done) => done,
                Err(error) => {
                    dev.destroy_semaphore(ready, None);
                    return Err(error.into());
                }
            };
            let result = (|| -> Result<(), vk::Result> {
                let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
                let ready = [ready];
                let done = [done];
                let all = [vk::PipelineStageFlags::ALL_COMMANDS];
                let commands = [cmd];
                let start = [vk::SubmitInfo::default().signal_semaphores(&ready)];
                let work = [vk::SubmitInfo::default()
                    .wait_semaphores(&ready)
                    .wait_dst_stage_mask(&all)
                    .command_buffers(&commands)
                    .signal_semaphores(&done)];
                let finish = [vk::SubmitInfo::default()
                    .wait_semaphores(&done)
                    .wait_dst_stage_mask(&all)];
                let submitted = dev
                    .queue_submit(self.queue, &start, vk::Fence::null())
                    .and_then(|()| dev.queue_submit(compute, &work, vk::Fence::null()))
                    .and_then(|()| dev.queue_submit(self.queue, &finish, fence));
                if submitted == Err(vk::Result::ERROR_DEVICE_LOST) {
                    self.log_device_fault();
                }
                let result = match submitted {
                    Ok(()) => self.wait_submitted_fence(self.queue, fence),
                    Err(error) => {
                        // Earlier submissions may still reference the semaphores
                        // or command pool. Drain both queues before releasing them.
                        for queue in [compute, self.queue] {
                            let _ = self.drain_queue_idle(queue);
                        }
                        Err(error)
                    }
                };
                dev.destroy_fence(fence, None);
                result
            })();
            dev.destroy_semaphore(done, None);
            dev.destroy_semaphore(ready, None);
            Ok(result?)
        }
    }

    /// Dispatch a SPIR-V 1.6 compute shader, optionally requesting a specific hardware
    /// subgroup size (e.g. 32 or 64) when `subgroupSizeControl` is supported.
    ///
    /// Group counts beyond the adapter limits require shader-aware tiling
    /// that preserves logical workgroup IDs.
    pub fn dispatch_spirv_with_subgroup_size(
        &self,
        spirv_words: &[u32],
        push_bytes: &[u8],
        groups: [u32; 3],
        required_subgroup_size: Option<u32>,
    ) -> Result<(), GpuError> {
        self.dispatch_spirv_bound(
            spirv_words,
            push_bytes,
            groups,
            required_subgroup_size,
            &Default::default(),
        )
    }

    /// As [`Self::dispatch_spirv_with_subgroup_size`], with images bound in set 0.
    pub fn dispatch_spirv_bound(
        &self,
        spirv_words: &[u32],
        push_bytes: &[u8],
        groups: [u32; 3],
        required_subgroup_size: Option<u32>,
        images: &crate::images::ImageBindings,
    ) -> Result<(), GpuError> {
        self.validate_dispatch_groups(groups)?;
        let mut pushed = [(push_bytes, groups)];
        let paired = required_subgroup_size
            .is_none()
            .then(|| self.paired(spirv_hash(spirv_words), spirv_words, &mut pushed))
            .flatten();
        let [(push_bytes, groups)] = pushed;
        let pipeline = match paired {
            Some(p) => p,
            None => self.pipeline_for(spirv_words, required_subgroup_size)?,
        };
        // SAFETY: freed below, after the submission is waited on.
        let set = unsafe { self.image_set(images)? };
        let result = unsafe { self.dispatch_recorded(pipeline, set, [(push_bytes, groups)]) };
        unsafe { self.free_image_set(set) };
        result
    }

    /// Runs independent dispatches of an internal BDA shader in one submission.
    pub(crate) fn dispatch_bda_batch<'a>(
        &self,
        spirv_words: &[u32],
        dispatches: impl IntoIterator<Item = (&'a [u8], [u32; 3])>,
    ) -> Result<(), GpuError> {
        let dispatches = self.validate_dispatch_batch(dispatches)?;
        let pipeline = self.pipeline_for(spirv_words, None)?;
        let set = unsafe { self.image_set(&Default::default())? };
        let result = unsafe { self.dispatch_recorded(pipeline, set, dispatches) };
        unsafe { self.free_image_set(set) };
        result
    }

    fn validate_dispatch_groups(&self, groups: [u32; 3]) -> Result<(), GpuError> {
        let limits = self.max_workgroup_count;
        // Zero-sized dispatches record no Vulkan command.
        if !groups.contains(&0)
            && groups
                .iter()
                .zip(limits)
                .any(|(&count, limit)| count > limit)
        {
            return Err(GpuError::DispatchGroups { groups, limits });
        }
        Ok(())
    }

    fn validate_dispatch_batch<'a>(
        &self,
        dispatches: impl IntoIterator<Item = (&'a [u8], [u32; 3])>,
    ) -> Result<Vec<(&'a [u8], [u32; 3])>, GpuError> {
        dispatches
            .into_iter()
            .map(|(push, groups)| {
                self.validate_dispatch_groups(groups)?;
                Ok((push, groups))
            })
            .collect()
    }

    /// Records several command lists of image-free compute dispatches into
    /// command buffers on worker threads (one transient pool per worker) and
    /// submits them in list order in one submission.
    ///
    /// Each dispatch is fenced from the one before it with a full
    /// compute-to-compute memory barrier, and the first one waits on every
    /// earlier write (including host writes), so the GPU sees the same
    /// ordering the serial one-dispatch-per-submission path gives.
    /// Pipelines are resolved serially first: creating one can itself
    /// dispatch (the BMA table).
    pub fn dispatch_lists_parallel(&self, lists: &[Vec<ListDispatch<'_>>]) -> Result<(), GpuError> {
        self.try_dispatch_lists_parallel(lists).map_err(Into::into)
    }

    /// Reports whether an error happened before the batch reached the queue.
    pub fn try_dispatch_lists_parallel(
        &self,
        lists: &[Vec<ListDispatch<'_>>],
    ) -> Result<(), ParallelDispatchError> {
        for d in lists.iter().flatten() {
            self.validate_dispatch_groups(d.groups)?;
        }
        let mut resolved = Vec::with_capacity(lists.len());
        for list in lists {
            let mut out = Vec::with_capacity(list.len());
            for d in list {
                out.push((self.pipeline_for(d.spirv, None)?, d.push, d.groups));
            }
            resolved.push(out);
        }
        if resolved.iter().all(Vec::is_empty) {
            return Ok(());
        }
        // SAFETY: freed below, after the submission is waited on.
        let set = unsafe { self.image_set(&Default::default())? };
        let result = self.record_and_submit_independent(&resolved, |dev, cmd, list| unsafe {
            let full = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                )
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::UNIFORM_READ
                        | vk::AccessFlags2::SHADER_WRITE,
                )];
            let mut bound = None;
            let follow = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::UNIFORM_READ
                        | vk::AccessFlags2::SHADER_WRITE,
                )];
            for &(pipeline, push, groups) in list {
                let barriers = if bound.is_some() { &follow } else { &full };
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(barriers),
                );
                if bound != Some(pipeline) {
                    self.last_bound_pipeline
                        .store(vk::Handle::as_raw(pipeline), Ordering::Relaxed);
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    self.bind_image_sets(cmd, vk::PipelineBindPoint::COMPUTE, set);
                    bound = Some(pipeline);
                }
                if !push.is_empty() {
                    dev.cmd_push_constants(cmd, self.pipe_layout, PUSH_STAGES, 0, push);
                }
                if !groups.contains(&0) {
                    let seq = self.begin_work(cmd, pipeline, "dispatch");
                    if let Some(q) = seq {
                        crate::pipeline_refused::work::note_groups(q, groups);
                    }
                    dev.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                    self.end_work(cmd, seq);
                }
            }
            let host_read = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
                )
                .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ)];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&host_read),
            );
        });
        unsafe { self.free_image_set(set) };
        result
    }

    /// # Safety
    /// `set` stays valid until this returns.
    /// Every group count must pass `validate_dispatch_groups`.
    unsafe fn dispatch_recorded<'a>(
        &self,
        pipeline: vk::Pipeline,
        set: vk::DescriptorSet,
        dispatches: impl IntoIterator<Item = (&'a [u8], [u32; 3])>,
    ) -> Result<(), GpuError> {
        let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut dispatches = Some(dispatches);
        let recorded = unsafe {
            self.record_compute_in_batch(
                pipeline,
                set,
                |dev, cmd, already_bound, prev_was_compute, need_barrier| {
                    if need_barrier {
                        let (src_stage, src_access) = if prev_was_compute {
                            (
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_WRITE,
                            )
                        } else {
                            (
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_WRITE,
                            )
                        };
                        let prior_writes = [vk::MemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(
                                vk::AccessFlags2::SHADER_READ
                                    | vk::AccessFlags2::UNIFORM_READ
                                    | vk::AccessFlags2::SHADER_WRITE,
                            )];
                        dev.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().memory_barriers(&prior_writes),
                        );
                    }
                    if !already_bound {
                        self.last_bound_pipeline
                            .store(vk::Handle::as_raw(pipeline), Ordering::Relaxed);
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                        self.bind_image_sets(cmd, vk::PipelineBindPoint::COMPUTE, set);
                    }
                    for (push_bytes, groups) in dispatches.take().unwrap() {
                        if !push_bytes.is_empty() {
                            dev.cmd_push_constants(
                                cmd,
                                self.pipe_layout,
                                PUSH_STAGES,
                                0,
                                push_bytes,
                            );
                        }
                        if !groups.contains(&0) {
                            let seq = self.begin_work(cmd, pipeline, "dispatch");
                            if let Some(q) = seq {
                                crate::pipeline_refused::work::note_groups(q, groups);
                            }
                            dev.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                            self.end_work(cmd, seq);
                        }
                    }
                },
            )?
        };
        if recorded {
            return Ok(());
        }
        let dispatches = dispatches.unwrap();
        unsafe {
            self.record_or_submit(None, |dev, cmd| {
                let batched = crate::batch::in_title_work();
                let (src_stage, src_access) = if batched {
                    (
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        vk::AccessFlags2::MEMORY_WRITE,
                    )
                } else {
                    (
                        vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                        vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE,
                    )
                };
                let prior_writes = [vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ
                            | vk::AccessFlags2::UNIFORM_READ
                            | vk::AccessFlags2::SHADER_WRITE,
                    )];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&prior_writes),
                );
                self.last_bound_pipeline
                    .store(vk::Handle::as_raw(pipeline), Ordering::Relaxed);
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.bind_image_sets(cmd, vk::PipelineBindPoint::COMPUTE, set);
                for (push_bytes, groups) in dispatches {
                    if !push_bytes.is_empty() {
                        dev.cmd_push_constants(cmd, self.pipe_layout, PUSH_STAGES, 0, push_bytes);
                    }
                    if !groups.contains(&0) {
                        let seq = self.begin_work(cmd, pipeline, "dispatch");
                        if let Some(q) = seq {
                            crate::pipeline_refused::work::note_groups(q, groups);
                        }
                        dev.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                        self.end_work(cmd, seq);
                    }
                }
                if !crate::batch::in_title_work() {
                    let host_read = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
                        )
                        .dst_access_mask(
                            vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ,
                        )];
                    dev.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&host_read),
                    );
                }
            })
        }
    }

    /// The compute pipeline for `spirv_words`, created once and kept.
    ///
    /// One the driver has not built yet is built on its own thread; the
    /// caller waits a little for it (most take milliseconds) and otherwise
    /// gets an error and skips its dispatch, so one that takes minutes (a
    /// title's largest shaders) does not stop the frame. Pre-warming builds
    /// on its own thread already and waits ([`Self::warm`]).
    /// Dispatches a batch of `(push_constants, groups)` under one pre-hashed
    /// compute pipeline, one descriptor set, and one pre/post barrier pair.
    /// Dispatches one of Strata's own internal BDA-only compute passes,
    /// building its pipeline synchronously on this thread so it is never
    /// skipped by the background compilation queue.
    pub fn dispatch_internal_spirv(
        &self,
        spirv_words: &[u32],
        push_bytes: &[u8],
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        self.validate_dispatch_groups(groups)?;
        let pipeline = self.pipeline_for_now(spirv_words, None)?;
        // SAFETY: `empty_image_set` is permanently owned by `self` and valid for
        // the lifetime of the runner (no per-dispatch descriptor-set alloc/free).
        unsafe { self.dispatch_recorded(pipeline, self.empty_image_set, [(push_bytes, groups)]) }
    }

    /// [`Self::dispatch_internal_spirv`] with the shader's [`spirv_hash`]
    /// computed once by the caller: hashing the words at every dispatch
    /// was 7.6% of the replay thread (run G90, the indirect clamp).
    pub fn dispatch_internal_spirv_hashed(
        &self,
        hash: u64,
        spirv_words: &[u32],
        push_bytes: &[u8],
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        self.validate_dispatch_groups(groups)?;
        let cached = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(hash, 0))
            .map(|&(_, p)| p);
        let pipeline = match cached {
            Some(p) => p,
            // Made now, as `dispatch_internal_spirv` does (never deferred).
            None => self.pipeline_for_now(spirv_words, None)?,
        };
        // SAFETY: as in `dispatch_internal_spirv`.
        unsafe { self.dispatch_recorded(pipeline, self.empty_image_set, [(push_bytes, groups)]) }
    }

    pub fn dispatch_spirv_bound_batch(
        &self,
        hash: u64,
        spirv_words: &[u32],
        dispatches: &[(&[u8], [u32; 3])],
        bindings: &crate::images::ImageBindings,
    ) -> Result<(), GpuError> {
        if dispatches.is_empty() {
            return Ok(());
        }
        for &(_, groups) in dispatches {
            self.validate_dispatch_groups(groups)?;
        }
        self.last_bound_shader_hash.store(hash, Ordering::Relaxed);
        let marked = self.marked_variant(hash);
        let (hash, spirv_words) = match marked.as_deref() {
            Some((hash, words)) => (*hash, &words[..]),
            None => (hash, spirv_words),
        };
        if dispatches.len() == 1 {
            let mut one = [dispatches[0]];
            let pipeline = match self.paired(hash, spirv_words, &mut one) {
                Some(p) => p,
                None => {
                    one[0] = dispatches[0];
                    self.pipeline_for_hashed(hash, spirv_words, None)?
                }
            };
            // SAFETY: freed below (or held by the open batch until completion).
            let set = unsafe { self.image_set(bindings)? };
            let res = unsafe { self.dispatch_recorded(pipeline, set, one) };
            unsafe { self.free_image_set(set) };
            return res;
        }
        let mut halved = dispatches.to_vec();
        let pipeline = match self.paired(hash, spirv_words, &mut halved) {
            Some(p) => p,
            None => {
                halved.copy_from_slice(dispatches);
                self.pipeline_for_hashed(hash, spirv_words, None)?
            }
        };
        // SAFETY: freed below (or held by the open batch until completion).
        let set = unsafe { self.image_set(bindings)? };
        let res = unsafe { self.dispatch_recorded(pipeline, set, halved.iter().copied()) };
        unsafe { self.free_image_set(set) };
        res
    }

    /// Dispatches `count` GPU-indirect compute commands (`vkCmdDispatchIndirect`)
    /// from `indirect_buffer` starting at `indirect_offset` with byte stride
    /// `stride`, sharing one compute pipeline and descriptor set without CPU
    /// readback of the indirect arguments.
    pub fn dispatch_spirv_indirect_bound(
        &self,
        hash: u64,
        spirv_words: &[u32],
        push_bytes: &[u8],
        bindings: &crate::images::ImageBindings,
        indirect_buffer: vk::Buffer,
        indirect_offset: u64,
        count: u32,
        stride: u64,
    ) -> Result<(), GpuError> {
        if count == 0 {
            return Ok(());
        }
        self.last_bound_shader_hash.store(hash, Ordering::Relaxed);
        let marked = self.marked_variant(hash);
        let (hash, spirv_words) = match marked.as_deref() {
            Some((hash, words)) => (*hash, &words[..]),
            None => (hash, spirv_words),
        };
        let pipeline = self.pipeline_for_hashed(hash, spirv_words, None)?;
        // SAFETY: freed below (or held by the open batch until completion).
        let set = unsafe { self.image_set(bindings)? };
        let res = {
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            let recorded = unsafe {
                self.record_compute_in_batch(
                    pipeline,
                    set,
                    |dev, cmd, already_bound, prev_was_compute, need_barrier| {
                        if need_barrier {
                            let (src_stage, src_access) = if prev_was_compute {
                                (
                                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                                    vk::AccessFlags2::SHADER_WRITE,
                                )
                            } else {
                                (
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::MEMORY_WRITE,
                                )
                            };
                            let prior_writes = [vk::MemoryBarrier2::default()
                                .src_stage_mask(src_stage)
                                .src_access_mask(src_access)
                                .dst_stage_mask(
                                    vk::PipelineStageFlags2::COMPUTE_SHADER
                                        | vk::PipelineStageFlags2::DRAW_INDIRECT,
                                )
                                .dst_access_mask(
                                    vk::AccessFlags2::SHADER_READ
                                        | vk::AccessFlags2::UNIFORM_READ
                                        | vk::AccessFlags2::SHADER_WRITE
                                        | vk::AccessFlags2::INDIRECT_COMMAND_READ,
                                )];
                            dev.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&prior_writes),
                            );
                        }
                        if !already_bound {
                            self.last_bound_pipeline
                                .store(vk::Handle::as_raw(pipeline), Ordering::Relaxed);
                            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                            self.bind_image_sets(cmd, vk::PipelineBindPoint::COMPUTE, set);
                        }
                        if !push_bytes.is_empty() {
                            dev.cmd_push_constants(
                                cmd,
                                self.pipe_layout,
                                PUSH_STAGES,
                                0,
                                push_bytes,
                            );
                        }
                        for i in 0..u64::from(count) {
                            let seq = self.begin_work(cmd, pipeline, "dispatch_indirect");
                            dev.cmd_dispatch_indirect(
                                cmd,
                                indirect_buffer,
                                indirect_offset + i * stride,
                            );
                            self.end_work(cmd, seq);
                        }
                    },
                )
            };
            match recorded {
                Ok(true) => Ok(()),
                Err(e) => Err(e),
                Ok(false) => unsafe {
                    self.record_or_submit(None, |dev, cmd| {
                        let batched = crate::batch::in_title_work();
                        let (src_stage, src_access) = if batched {
                            (
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_WRITE,
                            )
                        } else {
                            (
                                vk::PipelineStageFlags2::ALL_COMMANDS
                                    | vk::PipelineStageFlags2::HOST,
                                vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE,
                            )
                        };
                        let prior_writes = [vk::MemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(
                                vk::PipelineStageFlags2::COMPUTE_SHADER
                                    | vk::PipelineStageFlags2::DRAW_INDIRECT,
                            )
                            .dst_access_mask(
                                vk::AccessFlags2::SHADER_READ
                                    | vk::AccessFlags2::UNIFORM_READ
                                    | vk::AccessFlags2::SHADER_WRITE
                                    | vk::AccessFlags2::INDIRECT_COMMAND_READ,
                            )];
                        dev.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().memory_barriers(&prior_writes),
                        );
                        self.last_bound_pipeline
                            .store(vk::Handle::as_raw(pipeline), Ordering::Relaxed);
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                        self.bind_image_sets(cmd, vk::PipelineBindPoint::COMPUTE, set);
                        if !push_bytes.is_empty() {
                            dev.cmd_push_constants(
                                cmd,
                                self.pipe_layout,
                                PUSH_STAGES,
                                0,
                                push_bytes,
                            );
                        }
                        for i in 0..u64::from(count) {
                            let seq = self.begin_work(cmd, pipeline, "dispatch_indirect");
                            dev.cmd_dispatch_indirect(
                                cmd,
                                indirect_buffer,
                                indirect_offset + i * stride,
                            );
                            self.end_work(cmd, seq);
                        }
                        if !crate::batch::in_title_work() {
                            let host_read = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                                .dst_stage_mask(
                                    vk::PipelineStageFlags2::HOST
                                        | vk::PipelineStageFlags2::ALL_COMMANDS,
                                )
                                .dst_access_mask(
                                    vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ,
                                )];
                            dev.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&host_read),
                            );
                        }
                    })
                },
            }
        };
        unsafe { self.free_image_set(set) };
        res
    }

    /// Returns `true` when live-dispatched compute or graphics pipelines are
    /// currently compiling in the background (so eager warmup workers can yield).
    pub fn has_live_compiles(&self) -> bool {
        !self
            .cs_async
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
            || !self
                .gfx_async
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    pub fn pipeline_for(
        &self,
        spirv_words: &[u32],
        required_subgroup_size: Option<u32>,
    ) -> Result<vk::Pipeline, GpuError> {
        self.pipeline_for_hashed(spirv_hash(spirv_words), spirv_words, required_subgroup_size)
    }

    /// For a module that can run two of its groups in one 64-lane wave, when
    /// every dispatch has an even count along that axis: that pipeline, and the
    /// counts halved. `None`: dispatch as asked.
    pub(crate) fn paired(
        &self,
        hash: u64,
        spirv_words: &[u32],
        dispatches: &mut [(&[u8], [u32; 3])],
    ) -> Option<vk::Pipeline> {
        if self.subgroup_size != 64 {
            return None;
        }
        thread_local! {
            static PAIR_AXIS_CACHE: std::cell::RefCell<HashMap<u64, Option<usize>>> =
                std::cell::RefCell::new(HashMap::default());
        }
        let axis = PAIR_AXIS_CACHE.with_borrow_mut(|cache| {
            if let Some(&cached) = cache.get(&hash) {
                return cached;
            }
            let res = pair_groups_axis(spirv_words);
            if cache.len() < 2048 {
                cache.insert(hash, res);
            }
            res
        })?;
        if dispatches.iter().any(|d| d.1[axis] % 2 != 0) {
            return None;
        }
        // The title never waits for this one: it is made in the background once
        // the pipeline as written is there, which runs until then.
        let title = crate::graphics::async_pipelines() && crate::batch::in_title_work();
        if title
            && (self.cs_async.is_failed(&(hash, PAIRED_GROUPS))
                || !self
                    .pipelines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&(hash, 0)))
        {
            return None;
        }
        // Nor does it take a builder from one a dispatch is waiting for.
        if title && !self.may_build_paired(hash) {
            return None;
        }
        let before = ONLY_IF_MADE.with(|f| f.replace(title));
        let pipeline = self.pipeline_for_hashed(hash, spirv_words, Some(PAIRED_GROUPS));
        ONLY_IF_MADE.with(|f| f.set(before));
        let pipeline = pipeline.ok()?;
        dispatches.iter_mut().for_each(|d| d.1[axis] /= 2);
        Some(pipeline)
    }

    /// Whether the paired form of `hash` is made or may start: two at a time,
    /// and none beside a build of a pipeline as written.
    fn may_build_paired(&self, hash: u64) -> bool {
        let key = (hash, PAIRED_GROUPS);
        let made = |k| {
            let made = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            made.contains_key(k)
        };
        if made(&key) {
            return true;
        }
        let pending = self
            .cs_async
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        paired_may_start(pending.iter().map(|k| k.1))
    }

    /// Whether the compute pass of a *draw* can run now; if not, its pipeline
    /// is being made. A draw without its pipeline is left out like any other
    /// (`graphics.rs`): nothing reads what it would have written, unlike a
    /// dispatch of the title's, which waits.
    pub fn draw_pass_made(&self, hash: u64, spirv_words: &[u32]) -> bool {
        if crate::pipeline_refused::driver_crash::crashed_before(hash) {
            return false; // refused each time: not worth a build per draw
        }
        if self.cs_async.is_failed(&(hash, 0)) {
            return false; // likewise (a dispatch of the title's does try again)
        }
        ONLY_IF_MADE.with(|f| f.set(true));
        // The title's work, wherever it is asked from: outside `deferrable`
        // the pipeline counts as one of Strata's own passes and is built
        // here, which held the title's queue for whole compiles (up to 126 s
        // each in run G260, a third of the world's first five minutes).
        let made = self.deferrable(|| self.pipeline_for_hashed(hash, spirv_words, None).is_ok());
        ONLY_IF_MADE.with(|f| f.set(false));
        made
    }

    /// Whether a compute pipeline of the SPIR-V hashing to `hash` is made.
    pub fn compute_made(&self, hash: u64) -> bool {
        // Asked for every indirect dispatch: look up the subgroup sizes a key
        // can have (a scan went over all of some thousand pipelines).
        let made = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        [0, 64, 32, 16, 8, 4, 128]
            .iter()
            .any(|&size| made.contains_key(&(hash, size)))
    }

    pub fn pipeline_for_hashed(
        &self,
        hash: u64,
        spirv_words: &[u32],
        required_subgroup_size: Option<u32>,
    ) -> Result<vk::Pipeline, GpuError> {
        thread_local! {
            static SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let size = required_subgroup_size.filter(|&s| {
            s == PAIRED_GROUPS
                || self.subgroup_size_control
                    && s >= self.min_subgroup_size
                    && s <= self.max_subgroup_size
        });
        let size_val = size.unwrap_or(0);
        let key = (hash, size_val);
        thread_local! {
            static CS_L1: std::cell::RefCell<[(u64, u64, u32, vk::Pipeline); 256]> =
                const { std::cell::RefCell::new([(0, 0, 0, vk::Pipeline::null()); 256]) };
        }
        let l1_idx = ((hash ^ u64::from(size_val).wrapping_mul(0x9e37_79b9)) as usize) & 255;
        if let Some(p) = CS_L1.with_borrow(|c| {
            let e = c[l1_idx];
            (e.0 == self.runner_id && e.1 == hash && e.2 == size_val && e.3 != vk::Pipeline::null())
                .then_some(e.3)
        }) {
            return Ok(p);
        }
        if let Some(&(_, p)) = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            CS_L1.with_borrow_mut(|c| c[l1_idx] = (self.runner_id, hash, size_val, p));
            return Ok(p);
        }
        if !crate::graphics::async_pipelines()
            || !crate::batch::in_title_work()
            || SYNC.with(std::cell::Cell::get)
            || crate::cull_first::waits(hash)
        {
            return self.pipeline_for_now(spirv_words, required_subgroup_size);
        }
        let started = self
            .cs_async
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key);
        if started {
            let words = spirv_words.to_vec();
            let me = self as *const Self as usize;
            let is_amd_windows = crate::pso_async::cap_windows_pipeline_workers(self.vendor_id);
            let spawned = cs_pso_pool_send(
                is_amd_windows,
                Box::new(move || {
                    SYNC.with(|s| s.set(true));
                    // SAFETY: the runner waits for `cs_async` to empty
                    // before it is dropped.
                    let runner = unsafe { &*(me as *const Self) };
                    let t = std::time::Instant::now();
                    // A precompile worker building the same pipeline holds
                    // it: wait for that build rather than end this one
                    // empty, which would drop the dispatch waiting on it.
                    let mut made = runner.pipeline_for_now(&words, required_subgroup_size);
                    while matches!(&made, Err(GpuError::Unsupported(m)) if m.contains("still being built"))
                        && t.elapsed() < std::time::Duration::from_secs(300)
                    {
                        made = runner.pipeline_for_now(&words, required_subgroup_size);
                    }
                    match made {
                        Err(e) => {
                            eprintln!("[strata-gpu] background compute pipeline failed: {e}");
                            runner.cs_async.mark_failed(key);
                        }
                        Ok(_) if t.elapsed() > std::time::Duration::from_secs(1) => {
                            eprintln!(
                                "[strata-gpu] background compute pipeline {:016x} built in {:.1}s (its dispatches waited for it)",
                                key.0,
                                t.elapsed().as_secs_f64()
                            );
                            // Debounce driver-cache writes to at most once every 20 s
                            // so bursts of cold compute builds don't serialize driver.bin
                            // 170+ times in a row.
                            if should_save_bg_driver_cache()
                                && let Err(e) = runner.save_driver_cache_now()
                            {
                                eprintln!("[strata-gpu] driver cache: {e}");
                            }
                        }
                        Ok(_) => {}
                    }
                    runner.cs_async.finish(&key);
                }),
            );
            if !spawned {
                self.cs_async.finish(&key);
                return self.pipeline_for_now(spirv_words, required_subgroup_size);
            }
        }
        if ONLY_IF_MADE.with(std::cell::Cell::get) {
            return Err(GpuError::Unsupported("compute pipeline still being built"));
        }
        // Give fast/cached compute pipelines a short synchronous window without
        // freezing the frame loop on cold multi-second AMD driver compiles. A
        // dispatch waits for its pipeline: one left out loses what later passes and
        // the title's CPU read (counts, visibility lists, readbacks), and cold AMD
        // compiles take up to 30 s (runs G22–G24, which crashed on garbage soon
        // after). The wait is not charged to the frame's bind budget. With
        // `STRATA_COMPUTE_SKIP=1` the short budgeted wait comes back.
        let ready = if crate::graphics::compute_waits() {
            let t = std::time::Instant::now();
            let ready = self
                .cs_async
                .wait_for(&key, crate::graphics::compute_wait_cap());
            let waited = t.elapsed();
            if waited > std::time::Duration::from_secs(1) {
                eprintln!(
                    "[strata-gpu] dispatch waited {:.1}s for compute pipeline {:016x}{}",
                    waited.as_secs_f64(),
                    key.0,
                    if ready {
                        ""
                    } else {
                        " (cap reached, left out)"
                    }
                );
            }
            ready
        } else {
            let (limit, began) = self
                .title_build_wait
                .begin_wait(crate::graphics::ASYNC_PIPELINE_WAIT);
            let ready = self.cs_async.wait_for(&key, limit);
            self.title_build_wait.end_wait(began);
            ready
        };
        if !ready {
            return Err(GpuError::Unsupported("compute pipeline still being built"));
        }
        // The guard must be gone before building here: a guard made in the
        // `match` itself lived through its arms, and `pipeline_for_now` locks
        // `pipelines` again (a thread deadlocked on itself in run 102 when a
        // background build had failed).
        let built = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map(|&(_, p)| p);
        match built {
            Some(p) => Ok(p),
            // The background build failed (it said why): not tried again on
            // the title's queue, where a refused or hung pipeline would stop it.
            None => Err(GpuError::Unsupported("compute pipeline could not be built")),
        }
    }

    /// [`Self::pipeline_for_now`] with a caller-cached SPIR-V hash to skip
    /// re-hashing on cache hits.
    pub(crate) fn pipeline_for_now_hashed(
        &self,
        hash: u64,
        spirv_words: &[u32],
    ) -> Result<vk::Pipeline, GpuError> {
        if let Some(&(_, p)) = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(hash, 0))
        {
            return Ok(p);
        }
        self.pipeline_for_now(spirv_words, None)
    }

    /// [`Self::pipeline_for`], built on this thread (Strata's own passes,
    /// which must never be skipped).
    pub(crate) fn pipeline_for_now(
        &self,
        spirv_words: &[u32],
        required_subgroup_size: Option<u32>,
    ) -> Result<vk::Pipeline, GpuError> {
        let size = required_subgroup_size.filter(|&s| {
            s == PAIRED_GROUPS
                || self.subgroup_size_control
                    && s >= self.min_subgroup_size
                    && s <= self.max_subgroup_size
        });
        let key = (spirv_hash(spirv_words), size.unwrap_or(0));
        if let Some(&(_, p)) = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(p);
        }
        // BMA-instrumented shaders read the table through spec constants
        // (resolved before locking: creating the table dispatches).
        let bma_table = if crate::bma::uses_bma_table(spirv_words) {
            Some(self.bma_table_address()?)
        } else {
            None
        };
        let _cache = self
            .pipeline_cache_lock
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, p)) = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(p);
        }
        self.check_shader_requirements(spirv_words)?;
        if crate::pipeline_refused::driver_crash::crashed_before(key.0) {
            return Err(GpuError::Unsupported(
                "pipeline crashed the driver's compiler in an earlier run",
            ));
        }
        // One compile per pipeline: a second asker waits a little for the
        // first (a pipeline the driver takes minutes over was compiled twice
        // at once in run 101), then reports it still being built.
        let Some(_single) = ComputeBuilding::enter(key, || {
            self.pipelines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
                .map(|&(_, p)| p)
        })?
        else {
            return Err(GpuError::Unsupported("compute pipeline still being built"));
        };
        if let Some(&(_, p)) = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(p);
        }
        crate::pipeline_refused::driver_crash::watch_hung_compiles();
        let _compiling = crate::pipeline_refused::driver_crash::compiling_words(key.0, spirv_words);
        let start = std::time::Instant::now();
        unsafe {
            let sm_ci = vk::ShaderModuleCreateInfo::default().code(spirv_words);
            let module = self.device.create_shader_module(&sm_ci, None)?;
            let entry_name = CString::new("main").unwrap();
            let mut req_sg_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(&entry_name);
            if let Some(req_size) = size.filter(|&s| s != PAIRED_GROUPS) {
                req_sg_info = req_sg_info.required_subgroup_size(req_size);
                stage = stage.push_next(&mut req_sg_info);
            }
            let [lo, hi] = bma_table.map_or([0, 0], |a| [a as u32, (a >> 32) as u32]);
            // The last word: two groups to a wave.
            let spec_data: [u32; 3] = [lo, hi, 2];
            let spec_bytes: Vec<u8> = spec_data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut spec_entries = Vec::with_capacity(3);
            if bma_table.is_some() {
                spec_entries.push(
                    vk::SpecializationMapEntry::default()
                        .constant_id(strata_shader::bma::SPEC_ID_TABLE_LO)
                        .offset(0)
                        .size(4),
                );
                spec_entries.push(
                    vk::SpecializationMapEntry::default()
                        .constant_id(strata_shader::bma::SPEC_ID_TABLE_HI)
                        .offset(4)
                        .size(4),
                );
            }
            if size == Some(PAIRED_GROUPS)
                && let Some(axis) = pair_groups_axis(spirv_words)
            {
                spec_entries.push(
                    vk::SpecializationMapEntry::default()
                        .constant_id(strata_shader::spirv::SPEC_ID_PAIR_GROUPS[axis])
                        .offset(8)
                        .size(4),
                );
            }
            let spec_info = vk::SpecializationInfo::default()
                .map_entries(&spec_entries)
                .data(&spec_bytes);
            if !spec_entries.is_empty() {
                stage = stage.specialization_info(&spec_info);
            }
            let pipe_ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout_of(&[spirv_words]))];
            let _compile_token = crate::compilemem::CompileMemoryGuard::global()
                .try_begin(!crate::batch::in_title_work(), false);
            let _in_flight = crate::pipeline_in_flight::PipelineInFlightGuard::enter(
                crate::pipeline_in_flight::PipelineKind::Compute,
                1,
                key.0,
                key.1 as u64,
            );
            crate::pipeline_usage::note_compiled();
            // This pipeline's own cache on disk.
            let blob = crate::pipeline_blobs::open(
                &self.device,
                crate::pipeline_blobs::key_of([2, key.0, key.1 as u64].into_iter().chain(
                    spec_bytes.chunks(8).map(|c| {
                        let mut w = [0u8; 8];
                        w[..c.len()].copy_from_slice(c);
                        u64::from_le_bytes(w)
                    }),
                )),
            );
            let created = self
                .device
                .create_compute_pipelines(
                    blob.as_ref().map_or(self.pipeline_cache, |b| b.cache),
                    &pipe_ci,
                    None,
                )
                .map_err(|(_, e)| e);
            if let Some(b) = blob {
                b.finish(&self.device, created.is_ok());
            }
            let pipeline = match created {
                Ok(p) => p[0],
                Err(e) => {
                    crate::perf::pipeline_errors(1);
                    self.device.destroy_shader_module(module, None);
                    return Err(e.into());
                }
            };
            {
                let mut pipes = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(&(_, p)) = pipes.get(&key) {
                    // Another thread made it meanwhile: keep that one.
                    drop(pipes);
                    self.device.destroy_pipeline(pipeline, None);
                    self.device.destroy_shader_module(module, None);
                    return Ok(p);
                }
                pipes.insert(key, (module, pipeline));
            }
            crate::pipeline_refused::work::name(vk::Handle::as_raw(pipeline), key.0);
            crate::perf::pipeline_creation_ns(start.elapsed().as_nanos() as u64);
            self.record_pipeline(
                format!("cs-{:016x}-{}", key.0, key.1),
                false,
                start.elapsed(),
                || crate::pipeline_usage::Recipe::Compute {
                    code: spirv_words.to_vec(),
                    subgroup: size,
                },
            );
            Ok(pipeline)
        }
    }

    /// Creates the pipelines of `shaders` ahead of use (a warm-up before
    /// play, so the first frames do not stall on pipeline creation).
    /// Returns how many could be created.
    pub fn warm<'a>(&self, shaders: impl IntoIterator<Item = &'a [u32]>) -> usize {
        shaders
            .into_iter()
            .filter(|s| self.pipeline_for_now(s, None).is_ok())
            .count()
    }

    pub(crate) fn pipeline_cache(&self) -> vk::PipelineCache {
        self.pipeline_cache
    }

    pub(crate) fn check_shader_requirements(&self, words: &[u32]) -> Result<(), GpuError> {
        if words.len() < 5 || words[0] != 0x0723_0203 {
            return Err(GpuError::Unsupported("invalid SPIR-V module header"));
        }
        let mut instructions = &words[5..];
        while let Some(&header) = instructions.first() {
            let (opcode, count) = (header & 0xffff, (header >> 16) as usize);
            if count == 0 || count > instructions.len() {
                return Err(GpuError::Unsupported("invalid SPIR-V instruction size"));
            }
            match (opcode, &instructions[1..count]) {
                (17, [10]) if !self.shader_float64 => {
                    return Err(GpuError::Unsupported(
                        "shader requires 64-bit floating point",
                    ));
                }
                (17, [12]) if !self.buffer_int64_atomics => {
                    return Err(GpuError::Unsupported(
                        "shader requires 64-bit buffer atomics",
                    ));
                }
                (17, [strata_shader::spirv::CAP_INT64_IMAGE_EXT])
                    if !self.optional.image_int64_atomics =>
                {
                    return Err(GpuError::Unsupported(
                        "shader requires 64-bit image atomics",
                    ));
                }
                (16, [_, mode, 32]) => {
                    let supported = match mode {
                        4459 => self.float_controls_32[0], // DenormPreserve
                        4460 => self.float_controls_32[1], // DenormFlushToZero
                        4462 => self.float_controls_32[2], // RoundingModeRTE
                        4463 => self.float_controls_32[3], // RoundingModeRTZ
                        _ => true,
                    };
                    if !supported {
                        return Err(GpuError::Unsupported(
                            "adapter cannot implement shader's 32-bit float mode",
                        ));
                    }
                }
                (54, _) => break, // OpFunction. All execution modes precede functions.
                _ => {}
            }
            instructions = &instructions[count..];
        }
        if let Some(required) = strata_shader::spirv::required_image_slots(words)
            && required > self.image_slots
        {
            return Err(GpuError::ImageSlots {
                required,
                available: self.image_slots,
            });
        }
        if let Some(push_words) = strata_shader::push_scan::push_array_words(words)
            && push_words.saturating_mul(4) > crate::layout::push_bytes()
        {
            return Err(GpuError::Unsupported(
                "shader push constant block exceeds pipeline layout",
            ));
        }
        Ok(())
    }

    pub fn adapter_cache_key(&self) -> String {
        let props = unsafe { self.instance.get_physical_device_properties(self.pdev) };
        let uuid: String = props
            .pipeline_cache_uuid
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        format!(
            "{:04x}-{:04x}-{:08x}-{}-{}-{}",
            props.vendor_id,
            props.device_id,
            props.driver_version,
            uuid,
            self.image_slots,
            strata_shader::cache::COMPILER_VERSION
        )
    }

    pub fn cached_pipeline_count(&self) -> usize {
        self.pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Merges a `VkPipelineCache` blob saved by [`Self::save_pipeline_cache`].
    /// A blob from another driver or device is rejected and ignored.
    pub fn load_pipeline_cache(&self, path: &Path) -> Result<bool, GpuError> {
        use std::io::Read;
        // A warmed RX 580 cache crossed 64 MiB in run 252. Read from the
        // same handle we sized, even if the writer replaces the file.
        let Ok(mut file) = std::fs::File::open(path) else {
            return Ok(false);
        };
        let Ok(meta) = file.metadata() else {
            return Ok(false);
        };
        if !driver_cache_size_ok(meta.len()) {
            return Ok(false);
        }
        let len = meta.len() as usize;
        let mut data = Vec::new();
        if data.try_reserve_exact(len).is_err() {
            return Ok(false);
        }
        data.resize(len, 0);
        if file.read_exact(&mut data).is_err() {
            return Ok(false);
        }
        let props = unsafe { self.instance.get_physical_device_properties(self.pdev) };
        if !compatible_pipeline_cache_header(&data, &props) {
            return Ok(false);
        }
        let _cache = self
            .pipeline_cache_lock
            .write()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            let ci = vk::PipelineCacheCreateInfo::default().initial_data(&data);
            let Ok(loaded) = self.device.create_pipeline_cache(&ci, None) else {
                return Ok(false);
            };
            let merged = self
                .device
                .merge_pipeline_caches(self.pipeline_cache, &[loaded]);
            self.device.destroy_pipeline_cache(loaded, None);
            merged?;
        }
        Ok(true)
    }

    /// Writes the driver's pipeline cache atomically (`.tmp`, then rename).
    pub fn save_pipeline_cache(&self, path: &Path) -> Result<usize, GpuError> {
        // Pipelines are kept as blobs: the shared cache holds none of them,
        // and writing it would replace a warm `driver.bin` with an empty one.
        if crate::pipeline_blobs::active() {
            return Ok(0);
        }
        let data = {
            let _cache = self
                .pipeline_cache_lock
                .read()
                .unwrap_or_else(|e| e.into_inner());
            unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache)? }
        };
        let io = |e: std::io::Error| GpuError::Io(e.to_string());
        crate::present::write_atomic(path, &data).map_err(io)?;
        Ok(data.len())
    }

    /// Copies `(src_offset, dst_offset, len)` regions between two buffers
    /// and waits; the host sees the result afterwards.
    pub fn copy_buffer_regions(
        &self,
        src: vk::Buffer,
        dst: vk::Buffer,
        regions: &[(u64, u64, u64)],
    ) -> Result<(), GpuError> {
        if regions.is_empty() {
            return Ok(());
        }
        let copies: Vec<vk::BufferCopy> = regions
            .iter()
            .map(|&(s, d, n)| {
                vk::BufferCopy::default()
                    .src_offset(s)
                    .dst_offset(d)
                    .size(n)
            })
            .collect();
        {
            let touches: Vec<Touch> = regions
                .iter()
                .flat_map(|&(s, d, n)| {
                    [(src, s, false), (dst, d, true)].map(|(buffer, at, write)| Touch {
                        buffer,
                        at,
                        len: n,
                        write,
                    })
                })
                .collect();
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            if unsafe {
                self.record_transfer_in_batch(Transfer::Touches(&touches), |dev, cmd| {
                    dev.cmd_copy_buffer(cmd, src, dst, &copies);
                })
            }? {
                return Ok(());
            }
        }
        self.one_shot(|_, cmd| unsafe {
            // Earlier shader and host writes before the copy; host reads after.
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                )
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                )];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&before),
            );
            self.device.cmd_copy_buffer(cmd, src, dst, &copies);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
                )
                .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ)];
            self.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        })
    }

    /// Fills `[offset, offset + size)` of `dst` with repeating 32-bit `value`
    /// on the GPU (`vkCmdFillBuffer`). `offset` and `size` must be 4-byte aligned.
    pub fn fill_buffer(
        &self,
        dst: vk::Buffer,
        offset: u64,
        size: u64,
        value: u32,
    ) -> Result<(), GpuError> {
        if size == 0 {
            return Ok(());
        }
        if offset % 4 != 0 || size % 4 != 0 {
            return Err(GpuError::Unsupported(
                "fill_buffer requires 4-byte aligned offset and size",
            ));
        }
        {
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            if unsafe {
                let touches = [Touch {
                    buffer: dst,
                    at: offset,
                    len: size,
                    write: true,
                }];
                self.record_transfer_in_batch(Transfer::Touches(&touches), |dev, cmd| {
                    dev.cmd_fill_buffer(cmd, dst, offset, size, value);
                })
            }? {
                return Ok(());
            }
        }
        self.one_shot(|_, cmd| unsafe {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                )
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&before),
            );
            self.device.cmd_fill_buffer(cmd, dst, offset, size, value);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
                )
                .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ)];
            self.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        })
    }

    /// Writes an 8-byte little-endian `value` at `offset` of `dst` on the GPU
    /// (`vkCmdUpdateBuffer`). `offset` must be 4-byte aligned.
    pub fn update_buffer_u64(
        &self,
        dst: vk::Buffer,
        offset: u64,
        value: u64,
    ) -> Result<(), GpuError> {
        if offset % 4 != 0 {
            return Err(GpuError::Unsupported(
                "update_buffer_u64 requires 4-byte aligned offset",
            ));
        }
        let bytes = value.to_le_bytes();
        {
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            if unsafe {
                let touches = [Touch {
                    buffer: dst,
                    at: offset,
                    len: bytes.len() as u64,
                    write: true,
                }];
                self.record_transfer_in_batch(Transfer::Touches(&touches), |dev, cmd| {
                    dev.cmd_update_buffer(cmd, dst, offset, &bytes);
                })
            }? {
                return Ok(());
            }
        }
        self.one_shot(|_, cmd| unsafe {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                )
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&before),
            );
            self.device.cmd_update_buffer(cmd, dst, offset, &bytes);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
                )
                .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ)];
            self.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        })
    }

    /// Returns `true` when the Vulkan physical device supports depth bounds testing.
    pub fn depth_bounds_supported(&self) -> bool {
        self.depth_bounds
    }

    /// Returns `true` when the Vulkan physical device supports GPU timestamp queries.
    pub fn timestamp_supported(&self) -> bool {
        let props = unsafe { self.instance.get_physical_device_properties(self.pdev) };
        props.limits.timestamp_period > 0.0
    }

    /// Reads a real calibrated GPU timestamp in nanoseconds using a Vulkan
    /// `QueryType::TIMESTAMP` query pool and `vkCmdWriteTimestamp`.
    ///
    /// Calibrates once against the GPU clock and interpolates subsequent calls
    /// from the monotonic host clock to avoid draining the GPU pipeline on
    /// every title profiler timestamp query (set `STRATA_EXACT_TIMESTAMPS=1`
    /// to query the GPU every time).
    pub fn query_gpu_timestamp_ns(&self) -> Result<u64, GpuError> {
        static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let exact = cfg!(test)
            || *EXACT.get_or_init(|| {
                crate::envx::var("STRATA_EXACT_TIMESTAMPS").is_ok_and(|v| v.trim() == "1")
            });
        if !exact
            && let Some((gpu_ns, origin)) = *self
                .timestamp_calibration
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        {
            return Ok(gpu_ns.saturating_add(origin.elapsed().as_nanos() as u64));
        }
        unsafe {
            let props = self.instance.get_physical_device_properties(self.pdev);
            if props.limits.timestamp_period <= 0.0 {
                return Err(GpuError::Unsupported(
                    "Vulkan physical device does not support timestamp queries (timestampPeriod <= 0)",
                ));
            }
            let pool = self.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(1),
                None,
            )?;
            let submit_res = self.one_shot(|dev, cmd| {
                dev.cmd_reset_query_pool(cmd, pool, 0, 1);
                dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::ALL_COMMANDS, pool, 0);
            });
            let mut ticks = [0u64; 1];
            let query_res = submit_res.and_then(|()| {
                self.device
                    .get_query_pool_results(
                        pool,
                        0,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                    .map_err(Into::into)
            });
            self.device.destroy_query_pool(pool, None);
            query_res?;
            let period_ns = f64::from(props.limits.timestamp_period);
            let ns = (ticks[0] as f64 * period_ns) as u64;
            if !exact {
                *self
                    .timestamp_calibration
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = Some((ns, std::time::Instant::now()));
            }
            Ok(ns)
        }
    }

    /// # Safety
    /// `cmd` is a recorded primary command buffer and the caller owns the pool lock.
    pub(crate) unsafe fn submit_and_wait(&self, cmd: vk::CommandBuffer) -> Result<(), GpuError> {
        unsafe { self.submit_command_buffer_and_wait(cmd, None) }
    }

    /// Takes ownership of a recorded primary command buffer from `cmd_pool`.
    /// The caller holds the pool lock.
    pub(crate) unsafe fn submit_command_buffer_and_wait(
        &self,
        cmd: vk::CommandBuffer,
        wait: Option<vk::Semaphore>,
    ) -> Result<(), GpuError> {
        if wait.is_none() && self.defer_submission(cmd) {
            return Ok(());
        }
        unsafe {
            let cmds = [cmd];
            let result = self.submit_buffers_and_wait(&cmds, wait);
            if result.is_ok() {
                self.retired_cmds
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(cmd);
            } else {
                self.device.free_command_buffers(self.cmd_pool, &cmds);
            }
            self.trim_retired_cmds();
            result
        }
    }

    /// Borrows executable primary command buffers until the GPU is done with them.
    pub(crate) unsafe fn submit_buffers_and_wait(
        &self,
        cmds: &[vk::CommandBuffer],
        wait: Option<vk::Semaphore>,
    ) -> Result<(), GpuError> {
        unsafe { self.submit_buffers_and_wait_checked(cmds, wait) }.map_err(Into::into)
    }

    /// Submits `cmds` after this thread's batched command buffers (in one
    /// submission) and waits; then frees what the batch held.
    unsafe fn submit_buffers_and_wait_checked(
        &self,
        cmds: &[vk::CommandBuffer],
        wait: Option<vk::Semaphore>,
    ) -> Result<(), ParallelDispatchError> {
        let _sending = self.sending();
        let ops = self.pending_ops();
        let mut pending = self.take_pending();
        let mut all: Vec<vk::CommandBuffer> = pending
            .iter()
            .flat_map(|p| p.cmds.iter())
            .chain(cmds)
            .copied()
            .collect();
        let tail = (!all.is_empty())
            .then(|| self.card_back_tail(ops, pending.as_mut().map(|p| &mut p.stamps)))
            .flatten();
        all.extend(tail.as_ref().map(|t| t.0));
        let result = if all.is_empty() {
            self.wait_in_flight().map_err(ParallelDispatchError::from)
        } else {
            let r = unsafe { self.submit_now_and_wait(&all, wait) };
            let _ = self.wait_in_flight();
            r
        };
        if let Some(p) = pending {
            self.release_pending(p);
        }
        if let Some((cmd, list)) = tail {
            self.retired_cmds
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(cmd);
            self.free_bda_buffer(list);
        }
        result
    }

    unsafe fn submit_now_and_wait(
        &self,
        cmds: &[vk::CommandBuffer],
        wait: Option<vk::Semaphore>,
    ) -> Result<(), ParallelDispatchError> {
        crate::batch::note_submission();
        if self.is_device_lost() {
            return Err(ParallelDispatchError::Submission(
                vk::Result::ERROR_DEVICE_LOST.into(),
            ));
        }
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let waits = wait.as_slice();
        let submit = [vk::SubmitInfo::default()
            .command_buffers(cmds)
            .wait_semaphores(waits)
            .wait_dst_stage_mask(&stages[..waits.len()])];
        unsafe {
            let cached = self
                .idle_fences
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop();
            let fence = match cached {
                Some(fence) => fence,
                None => self
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(GpuError::from)?,
            };
            let submission_id = self.begin_submission(cmds.len());
            // (With this thread's batch, if it had one.)
            crate::batch::note_sent(submission_id);
            let submitted = {
                let _stall = crate::stall::enter_wait(
                    crate::stall::WaitKind::QueueLock,
                    (&self.queue_lock as *const _) as u64,
                );
                let _queue = self.lock_queue();
                crate::pipeline_refused::work::sent(cmds.iter().map(|&c| vk::Handle::as_raw(c)));
                self.device.queue_submit(self.queue, &submit, fence)
            };
            if submitted.is_err() {
                self.finish_in_flight_submission(submission_id);
            }
            if submitted == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.log_device_fault();
            }
            // Vulkan leaves the command buffers and queue state unaffected
            // when submission fails with an allocation error.
            let can_retry = matches!(
                submitted,
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            );
            let result = submitted.and_then(|()| {
                let start = crate::perf::start();
                let wait = self.wait_fence_sliced(fence);
                if let Some(start) = start {
                    crate::perf::fence_wait_ns(start.elapsed().as_nanos() as u64);
                }
                if wait == Err(vk::Result::ERROR_DEVICE_LOST) {
                    self.log_device_fault();
                }
                let final_res = if matches!(wait, Err(error) if error != vk::Result::ERROR_DEVICE_LOST) {
                    // Keep the command buffers live until the submission lands;
                    // once it has, the work completed and the call succeeded.
                    let _stall = crate::stall::enter_wait(
                        crate::stall::WaitKind::QueueLock,
                        (&self.queue_lock as *const _) as u64,
                    );
                    let _queue = self.lock_queue();
                    self.wait_submitted_fence(self.queue, fence)
                } else {
                    wait
                };
                self.finish_in_flight_submission(submission_id);
                if final_res.is_ok() {
                    self.poll_lost_work_on_completion();
                }
                final_res
            });
            let mut idle = self.idle_fences.lock().unwrap_or_else(|e| e.into_inner());
            if result.is_ok() && idle.len() < 8 && self.device.reset_fences(&[fence]).is_ok() {
                idle.push(fence);
            } else {
                self.device.destroy_fence(fence, None);
            }
            result.map_err(|error| {
                if can_retry {
                    ParallelDispatchError::Recording(error.into())
                } else {
                    ParallelDispatchError::Submission(error.into())
                }
            })
        }
    }

    pub(crate) fn wait_idle(&self) -> Result<(), vk::Result> {
        let _queue = self.lock_queue();
        let _transfer = self
            .transfer
            .as_ref()
            .map(|queue| queue.queue.lock().unwrap_or_else(|e| e.into_inner()));
        let result = unsafe { self.device.device_wait_idle() };
        if result == Err(vk::Result::ERROR_DEVICE_LOST) {
            self.log_device_fault();
        }
        result
    }

    /// Records independent jobs from disjoint pools, then submits the
    /// resulting command buffers together in input order.
    pub(crate) fn record_and_submit_independent<T: Sync>(
        &self,
        jobs: &[T],
        record: impl Fn(&ash::Device, vk::CommandBuffer, &T) + Sync,
    ) -> Result<(), ParallelDispatchError> {
        if jobs.is_empty() {
            return Ok(());
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let per_worker = jobs.len().div_ceil(threads);
        let mut buffers = Vec::new();
        let record_group = |group: &[T], cmd| unsafe {
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for job in group {
                record(&self.device, cmd, job);
            }
            self.device.end_command_buffer(cmd)?;
            Ok::<_, vk::Result>(cmd)
        };
        let result = (|| {
            for _ in jobs.chunks(per_worker) {
                buffers.push(self.take_recording_buffer().map_err(GpuError::from)?);
            }
            if let [(_, cmd)] = buffers.as_slice() {
                let recorded = record_group(jobs, *cmd).map_err(GpuError::from)?;
                return unsafe { self.submit_buffers_and_wait_checked(&[recorded], None) };
            }
            let recorded = std::thread::scope(|scope| {
                let record_group = &record_group;
                let handles: Vec<_> = jobs
                    .chunks(per_worker)
                    .zip(&buffers)
                    .map(|(group, &(_, cmd))| scope.spawn(move || record_group(group, cmd)))
                    .collect();
                let mut buffers = Vec::with_capacity(handles.len());
                let mut error = None;
                for handle in handles {
                    match handle.join() {
                        Ok(Ok(cmd)) => buffers.push(cmd),
                        Ok(Err(err)) => {
                            error.get_or_insert(err.into());
                        }
                        Err(_) => {
                            error.get_or_insert_with(|| {
                                GpuError::Io("parallel Vulkan command recording failed".into())
                            });
                        }
                    }
                }
                error.map_or(Ok(buffers), Err)
            })?;
            unsafe { self.submit_buffers_and_wait_checked(&recorded, None) }
        })();
        for (pool, cmd) in buffers {
            self.recycle_recording_buffer(pool, cmd);
        }
        result
    }

    /// Offloads a retired GPU resource drop onto the dedicated background `bury` thread.
    pub fn retire_later(&self, job: impl FnOnce() + Send + 'static) {
        self.retire_queue.retire(job);
    }

    /// Accesses the configurable CPU-ahead-of-GPU frame pacer (`STRATA_FRAMES_AHEAD`).
    pub fn frames_ahead_pacer(&self) -> &crate::queues::FramesAheadPacer {
        &self.frames_ahead
    }

    /// Relay landing wait guard: returns immediately when the graphics queue is
    /// empty, otherwise returns the frame index to wait on per `STRATA_FRAMES_AHEAD`.
    pub fn relay_landing_wait_target(&self, current_frame: u64) -> Option<u64> {
        let empty = self
            .scheduler
            .lock()
            .is_ok_and(|s| s.is_queue_empty(crate::queues::QueueKind::Graphics));
        if empty {
            return None;
        }
        current_frame.checked_sub(self.frames_ahead.max_frames_ahead())
    }

    /// Returns the non-blocking pipeline-compile wait budget for `frame`.
    pub fn pipeline_wait_cap(&self, frame: u64) -> std::time::Duration {
        self.pipeline_wait_budget
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cap_for_frame(frame)
    }

    /// Graphics PSOs taking `>= 50 ms` are persisted to the sharded pipeline cache.
    pub const GRAPHICS_PSO_PERSIST_THRESHOLD: std::time::Duration =
        std::time::Duration::from_millis(50);

    /// Incremental 32 MiB sharded background pipeline cache flush threshold.
    pub const PIPELINE_CACHE_SHARD_BYTES: usize = 32 * 1024 * 1024;

    /// Returns `true` when a graphics pipeline compile exceeded the 50 ms threshold.
    pub fn should_persist_graphics_pso(elapsed: std::time::Duration) -> bool {
        elapsed >= Self::GRAPHICS_PSO_PERSIST_THRESHOLD
    }

    /// Appends a refused pipeline hash to `refused-pipelines.txt` (best-effort, non-fatal).
    pub fn record_refused_pipeline(dir: &std::path::Path, hash: u64) {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("refused-pipelines.txt"))
        {
            let _ = writeln!(f, "{hash:016x}");
        }
    }

    /// Appends an early pipeline hash to `early-pipelines.txt` (best-effort, non-fatal).
    pub fn record_early_pipeline(dir: &std::path::Path, hash: u64) {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("early-pipelines.txt"))
        {
            let _ = writeln!(f, "{hash:016x}");
        }
    }

    /// Returns `true` when the device exposes a dedicated async compute queue.
    pub fn has_async_compute_queue(&self) -> bool {
        self.async_compute_queue.is_some()
    }

    /// Records a cross-queue resource handoff (graphics <-> async-compute / transfer)
    /// into the multi-queue timeline scheduler.
    pub fn record_cross_queue_handoff(&self, handoff: crate::queues::CrossQueueHandoff) {
        self.scheduler
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_handoff(handoff);
    }

    /// Return a transient recording pool to the idle list (bounded at 64,
    /// periodically trimmed every 30s) after its command buffer has completed,
    /// or destroy it.
    fn recycle_recording_buffer(&self, pool: vk::CommandPool, cmd: vk::CommandBuffer) {
        let should_trim = self
            .cmd_pool_trim
            .lock()
            .is_ok_and(|mut t| t.should_recreate_pool());
        let mut idle = self
            .idle_recording
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            if should_trim {
                while let Some((old_pool, _)) = idle.pop() {
                    self.device.destroy_command_pool(old_pool, None);
                }
            }
            if idle.len() < 64
                && self
                    .device
                    .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                    .is_ok()
            {
                idle.push((pool, cmd));
            } else {
                self.device.destroy_command_pool(pool, None);
            }
        }
    }

    fn take_recording_buffer(&self) -> Result<(vk::CommandPool, vk::CommandBuffer), vk::Result> {
        if let Some(recording) = self
            .idle_recording
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
        {
            return Ok(recording);
        }
        unsafe {
            let pool = self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(self.queue_family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )?;
            let result = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            );
            match result {
                Ok(commands) => Ok((pool, commands[0])),
                Err(error) => {
                    self.device.destroy_command_pool(pool, None);
                    Err(error)
                }
            }
        }
    }

    /// A host allocation failure in the wait does not make pending objects safe
    /// to free. Keep waiting for completion or device loss in that case.
    /// Drain `queue` with a bounded retry budget on transient non-fatal errors
    /// so a persistent `ERROR_OUT_OF_HOST_MEMORY`/`ERROR_OUT_OF_DEVICE_MEMORY`
    /// never hangs the host thread. Logs device fault on `ERROR_DEVICE_LOST`.
    pub(crate) unsafe fn drain_queue_idle(&self, queue: vk::Queue) -> Result<(), vk::Result> {
        const MAX_RETRIES: u32 = 64;
        let mut last_err = vk::Result::ERROR_UNKNOWN;
        for _ in 0..MAX_RETRIES {
            match unsafe { self.device.queue_wait_idle(queue) } {
                Ok(()) => return Ok(()),
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    self.log_device_fault();
                    return Err(vk::Result::ERROR_DEVICE_LOST);
                }
                Err(err) => {
                    last_err = err;
                    std::thread::yield_now();
                }
            }
        }
        Err(last_err)
    }

    /// Wait for a submitted fence.
    ///
    /// Returns `Ok(())` exactly when the fenced work is known to have completed
    /// (fence signaled, or the queue drained after a non-fatal wait error), and
    /// `Err(...)` otherwise.
    ///
    /// The caller must hold the lock protecting `queue`: the recovery path
    /// calls `vkQueueWaitIdle`, which requires external queue synchronization.
    pub(crate) unsafe fn wait_submitted_fence(
        &self,
        queue: vk::Queue,
        fence: vk::Fence,
    ) -> Result<(), vk::Result> {
        unsafe {
            let start = crate::perf::start();
            let result = self.wait_fence_sliced(fence);
            if result == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.log_device_fault();
            }
            let result = if matches!(result, Err(err) if err != vk::Result::ERROR_DEVICE_LOST) {
                self.drain_queue_idle(queue)
            } else {
                result
            };
            if let Some(start) = start {
                crate::perf::fence_wait_ns(start.elapsed().as_nanos() as u64);
            }
            result
        }
    }

    /// The number of a submission about to be made, entered as running at
    /// once: whoever sees a later number sees this one in the list.
    pub(crate) fn begin_submission(&self, cmd_count: usize) -> u64 {
        let hint = self.last_bound_pipeline.load(Ordering::Relaxed);
        let mut flights = self
            .in_flight_submissions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let submission_id = self.next_submission_id.fetch_add(1, Ordering::AcqRel);
        flights.push_back(InFlightSubmission {
            submission_id,
            cmd_count,
            started_at: std::time::Instant::now(),
            pipeline_hint: (hint != 0).then_some(hint),
        });
        self.stall_watch.in_flight(flights.len());
        submission_id
    }

    pub(crate) fn finish_in_flight_submission(&self, submission_id: u64) {
        let mut flights = self
            .in_flight_submissions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = flights
            .iter()
            .position(|f| f.submission_id == submission_id)
        {
            flights.remove(pos);
        }
        self.stall_watch.in_flight(flights.len());
    }

    /// Waits for `fence` in bounded 1.5 s slices (replacing unbounded `u64::MAX`
    /// waits). After 10 s, logs unfinished in-flight submissions/pipelines and
    /// checks `collect_device_fault_diagnostic()`.
    /// Sliced wait on a Vulkan 1.2 timeline semaphore mirroring
    /// [`Self::wait_fence_sliced`] so TDR/device-lost checks stay responsive.
    pub(crate) unsafe fn wait_timeline_sliced(
        &self,
        sem: vk::Semaphore,
        value: u64,
    ) -> Result<(), vk::Result> {
        let _stall =
            crate::stall::enter_wait(crate::stall::WaitKind::FenceWait, vk::Handle::as_raw(sem));
        let waiting = self.stall_watch.waiting();
        let sems = [sem];
        let vals = [value];
        let result = wait_fence_sliced_driver(
            FENCE_WAIT_SLICE_NS,
            FENCE_HANG_WARN_SECS * 1_000_000_000,
            |slice_ns| {
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sems)
                    .values(&vals);
                let done = unsafe { self.device.wait_semaphores(&wait_info, slice_ns) };
                if done.is_ok() {
                    waiting.signalled();
                }
                done
            },
            || self.is_device_lost(),
            |elapsed_ns| {
                eprintln!(
                    "[strata] slow timeline wait ({} s) for value {value}",
                    elapsed_ns / 1_000_000_000
                );
                false
            },
        );
        if result == Err(vk::Result::ERROR_DEVICE_LOST) {
            self.log_device_fault();
        }
        result
    }

    pub(crate) unsafe fn wait_fence_sliced(&self, fence: vk::Fence) -> Result<(), vk::Result> {
        let started = std::time::Instant::now();
        let marks_before = self.gpu_markers.read_work_marks();
        let result = unsafe { self.wait_fence_sliced_inner(fence) };
        if result == Err(vk::Result::ERROR_DEVICE_LOST) {
            self.log_device_fault();
        }
        // Host submission check: Windows resets a GPU whose work runs for about 2 s, so work that
        // takes a large part of that is named while it still finishes.
        let took = started.elapsed();
        if took >= std::time::Duration::from_millis(250) {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                let hint = self.last_bound_pipeline.load(Ordering::Relaxed);
                let sh = self.last_bound_shader_hash.load(Ordering::Relaxed);
                let marks_after = self.gpu_markers.read_work_marks();
                let blame = |m: Option<(u32, u32)>| {
                    m.map(|(reached, _)| reached)
                        .and_then(crate::pipeline_refused::work::pipeline_of)
                        .map(|(id, kind)| format!("{kind} {id:016x}"))
                        .unwrap_or_else(|| "-".into())
                };
                eprintln!(
                    "[strata] slow GPU wait: {} ms (work reached/finished {:?} -> {:?}, last work {}, last bound pipeline {hint:#x}, shader {sh:#018x})",
                    took.as_millis(),
                    marks_before,
                    marks_after,
                    blame(marks_after),
                );
            }
        }
        result
    }

    unsafe fn wait_fence_sliced_inner(&self, fence: vk::Fence) -> Result<(), vk::Result> {
        let _stall =
            crate::stall::enter_wait(crate::stall::WaitKind::FenceWait, vk::Handle::as_raw(fence));
        let waiting = self.stall_watch.waiting();
        wait_fence_sliced_driver(
            FENCE_WAIT_SLICE_NS,
            FENCE_HANG_WARN_SECS * 1_000_000_000,
            |slice_ns| {
                let done = unsafe { self.device.wait_for_fences(&[fence], true, slice_ns) };
                if done.is_ok() {
                    waiting.signalled();
                }
                done
            },
            || self.is_device_lost(),
            |elapsed_ns| {
                let elapsed_s = elapsed_ns / 1_000_000_000;
                let flights: Vec<InFlightSubmission> = self
                    .in_flight_submissions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .cloned()
                    .collect();
                let pipelines_loaded = self
                    .pipelines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .len();
                eprintln!(
                    "[strata-gpu] WARNING: fence wait exceeded {elapsed_s}s (in_flight={}, compute_pipelines={})",
                    flights.len(),
                    pipelines_loaded
                );
                for f in &flights {
                    eprintln!(
                        "  in-flight sub={} cmds={} age={}ms pipeline={:?}",
                        f.submission_id,
                        f.cmd_count,
                        f.started_at.elapsed().as_millis(),
                        f.pipeline_hint.map(|h| format!("{h:#018x}"))
                    );
                }
                let diag = self.collect_device_fault_diagnostic();
                eprintln!("[strata-gpu] hang diagnostic check: {}", diag.description);
                self.is_device_lost() || diag.fault_address.is_some()
            },
        )
    }

    /// Records a missed pipeline draw/bake/dispatch in the live [`crate::lost::LostWorkTracker`].
    pub fn record_lost_work_miss(&self, key: crate::lost::LostWorkKey) {
        self.has_lost_work_misses.store(true, Ordering::Release);
        self.submission_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lost_work
            .record_miss(key, std::time::Instant::now());
    }

    /// Marks `pipeline_hash` as recovered in the live [`crate::lost::LostWorkTracker`].
    pub fn record_lost_work_recovery(&self, pipeline_hash: u64) -> usize {
        self.submission_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lost_work
            .record_recovery(pipeline_hash, std::time::Instant::now())
    }

    /// Polls the live [`crate::lost::LostWorkTracker`] for pipelines that failed to recover.
    pub fn poll_lost_work_non_recoveries(&self) -> Vec<crate::lost::LostWorkReport> {
        self.submission_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lost_work
            .poll_non_recoveries(std::time::Instant::now())
    }

    fn poll_lost_work_on_completion(&self) {
        if !self.has_lost_work_misses.load(Ordering::Acquire) {
            return;
        }
        let alerts = self.poll_lost_work_non_recoveries();
        for alert in alerts {
            eprintln!(
                "[strata-gpu] lost-work non-recovery: pipeline={:#018x} kind={:?} misses={} elapsed={}ms",
                alert.key.pipeline_hash, alert.key.kind, alert.miss_count, alert.elapsed_ms
            );
        }
    }

    pub(crate) fn lock_queue(&self) -> QueueLockGuard<'_> {
        let guard = self.queue_lock.lock().unwrap_or_else(|e| e.into_inner());
        let addr = (&self.queue_lock as *const Mutex<()>) as usize;
        let prev_owner = QUEUE_LOCK_OWNER.with(|owner| owner.replace(addr));
        QueueLockGuard {
            _guard: guard,
            prev_owner,
        }
    }

    fn current_thread_holds_queue_lock(&self) -> bool {
        let addr = (&self.queue_lock as *const Mutex<()>) as usize;
        QUEUE_LOCK_OWNER.with(|owner| owner.get() == addr)
    }

    fn query_nv_checkpoints_if_lost(&self) -> Option<u64> {
        if !self.is_device_lost() {
            return None;
        }
        if self.current_thread_holds_queue_lock() {
            return unsafe {
                self.gpu_markers
                    .query_nv_checkpoints(self.queue)
                    .last()
                    .map(|(_, word)| *word)
            };
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
        loop {
            match self.queue_lock.try_lock() {
                Ok(guard) => {
                    let addr = (&self.queue_lock as *const Mutex<()>) as usize;
                    let prev_owner = QUEUE_LOCK_OWNER.with(|owner| owner.replace(addr));
                    let _tracked = QueueLockGuard {
                        _guard: guard,
                        prev_owner,
                    };
                    return unsafe {
                        self.gpu_markers
                            .query_nv_checkpoints(self.queue)
                            .last()
                            .map(|(_, word)| *word)
                    };
                }
                Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                    let guard = poisoned.into_inner();
                    let addr = (&self.queue_lock as *const Mutex<()>) as usize;
                    let prev_owner = QUEUE_LOCK_OWNER.with(|owner| owner.replace(addr));
                    let _tracked = QueueLockGuard {
                        _guard: guard,
                        prev_owner,
                    };
                    return unsafe {
                        self.gpu_markers
                            .query_nv_checkpoints(self.queue)
                            .last()
                            .map(|(_, word)| *word)
                    };
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    if std::time::Instant::now() >= deadline {
                        return None;
                    }
                    std::thread::yield_now();
                }
            }
        }
    }

    /// What the driver reports about a device loss (`VK_EXT_device_fault`):
    /// its description, faulting addresses and vendor codes. `None` without
    /// the extension, while the device is not lost, or when the driver reports
    /// nothing.
    pub fn device_fault_report(&self) -> Option<String> {
        if !self.optional.device_fault || !self.is_device_lost() {
            return None;
        }
        unsafe {
            let ext = ash::ext::device_fault::Device::new(&self.instance, &self.device);
            let get = ext.fp().get_device_fault_info_ext;
            let mut counts = vk::DeviceFaultCountsEXT::default();
            if get(self.device.handle(), &mut counts, std::ptr::null_mut()) != vk::Result::SUCCESS {
                return None;
            }
            let mut addrs =
                vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
            let mut vendors =
                vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
            counts.vendor_binary_size = 0;
            let mut info = vk::DeviceFaultInfoEXT {
                p_address_infos: addrs.as_mut_ptr(),
                p_vendor_infos: vendors.as_mut_ptr(),
                ..Default::default()
            };
            let r = get(self.device.handle(), &mut counts, &mut info);
            if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
                return None;
            }
            let text = |c: &[std::ffi::c_char]| {
                std::ffi::CStr::from_ptr(c.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            let mut out = format!("device fault: {}", text(&info.description));
            for a in &addrs[..counts.address_info_count as usize] {
                out.push_str(&format!(
                    "
  {:?} at {:#x} (±{:#x})",
                    a.address_type, a.reported_address, a.address_precision
                ));
            }
            for v in &vendors[..counts.vendor_info_count as usize] {
                out.push_str(&format!(
                    "
  vendor {:#x}/{:#x}: {}",
                    v.vendor_fault_code,
                    v.vendor_fault_data,
                    text(&v.description)
                ));
            }
            Some(out)
        }
    }

    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    /// Registers a shader hash and its `.spv` path in the Nsight Aftermath bridge (Item 11).
    pub fn register_aftermath_shader(&self, hash: u64, spv_path: impl Into<String>) {
        self.aftermath
            .lock()
            .unwrap()
            .register_shader(hash, spv_path);
    }

    /// Looks up a previously registered shader `.spv` path in the Aftermath bridge.
    pub fn lookup_aftermath_shader(&self, hash: u64) -> Option<String> {
        self.aftermath
            .lock()
            .unwrap()
            .lookup_shader(hash)
            .map(str::to_owned)
    }

    /// Emits a 64-bit `(submission, list, command, kind)` GPU diagnostic checkpoint/marker
    /// via `VK_NV_device_diagnostic_checkpoints` or `VK_AMD_buffer_marker` (Item 11).
    pub unsafe fn emit_gpu_marker(
        &self,
        cmd: vk::CommandBuffer,
        submission: u16,
        list: u16,
        command: u16,
        kind: u16,
    ) -> u64 {
        self.gpu_markers
            .emit_marker(cmd, submission, list, command, kind)
    }

    /// Marks the start of one draw or dispatch with `pipeline` (when work
    /// markers are on); pass the result to [`Self::end_work`] after it.
    pub(crate) unsafe fn begin_work(
        &self,
        cmd: vk::CommandBuffer,
        pipeline: vk::Pipeline,
        kind: &'static str,
    ) -> Option<u32> {
        if !self.gpu_markers.marks_work() {
            return None;
        }
        let id = crate::pipeline_refused::work::id_of(vk::Handle::as_raw(pipeline));
        let seq = crate::pipeline_refused::work::next(id, kind, vk::Handle::as_raw(cmd));
        self.gpu_markers.mark_work(cmd, seq, false);
        Some(seq)
    }

    pub(crate) unsafe fn end_work(&self, cmd: vk::CommandBuffer, seq: Option<u32>) {
        if let Some(seq) = seq {
            self.gpu_markers.mark_work(cmd, seq, true);
        }
    }

    /// After a device loss: names the pipelines of work the GPU reached but did
    /// not finish. None is refused for it: with Windows' default `TdrDelay` of
    /// 2 s a slow but correct job is reset the same way as a hung one, and
    /// refusing it skips work the title needs. Runs 222-235 refused 28
    /// pipelines so (47 dispatches skipped in run 235, whose objects the title
    /// then read unfilled). Pipelines whose compile crashed the driver are
    /// still refused (`driver_crash`). `STRATA_REFUSE_ON_DEVICE_LOSS=1` refuses
    /// the first one, as before.
    fn blame_lost_work(&self) {
        let Some((reached, finished)) = self.gpu_markers.read_work_marks() else {
            return;
        };
        eprintln!(
            "[strata] device lost: last work reached #{reached}, last finished #{finished} ({})",
            crate::gpu_stall::named(finished)
        );
        let Some(id) = crate::gpu_stall::name_unfinished(reached, finished) else {
            return;
        };
        if crate::envx::var("STRATA_REFUSE_ON_DEVICE_LOSS").is_ok_and(|v| v.trim() == "1") {
            crate::pipeline_refused::driver_crash::record(id);
            eprintln!(
                "[strata] pipeline {id:016x} was running when the device was lost: it is refused from the next run on (STRATA_REFUSE_ON_DEVICE_LOSS=1)"
            );
            return;
        }
        let delay = crate::tdr::read_windows_tdr_registry()
            .tdr_delay_secs
            .map_or_else(|| "not set (2 s)".to_string(), |d| format!("{d} s"));
        eprintln!(
            "[strata] pipeline {id:016x} was running when the device was lost; not refused (a GPU reset can be a slow job past TdrDelay, here {delay})"
        );
    }

    /// Returns the highest-fidelity fault diagnostic backend active on this device.
    pub fn active_fault_backend(&self) -> crate::tdr::FaultMarkerBackend {
        if self.optional.device_fault {
            crate::tdr::FaultMarkerBackend::ExtDeviceFault
        } else {
            self.gpu_markers.backend()
        }
    }

    /// Collects a structured [`crate::tdr::DeviceFaultDiagnostic`] combining
    /// `VK_EXT_device_fault`, `VK_NV_device_diagnostic_checkpoints`, `VK_AMD_buffer_marker`,
    /// and the last software-recorded marker word.
    pub fn collect_device_fault_diagnostic(&self) -> crate::tdr::DeviceFaultDiagnostic {
        let fault_report = self.device_fault_report();
        let nv_marker = self.query_nv_checkpoints_if_lost();
        let amd_marker = self.gpu_markers.read_amd_marker();
        let marker_word = nv_marker
            .or(amd_marker)
            .or_else(|| self.gpu_markers.last_marker_word());
        let backend = if fault_report.is_some() {
            crate::tdr::FaultMarkerBackend::ExtDeviceFault
        } else if nv_marker.is_some() {
            crate::tdr::FaultMarkerBackend::NvCheckpoints
        } else if amd_marker.is_some() {
            crate::tdr::FaultMarkerBackend::AmdBufferMarker
        } else {
            self.gpu_markers.backend()
        };
        let description = fault_report.unwrap_or_else(|| {
            match marker_word.map(crate::tdr::decode_gpu_marker) {
                Some((sub, list, cmd, kind)) => format!(
                    "device lost (backend={backend:?}, last marker sub={sub} list={list} cmd={cmd} kind={kind})"
                ),
                None => format!("device lost (backend={backend:?}, no hardware fault report)"),
            }
        });
        crate::tdr::DeviceFaultDiagnostic::from_marker(backend, marker_word, None, description)
    }

    pub(crate) fn log_device_fault(&self) {
        if self.device_lost.swap(true, Ordering::AcqRel) {
            return;
        }
        let diag = self.collect_device_fault_diagnostic();
        eprintln!("[strata] {}", diag.description);
        self.blame_lost_work();
        if let Some((sub, list, cmd, kind)) = diag.decoded_marker {
            eprintln!(
                "[strata] last GPU marker: submission={sub} list={list} command={cmd} kind={kind}"
            );
        }
        // Persist structured fault diagnostic to crash-log file and any registered callback.
        let log_path = crate::tdr::default_fault_log_path();
        if let Err(err) = crate::tdr::persist_device_fault(&diag, &log_path) {
            eprintln!(
                "[strata] failed to persist GPU fault log to {}: {err}",
                log_path.display()
            );
        }
        // If hardware markers were not active on this run, write the one-shot
        // `fault-markers-next-start` sentinel so the next run auto-arms
        // VK_EXT_device_fault / NV checkpoints / AMD buffer markers.
        let had_hw_markers = self.optional.device_fault
            || self.optional.nv_device_diagnostic_checkpoints
            || self.optional.amd_buffer_marker;
        if !had_hw_markers {
            let sentinel = crate::tdr::FaultMarkerSentinel::default_location();
            if let Err(err) = sentinel.arm_for_next_start(&diag.description) {
                eprintln!(
                    "[strata] failed to arm one-shot fault-markers sentinel at {}: {err}",
                    sentinel.path().display()
                );
            } else {
                eprintln!(
                    "[strata] armed one-shot fault markers for next start ({})",
                    sentinel.path().display()
                );
            }
        }
    }

    /// Record a deferred Synchronization2 UAV memory barrier in the coalescer.
    pub fn push_uav_barrier(&self) {
        self.barriers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_uav();
        self.has_pending_barriers.store(true, Ordering::Release);
    }

    /// Record a deferred Synchronization2 memory barrier derived from D3D12 resource states.
    pub fn push_memory_barrier(&self, state_before: u32, state_after: u32) {
        if state_before == state_after && state_before != 0 {
            return;
        }
        self.barriers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_memory(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
        self.has_pending_barriers.store(true, Ordering::Release);
    }

    /// Snapshot Synchronization2 barrier coalescing telemetry.
    pub fn barrier_stats(&self) -> crate::barriers::BarrierStats {
        self.barriers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    /// Flush all pending coalesced barriers via a single `vkCmdPipelineBarrier2`.
    /// When a persistent batch command buffer is open on this thread, records
    /// the barrier inline with zero queue submission or CPU fence wait.
    pub fn flush_barriers(&self) -> Result<bool, GpuError> {
        if !self.has_pending_barriers.load(Ordering::Acquire) {
            return Ok(false);
        }
        let mut coalescer = self.barriers.lock().unwrap_or_else(|e| e.into_inner());
        if coalescer.is_empty() {
            self.has_pending_barriers.store(false, Ordering::Release);
            return Ok(false);
        }
        let recorded = self.record_barriers_in_batch(&mut coalescer)?;
        if recorded {
            self.has_pending_barriers.store(false, Ordering::Release);
            return Ok(true);
        }
        // No open batch command buffer on this thread: there is no unsubmitted
        // GPU work in flight on this command stream to separate, so discard
        // stale barriers instead of forcing a synchronous `submit_buffers_and_wait`.
        let _ = coalescer.take_counts();
        self.has_pending_barriers.store(false, Ordering::Release);
        Ok(false)
    }

    /// Advance and observe a submission on `queue` in [`TimelineScheduler`].
    pub fn timeline_advance(&self, queue: crate::queues::QueueKind) -> u64 {
        let mut sched = self.scheduler.lock().unwrap_or_else(|e| e.into_inner());
        let plan = sched.plan_submit(queue, vk::PipelineStageFlags2::ALL_COMMANDS);
        sched.observe_completed(queue, plan.signal.value);
        plan.signal.value
    }

    /// Current completed timeline value for `queue`.
    pub fn timeline_completed(&self, queue: crate::queues::QueueKind) -> u64 {
        self.scheduler
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .completed(queue)
    }

    /// Evaluate [`TransientRingTrimmer`] at frame end and return the target
    /// capacity if transient upload/staging rings should be trimmed.
    ///
    /// Usage is recorded every frame; the shrink decision is evaluated once per
    /// [`TRIM_WINDOW_FRAMES`] window (~30 s at 60 Hz).
    pub fn trim_transient_rings(&self, current_bytes: u64, frame: u64) -> Option<u64> {
        let mut trimmer = self.ring_trimmer.lock().unwrap_or_else(|e| e.into_inner());
        trimmer.record_usage(current_bytes);
        if frame == 0 || !frame.is_multiple_of(TRIM_WINDOW_FRAMES) {
            return None;
        }
        trimmer.tick_trim()
    }
}

/// Frames per transient-ring trim evaluation window.
pub const TRIM_WINDOW_FRAMES: u64 = 1800;

/// Held while a device is set up or torn down, one at a time in the process.
///
/// With sparse buffers on, AMD's driver (RX 580) aborts now and then in
/// `vkCreateDescriptorPool` while another thread destroys its own device or
/// instance: 6 of 39 runs of the `shader_loops` tests, none of 40 with the
/// feature off. A title has one device; the tests make many side by side.
struct DeviceChange {
    lock: Option<std::sync::MutexGuard<'static, ()>>,
}

thread_local! {
    /// This thread already holds it: a set-up that fails late drops its runner.
    static CHANGING_DEVICE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl DeviceChange {
    fn begin() -> Self {
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let nested = CHANGING_DEVICE.replace(true);
        Self {
            lock: (!nested).then(|| ONE.lock().unwrap_or_else(|e| e.into_inner())),
        }
    }
}

impl Drop for DeviceChange {
    fn drop(&mut self) {
        if self.lock.is_some() {
            CHANGING_DEVICE.set(false);
        }
    }
}

impl Drop for ComputeRunner {
    fn drop(&mut self) {
        // Background pipeline builds use `self`: let them end first.
        self.gfx_async.drain(std::time::Duration::from_secs(60));
        self.cs_async.drain(std::time::Duration::from_secs(60));
        let _ = self.wait_in_flight();
        let _one = DeviceChange::begin();
        unsafe {
            let _ = self.device.device_wait_idle();
            let kept = std::mem::take(
                &mut *self
                    .detile_scratch
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            let widening = std::mem::take(
                &mut *self
                    .widen_scratch
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            let upscale = std::mem::take(
                &mut *self
                    .upscale_scratch
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            for k in kept.into_iter().chain(widening).chain(upscale).flatten() {
                self.destroy_bda_buffer_now(k.0);
            }
            let pooled = std::mem::take(
                self.staging_pool
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            for (k, _) in pooled {
                self.destroy_bda_buffer_now(k.0);
            }
            let tables = self
                .copy_tables
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .take_all();
            for b in tables {
                self.destroy_bda_buffer_now(b);
            }
            let arenas = self
                .upload_arenas
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .take_all();
            for k in arenas {
                self.destroy_bda_buffer_now(k.0);
            }
            let readbacks = std::mem::take(
                self.cached_reads
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            for k in readbacks {
                self.destroy_bda_buffer_now(k.0);
            }
            for kept in self.card_back.take_buffers() {
                self.destroy_bda_buffer_now(kept);
            }
            let spared = self
                .image_spares
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .drain_all();
            for img in spared {
                self.destroy_image_raw(img);
            }
            self.unbury_all();
            // The device is idle or lost, so every deferred release may run now.
            // Both retire threads must finish before the device is destroyed
            // below; their jobs may still reference it.
            self.submission_runtime
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .bury_aside
                .release_all_after_idle();
            let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
            self.retire_queue.retire(move || {
                let _ = done_tx.send(());
            });
            let _ = done_rx.recv();
            self.stall_watch.stop();
            self.gpu_markers.destroy(&self.device);
            self.sparse_images
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            self.sparse_heap_tiles
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .clear();

            for fence in self.idle_fences.get_mut().unwrap().drain(..) {
                self.device.destroy_fence(fence, None);
            }
            if let Some((sem, _)) = self.batch_timeline.take() {
                self.device.destroy_semaphore(sem, None);
            }
            for (pool, _) in self.idle_recording.get_mut().unwrap().drain(..) {
                self.device.destroy_command_pool(pool, None);
            }
            self.bma_destroy();
            let table = self.pipelines.get_mut().unwrap_or_else(|e| e.into_inner());
            for (_, (module, pipeline)) in table.drain() {
                self.device.destroy_pipeline(pipeline, None);
                self.device.destroy_shader_module(module, None);
            }
            let gfx = self
                .gfx_pipelines
                .get_mut()
                .unwrap_or_else(|e| e.into_inner());
            for (_, (modules, pipeline)) in gfx.drain() {
                self.device.destroy_pipeline(pipeline, None);
                for m in modules {
                    self.device.destroy_shader_module(m, None);
                }
            }
            if let Some((m, p)) = self
                .mesh_rest_pipeline
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                self.device.destroy_pipeline(p, None);
                self.device.destroy_shader_module(m, None);
            }
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            if self.default_cube_view != vk::ImageView::null() {
                self.device.destroy_image_view(self.default_cube_view, None);
            }
            for img in [
                self.default_image.take(),
                self.default_3d.take(),
                self.default_cube.take(),
            ]
            .into_iter()
            .flatten()
            {
                for v in img.alt_views.into_iter().flatten() {
                    self.device.destroy_image_view(v, None);
                }
                self.device.destroy_image_view(img.view, None);
                self.device.destroy_image(img.image, None);
                self.device.free_memory_counted(img.memory, None);
            }
            let blocks = self
                .image_heap
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .take_all();
            for m in blocks {
                self.device.free_memory_counted(m, None);
            }
            self.device.destroy_sampler(self.default_sampler, None);
            self.set_cache
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            let pool = *self.desc_pool.get_mut().unwrap_or_else(|e| e.into_inner());
            self.device.destroy_descriptor_pool(pool, None);
            if let Some(shared) = self.shared.take() {
                shared.destroy(&self.device);
            }
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            if let Some(t) = &self.transfer {
                let pool = *t.pool.lock().unwrap_or_else(|e| e.into_inner());
                self.device.destroy_command_pool(pool, None);
            }
            self.device.destroy_device(None);
            crate::compilemem::forget_budget_device(&self.instance);
            self.instance.destroy_instance(None);
        }
    }
}

/// Which optional device extensions the device lists.
#[derive(Debug, Clone, Copy, Default)]
struct OptionalExtensions {
    shader_clock: bool,
    robustness2: bool,
    custom_border_color: bool,
    index_type_uint8: bool,
    memory_priority: bool,
    pageable_device_local_memory: bool,
    shader_atomic_float: bool,
    shader_image_int64: bool,
    line_rasterization: bool,
    conservative_rasterization: bool,
    sample_locations: bool,
    device_fault: bool,
    nv_device_diagnostic_checkpoints: bool,
    amd_buffer_marker: bool,
    present_id: bool,
    present_wait: bool,
    swapchain_maintenance1: bool,
    maintenance5: bool,
    extended_dynamic_state3: bool,
    shader_object: bool,
    descriptor_buffer: bool,
    push_descriptor: bool,
    unified_image_layouts: bool,
    amd_anti_lag: bool,
    present_timing: bool,
    opacity_micromap: bool,
    cooperative_matrix: bool,
    nv_partitioned_acceleration_structure: bool,
    nv_cluster_acceleration_structure: bool,
}

impl OptionalExtensions {
    fn probe(has: &dyn Fn(&std::ffi::CStr) -> bool) -> Self {
        Self {
            shader_clock: has(ash::khr::shader_clock::NAME),
            robustness2: has(ash::ext::robustness2::NAME),
            custom_border_color: has(ash::ext::custom_border_color::NAME),
            index_type_uint8: has(ash::khr::index_type_uint8::NAME),
            memory_priority: has(ash::ext::memory_priority::NAME),
            pageable_device_local_memory: has(ash::ext::pageable_device_local_memory::NAME),
            shader_atomic_float: has(ash::ext::shader_atomic_float::NAME),
            shader_image_int64: has(ash::ext::shader_image_atomic_int64::NAME),
            line_rasterization: has(ash::khr::line_rasterization::NAME),
            conservative_rasterization: has(ash::ext::conservative_rasterization::NAME),
            sample_locations: has(ash::ext::sample_locations::NAME),
            device_fault: has(ash::ext::device_fault::NAME),
            nv_device_diagnostic_checkpoints: has(ash::nv::device_diagnostic_checkpoints::NAME),
            amd_buffer_marker: has(ash::amd::buffer_marker::NAME),
            present_id: has(ash::khr::present_id::NAME),
            present_wait: has(ash::khr::present_wait::NAME),
            swapchain_maintenance1: has(ash::ext::swapchain_maintenance1::NAME),
            maintenance5: has(ash::khr::maintenance5::NAME),
            extended_dynamic_state3: has(ash::ext::extended_dynamic_state3::NAME),
            shader_object: has(ash::ext::shader_object::NAME),
            descriptor_buffer: has(ash::ext::descriptor_buffer::NAME),
            push_descriptor: has(ash::khr::push_descriptor::NAME),
            unified_image_layouts: has(c"VK_KHR_unified_image_layouts"),
            amd_anti_lag: has(crate::pacing::VK_AMD_ANTI_LAG_NAME),
            present_timing: has(c"VK_EXT_present_timing"),
            opacity_micromap: has(ash::ext::opacity_micromap::NAME),
            cooperative_matrix: has(ash::khr::cooperative_matrix::NAME),
            nv_partitioned_acceleration_structure: has(
                crate::rt_ext::VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_NAME,
            ),
            nv_cluster_acceleration_structure: has(
                crate::rt_ext::VK_NV_CLUSTER_ACCELERATION_STRUCTURE_NAME,
            ),
        }
    }
}

/// Optional device features Strata enabled (each needs its extension and
/// the feature bit; translated shaders and passes check these).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OptionalFeatures {
    /// `VK_KHR_shader_clock`: `s_memtime` (subgroup) / `s_memrealtime` (device).
    pub shader_clock: bool,
    pub shader_device_clock: bool,
    /// `VK_EXT_robustness2` `nullDescriptor`: unbound console descriptors.
    pub null_descriptor: bool,
    /// `VK_EXT_custom_border_color`: S# border colours.
    pub custom_border_color: bool,
    /// `VK_KHR_index_type_uint8`: 8-bit index buffers.
    pub index_type_uint8: bool,
    /// `VK_EXT_memory_priority`.
    pub memory_priority: bool,
    /// `VK_EXT_pageable_device_local_memory`.
    pub pageable_device_local_memory: bool,
    /// `VK_EXT_shader_atomic_float`.
    pub buffer_float32_atomics: bool,
    pub buffer_float32_atomic_add: bool,
    /// `VK_EXT_shader_image_atomic_int64`: 64-bit image atomics.
    pub image_int64_atomics: bool,
    /// `VK_KHR_line_rasterization` (rectangular and Bresenham lines).
    pub line_rasterization: bool,
    /// `VK_EXT_conservative_rasterization`.
    pub conservative_rasterization: bool,
    /// `VK_EXT_sample_locations` (programmable sample positions).
    pub sample_locations: bool,
    /// `VK_EXT_device_fault`: what caused a device loss.
    pub device_fault: bool,
    /// `VK_NV_device_diagnostic_checkpoints`: NVIDIA command-buffer checkpoints.
    pub nv_device_diagnostic_checkpoints: bool,
    /// `VK_AMD_buffer_marker`: AMD command-buffer markers.
    pub amd_buffer_marker: bool,
    /// `VK_KHR_present_id` + `VK_KHR_present_wait`: frame pacing.
    pub present_wait: bool,
    /// `VK_EXT_swapchain_maintenance1`.
    pub swapchain_maintenance1: bool,
    /// `VK_KHR_maintenance5`.
    pub maintenance5: bool,
    /// `VK_EXT_extended_dynamic_state3` (probed capability).
    pub extended_dynamic_state3: bool,
    /// `VK_EXT_shader_object` (probed capability).
    pub shader_object: bool,
    /// `VK_EXT_descriptor_buffer` (probed capability).
    pub descriptor_buffer: bool,
    /// `VK_KHR_push_descriptor` (enabled when supported).
    pub push_descriptor: bool,
    /// `VK_KHR_unified_image_layouts` (probed capability).
    pub unified_image_layouts: bool,
    /// `VK_AMD_anti_lag` (enabled with WSI when supported).
    pub amd_anti_lag: bool,
    /// `VK_EXT_present_timing` (probed capability).
    pub present_timing: bool,
    /// `VK_EXT_opacity_micromap` (alpha-tested `RayQuery` OMM bypass).
    pub opacity_micromap: bool,
    /// `VK_KHR_cooperative_matrix` (hardware matrix cores for neural denoising).
    pub cooperative_matrix: bool,
    /// Hardware supports 16×16×16 FP16 subgroup cooperative matrix GEMM.
    pub coop_matrix_16x16x16_f16: bool,
    /// `VK_NV_partitioned_acceleration_structure` (PTLAS).
    pub nv_partitioned_acceleration_structure: bool,
    /// `VK_NV_cluster_acceleration_structure` (CLAS).
    pub nv_cluster_acceleration_structure: bool,
}

fn driver_cache_size_ok(len: u64) -> bool {
    (32..=512 * 1024 * 1024).contains(&len)
}

fn compatible_pipeline_cache_header(data: &[u8], props: &vk::PhysicalDeviceProperties) -> bool {
    let Some(header) = data.get(..32) else {
        return false;
    };
    let word = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
    (32..=data.len()).contains(&(word(0) as usize))
        && word(4) == 1
        && word(8) == props.vendor_id
        && word(12) == props.device_id
        && header[16..32] == props.pipeline_cache_uuid
}

// The allocation passed to Vulkan must fit within the caller-owned host range.
/// Called with a host range before it is imported for the GPU (the
/// runtime's texture watch opens read-only blocks there).
pub static BEFORE_HOST_IMPORT: std::sync::OnceLock<fn(u64, u64)> = std::sync::OnceLock::new();
/// Called when `vkQueueSubmit` fails with `OUT_OF_DEVICE_MEMORY` after initial
/// reclamation (allows the runtime to disarm read-only watch pages that can
/// block Windows WDDM `MakeResident`).
pub static ON_SUBMIT_OOM: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

fn valid_host_import_range(ptr: usize, size: u64, align: u64, required: u64) -> bool {
    ptr != 0
        && size != 0
        && align != 0
        && (ptr as u64) % align == 0
        && size % align == 0
        && required <= size
        && usize::try_from(size)
            .ok()
            .and_then(|len| ptr.checked_add(len))
            .is_some()
}

#[cfg(test)]
mod host_import_range_tests {
    use super::valid_host_import_range;

    #[test]
    fn import_never_extends_past_owned_host_pages() {
        assert!(valid_host_import_range(0x1000, 0x2000, 0x1000, 0x2000));
        assert!(!valid_host_import_range(0x1000, 0x2000, 0x1000, 0x3000));
        assert!(!valid_host_import_range(0, 0x2000, 0x1000, 0));
        assert!(!valid_host_import_range(0x1001, 0x2000, 0x1000, 0));
        assert!(!valid_host_import_range(0x1000, 0x2001, 0x1000, 0));
        assert!(!valid_host_import_range(
            usize::MAX - 0xfff,
            0x1000,
            0x1000,
            0
        ));
    }
}

#[cfg(test)]
mod driver_cache_tests {
    use super::*;

    #[test]
    fn driver_cache_size_accepts_warm_rx580_cache() {
        assert!(driver_cache_size_ok(68_779_992));
        assert!(!driver_cache_size_ok(31));
        assert!(!driver_cache_size_ok(u64::MAX));
    }

    #[test]
    #[ignore = "requires a compatible local Vulkan driver cache"]
    fn load_existing_driver_cache() {
        let file = std::env::var_os("STRATA_TEST_DRIVER_CACHE").expect("cache path");
        let runner = ComputeRunner::new().expect("Vulkan device");
        assert!(
            runner
                .load_pipeline_cache(std::path::Path::new(&file))
                .unwrap()
        );
    }

    #[test]
    fn driver_cache_header_rejects_incompatible_identity_and_truncation() {
        let props = vk::PhysicalDeviceProperties {
            vendor_id: 0x1234,
            device_id: 0x9876,
            pipeline_cache_uuid: [0x23; vk::UUID_SIZE],
            ..Default::default()
        };
        let mut header: Vec<_> = [32u32, 1, props.vendor_id, props.device_id]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        header.extend_from_slice(&props.pipeline_cache_uuid);
        assert!(compatible_pipeline_cache_header(&header, &props));
        assert!(!compatible_pipeline_cache_header(&header[..31], &props));
        for i in [0, 4, 8, 12, 16, 31] {
            header[i] ^= 0x80;
            assert!(
                !compatible_pipeline_cache_header(&header, &props),
                "header byte {i}"
            );
            header[i] ^= 0x80;
        }
    }

    #[test]
    fn runner_aftermath_registration_and_fault_diagnostic_wiring() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        runner.register_aftermath_shader(0xDEAD_C0DE, "shaders/deadcode.spv");
        assert_eq!(
            runner.lookup_aftermath_shader(0xDEAD_C0DE).as_deref(),
            Some("shaders/deadcode.spv")
        );
        assert_eq!(runner.lookup_aftermath_shader(0x1111), None);

        let _backend = runner.active_fault_backend();
        let diag = runner.collect_device_fault_diagnostic();
        assert!(!diag.description.is_empty());
    }

    #[test]
    fn lock_queue_tracks_and_restores_ownership() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        assert!(!runner.current_thread_holds_queue_lock());
        {
            let _guard = runner.lock_queue();
            assert!(runner.current_thread_holds_queue_lock());
        }
        assert!(!runner.current_thread_holds_queue_lock());
    }

    #[test]
    fn device_fault_report_is_none_while_device_is_alive() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        assert!(!runner.is_device_lost());
        assert!(runner.device_fault_report().is_none());
        assert!(runner.query_nv_checkpoints_if_lost().is_none());
    }
}

// ============================================================================
// Live GPU Submission Runtime Wiring (Items 1-40 & F4 LiveDebugMenu)
// ============================================================================

/// Coordinator owning GPU submission, pipeline, descriptor, aliasing, upload
/// and F4 debug overlay helpers.
///
/// Live-path status (audited 2026-12-04): the runtime is constructed and owned
/// by every [`ComputeRunner`], but no production code calls
/// [`ComputeRunner::on_frame_begin`] or [`ComputeRunner::with_submission_runtime`];
/// only tests drive these helpers. Ownership therefore does not establish that
/// any helper here affects recording, submission or retirement. The live
/// submission paths (`submit_buffers_and_wait_checked`, `submit_compute_handoff`,
/// sparse binds) wait on their fence before returning, so objects they use are
/// idle when those calls return. The exceptions with GPU work outstanding after
/// return are pending texture uploads (fence plus `finish_upload`) and display
/// slots, which retire through their own fences, not through this runtime.
///
/// [`Self::bury_aside`] provides fence-gated release ([`crate::submit_prep::BuryAsideThread::bury_after`]);
/// `on_frame_begin` releases entries whose fence completed, and dropping the
/// runner drains it after `vkDeviceWaitIdle`.
pub struct GpuSubmissionRuntime {
    pub scheduler: crate::queues::TimelineScheduler,
    pub async_relay: crate::async_relay::AsyncComputeRelay,
    pub submit_prep: crate::submit_prep::SubmissionPrepCache,
    pub land_recycler: crate::submit_prep::AsyncLandRecycler,
    pub bury_aside: crate::submit_prep::BuryAsideThread,
    pub indirect_batch: crate::indirect_upload::IndirectBatchRecorder,
    pub list_pool: crate::thin_list::ListCreatePool,
    pub pso_budget: crate::pso_async::BindStallBudget,
    pub pipeline_forecaster: crate::pipeline_forecast::PipelineForecaster,
    pub refused_pipelines: crate::pipeline_refused::RefusedPipelineBlacklist,
    pub leave_out: crate::passes::LeaveOutFilter,
    pub flash_recorder: crate::flashrec::FlashRingRecorder,
    pub placed_copy: crate::placed_copy::PlacedCopyTracker,
    pub texture_pool: crate::image_pool::BestFitTexturePool,
    pub transient_aliaser: crate::alias_rt::TransientTargetAliaser,
    pub stream_bounds: crate::gpu_safety::LiveTextureStreamIndex,
    pub inplace_tracker: crate::inplace::GuestInPlaceTracker,
    pub send_slab: crate::send_slab::SendOwnSlab,
    pub shadow_pool: crate::shadow_pool::ShadowExactPool,
    pub f4_debug: crate::overlay::F4DebugOverlayHost,
    pub prelude_batch: crate::async_submit::PreludeBatch,
    // --- Category 1.2 - 1.16 & Category 3 GPU-side live wiring ---
    pub relaxed_cast_mirrors: crate::bindless::RelaxedCastMirrorTable,
    pub depth_twins: crate::depth_twin::DepthTwinRegistry,
    pub inplace_slot_guard: crate::depth_twin::InplaceSlotGuard,
    pub depth_twins_enabled: bool,
    pub barrier_batcher: crate::barriers::ConsecutiveBarrierBatcher,
    pub smart_barriers: crate::barriers::SmartBarrierTracker,
    pub crash_guard: crate::pipeline_refused::CompilerCrashGuard,
    pub bg_cache_writer: crate::pipeline_refused::BackgroundPipelineCacheWriter,
    pub global_pipeline_gate: crate::pso_async::GlobalPipelineGate,
    pub shared_wait_budget: crate::pso_async::SharedPipelineWaitBudget,
    pub open_reuse: crate::thin_list::HostCommandListOpenReuse,
    pub prelude_recovery: crate::submit_prep::NonStickyPrelude<u64>,
    pub lean_submit: crate::submit_prep::LeanSubmitOffloader,
    pub framegen_config: crate::framegen::FsrFrameGenConfig,
    pub face_mesh_relocation: crate::exec_opt::FaceMeshRelocationConfig,
    pub dynamic_descriptor_pool: crate::descriptors::DynamicDescriptorChunkPool,
    pub live_reserved_pool: crate::sparse_alias::LiveReservedTexturePool,
    pub bvh_one_arena: bool,
    pub bvh_read_guard: crate::raytracing::Bvh64ReadBarrierGuard,
    pub bvh_loop_probe: crate::raytracing::BvhLoopProbe,
    pub rt_toggles: crate::raytracing::RtShaderToggles,
    pub bvh_quarantine: crate::raytracing::BvhQuarantineTable,
    pub ray_telemetry: crate::raytracing::RayIntersectionTelemetry,
    pub lost_work: crate::lost::LostWorkTracker,
    pub retained_views: crate::descriptors::RetainedTextureViews,
}

impl Default for GpuSubmissionRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuSubmissionRuntime {
    pub fn new() -> Self {
        Self {
            scheduler: crate::queues::TimelineScheduler::new(),
            async_relay: crate::async_relay::AsyncComputeRelay::default(),
            submit_prep: crate::submit_prep::SubmissionPrepCache::default(),
            land_recycler: crate::submit_prep::AsyncLandRecycler::default(),
            bury_aside: crate::submit_prep::BuryAsideThread::spawn(
                crate::submit_prep::bury_aside_enabled(),
            ),
            indirect_batch: crate::indirect_upload::IndirectBatchRecorder::new(),
            list_pool: crate::thin_list::ListCreatePool::default(),
            pso_budget: crate::pso_async::BindStallBudget::default(),
            pipeline_forecaster: crate::pipeline_forecast::PipelineForecaster::default(),
            refused_pipelines: crate::pipeline_refused::RefusedPipelineBlacklist::default(),
            leave_out: crate::passes::LeaveOutFilter::from_env(),
            flash_recorder: crate::flashrec::FlashRingRecorder::default(),
            placed_copy: crate::placed_copy::PlacedCopyTracker::new(
                crate::placed_copy::placed_copied_enabled_from(|k| crate::envx::var(k).ok()),
            ),
            texture_pool: crate::image_pool::BestFitTexturePool::from_env(),
            transient_aliaser: crate::alias_rt::TransientTargetAliaser::default(),
            stream_bounds: crate::gpu_safety::LiveTextureStreamIndex::default(),
            inplace_tracker: crate::inplace::GuestInPlaceTracker::default(),
            send_slab: crate::send_slab::SendOwnSlab::from_env(),
            shadow_pool: crate::shadow_pool::ShadowExactPool::default(),
            f4_debug: crate::overlay::F4DebugOverlayHost::new(),
            prelude_batch: crate::async_submit::PreludeBatch::default(),
            relaxed_cast_mirrors: crate::bindless::RelaxedCastMirrorTable::default(),
            depth_twins: crate::depth_twin::DepthTwinRegistry::default(),
            inplace_slot_guard: crate::depth_twin::InplaceSlotGuard::default(),
            depth_twins_enabled: crate::depth_twin::depth_twins_enabled(),
            barrier_batcher: crate::barriers::ConsecutiveBarrierBatcher::default(),
            smart_barriers: crate::barriers::SmartBarrierTracker::from_env(),
            crash_guard: crate::pipeline_refused::CompilerCrashGuard::default(),
            bg_cache_writer: crate::pipeline_refused::BackgroundPipelineCacheWriter::spawn(
                std::time::Duration::from_secs(5),
            ),
            global_pipeline_gate: crate::pso_async::GlobalPipelineGate::default(),
            shared_wait_budget: crate::pso_async::SharedPipelineWaitBudget::new(
                std::time::Duration::from_millis(80),
                std::time::Duration::from_millis(2),
            ),
            open_reuse: crate::thin_list::HostCommandListOpenReuse::new(
                crate::thin_list::fresh_open_enabled(),
            ),
            prelude_recovery: crate::submit_prep::NonStickyPrelude::new(),
            lean_submit: crate::submit_prep::LeanSubmitOffloader::default(),
            framegen_config: crate::framegen::FsrFrameGenConfig::default(),
            face_mesh_relocation: crate::exec_opt::FaceMeshRelocationConfig::from_env(),
            dynamic_descriptor_pool: crate::descriptors::DynamicDescriptorChunkPool::from_env(
                65_536,
            ),
            live_reserved_pool: crate::sparse_alias::LiveReservedTexturePool::from_env(),
            bvh_one_arena: crate::raytracing::bvh_one_arena_enabled(),
            bvh_read_guard: crate::raytracing::Bvh64ReadBarrierGuard::default(),
            bvh_loop_probe: crate::raytracing::BvhLoopProbe::default(),
            rt_toggles: crate::raytracing::RtShaderToggles::from_env(),
            bvh_quarantine: crate::raytracing::BvhQuarantineTable::from_env(),
            ray_telemetry: crate::raytracing::RayIntersectionTelemetry::from_env(),
            lost_work: crate::lost::LostWorkTracker::default(),
            retained_views: crate::descriptors::RetainedTextureViews::default(),
        }
    }

    /// Frame-boundary hook: guards PSO wait-budget reset against stale frame numbers,
    /// resets per-frame dynamic descriptor chunks & smart barriers, checks frame-recorder
    /// timeout, recycles completed landed chunks and runs fence-gated releases.
    ///
    /// `completed_fence` must be a value the caller observed complete on the
    /// same timeline used for `land_recycler` and `bury_aside.bury_after`.
    pub fn on_frame_begin(&mut self, frame_num: u64, completed_fence: u64) {
        self.pso_budget.reset_frame_checked(frame_num);
        self.shared_wait_budget.reset_frame_monotonic(frame_num);
        self.dynamic_descriptor_pool.reset_frame();
        self.smart_barriers.reset();
        self.flash_recorder.check_capture_timeout();
        self.land_recycler.recycle_completed(completed_fence);
        self.bury_aside.release_completed(completed_fence);
        let _ = self.retained_views.retire_completed(completed_fence);
        for alert in self
            .lost_work
            .poll_non_recoveries(std::time::Instant::now())
        {
            eprintln!(
                "[strata-gpu] lost-work non-recovery: pipeline={:#018x} kind={:?} misses={} elapsed={}ms",
                alert.key.pipeline_hash, alert.key.kind, alert.miss_count, alert.elapsed_ms
            );
        }
    }

    /// Syncs bindless relaxed-cast mirrors after a primary target write (Item 1.2).
    pub fn sync_relaxed_cast_mirrors(&mut self, primary_va: u64) -> Vec<u64> {
        self.relaxed_cast_mirrors.mirrors_to_sync(primary_va)
    }

    /// Computes effective VRAM headroom crediting reusable pool holes and selects
    /// sparse pooled heaps to drain when VRAM is tight (Item 1.2).
    pub fn evaluate_vram_pool_holes(
        &self,
        budget_bytes: u64,
        used_bytes: u64,
        heaps: &[crate::bindless::PooledHeapEntry],
    ) -> (u64, Vec<u64>) {
        let room = crate::bindless::vram_room_with_pool_holes(budget_bytes, used_bytes, heaps);
        let drain = crate::bindless::select_sparse_heaps_to_drain(heaps);
        (room, drain)
    }

    /// Registers a depth-UAV colour twin when `STRATA_DEPTH_TWINS` is enabled and
    /// `guest_fmt` is in `118..=120`, guarding the in-place slot (Item 1.3).
    pub fn register_depth_uav_twin_for_guest_fmt(
        &mut self,
        descriptors: &mut crate::descriptors::DescriptorState,
        depth_resource_id: u64,
        slot: u32,
        width: u32,
        height: u32,
        guest_fmt: u32,
        epoch: u64,
    ) -> Option<crate::depth_twin::DepthUavColourTwin> {
        if !self.depth_twins_enabled {
            return None;
        }
        let fmt = crate::depth_twin::depth_twin_format_for_guest_fmt(guest_fmt)?;
        self.inplace_slot_guard.set_slot_active(slot, true);
        Some(descriptors.register_depth_uav_twin(
            &mut self.depth_twins,
            depth_resource_id,
            width,
            height,
            fmt,
            epoch,
        ))
    }

    /// Flushes queued async compute relay dispatches into a [`RelayFlushPlan`] (Item 1.4).
    pub fn flush_async_relay(
        &mut self,
        graphics_consumes_result: bool,
    ) -> Option<crate::async_relay::RelayFlushPlan> {
        self.async_relay
            .flush(&mut self.scheduler, graphics_consumes_result)
    }

    /// Flushes coalesced indirect draws/dispatches into a [`CoalescedIndirectFlush`] (Item 1.4).
    pub fn flush_indirect_coalesced(
        &mut self,
    ) -> Option<crate::indirect_upload::CoalescedIndirectFlush> {
        self.indirect_batch.flush()
    }

    /// Normalizes 1D mesh dispatches `(x, 0, 0) -> (x, 1, 1)` when enabled (Item 1.4).
    pub fn normalize_mesh_dispatch_1d(&self, x: u32, y: u32, z: u32) -> (u32, u32, u32) {
        crate::indirect_upload::normalize_dispatch_mesh_1d(
            x,
            y,
            z,
            crate::indirect_upload::mesh_one_dim_enabled(),
        )
    }

    /// Ensures the non-sticky submission prelude is initialized with OOM reclaim recovery (Item 1.6).
    pub fn ensure_prelude_with_recovery<E, FCreate, FReclaim, FIdle>(
        &self,
        create: FCreate,
        reclaim: FReclaim,
        idle_gpu: FIdle,
    ) -> Result<bool, E>
    where
        FCreate: FnMut() -> Result<u64, E>,
        FReclaim: FnMut(),
        FIdle: FnMut(),
    {
        self.prelude_recovery
            .get_or_try_init_with_recovery(create, reclaim, idle_gpu)
    }

    /// Prepares a BVH64 address for hardware read, returning `(promoted_residency, need_uav_barrier)` (Item 3.5).
    pub fn prepare_bvh64_read(&mut self, bvh_va: u64) -> (bool, bool) {
        self.bvh_read_guard
            .ensure_memory_ready_for_bvh64_read(bvh_va)
    }

    /// Plans multi-queue Graphics + Async Compute submission via `TwoQueuePlanner` (Item 25).
    pub fn plan_frame_queues(
        &mut self,
        passes: &[crate::two_queues::PlannedPass],
    ) -> crate::two_queues::TwoQueuePlan {
        self.scheduler.plan_two_queues(passes)
    }

    /// Applies HD CAS 9-tap sharpening on a rendered RGBA frame through `ComputeRunner` (Item 18).
    pub fn apply_cas_9tap_sharpening(
        runner: &ComputeRunner,
        src_rgba: &[u8],
        width: u32,
        height: u32,
        sharpness: f32,
        shadow_lift: f32,
    ) -> Result<Vec<u8>, GpuError> {
        crate::passes::run_cas_9tap(runner, src_rgba, width, height, sharpness, shadow_lift)
    }

    /// Plans GPU compute BCPack decoding / detiling for a texture upload (Item 27).
    pub fn plan_gpu_decode_upload(
        &self,
        block_count: u32,
        bc_format: u16,
    ) -> crate::gpu_decode::BcpackGpuDispatchPlan {
        crate::gpu_decode::BcpackGpuDispatchPlan::plan(block_count, bc_format)
    }
}

#[cfg(test)]
mod submission_runtime_tests {
    use super::*;

    #[test]
    fn gpu_submission_runtime_wires_all_subsystems() {
        let mut rt = GpuSubmissionRuntime::new();
        rt.on_frame_begin(1, 0);
        // Stale frame number does not reset budget.
        assert!(!rt.pso_budget.reset_frame_checked(1));
        assert_eq!(rt.pso_budget.stale_frame_resets_ignored(), 1);

        // F4 live debug menu toggle.
        assert!(rt.f4_debug.on_f4_pressed());
        assert!(!rt.f4_debug.active_lines().is_empty());

        // List create pool reuse.
        let l = rt.list_pool.acquire();
        rt.list_pool.release(l);
        let _ = rt.list_pool.acquire();
        assert_eq!(rt.list_pool.reuses, 1);

        // Two-queue planner wired through TimelineScheduler.
        let plan = rt.plan_frame_queues(&[]);
        assert!(plan.assignments.is_empty());
    }

    #[test]
    fn frame_boundary_releases_only_fence_completed_objects() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let mut rt = GpuSubmissionRuntime::new();
        let released = std::sync::Arc::new(AtomicU32::new(0));
        for fence in [3u64, 8] {
            let counter = std::sync::Arc::clone(&released);
            rt.bury_aside
                .bury_after(fence, move || {
                    counter.fetch_add(1, Ordering::SeqCst);
                })
                .unwrap();
        }
        rt.on_frame_begin(1, 2);
        rt.bury_aside.wait_for_dispatched();
        assert_eq!(released.load(Ordering::SeqCst), 0);
        rt.on_frame_begin(2, 3);
        rt.bury_aside.wait_for_dispatched();
        assert_eq!(released.load(Ordering::SeqCst), 1);
        assert_eq!(rt.bury_aside.pending_count(), 1);
        rt.bury_aside.release_all_after_idle();
        assert_eq!(released.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn items_1_2_through_1_16_and_3_1_through_3_8_wired_and_tested() {
        let mut rt = GpuSubmissionRuntime::new();
        rt.on_frame_begin(1, 0);

        // 1.2: RelaxedCastMirrorTable, vram_room_with_pool_holes, select_sparse_heaps_to_drain
        rt.relaxed_cast_mirrors.register_mirror(0x2000, 28, 501);
        assert_eq!(rt.sync_relaxed_cast_mirrors(0x2000), vec![501]);
        let heaps = [
            crate::bindless::PooledHeapEntry {
                heap_id: 10,
                total_bytes: 100,
                live_bytes: 90,
                reusable_hole_bytes: 5,
            },
            crate::bindless::PooledHeapEntry {
                heap_id: 20,
                total_bytes: 100,
                live_bytes: 15,
                reusable_hole_bytes: 70,
            },
        ];
        let (room, drain) = rt.evaluate_vram_pool_holes(200, 200, &heaps);
        assert_eq!(room, 75);
        assert_eq!(drain, vec![20]);

        // 1.3: Depth-UAV colour twin + InplaceSlotGuard + STRATA_DEPTH_TWINS
        assert!(crate::depth_twin::depth_twins_enabled_from(|_| None));
        assert!(!crate::depth_twin::depth_twins_enabled_from(|k| (k
            == "STRATA_DEPTH_TWINS")
            .then(|| "0".into())));
        let mut descs = crate::descriptors::DescriptorState::default();
        let twin =
            rt.register_depth_uav_twin_for_guest_fmt(&mut descs, 0x9000, 7, 1920, 1080, 118, 1);
        assert!(twin.is_some());
        assert!(!rt.inplace_slot_guard.can_reclaim_slot(7));

        // 1.4: ConsecutiveBarrierBatcher, RelayFlushPlan, CoalescedIndirectFlush, normalize_dispatch_mesh_1d
        rt.barrier_batcher
            .push_transition(crate::barriers::ResourceTransition {
                resource_id: 1,
                subresource: 0,
                before_state: 0,
                after_state: 1,
                is_committed: true,
            });
        assert!(rt.barrier_batcher.flush().is_some());
        rt.indirect_batch
            .record_rec(crate::indirect_upload::IndirectBatchRecord {
                signature_id: 1,
                arg_buffer_va: 0x4000,
                count_buffer_va: None,
                max_count: 4,
                is_dispatch: true,
            });
        assert!(rt.flush_indirect_coalesced().is_some());
        assert_eq!(rt.normalize_mesh_dispatch_1d(64, 0, 0), (64, 1, 1));

        // 1.5: BackgroundPipelineCacheWriter, CompilerCrashGuard, GlobalPipelineGate
        assert!(rt.bg_cache_writer.is_writer_active());
        assert!(rt.global_pipeline_gate.remaining() > std::time::Duration::ZERO);
        let _ = &rt.crash_guard;

        // 1.6: HostCommandListOpenReuse & NonStickyPrelude
        let _ = rt.open_reuse.begin_or_reuse();
        let mut tries = 0u32;
        let val = rt.ensure_prelude_with_recovery(
            || {
                tries += 1;
                if tries == 1 { Err("oom") } else { Ok(42u64) }
            },
            || {},
            || {},
        );
        assert_eq!(val, Ok(true));

        // 1.7: SmartBarrierTracker
        assert!(crate::barriers::smart_barriers_enabled_from(|_| None));
        assert!(!crate::barriers::smart_barriers_enabled_from(|k| (k
            == "STRATA_SMART_BARRIERS")
            .then(|| "0".into())));
        let mut sb = crate::barriers::SmartBarrierTracker::new(true);
        assert!(sb.should_emit_transition(1, 0, 4, false));
        assert!(!sb.should_emit_transition(1, 0, 4, false));
        assert_eq!(sb.elided_count, 1);

        // 1.8: Multi-frame-gen multiplier (STRATA_FRAMEGEN_FRAMES / STRATA_FRAMEGEN_FRAMES)
        assert_eq!(
            crate::framegen::framegen_frames_override_from(
                |k| (k == "STRATA_FRAMEGEN_FRAMES").then(|| "3".into())
            ),
            Some(3)
        );
        assert_eq!(
            crate::framegen::framegen_frames_override_from(
                |k| (k == "STRATA_FRAMEGEN_FRAMES").then(|| "9".into())
            ),
            Some(4)
        );

        // 1.9: exec_opt defaults & face-mesh relocation
        let default_skip = crate::exec_opt::NonRtPassSkipList::default();
        assert!(!default_skip.skip_decal_defrag());
        assert!(!default_skip.skip_heat_haze());
        let ultra_skip = crate::exec_opt::NonRtPassSkipList::ultra_performance();
        assert!(!ultra_skip.skip_decal_defrag());
        assert!(ultra_skip.skip_heat_haze());
        let face_cfg = crate::exec_opt::FaceMeshRelocationConfig::from_lookup(|k| {
            (k == "STRATA_FACES_FIX").then(|| "1".into())
        });
        assert!(face_cfg.enabled);

        // 1.10 & 1.14: Dynamic descriptor chunking, read-lock window lookup, in_shader_heap
        assert_eq!(crate::descriptors::dynamic_chunk_slots_from(|_| None), 256);
        let mut chunk = crate::descriptors::ThreadDescriptorChunk::default();
        let s0 = rt
            .dynamic_descriptor_pool
            .alloc_for_thread(&mut chunk, 4)
            .unwrap();
        let s1 = rt
            .dynamic_descriptor_pool
            .alloc_for_thread(&mut chunk, 4)
            .unwrap();
        assert_eq!((s0, s1), (0, 4));
        let win_cache = crate::descriptors::ReadLockWindowCache::<u64, u32>::default();
        assert_eq!(win_cache.get_or_build(1, || 99), 99);
        assert!(!crate::descriptors::in_shader_heap(
            0x1000, 0x1000, 0x1000, 0
        ));
        assert!(!crate::descriptors::in_shader_heap(
            0x1000,
            0x1000,
            u64::MAX - 4,
            16
        ));
        assert!(crate::descriptors::in_shader_heap(
            0x1000, 0x1000, 0x1200, 0x100
        ));

        // 1.11: SharedPipelineWaitBudget cross-thread floor & monotonic guard
        assert!(!rt.shared_wait_budget.reset_frame_monotonic(1));
        assert_eq!(rt.shared_wait_budget.stale_resets_ignored(), 1);
        rt.shared_wait_budget
            .charge_elapsed(std::time::Duration::from_millis(100));
        let (allowed, _) = rt
            .shared_wait_budget
            .begin_wait(std::time::Duration::from_millis(10));
        assert_eq!(allowed, std::time::Duration::from_millis(2));

        // 1.12: LeanSubmitOffloader
        assert!(crate::submit_prep::lean_submit_enabled_from(|_| None));
        let inline_lean = crate::submit_prep::LeanSubmitOffloader::spawn(false);
        inline_lean.offload(|| {});
        assert_eq!(inline_lean.offloaded_count(), 1);

        // 1.13: repair_shaders skips untranslatable shaders
        let (repaired, rep) = crate::pipeline_refused::repair_shaders(
            &[(1u64, true), (2u64, false), (3u64, true)],
            |_h, &ok| if ok { Ok(123u32) } else { Err("bad op") },
        );
        assert_eq!(repaired.len(), 2);
        assert_eq!(rep.skipped.len(), 1);
        assert_eq!(rep.skipped[0].0, 2);

        // 1.15: LiveReservedTexturePool + MappingUnmarked + consumer wait
        let mut pool = crate::sparse_alias::LiveReservedTexturePool::new(true);
        pool.release_to_spare_pool(0x8000, 0);
        assert_eq!(pool.acquire_spare(0), Some(0x8000));
        assert_eq!(
            pool.record_tile_mapping_signal(0x8000, 5, false),
            crate::sparse_alias::TileMappingSignalState::MappingUnmarked
        );
        assert_eq!(
            pool.required_consumer_wait(0x8000, 1),
            crate::sparse_alias::ConsumerMappingWait::MappingFailed
        );
        pool.record_tile_mapping_signal(0x8000, 9, true);
        assert_eq!(
            pool.required_consumer_wait(0x8000, 5),
            crate::sparse_alias::ConsumerMappingWait::WaitFor(9)
        );

        // 1.16: SplitDispatchChain
        let chain = crate::indirect_upload::SplitDispatchChain::new(
            crate::indirect_upload::DispatchChainKind::TwoPassMeshProducer,
            vec![
                crate::indirect_upload::DispatchChainPiece {
                    piece_index: 0,
                    shader_hash: 1,
                    groups: [8, 1, 1],
                    writes_scratch_uav: true,
                },
                crate::indirect_upload::DispatchChainPiece {
                    piece_index: 1,
                    shader_hash: 2,
                    groups: [8, 1, 1],
                    writes_scratch_uav: false,
                },
            ],
        );
        let mut barriers = 0u32;
        let exec = chain.execute(|_| {}, || barriers += 1);
        assert_eq!(exec.pieces_dispatched, 2);
        assert_eq!(exec.uav_barriers_emitted, 1);
        assert_eq!(barriers, 1);

        // 3.1 & 3.5: BVH one arena + Bvh64ReadBarrierGuard + BvhLoopProbe
        let _ = rt.bvh_one_arena;
        rt.bvh_read_guard.mark_bvh_written(0xA000);
        assert_eq!(rt.prepare_bvh64_read(0xA000), (true, true));
        let _ = &rt.bvh_loop_probe;

        // 3.6: Reflections transparent vs opaque miss
        assert!(crate::raytracing::should_run_reflection_miss_program(
            crate::raytracing::ReflectionMissLayer::Transparent,
            true,
        ));
        assert!(!crate::raytracing::should_run_reflection_miss_program(
            crate::raytracing::ReflectionMissLayer::Opaque,
            true,
        ));

        // 3.7: Granular RT shader toggles
        let toggles = crate::raytracing::RtShaderToggles::from_lookup(|k| match k {
            "STRATA_SKIP_RT_SHADOW" => Some("1".into()),
            "STRATA_RT_HAIR_VB" => Some("0".into()),
            _ => None,
        });
        assert!(toggles.skip_rt_shadow);
        assert!(!toggles.rt_hair_vb);
        assert!(toggles.rt_trace);

        // 3.8: BVH quarantine & ray intersection telemetry
        let mut q = crate::raytracing::BvhQuarantineTable::new(true);
        q.quarantine(0xBEEF);
        assert!(q.is_quarantined(0xBEEF));
        let mut tel = crate::raytracing::RayIntersectionTelemetry::new(true);
        tel.record(crate::raytracing::RayIntersectionSample {
            frame: 1,
            shader_hash: 0x1234,
            rays_traced: 64,
            box_tests: 256,
            tri_tests: 32,
            hits: 12,
        });
        assert_eq!(tel.samples().len(), 1);
    }
}

#[cfg(test)]
mod tier_pick_tests {
    use super::*;
    use crate::memory::{HeapTopology, MemoryTier, fake_heaps::*};

    #[test]
    fn mirror_avoids_bar_heap_on_discrete() {
        let t = HeapTopology::new(nvidia_no_rebar(), false);
        // type 0 = pure VRAM, type 3 = 246 MiB BAR.
        assert_eq!(
            pick_tier_memory_type(&t, MemoryTier::VramMirror, 0b1111, "t").unwrap(),
            0
        );
    }

    #[test]
    fn upload_avoids_device_local_and_respects_type_bits() {
        let t = HeapTopology::new(nvidia_no_rebar(), false);
        let i = pick_tier_memory_type(&t, MemoryTier::HostUpload, 0b1111, "t").unwrap();
        assert_eq!(i, 1); // HV|HC, uncached
        // Only the BAR type allowed: demoted but still served.
        assert_eq!(
            pick_tier_memory_type(&t, MemoryTier::HostUpload, 0b1000, "t").unwrap(),
            3
        );
    }

    #[test]
    fn no_acceptable_type_is_error_not_panic() {
        let t = HeapTopology::new(nvidia_no_rebar(), false);
        assert!(matches!(
            pick_tier_memory_type(&t, MemoryTier::HostUpload, 0b0001, "t"),
            Err(GpuError::NoDevice)
        ));
        assert!(pick_tier_memory_type(&t, MemoryTier::VramMirror, 0, "t").is_err());
        let empty = HeapTopology::new(vk::PhysicalDeviceMemoryProperties::default(), false);
        assert!(pick_tier_memory_type(&empty, MemoryTier::VramMirror, u32::MAX, "t").is_err());
    }

    #[test]
    fn apu_carveout_mirror_uses_shared_pool() {
        let t = HeapTopology::new(apu_carveout(), true);
        assert_eq!(
            pick_tier_memory_type(&t, MemoryTier::VramMirror, 0b111, "t").unwrap(),
            1
        );
    }

    #[test]
    fn sliced_fence_wait_triggers_hang_diagnostic_after_10s_and_bails_on_fault() {
        let mut slices_called = 0u32;
        let mut hang_warnings = Vec::new();
        let res = wait_fence_sliced_driver(
            FENCE_WAIT_SLICE_NS,
            FENCE_HANG_WARN_SECS * 1_000_000_000,
            |slice_ns| {
                assert_eq!(slice_ns, FENCE_WAIT_SLICE_NS);
                slices_called += 1;
                Err(vk::Result::TIMEOUT)
            },
            || false,
            |elapsed_ns| {
                hang_warnings.push(elapsed_ns);
                // Signal fault detected on first 10s diagnostic check.
                true
            },
        );
        assert_eq!(res, Err(vk::Result::ERROR_DEVICE_LOST));
        // 7 slices * 1.5 s = 10.5 s >= 10 s threshold.
        assert_eq!(slices_called, 7);
        assert_eq!(hang_warnings, vec![7 * FENCE_WAIT_SLICE_NS]);
    }

    #[test]
    fn sliced_fence_wait_returns_ok_when_fence_signals_before_hang_threshold() {
        let mut slices = 0u32;
        let mut warned = false;
        let res = wait_fence_sliced_driver(
            FENCE_WAIT_SLICE_NS,
            FENCE_HANG_WARN_SECS * 1_000_000_000,
            |_| {
                slices += 1;
                if slices >= 3 {
                    Ok(())
                } else {
                    Err(vk::Result::TIMEOUT)
                }
            },
            || false,
            |_| {
                warned = true;
                false
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(slices, 3);
        assert!(!warned);
    }

    #[test]
    fn submission_runtime_wires_lost_work_tracker() {
        let mut rt = GpuSubmissionRuntime::new();
        rt.lost_work = crate::lost::LostWorkTracker::new(true, std::time::Duration::ZERO);
        let key = crate::lost::LostWorkKey {
            pipeline_hash: 0x1234_5678,
            target_va: 0x2000,
            viewport_w: 1920,
            viewport_h: 1080,
            kind: crate::lost::WorkKind::Draw,
        };
        let t0 = std::time::Instant::now();
        rt.lost_work.record_miss(key, t0);
        assert_eq!(rt.lost_work.totals(), (1, 0, 0));
        assert_eq!(rt.lost_work.record_recovery(0x1234_5678, t0), 1);
        rt.on_frame_begin(1, 0);
    }
}

/// Compute pipelines being compiled now, by key, for [`ComputeBuilding::enter`].
static COMPUTE_BUILDING: std::sync::Mutex<Vec<(u64, u32)>> = std::sync::Mutex::new(Vec::new());
static COMPUTE_BUILT: std::sync::Condvar = std::sync::Condvar::new();

type CsPsoJob = Box<dyn FnOnce() + Send + 'static>;

/// Dispatches a background compute PSO build to a bounded reusable worker pool
/// instead of spawning an unbounded OS thread (with a 64 MiB stack) per miss.
fn cs_pso_pool_send(is_amd_windows: bool, job: CsPsoJob) -> bool {
    static POOL: std::sync::OnceLock<std::sync::mpsc::Sender<CsPsoJob>> =
        std::sync::OnceLock::new();
    let tx = POOL.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<CsPsoJob>();
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let requested = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 8))
            .unwrap_or(4);
        let workers =
            crate::pso_async::effective_pipeline_compiler_workers(requested, false, is_amd_windows);
        for i in 0..workers {
            let rx = std::sync::Arc::clone(&rx);
            let _ = std::thread::Builder::new()
                .name(format!("strata-cs-pso-{i}"))
                .stack_size(64 * 1024 * 1024)
                .spawn(move || {
                    crate::pipeline_in_flight::builds_are(
                        crate::pipeline_in_flight::Waited::LeftOut,
                    );
                    loop {
                        let job = {
                            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                            guard.recv()
                        };
                        match job {
                            Ok(f) => f(),
                            Err(_) => break,
                        }
                    }
                });
        }
        tx
    });
    tx.send(job).is_ok()
}

/// This thread's claim on compiling one compute pipeline.
struct ComputeBuilding((u64, u32));

impl ComputeBuilding {
    /// How long a second asker waits for the compile already under way.
    const WAIT: std::time::Duration = std::time::Duration::from_secs(2);

    /// Claims `key`. `Ok(None)` when another thread is still compiling it
    /// after [`Self::WAIT`]; `Err` carries nothing new (kept for `?` use).
    /// `built` says whether the pipeline was finished meanwhile.
    fn enter(
        key: (u64, u32),
        built: impl Fn() -> Option<vk::Pipeline>,
    ) -> Result<Option<Self>, GpuError> {
        let deadline = std::time::Instant::now() + Self::WAIT;
        let mut building = COMPUTE_BUILDING.lock().unwrap_or_else(|e| e.into_inner());
        while building.contains(&key) {
            let now = std::time::Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            crate::pipeline_in_flight::held_by(key.0);
            building = COMPUTE_BUILT
                .wait_timeout(building, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
            if !building.contains(&key) && built().is_some() {
                break;
            }
        }
        building.push(key);
        Ok(Some(Self(key)))
    }
}

impl Drop for ComputeBuilding {
    fn drop(&mut self) {
        let mut building = COMPUTE_BUILDING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = building.iter().position(|k| *k == self.0) {
            building.swap_remove(at);
        }
        COMPUTE_BUILT.notify_all();
    }
}

/// Bytes of the null buffer: room for a large offset from a bad base.
pub const NULL_BUFFER_BYTES: u64 = 16 << 20;
static NULL_BUFFER_BDA: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// The null buffer's device address, once [`ComputeRunner::ensure_null_buffer`] made it.
pub fn null_buffer_address() -> Option<u64> {
    NULL_BUFFER_BDA.get().copied()
}

#[cfg(all(test, windows))]
mod section_import_tests {
    use super::*;
    use std::ffi::c_void;

    #[link(name = "kernelbase", kind = "raw-dylib")]
    unsafe extern "system" {
        fn VirtualAlloc2(
            p: *mut c_void,
            a: *mut c_void,
            n: usize,
            t: u32,
            pr: u32,
            x: *mut c_void,
            c: u32,
        ) -> *mut c_void;
        fn MapViewOfFile3(
            h: *mut c_void,
            p: *mut c_void,
            a: *mut c_void,
            off: u64,
            n: usize,
            t: u32,
            pr: u32,
            x: *mut c_void,
            c: u32,
        ) -> *mut c_void;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            f: *mut c_void,
            s: *mut c_void,
            p: u32,
            hi: u32,
            lo: u32,
            n: *const u16,
        ) -> *mut c_void;
        fn VirtualFree(a: *mut c_void, n: usize, t: u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }
    const PAGE: usize = 0x10000;

    /// Whether the driver imports title memory made of section views (one
    /// section page shown at two addresses), and a GPU write through one
    /// view is seen through the other.
    #[test]
    fn the_gpu_reads_and_writes_section_views_it_imported() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("section import test: no Vulkan device, skipped");
            return;
        };
        unsafe {
            let section = CreateFileMappingW(
                -1isize as *mut c_void,
                std::ptr::null_mut(),
                0x04,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            // MEM_RESERVE | MEM_RESERVE_PLACEHOLDER
            let base = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x40000,
                1,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(base, 0);
            // Split into three placeholders (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).
            assert_ne!(VirtualFree(base as *mut c_void, PAGE, 0x8000 | 0x2), 0);
            assert_ne!(
                VirtualFree((base + PAGE) as *mut c_void, PAGE, 0x8000 | 0x2),
                0
            );
            // Page 0 at slots 0 and 1, page 1 at slot 2 (MEM_REPLACE_PLACEHOLDER).
            for (slot, off) in [(0usize, 0u64), (1, 0), (2, PAGE as u64)] {
                let v = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (base + slot * PAGE) as *mut c_void,
                    off,
                    PAGE,
                    0x4000,
                    0x04,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(v as usize, base + slot * PAGE, "map slot {slot}");
            }
            let a = std::slice::from_raw_parts_mut(base as *mut u8, 3 * PAGE);
            a[..16].copy_from_slice(b"through view one");
            assert_eq!(&a[PAGE..PAGE + 16], b"through view one");
            let imported = runner.import_host_bda_buffer(base as *mut u8, (3 * PAGE) as u64);
            let imported = match imported {
                Ok(b) => b,
                Err(e) => panic!("the driver refused section views: {e:?}"),
            };
            // GPU: slot 1 (page 0) -> slot 2 (page 1).
            runner
                .copy_buffer_regions(
                    imported.buffer,
                    imported.buffer,
                    &[(PAGE as u64, 2 * PAGE as u64, 16)],
                )
                .unwrap();
            assert_eq!(&a[2 * PAGE..2 * PAGE + 16], b"through view one");
            // GPU: slot 2 -> slot 0 at +64: seen through slot 1.
            runner
                .copy_buffer_regions(
                    imported.buffer,
                    imported.buffer,
                    &[(2 * PAGE as u64, 64, 16)],
                )
                .unwrap();
            assert_eq!(&a[PAGE + 64..PAGE + 80], b"through view one");
            eprintln!("section import test: imported and aliased on the GPU");
        }
    }
}

#[cfg(test)]
mod heap_breaker_tests {
    use super::*;
    use crate::memcount::*;

    /// A heap that refuses for long stops asking the driver for itself alone.
    #[test]
    fn paired_builds_give_way_to_those_a_dispatch_waits_for() {
        let may = |building: &[u32]| super::paired_may_start(building.iter().copied());
        assert!(may(&[]));
        assert!(may(&[super::PAIRED_GROUPS]));
        assert!(!may(&[super::PAIRED_GROUPS; 2]));
        assert!(!may(&[0]));
        assert!(!may(&[super::PAIRED_GROUPS, 0]));
    }

    #[test]
    fn a_full_heap_does_not_stop_the_others() {
        let Ok(runner) = ComputeRunner::new() else {
            assert!(!crate::context::require_gpu_from_env());
            return;
        };
        // SAFETY: a query of a live physical device.
        let props = unsafe {
            runner
                .instance
                .get_physical_device_memory_properties(runner.pdev)
        };
        let types = props.memory_types_as_slice();
        let plain = |heap_differs: Option<u32>| {
            types.iter().position(|t| {
                let plain = vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED;
                plain.contains(t.property_flags) && heap_differs.is_none_or(|h| t.heap_index != h)
            })
        };
        let full = plain(None).expect("a plain memory type");
        let heap = types[full].heap_index;
        let Some(other) = plain(Some(heap)) else {
            return;
        };
        {
            let mut b = runner.oom_breakers[heap as usize].lock().unwrap();
            while !b.record_oom() {}
        }
        let ask = |kind: usize| {
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(1 << 20)
                .memory_type_index(kind as u32);
            runner.alloc_memory_with_retry(&info, &mut || {})
        };
        assert!(ask(full).is_err());
        let memory = ask(other).expect("the other heap still serves");
        // SAFETY: just made, unused.
        unsafe { runner.device.free_memory_counted(memory, None) };
    }

    #[test]
    fn descriptor_buffer_and_shader_object_accessors_match_caps() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        assert_eq!(
            runner.descriptor_buffer_active(),
            runner
                .descriptor_buffer_policy
                .is_active(runner.optional.descriptor_buffer)
        );
        assert_eq!(
            runner.shader_object_active(),
            runner
                .shader_object_policy
                .is_active(runner.optional.shader_object)
        );
        assert_eq!(
            runner.push_descriptor_active(),
            runner.optional.push_descriptor
        );
        if runner.optional.descriptor_buffer {
            assert!(runner.descriptor_buffer_caps.is_some());
        } else {
            assert!(runner.descriptor_buffer_caps.is_none());
        }
        let words: Vec<u32> = strata_runtime_shaders::CAS_9TAP_SPV
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let hash = spirv_hash(&words);
        let p1 = runner.pipeline_for_now_hashed(hash, &words).unwrap();
        let p2 = runner.pipeline_for_now_hashed(hash, &words).unwrap();
        assert_eq!(p1, p2);
    }
}
