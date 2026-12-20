//! Clean-room COM vtable objects for `d3d12_xs.dll` (`ID3D12Device`, `ID3D12CommandQueue`,
//! `ID3D12GraphicsCommandList`) translating D3D12.X calls directly into Strata's
//! No-API `ThinCommandList` + `UmaManager` + Vulkan 1.3 BDA `ComputeRunner`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use strata_gpu::async_submit::ThinTranslationPool;
use strata_gpu::graphics::{DrawArgs, GraphicsPsoState};
use strata_gpu::images::ImageBindings;
use strata_gpu::indirect_upload::{PipelineLibrary, UploadQueue};
use strata_gpu::present::FramePacingClock;
use strata_gpu::runner::ComputeRunner;
use strata_gpu::texstore::TextureStore;
use strata_gpu::texture::TextureCache;
use strata_gpu::thin_list::{PipelineKey, RenderTargetDesc, ThinCommand, ThinCommandList};
use strata_gpu::timeline::{SpanTrack, TimelineProfiler};
use strata_gpu::uma::UmaManager;
use strata_runtime_shaders::CLAMP_INDIRECT_SPV;
use strata_shader::descriptor::ImageDescriptor;
use strata_shader::resource::{
    DescriptorUse, ImageBinding, Origin, ResourceKind, planned_image_bindings, trace_descriptors,
};
use strata_shader::ssa::{BuildOptions, Stage};

const S_OK: i32 = 0;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;

// ============================================================================
// ID3D12ResourceX, ID3D12PipelineStateX, ID3D12FenceX COM Objects
// ============================================================================

#[repr(C)]
pub struct ResourceVTable {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub map: unsafe extern "system" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> i32,
    pub unmap: unsafe extern "system" fn(*mut c_void, u32, *const c_void),
    pub get_gpu_virtual_address: unsafe extern "system" fn(*mut c_void) -> u64,
}

#[repr(C)]
pub struct D3D12ResourceX {
    pub header: ComHeader<ResourceVTable>,
    pub gpu_va: u64,
    pub backing: Mutex<Vec<u8>>,
}

static RESOURCE_VTABLE: ResourceVTable = ResourceVTable {
    query_interface: res_qi,
    add_ref: res_add_ref,
    release: res_release,
    map: res_map,
    unmap: res_unmap,
    get_gpu_virtual_address: res_get_gpu_va,
};

impl D3D12ResourceX {
    pub fn new_boxed(size_bytes: usize, gpu_va: u64) -> *mut Self {
        let backing = vec![0u8; size_bytes.max(256)];
        let va = if gpu_va != 0 {
            gpu_va
        } else {
            backing.as_ptr() as u64
        };
        Box::into_raw(Box::new(Self {
            header: ComHeader {
                vtable: &RESOURCE_VTABLE,
                ref_count: AtomicU32::new(1),
            },
            gpu_va: va,
            backing: Mutex::new(backing),
        }))
    }
}

unsafe extern "system" fn res_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_NOINTERFACE;
    }
    unsafe {
        res_add_ref(this);
        *out = this;
    }
    S_OK
}

unsafe extern "system" fn res_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12ResourceX) };
    obj.header.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn res_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12ResourceX) };
    let prev = obj.header.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut D3D12ResourceX)) };
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn res_map(
    this: *mut c_void,
    _subresource: u32,
    _read_range: *const c_void,
    out_data: *mut *mut c_void,
) -> i32 {
    let obj = unsafe { &*(this as *const D3D12ResourceX) };
    if !out_data.is_null() {
        let mut guard = obj.backing.lock().unwrap();
        unsafe { *out_data = guard.as_mut_ptr() as *mut c_void };
    }
    S_OK
}

unsafe extern "system" fn res_unmap(
    _this: *mut c_void,
    _subresource: u32,
    _written_range: *const c_void,
) {
}

unsafe extern "system" fn res_get_gpu_va(this: *mut c_void) -> u64 {
    let obj = unsafe { &*(this as *const D3D12ResourceX) };
    obj.gpu_va
}

#[repr(C)]
pub struct FenceVTable {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub get_completed_value: unsafe extern "system" fn(*mut c_void) -> u64,
    pub signal: unsafe extern "system" fn(*mut c_void, u64) -> i32,
}

#[repr(C)]
pub struct D3D12FenceX {
    pub header: ComHeader<FenceVTable>,
    pub value: std::sync::atomic::AtomicU64,
}

static FENCE_VTABLE: FenceVTable = FenceVTable {
    query_interface: fence_qi,
    add_ref: fence_add_ref,
    release: fence_release,
    get_completed_value: fence_get_completed,
    signal: fence_signal,
};

impl D3D12FenceX {
    pub fn new_boxed(initial_value: u64) -> *mut Self {
        Box::into_raw(Box::new(Self {
            header: ComHeader {
                vtable: &FENCE_VTABLE,
                ref_count: AtomicU32::new(1),
            },
            value: std::sync::atomic::AtomicU64::new(initial_value),
        }))
    }
}

unsafe extern "system" fn fence_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_NOINTERFACE;
    }
    unsafe {
        fence_add_ref(this);
        *out = this;
    }
    S_OK
}

unsafe extern "system" fn fence_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12FenceX) };
    obj.header.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn fence_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12FenceX) };
    let prev = obj.header.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut D3D12FenceX)) };
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn fence_get_completed(this: *mut c_void) -> u64 {
    let obj = unsafe { &*(this as *const D3D12FenceX) };
    obj.value.load(Ordering::Acquire)
}

unsafe extern "system" fn fence_signal(this: *mut c_void, value: u64) -> i32 {
    let obj = unsafe { &*(this as *const D3D12FenceX) };
    obj.value.store(value, Ordering::Release);
    S_OK
}

/// Shared `IUnknown` header layout for all Strata COM objects.
#[repr(C)]
pub struct ComHeader<V: 'static> {
    pub vtable: &'static V,
    pub ref_count: AtomicU32,
}

// ============================================================================
// ID3D12GraphicsCommandListX COM VTable
// ============================================================================

#[repr(C)]
pub struct CommandListVTable {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub close: unsafe extern "system" fn(*mut c_void) -> i32,
    pub reset: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> i32,
    pub set_pipeline_state: unsafe extern "system" fn(*mut c_void, u64),
    pub set_compute_root_32bit_constants:
        unsafe extern "system" fn(*mut c_void, u32, u32, *const u32, u32),
    pub dispatch: unsafe extern "system" fn(*mut c_void, u32, u32, u32),
    pub draw_instanced: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32),
    pub draw_indexed_instanced: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32),
    pub draw_indirect: unsafe extern "system" fn(*mut c_void, u64, u32, u32),
    pub om_set_render_targets: unsafe extern "system" fn(*mut c_void, u32, *const RenderTargetDesc),
    pub resource_barrier: unsafe extern "system" fn(*mut c_void, u64, u32, u32),
    pub copy_buffer_region: unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64, u64),
    pub dispatch_indirect: unsafe extern "system" fn(*mut c_void, u64),
}

#[repr(C)]
pub struct D3D12CommandListX {
    pub header: ComHeader<CommandListVTable>,
    pub list: Mutex<ThinCommandList>,
    pub closed: AtomicU32,
}

static CMD_LIST_VTABLE: CommandListVTable = CommandListVTable {
    query_interface: list_qi,
    add_ref: list_add_ref,
    release: list_release,
    close: list_close,
    reset: list_reset,
    set_pipeline_state: list_set_pipeline_state,
    set_compute_root_32bit_constants: list_set_compute_root_32bit_constants,
    dispatch: list_dispatch,
    draw_instanced: list_draw_instanced,
    draw_indexed_instanced: list_draw_indexed_instanced,
    draw_indirect: list_draw_indirect,
    om_set_render_targets: list_om_set_render_targets,
    resource_barrier: list_resource_barrier,
    copy_buffer_region: list_copy_buffer_region,
    dispatch_indirect: list_dispatch_indirect,
};

impl D3D12CommandListX {
    pub fn new_boxed() -> *mut Self {
        Box::into_raw(Box::new(Self {
            header: ComHeader {
                vtable: &CMD_LIST_VTABLE,
                ref_count: AtomicU32::new(1),
            },
            list: Mutex::new(ThinCommandList::new()),
            closed: AtomicU32::new(0),
        }))
    }
}

unsafe extern "system" fn list_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_NOINTERFACE;
    }
    unsafe {
        list_add_ref(this);
        *out = this;
    }
    S_OK
}

unsafe extern "system" fn list_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.header.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn list_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    let prev = obj.header.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut D3D12CommandListX)) };
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn list_close(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.closed.store(1, Ordering::Release);
    S_OK
}

unsafe extern "system" fn list_reset(
    this: *mut c_void,
    _alloc: *mut c_void,
    _pso: *mut c_void,
) -> i32 {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list.lock().unwrap().reset();
    obj.closed.store(0, Ordering::Release);
    S_OK
}

unsafe extern "system" fn list_set_pipeline_state(this: *mut c_void, pso_key: u64) {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list.lock().unwrap().bind_pipeline(PipelineKey(pso_key));
}

unsafe extern "system" fn list_set_compute_root_32bit_constants(
    this: *mut c_void,
    _root_idx: u32,
    num_32bit_values: u32,
    src_data: *const u32,
    dest_offset_in_32bit_values: u32,
) {
    if src_data.is_null() || num_32bit_values == 0 {
        return;
    }
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    let vals = unsafe { std::slice::from_raw_parts(src_data, num_32bit_values as usize) };
    obj.list
        .lock()
        .unwrap()
        .push_sgprs(dest_offset_in_32bit_values as u8, vals);
}

unsafe extern "system" fn list_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list
        .lock()
        .unwrap()
        .dispatch(x, y, z, [64, 1, 1], false);
}

/// Threads (a dispatch group as 64, a mesh group as 128, a draw as
/// vertices x instances) the indirect records of one command list may run
/// (MiniXS `larp-gpu/src/indirect.rs` BUDGET).
const CLAMP_BUDGET_PER_LIST: u32 = 1 << 27;

unsafe extern "system" fn list_dispatch_indirect(this: *mut c_void, args_va: u64) {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list.lock().unwrap().dispatch_indirect(args_va);
}

/// Whether `len` bytes at `addr` are committed, readable memory.
pub(crate) fn readable(addr: u64, len: usize) -> bool {
    #[repr(C)]
    struct Mbi {
        base: usize,
        alloc_base: usize,
        alloc_protect: u32,
        partition: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(addr: *const c_void, info: *mut Mbi, len: usize) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const NO_READ: u32 = 0x01 | 0x100; // PAGE_NOACCESS | PAGE_GUARD
    const WRITABLE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
    if addr == 0 {
        return false;
    }
    if len == 0 {
        return true;
    }
    let cached = IN_SUBMISSION.with(std::cell::Cell::get);
    if cached {
        let epoch = MAPPED_GEN.load(Ordering::Acquire);
        let end = addr.saturating_add(len as u64);
        let hit = TLS_READABLE.with(|c| {
            let mut c = c.borrow_mut();
            if c.epoch != epoch {
                c.epoch = epoch;
                c.len = 0;
                return false;
            }
            c.spans[..c.len].iter().any(|&(s, e)| addr >= s && end <= e)
        });
        if hit {
            return true;
        }
        if let Some(ok) = MAPPED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .query(addr, len as u64, false)
        {
            if ok {
                TLS_READABLE.with(|c| {
                    let mut c = c.borrow_mut();
                    if c.epoch == epoch {
                        let idx = c.next & 7;
                        c.spans[idx] = (addr, end);
                        c.next = c.next.wrapping_add(1);
                        if c.len < 8 {
                            c.len += 1;
                        }
                    }
                });
            }
            return ok;
        }
    }
    let mut cur = addr as usize;
    let mut rem = len;
    while rem > 0 {
        let mut info = std::mem::MaybeUninit::<Mbi>::zeroed();
        // SAFETY: a query only.
        let n = unsafe {
            VirtualQuery(
                cur as *const c_void,
                info.as_mut_ptr(),
                std::mem::size_of::<Mbi>(),
            )
        };
        if n == 0 {
            return false;
        }
        // SAFETY: filled by VirtualQuery.
        let info = unsafe { info.assume_init() };
        if info.state != MEM_COMMIT || info.protect & NO_READ != 0 {
            if cached && let Some(c) = MAPPED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                c.insert_unmapped(info.base as u64, info.region_size as u64);
            }
            return false;
        }
        if cached && let Some(c) = MAPPED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            c.insert(
                info.base as u64,
                info.region_size as u64,
                // A block the texture watch left read-only is writable.
                info.protect & WRITABLE != 0
                    || crate::tex_watch::armed_protection(info.base as u64).is_some(),
            );
        }
        let region_end = info.base.saturating_add(info.region_size);
        if region_end <= cur {
            return false;
        }
        let step = (region_end - cur).min(rem);
        cur = cur.saturating_add(step);
        rem -= step;
    }
    true
}

/// Remembers `VirtualQuery` regions for a burst of page checks while memory
/// is not being changed. One query over a large committed region walks its
/// page tables (tens of milliseconds for the title's multi-GiB heaps), so a
/// per-page query made each `CopyPageMappings*X` page cost that much.
#[derive(Default)]
pub(crate) struct RegionCache {
    /// (base, end, committed+readable, writable), sorted by nothing: few.
    regions: Vec<(u64, u64, bool, bool)>,
}

impl RegionCache {
    fn region(&mut self, addr: u64) -> Option<(u64, u64, bool, bool)> {
        if let Some(r) = self.regions.iter().find(|r| r.0 <= addr && addr < r.1) {
            return Some(*r);
        }
        #[repr(C)]
        struct Mbi {
            base: usize,
            alloc_base: usize,
            alloc_protect: u32,
            partition: u16,
            region_size: usize,
            state: u32,
            protect: u32,
            kind: u32,
        }
        unsafe extern "system" {
            fn VirtualQuery(addr: *const c_void, info: *mut Mbi, len: usize) -> usize;
        }
        const MEM_COMMIT: u32 = 0x1000;
        const NO_READ: u32 = 0x01 | 0x100;
        const WRITABLE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
        if addr == 0 {
            return None;
        }
        let mut info = std::mem::MaybeUninit::<Mbi>::zeroed();
        // SAFETY: a query only.
        let n = unsafe {
            VirtualQuery(
                addr as *const c_void,
                info.as_mut_ptr(),
                std::mem::size_of::<Mbi>(),
            )
        };
        if n == 0 {
            return None;
        }
        // SAFETY: filled by VirtualQuery.
        let info = unsafe { info.assume_init() };
        let base = info.base as u64;
        let end = base.saturating_add(info.region_size as u64);
        if end <= addr {
            return None;
        }
        let readable = info.state == MEM_COMMIT && info.protect & NO_READ == 0;
        let writable =
            info.protect & WRITABLE != 0 || crate::tex_watch::armed_protection(base).is_some();
        let r = (base, end, readable, readable && writable);
        if self.regions.len() >= 64 {
            self.regions.clear();
        }
        self.regions.push(r);
        Some(r)
    }

    fn check(&mut self, addr: u64, len: usize, want_write: bool) -> bool {
        let Some(stop) = addr.checked_add(len as u64) else {
            return false;
        };
        let mut cur = addr;
        while cur < stop {
            match self.region(cur) {
                Some((_, end, r, w)) if r && (!want_write || w) => cur = end,
                _ => return false,
            }
        }
        true
    }

    /// [`readable`], answered from the cached regions when it can be.
    pub(crate) fn readable(&mut self, addr: u64, len: usize) -> bool {
        self.check(addr, len, false)
    }

    /// Committed, writable memory (any number of regions), from the cache.
    pub(crate) fn writable(&mut self, addr: u64, len: usize) -> bool {
        self.check(addr, len, true)
    }
}

unsafe extern "system" fn list_draw_instanced(
    this: *mut c_void,
    vertex_count: u32,
    instance_count: u32,
    start_vertex: u32,
    start_instance: u32,
) {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list.lock().unwrap().draw_instanced(
        vertex_count,
        instance_count,
        start_vertex,
        start_instance,
    );
}

unsafe extern "system" fn list_draw_indexed_instanced(
    this: *mut c_void,
    index_count: u32,
    instance_count: u32,
    start_index: u32,
    base_vertex: i32,
    start_instance: u32,
) {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list.lock().unwrap().draw_indexed_instanced(
        index_count,
        instance_count,
        start_index,
        base_vertex,
        start_instance,
    );
}

unsafe extern "system" fn list_draw_indirect(
    this: *mut c_void,
    args_bda: u64,
    max_verts: u32,
    max_inst: u32,
) {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list
        .lock()
        .unwrap()
        .draw_indirect(args_bda, max_verts, max_inst);
}

unsafe extern "system" fn list_om_set_render_targets(
    this: *mut c_void,
    num_rts: u32,
    rts: *const RenderTargetDesc,
) {
    if rts.is_null() || num_rts == 0 {
        return;
    }
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    let slice = unsafe { std::slice::from_raw_parts(rts, num_rts as usize) };
    obj.list.lock().unwrap().set_render_targets(slice);
}

unsafe extern "system" fn list_resource_barrier(
    this: *mut c_void,
    resource_va: u64,
    state_before: u32,
    state_after: u32,
) {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list
        .lock()
        .unwrap()
        .resource_barrier(resource_va, state_before, state_after);
}

unsafe extern "system" fn list_copy_buffer_region(
    this: *mut c_void,
    dst_va: u64,
    dst_offset: u64,
    src_va: u64,
    src_offset: u64,
    num_bytes: u64,
) {
    let obj = unsafe { &*(this as *const D3D12CommandListX) };
    obj.list
        .lock()
        .unwrap()
        .copy_buffer_region(dst_va, dst_offset, src_va, src_offset, num_bytes);
}

// ============================================================================
// ID3D12CommandQueueX COM VTable + the execution engine
// ============================================================================

#[repr(C)]
pub struct CommandQueueVTable {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub execute_command_lists: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void),
    pub present_x: unsafe extern "system" fn(*mut c_void, u32, *const c_void, *const c_void) -> i32,
}

/// Graphics pipelines and textures, shared by every queue of a device.
pub type PipelineTable = Arc<Mutex<HashMap<PipelineKey, PipelineEntry>>>;

/// Work that fills a pipeline's entry in its device's [`PipelineTable`].
pub type PipelineJob = Box<dyn FnOnce() + Send>;

/// One deferred pipeline: its job until someone runs it. Whoever runs it
/// holds this lock meanwhile, so a second submission that binds the same
/// pipeline waits for the entry instead of skipping its draws.
type DeferredSlot = Arc<Mutex<Option<PipelineJob>>>;

/// Pipelines created but not yet translated, by key (keys are unique per
/// process). A console title creates every permutation it ships while it
/// loads (tens of thousands) and binds a small share of them, so its
/// pipelines are translated when a submitted list first binds them.
static DEFERRED: std::sync::LazyLock<Mutex<HashMap<PipelineKey, DeferredSlot>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));
/// `DEFERRED`'s length, read without its lock on every submission.
static DEFERRED_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Puts off filling `key`'s entry until a submitted list binds it.
pub fn defer_pipeline(key: PipelineKey, job: PipelineJob) {
    let mut deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
    if deferred
        .insert(key, Arc::new(Mutex::new(Some(job))))
        .is_none()
    {
        DEFERRED_LEN.fetch_add(1, Ordering::Release);
    }
}

/// Runs `key`'s deferred job, if it has one, and returns once its entry is
/// filled (also when another thread is running the job).
pub fn resolve_pipeline(key: PipelineKey) {
    let slot = {
        let deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        match deferred.get(&key) {
            Some(slot) => Arc::clone(slot),
            None => return,
        }
    };
    let mut job = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(run) = job.take() {
        run();
        let mut deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        if deferred.remove(&key).is_some() {
            DEFERRED_LEN.fetch_sub(1, Ordering::Release);
        }
    }
}

/// Fills the entry of every pipeline `lists` bind that is still deferred.
pub fn resolve_bound_pipelines<'a>(lists: impl IntoIterator<Item = &'a ThinCommandList>) {
    if DEFERRED_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let background = async_translation();
    for list in lists {
        for cmd in list.commands() {
            if let ThinCommand::BindPipeline(key) = cmd {
                let compute = used_list::bound(*key);
                // A compute pipeline is waited for (MiniXS `make::wait_for`):
                // a dispatch left out loses what later passes and frames
                // read, and stays wrong after the pipeline is made.
                if background && !(compute && compute_waits()) {
                    resolve_pipeline_in_background(*key);
                } else {
                    resolve_pipeline(*key);
                }
            }
        }
    }
    used_list::save_now_and_then();
}

/// Compute work waits for its pipeline instead of being left out
/// (`STRATA_COMPUTE_SKIP=1`: left out while it is made, as before).
pub(crate) fn compute_waits() -> bool {
    strata_gpu::graphics::compute_waits()
}

/// A new pipeline the title created: `wide` is its content digest, the
/// same in every run. One that an earlier run bound is queued for the
/// translators now (MiniXS `make::listed`, `created::note_used`): the
/// title creates its world's pipelines about 20 s before the world, and
/// translated at the first bind they held or left out its first frames.
pub fn pipeline_created(key: PipelineKey, wide: u128, compute: bool) {
    if let Some(listed) = used_list::created(key, wide, compute) {
        queue_translation(key, listed);
    }
}

/// Puts `key` on the translators' queue without waiting for it: one an
/// earlier run bound on the main queue, others on the one taken after it.
fn queue_translation(key: PipelineKey, listed: bool) {
    let mut translating = TRANSLATING.lock().unwrap_or_else(|e| e.into_inner());
    if translating.insert(key) {
        let t = &*TRANSLATORS;
        let mut q = t.queue.lock().unwrap_or_else(|e| e.into_inner());
        if listed {
            q.main.push_back(key);
        } else {
            q.later.push_back(key);
        }
        t.ready.notify_one();
    }
}

/// The pipelines earlier runs bound, by content digest (MiniXS's
/// `created.rs` keeps the used ones the same way, a key a line):
/// `%LOCALAPPDATA%\strata\pipelines-used.txt`, or `STRATA_PSO_LIST_FILE`;
/// `STRATA_PSO_LIST=0` turns it off.
mod used_list {
    use super::PipelineKey;
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct State {
        loaded: bool,
        listed: HashSet<u128>,
        /// Pipelines not bound yet this run: digest and whether compute.
        created: HashMap<PipelineKey, (u128, bool)>,
        compute: HashSet<PipelineKey>,
        new: Vec<u128>,
        saved: Option<Instant>,
        queued_listed: u64,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            !cfg!(test) && !crate::envx::var("STRATA_PSO_LIST").is_ok_and(|v| v.trim() == "0")
        })
    }

    fn path() -> Option<std::path::PathBuf> {
        if let Ok(p) = crate::envx::var("STRATA_PSO_LIST_FILE") {
            return Some(p.into());
        }
        let base = std::env::var_os("LOCALAPPDATA")?;
        Some(
            std::path::Path::new(&base)
                .join("strata")
                .join("pipelines-used.txt"),
        )
    }

    fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let s = s.get_or_insert_with(State::default);
        if !s.loaded {
            s.loaded = true;
            if let Some(text) = path().and_then(|p| std::fs::read_to_string(p).ok()) {
                s.listed = text
                    .lines()
                    .filter_map(|l| u128::from_str_radix(l.trim(), 16).ok())
                    .collect();
            }
            crate::crash::log_line(&format!(
                "pipelines: {} bound in earlier runs are made as the title creates them",
                s.listed.len()
            ));
        }
        f(s)
    }

    /// Notes a creation; whether an earlier run bound it.
    /// Whether to queue `key` now: `Some(true)` for one an earlier run
    /// bound, `Some(false)` for a compute pipeline queued only because every
    /// one is ([`eager_compute`]), which waits behind the listed ones.
    pub(super) fn created(key: PipelineKey, wide: u128, compute: bool) -> Option<bool> {
        if !on() {
            return None;
        }
        with(|s| {
            if compute {
                s.compute.insert(key);
            }
            s.created.insert(key, (wide, compute));
            let listed = s.listed.contains(&wide);
            if listed {
                s.queued_listed += 1;
                if s.queued_listed.is_power_of_two() && s.queued_listed >= 256 {
                    crate::crash::log_line(&format!(
                        "pipelines: {} listed ones queued as they were created",
                        s.queued_listed
                    ));
                }
            }
            (listed || (compute && eager_compute()) || queue_all()).then_some(listed)
        })
    }

    /// `STRATA_QUEUE_ALL_PSOS=1`: every pipeline is translated (and its
    /// host pipelines made) as it is created, as vodka's `pipeline/make.rs`
    /// queues all the title creates. Off by default: Strata keeps each
    /// translation in memory for the run (vodka releases a made graphics
    /// pipeline), and the title creates some 80,000; unlisted graphics
    /// pipelines are translated at their first bind instead.
    fn queue_all() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::envx::var("STRATA_QUEUE_ALL_PSOS").is_ok_and(|v| v.trim() == "1"))
    }

    /// Every compute pipeline is translated and compiled as it is created,
    /// listed or not (MiniXS `pipeline/make.rs`: the title creates its few
    /// thousand before its world, and a dispatch whose pipeline is not made
    /// holds the title's thread for the compile). Run 205: 13 compute
    /// pipelines first made at their dispatch after Confirm, 2-22 s each,
    /// held the submitting thread 107 s, one present in 167 s.
    /// `STRATA_EAGER_COMPUTE=0` makes them at first use again.
    fn eager_compute() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            crate::envx::var("STRATA_EAGER_COMPUTE").map_or(true, |v| v.trim() != "0")
        })
    }

    /// Notes a bind; whether `key` is a compute pipeline.
    pub(super) fn bound(key: PipelineKey) -> bool {
        if !on() {
            return false;
        }
        with(|s| {
            if let Some((wide, _)) = s.created.remove(&key)
                && s.listed.insert(wide)
            {
                s.new.push(wide);
            }
            s.compute.contains(&key)
        })
    }

    /// Appends the newly bound ones, at most every 2 s.
    pub(super) fn save_now_and_then() {
        if !on() {
            return;
        }
        let new = with(|s| {
            if s.new.is_empty()
                || s.saved
                    .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
            {
                return Vec::new();
            }
            s.saved = Some(Instant::now());
            std::mem::take(&mut s.new)
        });
        if new.is_empty() {
            return;
        }
        let Some(p) = path() else { return };
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let text: String = new.iter().map(|w| format!("{w:032x}\n")).collect();
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&p)
        {
            let _ = f.write_all(text.as_bytes());
        }
    }
}

/// `STRATA_ASYNC_PIPELINES=0` translates a submission's new pipelines on
/// the submitting thread, waiting for each.
fn async_translation() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_ASYNC_PIPELINES").is_ok_and(|v| v.trim() == "0"))
}

/// Pipelines queued for or being translated by [`TRANSLATORS`].
static TRANSLATING: std::sync::LazyLock<Mutex<std::collections::HashSet<PipelineKey>>> =
    std::sync::LazyLock::new(|| Mutex::new(std::collections::HashSet::new()));
/// Signalled whenever a background translation ends.
static TRANSLATED: std::sync::Condvar = std::sync::Condvar::new();

/// How long a submission waits for a pipeline it binds to be translated
/// before its draws and dispatches go without it.
const TRANSLATION_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

/// The background translators: a few low-priority threads sharing a queue.
/// A loading screen binds hundreds of new pipelines at once; a thread for
/// each took every core for many seconds, starving the title's own threads
/// past its hang watchdog.
struct Translators {
    queue: Mutex<TranslationQueue>,
    ready: std::sync::Condvar,
}

/// What the translators take: `urgent` (pipelines actively bound by a live
/// submission, served by dedicated normal-priority fast-lane workers), `main`
/// (pipelines earlier runs bound, queued eagerly on creation), and `later`
/// (other eager compute pipelines).
#[derive(Default)]
struct TranslationQueue {
    urgent: std::collections::VecDeque<PipelineKey>,
    main: std::collections::VecDeque<PipelineKey>,
    later: std::collections::VecDeque<PipelineKey>,
}

static TRANSLATORS: std::sync::LazyLock<Translators> = std::sync::LazyLock::new(|| {
    let total = std::env::var("STRATA_TRANSLATE_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get()));
    // 2 dedicated normal-priority urgent workers so live-bound first-screen /
    // video pipelines never stall behind eager background shader translations.
    for i in 0..2 {
        let _ = std::thread::Builder::new()
            .name(format!("strata-pso-urgent-{i}"))
            .stack_size(64 << 20)
            .spawn(urgent_translator_loop);
    }
    // Cap eager background prewarm workers so they don't saturate all CPU cores
    // and starve Bink's async video/audio threads or the title's main thread.
    let bg_workers = total.saturating_sub(2).clamp(1, 4);
    for i in 0..bg_workers {
        let _ = std::thread::Builder::new()
            .name(format!("strata-pso-translate-{i}"))
            .stack_size(64 << 20)
            .spawn(translator_loop);
    }
    Translators {
        queue: Mutex::new(TranslationQueue::default()),
        ready: std::sync::Condvar::new(),
    }
});

fn urgent_translator_loop() {
    loop {
        let key = {
            let t = &*TRANSLATORS;
            let mut q = t.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(k) = q.urgent.pop_front() {
                    break k;
                }
                q = t.ready.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let started = std::time::Instant::now();
        resolve_pipeline(key);
        TRANSLATING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        TRANSLATED.notify_all();
        if started.elapsed() > std::time::Duration::from_secs(2) {
            crate::crash::log_line(&format!(
                "pipeline translated in the background in {:.1}s (its work skipped meanwhile)",
                started.elapsed().as_secs_f64()
            ));
        }
    }
}

fn translator_loop() {
    lower_this_threads_priority();
    loop {
        let key = {
            let t = &*TRANSLATORS;
            let mut q = t.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(k) = q
                    .urgent
                    .pop_front()
                    .or_else(|| q.main.pop_front())
                    .or_else(|| q.later.pop_front())
                {
                    break k;
                }
                q = t.ready.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let started = std::time::Instant::now();
        resolve_pipeline(key);
        TRANSLATING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        TRANSLATED.notify_all();
        if started.elapsed() > std::time::Duration::from_secs(2) {
            crate::crash::log_line(&format!(
                "pipeline translated in the background in {:.1}s (its work skipped meanwhile)",
                started.elapsed().as_secs_f64()
            ));
        }
    }
}

/// Below-normal priority, so translation yields to the title's threads.
fn lower_this_threads_priority() {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
        }
        // SAFETY: the pseudo-handle of the calling thread.
        unsafe {
            SetThreadPriority(GetCurrentThread(), -1);
        }
    }
}

/// [`resolve_pipeline`] on a background translator: the submission waits a
/// little (most translate in milliseconds) and otherwise goes on without
/// the pipeline (its draws and dispatches are skipped, as for one not yet
/// built) until it is ready. A title's largest shaders take seconds to
/// translate, and a loading screen binds dozens of new ones: translated in
/// line they held the frame past the title's hang watchdog.
fn resolve_pipeline_in_background(key: PipelineKey) {
    let slot = {
        let deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        match deferred.get(&key) {
            Some(slot) => Arc::clone(slot),
            None => return,
        }
    };
    // Being run (here or by a synchronous caller) already.
    match slot.try_lock() {
        Ok(job) if job.is_some() => {}
        _ => return,
    }
    drop(slot);
    let mut translating = TRANSLATING.lock().unwrap_or_else(|e| e.into_inner());
    // A pipeline a submission binds goes first: the ones queued as they
    // were created (eager PSOs and compute) can wait, while its draws and
    // dispatches are skipped until it is made. Behind the whole creation
    // backlog it took minutes (run 209: ~1.4 a second, black meanwhile).
    {
        let t = &*TRANSLATORS;
        let mut q = t.queue.lock().unwrap_or_else(|e| e.into_inner());
        if translating.insert(key) {
            q.urgent.push_front(key);
            t.ready.notify_all();
        } else if let Some(at) = q.urgent.iter().position(|k| *k == key) {
            q.urgent.remove(at);
            q.urgent.push_front(key);
        } else if let Some(at) = q.main.iter().position(|k| *k == key) {
            q.main.remove(at);
            q.urgent.push_front(key);
            t.ready.notify_all();
        } else if let Some(at) = q.later.iter().position(|k| *k == key) {
            q.later.remove(at);
            q.urgent.push_front(key);
            t.ready.notify_all();
        }
    }
    let deadline = std::time::Instant::now() + TRANSLATION_WAIT;
    while translating.contains(&key) {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return;
        }
        translating = TRANSLATED
            .wait_timeout(translating, left)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}
/// Pipelines still waiting for their first use.
pub fn deferred_pipeline_count() -> usize {
    DEFERRED_LEN.load(Ordering::Acquire)
}
pub type SharedTextures = Arc<Mutex<TextureCache>>;
/// A device's residency bookkeeping (shared by its queues).
pub type SharedResidency = Arc<Mutex<strata_gpu::residency::ResidencyManager>>;

/// Console memory handed to the prefetch worker thread.
struct SharedUma(Arc<Mutex<UmaManager>>);

// SAFETY: the UMA's raw host pointers are only used behind its mutex, as
// every queue of a device already does from its own thread.
unsafe impl Send for SharedUma {}
unsafe impl Sync for SharedUma {}

impl SharedUma {
    // A method (not a field access) so closures capture the whole wrapper.
    fn get(&self) -> &Mutex<UmaManager> {
        &self.0
    }
}

/// T#s written by `CreateShaderResourceView` since the last submission:
/// read ahead by the texture cache's heap worker before the draws bind them.
static SRV_PREFETCH: Mutex<Vec<[u32; 8]>> = Mutex::new(Vec::new());

/// Queue a new SRV's T# for ahead-of-bind reading (bounded; duplicates of
/// the previous entry are dropped).
pub(crate) fn queue_srv_prefetch(words: [u32; 8]) {
    let mut q = SRV_PREFETCH.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() < 4096 && q.last() != Some(&words) {
        q.push(words);
    }
}

/// `VirtualQuery` results, valid until the next submission or title
/// memory release ([`invalidate_mapped_ranges`]).
static MAPPED: Mutex<Option<strata_gpu::mapped_cache::MappedRangeCache>> = Mutex::new(None);
static MAPPED_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

struct TlsReadableCache {
    epoch: u64,
    len: usize,
    next: usize,
    spans: [(u64, u64); 8],
}

thread_local! {
    /// Whether this thread is executing a submission ([`MappedScope`]).
    static IN_SUBMISSION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TLS_READABLE: std::cell::RefCell<TlsReadableCache> =
        const { std::cell::RefCell::new(TlsReadableCache { epoch: 0, len: 0, next: 0, spans: [(0, 0); 8] }) };
}

/// While alive, [`readable`] on this thread trusts and fills [`MAPPED`].
/// Outside a submission every check asks the OS.
///
/// The cache lives across submissions: the title's releases and protection
/// changes (`VirtualFree`, `VirtualProtect`, the XMem and physical-page
/// calls) all pass through Strata, which forgets it then. Forgetting it at
/// every submission made each texture read query multi-GiB regions again
/// (tens of milliseconds a query, dozens of submissions a frame): the
/// loading screens ran at a few frames a second.
struct MappedScope(bool);

impl MappedScope {
    fn enter() -> Self {
        Self(IN_SUBMISSION.with(|f| f.replace(true)))
    }
}

impl Drop for MappedScope {
    fn drop(&mut self) {
        IN_SUBMISSION.with(|f| f.set(self.0));
    }
}

/// Forget cached `VirtualQuery` spans (title memory was freed or re-protected,
/// or a new submission starts).
pub(crate) fn invalidate_mapped_ranges() {
    MAPPED_GEN.fetch_add(1, Ordering::Release);
    if let Some(c) = MAPPED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        c.bump_generation();
    }
}

#[repr(C)]
pub struct D3D12CommandQueueX {
    pub header: ComHeader<CommandQueueVTable>,
    pub submitted_lists: AtomicU32,
    pub submitted_commands: AtomicU32,
    pub hoisted_clamps: AtomicU32,
    pub executed_gpu_dispatches: AtomicU32,
    /// Lists run by parallel command-buffer recording.
    pub parallel_lists: AtomicU32,
    pub frame_clock: Mutex<FramePacingClock>,
    /// Optional live Vulkan 1.3 BDA runner + compiled SPIR-V pipeline table.
    pub gpu_runner: Option<Arc<ComputeRunner>>,
    pub pipelines: PipelineTable,
    /// Vulkan images for the T#s / S#s translated shaders use.
    pub textures: SharedTextures,
    late_wb_len: Arc<std::sync::atomic::AtomicUsize>,
    /// Serializes replay across queues sharing a device.
    pub(crate) replay_guard: Arc<Mutex<()>>,
    defer_image_write_back: bool,
    /// Render targets by console address, described like textures.
    pub render_targets: Mutex<HashMap<u64, [u32; 8]>>,
    /// `RECTLIST` geometry shaders by the vertex shader's parameter locations.
    rect_gs: Mutex<HashMap<Vec<u32>, std::sync::Arc<Vec<u32>>>>,
    pub executed_draws: AtomicU32,
    /// Draws and dispatches `SetPredication` skipped.
    pub predicated_skips: AtomicU32,
    /// Console memory: mirrors are synced before each list and read back
    /// where a list asks for it.
    pub uma: Option<Arc<Mutex<UmaManager>>>,
    pub synced_bytes: std::sync::atomic::AtomicU64,
    pub readback_bytes: std::sync::atomic::AtomicU64,
    /// GPU-visible scratch memory (spilled root arguments, vertex-buffer
    /// tables, emulated mesh output): a ring of arenas ([`ScratchRing`]).
    /// Allocations remain immutable until the GPU has finished the work
    /// that used their arena.
    scratch: Mutex<ScratchRing>,
    /// VRAM arenas for emulated mesh output ([`MeshScratch`]).
    mesh_scratch: Mutex<MeshScratch>,
    /// The indirect clamps' shared work budget for the current
    /// `ExecuteCommandLists`: a zeroed u32 in `scratch`, `(console VA, BDA)`,
    /// made at the first clamp, and how much it allows (MiniXS
    /// `larp-gpu/src/indirect.rs` BUDGET, 2^27 threads a list).
    clamp_budget: Mutex<Option<(u64, u64)>>,
    clamp_budget_limit: AtomicU32,
    /// The origin of `WriteTimestamp` values (1 GHz, like
    /// `GetTimestampFrequency` reports).
    epoch: std::time::Instant,
    /// Messages already logged once (unsupported paths).
    logged: Mutex<std::collections::HashSet<&'static str>>,
    /// Parallel thin-list flattener for multi-list `ExecuteCommandLists` batches.
    pub translation_pool: ThinTranslationPool,
    /// Dedicated copy/upload staging queue.
    pub upload_queue: Mutex<UploadQueue>,
    /// Persistent `ID3D12PipelineLibrary` store.
    pub pipeline_library: Mutex<PipelineLibrary>,
    /// Optional content-addressed on-disk texture store.
    pub texture_store: Mutex<Option<TextureStore>>,
    /// CPU/GPU timeline profiler (Chrome Trace JSON export).
    pub timeline: Mutex<TimelineProfiler>,
    /// VRAM residency (`ID3D12Device::MakeResident` / `Evict`), shared by
    /// every queue of a device.
    pub residency: SharedResidency,
    /// Packed 64 KiB slab sub-allocator for small indirect/budget buffers.
    pub budget_slabs: Mutex<strata_gpu::memory_stack::BudgetSlabPacker>,
    /// Hardware acceleration structure tracker (`BuildAccel` / `CopyAccel`).
    pub accel_structs: Mutex<strata_gpu::raytracing::AccelStructManager>,
}

static CMD_QUEUE_VTABLE: CommandQueueVTable = CommandQueueVTable {
    query_interface: queue_qi,
    add_ref: queue_add_ref,
    release: queue_release,
    execute_command_lists: queue_execute_command_lists,
    present_x: queue_present_x,
};

impl D3D12CommandQueueX {
    pub fn new_boxed() -> *mut Self {
        Self::new_boxed_with_runner(None)
    }

    pub fn new_boxed_with_runner(gpu_runner: Option<Arc<ComputeRunner>>) -> *mut Self {
        Self::new_boxed_shared(
            gpu_runner,
            None,
            Arc::new(Mutex::new(HashMap::new())),
            Arc::new(Mutex::new(TextureCache::new())),
        )
    }

    /// As [`Self::new_boxed_with_runner`], with console memory attached.
    pub fn new_boxed_with_memory(
        gpu_runner: Arc<ComputeRunner>,
        uma: Arc<Mutex<UmaManager>>,
    ) -> *mut Self {
        Self::new_boxed_shared(
            Some(gpu_runner),
            Some(uma),
            Arc::new(Mutex::new(HashMap::new())),
            Arc::new(Mutex::new(TextureCache::new())),
        )
    }

    /// An engine sharing a device's pipelines and textures (every queue of
    /// a `ID3D12Device` sees the PSOs and images the others made).
    pub fn new_boxed_shared(
        gpu_runner: Option<Arc<ComputeRunner>>,
        uma: Option<Arc<Mutex<UmaManager>>>,
        pipelines: PipelineTable,
        textures: SharedTextures,
    ) -> *mut Self {
        if uma.is_some() {
            let mut g = present_target::PROBE_TEXTURES
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if g.as_ref().is_none_or(|w| w.strong_count() == 0) {
                *g = Some(Arc::downgrade(&textures));
            }
        }
        if let Some(u) = &uma {
            textures.lock().unwrap().set_title_uma(Arc::downgrade(u));
        }
        strata_gpu::texture::set_gpu_wrote(batch_raw_writes::note_range);
        let late_wb_len = textures.lock().unwrap().late_wb_counter();
        let guest_bytes = crate::title_fixes::title_memory_bytes();
        textures.lock().unwrap().set_guest_bytes(guest_bytes);
        // With console memory attached, writes to shadowed (write-watched)
        // mirrors are logged: clean textures there bind without a re-hash.
        // `STRATA_TEXTURE_DIRTY_TRACKING=0` always re-hashes.
        if uma.is_some()
            && crate::envx::var("STRATA_TEXTURE_DIRTY_TRACKING").map_or(true, |v| v.trim() != "0")
        {
            let mut t = textures.lock().unwrap();
            t.set_dirty_tracking(true);
            // Read new SRVs' title memory on a worker before draws bind them.
            if let Some(uma) = &uma
                && !t.prefetch_enabled()
                && crate::envx::var("STRATA_TEXTURE_PREFETCH").map_or(true, |v| v.trim() != "0")
            {
                let uma = SharedUma(Arc::clone(uma));
                t.enable_prefetch(Arc::new(move |a: u64, n: usize| {
                    if n as u64 > guest_bytes {
                        return None;
                    }
                    let host = uma
                        .get()
                        .lock()
                        .ok()?
                        .host_ptr_any(a)
                        .map_or(a as *const u8, |p| p as *const u8);
                    // SAFETY: checked readable for `n` bytes just before.
                    readable(host as u64, n)
                        .then(|| unsafe { std::slice::from_raw_parts(host, n) }.to_vec())
                }));
            }
        }
        // `STRATA_DEFER_WRITE_BACK=0` disables deferred write-backs and forces
        // immediate CPU retile write-backs after every draw.
        let defer_image_write_back = uma.is_some()
            && !crate::envx::var("STRATA_DEFER_WRITE_BACK").is_ok_and(|v| v.trim() == "0");
        if let Some(uma) = &uma
            && defer_image_write_back
        {
            let (r, w) = (SharedUma(Arc::clone(uma)), SharedUma(Arc::clone(uma)));
            textures.lock().unwrap().defer_write_backs(
                Arc::new(move |runner, a, n| {
                    TitleMemory {
                        uma: Some(r.get()),
                        runner: Some(runner),
                    }
                    .read_for_write_back(a, n)
                }),
                Arc::new(move |runner, a, bytes| {
                    TitleMemory {
                        uma: Some(w.get()),
                        runner: Some(runner),
                    }
                    .write(a, bytes)
                }),
            );
        }
        let auto_store = crate::envx::var("STRATA_TEXTURE_STORE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .and_then(|dir| {
                let path = std::path::PathBuf::from(dir);
                let s1 = TextureStore::open(&path).ok()?;
                if let Ok(s2) = TextureStore::open(&path) {
                    textures.lock().unwrap().attach_store(s2);
                }
                Some(s1)
            });
        Box::into_raw(Box::new(Self {
            header: ComHeader {
                vtable: &CMD_QUEUE_VTABLE,
                ref_count: AtomicU32::new(1),
            },
            submitted_lists: AtomicU32::new(0),
            submitted_commands: AtomicU32::new(0),
            hoisted_clamps: AtomicU32::new(0),
            executed_gpu_dispatches: AtomicU32::new(0),
            parallel_lists: AtomicU32::new(0),
            frame_clock: Mutex::new(FramePacingClock::new(60)),
            gpu_runner,
            pipelines,
            textures,
            late_wb_len,
            replay_guard: Arc::new(Mutex::new(())),
            defer_image_write_back,
            render_targets: Mutex::new(HashMap::new()),
            rect_gs: Mutex::new(HashMap::new()),
            executed_draws: AtomicU32::new(0),
            predicated_skips: AtomicU32::new(0),
            uma,
            synced_bytes: std::sync::atomic::AtomicU64::new(0),
            readback_bytes: std::sync::atomic::AtomicU64::new(0),
            scratch: Mutex::new(ScratchRing::default()),
            mesh_scratch: Mutex::new(MeshScratch::default()),
            clamp_budget: Mutex::new(None),
            clamp_budget_limit: AtomicU32::new(CLAMP_BUDGET_PER_LIST),
            epoch: std::time::Instant::now(),
            logged: Mutex::new(std::collections::HashSet::new()),
            translation_pool: ThinTranslationPool::new(
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4),
            ),
            upload_queue: Mutex::new(UploadQueue::default()),
            pipeline_library: Mutex::new(PipelineLibrary::default()),
            texture_store: Mutex::new(auto_store),
            timeline: Mutex::new(TimelineProfiler::new()),
            residency: Arc::new(Mutex::new(strata_gpu::residency::ResidencyManager::new(
                4 << 30,
            ))),
            budget_slabs: Mutex::new(strata_gpu::memory_stack::BudgetSlabPacker::default()),
            accel_structs: Mutex::new(strata_gpu::raytracing::AccelStructManager::new()),
        }))
    }

    /// Opens an on-disk content-addressed texture store for converted textures.
    pub fn open_texture_store(&self, dir: &std::path::Path) -> std::io::Result<()> {
        let store = TextureStore::open(dir)?;
        *self.texture_store.lock().unwrap() = Some(store);
        // Texture binds check the store on a miss and fill it after detiling.
        self.textures
            .lock()
            .unwrap()
            .attach_store(TextureStore::open(dir)?);
        Ok(())
    }

    /// Exports all recorded queue spans as Chrome Trace JSON (`chrome://tracing`).
    pub fn timeline_chrome_trace(&self) -> String {
        self.timeline.lock().unwrap().to_chrome_trace_json()
    }

    pub(crate) fn prepare_submission(&self) {
        let prepare = strata_gpu::perf::start();
        let srvs = std::mem::take(&mut *SRV_PREFETCH.lock().unwrap_or_else(|e| e.into_inner()));
        if !srvs.is_empty() {
            let mut textures = self.textures.lock().unwrap();
            if textures.prefetch_enabled() {
                for words in srvs {
                    textures.prefetch(words);
                }
            }
        }
        // Drain any queued host-to-UMA uploads before running commands.
        {
            let mem = TitleMemory {
                uma: self.uma.as_deref(),
                runner: self.gpu_runner.as_deref(),
            };
            let t0 = self.timeline.lock().unwrap().now_us();
            let mut uq = self.upload_queue.lock().unwrap();
            let prev_bytes = uq.total_bytes_uploaded;
            uq.flush(|dst_va, data| {
                if mem.write(dst_va, data) {
                    strata_gpu::perf::upload_bytes(data.len() as u64);
                } else {
                    strata_gpu::perf::binding_errors(1);
                    crate::crash::log_line("queued upload: destination is unavailable");
                }
            });
            if uq.total_bytes_uploaded > prev_bytes {
                let mut tl = self.timeline.lock().unwrap();
                let dur = tl.now_us().saturating_sub(t0);
                tl.record_span("UploadQueue::flush", SpanTrack::UploadCopy, t0, dur);
            }
        }
        if let Some(prepare) = prepare {
            strata_gpu::perf::preparation_ns(prepare.elapsed().as_nanos() as u64);
        }
    }

    /// Executes a batch of closed command lists, translating multi-list batches
    /// in parallel via [`ThinTranslationPool`] and draining queued uploads first.
    pub fn execute_command_lists(&self, lists: Vec<ThinCommandList>) {
        if lists.is_empty() {
            return;
        }
        let _replay = self.replay_guard.lock().unwrap_or_else(|e| e.into_inner());
        resolve_bound_pipelines(&lists);
        // A new budget for the indirect clamps of this submission.
        *self.clamp_budget.lock().unwrap() = None;
        self.clamp_budget_limit.store(
            u32::try_from(lists.len())
                .unwrap_or(u32::MAX)
                .saturating_mul(CLAMP_BUDGET_PER_LIST)
                .min(1 << 31),
            Ordering::Relaxed,
        );
        self.prepare_submission();
        if self.defer_image_write_back
            && !Self::strict_write_back()
            && let Some(runner) = self.gpu_runner.as_deref()
        {
            runner.open_persistent_batch();
        }
        if lists.len() == 1 {
            self.execute_thin_locked(&lists[0]);
            return;
        }
        let prepare = strata_gpu::perf::start();
        let t0 = self.timeline.lock().unwrap().now_us();
        let batches = self.translation_pool.translate_parallel(lists);
        if let Some(prepare) = prepare {
            strata_gpu::perf::preparation_ns(prepare.elapsed().as_nanos() as u64);
        }
        {
            let mut tl = self.timeline.lock().unwrap();
            let dur = tl.now_us().saturating_sub(t0);
            tl.record_span(
                format!("ThinTranslationPool({})", batches.len()),
                SpanTrack::Cpu,
                t0,
                dur,
            );
        }
        let flattened: Vec<ThinCommandList> = batches
            .into_iter()
            .map(|batch| {
                let mut list = ThinCommandList::new();
                list.hoisted_clamps = batch.hoisted_clamps;
                for op in batch.ops {
                    list.push(op);
                }
                list
            })
            .collect();
        if self.execute_parallel(&flattened) {
            return;
        }
        if flattened.len() > 1 {
            let _outer_batch = self.gpu_runner.as_deref().map(|r| r.open_batch());
            batch_raw_writes::clear();
            for list in &flattened {
                self.execute_thin_locked_with(list, false);
            }
            if let Some(runner) = self.gpu_runner.as_deref() {
                self.settle_list_work(runner);
            }
        } else {
            for list in &flattened {
                self.execute_thin_locked(list);
            }
        }
    }

    /// Plans one list for [`Self::execute_parallel`]: its dispatches with
    /// their push constants, or `None` when it holds anything the serial
    /// replay does on the CPU between GPU commands (draws, copies, queries,
    /// predication, root/vertex tables, image bindings, indirect clamps).
    fn plan_compute_list(
        &self,
        pipes: &HashMap<PipelineKey, PipelineEntry>,
        list: &ThinCommandList,
    ) -> Option<Vec<(PipelineKey, Vec<u8>, [u32; 3])>> {
        if !list.hoisted_clamps.is_empty() {
            return None;
        }
        let mut active: Option<PipelineKey> = None;
        let mut shadow = [0u32; 256];
        let mut out = Vec::new();
        for cmd in list.commands() {
            match cmd {
                // Left out by the hang guard: its work is not planned.
                ThinCommand::BindPipeline(k) => {
                    active = (!crate::hang_guard::bind(k.0)).then_some(*k);
                }
                ThinCommand::PushUserSgprs { offset_dw, values } => {
                    for (i, &v) in values.iter().enumerate() {
                        let idx = (*offset_dw as usize) + i;
                        if idx < shadow.len() {
                            shadow[idx] = v;
                        }
                    }
                }
                ThinCommand::Dispatch {
                    x,
                    y,
                    z,
                    is_thread_count,
                } => {
                    let groups = if *is_thread_count {
                        [(*x).div_ceil(64).max(1), (*y).max(1), (*z).max(1)]
                    } else {
                        [*x, *y, *z]
                    };
                    if !direct_groups_ok(groups, active) {
                        continue;
                    }
                    // Serially a dispatch with no known pipeline is skipped.
                    let Some((k, entry)) = active.and_then(|k| pipes.get(&k).map(|e| (k, e)))
                    else {
                        continue;
                    };
                    // Image binding and write-back need the serial replay.
                    if !entry.images.is_empty() {
                        return None;
                    }
                    // This planner accepts only direct root values.
                    let push = shadow[..32].iter().flat_map(|w| w.to_le_bytes()).collect();
                    out.push((k, push, groups));
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// Records each eligible compute-only list in one Vulkan command buffer
    /// and submits the buffers in list order.
    /// Returns `false` (having run nothing) when any list needs the serial
    /// replay; `STRATA_SERIAL_LISTS=1` forces that.
    fn execute_parallel(&self, lists: &[ThinCommandList]) -> bool {
        use strata_gpu::runner::ParallelDispatchError;

        let Some(runner) = &self.gpu_runner else {
            return false;
        };
        static SERIAL_LISTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if lists.is_empty()
            || *SERIAL_LISTS.get_or_init(|| crate::envx::var_os("STRATA_SERIAL_LISTS").is_some())
        {
            return false;
        }
        let _mapped = MappedScope::enter();
        let pipes = self.pipelines.lock().unwrap();
        let mut plans = Vec::with_capacity(lists.len());
        for list in lists {
            match self.plan_compute_list(&pipes, list) {
                Some(plan) => plans.push(plan),
                None => return false,
            }
        }
        if plans.len() == 1 && plans[0].len() < 2 {
            return false;
        }
        // Serially every list syncs the title's CPU writes first; nothing
        // the title does lands between lists of one call, so once suffices.
        if let Some(uma) = &self.uma {
            match uma.lock().unwrap().sync_mirrors(runner) {
                Ok(stats) => {
                    self.synced_bytes.fetch_add(stats.bytes, Ordering::Relaxed);
                }
                Err(error) => {
                    crate::crash::log_line(&format!("parallel list mirror sync: {error}"));
                    return false;
                }
            }
        }
        let jobs: Vec<Vec<strata_gpu::runner::ListDispatch<'_>>> = plans
            .iter()
            .map(|plan| {
                plan.iter()
                    .map(|(k, push, groups)| strata_gpu::runner::ListDispatch {
                        spirv: &pipes[k].spirv,
                        push,
                        groups: *groups,
                    })
                    .collect()
            })
            .collect();
        match runner.try_dispatch_lists_parallel(&jobs) {
            Ok(()) => {
                let n: usize = jobs.iter().map(Vec::len).sum();
                self.executed_gpu_dispatches
                    .fetch_add(n as u32, Ordering::Relaxed);
                self.parallel_lists
                    .fetch_add(lists.len() as u32, Ordering::Relaxed);
            }
            Err(ParallelDispatchError::Recording(error)) => {
                crate::crash::log_line(&format!("parallel list recording: {error}"));
                return false;
            }
            Err(ParallelDispatchError::Submission(error)) => {
                crate::crash::log_line(&format!("parallel list submission: {error}"));
            }
        }
        drop(pipes);
        for list in lists {
            crate::frame_capture::record(list);
            self.submitted_lists.fetch_add(1, Ordering::Relaxed);
            self.submitted_commands
                .fetch_add(list.commands().len() as u32, Ordering::Relaxed);
        }
        true
    }

    pub fn register_pipeline(&self, key: PipelineKey, spirv_words: Vec<u32>) {
        let spirv_hash = strata_gpu::runner::spirv_hash(&spirv_words);
        self.pipelines.lock().unwrap().insert(
            key,
            PipelineEntry {
                spirv: spirv_words,
                spirv_hash,
                vertex: None,
                vertex_hash: 0,
                hull: None,
                domain: None,
                geometry: None,
                task: None,
                mesh: None,
                mesh_emu: None,
                images: Vec::new(),
                gfx: None,
                half_views: Vec::new(),
                user_data_remap: Vec::new(),
                ms_user_data_remap: Vec::new(),
                ms_image_count: 0,
                geo_push_moves: Vec::new(),
                geo_buffer: None,
                extra_stages: Vec::new(),
                ps_buffer: None,
                raw_memory_access: Default::default(),
                stored_buffers: None,
            },
        );
    }

    /// Translates a console vertex + pixel shader pair into a graphics
    /// pipeline. The pixel shader's images take the set-0 slots after the
    /// vertex shader's; it runs whole quads when the device has quad control.
    pub fn register_rdna2_graphics_pipeline(
        &self,
        key: PipelineKey,
        vs_words: &[u32],
        ps_words: &[u32],
    ) -> Result<(), strata_shader::CompileError> {
        let quad = self.gpu_runner.as_ref().is_some_and(|r| r.quad_control);
        let entry = translate_graphics(vs_words, ps_words, quad, None)?;
        self.pipelines.lock().unwrap().insert(key, entry);
        Ok(())
    }

    /// Describes the render target at `desc.base_address` (what
    /// `OMSetRenderTargets` names by address) as an image in title memory.
    pub fn register_render_target(&self, desc: ImageDescriptor) {
        self.render_targets
            .lock()
            .unwrap()
            .insert(desc.base_address, desc.encode());
    }

    /// Translates console RDNA2 code and registers it, with the descriptor
    /// trace that tells, at each dispatch, which T#/S# every image
    /// instruction reads.
    pub fn register_rdna2_pipeline(
        &self,
        key: PipelineKey,
        rdna2_words: &[u32],
        workgroup_size: [u32; 3],
    ) -> Result<(), strata_shader::CompileError> {
        let entry = translate_compute(rdna2_words, workgroup_size)?;
        self.pipelines.lock().unwrap().insert(key, entry);
        Ok(())
    }

    /// The GPU clock `WriteTimestamp` writes (ns since the engine started).
    pub fn timestamp_ns(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }

    /// Reports draw state that is recorded but not executed: stream-output
    /// targets (no transform feedback path writes SO buffers or their
    /// filled-size counters) and a shading-rate image (only the constant
    /// rate from `RSSetShadingRate` reaches the pipeline).
    fn report_unexecuted_state(&self, st: &DrawState) {
        if st.stream_output.iter().any(Option::is_some) {
            self.log_once(
                "draw with stream-output targets bound: transform feedback is not executed; SO buffers and filled sizes are not written",
            );
        }
        if st.shading_rate_image.is_some() {
            self.log_once(
                "draw with a shading-rate image bound: per-region shading rates are not applied (constant rate only)",
            );
        }
    }

    /// Logs `what` the first time only.
    fn log_once(&self, what: &'static str) {
        if self.logged.lock().unwrap().insert(what) {
            crate::crash::log_line(what);
        }
    }

    fn log_dispatch_failure(&self, error: strata_gpu::context::GpuError) {
        let kind = match error {
            strata_gpu::context::GpuError::DispatchGroups { .. } => "dispatch group limit",
            _ => "dispatch execution failure",
        };
        if self.logged.lock().unwrap().insert(kind) {
            crate::crash::log_line(&format!("dispatch failed: {error}"));
        }
    }
}

/// Runs shader translation on a thread with a large stack. Translation
/// recurses over a shader's blocks, and a title's own threads (which call
/// CreatePipelineState) have the stack the title chose: a large shader
/// overflowed one. Darner and victory-rx580 likewise size their threads'
/// stacks themselves.
fn on_translation_stack(
    f: impl FnOnce() -> Result<PipelineEntry, strata_shader::CompileError> + Send,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    thread_local! {
        static BIG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if BIG.with(std::cell::Cell::get) {
        return f();
    }
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("strata-translate".into())
            .stack_size(64 << 20)
            .spawn_scoped(scope, || {
                BIG.with(|b| b.set(true));
                f()
            })
            .expect("spawn a translation thread")
            .join()
            // A translator panic (logged by the panic hook) skips this
            // pipeline; title threads cannot unwind, so passing it on
            // would end the process.
            .unwrap_or_else(|e| {
                let why = e
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| e.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown".into());
                Err(strata_shader::CompileError::Panicked(why))
            })
    })
}

/// A compute pipeline from console RDNA2 code, with its image trace.
pub fn translate_compute(
    rdna2_words: &[u32],
    workgroup_size: [u32; 3],
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let words = rdna2_words.to_vec();
    with_translation_limit(
        &format!("compute (workgroup {workgroup_size:?})"),
        vec![("cs", rdna2_words.to_vec())],
        move || on_translation_stack(|| translate_compute_on_stack(&words, workgroup_size)),
    )
}

/// Runs a translation on its own thread for at most [`TRANSLATION_LIMIT`].
/// One that never ends (a translator bug) would hold the title's thread,
/// and with it the frame, forever: past the limit its pipeline is skipped
/// and its programs saved for a test (`stuck-<tag>-<hash>.bin`).
fn with_translation_limit(
    what: &str,
    programs: Vec<(&'static str, Vec<u32>)>,
    f: impl FnOnce() -> Result<PipelineEntry, strata_shader::CompileError> + Send + 'static,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let (tx, rx) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("strata-translate".into())
        .stack_size(64 << 20)
        .spawn(move || {
            let r =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| {
                    Err(strata_shader::CompileError::Panicked("translation".into()))
                });
            let _ = tx.send(r);
        });
    if spawned.is_err() {
        return Err(strata_shader::CompileError::Panicked(
            "no translation thread".into(),
        ));
    }
    let limit = translation_limit(std::thread::current().name());
    match rx.recv_timeout(limit) {
        Ok(r) => r,
        Err(_) => {
            let dir = crate::crash::log_destination()
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_default();
            let mut saved = Vec::new();
            for (tag, words) in &programs {
                let hash = words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| {
                    (h ^ u64::from(w)).wrapping_mul(0x100_0000_01b3)
                });
                let path = dir.join(format!("stuck-{tag}-{hash:016x}.bin"));
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = std::fs::write(&path, bytes);
                saved.push(path.display().to_string());
            }
            crate::crash::log_line(&format!(
                "{what} translation still running after {}s: skipped, programs saved to {}",
                limit.as_secs(),
                saved.join(", ")
            ));
            Err(strata_shader::CompileError::Panicked(
                "translation timed out".into(),
            ))
        }
    }
}

/// `STRATA_SPIRV_DUMP=<hash>[,<hash>...]`: SPIR-V hashes (as `odd store
/// V#` lines print them) whose compute shaders are dumped when translated.
fn spirv_dump_wanted() -> &'static [u64] {
    static W: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        crate::envx::var("STRATA_SPIRV_DUMP")
            .map(|v| {
                v.split(',')
                    .filter_map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok())
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// Writes the console words (`.bin`) and the decoded program with its
/// descriptor origins (`.txt`) of a wanted shader to
/// `%LOCALAPPDATA%\strata\spirv-<hash>.*`, once.
fn dump_by_spirv_hash(
    hash: u64,
    words: &[u32],
    decoded: &[strata_shader::rdna2::DecodedInst],
    uses: &[DescriptorUse],
    stored: Option<&[DescriptorUse]>,
) {
    if !spirv_dump_wanted().contains(&hash) {
        return;
    }
    let Ok(dir) = std::env::var("LOCALAPPDATA") else {
        return;
    };
    let base = std::path::Path::new(&dir)
        .join("strata")
        .join(format!("spirv-{hash:016x}"));
    if base.with_extension("txt").exists() {
        return;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let _ = std::fs::write(base.with_extension("bin"), bytes);
    let mut text = String::new();
    for di in decoded {
        text.push_str(&format!("{di:?}\n"));
    }
    text.push_str("\n== descriptor uses\n");
    for u in uses {
        text.push_str(&format!("{u:?}\n"));
    }
    text.push_str(&format!("\n== stored buffers\n{stored:#?}\n"));
    let _ = std::fs::write(base.with_extension("txt"), text);
    crate::crash::log_line(&format!(
        "dumped shader spirv {hash:016x} to {}",
        base.display()
    ));
}

/// How long a translation may run before its pipeline is skipped.
const TRANSLATION_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

/// How long a translation on a background translator may run: the
/// title's thread does not wait for it, so the limit only catches a
/// translator that never ends. At [`TRANSLATION_LIMIT`] a compute program
/// of 83,440 dwords that translates in 9.9 s alone was skipped for the
/// whole run (G133, at startup on a below-normal-priority translator
/// beside dozens of others); a culling pass skipped so leaves the
/// indirect mesh counts at their reset (DarlingLucia `cullfirst.rs`: the
/// culling chain is waited for however long it takes).
const BACKGROUND_TRANSLATION_LIMIT: std::time::Duration = std::time::Duration::from_secs(300);

/// The limit for a translation on the thread named `thread`.
fn translation_limit(thread: Option<&str>) -> std::time::Duration {
    if thread.is_some_and(|n| {
        n.starts_with("strata-pso-translate-") || n.starts_with("strata-pso-urgent-")
    }) {
        BACKGROUND_TRANSLATION_LIMIT
    } else {
        TRANSLATION_LIMIT
    }
}

#[cfg(test)]
mod translation_limit_tests {
    use super::*;

    #[test]
    fn background_translators_get_the_long_limit() {
        for n in ["strata-pso-translate-0", "strata-pso-urgent-1"] {
            assert_eq!(translation_limit(Some(n)), BACKGROUND_TRANSLATION_LIMIT);
        }
        assert_eq!(translation_limit(Some("main")), TRANSLATION_LIMIT);
        assert_eq!(translation_limit(None), TRANSLATION_LIMIT);
    }
}

/// Counts translations by the console wave size their container gave
/// (32, 64, 0 = none seen), logged at powers of two.
pub(crate) fn note_console_wave(kind: &str, wave: u32) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static COUNTS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    let i = match wave {
        32 => 0,
        64 => 1,
        _ => 2,
    };
    let n = COUNTS[i].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        crate::crash::log_line(&format!(
            "[strata] console wave: {kind} #{n} is {} (wave32 {}, wave64 {}, unknown {})",
            match wave {
                32 => "wave32",
                64 => "wave64",
                _ => "unknown",
            },
            COUNTS[0].load(Relaxed),
            COUNTS[1].load(Relaxed),
            COUNTS[2].load(Relaxed)
        ));
    }
}

fn translate_compute_on_stack(
    rdna2_words: &[u32],
    workgroup_size: [u32; 3],
) -> Result<PipelineEntry, strata_shader::CompileError> {
    // The console wave size its container gave (vodka `native.wave64`):
    // a wave32 program keeps its lanes and ballots in its own host half.
    let opts = BuildOptions {
        console_wave: strata_shader::wave::console_wave(rdna2_words),
        ..BuildOptions::default()
    };
    note_console_wave("compute", opts.console_wave);
    let (compiled, decoded) = crate::shader_disk::compile(rdna2_words, workgroup_size, &opts)?;
    let uses = trace_descriptors(&decoded);
    let stored = stored_buffers(&decoded, &uses);
    let uses_for_dump = if spirv_dump_wanted().is_empty() {
        Vec::new()
    } else {
        uses.clone()
    };
    let images = planned_image_bindings(&decoded, &uses, 0, 0)
        .into_iter()
        .zip(uses)
        .filter_map(|(b, u)| b.map(|b| (u, b)))
        .collect();
    let spirv_hash = strata_gpu::runner::spirv_hash(&compiled.spirv);
    dump_by_spirv_hash(
        spirv_hash,
        rdna2_words,
        &decoded,
        &uses_for_dump,
        stored.as_deref(),
    );
    Ok(PipelineEntry {
        spirv: compiled.spirv,
        spirv_hash,
        vertex: None,
        vertex_hash: 0,
        hull: None,
        domain: None,
        geometry: None,
        task: None,
        mesh: None,
        mesh_emu: None,
        images,
        gfx: None,
        half_views: compiled.half_views,
        user_data_remap: Vec::new(),
        ms_user_data_remap: Vec::new(),
        ms_image_count: 0,
        geo_push_moves: Vec::new(),
        geo_buffer: None,
        extra_stages: Vec::new(),
        ps_buffer: None,
        raw_memory_access: Default::default(),
        stored_buffers: stored,
    })
}

/// A graphics pipeline from a console vertex + pixel shader pair. The pixel
/// shader's images take the set-0 slots after the vertex shader's.
pub fn translate_graphics(
    vs_words: &[u32],
    ps_words: &[u32],
    quad_control: bool,
    state: Option<GraphicsPsoState>,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    translate_graphics_with_flags(
        vs_words,
        ps_words,
        quad_control,
        state,
        TranslateFlags::default(),
    )
}

/// As [`translate_graphics`], with explicit [`TranslateFlags`].
pub fn translate_graphics_with_flags(
    vs_words: &[u32],
    ps_words: &[u32],
    quad_control: bool,
    state: Option<GraphicsPsoState>,
    flags: TranslateFlags,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let (vs, ps) = (vs_words.to_vec(), ps_words.to_vec());
    with_translation_limit(
        "graphics",
        vec![("vs", vs.clone()), ("ps", ps.clone())],
        move || {
            on_translation_stack(|| {
                translate_graphics_with_flags_on_stack(&vs, &ps, quad_control, state, flags)
            })
        },
    )
}

fn translate_graphics_with_flags_on_stack(
    vs_words: &[u32],
    ps_words: &[u32],
    quad_control: bool,
    state: Option<GraphicsPsoState>,
    flags: TranslateFlags,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let vs_opts = BuildOptions {
        stage: Stage::Vertex,
        amd_rdna4_get_dimensions_split: flags.amd_rdna4_get_dimensions_split,
        vertex_inputs: flags.vertex_inputs.clone(),
        ..Default::default()
    };
    let (vs, vs_decoded) = crate::shader_disk::compile(vs_words, [1, 1, 1], &vs_opts)?;
    let vs_uses = trace_descriptors(&vs_decoded);
    let vs_bind = planned_image_bindings(&vs_decoded, &vs_uses, 0, 0);
    let next = |pick: fn(&ImageBinding) -> Option<u32>| {
        vs_bind
            .iter()
            .flatten()
            .filter_map(pick)
            .map(|s| s + 1)
            .max()
            .unwrap_or(0)
    };
    let tex_base = next(|b| match b {
        ImageBinding::Sampled(s) | ImageBinding::Fetched(s) => Some(*s),
        ImageBinding::Storage(_) => None,
    });
    let stor_base = next(|b| match b {
        ImageBinding::Storage(s) => Some(*s),
        _ => None,
    });
    let ps_opts = BuildOptions {
        stage: Stage::Pixel,
        texture_slot_base: tex_base,
        storage_slot_base: stor_base,
        require_full_quads: quad_control,
        early_fragment_tests: flags.early_fragment_tests,
        ps_cb_shader_mask: flags.ps_cb_shader_mask,
        amd_rdna4_get_dimensions_split: flags.amd_rdna4_get_dimensions_split,
        ps_input_vgprs: None,
        tess_factor_srsrc: None,
        sig_registers: flags.ps_links.clone(),
        ..BuildOptions::default()
    };
    let (ps, ps_decoded) = crate::shader_disk::compile(ps_words, [1, 1, 1], &ps_opts)?;
    // `STRATA_PS_DUMP=1`: each pixel shader's decoded program, named by its
    // translation's FNV hash (which `STRATA_TRACE_BINK` logs for the movie draw).
    if crate::envx::var("STRATA_PS_DUMP").is_ok_and(|v| v == "1") {
        let h = spirv_fnv(&ps.spirv);
        let text: String = ps_decoded.iter().map(|i| format!("{i:?}\n")).collect();
        let _ = std::fs::write(format!("ps-{h:016x}.txt"), text);
    }
    if trace_draws_enabled() {
        static SHADER_TRACE_COUNT: std::sync::atomic::AtomicU32 =
            std::sync::atomic::AtomicU32::new(0);
        let n = SHADER_TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 20 {
            crate::crash::log_line(&format!(
                "TRACE_SHADERS[{n}] vs_len={} ps_len={}",
                vs_decoded.len(),
                ps_decoded.len()
            ));
            for (i, inst) in vs_decoded.iter().take(64).enumerate() {
                crate::crash::log_line(&format!("TRACE_VS[{n}][{i}]: {inst:?}"));
            }
            for (i, inst) in ps_decoded.iter().take(64).enumerate() {
                crate::crash::log_line(&format!("TRACE_PS[{n}][{i}]: {inst:?}"));
            }
        }
    }
    let ps_uses = trace_descriptors(&ps_decoded);
    if trace_draws_enabled() {
        static DUMPED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if ps_uses
            .iter()
            .any(|u| matches!(u.sampler, Some(Origin::Unknown)))
            && DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2
        {
            for u in &ps_uses {
                crate::crash::log_line(&format!(
                    "UNK_SAMPLER use: pc={} res={} samp={:?}",
                    u.pc, u.resource, u.sampler
                ));
            }
            for inst in ps_decoded.iter().take(80) {
                crate::crash::log_line(&format!("UNK_SAMPLER ps: {inst:?}"));
            }
        }
    }
    let ps_bind = planned_image_bindings(&ps_decoded, &ps_uses, tex_base, stor_base);
    let stored = match (
        stored_buffers(&vs_decoded, &vs_uses),
        stored_buffers(&ps_decoded, &ps_uses),
    ) {
        (Some(mut vs_s), Some(ps_s)) => {
            for u in ps_s {
                if !vs_s.iter().any(|o| o.resource == u.resource) {
                    vs_s.push(u);
                }
            }
            Some(vs_s)
        }
        _ => None,
    };
    let vs_image_count = vs_bind.iter().filter(|b| b.is_some()).count();
    let images = vs_bind
        .into_iter()
        .zip(vs_uses)
        .chain(ps_bind.into_iter().zip(ps_uses))
        .filter_map(|(b, u)| b.map(|b| (u, b)))
        .collect();
    let spirv_hash = strata_gpu::runner::spirv_hash(&ps.spirv);
    let vertex_hash = strata_gpu::runner::spirv_hash(&vs.spirv);
    Ok(PipelineEntry {
        spirv: ps.spirv,
        spirv_hash,
        vertex: Some(vs.spirv),
        vertex_hash,
        hull: None,
        domain: None,
        geometry: None,
        task: None,
        mesh: None,
        mesh_emu: None,
        images,
        gfx: state,
        half_views: ps.half_views,
        user_data_remap: Vec::new(),
        ms_user_data_remap: Vec::new(),
        ms_image_count: vs_image_count,
        geo_push_moves: Vec::new(),
        geo_buffer: None,
        extra_stages: Vec::new(),
        ps_buffer: None,
        raw_memory_access: Default::default(),
        stored_buffers: stored,
    })
}

/// Extracts `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` (bit 12) from a raw FSSM
/// or DXBC-wrapped FSSM pixel shader blob.
pub fn early_fragment_tests_from_bytecode(bytes: &[u8]) -> bool {
    if let Ok(prog) = strata_shader::container::parse_fssm(bytes) {
        return prog.early_fragment_tests();
    }
    if let Ok(dxbc) = strata_shader::container::parse_dxbc(bytes) {
        for chunk in dxbc.chunks {
            if let Ok(prog) = strata_shader::container::parse_fssm(chunk.data) {
                if prog.early_fragment_tests() {
                    return true;
                }
            }
        }
    }
    false
}

/// Optional per-pipeline shader translation flags (driver quirks + console PS metadata).
#[derive(Debug, Clone, Default)]
pub struct TranslateFlags {
    pub early_fragment_tests: bool,
    pub ps_cb_shader_mask: u32,
    pub emulate_mesh: bool,
    pub mesh_desc: Option<strata_shader::geometry::MeshShaderDesc>,
    pub amd_rdna4_get_dimensions_split: bool,
    pub vertex_inputs: Vec<strata_shader::VertexInputElement>,
    /// The pixel shader's `v_interp attr` -> the location of the vertex
    /// (or mesh) shader's `exp param` with the same semantic ([`ps_linkage`]).
    pub ps_links: Vec<strata_shader::container::FssmSigRegister>,
}

/// Links a pixel shader's interpolated inputs to the vertex (or mesh)
/// shader's parameter exports of the same pipeline by semantic, as the
/// console does (`SPI_PS_INPUT_CNTL`): the PS reads `attr N` from whichever
/// `exp param` carries the semantic of its input row, which need not be
/// param N. Rows are matched through the containers' `ISG1`/`OSG1` parts
/// (semantic name and index); the stage data gives each row's attr/param
/// (MiniXS `native.rs`). A vertex shader's `exp param P` is location P, so
/// each pixel input gets the location of its producer's param. Only links
/// that differ from the identity, or that move a component, are returned.
pub fn ps_linkage(vs: &[u8], ps: &[u8]) -> Vec<strata_shader::container::FssmSigRegister> {
    use strata_shader::container::{FssmSigRegister, fssm_blocks, fssm_stage_io};
    use strata_shader::dxil::signature_part;
    let (Some(vs_fssm), Some(ps_fssm)) = (
        fssm_blocks(vs).into_iter().next(),
        fssm_blocks(ps).into_iter().next(),
    ) else {
        return Vec::new();
    };
    let outputs = fssm_stage_io(&vs_fssm).outputs;
    let inputs = fssm_stage_io(&ps_fssm).ps_inputs;
    let (osg, isg) = (signature_part(vs, *b"OSG1"), signature_part(ps, *b"ISG1"));
    if crate::bink::trace_on() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 400 {
            let el = |v: &[strata_shader::dxil::DxSignatureElement]| {
                v.iter()
                    .map(|e| {
                        format!(
                            "{}{}@r{}m{:x}sv{}",
                            e.semantic_name, e.semantic_index, e.register, e.mask, e.system_value
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            crate::crash::log_line(&format!(
                "linkage: vs out {outputs:?} [{}] | ps in {inputs:?} [{}]",
                el(&osg),
                el(&isg)
            ));
        }
    }
    if outputs.is_empty() || inputs.is_empty() {
        return Vec::new();
    }
    if osg.is_empty() || isg.is_empty() {
        return Vec::new();
    }
    let first_comp = |mask: u8| mask.trailing_zeros().min(3);
    let mut links = Vec::new();
    for &(attr, row) in &inputs {
        // The user elements of the input row (system values are not interpolated attributes).
        let Some(input) = isg
            .iter()
            .find(|e| e.register == u32::from(row) && e.system_value == 0)
        else {
            continue;
        };
        let Some(output) = osg.iter().find(|e| {
            e.system_value == 0
                && e.semantic_index == input.semantic_index
                && e.semantic_name.eq_ignore_ascii_case(&input.semantic_name)
        }) else {
            continue;
        };
        let Some(&(param, _)) = outputs
            .iter()
            .find(|&&(_, r)| u32::from(r) == output.register)
        else {
            continue;
        };
        let (from, to) = (first_comp(input.mask), first_comp(output.mask));
        // An input read at a lower component than its producer writes: the
        // channel moves up by the difference (a move down is not expressible).
        let component = to.saturating_sub(from);
        if param != attr || component != 0 {
            links.push(FssmSigRegister {
                param_index: attr,
                location: u32::from(param),
                component,
            });
        }
    }
    if !links.is_empty() {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            crate::crash::log_line(&format!(
                "shader linkage: pixel inputs moved to their producer's parameter by semantic: {}",
                links
                    .iter()
                    .map(|l| format!("attr{}->param{}+{}", l.param_index, l.location, l.component))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    links
}

fn minimal_empty_fragment_spirv() -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 5, 0];
    w.extend_from_slice(&[(2 << 16) | 17, 1]);
    w.extend_from_slice(&[(3 << 16) | 14, 0, 1]);
    w.extend_from_slice(&[(5 << 16) | 15, 4, 1, u32::from_le_bytes(*b"main"), 0]);
    w.extend_from_slice(&[(3 << 16) | 16, 1, 7]);
    w.extend_from_slice(&[(2 << 16) | 19, 2]);
    w.extend_from_slice(&[(3 << 16) | 33, 3, 2]);
    w.extend_from_slice(&[(5 << 16) | 54, 2, 1, 0, 3]);
    w.extend_from_slice(&[(2 << 16) | 248, 4]);
    w.extend_from_slice(&[(1 << 16) | 253]);
    w.extend_from_slice(&[(1 << 16) | 56]);
    w
}

/// Translates a depth-only graphics pipeline (VS + optional HS/DS/GS, no PS)
/// such as Z-prepass or shadow-map passes.
pub fn translate_graphics_depth_only_with_flags(
    vs_words: &[u32],
    hs_words: Option<&[u32]>,
    ds_words: Option<&[u32]>,
    gs_words: Option<&[u32]>,
    state: Option<GraphicsPsoState>,
    flags: TranslateFlags,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let vs = vs_words.to_vec();
    let own = |w: Option<&[u32]>| w.map(<[u32]>::to_vec);
    let (hs, ds, gs) = (own(hs_words), own(ds_words), own(gs_words));
    let mut programs = vec![("vs", vs.clone())];
    for (tag, w) in [("hs", &hs), ("ds", &ds), ("gs", &gs)] {
        if let Some(w) = w {
            programs.push((tag, w.clone()));
        }
    }
    with_translation_limit("graphics-depth", programs, move || {
        on_translation_stack(|| {
            let vs_opts = BuildOptions {
                stage: Stage::Vertex,
                amd_rdna4_get_dimensions_split: flags.amd_rdna4_get_dimensions_split,
                vertex_inputs: flags.vertex_inputs.clone(),
                ..Default::default()
            };
            let (vs, vs_decoded) = crate::shader_disk::compile(&vs, [1, 1, 1], &vs_opts)?;
            let vs_uses = trace_descriptors(&vs_decoded);
            let vs_bind = planned_image_bindings(&vs_decoded, &vs_uses, 0, 0);
            let stored = stored_buffers(&vs_decoded, &vs_uses);
            let images = vs_bind
                .into_iter()
                .zip(vs_uses)
                .filter_map(|(b, u)| b.map(|b| (u, b)))
                .collect();
            let ps_spirv = minimal_empty_fragment_spirv();
            let spirv_hash = strata_gpu::runner::spirv_hash(&ps_spirv);
            let vertex_hash = strata_gpu::runner::spirv_hash(&vs.spirv);
            let mut entry = PipelineEntry {
                spirv: ps_spirv,
                spirv_hash,
                vertex: Some(vs.spirv),
                vertex_hash,
                hull: None,
                domain: None,
                geometry: None,
                task: None,
                mesh: None,
                mesh_emu: None,
                images,
                gfx: state,
                half_views: Vec::new(),
                user_data_remap: Vec::new(),
                ms_user_data_remap: Vec::new(),
                ms_image_count: 0,
                geo_push_moves: Vec::new(),
                geo_buffer: None,
                extra_stages: Vec::new(),
                ps_buffer: None,
                raw_memory_access: Default::default(),
                stored_buffers: stored,
            };
            add_extra_stages(&mut entry, hs.as_deref(), ds.as_deref(), gs.as_deref())?;
            Ok(entry)
        })
    })
}

/// Translates a graphics pipeline with optional Hull, Domain, Geometry shaders,
/// and per-pipeline [`TranslateFlags`].
#[allow(clippy::too_many_arguments)]
pub fn translate_graphics_full_with_flags(
    vs_words: &[u32],
    ps_words: &[u32],
    hs_words: Option<&[u32]>,
    ds_words: Option<&[u32]>,
    gs_words: Option<&[u32]>,
    quad_control: bool,
    state: Option<GraphicsPsoState>,
    flags: TranslateFlags,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let (vs, ps) = (vs_words.to_vec(), ps_words.to_vec());
    let own = |w: Option<&[u32]>| w.map(<[u32]>::to_vec);
    let (hs, ds, gs) = (own(hs_words), own(ds_words), own(gs_words));
    let mut programs = vec![("vs", vs.clone()), ("ps", ps.clone())];
    for (tag, w) in [("hs", &hs), ("ds", &ds), ("gs", &gs)] {
        if let Some(w) = w {
            programs.push((tag, w.clone()));
        }
    }
    with_translation_limit("graphics", programs, move || {
        on_translation_stack(|| {
            translate_graphics_full_with_flags_on_stack(
                &vs,
                &ps,
                hs.as_deref(),
                ds.as_deref(),
                gs.as_deref(),
                quad_control,
                state,
                flags,
            )
        })
    })
}

fn translate_graphics_full_with_flags_on_stack(
    vs_words: &[u32],
    ps_words: &[u32],
    hs_words: Option<&[u32]>,
    ds_words: Option<&[u32]>,
    gs_words: Option<&[u32]>,
    quad_control: bool,
    state: Option<GraphicsPsoState>,
    flags: TranslateFlags,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let mut entry = translate_graphics_with_flags(vs_words, ps_words, quad_control, state, flags)?;
    add_extra_stages(&mut entry, hs_words, ds_words, gs_words)?;
    Ok(entry)
}

/// The next free (texture, storage) slots after `images`.
fn next_slot_bases(images: &[(DescriptorUse, ImageBinding)]) -> (u32, u32) {
    let mut next = (0, 0);
    for (_, b) in images {
        match b {
            ImageBinding::Sampled(s) | ImageBinding::Fetched(s) => next.0 = next.0.max(s + 1),
            ImageBinding::Storage(s) => next.1 = next.1.max(s + 1),
        }
    }
    next
}

/// Translates the hull and domain (both or neither) and geometry shaders
/// of a graphics PSO into `entry`: each with its images in slots after the
/// other stages' (they took the vertex shader's slots before), listed in
/// [`PipelineEntry::extra_stages`] for their own user SGPRs.
fn add_extra_stages(
    entry: &mut PipelineEntry,
    hs_words: Option<&[u32]>,
    ds_words: Option<&[u32]>,
    gs_words: Option<&[u32]>,
) -> Result<(), strata_shader::CompileError> {
    let mut stages: Vec<(ExtraStageKind, &[u32])> = Vec::new();
    if let (Some(h), Some(d)) = (hs_words, ds_words) {
        stages.push((ExtraStageKind::Hull, h));
        stages.push((ExtraStageKind::Domain, d));
        if let Some(ref mut g) = entry.gfx {
            g.patch_control_points = 3;
        }
    }
    if let Some(g) = gs_words {
        stages.push((ExtraStageKind::Geometry, g));
    }
    for (kind, words) in stages {
        let slots = next_slot_bases(&entry.images);
        let spv = match kind {
            ExtraStageKind::Hull => crate::shader_disk::compile_hull(
                words,
                &strata_shader::tessellation::HullShaderDesc::default(),
                slots,
            )?,
            ExtraStageKind::Domain => crate::shader_disk::compile_domain(
                words,
                &strata_shader::tessellation::DomainShaderDesc::default(),
                slots,
            )?,
            ExtraStageKind::Geometry => crate::shader_disk::compile_geometry(
                words,
                &strata_shader::geometry::GeometryShaderDesc::default(),
                slots,
            )?,
        };
        let decoded = strata_shader::rdna2::decode_program(words)?;
        let uses = trace_descriptors(&decoded);
        let bind = planned_image_bindings(&decoded, &uses, slots.0, slots.1);
        let start = entry.images.len();
        entry.images.extend(
            bind.into_iter()
                .zip(uses)
                .filter_map(|(b, u)| b.map(|b| (u, b))),
        );
        let images = start..entry.images.len();
        match kind {
            ExtraStageKind::Hull => entry.hull = Some(spv),
            ExtraStageKind::Domain => entry.domain = Some(spv),
            ExtraStageKind::Geometry => entry.geometry = Some(spv),
        }
        entry.extra_stages.push(ExtraStage {
            kind,
            remap: Vec::new(),
            images,
            push_moves: Vec::new(),
            buffer: None,
        });
    }
    Ok(())
}

/// Translates a graphics pipeline with optional Hull, Domain, and Geometry shaders.
#[allow(clippy::too_many_arguments)]
pub fn translate_graphics_full(
    vs_words: &[u32],
    ps_words: &[u32],
    hs_words: Option<&[u32]>,
    ds_words: Option<&[u32]>,
    gs_words: Option<&[u32]>,
    quad_control: bool,
    state: Option<GraphicsPsoState>,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    translate_graphics_full_with_flags(
        vs_words,
        ps_words,
        hs_words,
        ds_words,
        gs_words,
        quad_control,
        state,
        TranslateFlags::default(),
    )
}

/// Translates an Amplification (optional) + Mesh + Pixel pipeline for `VK_EXT_mesh_shader`.
pub fn translate_mesh(
    as_words: Option<&[u32]>,
    ms_words: &[u32],
    ps_words: Option<&[u32]>,
    quad_control: bool,
    state: Option<GraphicsPsoState>,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    translate_mesh_with_flags(
        as_words,
        ms_words,
        ps_words,
        quad_control,
        state,
        TranslateFlags::default(),
    )
}

/// As [`translate_mesh`], with explicit [`TranslateFlags`].
pub fn translate_mesh_with_flags(
    as_words: Option<&[u32]>,
    ms_words: &[u32],
    ps_words: Option<&[u32]>,
    quad_control: bool,
    state: Option<GraphicsPsoState>,
    flags: TranslateFlags,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let own = |w: Option<&[u32]>| w.map(<[u32]>::to_vec);
    let (task, ms, ps) = (own(as_words), ms_words.to_vec(), own(ps_words));
    let mut programs = vec![("ms", ms.clone())];
    for (tag, w) in [("as", &task), ("ps", &ps)] {
        if let Some(w) = w {
            programs.push((tag, w.clone()));
        }
    }
    with_translation_limit("mesh", programs, move || {
        on_translation_stack(|| {
            translate_mesh_with_flags_on_stack(
                task.as_deref(),
                &ms,
                ps.as_deref(),
                quad_control,
                state,
                flags,
            )
        })
    })
}

fn translate_mesh_with_flags_on_stack(
    as_words: Option<&[u32]>,
    ms_words: &[u32],
    ps_words: Option<&[u32]>,
    quad_control: bool,
    state: Option<GraphicsPsoState>,
    flags: TranslateFlags,
) -> Result<PipelineEntry, strata_shader::CompileError> {
    let task = match as_words {
        Some(w) => Some(crate::shader_disk::compile_task(
            w,
            &strata_shader::geometry::TaskShaderDesc::default(),
        )?),
        None => None,
    };
    let ms_decoded = strata_shader::rdna2::decode_program(ms_words)?;
    let ms_uses = trace_descriptors(&ms_decoded);
    let ms_bind = planned_image_bindings(&ms_decoded, &ms_uses, 0, 0);
    let ms_image_count = ms_bind.iter().filter(|b| b.is_some()).count();
    let next = |pick: fn(&ImageBinding) -> Option<u32>| {
        ms_bind
            .iter()
            .flatten()
            .filter_map(pick)
            .map(|s| s + 1)
            .max()
            .unwrap_or(0)
    };
    let tex_base = next(|b| match b {
        ImageBinding::Sampled(s) | ImageBinding::Fetched(s) => Some(*s),
        ImageBinding::Storage(_) => None,
    });
    let stor_base = next(|b| match b {
        ImageBinding::Storage(s) => Some(*s),
        _ => None,
    });
    let (ps_spirv, images, half_views, pixel_inputs) = if let Some(ps_w) = ps_words {
        let ps_opts = BuildOptions {
            stage: Stage::Pixel,
            texture_slot_base: tex_base,
            storage_slot_base: stor_base,
            require_full_quads: quad_control,
            early_fragment_tests: flags.early_fragment_tests,
            ps_cb_shader_mask: flags.ps_cb_shader_mask,
            amd_rdna4_get_dimensions_split: flags.amd_rdna4_get_dimensions_split,
            sig_registers: flags.ps_links.clone(),
            ..Default::default()
        };
        let (ps, ps_decoded) = crate::shader_disk::compile(ps_w, [1, 1, 1], &ps_opts)?;
        let ps_uses = trace_descriptors(&ps_decoded);
        let ps_bind = planned_image_bindings(&ps_decoded, &ps_uses, tex_base, stor_base);
        let imgs = ms_bind
            .into_iter()
            .zip(ms_uses)
            .chain(ps_bind.into_iter().zip(ps_uses))
            .filter_map(|(b, u)| b.map(|b| (u, b)))
            .collect();
        (ps.spirv, imgs, ps.half_views, ps.pixel_inputs)
    } else {
        // Depth-only mesh pass: minimal empty fragment shader.
        let (_, frag) =
            strata_shader::dxil::compile_dxil_to_spirv(&[], [1, 1, 1]).unwrap_or_else(|_| {
                (
                    strata_shader::dxil::DxilStage::Pixel,
                    minimal_empty_fragment_spirv(),
                )
            });
        let imgs = ms_bind
            .into_iter()
            .zip(ms_uses)
            .filter_map(|(b, u)| b.map(|b| (u, b)))
            .collect();
        (frag, imgs, Vec::new(), Vec::new())
    };
    let mesh_desc = flags.mesh_desc.unwrap_or_default();
    let mut ps_spirv = ps_spirv;
    let mut ps_buffer = None;
    let (mesh, mesh_emu, vertex_hash) = if flags.emulate_mesh {
        let e = crate::shader_disk::compile_mesh_emulated(ms_words, &mesh_desc, &pixel_inputs)?;
        match place_emulation_words(e, &ps_spirv, strata_gpu::layout::wide_push()) {
            Some((e, compute_words, vs_words, ps_moved)) => {
                if let Some((ps, buf)) = ps_moved {
                    ps_spirv = ps;
                    ps_buffer = Some(buf);
                }
                let compute_hash = strata_gpu::runner::spirv_hash(&e.compute);
                let vertex_hash = strata_gpu::runner::spirv_hash(&e.vertex);
                (
                    None,
                    Some(EmulatedMeshPipeline {
                        compute: e.compute,
                        compute_hash,
                        vertex: e.vertex,
                        vertex_hash,
                        param_locations: e.param_locations,
                        max_vertices: e.max_vertices,
                        max_primitives: e.max_primitives,
                        compute_words,
                        vs_words,
                    }),
                    compute_hash,
                )
            }
            None => {
                // Past 128 bytes of push constants the RX 580's driver
                // promises nothing: such a PSO is not drawn.
                static NO_ROOM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if NO_ROOM.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    crate::crash::log_line(
                        "mesh emulation: no push words for the vertex shader's pointer, even past the pixel shader's (or a computed push index); PSO not drawn",
                    );
                }
                (None, None, 0)
            }
        }
    } else {
        let mesh = crate::shader_disk::compile_mesh_native(ms_words, &mesh_desc, &pixel_inputs)?;
        let vertex_hash = strata_gpu::runner::spirv_hash(&mesh);
        (Some(mesh), None, vertex_hash)
    };
    let spirv_hash = strata_gpu::runner::spirv_hash(&ps_spirv);
    Ok(PipelineEntry {
        spirv: ps_spirv,
        spirv_hash,
        vertex: None,
        vertex_hash,
        hull: None,
        domain: None,
        geometry: None,
        task,
        mesh,
        mesh_emu,
        images,
        gfx: state,
        half_views,
        user_data_remap: Vec::new(),
        ms_user_data_remap: Vec::new(),
        ms_image_count,
        geo_push_moves: Vec::new(),
        geo_buffer: None,
        extra_stages: Vec::new(),
        ps_buffer,
        raw_memory_access: Default::default(),
        stored_buffers: None,
    })
}

/// Whether occlusion/pipeline-stats/timestamp queries avoid synchronous
/// per-draw `vkWaitForFences` stalls (`STRATA_FAST_QUERIES=0` disables; off in
/// unit tests so query conformance tests still exercise Vulkan query pools).
fn fast_queries() -> bool {
    if cfg!(test) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_FAST_QUERIES").map_or(true, |v| v.trim() != "0"))
}

/// Calibrates the GPU timestamp domain once via `query_gpu_timestamp_ns()` and
/// advances lock-free from `Instant` on subsequent `EndQuery(TIMESTAMP)` calls,
/// avoiding a synchronous `one_shot` GPU stall on every profiler marker.
fn calibrated_gpu_timestamp_ns(runner: &ComputeRunner) -> Option<u64> {
    static CAL: std::sync::OnceLock<Option<(u64, std::time::Instant)>> = std::sync::OnceLock::new();
    let (base_ns, t0) = (*CAL.get_or_init(|| {
        runner
            .query_gpu_timestamp_ns()
            .ok()
            .map(|ns| (ns, std::time::Instant::now()))
    }))?;
    Some(base_ns.wrapping_add(t0.elapsed().as_nanos() as u64))
}

/// Source for a shader user SGPR in `UserDataRemap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserDataSource {
    RootSlot {
        slot: u8,
        src_dword: u8,
        /// Byte offset in dwords added to a 64-bit descriptor-table VA
        /// (`FssmRootParam::table_offset_dwords`, `root_type == 3`).
        table_offset_dwords: u32,
    },
    ResourceHeap(u8),
    SamplerHeap(u8),
}

/// Maps a root-signature parameter or descriptor heap dword onto a shader's hardware user SGPR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserDataRemap {
    pub source: UserDataSource,
    pub dst_sgpr: u8,
}

/// Builds a per-PSO user-SGPR remap table from each stage's `FSSM` `RECORD_LAYOUT`.
pub fn build_user_data_remap(blobs: &[&[u8]]) -> Vec<UserDataRemap> {
    let mut out = Vec::new();
    for blob in blobs {
        let layout = strata_shader::container::extract_fssm_root_layout(blob);
        // A table's ranges each have an entry, and several share the table's
        // user SGPR: the SGPR holds the start of the table's lowest range,
        // which the program's load offsets count from. Taking the first
        // entry's offset (a later range's, 128 dwords) moved the instance
        // culls' counter V# (table+5920) onto a null slot, so every survivor
        // count was dropped (G152/G153) and the mesh draws got no groups. A
        // table with one range keeps its offset (G145: 541db0aa needs it).
        let lowest = |user_sgpr: u8, slot: u8| {
            layout
                .iter()
                .filter(|q| q.root_type == 3 && q.user_sgpr == user_sgpr && q.slot == slot)
                .map(|q| q.table_offset_dwords)
                .min()
                .unwrap_or(0)
        };
        for p in &layout {
            if p.root_type == 3 {
                let low = lowest(p.user_sgpr, p.slot);
                if low != p.table_offset_dwords {
                    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                        crate::crash::log_line(&format!(
                            "root layout: table slot {} in s{} has ranges at {} and {} dwords; its SGPR takes {low}",
                            p.slot, p.user_sgpr, low, p.table_offset_dwords
                        ));
                    }
                }
            }
        }
        for p in layout.iter().map(|p| {
            let mut p = *p;
            if p.root_type == 3 {
                p.table_offset_dwords = lowest(p.user_sgpr, p.slot);
            }
            p
        }) {
            let dwords = match p.root_type {
                0 => p.sgprs.max(1),          // Constants
                1 => p.sgprs.clamp(2, 2),     // Descriptor (64-bit buffer VA)
                3 => p.sgprs.clamp(1, 2),     // Table (32-bit or 64-bit table VA)
                5 | 6 => p.sgprs.clamp(1, 2), // ResourceHeap / SamplerHeap
                _ => continue,
            };
            for d in 0..dwords {
                let dst = u32::from(p.user_sgpr) + d;
                if dst < 32 && !out.iter().any(|r: &UserDataRemap| r.dst_sgpr == dst as u8) {
                    let source = match p.root_type {
                        5 => UserDataSource::ResourceHeap(d as u8),
                        6 => UserDataSource::SamplerHeap(d as u8),
                        _ => UserDataSource::RootSlot {
                            slot: p.slot,
                            src_dword: d as u8,
                            table_offset_dwords: if p.root_type == 3 {
                                p.table_offset_dwords
                            } else {
                                0
                            },
                        },
                    };
                    out.push(UserDataRemap {
                        source,
                        dst_sgpr: dst as u8,
                    });
                }
            }
        }
    }
    out
}

/// Translates a console virtual address (or an already-translated BDA) into a
/// live 64-bit Vulkan buffer device address, materializing a demand-commit chunk
/// first if needed.
pub(crate) mod batch_raw_writes {
    use std::cell::RefCell;

    #[derive(Default)]
    struct State {
        epoch: u64,
        any_untracked: bool,
        ranges: Vec<(u64, u64)>,
    }

    impl State {
        /// Forgets the noted writes once a submission has happened since
        /// and no async batch is still in flight. An async submission (the
        /// scratch rings submit without waiting) used to clear them while
        /// the GPU was still writing, so a CPU read of those bytes did not
        /// wait for them.
        fn sync_epoch(&mut self) {
            let cur = strata_gpu::batch::flush_epoch();
            if self.epoch != cur && !strata_gpu::batch::any_async_in_flight() {
                self.epoch = cur;
                self.any_untracked = false;
                self.ranges.clear();
            }
        }
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::new(State::default());
    }

    pub(crate) fn note_range(base: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = base.saturating_add(len);
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.sync_epoch();
            if s.any_untracked {
                return;
            }
            // Coalesce overlapping or adjacent ranges before growing the list.
            for r in &mut s.ranges {
                let r_end = r.0.saturating_add(r.1);
                if base <= r_end && r.0 <= end {
                    let new_start = r.0.min(base);
                    let new_end = r_end.max(end);
                    *r = (new_start, new_end - new_start);
                    return;
                }
            }
            if s.ranges.len() < 1024 {
                s.ranges.push((base, len));
            } else {
                s.any_untracked = true;
                s.ranges.clear();
            }
        });
    }

    pub(crate) fn note_untracked() {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.sync_epoch();
            s.any_untracked = true;
            s.ranges.clear();
        });
    }

    pub(crate) fn clear() {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.epoch = strata_gpu::batch::flush_epoch();
            s.any_untracked = false;
            s.ranges.clear();
        });
    }

    pub(crate) fn may_overlap_tracked(addr: u64, len: u64) -> bool {
        let end = addr.saturating_add(len.max(1));
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.sync_epoch();
            s.ranges
                .iter()
                .any(|&(b, l)| l != 0 && b < end && addr < b.saturating_add(l))
        })
    }

    pub(crate) fn may_overlap(addr: u64, len: u64) -> bool {
        let end = addr.saturating_add(len.max(1));
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.sync_epoch();
            s.any_untracked
                || s.ranges
                    .iter()
                    .any(|&(b, l)| l != 0 && b < end && addr < b.saturating_add(l))
        })
    }
}

pub(crate) mod list_timing {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static LISTS: AtomicU64 = AtomicU64::new(0);
    static SYNC_US: AtomicU64 = AtomicU64::new(0);
    static REPLAY_US: AtomicU64 = AtomicU64::new(0);
    static SETTLE_US: AtomicU64 = AtomicU64::new(0);
    static BREAK_US: AtomicU64 = AtomicU64::new(0);
    static BIND_US: AtomicU64 = AtomicU64::new(0);
    static DRAW_US: AtomicU64 = AtomicU64::new(0);
    static DISP_US: AtomicU64 = AtomicU64::new(0);
    static OTHER_US: AtomicU64 = AtomicU64::new(0);
    static LAST_SUBS: AtomicU64 = AtomicU64::new(0);
    static LAST_DEF: AtomicU64 = AtomicU64::new(0);
    static PCR: AtomicU64 = AtomicU64::new(0);
    static PCR_US: AtomicU64 = AtomicU64::new(0);
    static PCR_PRED: AtomicU64 = AtomicU64::new(0);
    static PCR_DRAW_IND: AtomicU64 = AtomicU64::new(0);
    static PCR_DISP_IND: AtomicU64 = AtomicU64::new(0);
    static PCR_EXEC_IND: AtomicU64 = AtomicU64::new(0);
    static BIND_DESC_US: AtomicU64 = AtomicU64::new(0);
    static BIND_TEX_US: AtomicU64 = AtomicU64::new(0);
    static BIND_DYN_US: AtomicU64 = AtomicU64::new(0);
    static BIND_SAMP_US: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn add_pcr_site(site: u8) {
        match site {
            0 => PCR_PRED.fetch_add(1, Relaxed),
            1 => PCR_DRAW_IND.fetch_add(1, Relaxed),
            2 => PCR_DISP_IND.fetch_add(1, Relaxed),
            _ => PCR_EXEC_IND.fetch_add(1, Relaxed),
        };
    }

    pub(crate) fn add_pcr(us: u64) {
        PCR.fetch_add(1, Relaxed);
        PCR_US.fetch_add(us, Relaxed);
    }

    pub(crate) fn add_bind_desc(us: u64) {
        BIND_DESC_US.fetch_add(us, Relaxed);
    }

    pub(crate) fn add_bind_tex(us: u64) {
        BIND_TEX_US.fetch_add(us, Relaxed);
    }

    /// `[storage, sampled hit, sampled miss]`: binds and microseconds.
    static TEX_SPLIT: [(AtomicU64, AtomicU64); 3] =
        [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 3];

    pub(crate) fn add_bind_tex_kind(kind: usize, us: u64) {
        TEX_SPLIT[kind].0.fetch_add(1, Relaxed);
        TEX_SPLIT[kind].1.fetch_add(us, Relaxed);
        BIND_TEX_US.fetch_add(us, Relaxed);
    }

    fn tex_split() -> String {
        let [st, hit, miss] = TEX_SPLIT
            .each_ref()
            .map(|(n, us)| (n.swap(0, Relaxed), us.swap(0, Relaxed) as f64 / 1000.0));
        format!(
            "tex binds: storage {} ({:.0} ms), sampled hit {} ({:.0} ms), sampled miss {} ({:.0} ms); table flushes {}, null views {}",
            st.0,
            st.1,
            hit.0,
            hit.1,
            miss.0,
            miss.1,
            super::TABLE_FLUSHES.swap(0, Relaxed),
            super::NULL_VIEWS.swap(0, Relaxed)
        )
    }

    pub(crate) fn add_bind_dyn(us: u64) {
        BIND_DYN_US.fetch_add(us, Relaxed);
    }

    pub(crate) fn add_bind_samp(us: u64) {
        BIND_SAMP_US.fetch_add(us, Relaxed);
    }

    pub(crate) fn record(sync_us: u64, replay_us: u64, settle_us: u64) {
        LISTS.fetch_add(1, Relaxed);
        SYNC_US.fetch_add(sync_us, Relaxed);
        REPLAY_US.fetch_add(replay_us, Relaxed);
        SETTLE_US.fetch_add(settle_us, Relaxed);
    }

    pub(crate) fn add_break(us: u64) {
        BREAK_US.fetch_add(us, Relaxed);
    }

    pub(crate) fn add_bind(us: u64) {
        BIND_US.fetch_add(us, Relaxed);
    }

    pub(crate) fn add_cmd(kind: u8, us: u64) {
        match kind {
            0 => DRAW_US.fetch_add(us, Relaxed),
            1 => DISP_US.fetch_add(us, Relaxed),
            _ => OTHER_US.fetch_add(us, Relaxed),
        };
    }

    pub(crate) fn take() -> String {
        let lists = LISTS.swap(0, Relaxed);
        let sync_ms = SYNC_US.swap(0, Relaxed) as f64 / 1000.0;
        let replay_ms = REPLAY_US.swap(0, Relaxed) as f64 / 1000.0;
        let settle_ms = SETTLE_US.swap(0, Relaxed) as f64 / 1000.0;
        let break_ms = BREAK_US.swap(0, Relaxed) as f64 / 1000.0;
        let bind_ms = BIND_US.swap(0, Relaxed) as f64 / 1000.0;
        let draw_ms = DRAW_US.swap(0, Relaxed) as f64 / 1000.0;
        let disp_ms = DISP_US.swap(0, Relaxed) as f64 / 1000.0;
        let other_ms = OTHER_US.swap(0, Relaxed) as f64 / 1000.0;
        let (subs, def) = strata_gpu::batch::counts();
        let d_subs = subs.saturating_sub(LAST_SUBS.swap(subs, Relaxed));
        let d_def = def.saturating_sub(LAST_DEF.swap(def, Relaxed));
        let pcr = PCR.swap(0, Relaxed);
        let pcr_ms = PCR_US.swap(0, Relaxed) as f64 / 1000.0;
        let p_pred = PCR_PRED.swap(0, Relaxed);
        let p_di = PCR_DRAW_IND.swap(0, Relaxed);
        let p_ci = PCR_DISP_IND.swap(0, Relaxed);
        let p_ei = PCR_EXEC_IND.swap(0, Relaxed);
        let desc_ms = BIND_DESC_US.swap(0, Relaxed) as f64 / 1000.0;
        let tex_ms = BIND_TEX_US.swap(0, Relaxed) as f64 / 1000.0;
        let dyn_ms = BIND_DYN_US.swap(0, Relaxed) as f64 / 1000.0;
        let samp_ms = BIND_SAMP_US.swap(0, Relaxed) as f64 / 1000.0;
        for line in strata_gpu::submit_sites::take_report(8) {
            crate::crash::log_line(&format!("waited submit: {line}"));
        }
        crate::crash::log_line(&tex_split());
        crate::crash::log_line(&format!(
            "null views by reason: {}",
            super::null_kinds_report()
        ));
        format!(
            "lists {lists} (sync {sync_ms:.0} ms, replay {replay_ms:.0} ms [break {break_ms:.0}, bind {bind_ms:.0} (desc {desc_ms:.0}/tex {tex_ms:.0}/dyn {dyn_ms:.0}/samp {samp_ms:.0}), draw {draw_ms:.0}, disp {disp_ms:.0}, other {other_ms:.0}], settle {settle_ms:.0} ms, subs {d_subs}/def {d_def}/pcr {pcr} ({pcr_ms:.0} ms; pred/di/ci/ei={p_pred}/{p_di}/{p_ci}/{p_ei}))"
        )
    }
}

pub(crate) fn trace_draws_enabled() -> bool {
    static TRACE_DRAWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE_DRAWS
        .get_or_init(|| crate::envx::var("STRATA_TRACE_DRAWS").is_ok_and(|v| v.trim() == "1"))
}

/// Whether a dispatch's group counts are believable; logs the first few
/// that are not, and the caller skips them. The title does dispatch more than
/// 65,535 groups in X (pixel counts: 921,600 = 1280x720, 1,310,720), which
/// the device runs, so the bound is Strata's indirect-guard total
/// ([`crate::indirect_guard::IndirectGuardLimits::max_total_groups`], 4M):
/// runs 241-247 saw the AO blur `3811b0734e389cd6` asked for 3,516,214,472
/// and 3,280,223,416 groups (corrupt title data), which ran past the 2 s TDR
/// and lost the device.
/// Once per emulated-mesh pipeline: the title words the emulation's values
/// went in (words its mesh program and the pixel shader leave free), what
/// the pixel shader reads, and whether it can discard: G136's world mesh
/// draws wrote 0 samples with on-screen geometry passing depth and stencil.
fn emu_collision_check(entry: &PipelineEntry, sgprs: &[u32; 32]) {
    static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Default::default);
        if seen.len() >= 512 || !seen.insert(entry.spirv_hash) {
            return;
        }
    }
    let Some(emu) = &entry.mesh_emu else {
        return;
    };
    let ps = strata_shader::push_scan::push_sgprs_read(&entry.spirv);
    let clash: Vec<u8> = emu
        .vs_words
        .iter()
        .copied()
        .filter(|&w| ps & (1 << w) != 0)
        .collect();
    let title_words: Vec<String> = emu
        .vs_words
        .iter()
        .filter(|&&w| sgprs[usize::from(w)] != 0)
        .map(|&w| format!("s{w}={:#x}", sgprs[usize::from(w)]))
        .collect();
    crate::crash::log_line(&format!(
        "mesh emu {}: compute words {:?}, vertex words {:?} (ps reads {:#010x}{}), merged title data overwritten there [{}], ps may discard {}",
        crate::cull_first::name_of_spirv(entry.spirv_hash)
            .unwrap_or_else(|| format!("{:016x}", entry.spirv_hash)),
        emu.compute_words,
        emu.vs_words,
        ps,
        if clash.is_empty() {
            String::new()
        } else {
            format!(", CLASH at {clash:?}")
        },
        title_words.join(" "),
        strata_shader::push_scan::may_discard(&entry.spirv),
    ));
}

fn sgprs_to_bytes(sgprs: &[u32; 32]) -> [u8; 128] {
    let mut out = [0u8; 128];
    for (i, &w) in sgprs.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn direct_groups_ok(g: [u32; 3], pso: Option<impl std::fmt::Debug>) -> bool {
    let max = crate::indirect_guard::IndirectGuardLimits::default().max_total_groups;
    if groups_fit(g, [u32::MAX; 3], max) {
        return true;
    }
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
        crate::crash::log_line(&format!(
            "dispatch asked for {}x{}x{} groups ({:#x}x{:#x}x{:#x}), pso {:?}: over {max} in all, skipped",
            g[0], g[1], g[2], g[0], g[1], g[2], pso
        ));
    }
    false
}

// Check the original dimensions before any clamping. Truncating a corrupt
// count to 65535 still runs the shader against potentially invalid buffers.
fn groups_fit([x, y, z]: [u32; 3], axes: [u32; 3], total: u64) -> bool {
    use crate::indirect_guard::{
        DispatchIndirectArgs, GuardAction, IndirectGuardLimits, guard_dispatch_args,
    };
    let limits = IndirectGuardLimits {
        max_dispatch_x: axes[0],
        max_dispatch_y: axes[1],
        max_dispatch_z: axes[2],
        max_total_groups: total,
        ..Default::default()
    };
    guard_dispatch_args(&mut DispatchIndirectArgs { x, y, z }, &limits) == GuardAction::Passed
}

fn indirect_draw_ok(vertices: u32, instances: u32) -> bool {
    let limits = crate::indirect_guard::IndirectGuardLimits::default();
    vertices <= limits.max_draw_vertices && instances <= limits.max_draw_instances
}

pub(crate) fn translate_gpu_va(uma: Option<&Mutex<UmaManager>>, va: u64) -> u64 {
    if va == 0 {
        return 0;
    }
    if let Some(u) = uma {
        if let Some(bda) = u.lock().unwrap_or_else(|e| e.into_inner()).bda_of(va) {
            return bda;
        }
        if crate::xmem_reserve::unpinned_chunk_at(va).is_some()
            && crate::thunks::ensure_xmem_reserved_committed(va, 1)
            && let Some(bda) = u.lock().unwrap_or_else(|e| e.into_inner()).bda_of(va)
        {
            return bda;
        }
        // Neither a game address Strata holds nor a device address: the GPU
        // must not get it raw (a page fault removes the device on AMD).
        if let Some(null) = strata_gpu::runner::null_buffer_address() {
            note_untranslated(va);
            return null;
        }
    }
    va
}

/// Logs the first game addresses (by 64 KiB block) sent to the null buffer.
fn note_untranslated(va: u64) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SAID: AtomicU32 = AtomicU32::new(0);
    static BLOCKS: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
    let new_block = BLOCKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(va >> 16);
    if new_block && SAID.fetch_add(1, Ordering::Relaxed) < 32 {
        crate::crash::log_line(&format!(
            "GPU address {va:#x} is in no memory Strata maps for the GPU: pointed at the null buffer"
        ));
    }
}

thread_local! {
    /// Per-SGPR upper 32-bit address words recorded by [`remap_sgprs`] for
    /// 1-dword `RootSlot` / `ResourceHeap` / `SamplerHeap` user SGPRs so
    /// `Origin::Pair { lo: UserSgpr(r), hi: Const(0) }` resolves each SGPR's
    /// exact high word without colliding on `sgprs[31]`.
    static SGPR_HI: std::cell::Cell<[u32; 32]> = const { std::cell::Cell::new([0u32; 32]) };
}

/// One hardware stage's user SGPRs and the high address words
/// [`remap_sgprs`] recorded for them (`SGPR_HI`).
#[derive(Clone)]
pub(crate) struct StageSgprs {
    pub sgprs: [u32; 32],
    pub hi: [u32; 32],
    /// The hull, domain and geometry shaders' own (`sgprs`, `hi`), in
    /// [`PipelineEntry::extra_stages`] order.
    pub extra: Vec<([u32; 32], [u32; 32])>,
}

/// The geometry programs' user SGPRs (the vertex shader, or the mesh and
/// task programs; and each hull, domain and geometry shader): `base`
/// remapped by each one's own root layout, as the console gives each
/// hardware stage its own (XSEmu `binder::user_data`). The merged table
/// where a stage has none. Call it before the pixel shader's
/// [`remap_sgprs`], which leaves `SGPR_HI` for the pixel shader.
fn mesh_stage_sgprs(
    entry: &PipelineEntry,
    base: [u32; 32],
    shadow: &[u32; 256],
    st: &DrawState,
    uma: Option<&Mutex<UmaManager>>,
) -> StageSgprs {
    let own = |remap: &'_ [UserDataRemap]| {
        let remap = if remap.is_empty() {
            &entry.user_data_remap[..]
        } else {
            remap
        };
        let sgprs = remap_sgprs(base, shadow, st, remap, uma);
        (sgprs, SGPR_HI.with(|c| c.get()))
    };
    let extra = entry.extra_stages.iter().map(|x| own(&x.remap)).collect();
    let (sgprs, hi) = own(&entry.ms_user_data_remap);
    StageSgprs { sgprs, hi, extra }
}

/// The block a graphics draw pushes: the merged SGPRs (`merged`), with each
/// geometry program's own values in the words its reads were moved to
/// ([`PipelineEntry::geo_push_moves`], [`ExtraStage::push_moves`]; past 32
/// on a wide block).
fn draw_block(entry: &PipelineEntry, merged: &[u32; 32], geo: &StageSgprs) -> PushBlock {
    let mut out = PushBlock::new(merged);
    for &(from, to) in &entry.geo_push_moves {
        out.put(to, geo.sgprs[usize::from(from)]);
    }
    for (x, (sgprs, _)) in entry.extra_stages.iter().zip(&geo.extra) {
        for &(from, to) in &x.push_moves {
            out.put(to, sgprs[usize::from(from)]);
        }
    }
    out
}

/// Values a program reads from a per-draw buffer: `u32` `i` holds its SGPR
/// `from[i]`; the buffer's address goes in push words `ptr` (a 128-byte
/// block with no room for them).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeoBuffer {
    pub from: Vec<u8>,
    pub ptr: [u8; 2],
}

/// The stages past the vertex and pixel shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtraStageKind {
    Hull,
    Domain,
    Geometry,
}

/// A hull, domain or geometry shader's own user SGPRs and images.
#[derive(Clone, Debug)]
pub struct ExtraStage {
    pub kind: ExtraStageKind,
    /// Its root layout's remap (empty: the merged one).
    pub remap: Vec<UserDataRemap>,
    /// Its images in [`PipelineEntry::images`].
    pub images: std::ops::Range<usize>,
    /// Push words its reads were moved to, `(from, to)`.
    pub push_moves: Vec<(u8, u8)>,
    /// Or it reads them from a per-draw buffer.
    pub buffer: Option<GeoBuffer>,
}

/// A program of a PSO, for the separation below.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ProgramSlot {
    Pixel,
    Vertex,
    Mesh,
    Task,
    Hull,
    Domain,
    Geometry,
}

fn program_of(e: &PipelineEntry, slot: ProgramSlot) -> Option<&Vec<u32>> {
    match slot {
        ProgramSlot::Pixel => Some(&e.spirv),
        ProgramSlot::Vertex => e.vertex.as_ref(),
        ProgramSlot::Mesh => e.mesh.as_ref(),
        ProgramSlot::Task => e.task.as_ref(),
        ProgramSlot::Hull => e.hull.as_ref(),
        ProgramSlot::Domain => e.domain.as_ref(),
        ProgramSlot::Geometry => e.geometry.as_ref(),
    }
}

fn set_program(e: &mut PipelineEntry, slot: ProgramSlot, words: Vec<u32>) {
    match slot {
        ProgramSlot::Pixel => {
            e.spirv_hash = strata_gpu::runner::spirv_hash(&words);
            e.spirv = words;
        }
        ProgramSlot::Vertex => e.vertex = Some(words),
        ProgramSlot::Mesh => e.mesh = Some(words),
        ProgramSlot::Task => e.task = Some(words),
        ProgramSlot::Hull => e.hull = Some(words),
        ProgramSlot::Domain => e.domain = Some(words),
        ProgramSlot::Geometry => e.geometry = Some(words),
    }
}

/// Stage 0: the vertex shader, or the native mesh and task programs; stage
/// `k > 0`: extra stage `k - 1`.
fn stage_programs(e: &PipelineEntry, k: usize) -> Vec<ProgramSlot> {
    if k == 0 {
        return vec![ProgramSlot::Vertex, ProgramSlot::Mesh, ProgramSlot::Task];
    }
    vec![match e.extra_stages[k - 1].kind {
        ExtraStageKind::Hull => ProgramSlot::Hull,
        ExtraStageKind::Domain => ProgramSlot::Domain,
        ExtraStageKind::Geometry => ProgramSlot::Geometry,
    }]
}

/// Where one stage's own values go.
#[derive(Clone, Debug)]
enum Placement {
    None,
    Moves(Vec<(u8, u8)>),
    Buffer(GeoBuffer),
}

/// Gives each geometry program (the vertex shader, or the native mesh and
/// task programs; each hull, domain and geometry shader) its own user
/// SGPRs: its reads of push words where the merged table (the pixel shader
/// first) holds another parameter move into words 32..=39 on a wide block
/// (`wide`), else into words no program reads, else into a per-draw buffer
/// whose address takes two. Where even those two are missing, some of the
/// pixel shader's own reads move into a buffer of its own to make room.
/// Needs each stage's own remap set ([`PipelineEntry::ms_user_data_remap`],
/// [`ExtraStage::remap`]). `Ok(n)`: the reads it moved. `Err` when it
/// cannot (a computed push index, no room even so).
pub(crate) fn separate_geometry_stage_words(
    e: &mut PipelineEntry,
    wide: bool,
) -> Result<usize, &'static str> {
    use strata_shader::push_scan::{
        PUSH_BUFFER_WORDS, push_sgprs_read, push_words_to_buffer, relocate_push_words,
    };
    if e.mesh_emu.is_some() {
        return Ok(0);
    }
    let n_stages = 1 + e.extra_stages.len();
    let src =
        |remap: &[UserDataRemap], d: u8| remap.iter().find(|r| r.dst_sgpr == d).map(|r| r.source);
    let ps_read = push_sgprs_read(&e.spirv);
    if ps_read == u64::MAX {
        return Err("the pixel shader reads its push block by a computed index");
    }
    let mut reads = vec![0u64; n_stages];
    for (k, r) in reads.iter_mut().enumerate() {
        for slot in stage_programs(e, k) {
            if let Some(w) = program_of(e, slot) {
                let m = push_sgprs_read(w);
                if m == u64::MAX {
                    return Err("a geometry program reads its push block by a computed index");
                }
                *r |= m;
            }
        }
    }
    let own: Vec<Vec<UserDataRemap>> = (0..n_stages)
        .map(|k| {
            if k == 0 {
                e.ms_user_data_remap.clone()
            } else {
                e.extra_stages[k - 1].remap.clone()
            }
        })
        .collect();
    let title = |m: u64| m & 0xffff_ffff;
    let all_read = title(reads.iter().fold(ps_read, |m, r| m | r));
    // The words each stage reads where the merged table holds another
    // parameter than its own layout's.
    let need: Vec<Vec<u8>> = (0..n_stages)
        .map(|k| {
            if own[k].is_empty() {
                return Vec::new();
            }
            (0..32u8)
                .filter(|&d| reads[k] & (1 << d) != 0)
                .filter(|&d| src(&e.user_data_remap, d) != src(&own[k], d))
                .collect()
        })
        .collect();
    // The shared high word (31): moved too where room is left and another
    // program reads it.
    let hi31: Vec<bool> = (0..n_stages)
        .map(|k| {
            let others = reads
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != k)
                .fold(ps_read, |m, (_, r)| m | r);
            !own[k].is_empty()
                && reads[k] & (1 << 31) != 0
                && !need[k].contains(&31)
                && others & (1 << 31) != 0
        })
        .collect();
    if need.iter().all(Vec::is_empty) && !hi31.contains(&true) {
        return Ok(0);
    }
    let mut avail: Vec<u8> = Vec::new();
    if wide {
        avail.extend(32..40u8);
    }
    avail.extend((0..32u8).rev().filter(|&w| all_read & (1 << w) == 0));
    let total: usize = need.iter().map(Vec::len).sum();
    let mut placements = vec![Placement::None; n_stages];
    let mut ps_buffer: Option<GeoBuffer> = None;
    if total <= avail.len() {
        let mut words = avail.into_iter();
        let mut moves: Vec<Vec<(u8, u8)>> = need
            .iter()
            .map(|n| {
                n.iter()
                    .map(|&f| (f, words.next().expect("counted")))
                    .collect()
            })
            .collect();
        for (k, m) in moves.iter_mut().enumerate() {
            if hi31[k]
                && let Some(w) = words.next()
            {
                m.push((31, w));
            }
        }
        for (k, m) in moves.into_iter().enumerate() {
            if !m.is_empty() {
                placements[k] = Placement::Moves(m);
            }
        }
    } else {
        let needing: Vec<usize> = (0..n_stages).filter(|&k| !need[k].is_empty()).collect();
        let ptr_words = 2 * needing.len();
        if avail.len() < ptr_words {
            // Room from the pixel shader: its reads of `m` words no other
            // program reads go to a buffer whose address takes two of them.
            let shortfall = ptr_words - avail.len();
            let m = shortfall + 2;
            let others = title(reads.iter().fold(0, |m, r| m | r));
            let candidates: Vec<u8> = (0..32u8)
                .rev()
                .filter(|&w| ps_read & (1 << w) != 0 && others & (1 << w) == 0)
                .collect();
            if candidates.len() < m || m > PUSH_BUFFER_WORDS as usize {
                return Err(
                    "no room for the geometry programs' own SGPRs, even past the pixel shader's",
                );
            }
            let chosen = &candidates[..m];
            ps_buffer = Some(GeoBuffer {
                from: chosen.to_vec(),
                ptr: [chosen[0], chosen[1]],
            });
            avail.extend_from_slice(&chosen[2..]);
        }
        let mut words = avail.into_iter();
        for k in needing {
            let mut from = need[k].clone();
            if hi31[k] {
                from.push(31);
            }
            if from.len() > PUSH_BUFFER_WORDS as usize {
                return Err("more of a geometry program's own SGPRs than its buffer holds");
            }
            let ptr = [
                words.next().expect("counted"),
                words.next().expect("counted"),
            ];
            placements[k] = Placement::Buffer(GeoBuffer { from, ptr });
        }
    }
    // Rewrite the programs, then record where each stage's values go.
    let mut rewritten: Vec<(ProgramSlot, Vec<u32>)> = Vec::new();
    if let Some(buf) = &ps_buffer {
        let slots: Vec<(u32, u32)> = buf
            .from
            .iter()
            .enumerate()
            .map(|(i, &f)| (u32::from(f), i as u32))
            .collect();
        let ps = push_words_to_buffer(
            &e.spirv,
            &slots,
            (u32::from(buf.ptr[0]), u32::from(buf.ptr[1])),
        )
        .ok_or("the pixel shader could not read from its buffer")?;
        rewritten.push((ProgramSlot::Pixel, ps));
    }
    let mut moved = 0;
    for (k, place) in placements.iter().enumerate() {
        for slot in stage_programs(e, k) {
            let Some(w) = program_of(e, slot) else {
                continue;
            };
            let out = match place {
                Placement::None => continue,
                Placement::Moves(m) => relocate_push_words(w, |n| {
                    m.iter()
                        .find(|x| u32::from(x.0) == n)
                        .map_or(n, |x| u32::from(x.1))
                }),
                Placement::Buffer(b) => {
                    let slots: Vec<(u32, u32)> = b
                        .from
                        .iter()
                        .enumerate()
                        .map(|(i, &f)| (u32::from(f), i as u32))
                        .collect();
                    push_words_to_buffer(w, &slots, (u32::from(b.ptr[0]), u32::from(b.ptr[1])))
                }
            }
            .ok_or("a geometry program could not be rewritten")?;
            rewritten.push((slot, out));
        }
        moved += match place {
            Placement::None => 0,
            Placement::Moves(m) => m.len(),
            Placement::Buffer(b) => b.from.len(),
        };
    }
    for (slot, words) in rewritten {
        set_program(e, slot, words);
    }
    for (k, place) in placements.into_iter().enumerate() {
        let (moves, buffer) = match place {
            Placement::None => (Vec::new(), None),
            Placement::Moves(m) => (m, None),
            Placement::Buffer(b) => (Vec::new(), Some(b)),
        };
        if k == 0 {
            e.geo_push_moves = moves;
            e.geo_buffer = buffer;
        } else {
            e.extra_stages[k - 1].push_moves = moves;
            e.extra_stages[k - 1].buffer = buffer;
        }
    }
    e.ps_buffer = ps_buffer;
    e.vertex_hash = strata_gpu::runner::spirv_hash(
        e.vertex
            .as_deref()
            .or(e.mesh.as_deref())
            .unwrap_or_default(),
    );
    Ok(moved)
}

fn remap_sgprs(
    base: [u32; 32],
    shadow: &[u32; 256],
    st: &DrawState,
    remap: &[UserDataRemap],
    uma: Option<&Mutex<UmaManager>>,
) -> [u32; 32] {
    if remap.is_empty() {
        SGPR_HI.with(|c| c.set([0u32; 32]));
        return base;
    }
    let res_heap = if st.resource_heap_va != 0 {
        translate_gpu_va(uma, st.resource_heap_va)
    } else {
        0
    };
    let samp_heap = if st.sampler_heap_va != 0 {
        translate_gpu_va(uma, st.sampler_heap_va)
    } else {
        0
    };
    let mut out = base;
    let mut hi_map = [0u32; 32];
    for r in remap {
        match r.source {
            UserDataSource::RootSlot {
                slot,
                src_dword,
                table_offset_dwords,
            } => {
                if let Some(&off) = st.root_param_offsets.get(slot as usize)
                    && let Some(&val) = shadow.get(off as usize + src_dword as usize)
                {
                    // The range's offset is added here. G145 tried the bare
                    // table address (as XSEmu/vodka/victory bind tables):
                    // programs then read shader code where their V#s are
                    // (541db0aa) and the title crashed (memcpy from a garbage
                    // pointer, game+0x4fd2bdd). Strata's root shadow holds
                    // what the siblings' layouts do not see the same way.
                    let (adj_val, adj_hi) = if table_offset_dwords != 0 {
                        let lo = shadow.get(off as usize).copied().unwrap_or(0);
                        let hi = shadow.get(off as usize + 1).copied().unwrap_or(0);
                        let va = (u64::from(hi) << 32) | u64::from(lo);
                        let shifted = va.wrapping_add(u64::from(table_offset_dwords) * 4);
                        if src_dword == 0 {
                            (shifted as u32, Some((shifted >> 32) as u32))
                        } else {
                            ((shifted >> 32) as u32, None)
                        }
                    } else {
                        (val, shadow.get(off as usize + 1).copied())
                    };
                    out[r.dst_sgpr as usize] = adj_val;
                    if src_dword == 0
                        && !remap.iter().any(|other| {
                            matches!(
                                other.source,
                                UserDataSource::RootSlot {
                                    slot: s2,
                                    src_dword: 1,
                                    ..
                                } if s2 == slot
                            )
                        })
                        && let Some(hi) = adj_hi
                        && hi != 0
                    {
                        hi_map[r.dst_sgpr as usize] = hi;
                        if out[31] == 0 {
                            out[31] = hi;
                        }
                    }
                }
            }
            UserDataSource::ResourceHeap(0) => {
                out[r.dst_sgpr as usize] = res_heap as u32;
                let hi = (res_heap >> 32) as u32;
                if hi != 0 {
                    hi_map[r.dst_sgpr as usize] = hi;
                    if out[31] == 0 {
                        out[31] = hi;
                    }
                }
            }
            UserDataSource::ResourceHeap(1) => {
                out[r.dst_sgpr as usize] = (res_heap >> 32) as u32;
            }
            UserDataSource::SamplerHeap(0) => {
                out[r.dst_sgpr as usize] = samp_heap as u32;
                let hi = (samp_heap >> 32) as u32;
                if hi != 0 {
                    hi_map[r.dst_sgpr as usize] = hi;
                }
            }
            UserDataSource::SamplerHeap(1) => {
                out[r.dst_sgpr as usize] = (samp_heap >> 32) as u32;
            }
            _ => {}
        }
    }
    if out[31] == 0 && (res_heap >> 32) != 0 {
        out[31] = (res_heap >> 32) as u32;
    }
    SGPR_HI.with(|c| c.set(hi_map));
    out
}

/// Software-emulated mesh pipeline (compute + pass-through VS) for GPUs
/// without `VK_EXT_mesh_shader` (e.g. RX 580).
#[derive(Clone)]
pub struct EmulatedMeshPipeline {
    pub compute: Vec<u32>,
    pub compute_hash: u64,
    pub vertex: Vec<u32>,
    pub vertex_hash: u64,
    pub param_locations: Vec<u8>,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// Where the compute pass reads the emulation's values (vertex pointer
    /// lo/hi, index pointer lo/hi, groups per row, dump pointer lo/hi,
    /// groups per column).
    pub compute_words: EmuWords,
    /// Push words the expansion vertex shader reads the vertex pointer
    /// from: 32..=33 on a wide block, else words the pixel shader sharing
    /// its block leaves free.
    pub vs_words: [u8; 2],
}

/// Where a program reads values the host adds to its push block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmuWords {
    /// In these push words (32..=39 on a wide block, else title words the
    /// program leaves free).
    Push([u8; 8]),
    /// In `u32`s 0..8 of a per-draw buffer whose address is in these two
    /// push words (a 128-byte block with no room for eight).
    Buffer([u8; 2]),
}

/// A push block: the title's 32 SGPRs, and on a wide device the 8 words
/// past them.
#[derive(Clone, Copy)]
pub(crate) struct PushBlock {
    bytes: [u8; 160],
    len: usize,
}

impl PushBlock {
    pub(crate) fn new(sgprs: &[u32; 32]) -> Self {
        let mut bytes = [0u8; 160];
        bytes[..128].copy_from_slice(&sgprs_to_bytes(sgprs));
        Self { bytes, len: 128 }
    }

    /// Word `word` (below 40) set to `v`; the block grows past 32 words
    /// for one past them.
    pub(crate) fn put(&mut self, word: u8, v: u32) {
        let at = usize::from(word) * 4;
        self.bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
        self.len = self.len.max(at + 4).max(if word >= 32 { 160 } else { 128 });
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

/// Places the emulation's push words (32..=39) of `e`: as they are on a
/// wide block (`wide`); else in title words the mesh program and the pixel
/// shader (`ps`) leave free, the compute pass's eight in a per-draw buffer
/// where its program leaves fewer. Where the pixel shader leaves no two
/// for the vertex shader's pointer, four of its own reads go to a buffer of
/// its own (the rewritten pixel shader and that buffer, last). `None` when
/// even that finds no room, or a program reads its block by a computed
/// index.
#[allow(clippy::type_complexity)]
fn place_emulation_words(
    e: strata_shader::geometry::EmulatedMeshSpirv,
    ps: &[u32],
    wide: bool,
) -> Option<(
    strata_shader::geometry::EmulatedMeshSpirv,
    EmuWords,
    [u8; 2],
    Option<(Vec<u32>, GeoBuffer)>,
)> {
    use strata_shader::geometry::EMU_PUSH_VERT_LO;
    use strata_shader::push_scan::{
        free_words, push_sgprs_read, push_words_to_buffer, relocate_push_words,
    };
    let base = u32::from(EMU_PUSH_VERT_LO);
    let ms_read = push_sgprs_read(&e.compute);
    let ps_read = push_sgprs_read(ps);
    if ms_read == u64::MAX || ps_read == u64::MAX {
        return None;
    }
    if wide {
        let words: [u8; 8] = std::array::from_fn(|i| EMU_PUSH_VERT_LO + i as u8);
        return Some((
            e,
            EmuWords::Push(words),
            [EMU_PUSH_VERT_LO, EMU_PUSH_VERT_LO + 1],
            None,
        ));
    }
    let (compute, cw) = if let Some(cw) = free_words(ms_read & 0xffff_ffff, 8) {
        let cw: [u8; 8] = cw.try_into().ok()?;
        let compute = relocate_push_words(&e.compute, |n| {
            if (base..base + 8).contains(&n) {
                u32::from(cw[(n - base) as usize])
            } else {
                n
            }
        })?;
        (compute, EmuWords::Push(cw))
    } else {
        let ptr: [u8; 2] = free_words(ms_read & 0xffff_ffff, 2)?.try_into().ok()?;
        let slots: Vec<(u32, u32)> = (0..8).map(|i| (base + i, i)).collect();
        let compute =
            push_words_to_buffer(&e.compute, &slots, (u32::from(ptr[0]), u32::from(ptr[1])))?;
        (compute, EmuWords::Buffer(ptr))
    };
    let vs_title = push_sgprs_read(&e.vertex);
    if vs_title == u64::MAX {
        return None;
    }
    let (vw, ps_moved): ([u8; 2], Option<(Vec<u32>, GeoBuffer)>) =
        match free_words(ps_read | (vs_title & 0xffff_ffff), 2) {
            Some(f) => (f.try_into().ok()?, None),
            None => {
                // Four of the pixel shader's reads (none the vertex shader
                // makes) to a buffer: two words for its address, two for
                // the vertex shader's pointer.
                let chosen: Vec<u8> = (0..32u8)
                    .rev()
                    .filter(|&w| ps_read & (1 << w) != 0 && vs_title & (1 << w) == 0)
                    .take(4)
                    .collect();
                if chosen.len() < 4 {
                    return None;
                }
                let slots: Vec<(u32, u32)> = chosen
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| (u32::from(f), i as u32))
                    .collect();
                let ps =
                    push_words_to_buffer(ps, &slots, (u32::from(chosen[0]), u32::from(chosen[1])))?;
                let buf = GeoBuffer {
                    from: chosen.clone(),
                    ptr: [chosen[0], chosen[1]],
                };
                ([chosen[2], chosen[3]], Some((ps, buf)))
            }
        };
    let vertex = relocate_push_words(&e.vertex, |n| {
        if (base..base + 2).contains(&n) {
            u32::from(vw[(n - base) as usize])
        } else {
            n
        }
    })?;
    // Nothing past the title's words is read any more.
    if push_sgprs_read(&compute) >> 32 != 0 || push_sgprs_read(&vertex) >> 32 != 0 {
        return None;
    }
    Some((
        strata_shader::geometry::EmulatedMeshSpirv {
            compute,
            vertex,
            ..e
        },
        cw,
        vw,
        ps_moved,
    ))
}

/// A registered pipeline: its SPIR-V and the images it binds.
#[derive(Clone)]
pub struct PipelineEntry {
    /// The compute shader, or the pixel shader of a graphics pipeline.
    pub spirv: Vec<u32>,
    /// Precomputed hash of [`Self::spirv`] for O(1) pipeline lookup.
    pub spirv_hash: u64,
    /// The vertex shader of a graphics pipeline.
    pub vertex: Option<Vec<u32>>,
    /// Precomputed hash of [`Self::vertex`] (or [`Self::mesh`]) for O(1) graphics PSO lookup.
    pub vertex_hash: u64,
    /// Optional Hull (`TessellationControl`) shader.
    pub hull: Option<Vec<u32>>,
    /// Optional Domain (`TessellationEvaluation`) shader.
    pub domain: Option<Vec<u32>>,
    /// Optional Geometry shader.
    pub geometry: Option<Vec<u32>>,
    /// Optional Amplification (`TaskEXT`) shader.
    pub task: Option<Vec<u32>>,
    /// Optional Mesh (`MeshEXT`) shader.
    pub mesh: Option<Vec<u32>>,
    /// Software-emulated mesh pipeline for GPUs without `VK_EXT_mesh_shader`.
    pub mesh_emu: Option<EmulatedMeshPipeline>,
    /// Image instructions in program order and the slot each binds.
    pub images: Vec<(DescriptorUse, ImageBinding)>,
    /// The PSO's fixed-function state (`None`: defaults).
    pub gfx: Option<GraphicsPsoState>,
    /// Descriptor slots inferred as 16-bit half-only consumers (eligible for `R16_UINT` views).
    pub half_views: Vec<u32>,
    /// Per-PSO FSSM `RECORD_LAYOUT` mapping from root slot dwords to hardware user SGPRs.
    pub user_data_remap: Vec<UserDataRemap>,
    /// The mesh (and task) programs' own remap: a hardware stage has its own
    /// user SGPRs placed by its own root layout (XSEmu `binder::user_data`),
    /// which `user_data_remap` (all stages, the pixel shader first) loses
    /// wherever the two put different parameters in one SGPR.
    pub ms_user_data_remap: Vec<UserDataRemap>,
    /// How many of `images`, the first ones, the geometry program (mesh
    /// and task, or vertex) reads.
    pub ms_image_count: usize,
    /// Push words the geometry program's reads were moved to, `(from, to)`:
    /// its own value of SGPR `from` goes in word `to` of the draw's block
    /// ([`separate_geometry_stage_words`]).
    pub geo_push_moves: Vec<(u8, u8)>,
    /// Or the geometry program reads them from a per-draw buffer.
    pub geo_buffer: Option<GeoBuffer>,
    /// The hull, domain and geometry shaders' own user SGPRs and images.
    pub extra_stages: Vec<ExtraStage>,
    /// Pixel shader reads moved into a per-draw buffer to free push words
    /// for the other stages (its values: the merged SGPRs).
    pub ps_buffer: Option<GeoBuffer>,
    /// Whether a stage may access raw memory, and whether one may write it.
    pub(crate) raw_memory_access: std::sync::OnceLock<(bool, bool)>,
    /// The V#s every store into title memory goes through, when they are
    /// known ([`stored_buffers`]): a dispatch then logs the ranges they
    /// cover instead of counting a store that may have reached anything.
    pub(crate) stored_buffers: Option<Vec<DescriptorUse>>,
}

impl PipelineEntry {
    fn raw_access(&self) -> (bool, bool) {
        *self.raw_memory_access.get_or_init(|| {
            let stages = [
                Some(&self.spirv),
                self.vertex.as_ref(),
                self.hull.as_ref(),
                self.domain.as_ref(),
                self.geometry.as_ref(),
                self.task.as_ref(),
                self.mesh.as_ref(),
            ];
            let stages = || stages.iter().flatten();
            (
                stages().any(|stage| spirv_may_access_raw_memory(stage)),
                stages().any(|stage| spirv_may_store_raw_memory(stage)),
            )
        })
    }

    fn may_access_raw_memory(&self) -> bool {
        self.raw_access().0
    }

    /// Whether this pipeline may write title memory through raw pointers
    /// (stores and atomics), which no page protection sees.
    pub(crate) fn may_store_raw_memory(&self) -> bool {
        self.raw_access().1
    }

    /// Reports the title memory this run of the pipeline may store to,
    /// before it runs: the ranges of its stored V#s
    /// (`dirty_log::note`), so the texture cache reads again only the
    /// textures over them; else (an address the shader builds, a V# that
    /// cannot be read here) a store that may have reached anything
    /// (`dirty_log::gpu_raw_store`), which makes every cached texture be
    /// read again at its next bind. Run 233 counted every raw-store
    /// dispatch so: ~3,500 textures (2.5 GB) read again each frame, a frame
    /// every 25 s. MiniXS follows the ranges a list writes the same way
    /// (`copyback.rs`, `shadow::Shadow::gpu_writes`).
    /// Whether a stored-to V# can be a buffer the store reaches; one that
    /// cannot (over 4 GiB, or a base outside the addresses the title gets)
    /// is left out of the ranges noted as written, and logged (the first 24
    /// times, then at powers of two).
    ///
    /// Such V#s are descriptor slots the title left unfilled for a store
    /// its program branches around (runs G31-G33: shader `23ac6547`'s
    /// atomic at table offset 256 sits behind `s_cmp_eq_u32 s75, 0`; the
    /// words differ every dispatch, colour constants and texture words). A
    /// store through one would fault the GPU, so the branch is not taken;
    /// but noted, a 1-16 TB "written" range overlapped every address, and
    /// each later CPU read of title memory in the batch waited for the GPU.
    /// `STRATA_STORE_TRACE`: a traced store V# loaded from a table SGPR,
    /// also read without the range offset `remap_sgprs` added, to settle
    /// which address the console reads (G152: the instance culls' counter
    /// V# at table+range+5920 is null).
    fn trace_table_alternative(
        &self,
        origin: &strata_shader::resource::Origin,
        sgprs: &[u32; 32],
        mem: &TitleMemory<'_>,
    ) {
        use strata_shader::resource::Origin;
        static TRACE: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
        let trace = TRACE.get_or_init(|| {
            crate::envx::var("STRATA_STORE_TRACE")
                .map(|v| v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect())
                .unwrap_or_default()
        });
        if !trace.contains(&self.spirv_hash) {
            return;
        }
        let Origin::Load { base, offset } = origin else {
            return;
        };
        let Origin::Pair { lo, .. } = base.as_ref() else {
            return;
        };
        let Origin::User(r) = lo.as_ref() else {
            return;
        };
        let Some(t) = self.user_data_remap.iter().find_map(|m| match m.source {
            UserDataSource::RootSlot { table_offset_dwords, .. } if m.dst_sgpr == *r => {
                Some(table_offset_dwords)
            }
            _ => None,
        }) else {
            return;
        };
        let Some(at) = TitleMemory::pair_address(base, sgprs, &mut |a, n| mem.dwords(a, n)) else {
            return;
        };
        let with = at.wrapping_add(*offset as i64 as u64);
        let without = with.wrapping_sub(u64::from(t) * 4);
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
            crate::crash::log_line(&format!(
                "store trace {:016x} s{r}+{offset}: range offset {t} dwords; with it 0x{with:x} = {:08x?}; without 0x{without:x} = {:08x?}",
                self.spirv_hash,
                mem.dwords(with, 4),
                mem.dwords(without, 4)
            ));
        }
    }

    fn check_store_vsharp(
        &self,
        origin: &strata_shader::resource::Origin,
        w: [u32; 4],
        sgprs: &[u32; 32],
    ) -> bool {
        let base = u64::from(w[0]) | (u64::from(w[1] & 0xffff) << 32);
        let stride = u64::from((w[1] >> 16) & 0x3fff);
        let len = u64::from(w[2]).saturating_mul(stride.max(1));
        // `STRATA_STORE_TRACE=<spirv hash,..>`: every store V# of these
        // pipelines with where it came from (first 16 per run).
        static TRACE: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
        let trace = TRACE.get_or_init(|| {
            crate::envx::var("STRATA_STORE_TRACE")
                .map(|v| v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect())
                .unwrap_or_default()
        });
        if trace.contains(&self.spirv_hash) {
            static TRACED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if TRACED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                crate::crash::log_line(&format!(
                    "store trace {:016x}: words {w:08x?} = {base:#x}+{len:#x}, from {origin:?}; user SGPRs {:08x?}; high words {:x?}; remap {:?}",
                    self.spirv_hash,
                    &sgprs[..],
                    SGPR_HI.with(|c| c.get()),
                    self.user_data_remap
                ));
            }
        }
        if base == 0 || len == 0 {
            return true;
        }
        let odd = len > (4u64 << 30) || base < 0x1_0000 || base >= 0x7f00_0000_0000;
        if !odd {
            return true;
        }
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static ALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let all = ALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 || all.is_power_of_two() {
            crate::crash::log_line(&format!(
                "odd store V# (#{all}): words {w:08x?} = {base:#x}+{len:#x} (stride {stride}), from {origin:?}, pipeline spirv {:016x}; user SGPRs {:08x?}; per-SGPR high words {:x?}; remap {:?}",
                self.spirv_hash,
                &sgprs[..],
                SGPR_HI.with(|c| c.get()),
                self.user_data_remap
            ));
        }
        false
    }

    fn note_stores(&self, sgprs: &[u32; 32], mem: &TitleMemory<'_>) {
        if !self.may_store_raw_memory() {
            return;
        }
        const MAX_TEXTURE_ALIAS_BUFFER: u64 = 64 * 1024 * 1024;
        if let Some(uses) = self.stored_buffers.as_ref() {
            if uses.len() <= 8 {
                let mut stack = [(0u64, 0u64); 8];
                let mut n = 0usize;
                let mut ok = true;
                for u in uses {
                    let Some(w) =
                        TitleMemory::descriptor_fixed::<4>(&u.resource, sgprs, &mut |a, dst| {
                            mem.dwords_into(a, dst)
                        })
                    else {
                        ok = false;
                        break;
                    };
                    self.trace_table_alternative(&u.resource, sgprs, mem);
                    if !self.check_store_vsharp(&u.resource, w, sgprs) {
                        continue;
                    }
                    let Some(r) = buffer_range(w) else {
                        ok = false;
                        break;
                    };
                    stack[n] = r;
                    n += 1;
                }
                if ok {
                    for &(base, len) in &stack[..n] {
                        draw_stats::note_store(self.spirv_hash, base, len);
                        batch_raw_writes::note_range(base, len);
                        strata_gpu::watch::note("shader store", base, len);
                        if len >= MAX_TEXTURE_ALIAS_BUFFER {
                            continue;
                        }
                        strata_gpu::dirty_log::note(base, len);
                    }
                    return;
                }
            } else if let Some(ranges) = uses
                .iter()
                .map(|u| {
                    let w =
                        TitleMemory::descriptor_fixed::<4>(&u.resource, sgprs, &mut |a, dst| {
                            mem.dwords_into(a, dst)
                        })?;
                    Some(
                        self.check_store_vsharp(&u.resource, w, sgprs)
                            .then(|| buffer_range(w))
                            .flatten(),
                    )
                })
                .collect::<Option<Vec<_>>>()
            {
                for (base, len) in ranges.into_iter().flatten() {
                    draw_stats::note_store(self.spirv_hash, base, len);
                    batch_raw_writes::note_range(base, len);
                    strata_gpu::watch::note("shader store", base, len);
                    if len >= MAX_TEXTURE_ALIAS_BUFFER {
                        continue;
                    }
                    strata_gpu::dirty_log::note(base, len);
                }
                return;
            }
        }
        batch_raw_writes::note_untracked();
        strata_gpu::dirty_log::gpu_raw_store();
        // For `STRATA_WATCH`: a store to an address the shader builds is
        // most often a base the dispatch passes in its user SGPRs plus an
        // offset. Each 64-bit SGPR pair that points into title memory is
        // recorded as the start of a window such a store may reach, so a
        // crash report can name a raw-storing dispatch near its pointers.
        if strata_gpu::watch::active() {
            for i in 0..31 {
                let v = u64::from(sgprs[i]) | (u64::from(sgprs[i + 1]) << 32);
                if (0x1_0000_0000..0x7f00_0000_0000).contains(&v) && v & 3 == 0 {
                    strata_gpu::watch::note("shader raw-store base", v, RAW_STORE_WINDOW);
                }
            }
        }
    }
}

/// How far past a user-SGPR base a raw store is taken to reach (watch only).
const RAW_STORE_WINDOW: u64 = 4 * 1024 * 1024;

/// The V#s through which `decoded` stores into title memory (buffer stores
/// and atomics), when all of its stores go through V#s a dispatch can read
/// (from user SGPRs or a table at a known place). `None` when it stores to
/// an address it builds (global stores and atomics) or through a V# from
/// elsewhere. Scratch stores (the spill frame) and DS stores (LDS) do not
/// reach title memory.
fn stored_buffers(
    decoded: &[strata_shader::rdna2::DecodedInst],
    uses: &[DescriptorUse],
) -> Option<Vec<DescriptorUse>> {
    use strata_shader::rdna2::Inst;
    let mut out: Vec<DescriptorUse> = Vec::new();
    for di in decoded {
        match &di.inst {
            Inst::GlobalStore { .. } | Inst::GlobalStoreSub { .. } | Inst::GlobalAtomic { .. } => {
                return None;
            }
            Inst::BufferStore { .. } | Inst::BufferAtomic { .. } => {
                let u = uses
                    .iter()
                    .find(|u| u.pc == di.pc && u.kind == ResourceKind::Buffer)?;
                let readable = u.contiguous
                    && !u.looked_up()
                    && matches!(
                        u.resource,
                        Origin::User(_) | Origin::Load { .. } | Origin::LoadDyn { .. }
                    );
                if !readable {
                    return None;
                }
                if !out.iter().any(|o| o.resource == u.resource) {
                    out.push(u.clone());
                }
            }
            _ => {}
        }
    }
    Some(out)
}

/// The bytes a V# reaches: its 48-bit base and `num_records` records of
/// `stride` bytes (bytes when the stride is 0). A record count in bytes
/// with a stride set is taken as records: more than it reaches, never
/// less. `None` for a null V#.
fn buffer_range(w: [u32; 4]) -> Option<(u64, u64)> {
    let base = u64::from(w[0]) | (u64::from(w[1] & 0xffff) << 32);
    let stride = u64::from((w[1] >> 16) & 0x3fff);
    let len = u64::from(w[2]).saturating_mul(stride.max(1));
    (base != 0 && len != 0).then_some((base, len))
}

/// Whether `words` (SPIR-V) stores or runs atomics through a
/// PhysicalStorageBuffer pointer, or converts an integer to a pointer (whose
/// use it does not follow).
fn spirv_may_store_raw_memory(words: &[u32]) -> bool {
    const OP_TYPE_POINTER: u16 = 32;
    const OP_STORE: u16 = 62;
    const OP_COPY_MEMORY: u16 = 63;
    const OP_ATOMIC_STORE: u16 = 228;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    // Atomics that write: exchange..xor, and the float add/min/max extensions.
    let atomic_rmw = |op: u16| (229..=242).contains(&op) || matches!(op, 5614 | 5615 | 6035);
    let Some(body) = words.get(5..) else {
        return true;
    };
    let mut physical_types = std::collections::HashSet::new();
    let mut physical_ptrs = std::collections::HashSet::new();
    let mut rest = body;
    while let Some(&header) = rest.first() {
        let count = (header >> 16) as usize;
        let Some(op) = rest.get(..count).filter(|_| count > 0) else {
            return true;
        };
        let operands = &op[1..];
        match (header as u16, operands) {
            (OP_TYPE_POINTER, [id, PHYSICAL_STORAGE_BUFFER, _]) => {
                physical_types.insert(*id);
            }
            (OP_CONVERT_U_TO_PTR, [ty, id, ..]) if physical_types.contains(ty) => {
                physical_ptrs.insert(*id);
            }
            (_, [ty, id, ..]) if physical_types.contains(ty) => {
                physical_ptrs.insert(*id);
            }
            _ => {}
        }
        rest = &rest[count..];
    }
    if physical_ptrs.is_empty() {
        return false;
    }
    let mut rest = body;
    while let Some(&header) = rest.first() {
        let count = (header >> 16) as usize;
        let Some(op) = rest.get(..count).filter(|_| count > 0) else {
            return true;
        };
        let operands = &op[1..];
        let target = match header as u16 {
            OP_STORE | OP_COPY_MEMORY | OP_ATOMIC_STORE => operands.first(),
            o if atomic_rmw(o) => operands.get(2),
            _ => None,
        };
        if target.is_some_and(|p| physical_ptrs.contains(p)) {
            return true;
        }
        rest = &rest[count..];
    }
    false
}

/// Translated raw memory accesses obtain PhysicalStorageBuffer pointers. The
/// emitter can declare those pointer types even in an image-only shader, so
/// test for pointer creation instead of the declaration or capability alone.
fn spirv_may_access_raw_memory(words: &[u32]) -> bool {
    const OP_TYPE_POINTER: u16 = 32;
    const OP_FUNCTION_PARAMETER: u16 = 55;
    const OP_LOAD: u16 = 61;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const OP_BITCAST: u16 = 124;
    const PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    let Some(mut instructions) = words.get(5..) else {
        return true;
    };
    let mut physical_types = Vec::new();
    while let Some(&header) = instructions.first() {
        let count = (header >> 16) as usize;
        let Some((&_, operands)) = instructions.get(..count).and_then(|op| op.split_first()) else {
            return true;
        };
        match (header as u16, operands) {
            (OP_TYPE_POINTER, [id, PHYSICAL_STORAGE_BUFFER, _]) => physical_types.push(*id),
            (OP_CONVERT_U_TO_PTR, _) => return true,
            (OP_FUNCTION_PARAMETER | OP_LOAD | OP_BITCAST, [ty, ..])
                if physical_types.contains(ty) =>
            {
                return true;
            }
            _ => {}
        }
        instructions = &instructions[count..];
    }
    false
}

/// Ensures `[host, host + len)` is readable, materializing any covering
/// demand-commit reservation chunks on first GPU read/write.
pub(crate) fn ensure_readable(host: u64, len: usize) -> bool {
    if readable(host, len) {
        return true;
    }
    if len > 0
        && crate::xmem_reserve::is_reserved_range(host, len as u64)
        && crate::thunks::ensure_xmem_reserved_committed(host, len as u64)
    {
        invalidate_mapped_ranges();
        return readable(host, len);
    }
    false
}

/// Reads and writes title memory by console address or GPU address (BDA):
/// through the UMA when an allocation covers it (a mirror's host copy),
/// else directly when readable.
struct TitleMemory<'a> {
    uma: Option<&'a Mutex<UmaManager>>,
    runner: Option<&'a ComputeRunner>,
}

impl TitleMemory<'_> {
    fn host(&self, addr: u64) -> u64 {
        self.uma
            .and_then(|u| u.lock().unwrap().host_ptr_any(addr))
            .map_or(addr, |p| p as u64)
    }

    /// Resolves `[addr, addr + len)` into contiguous host VA runs when any
    /// 64 KiB page is a secondary virtual alias in `uma.address_space`, so
    /// reads from Window B see writes into primary Window A (`views[0]`).
    /// Returns `None` if no page is aliased to another primary view.
    fn resolve_read_runs(&self, addr: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        if len == 0 {
            return None;
        }
        let u = self.uma?;
        let uma = u.lock().unwrap();
        const PAGE: u64 = strata_gpu::memory::AddressSpace::PAGE_SIZE;
        let console_va = uma.console_va_of(addr).unwrap_or(addr);
        if len >= 1_000_000 {
            static ALIAS_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static ALIAS_LOGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if *ALIAS_ENABLED
                .get_or_init(|| std::env::var("STRATA_TRACE_TEX").is_ok_and(|v| v == "1"))
                && ALIAS_LOGS
                    .try_update(
                        std::sync::atomic::Ordering::Relaxed,
                        std::sync::atomic::Ordering::Relaxed,
                        |n| (n < 12).then_some(n + 1),
                    )
                    .is_ok()
            {
                let first_page = console_va & !(PAGE - 1);
                let first_pfn = uma.address_space.physical_page_at(first_page);
                let first_views = first_pfn
                    .map(|pfn| uma.address_space.views_of_physical_page(pfn))
                    .unwrap_or(&[]);
                eprintln!(
                    "[TRACE_ALIAS] read va={console_va:#x} len={len} pfn={first_pfn:?} views={first_views:x?}"
                );
            }
        }
        if !uma.address_space.has_secondary_view(console_va, len as u64) {
            return None;
        }
        let end = console_va.saturating_add(len as u64);
        let mut runs: Vec<(u64, usize)> = Vec::new();
        let mut aliased = false;
        let mut cur = console_va;
        while cur < end {
            let page = cur & !(PAGE - 1);
            let off = cur - page;
            let page_end = page.saturating_add(PAGE);
            let chunk = (end.min(page_end) - cur) as usize;
            let src_cva = if let Some(pfn) = uma.address_space.physical_page_at(page)
                && let Some(&primary) = uma.address_space.views_of_physical_page(pfn).first()
                && primary != page
            {
                aliased = true;
                primary + off
            } else {
                cur
            };
            let src_host = uma.host_ptr_any(src_cva).map_or(src_cva, |p| p as u64);
            if let Some(last) = runs.last_mut()
                && last.0.saturating_add(last.1 as u64) == src_host
            {
                last.1 += chunk;
            } else {
                runs.push((src_host, chunk));
            }
            cur += chunk as u64;
        }
        drop(uma);
        aliased.then_some(runs)
    }

    /// Resolves `addr..addr+len` under a single `uma` lock: returns `Ok(host)`
    /// for the common unaliased path, or `Err(runs)` when any 64 KiB page is a
    /// secondary virtual alias.
    fn resolve_host_or_runs(&self, addr: u64, len: usize) -> Result<u64, Vec<(u64, usize)>> {
        if len == 0 {
            return Ok(addr);
        }
        let Some(u) = self.uma else {
            return Ok(addr);
        };
        let uma = u.lock().unwrap();
        let (host, console_va) = match uma.locate_host_and_cva(addr) {
            Some((h, cva)) => (h.map_or(addr, |p| p as u64), cva),
            None => (addr, addr),
        };
        if !uma.address_space.has_secondary_view(console_va, len as u64) {
            return Ok(host);
        }
        drop(uma);
        match self.resolve_read_runs(addr, len) {
            Some(runs) => Err(runs),
            None => Ok(host),
        }
    }

    fn read(&self, addr: u64, len: usize) -> Option<Vec<u8>> {
        match self.resolve_host_or_runs(addr, len) {
            Ok(host) => {
                if !ensure_readable(host, len) {
                    return None;
                }
                // SAFETY: checked readable.
                Some(unsafe { std::slice::from_raw_parts(host as *const u8, len) }.to_vec())
            }
            Err(runs) => {
                let mut out = Vec::with_capacity(len);
                for (host, chunk) in runs {
                    if !ensure_readable(host, chunk) {
                        return None;
                    }
                    // SAFETY: checked readable above for `[host, host + chunk)`.
                    out.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(host as *const u8, chunk)
                    });
                }
                Some(out)
            }
        }
    }

    fn write(&self, addr: u64, bytes: &[u8]) -> bool {
        let host = self.host(addr);
        if !ensure_readable(host, bytes.len()) {
            return false;
        }
        let uma = self.uma.map(|uma| uma.lock().unwrap());
        let host = uma
            .as_ref()
            .and_then(|uma| uma.host_ptr_any(addr))
            .map_or(addr, |p| p as u64);
        // SAFETY: title memory the title itself writes; committed (checked).
        let dst = unsafe { std::slice::from_raw_parts_mut(host as *mut u8, bytes.len()) };
        let _ = strata_gpu::readback::land_changed_dwords(bytes, dst);
        // Caches of title memory (textures) must see host-side writes.
        let base = uma
            .as_ref()
            .and_then(|uma| uma.console_va_of(addr))
            .unwrap_or(addr);
        let len = bytes.len() as u64;
        strata_gpu::dirty_log::note(base, len);
        if let (Some(uma), Some(runner)) = (&uma, self.runner)
            && let Err(error) = uma.publish_host_range(runner, base, len)
        {
            crate::crash::log_line(&format!("title memory mirror update: {error}"));
            return false;
        }
        true
    }

    /// Image retile preserves the bytes it does not cover, including any
    /// padding modified by an earlier raw buffer command.
    fn read_for_write_back(&self, addr: u64, len: usize) -> Option<Vec<u8>> {
        if let Some(runner) = self.runner {
            self.sync_for_read_checked(runner, addr, len as u64).ok()?;
        }
        self.read(addr, len)
    }

    /// Brings `len` bytes at `addr` that shaders may have written in a
    /// VRAM mirror back to the memory the host reads.
    fn sync_for_read(&self, runner: &ComputeRunner, addr: u64, len: u64) {
        if let Err(error) = self.sync_for_read_inner(runner, addr, len, false) {
            crate::crash::log_line(&format!("title memory readback: {error}"));
        }
    }

    fn sync_for_read_checked(
        &self,
        runner: &ComputeRunner,
        addr: u64,
        len: u64,
    ) -> Result<(), strata_gpu::context::GpuError> {
        self.sync_for_read_inner(runner, addr, len, true)
    }

    fn sync_for_read_inner(
        &self,
        runner: &ComputeRunner,
        addr: u64,
        len: u64,
        include_untracked: bool,
    ) -> Result<(), strata_gpu::context::GpuError> {
        // Batched or in-flight async GPU work may write these bytes: flush and
        // wait only if raw memory writes could overlap `(addr, len)`.
        let overlaps = if include_untracked {
            batch_raw_writes::may_overlap(addr, len)
        } else {
            batch_raw_writes::may_overlap_tracked(addr, len)
        };
        if (runner.batch_pending() || runner.has_in_flight()) && overlaps {
            runner.flush_batch()?;
            batch_raw_writes::clear();
        }
        if let Some(u) = self.uma {
            let u = u.lock().unwrap();
            if u.has_shadows()
                && let Some(va) = u.console_va_of(addr)
            {
                u.readback(runner, va, len)?;
            }
        }
        Ok(())
    }

    fn flush_image_alias(
        &self,
        runner: &ComputeRunner,
        textures: &mut TextureCache,
        addr: u64,
        len: u64,
    ) -> Result<(), strata_gpu::texture::TextureError> {
        if textures.late_write_back_count() == 0 {
            return Ok(());
        }
        let base = self
            .uma
            .and_then(|u| u.lock().unwrap().console_va_of(addr))
            .unwrap_or(addr);
        textures.flush_write_backs_range(runner, base, len)
    }

    /// [`Self::flush_image_alias`] before GPU commands read the range
    /// ([`TextureCache::flush_write_backs_range_for_gpu`]).
    fn flush_image_alias_for_gpu(
        &self,
        runner: &ComputeRunner,
        textures: &mut TextureCache,
        addr: u64,
        len: u64,
    ) -> Result<(), strata_gpu::texture::TextureError> {
        if textures.late_write_back_count() == 0 {
            return Ok(());
        }
        let base = self
            .uma
            .and_then(|u| u.lock().unwrap().console_va_of(addr))
            .unwrap_or(addr);
        textures.flush_write_backs_range_for_gpu(runner, base, len)
    }

    /// [`TextureCache::drop_write_backs_inside`] for `addr..addr + len` (a
    /// copy's destination).
    fn drop_overwritten_write_backs(&self, textures: &mut TextureCache, addr: u64, len: u64) {
        if textures.late_write_back_count() == 0 {
            return;
        }
        let base = self
            .uma
            .and_then(|u| u.lock().unwrap().console_va_of(addr))
            .unwrap_or(addr);
        textures.drop_write_backs_inside(base, len);
    }

    fn dwords(&self, addr: u64, n: usize) -> Option<Vec<u32>> {
        let len = n.checked_mul(4)?;
        if let Ok(host) = self.resolve_host_or_runs(addr, len) {
            if !ensure_readable(host, len) {
                return None;
            }
            let mut out = vec![0u32; n];
            // SAFETY: checked readable for `len` bytes; `out` has `n * 4` bytes (little-endian x64).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    host as *const u8,
                    out.as_mut_ptr().cast::<u8>(),
                    len,
                );
            }
            return Some(out);
        }
        let b = self.read(addr, len)?;
        Some(
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect(),
        )
    }

    fn dwords_into(&self, addr: u64, dst: &mut [u32]) -> bool {
        let Some(len) = dst.len().checked_mul(4) else {
            return false;
        };
        if len == 0 {
            return true;
        }
        if let Ok(host) = self.resolve_host_or_runs(addr, len) {
            if !ensure_readable(host, len) {
                return false;
            }
            // SAFETY: checked readable for `len` bytes; `dst` has `dst.len() * 4` bytes (little-endian x64).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    host as *const u8,
                    dst.as_mut_ptr().cast::<u8>(),
                    len,
                );
            }
            return true;
        }
        let Some(b) = self.read(addr, len) else {
            return false;
        };
        for (slot, chunk) in dst.iter_mut().zip(b.as_chunks::<4>().0) {
            *slot = u32::from_le_bytes(*chunk);
        }
        true
    }

    fn dwords_fixed<const N: usize>(&self, addr: u64) -> Option<[u32; N]> {
        let mut out = [0u32; N];
        self.dwords_into(addr, &mut out).then_some(out)
    }

    fn word_value_into(
        o: &Origin,
        sgprs: &[u32; 32],
        read: &mut impl FnMut(u64, &mut [u32]) -> bool,
    ) -> Option<u32> {
        match o {
            Origin::User(n) => sgprs.get(*n as usize).copied(),
            Origin::Const(v) => Some(*v),
            Origin::Load { base, offset } => {
                let at =
                    Self::pair_address_into(base, sgprs, read)?.wrapping_add(*offset as i64 as u64);
                let mut d = [0u32; 1];
                read(at, &mut d).then_some(d[0])
            }
            Origin::LoadDyn { base, offset, soff } => {
                let at = Self::dyn_address_into(base, *offset, soff, sgprs, read)?;
                let mut d = [0u32; 1];
                read(at, &mut d).then_some(d[0])
            }
            Origin::Add { base, delta } => {
                Self::word_value_into(base, sgprs, read).map(|v| v.wrapping_add(*delta as u32))
            }
            Origin::Shl { base, shift } => {
                Self::word_value_into(base, sgprs, read).map(|v| v.wrapping_shl(u32::from(*shift)))
            }
            _ => None,
        }
    }

    fn pair_address_into(
        o: &Origin,
        sgprs: &[u32; 32],
        read: &mut impl FnMut(u64, &mut [u32]) -> bool,
    ) -> Option<u64> {
        match o {
            Origin::User(n) => {
                let n = *n as usize;
                (n + 1 < 32).then(|| u64::from(sgprs[n]) | (u64::from(sgprs[n + 1]) << 32))
            }
            Origin::Load { base, offset } => {
                let at =
                    Self::pair_address_into(base, sgprs, read)?.wrapping_add(*offset as i64 as u64);
                let mut d = [0u32; 2];
                read(at, &mut d).then(|| u64::from(d[0]) | (u64::from(d[1]) << 32))
            }
            Origin::LoadDyn { base, offset, soff } => {
                let at = Self::dyn_address_into(base, *offset, soff, sgprs, read)?;
                let mut d = [0u32; 2];
                read(at, &mut d).then(|| u64::from(d[0]) | (u64::from(d[1]) << 32))
            }
            Origin::Pair { lo, hi } => {
                let lo_val = Self::word_value_into(lo, sgprs, read)?;
                let hi_val = match hi.as_ref() {
                    Origin::Const(0) => {
                        let mapped_hi = match lo.as_ref() {
                            Origin::User(r) if (*r as usize) < 32 => {
                                SGPR_HI.with(|c| c.get()[*r as usize])
                            }
                            _ => 0,
                        };
                        if mapped_hi != 0 {
                            mapped_hi
                        } else {
                            (0..15)
                                .find_map(|k| {
                                    (sgprs[k] == lo_val
                                        && sgprs[k + 1] != 0
                                        && sgprs[k + 1] < 0x100)
                                        .then_some(sgprs[k + 1])
                                })
                                .unwrap_or(sgprs[31])
                        }
                    }
                    _ => Self::word_value_into(hi, sgprs, read)?,
                };
                Some(u64::from(lo_val) | (u64::from(hi_val) << 32))
            }
            Origin::Add { base, delta } => {
                Self::pair_address_into(base, sgprs, read).map(|a| a.wrapping_add(*delta as u64))
            }
            _ => None,
        }
    }

    fn dyn_address_into(
        base: &Origin,
        offset: i32,
        soff: &Origin,
        sgprs: &[u32; 32],
        read: &mut impl FnMut(u64, &mut [u32]) -> bool,
    ) -> Option<u64> {
        let b = Self::pair_address_into(base, sgprs, read)?;
        let s = Self::word_value_into(soff, sgprs, read)?;
        Some(
            b.wrapping_add(offset as i64 as u64)
                .wrapping_add(u64::from(s)),
        )
    }

    fn descriptor_fixed<const N: usize>(
        o: &Origin,
        sgprs: &[u32; 32],
        read: &mut impl FnMut(u64, &mut [u32]) -> bool,
    ) -> Option<[u32; N]> {
        match o {
            Origin::User(k) => {
                let k = *k as usize;
                (k + N <= 32).then(|| {
                    let mut out = [0u32; N];
                    out.copy_from_slice(&sgprs[k..k + N]);
                    out
                })
            }
            Origin::Load { base, offset } => {
                let at =
                    Self::pair_address_into(base, sgprs, read)?.wrapping_add(*offset as i64 as u64);
                let mut out = [0u32; N];
                read(at, &mut out).then_some(out)
            }
            Origin::LoadDyn { base, offset, soff } => {
                let at = Self::dyn_address_into(base, *offset, soff, sgprs, read)?;
                let mut out = [0u32; N];
                read(at, &mut out).then_some(out)
            }
            _ => None,
        }
    }

    fn u64_at(&self, addr: u64) -> Option<u64> {
        let d = self.dwords_fixed::<2>(addr)?;
        Some(u64::from(d[0]) | (u64::from(d[1]) << 32))
    }

    fn word_value(
        o: &Origin,
        sgprs: &[u32; 32],
        read: &mut impl FnMut(u64, usize) -> Option<Vec<u32>>,
    ) -> Option<u32> {
        match o {
            Origin::User(n) => sgprs.get(*n as usize).copied(),
            Origin::Const(v) => Some(*v),
            Origin::Load { base, offset } => {
                let at = Self::pair_address(base, sgprs, read)?.wrapping_add(*offset as i64 as u64);
                read(at, 1).and_then(|d| d.first().copied())
            }
            Origin::LoadDyn { base, offset, soff } => {
                let at = Self::dyn_address(base, *offset, soff, sgprs, read)?;
                read(at, 1).and_then(|d| d.first().copied())
            }
            Origin::Add { base, delta } => {
                Self::word_value(base, sgprs, read).map(|v| v.wrapping_add(*delta as u32))
            }
            Origin::Shl { base, shift } => {
                Self::word_value(base, sgprs, read).map(|v| v.wrapping_shl(u32::from(*shift)))
            }
            _ => None,
        }
    }

    /// The 64-bit address an SGPR pair holds, as the trace names it.
    fn pair_address(
        o: &Origin,
        sgprs: &[u32; 32],
        read: &mut impl FnMut(u64, usize) -> Option<Vec<u32>>,
    ) -> Option<u64> {
        match o {
            Origin::User(n) => {
                let n = *n as usize;
                (n + 1 < 32).then(|| u64::from(sgprs[n]) | (u64::from(sgprs[n + 1]) << 32))
            }
            Origin::Load { base, offset } => {
                let at = Self::pair_address(base, sgprs, read)?.wrapping_add(*offset as i64 as u64);
                let d = read(at, 2)?;
                Some(u64::from(d[0]) | (u64::from(d[1]) << 32))
            }
            Origin::LoadDyn { base, offset, soff } => {
                let at = Self::dyn_address(base, *offset, soff, sgprs, read)?;
                let d = read(at, 2)?;
                Some(u64::from(d[0]) | (u64::from(d[1]) << 32))
            }
            Origin::Pair { lo, hi } => {
                let lo_val = Self::word_value(lo, sgprs, read)?;
                let hi_val = match hi.as_ref() {
                    Origin::Const(0) => (0..15)
                        .find_map(|k| {
                            (sgprs[k] == lo_val && sgprs[k + 1] != 0 && sgprs[k + 1] < 0x100)
                                .then_some(sgprs[k + 1])
                        })
                        .unwrap_or(sgprs[31]),
                    _ => Self::word_value(hi, sgprs, read)?,
                };
                Some(u64::from(lo_val) | (u64::from(hi_val) << 32))
            }
            Origin::Add { base, delta } => {
                Self::pair_address(base, sgprs, read).map(|a| a.wrapping_add(*delta as u64))
            }
            _ => None,
        }
    }

    /// `base + offset + soff`: the address of an SMEM load whose SOFFSET
    /// register holds a run-time value (`s_load_dword s, s[a:b], sN`).
    fn dyn_address(
        base: &Origin,
        offset: i32,
        soff: &Origin,
        sgprs: &[u32; 32],
        read: &mut impl FnMut(u64, usize) -> Option<Vec<u32>>,
    ) -> Option<u64> {
        let b = Self::pair_address(base, sgprs, read)?;
        let s = Self::word_value(soff, sgprs, read)?;
        Some(
            b.wrapping_add(offset as i64 as u64)
                .wrapping_add(u64::from(s)),
        )
    }

    /// The `n` dwords of a descriptor whose first dword the trace names.
    fn descriptor(
        o: &Origin,
        n: usize,
        sgprs: &[u32; 32],
        mut read: impl FnMut(u64, usize) -> Option<Vec<u32>>,
    ) -> Option<Vec<u32>> {
        match o {
            Origin::User(k) => {
                let k = *k as usize;
                (k + n <= 32).then(|| sgprs[k..k + n].to_vec())
            }
            Origin::Load { base, offset } => {
                let at =
                    Self::pair_address(base, sgprs, &mut read)?.wrapping_add(*offset as i64 as u64);
                read(at, n)
            }
            Origin::LoadDyn { base, offset, soff } => {
                let at = Self::dyn_address(base, *offset, soff, sgprs, &mut read)?;
                read(at, n)
            }
            _ => None,
        }
    }
}

/// Builds the image bindings of a dispatch. Returns them and the T#s of
/// the storage images to write back afterwards; `Err` names what could not
/// be bound (the dispatch is then skipped rather than run with wrong data).
/// `STRATA_BIND_TRACE=1`: whether the images of the pipeline whose
/// compute or pixel SPIR-V hashes to `spirv_hash` are described now (each
/// pipeline's first bind; at most 600 pipelines, every use of its first
/// bind: the caller asks once per use, so the pipeline stays open until
/// its next bind).
fn bind_trace_first(spirv_hash: u64) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::envx::var("STRATA_BIND_TRACE").is_ok_and(|v| v.trim() == "1")) {
        return false;
    }
    thread_local! {
        static OPEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
    if OPEN.with(std::cell::Cell::get) == spirv_hash {
        return true;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    if seen.len() >= 600 || !seen.insert(spirv_hash) {
        OPEN.with(|o| o.set(0));
        return false;
    }
    OPEN.with(|o| o.set(spirv_hash));
    true
}

/// Whether `STRATA_ATLAS_DUMP` is set (read once).
fn atlas_dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_ATLAS_DUMP").is_ok_and(|v| !v.trim().is_empty()))
}

/// `STRATA_ATLAS_DUMP=<dir>`: what the text shaders (`FText*` programs)
/// sample, written as greyscale PGMs twice: the title memory under the
/// T# (`atlas_<addr>_<n>_mem.pgm`) and Strata's cached GPU image of it
/// (`.._gpu.pgm`), with a line comparing them. Linear one-byte T#s only
/// (the glyph atlas); at most one dump per 20 s, eight in all.
fn atlas_dump(
    entry: &PipelineEntry,
    t: [u32; 8],
    textures: &TextureCache,
    runner: &ComputeRunner,
    mem: &TitleMemory<'_>,
) {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| {
        crate::envx::var("STRATA_ATLAS_DUMP")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| std::path::PathBuf::from(v.trim()))
    }) else {
        return;
    };
    static STATE: Mutex<(u32, Option<std::time::Instant>)> = Mutex::new((0, None));
    {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if st.0 >= 8 || st.1.is_some_and(|at| at.elapsed().as_secs() < 20) {
            return;
        }
    }
    if !crate::cull_first::name_of_spirv(entry.spirv_hash).is_some_and(|n| n.starts_with("FText")) {
        return;
    }
    let d = strata_shader::descriptor::ImageDescriptor::decode(t);
    // Format 1 is 8_UNORM; sw_mode 0 is linear.
    if d.format != 1 || d.sw_mode != 0 || d.width == 0 || d.height == 0 || d.width > 8192 {
        return;
    }
    let n = {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.0 += 1;
        st.1 = Some(std::time::Instant::now());
        st.0
    };
    let (w, h) = (d.width as usize, d.height as usize);
    // A linear surface's rows are 256-byte aligned.
    let pitch = w.next_multiple_of(256);
    let addr = d.base_address;
    let _ = runner.flush_batch();
    mem.sync_for_read(runner, addr, (pitch * h) as u64);
    let from_mem: Option<Vec<u8>> = mem.read(addr, pitch * h).map(|b| {
        b.chunks_exact(pitch)
            .flat_map(|row| row[..w].to_vec())
            .collect()
    });
    let from_gpu: Option<Vec<u8>> = textures
        .images_by_base(addr)
        .into_iter()
        .find(|img| {
            img.width as usize == w
                && img.height as usize == h
                && img.format == ash::vk::Format::R8_UNORM
        })
        .and_then(|img| runner.read_image(img, w * h).ok());
    let _ = std::fs::create_dir_all(dir);
    let write = |tag: &str, px: &[u8]| {
        let mut f = format!("P5\n{w} {h}\n255\n").into_bytes();
        f.extend_from_slice(px);
        let _ = std::fs::write(dir.join(format!("atlas_{addr:x}_{n}_{tag}.pgm")), f);
    };
    let stats = |px: &[u8]| {
        let nz = px.iter().filter(|&&b| b != 0).count();
        let full = px.iter().filter(|&&b| b == 0xff).count();
        format!("nz {nz} ff {full}")
    };
    if let Some(m) = &from_mem {
        write("mem", m);
    }
    if let Some(g) = &from_gpu {
        write("gpu", g);
    }
    let diff = match (&from_mem, &from_gpu) {
        (Some(m), Some(g)) if m.len() == g.len() => {
            let rows: Vec<usize> = (0..h)
                .filter(|&y| m[y * w..(y + 1) * w] != g[y * w..(y + 1) * w])
                .collect();
            format!(
                "{} bytes differ in {} rows (first {:?}, last {:?})",
                m.iter().zip(g).filter(|(a, b)| a != b).count(),
                rows.len(),
                rows.first(),
                rows.last()
            )
        }
        _ => "not compared".into(),
    };
    crate::crash::log_line(&format!(
        "atlas dump #{n} {}x{} at {addr:#x} pitch {pitch}: mem {} gpu {}; {diff}",
        w,
        h,
        from_mem.as_deref().map_or("unreadable".into(), stats),
        from_gpu.as_deref().map_or("no cached image".into(), stats),
    ));
}

fn bind_images(
    entry: &PipelineEntry,
    sgprs: &[u32; 32],
    textures: &mut TextureCache,
    runner: &ComputeRunner,
    mem: &TitleMemory<'_>,
) -> Result<(ImageBindings, Vec<[u32; 8]>), String> {
    bind_images_staged(entry, sgprs, None, textures, runner, mem)
}

/// [`bind_images`] where the first `ms.0` images are a mesh program's,
/// read through its own user SGPRs `ms.1` (each hardware stage has its own,
/// placed by its own root layout: XSEmu `binding.rs`, "a root CBV per
/// stage"); the rest through `sgprs`.
fn bind_images_staged(
    entry: &PipelineEntry,
    sgprs: &[u32; 32],
    ms: Option<(usize, &StageSgprs)>,
    textures: &mut TextureCache,
    runner: &ComputeRunner,
    mem: &TitleMemory<'_>,
) -> Result<(ImageBindings, Vec<[u32; 8]>), String> {
    let stage_sgprs = sgprs;
    // The pixel shader's high words, as the last `remap_sgprs` left them.
    let ps_hi = SGPR_HI.with(|c| c.get());
    struct RestoreHi([u32; 32]);
    impl Drop for RestoreHi {
        fn drop(&mut self) {
            SGPR_HI.with(|c| c.set(self.0));
        }
    }
    let _restore = RestoreHi(ps_hi);
    let _gpu_label = strata_gpu::gpu_times::label_named("bind images");
    crate::replay_profile::note_thread();
    let mut b = ImageBindings::default();
    let mut writes = Vec::new();
    let read = |a: u64, n: usize| mem.read(a, n);
    // Descriptor heaps in real console titles are CPU-written; flushing the
    // Vulkan batch on every descriptor read defeated batching (~6,800 sync
    // submissions / 14 s per 3 frames in run 269). Keep the flush under tests
    // for synthetic GPU-written-descriptor fixtures.
    let sync_tables = cfg!(test) && runner.batch_pending();
    // Images whose T# the shader looks up by its words as it runs: their
    // slots keep the default image (a miss), and the table's entries are
    // bound past `DYN_BASE` once all uses are done.
    let mut looked_up: Vec<(&strata_shader::resource::DescriptorUse, &[u32; 32])> = Vec::new();
    let track_reads = present_target::wants_reads();
    if track_reads {
        present_target::READS.with(|r| r.borrow_mut().clear());
    }
    for (img_i, (u, binding)) in entry.images.iter().enumerate() {
        let extra = ms.and_then(|(_, geo)| {
            entry
                .extra_stages
                .iter()
                .zip(&geo.extra)
                .find(|(x, _)| x.images.contains(&img_i))
                .map(|(_, s)| s)
        });
        let sgprs = match (ms, extra) {
            (_, Some((sgprs, hi))) => {
                SGPR_HI.with(|c| c.set(*hi));
                sgprs
            }
            (Some((n, geo)), None) if img_i < n => {
                SGPR_HI.with(|c| c.set(geo.hi));
                &geo.sgprs
            }
            _ => {
                SGPR_HI.with(|c| c.set(ps_hi));
                stage_sgprs
            }
        };
        if bind_trace_first(entry.spirv_hash) {
            let t: Option<[u32; 8]> = TitleMemory::descriptor_fixed::<8>(
                &u.resource,
                sgprs,
                &mut |a: u64, d: &mut [u32]| mem.dwords_into(a, d),
            );
            let tdesc = t.map(|t| {
                let d = strata_shader::descriptor::ImageDescriptor::decode(t);
                format!(
                    "fmt {} {}x{} depth {} kind {:?} sw {} levels {}..{} array {} at {:#x} sel {:?}",
                    d.format, d.width, d.height, d.depth, d.kind, d.sw_mode, d.base_level,
                    d.last_level, d.base_array, d.base_address, d.select
                )
            });
            crate::crash::log_line(&format!(
                "bind trace {}: pc {} {:?} {:?} from {} table {} looked-up {} -> {}",
                crate::cull_first::name_of_spirv(entry.spirv_hash)
                    .unwrap_or_else(|| format!("{:016x}", entry.spirv_hash)),
                u.pc,
                u.kind,
                u.dim,
                u.resource,
                u.from_table(),
                u.looked_up(),
                tdesc.unwrap_or_else(|| "(not at a fixed place)".into())
            ));
        }
        if atlas_dump_on()
            && !u.from_table()
            && let Some(t) = TitleMemory::descriptor_fixed::<8>(
                &u.resource,
                sgprs,
                &mut |a: u64, d: &mut [u32]| mem.dwords_into(a, d),
            )
        {
            atlas_dump(entry, t, textures, runner, mem);
        }
        if u.looked_up() {
            looked_up.push((u, sgprs));
            continue;
        }
        if u.table_looks_up() {
            looked_up.push((u, sgprs));
        }
        if !u.contiguous {
            return Err(format!(
                "pc {}: descriptor dwords from {}{}",
                u.pc,
                u.resource,
                u.why.as_deref().unwrap_or("")
            ));
        }
        let mut read_table = |addr: u64, dst: &mut [u32]| -> bool {
            let t0 = std::time::Instant::now();
            let len = dst.len() as u64 * 4;
            if sync_tables && mem.sync_for_read_checked(runner, addr, len).is_err() {
                list_timing::add_bind_desc(t0.elapsed().as_micros() as u64);
                return false;
            }
            // A table a copy or a tracked store earlier in the batch writes
            // (the title builds some on the GPU: run G46's lighting pass read
            // its output UAV and 60-odd textures from [s5+0x48] and
            // [s5+0x2f0] as zeros, and the scene plane stayed black). Only
            // tracked ranges flush, so the CPU-written heaps of run 269 do
            // not.
            if !cfg!(test)
                && (runner.batch_pending() || runner.has_in_flight())
                && batch_raw_writes::may_overlap_tracked(addr, len)
            {
                TABLE_FLUSHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if runner.flush_batch().is_err() {
                    list_timing::add_bind_desc(t0.elapsed().as_micros() as u64);
                    return false;
                }
                batch_raw_writes::clear();
            }
            if cfg!(test) && mem.flush_image_alias(runner, textures, addr, len).is_err() {
                list_timing::add_bind_desc(t0.elapsed().as_micros() as u64);
                return false;
            }
            let ok = mem.dwords_into(addr, dst);
            list_timing::add_bind_desc(t0.elapsed().as_micros() as u64);
            ok
        };
        if let (Origin::Table { base, offset }, true) = (&u.resource, u.from_table()) {
            // The shader picks one of the table's first TABLE_SLOTS
            // descriptors at run time (by comparing it with what it
            // loaded): bind each into its slot. Ones that cannot be bound,
            // and the slot after them, read the default (zero) image.
            let table = TitleMemory::pair_address_into(base, sgprs, &mut read_table)
                .ok_or_else(|| format!("pc {}: cannot read table at {}", u.pc, u.resource))?
                .wrapping_add(*offset as i64 as u64);
            let sampler_words: Option<[u32; 4]> = match (&u.sampler, u.kind) {
                (Some(o), ResourceKind::SampledImage) => u.sampler_words.or_else(|| match o {
                    Origin::Table { base, offset } => {
                        let a = TitleMemory::pair_address_into(base, sgprs, &mut read_table)?;
                        let mut sw = [0u32; 4];
                        read_table(a.wrapping_add(*offset as i64 as u64), &mut sw).then_some(sw)
                    }
                    _ => TitleMemory::descriptor_fixed::<4>(o, sgprs, &mut read_table),
                }),
                _ => None,
            };
            // Past the table's end the dwords are not T#s: an image T#'s
            // TYPE (word 3, bits 28-31) is 8 or more.
            let mut bulk = [0u32; strata_shader::resource::TABLE_SLOTS as usize * 8];
            let entries: Vec<(u32, [u32; 8])> = if read_table(table, &mut bulk) {
                bulk.chunks_exact(8)
                    .enumerate()
                    .filter_map(|(k, chunk)| {
                        let t: [u32; 8] = chunk.try_into().ok()?;
                        (t[3] >> 28 >= 8 && ((t[1] >> 20) & 0x1ff) != 0).then_some((k as u32, t))
                    })
                    .collect()
            } else {
                (0..strata_shader::resource::TABLE_SLOTS)
                    .filter_map(|k| {
                        let mut t = [0u32; 8];
                        read_table(table.wrapping_add(32 * u64::from(k)), &mut t)
                            .then_some(t)
                            .filter(|t| t[3] >> 28 >= 8 && ((t[1] >> 20) & 0x1ff) != 0)
                            .map(|t| (k, t))
                    })
                    .collect()
            };
            let sampler =
                sampler_words.and_then(|sw| textures.sampler_for(runner, sw, u.compare).ok());
            let first = match *binding {
                ImageBinding::Sampled(s) | ImageBinding::Fetched(s) | ImageBinding::Storage(s) => s,
            };
            for (k, t) in entries {
                let slot = first + k;
                match *binding {
                    ImageBinding::Sampled(_) | ImageBinding::Fetched(_) => {
                        let t_tx = std::time::Instant::now();
                        let made = textures.texture_dim(runner, t, false, u.dim, &read);
                        list_timing::add_bind_tex(t_tx.elapsed().as_micros() as u64);
                        if track_reads {
                            let d = strata_shader::descriptor::ImageDescriptor::decode(t);
                            present_target::READS.with(|r| {
                                r.borrow_mut().push((
                                    d.base_address,
                                    d.format,
                                    d.width,
                                    d.height,
                                    made.is_ok(),
                                ))
                            });
                        }
                        if let Ok(view) = made {
                            b.set_texture_dim(slot, view, sampler, u.dim);
                        }
                    }
                    ImageBinding::Storage(_) => {
                        if let Ok(view) =
                            textures.texture_dim(runner, t, true, u.dim.for_storage(), &read)
                        {
                            b.set_storage_dim(slot, view, u.dim);
                            writes.push(t);
                        }
                    }
                }
            }
            continue;
        }
        let Some(t) = TitleMemory::descriptor_fixed::<8>(&u.resource, sgprs, &mut read_table)
        else {
            static LOGGED_T_FAIL: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            if LOGGED_T_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                let addr = match &u.resource {
                    Origin::Load { base, offset } => {
                        let inner = match base.as_ref() {
                            Origin::Load { base: b2, offset: o2 } => {
                                TitleMemory::pair_address_into(b2, sgprs, &mut read_table).map(|a| {
                                    let mut head = [0u32; 8];
                                    let mut near = [0u32; 12];
                                    let h = read_table(a, &mut head);
                                    let n = read_table(
                                        a.wrapping_add(*o2 as i64 as u64).wrapping_sub(16),
                                        &mut near,
                                    );
                                    let _ = runner.flush_batch();
                                    let mut after = [0u32; 4];
                                    let af = mem.dwords_into(a.wrapping_add(*o2 as i64 as u64), &mut after);
                                    format!(
                                        "table at 0x{:x} (after GPU wait {af} {after:08x?}; cb 0x{a:x} head {h} {head:08x?}, near {n} {near:08x?})",
                                        a.wrapping_add(*o2 as i64 as u64)
                                    )
                                })
                            }
                            _ => None,
                        };
                        TitleMemory::pair_address_into(base, sgprs, &mut read_table)
                            .map(|a| {
                                format!("0x{:x} ({inner:?})", a.wrapping_add(*offset as i64 as u64))
                            })
                            .or(inner.map(|i| format!("base unreadable, {i}")))
                    }
                    _ => None,
                };
                crate::crash::log_line(&format!(
                    "T# read fail: pc={} kind={:?} binding={:?} resource={} addr={:?} remap_len={} sgprs[0..16]={:08x?} s31={:08x} hi_map={:x?}",
                    u.pc,
                    u.kind,
                    binding,
                    u.resource,
                    addr,
                    entry.user_data_remap.len(),
                    &sgprs[..16],
                    sgprs[31],
                    SGPR_HI.with(|c| c.get())
                ));
            }
            // As a null view (vodka / MiniXS `larp-gpu` `descriptor/host.rs`
            // `null_for`: a slot whose view cannot be made reads zeros and
            // drops writes): the slot keeps the default image and the draw
            // runs, where leaving it out took whole passes off the screen.
            null_view_note(&format!("pc {}: cannot read T# at {}", u.pc, u.resource));
            continue;
        };
        match *binding {
            // A null SRV (format 0) or non-image descriptor (e.g. a V# buffer
            // descriptor with TYPE < 8) reads zeros on the console; the slot
            // already holds the default zero image.
            ImageBinding::Sampled(_) | ImageBinding::Fetched(_)
                if ((t[1] >> 20) & 0x1ff) == 0
                    || ((t[1] >> 20) & 0x1ff) >= 256
                    || (t[3] >> 28) < 8
                    || (t[1] & 0xff) >= 0x80 => {}
            ImageBinding::Sampled(slot) | ImageBinding::Fetched(slot) => {
                let sampler = match (&u.sampler, u.kind) {
                    (Some(o), ResourceKind::SampledImage) => {
                        let mut sw: [u32; 4] = if let Some(words) = u.sampler_words {
                            words
                        } else if let Origin::Table { base, offset } = o {
                            // Picked from a sampler table at run time: the
                            // table's first sampler stands in for it.
                            TitleMemory::pair_address_into(base, sgprs, &mut read_table)
                                .and_then(|a| {
                                    let mut w = [0u32; 4];
                                    read_table(a.wrapping_add(*offset as i64 as u64), &mut w)
                                        .then_some(w)
                                })
                                .unwrap_or([0; 4])
                        } else if let Some(w) =
                            TitleMemory::descriptor_fixed::<4>(o, sgprs, &mut read_table)
                        {
                            w
                        } else {
                            // An S# that cannot be read samples with the
                            // default sampler (XSEmu reads the null sampler
                            // for one it cannot find): the draw runs, where
                            // leaving it out took whole passes off the screen.
                            null_view_note(&format!(
                                "pc {}: sampler fallback to default at {o}",
                                u.pc
                            ));
                            [0; 4]
                        };
                        let format = ((t[1] >> 20) & 0x1ff) as u16;
                        if strata_gpu::texture::reads_integer_bits(format) {
                            sw = strata_gpu::texture::point_sampler(sw);
                        }
                        let t_s = std::time::Instant::now();
                        let s = textures
                            .sampler_for(runner, sw, u.compare)
                            .map_err(|e| e.to_string())?;
                        list_timing::add_bind_samp(t_s.elapsed().as_micros() as u64);
                        Some(s)
                    }
                    _ => None,
                };
                // A null T# (format 0) reads zeros on the console; one Strata
                // cannot make a view of reads the default image the same way.
                let t_tx = std::time::Instant::now();
                let hits = strata_gpu::texture::bind_stats::clean_count();
                let made = textures.texture_dim(runner, t, false, u.dim, &read);
                list_timing::add_bind_tex_kind(
                    if strata_gpu::texture::bind_stats::clean_count() != hits {
                        1
                    } else {
                        2
                    },
                    t_tx.elapsed().as_micros() as u64,
                );
                if track_reads {
                    let d = strata_shader::descriptor::ImageDescriptor::decode(t);
                    present_target::READS.with(|r| {
                        r.borrow_mut().push((
                            d.base_address,
                            d.format,
                            d.width,
                            d.height,
                            made.is_ok(),
                        ))
                    });
                }
                match made {
                    Ok(view) => b.set_texture_dim(slot, view, sampler, u.dim),
                    Err(e) => null_view_note(&format!("pc {}: {e}", u.pc)),
                }
            }
            // A null UAV (format 0) or non-image descriptor (TYPE < 8): D3D12
            // drops its writes and reads zero. The slot keeps the default
            // storage image, and nothing is written back.
            ImageBinding::Storage(_)
                if ((t[1] >> 20) & 0x1ff) == 0
                    || ((t[1] >> 20) & 0x1ff) >= 256
                    || (t[3] >> 28) < 8
                    || (t[1] & 0xff) >= 0x80 => {}
            ImageBinding::Storage(_)
                if let Some(why) = strata_gpu::texture::implausible_storage_t(&t) =>
            {
                null_view_note(&format!("pc {}: implausible UAV T# ({why})", u.pc));
            }
            ImageBinding::Storage(slot) => {
                let t_tx = std::time::Instant::now();
                let made = textures.texture_dim(runner, t, true, u.dim.for_storage(), &read);
                list_timing::add_bind_tex_kind(0, t_tx.elapsed().as_micros() as u64);
                match made {
                    Ok(view) => {
                        b.set_storage_dim(slot, view, u.dim);
                        present_target::note('c', &t);
                        writes.push(t);
                    }
                    // Writes to the default storage image are dropped.
                    Err(e) => null_view_note(&format!("pc {}: {e}", u.pc)),
                }
            }
        }
    }
    if !looked_up.is_empty() {
        let t_dyn = std::time::Instant::now();
        bind_looked_up(&looked_up, textures, runner, mem, &mut b, &mut writes)?;
        list_timing::add_bind_dyn(t_dyn.elapsed().as_micros() as u64);
    }
    Ok((b, writes))
}

/// Binds the T#s shaders looked up by their words and the host mirrored
/// (`strata_gpu::dyn_table`, XSEmu `heaps/dynamic.rs`) into slots
/// `DYN_BASE + position` of each looked-up use's arrays, taking the requests
/// shaders wrote since the last call first. A T# no view can be made of
/// keeps the default image there.
fn bind_looked_up(
    uses: &[(&strata_shader::resource::DescriptorUse, &[u32; 32])],
    textures: &mut TextureCache,
    runner: &ComputeRunner,
    mem: &TitleMemory<'_>,
    b: &mut ImageBindings,
    writes: &mut Vec<[u32; 8]>,
) -> Result<(), String> {
    use strata_shader::resource::DYN_BASE;
    use strata_shader::resource::dynamic::{STORAGE, TEXTURES};
    let entries = runner
        .dyn_table()
        .map_err(|e| format!("looked-up descriptor table: {e}"))?
        .sync();
    let read = |a: u64, n: usize| mem.read(a, n);
    let mut read_words = |a: u64, dst: &mut [u32]| mem.dwords_into(a, dst);
    let mut done: Vec<(bool, strata_shader::resource::ImageDim)> = Vec::new();
    for &(u, sgprs) in uses {
        let storage = u.kind == ResourceKind::StorageImage;
        if done.contains(&(storage, u.dim)) {
            continue;
        }
        done.push((storage, u.dim));
        if storage {
            for (p, &t) in entries[STORAGE as usize].iter().enumerate() {
                if strata_shader::descriptor::ImageDescriptor::decode(t).format == 0 {
                    continue;
                }
                if let Ok(view) = textures.texture_dim(runner, t, true, u.dim.for_storage(), &read)
                {
                    b.set_storage_dim(DYN_BASE + p as u32, view, u.dim);
                    present_target::note('c', &t);
                    if !writes.contains(&t) {
                        writes.push(t);
                    }
                }
            }
            continue;
        }
        // The use's own sampler where it has one Strata can read; the
        // default sampler otherwise.
        let sampler_words: Option<[u32; 4]> = match (&u.sampler, u.kind) {
            (Some(o), ResourceKind::SampledImage) => u
                .sampler_words
                .or_else(|| TitleMemory::descriptor_fixed::<4>(o, sgprs, &mut read_words)),
            _ => None,
        };
        for (p, &t) in entries[TEXTURES as usize].iter().enumerate() {
            let sampler = match sampler_words {
                Some(mut sw) => {
                    let format = ((t[1] >> 20) & 0x1ff) as u16;
                    if strata_gpu::texture::reads_integer_bits(format) {
                        sw = strata_gpu::texture::point_sampler(sw);
                    }
                    textures.sampler_for(runner, sw, u.compare).ok()
                }
                None if u.kind == ResourceKind::SampledImage => {
                    textures.sampler_for(runner, [0; 4], u.compare).ok()
                }
                None => None,
            };
            if let Ok(view) = textures.texture_dim(runner, t, false, u.dim, &read) {
                b.set_texture_dim(DYN_BASE + p as u32, view, sampler, u.dim);
            }
        }
    }
    Ok(())
}

/// Batches flushed because a descriptor table read overlapped a tracked
/// GPU write (reported with the texture-bind split).
static TABLE_FLUSHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Views bound as null ([`null_view_note`]), every time.
static NULL_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NULL_KINDS: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

/// The commonest null-view reasons since the last call.
fn null_kinds_report() -> String {
    let mut v: Vec<_> = NULL_KINDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default()
        .into_iter()
        .collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.1));
    v.iter()
        .take(6)
        .map(|(k, n)| format!("{n} x {k}"))
        .collect::<Vec<_>>()
        .join(" | ")
}

/// A view [`bind_images`] could not make and left as the default (zero) image:
/// logged once per reason (`pc` and all), up to 64 reasons.
fn null_view_note(why: &str) {
    use std::sync::atomic::{AtomicU32, Ordering};
    NULL_VIEWS.fetch_add(1, Ordering::Relaxed);
    {
        // By reason without its pc and numbers, for the 15 s report.
        let kind: String = why
            .split_once(": ")
            .map_or(why, |(_, r)| r)
            .chars()
            .map(|c| {
                if c.is_ascii_hexdigit() && !c.is_ascii_alphabetic() {
                    '#'
                } else {
                    c
                }
            })
            .take(90)
            .collect();
        let mut kinds = NULL_KINDS.lock().unwrap_or_else(|e| e.into_inner());
        let n = kinds
            .get_or_insert_with(Default::default)
            .entry(kind)
            .or_default();
        *n += 1;
        // The first of each kind in a window is logged whole (the run's
        // first 64 reasons were all one shader's, run G48).
        if *n == 1 && why.contains("[(#0x") {
            static KINDS_SAID: AtomicU32 = AtomicU32::new(0);
            if KINDS_SAID.fetch_add(1, Ordering::Relaxed) < 48 {
                crate::crash::log_line(&format!("null view kind: {why}"));
            }
        }
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.load(Ordering::Relaxed) >= 64 {
        return;
    }
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let fresh = SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(why.to_string());
    if fresh && SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        crate::crash::log_line(&format!("image read as a null view (zeros): {why}"));
    }
}

/// The graphics state a draw applies over its PSO's (`IASetPrimitiveTopology`,
/// `RSSet*`, `OMSet*`).
#[derive(Debug, Clone, Default)]
struct DrawState {
    topology: Option<i32>,
    viewport: Option<[f32; 6]>,
    extra_viewports: Vec<[f32; 6]>,
    scissor: Option<[i32; 4]>,
    extra_scissors: Vec<[i32; 4]>,
    stencil_ref: u32,
    /// `OMSetFrontAndBackStencilRef`'s back reference, until the next
    /// `OMSetStencilRef`.
    stencil_ref_back: Option<u32>,
    blend_factor: [f32; 4],
    depth_bounds: Option<(f32, f32)>,
    shading_rate: [u32; 2],
    shading_rate_combiners: [u32; 2],
    shading_rate_image: Option<u64>,
    stream_output: Vec<Option<(u64, u64, u64)>>,
    active_occlusion_query: Option<(u64, bool)>,
    active_stats_query: Option<u64>,
    query_acc: strata_gpu::graphics::DrawQueryResults,
    /// Address, size, bytes per index.
    index: Option<(u64, u32, u8)>,
    vertex_buffers: Vec<Option<(u64, u32, u32)>>,
    colors: Vec<Option<[u32; 8]>>,
    depth: Option<[u32; 8]>,
    /// Render targets named by registered address (the D3D12.X test path).
    legacy_rts: Vec<RenderTargetDesc>,
    explicit_no_targets: bool,
    root_dwords: u32,
    root_spilled: bool,
    vertex_table_sgpr: Option<u8>,
    root_param_offsets: Vec<u16>,
    resource_heap_va: u64,
    sampler_heap_va: u64,
    predicate: Option<(u64, bool)>,
    /// Cached `(va, flush_epoch, skip)` for `SetPredication` to avoid redundant
    /// `prepare_cpu_read` calls across consecutive draws/dispatches when no
    /// overlapping raw GPU write or batch flush occurred.
    predicate_cache: std::cell::Cell<Option<(u64, u64, bool)>>,
}

/// One scratch arena: console VA, BDA and size.
#[derive(Clone, Copy, Debug)]
struct ScratchArena {
    va: u64,
    bda: u64,
    size: u64,
}

/// A queue's scratch arenas: the one being filled (with its next offset)
/// and the full ones, each with the submission mark its work must reach
/// before it is reused.
#[derive(Default)]
struct ScratchRing {
    cur: Option<(ScratchArena, u64)>,
    retired: std::collections::VecDeque<(ScratchArena, u64)>,
}

/// A VRAM arena of emulated mesh output.
struct VramArena(strata_gpu::runner::BdaBuffer);
// SAFETY: the buffer's handles are plain Vulkan handles used under the
// queue's own lock; its mapped pointer (none for VRAM) is never read here.
unsafe impl Send for VramArena {}

/// Emulated mesh output (indices and vertices the expanding compute pass
/// writes and the draw reads) in VRAM: Strata's own intermediate data,
/// never read by the title. It was taken from the UMA scratch, host pages
/// the GPU reaches over the bus: each emulated mesh draw cleared up to
/// 32 MiB of indices and wrote and read its vertices across PCIe, seconds
/// a world frame on the RX 580 (G19: 151 full-ring waits in a second,
/// 0.1 frames a second). Arenas rotate as [`ScratchRing`] does.
/// `STRATA_MESH_SCRATCH_VRAM=0`: the UMA scratch, as before.
#[derive(Default)]
struct MeshScratch {
    cur: Option<(VramArena, u64)>,
    retired: std::collections::VecDeque<(VramArena, u64)>,
    /// VRAM refused: the UMA scratch from then on.
    refused: bool,
}

/// Bytes of one VRAM mesh arena (`STRATA_MESH_SCRATCH_MB`, 32..=1024,
/// default 128). An emulated mesh draw reserves up to 32 MiB, so a 32 MiB
/// arena ended a batch (a host submit) at nearly every draw (G20 stacks:
/// `flush_batch_async` <- `mesh_scratch`); 128 MiB holds four of them.
fn mesh_arena_bytes() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::envx::var("STRATA_MESH_SCRATCH_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(128, |n| n.clamp(32, 1024))
            << 20
    })
}

fn mesh_scratch_vram() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_MESH_SCRATCH_VRAM").is_ok_and(|v| v.trim() == "0"))
}

static SCRATCH_ARENAS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SCRATCH_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Arenas a queue keeps before a full one is waited for
/// (`STRATA_SCRATCH_RING`, 1..=16, default 4; `1` is the old
/// flush-and-wait at every full arena).
fn scratch_ring_len() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::envx::var("STRATA_SCRATCH_RING")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(4, |n| n.clamp(1, 16))
    })
}

impl D3D12CommandQueueX {
    /// Whether a scratch arena retired at `mark` may be handed out again.
    /// `mark` is the id the next submission takes: commands recorded after
    /// the arena was set aside (the emulated mesh draw that reads a clamp's
    /// output from it) go into submission `mark`, so that one has to be
    /// made and finished too. Vodka `directslab.rs` (LMB): "the command
    /// list being recorded may not yet have incremented started(). Keep
    /// the range until that next submission finishes" (`started() + 1`).
    /// Reusing at `mark` let a later clamp or the CPU's budget-word zeroing
    /// overwrite indirect args no draw had read yet (G139: records [3,1,1],
    /// clamped args all zero).
    fn arena_idle(runner: &ComputeRunner, mark: u64) -> bool {
        runner.submission_mark() > mark && runner.submissions_done_before(mark.saturating_add(1))
    }

    /// Waits until [`Self::arena_idle`] holds for `mark`, submitting the
    /// open batch first when submission `mark` has not been made.
    fn arena_wait(runner: &ComputeRunner, mark: u64) -> Result<(), strata_gpu::context::GpuError> {
        if runner.submission_mark() <= mark {
            runner.flush_batch_async()?;
        }
        runner.wait_submissions_before(mark.saturating_add(1))
    }

    /// Allocate an immutable slice of GPU-visible scratch: `(console VA, BDA)`.
    ///
    /// A full arena used to be reused only after `flush_batch` had waited
    /// for all pending GPU work. An emulated mesh draw (RX 580) asks for up
    /// to 32 MiB, the whole arena, so world frames waited for the GPU at
    /// almost every such draw, on the title's thread (G17/G18 stacks:
    /// `scratch` <- `run_mesh_inner`, 12-16 s per frame). Now a full arena
    /// is submitted without waiting and set aside with a submission mark;
    /// the next one is an arena whose work the GPU has finished, or a new
    /// one while the ring has room (`STRATA_SCRATCH_RING`, default 4; `1`:
    /// the old flush-and-wait). Only a ring with every arena still in use
    /// waits.
    fn scratch(&self, runner: &ComputeRunner, len: u64) -> Option<(u64, u64)> {
        let uma = self.uma.as_ref()?;
        let len = len.checked_add(15)? & !15;
        let mut s = self.scratch.lock().unwrap();
        if let Some((a, offset)) = s.cur.as_mut()
            && let Some(end) = offset.checked_add(len)
            && end <= a.size
        {
            let result = (a.va.checked_add(*offset)?, a.bda.checked_add(*offset)?);
            *offset = end;
            return Some(result);
        }
        // Commands in the current batch may still reference every earlier slice.
        // The arena changes: the clamp budget's word goes with it (a fresh
        // one is made at the next clamp).
        *self.clamp_budget.lock().unwrap() = None;
        let ring = scratch_ring_len();
        if let Some((a, offset)) = s.cur.take() {
            if ring <= 1 {
                if let Err(error) = runner.flush_batch() {
                    crate::crash::log_line(&format!("scratch reuse: {error}"));
                    s.cur = Some((a, offset));
                    return None;
                }
                s.retired.push_back((a, runner.submission_mark()));
            } else {
                if let Err(error) = runner.flush_batch_async() {
                    crate::crash::log_line(&format!("scratch reuse: {error}"));
                    s.cur = Some((a, offset));
                    return None;
                }
                s.retired.push_back((a, runner.submission_mark()));
            }
        }
        // An arena big enough whose work has finished.
        let idle = s
            .retired
            .iter()
            .position(|&(a, mark)| a.size >= len && Self::arena_idle(runner, mark));
        if let Some(i) = idle {
            let (a, _) = s.retired.remove(i)?;
            s.cur = Some((a, len));
            return Some((a.va, a.bda));
        }
        if s.retired.len() >= ring {
            // Every arena is in use: wait for the oldest one that fits (or
            // the oldest, to make room), not for all GPU work.
            SCRATCH_WAITS.fetch_add(1, Ordering::Relaxed);
            let mark = s
                .retired
                .iter()
                .find(|&&(a, _)| a.size >= len)
                .or(s.retired.front())
                .map_or(u64::MAX, |&(_, m)| m);
            if let Err(error) = Self::arena_wait(runner, mark) {
                crate::crash::log_line(&format!("scratch reuse: {error}"));
                return None;
            }
            if let Some(i) = s.retired.iter().position(|&(a, _)| a.size >= len) {
                let (a, _) = s.retired.remove(i)?;
                s.cur = Some((a, len));
                return Some((a.va, a.bda));
            }
            // None big enough: the oldest makes room for a bigger one.
            if let Some((old, _)) = s.retired.pop_front() {
                uma.lock().unwrap().free_allocation(runner, old.va);
            }
        }
        let size = len.max(32 * 1024 * 1024).checked_next_power_of_two()?;
        let arena = {
            let mut u = uma.lock().unwrap();
            let a = u.xmem_alloc_identity(runner, 0, size).ok()?;
            ScratchArena {
                va: a.console_va,
                bda: a.host_bda,
                size: a.size,
            }
        };
        let made = SCRATCH_ARENAS.fetch_add(1, Ordering::Relaxed) + 1;
        if made > 1 && made.is_power_of_two() {
            crate::crash::log_line(&format!(
                "scratch: {made} arenas made ({} MiB this one, ring of {ring}); full-ring waits {}",
                arena.size >> 20,
                SCRATCH_WAITS.load(Ordering::Relaxed)
            ));
        }
        s.cur = Some((arena, len));
        Some((arena.va, arena.bda))
    }

    /// `len` bytes of VRAM for emulated mesh output: `(buffer, offset,
    /// BDA)`, or `None` to use the UMA scratch.
    fn mesh_scratch(
        &self,
        runner: &ComputeRunner,
        len: u64,
    ) -> Option<(ash::vk::Buffer, u64, u64)> {
        if !mesh_scratch_vram() {
            return None;
        }
        let len = len.checked_add(255)? & !255;
        let mut s = self.mesh_scratch.lock().unwrap();
        if s.refused {
            return None;
        }
        if let Some((a, offset)) = s.cur.as_mut()
            && let Some(end) = offset.checked_add(len)
            && end <= a.0.size
        {
            let at = *offset;
            *offset = end;
            return Some((a.0.buffer, at, a.0.bda.checked_add(at)?));
        }
        let ring = scratch_ring_len();
        if let Some((a, offset)) = s.cur.take() {
            if let Err(error) = runner.flush_batch_async() {
                crate::crash::log_line(&format!("mesh scratch: {error}"));
                s.cur = Some((a, offset));
                return None;
            }
            s.retired.push_back((a, runner.submission_mark()));
        }
        let idle = s
            .retired
            .iter()
            .position(|(a, mark)| a.0.size >= len && Self::arena_idle(runner, *mark));
        let take = match idle {
            Some(i) => Some(i),
            None if s.retired.len() >= ring => {
                SCRATCH_WAITS.fetch_add(1, Ordering::Relaxed);
                // Wait for the oldest arena that fits, not the whole queue.
                let fit = s.retired.iter().position(|(a, _)| a.0.size >= len);
                let mark = fit.map_or_else(
                    || s.retired.front().map_or(u64::MAX, |r| r.1),
                    |i| s.retired[i].1,
                );
                if let Err(error) = Self::arena_wait(runner, mark) {
                    crate::crash::log_line(&format!("mesh scratch: {error}"));
                    return None;
                }
                if fit.is_none()
                    && let Some((old, _)) = s.retired.pop_front()
                {
                    runner.free_bda_buffer(old.0);
                }
                fit
            }
            None => None,
        };
        if let Some(i) = take {
            let (a, _) = s.retired.remove(i)?;
            let r = (a.0.buffer, 0, a.0.bda);
            s.cur = Some((a, len));
            return Some(r);
        }
        let size = len.max(mesh_arena_bytes()).checked_next_power_of_two()?;
        match runner.alloc_vram_bda_buffer(size, &[]) {
            Ok(buf) => {
                let made = SCRATCH_ARENAS.fetch_add(1, Ordering::Relaxed) + 1;
                if made.is_power_of_two() {
                    crate::crash::log_line(&format!(
                        "mesh scratch: {made} arenas made ({} MiB VRAM this one, ring of {ring}); full-ring waits {}",
                        size >> 20,
                        SCRATCH_WAITS.load(Ordering::Relaxed)
                    ));
                }
                let r = (buf.buffer, 0, buf.bda);
                s.cur = Some((VramArena(buf), len));
                Some(r)
            }
            Err(error) => {
                crate::crash::log_line(&format!(
                    "mesh scratch: VRAM refused ({error}); emulated mesh output stays in the UMA scratch"
                ));
                s.refused = true;
                None
            }
        }
    }

    /// The user SGPRs a draw or dispatch pushes: the root shadow, with the
    /// vertex-buffer table and (when the root spills) the root's own
    /// address filled in.
    fn push_sgprs(
        &self,
        runner: &ComputeRunner,
        shadow: &[u32; 256],
        st: &DrawState,
    ) -> Option<[u32; 32]> {
        let mut shadow = *shadow;
        let vb_bytes = if st.vertex_table_sgpr.is_some() {
            st.vertex_buffers.len() * 16
        } else {
            0
        };
        let root_bytes = if st.root_spilled {
            shadow.get(..st.root_dwords as usize)?.len() * 4
        } else {
            0
        };
        let need = (vb_bytes + root_bytes) as u64;
        let scratch = if need > 0 {
            Some(self.scratch(runner, need)?)
        } else {
            None
        };
        let mut s28_29: Option<(u32, u32)> = None;
        if let (Some((va, bda)), Some(sgpr)) = (scratch, st.vertex_table_sgpr)
            && vb_bytes > 0
        {
            // One V# per slot: base, stride, records (bytes / stride).
            let mut table = Vec::with_capacity(vb_bytes);
            for v in &st.vertex_buffers {
                let (base, size, stride) = v.unwrap_or((0, 0, 0));
                let gpu_base = translate_gpu_va(self.uma.as_deref(), base);
                let records = size.checked_div(stride).unwrap_or(size);
                let vsharp = crate::d3d12_types::buffer_descriptor(gpu_base, stride, records, 0);
                for w in vsharp {
                    table.extend_from_slice(&w.to_le_bytes());
                }
            }
            // SAFETY: the scratch allocation is host-visible, and this slice
            // belongs to this command until replay submits and waits for it.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    table.as_ptr(),
                    (va + root_bytes as u64) as *mut u8,
                    table.len(),
                );
            }
            let at = bda + root_bytes as u64;
            let s = sgpr as usize;
            if s + 1 < shadow.len() {
                shadow[s] = at as u32;
                shadow[s + 1] = (at >> 32) as u32;
            }
            s28_29 = Some((at as u32, (at >> 32) as u32));
        }
        let mut push = [0u32; 32];
        if st.root_spilled {
            if let Some((va, bda)) = scratch {
                let bytes: Vec<u8> = shadow[..st.root_dwords as usize]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                // SAFETY: the root data fits in this command's scratch slice.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, bytes.len())
                };
                push[0] = bda as u32;
                push[1] = (bda >> 32) as u32;
            }
        } else {
            push.copy_from_slice(&shadow[..32]);
        }
        if let Some((lo, hi)) = s28_29 {
            push[28] = lo;
            push[29] = hi;
        }
        Some(push)
    }

    /// Resolves `SetPredication` into a hardware `VK_EXT_conditional_rendering`
    /// binding when the device supports it and the predicate lives in UMA.
    fn gpu_predicate(
        &self,
        runner: &ComputeRunner,
        st: &DrawState,
    ) -> Option<strata_gpu::batch::PredicateBinding> {
        if !runner.conditional_rendering {
            return None;
        }
        let (va, skip_if_zero) = st.predicate?;
        let (buffer, offset, remaining) = self
            .uma
            .as_deref()
            .and_then(|u| u.lock().unwrap().buffer_at(va))?;
        if remaining < 4 || offset % 4 != 0 {
            return None;
        }
        Some(strata_gpu::batch::PredicateBinding {
            buffer,
            offset,
            inverted: !skip_if_zero,
        })
    }

    /// Whether `SetPredication` skips the next draw or dispatch.
    fn predicated(&self, mem: &TitleMemory<'_>, runner: &ComputeRunner, st: &DrawState) -> bool {
        let Some((va, skip_if_zero)) = st.predicate else {
            return false;
        };
        let epoch = strata_gpu::batch::flush_epoch();
        if let Some((cached_va, cached_epoch, cached_skip)) = st.predicate_cache.get()
            && cached_va == va
            && cached_epoch == epoch
            && !batch_raw_writes::may_overlap(va, 8)
        {
            if cached_skip {
                self.predicated_skips.fetch_add(1, Ordering::Relaxed);
                strata_gpu::perf::predicated_commands(1);
            }
            return cached_skip;
        }
        list_timing::add_pcr_site(0);
        if !self.prepare_cpu_read(mem, runner, va, 8) {
            return true;
        }
        let v = mem.u64_at(va).unwrap_or(0);
        let skip = (v == 0) == skip_if_zero;
        st.predicate_cache
            .set(Some((va, strata_gpu::batch::flush_epoch(), skip)));
        if skip {
            self.predicated_skips.fetch_add(1, Ordering::Relaxed);
            strata_gpu::perf::predicated_commands(1);
        }
        skip
    }

    fn prepare_cpu_read(
        &self,
        mem: &TitleMemory<'_>,
        runner: &ComputeRunner,
        addr: u64,
        len: u64,
    ) -> bool {
        let t0 = std::time::Instant::now();
        struct PcrTimer(std::time::Instant);
        impl Drop for PcrTimer {
            fn drop(&mut self) {
                list_timing::add_pcr(self.0.elapsed().as_micros() as u64);
            }
        }
        let _pcr_timer = PcrTimer(t0);
        if let Err(error) = mem.sync_for_read_checked(runner, addr, len) {
            crate::crash::log_line(&format!("title memory readback: {error}"));
            return false;
        }
        if self.late_wb_len.load(Ordering::Acquire) == 0 {
            return true;
        }
        let mut textures = self.textures.lock().unwrap();
        if let Err(error) = mem.flush_image_alias(runner, &mut textures, addr, len) {
            crate::crash::log_line(&format!("image alias readback: {error}"));
            return false;
        }
        true
    }

    fn strict_write_back() -> bool {
        static STRICT_WRITE_BACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *STRICT_WRITE_BACK.get_or_init(|| {
            // Off unless `STRATA_STRICT_WRITE_BACK=1`: flushing every late
            // write-back before each raw-memory shader reads whole 4K images
            // back per draw (run 106: 128 frames in 709 s). Tests check the
            // strict path.
            cfg!(test)
                || crate::envx::var("STRATA_STRICT_WRITE_BACK").is_ok_and(|v| v.trim() == "1")
        })
    }

    fn prepare_shader_memory(
        runner: &ComputeRunner,
        textures: &mut TextureCache,
        entry: &PipelineEntry,
    ) -> bool {
        let _gpu_label = strata_gpu::gpu_times::label_named("shader memory");
        if Self::strict_write_back()
            && textures.late_write_back_count() > 0
            && entry.may_access_raw_memory()
            && let Err(error) = textures.flush_write_backs(runner)
        {
            crate::crash::log_line(&format!("shader buffer alias write-back: {error}"));
            return false;
        }
        true
    }

    #[track_caller]
    fn flush_write_backs_for_ranges(
        &self,
        runner: &ComputeRunner,
        mem: &TitleMemory<'_>,
        ranges: &[(u64, u64)],
    ) {
        if self.late_wb_len.load(Ordering::Acquire) == 0 {
            return;
        }
        // Time per call site (line), logged every 10 s.
        struct SiteTimer(u32, std::time::Instant);
        impl Drop for SiteTimer {
            fn drop(&mut self) {
                static SITES: std::sync::Mutex<(Option<std::time::Instant>, Vec<(u32, u64, u64)>)> =
                    std::sync::Mutex::new((None, Vec::new()));
                let us = self.1.elapsed().as_micros() as u64;
                let mut g = SITES.lock().unwrap_or_else(|e| e.into_inner());
                match g.1.iter_mut().find(|e| e.0 == self.0) {
                    Some(e) => {
                        e.1 += 1;
                        e.2 += us;
                    }
                    None => g.1.push((self.0, 1, us)),
                }
                let now = std::time::Instant::now();
                let last = *g.0.get_or_insert(now);
                if now.duration_since(last).as_secs() >= 10 {
                    let line =
                        g.1.iter()
                            .map(|(l, n, us)| format!("line {l}: {n} calls {} ms", us / 1000))
                            .collect::<Vec<_>>()
                            .join(", ");
                    crate::crash::log_line(&format!(
                        "write-back flushes by site, last 10 s: {line}"
                    ));
                    g.1.clear();
                    g.0 = Some(now);
                }
            }
        }
        let _site = SiteTimer(
            std::panic::Location::caller().line(),
            std::time::Instant::now(),
        );
        let mut textures = self.textures.lock().unwrap();
        if textures.late_write_back_count() == 0 {
            return;
        }
        // The first range is the copy's source: owed images there may land
        // on the GPU (the copy, or its CPU fallback through `sync_for_read`,
        // reads after them). A destination is paid the CPU way: a CPU
        // fallback writes it at once, before a landing still in the batch.
        for (i, &(va, len)) in ranges.iter().enumerate() {
            let paid = if i == 0 {
                mem.flush_image_alias_for_gpu(runner, &mut textures, va, len)
            } else {
                mem.flush_image_alias(runner, &mut textures, va, len)
            };
            if len > 0
                && let Err(e) = paid
            {
                crate::crash::log_line(&format!("deferred write-back flush: {e}"));
            }
        }
    }

    /// Runs one recorded dispatch of `entry` with its images bound, then
    /// writes the storage images it used back to title memory.
    fn run_dispatch(
        &self,
        runner: &ComputeRunner,
        entry: &PipelineEntry,
        sgprs: &[u32; 32],
        groups: [u32; 3],
    ) -> bool {
        draw_stats::note_dispatch(
            entry.spirv_hash,
            entry.stored_buffers.is_none(),
            groups,
            None,
        );
        let _gpu_label = strata_gpu::gpu_times::label(1, entry.spirv_hash);
        if crate::hang_guard::spirv_skipped(entry.spirv_hash, !runner.ray_query) {
            static SEEN_SKIP: std::sync::OnceLock<
                std::sync::Mutex<std::collections::HashSet<u64>>,
            > = std::sync::OnceLock::new();
            if SEEN_SKIP
                .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(entry.spirv_hash)
            {
                crate::crash::log_line(&format!(
                    "SPIRV_SKIP hash={:#018x} groups={groups:?} images={}",
                    entry.spirv_hash,
                    entry.images.len()
                ));
            }
            self.log_once("hang guard: skipped hanging compute SPIR-V on non-RT GPU");
            return true;
        }
        // Every dispatch path (direct, indirect, ExecuteIndirect) ends here.
        if !direct_groups_ok(groups, Some(("spirv words", entry.spirv.len()))) {
            return false;
        }
        let push = sgprs_to_bytes(sgprs);
        entry.note_stores(
            sgprs,
            &TitleMemory {
                uma: self.uma.as_deref(),
                runner: Some(runner),
            },
        );
        if entry.images.is_empty() {
            if self.defer_image_write_back
                && Self::strict_write_back()
                && !Self::prepare_shader_memory(runner, &mut self.textures.lock().unwrap(), entry)
            {
                return false;
            }
            return match runner.deferrable(|| {
                runner.dispatch_spirv_bound_batch(
                    entry.spirv_hash,
                    &entry.spirv,
                    &[(&push[..], groups)],
                    &Default::default(),
                )
            }) {
                Ok(()) => true,
                Err(error) => {
                    self.log_dispatch_failure(error);
                    false
                }
            };
        }
        let mem = TitleMemory {
            uma: self.uma.as_deref(),
            runner: Some(runner),
        };
        let mut textures = self.textures.lock().unwrap();
        if !Self::prepare_shader_memory(runner, &mut textures, entry) {
            return false;
        }
        let t_bind = std::time::Instant::now();
        let (bindings, writes) = match bind_images(entry, sgprs, &mut textures, runner, &mem) {
            Ok(x) => {
                list_timing::add_bind(t_bind.elapsed().as_micros() as u64);
                x
            }
            Err(why) => {
                crate::crash::log_line(&format!("dispatch skipped: {why}"));
                return false;
            }
        };
        {
            let targets: Vec<u64> = writes
                .iter()
                .map(|w| strata_shader::descriptor::ImageDescriptor::decode(*w).base_address)
                .collect();
            present_target::report_pass(
                'c',
                &targets,
                entry.images.iter().filter(|(u, _)| u.looked_up()).count(),
            );
        }
        if let Err(error) = runner.deferrable(|| {
            runner.dispatch_spirv_bound_batch(
                entry.spirv_hash,
                &entry.spirv,
                &[(&push[..], groups)],
                &bindings,
            )
        }) {
            self.log_dispatch_failure(error);
            return false;
        }
        let read = |a: u64, n: usize| mem.read_for_write_back(a, n);
        let write = |a: u64, b: &[u8]| mem.write(a, b);
        for t in writes {
            if let Err(e) = textures.write_back_later(runner, t, None, &write, &read) {
                crate::crash::log_line(&format!("storage image write-back: {e}"));
            }
        }
        true
    }

    /// Runs one draw of a graphics `entry` into the bound targets (or the
    /// Runs `count` GPU-indirect dispatches (`vkCmdDispatchIndirect`) of `entry`
    /// reading arguments directly from `indirect_buffer + indirect_offset`
    /// with stride `stride`, without CPU readback or batch flush.
    #[allow(clippy::too_many_arguments)]
    fn run_dispatch_indirect(
        &self,
        runner: &ComputeRunner,
        entry: &PipelineEntry,
        sgprs: &[u32; 32],
        indirect_buffer: ash::vk::Buffer,
        indirect_offset: u64,
        count: u32,
        stride: u64,
        probe: Option<*const u8>,
        (args_va, clamp_va): (u64, u64),
    ) -> bool {
        if count == 0 {
            return true;
        }
        draw_stats::note_dispatch(
            entry.spirv_hash,
            entry.stored_buffers.is_none(),
            [0; 3],
            Some((args_va, clamp_va)),
        );
        if crate::hang_guard::spirv_skipped(entry.spirv_hash, !runner.ray_query) {
            static SEEN_SKIP_IND: std::sync::OnceLock<
                std::sync::Mutex<std::collections::HashSet<u64>>,
            > = std::sync::OnceLock::new();
            if SEEN_SKIP_IND
                .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(entry.spirv_hash)
            {
                crate::crash::log_line(&format!(
                    "SPIRV_SKIP_IND hash={:#018x} images={}",
                    entry.spirv_hash,
                    entry.images.len()
                ));
            }
            self.log_once("hang guard: skipped hanging indirect compute SPIR-V on non-RT GPU");
            return true;
        }
        let push = sgprs_to_bytes(sgprs);
        let mem = TitleMemory {
            uma: self.uma.as_deref(),
            runner: Some(runner),
        };
        entry.note_stores(sgprs, &mem);
        if entry.images.is_empty() {
            if self.defer_image_write_back
                && Self::strict_write_back()
                && !Self::prepare_shader_memory(runner, &mut self.textures.lock().unwrap(), entry)
            {
                return false;
            }
            return match runner.deferrable(|| {
                let _gpu_label = strata_gpu::gpu_times::label_probed(2, entry.spirv_hash, probe);
                runner.dispatch_spirv_indirect_bound(
                    entry.spirv_hash,
                    &entry.spirv,
                    &push,
                    &Default::default(),
                    indirect_buffer,
                    indirect_offset,
                    count,
                    stride,
                )
            }) {
                Ok(()) => true,
                Err(error) => {
                    self.log_dispatch_failure(error);
                    false
                }
            };
        }
        let mut textures = self.textures.lock().unwrap();
        if !Self::prepare_shader_memory(runner, &mut textures, entry) {
            return false;
        }
        let t_bind = std::time::Instant::now();
        let (bindings, writes) = match bind_images(entry, sgprs, &mut textures, runner, &mem) {
            Ok(x) => {
                list_timing::add_bind(t_bind.elapsed().as_micros() as u64);
                x
            }
            Err(why) => {
                crate::crash::log_line(&format!("dispatch skipped: {why}"));
                return false;
            }
        };
        if let Err(error) = runner.deferrable(|| {
            let _gpu_label = strata_gpu::gpu_times::label_probed(2, entry.spirv_hash, probe);
            runner.dispatch_spirv_indirect_bound(
                entry.spirv_hash,
                &entry.spirv,
                &push,
                &bindings,
                indirect_buffer,
                indirect_offset,
                count,
                stride,
            )
        }) {
            self.log_dispatch_failure(error);
            return false;
        }
        let read = |a: u64, n: usize| mem.read_for_write_back(a, n);
        let write = |a: u64, b: &[u8]| mem.write(a, b);
        for t in writes {
            if self.defer_image_write_back {
                let _ = textures.write_back_later(runner, t, None, &write, &read);
            } else if let Err(error) = textures.write_back(runner, t, &write, &read) {
                crate::crash::log_line(&format!("storage image write-back: {error}"));
            }
        }
        true
    }

    /// Runs one recorded draw of `entry` into its bound render targets (or the
    /// registered ones `st.legacy_rts` names), then writes them (and any
    /// storage images) back.
    #[allow(clippy::too_many_arguments)]
    fn run_draw(
        &self,
        runner: &ComputeRunner,
        entry: &PipelineEntry,
        sgprs: &[u32; 32],
        geo: &StageSgprs,
        args: DrawArgs,
        indexed: Option<i32>,
        st: &mut DrawState,
    ) -> bool {
        self.run_draw_inner(runner, entry, sgprs, geo, args, None, indexed, st)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_draw_inner(
        &self,
        runner: &ComputeRunner,
        entry: &PipelineEntry,
        sgprs: &[u32; 32],
        geo: &StageSgprs,
        args: DrawArgs,
        indirect: Option<strata_gpu::graphics::IndirectDrawArgs>,
        indexed: Option<i32>,
        st: &mut DrawState,
    ) -> bool {
        let _gpu_label = strata_gpu::gpu_times::label(3, entry.spirv_hash);
        let Some(vs) = &entry.vertex else {
            return false;
        };
        let mem = TitleMemory {
            uma: self.uma.as_deref(),
            runner: Some(runner),
        };
        entry.note_stores(sgprs, &mem);
        let Some(push) = self.geo_block(runner, entry, sgprs, geo) else {
            return false;
        };
        let push = push.as_slice();
        let read = |a: u64, n: usize| mem.read(a, n);
        let read_for_write_back = |a: u64, n: usize| mem.read_for_write_back(a, n);
        let write = |a: u64, b: &[u8]| mem.write(a, b);
        let colors: std::borrow::Cow<'_, [Option<[u32; 8]>]> =
            if st.explicit_no_targets || !st.colors.is_empty() || st.depth.is_some() {
                std::borrow::Cow::Borrowed(&st.colors)
            } else {
                let known = self.render_targets.lock().unwrap();
                match st
                    .legacy_rts
                    .iter()
                    .map(|r| known.get(&r.console_va).copied())
                    .collect::<Option<Vec<_>>>()
                {
                    Some(w) if !w.is_empty() => {
                        std::borrow::Cow::Owned(w.into_iter().map(Some).collect())
                    }
                    _ => {
                        crate::crash::log_line("draw skipped: render target not registered");
                        return false;
                    }
                }
            };
        let depth_fmt = st.depth.map(|d| {
            let raw = crate::d3d12_types::trailer(&d).map_or(0, |t| t.1);
            if raw == 0 {
                ash::vk::Format::D32_SFLOAT
            } else {
                ash::vk::Format::from_raw(raw)
            }
        });
        let mut textures = self.textures.lock().unwrap();
        if !Self::prepare_shader_memory(runner, &mut textures, entry) {
            return false;
        }
        if st.vertex_table_sgpr.is_some() {
            for &(va, size, _) in st.vertex_buffers.iter().flatten() {
                if let Err(error) =
                    mem.flush_image_alias(runner, &mut textures, va, u64::from(size))
                {
                    crate::crash::log_line(&format!("vertex buffer alias readback: {error}"));
                    return false;
                }
            }
        }
        if let (Some(_), Some((va, size, _))) = (indexed, st.index)
            && let Err(error) = mem.flush_image_alias(runner, &mut textures, va, u64::from(size))
        {
            crate::crash::log_line(&format!("index buffer alias readback: {error}"));
            return false;
        }
        let t_bind = std::time::Instant::now();
        let (bindings, writes) = match bind_images_staged(
            entry,
            sgprs,
            Some((entry.ms_image_count, geo)),
            &mut textures,
            runner,
            &mem,
        ) {
            Ok(x) => {
                list_timing::add_bind(t_bind.elapsed().as_micros() as u64);
                x
            }
            Err(why) => {
                crate::crash::log_line(&format!("draw skipped: {why}"));
                return false;
            }
        };
        let probe_bases = present_target::report_inputs(
            st,
            entry.images.iter().filter(|(u, _)| u.looked_up()).count(),
        );
        if !probe_bases.is_empty() {
            let _ = runner.flush_batch();
            for base in probe_bases {
                let imgs = textures.images_by_base(base);
                if imgs.is_empty() {
                    crate::crash::log_line(&format!("PROBE_RT {base:#x}: no live GpuImage"));
                    continue;
                }
                for img in imgs {
                    let bpp: usize = match img.format {
                        ash::vk::Format::D32_SFLOAT_S8_UINT => 8,
                        ash::vk::Format::D32_SFLOAT => 4,
                        ash::vk::Format::R8_UNORM
                        | ash::vk::Format::R8_UINT
                        | ash::vk::Format::R8_SNORM
                        | ash::vk::Format::R8_SINT => 1,
                        ash::vk::Format::R16_SFLOAT
                        | ash::vk::Format::R16_UNORM
                        | ash::vk::Format::R16_UINT
                        | ash::vk::Format::R8G8_UNORM
                        | ash::vk::Format::R8G8_UINT => 2,
                        ash::vk::Format::R16G16B16A16_SFLOAT
                        | ash::vk::Format::R16G16B16A16_UNORM
                        | ash::vk::Format::R32G32_SFLOAT
                        | ash::vk::Format::R32G32_UINT => 8,
                        ash::vk::Format::R32G32B32A32_SFLOAT
                        | ash::vk::Format::R32G32B32A32_UINT => 16,
                        ash::vk::Format::R8G8B8A8_UNORM
                        | ash::vk::Format::R8G8B8A8_SRGB
                        | ash::vk::Format::B8G8R8A8_UNORM
                        | ash::vk::Format::B8G8R8A8_SRGB
                        | ash::vk::Format::A2B10G10R10_UNORM_PACK32
                        | ash::vk::Format::B10G11R11_UFLOAT_PACK32
                        | ash::vk::Format::R32_SFLOAT
                        | ash::vk::Format::R32_UINT
                        | ash::vk::Format::R16G16_SFLOAT
                        | ash::vk::Format::R16G16_UNORM => 4,
                        other => {
                            crate::crash::log_line(&format!(
                                "PROBE_RT {base:#x} {}x{} {other:?}: skipped",
                                img.width, img.height
                            ));
                            continue;
                        }
                    };
                    let total = (img.width as usize).saturating_mul(img.height as usize);
                    let byte_len = total.saturating_mul(bpp);
                    match runner.read_image(img, byte_len) {
                        Ok(pix) => {
                            let nz = pix
                                .chunks_exact(bpp)
                                .filter(|p| p.iter().any(|&b| b != 0))
                                .count();
                            let max_b = pix.iter().copied().max().unwrap_or(0);
                            let mid = ((img.height / 2) as usize * img.width as usize
                                + (img.width / 2) as usize)
                                * bpp;
                            let center = pix.get(mid..mid + bpp).unwrap_or(&[]);
                            let extra = if img.format == ash::vk::Format::D32_SFLOAT_S8_UINT {
                                // Depth and stencil apart: a cleared reverse-Z
                                // depth of 0.0 is "empty" while its stencil may
                                // hold the masks the G-buffer draws test.
                                let mut hist = std::collections::BTreeMap::<u8, usize>::new();
                                let mut depth_nz = 0usize;
                                for t in pix.chunks_exact(8) {
                                    if t[..4].iter().any(|&b| b != 0) {
                                        depth_nz += 1;
                                    }
                                    *hist.entry(t[4]).or_default() += 1;
                                }
                                let top: Vec<String> = {
                                    let mut v: Vec<(u8, usize)> = hist.into_iter().collect();
                                    v.sort_by(|a, b| b.1.cmp(&a.1));
                                    v.into_iter()
                                        .take(6)
                                        .map(|(k, n)| format!("{k:#x}:{n}"))
                                        .collect()
                                };
                                let d = center.get(..4).map_or(f32::NAN, |c| {
                                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                                });
                                format!(
                                    " depth_nz={depth_nz} center_depth={d} stencil=[{}]",
                                    top.join(" ")
                                )
                            } else if matches!(
                                img.format,
                                ash::vk::Format::R32G32B32A32_SFLOAT
                                    | ash::vk::Format::R32_SFLOAT
                                    | ash::vk::Format::D32_SFLOAT
                            ) {
                                let fs: Vec<f32> = center
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                format!(" f32={fs:?}")
                            } else {
                                String::new()
                            };
                            crate::crash::log_line(&format!(
                                "PROBE_RT {base:#x} {}x{} {:?}: nz={nz}/{total} ({:.1}%) max_b={max_b} center={center:?}{extra}",
                                img.width,
                                img.height,
                                img.format,
                                if total > 0 {
                                    100.0 * nz as f64 / total as f64
                                } else {
                                    0.0
                                }
                            ));
                            if nz > 0
                                && img.width == 1280
                                && img.height == 720
                                && img.format == ash::vk::Format::R8G8B8A8_UNORM
                                && let Ok(dir) = crate::envx::var("STRATA_SCENE_PROBE")
                            {
                                let path =
                                    std::path::Path::new(&dir).join(format!("gbuf_{base:x}.ppm"));
                                let mut rgb = format!("P6\n640 360\n255\n").into_bytes();
                                for row in pix.chunks_exact(1280 * 4).step_by(2) {
                                    for p in row.chunks_exact(4).step_by(2) {
                                        rgb.extend_from_slice(&[p[0], p[1], p[2]]);
                                    }
                                }
                                let _ = std::fs::write(path, rgb);
                            }
                        }
                        Err(e) => {
                            crate::crash::log_line(&format!(
                                "PROBE_RT {base:#x} {}x{} {:?}: read_image err={e}",
                                img.width, img.height, img.format
                            ));
                        }
                    }
                }
            }
        }
        for w in colors.iter().flatten() {
            if let Err(e) = textures.color_target(runner, *w, &read) {
                crate::crash::log_line(&format!("draw skipped: render target: {e}"));
                return false;
            }
        }
        let use_depth = entry
            .gfx
            .as_ref()
            .is_none_or(|g| g.depth_test_enable || g.depth_write_enable || g.stencil_test_enable);
        if use_depth
            && let (Some(d), Some(f)) = (st.depth, depth_fmt)
            && let Err(e) = textures.depth_target(runner, d, f, &read)
        {
            crate::crash::log_line(&format!("draw skipped: depth target: {e}"));
            return false;
        }
        let mut state = entry.gfx.clone().unwrap_or_default();
        // RECTLIST: triangles through a GS that adds each rect's 4th corner.
        let mut rect_gs = None;
        let is_rectlist =
            state.is_rectlist || st.topology == Some(strata_shader::rect::RECTLIST_VK_MARKER);
        if is_rectlist {
            state.topology = ash::vk::PrimitiveTopology::TRIANGLE_LIST;
            state.cull_mode = ash::vk::CullModeFlags::NONE;
            if entry.geometry.is_none() && runner.geometry_shader {
                let locs = strata_shader::rect::vs_param_locations(vs);
                let mut cache = self.rect_gs.lock().unwrap();
                rect_gs = Some(std::sync::Arc::clone(cache.entry(locs).or_insert_with_key(
                    |locs| std::sync::Arc::new(strata_shader::rect::emit_rectlist_gs_spirv(locs)),
                )));
            } else {
                static WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::crash::log_line("rect lists drawn as triangles: no geometry shader");
                }
            }
        } else if let Some(t) = st.topology {
            state.topology = ash::vk::PrimitiveTopology::from_raw(t);
        }
        for w in colors.iter().flatten() {
            let d = strata_shader::descriptor::ImageDescriptor::decode(*w);
            if d.width == 1920 && d.height == 1080 {
                static DRAW_1080_N: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                if DRAW_1080_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
                    crate::crash::log_line(&format!(
                        "DRAW_1080 base={:#x} fmt={} topo={:?} rect_gs={} entry_gs={} runner_gs={} cull={:?} vp={:?} sc={:?}",
                        d.base_address,
                        d.format,
                        st.topology,
                        rect_gs.is_some(),
                        entry.geometry.is_some(),
                        runner.geometry_shader,
                        state.cull_mode,
                        st.viewport,
                        st.scissor
                    ));
                }
                break;
            }
        }
        state.viewport = st.viewport;
        if st.extra_viewports.is_empty() {
            state.extra_viewports.clear();
        } else {
            state.extra_viewports = st.extra_viewports.clone();
        }
        state.scissor = st.scissor.map(|[l, t, r, b]| ash::vk::Rect2D {
            offset: ash::vk::Offset2D {
                x: l.max(0),
                y: t.max(0),
            },
            extent: ash::vk::Extent2D {
                width: (r - l.max(0)).max(0) as u32,
                height: (b - t.max(0)).max(0) as u32,
            },
        });
        if st.extra_scissors.is_empty() {
            state.extra_scissors.clear();
        } else {
            state.extra_scissors = st
                .extra_scissors
                .iter()
                .map(|&[l, t, r, b]| ash::vk::Rect2D {
                    offset: ash::vk::Offset2D {
                        x: l.max(0),
                        y: t.max(0),
                    },
                    extent: ash::vk::Extent2D {
                        width: (r - l.max(0)).max(0) as u32,
                        height: (b - t.max(0)).max(0) as u32,
                    },
                })
                .collect();
        }
        state.stencil_reference = st.stencil_ref;
        state.stencil_reference_back = st.stencil_ref_back;
        state.blend_constants = st.blend_factor;
        apply_list_depth_stencil(&mut state, st);
        self.report_unexecuted_state(st);
        state.shading_rate = st.shading_rate;
        state.shading_rate_combiners = st.shading_rate_combiners;
        let mut scratch_ib: Option<strata_gpu::runner::BdaBuffer> = None;
        let mut draw_args = args;
        let index = match (indexed, st.index) {
            (Some(_), Some((_, _, 1))) if !runner.optional.index_type_uint8 => {
                crate::crash::log_line("8-bit index draw skipped: no VK_KHR_index_type_uint8");
                return false;
            }
            (Some(base_vertex), Some((va, size, bytes))) => {
                let width = u64::from(bytes);
                let end = (u64::from(args.first_vertex) + u64::from(args.vertex_count)) * width;
                let index_type = match bytes {
                    4 => ash::vk::IndexType::UINT32,
                    1 => ash::vk::IndexType::UINT8_KHR,
                    _ => ash::vk::IndexType::UINT16,
                };
                let uma_hit = {
                    let uma = self.uma.as_ref().map(|u| u.lock().unwrap());
                    uma.as_ref().and_then(|u| u.buffer_at(va))
                };
                match uma_hit {
                    Some((buffer, offset, remaining))
                        if (indirect.is_some() || end <= u64::from(size).min(remaining))
                            && offset.is_multiple_of(width) =>
                    {
                        Some(strata_gpu::graphics::IndexBufferBinding {
                            buffer,
                            offset,
                            index_type,
                            vertex_offset: base_vertex,
                        })
                    }
                    Some(_) if indirect.is_some() => {
                        self.log_once(
                            "indexed draw skipped: invalid index buffer range or alignment",
                        );
                        return false;
                    }
                    None if indirect.is_some() => {
                        self.log_once("indexed indirect draw skipped: index buffer is not in UMA");
                        return false;
                    }
                    Some(_) | None => {
                        let start_off = u64::from(args.first_vertex) * width;
                        let need = (u64::from(args.vertex_count) * width) as usize;
                        if need > 0
                            && start_off.saturating_add(need as u64) <= u64::from(size)
                            && let Some(ib_bytes) = mem.read(va.saturating_add(start_off), need)
                            && let Ok(mut buf) = runner.alloc_bda_buffer(need.max(4) as u64)
                        {
                            // SAFETY: `buf` is at least `need` bytes.
                            unsafe { buf.as_mut_slice::<u8>(need).copy_from_slice(&ib_bytes) };
                            let vk_buf = buf.buffer;
                            scratch_ib = Some(buf);
                            draw_args.first_vertex = 0;
                            Some(strata_gpu::graphics::IndexBufferBinding {
                                buffer: vk_buf,
                                offset: 0,
                                index_type,
                                vertex_offset: base_vertex,
                            })
                        } else {
                            self.log_once("indexed draw skipped: index buffer not in UMA");
                            return false;
                        }
                    }
                }
            }
            (Some(_), None) => {
                crate::crash::log_line("indexed draw skipped: no index buffer bound");
                return false;
            }
            _ => None,
        };
        st.query_acc.capture_time = strata_gpu::perf::enabled();
        st.query_acc.gpu_ms = None;
        let fast_q = fast_queries();
        let want_query = (!fast_q
            && (st.active_occlusion_query.is_some() || st.active_stats_query.is_some()))
            || st.query_acc.capture_time;
        if want_query {
            st.query_acc.capture_occlusion = !fast_q && st.active_occlusion_query.is_some();
            st.query_acc.capture_pipeline_stats = !fast_q && st.active_stats_query.is_some();
        } else {
            st.query_acc.capture_occlusion = false;
            st.query_acc.capture_pipeline_stats = false;
        }
        // A sampled draw's counters (`STRATA_DRAW_STATS`), only where the
        // title has no query open.
        let probed = st.active_occlusion_query.is_none()
            && st.active_stats_query.is_none()
            && draw_stats::pick(entry.spirv_hash, false);
        let want_query = if probed {
            st.query_acc.capture_occlusion = true;
            st.query_acc.capture_pipeline_stats = true;
            st.query_acc.samples_passed = 0;
            st.query_acc.pipeline_stats = [0; 11];
            st.query_acc.left_out = false;
            true
        } else {
            want_query
        };
        let ok = {
            let targets: Vec<_> = colors
                .iter()
                .map(|slot| slot.as_ref().and_then(|w| textures.image(w)))
                .collect();
            let depth = if use_depth {
                match (st.depth, depth_fmt) {
                    (Some(d), Some(f)) => textures.depth_image(&d, f),
                    _ => None,
                }
            } else {
                None
            };
            let mut trace_draw_tag: Option<String> = None;
            if trace_draws_enabled() {
                static DRAW_TRACE_COUNT: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                static INDEXED_SEEN: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                static LATE_DRAW_TRACE_COUNT: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if indexed.is_some() {
                    INDEXED_SEEN.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                let n = DRAW_TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 5 {
                    trace_draw_tag = Some(n.to_string());
                } else if INDEXED_SEEN.load(std::sync::atomic::Ordering::Relaxed) {
                    let ln =
                        LATE_DRAW_TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ln < 12 {
                        trace_draw_tag = Some(format!("LATE_{ln}"));
                    }
                }
                if let Some(ref tag) = trace_draw_tag {
                    let tbl_hi = if sgprs[9] != 0 { sgprs[9] } else { sgprs[31] };
                    let tbl = u64::from(sgprs[8]) | (u64::from(tbl_hi) << 32);
                    for off in [0u64, 64u64] {
                        let v = mem.dwords(tbl + off, 4).unwrap_or_default();
                        let base = if v.len() >= 2 {
                            u64::from(v[0]) | (u64::from(v[1] & 0xFFFF) << 32)
                        } else {
                            0
                        };
                        let (bda_of, cva_of) = if let Some(u) = self.uma.as_ref()
                            && base != 0
                        {
                            let guard = u.lock().unwrap();
                            (guard.bda_of(base), guard.console_va_of(base))
                        } else {
                            (None, None)
                        };
                        let floats = (base != 0).then(|| mem.read(base, 64)).flatten().map(|b| {
                            b.chunks_exact(4)
                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect::<Vec<_>>()
                        });
                        crate::crash::log_line(&format!(
                            "TRACE_CBV[{tag}][+{off}] tbl={tbl:#x} v={v:#x?} base={base:#x} bda_of={bda_of:#x?} cva_of={cva_of:#x?} f32={floats:?}"
                        ));
                    }
                }
                if n < 15 || trace_draw_tag.is_some() {
                    let draw_label = trace_draw_tag.clone().unwrap_or_else(|| n.to_string());
                    let rt0 = colors.first().and_then(|s| s.as_ref()).map(|w| {
                        let d = strata_shader::descriptor::ImageDescriptor::decode(*w);
                        format!(
                            "va={:#x} {}x{} fmt={} sw={}",
                            d.base_address, d.width, d.height, d.format, d.sw_mode
                        )
                    });
                    let mut read_t = |addr, words_n| mem.dwords(addr, words_n);
                    let imgs: Vec<String> = entry
                        .images
                        .iter()
                        .map(|(u, bind)| {
                            let t_info =
                                TitleMemory::descriptor(&u.resource, 8, sgprs, &mut read_t)
                                    .map(|w| {
                                        let arr: [u32; 8] = w.try_into().unwrap_or([0; 8]);
                                        let d =
                                            strata_shader::descriptor::ImageDescriptor::decode(arr);
                                        format!(
                                            "t_va={:#x} {}x{} fmt={} sw={}",
                                            d.base_address, d.width, d.height, d.format, d.sw_mode
                                        )
                                    })
                                    .unwrap_or_else(|| "t_unreadable".into());
                            format!("{:?}({})->{}", bind, u.resource, t_info)
                        })
                        .collect();
                    let blend0 = state
                        .blend_attachments
                        .first()
                        .map(|b| (b.blend_enable, b.color_write_mask.as_raw()));
                    let vb0_floats: Option<Vec<f32>> =
                        if trace_draw_tag.is_some() {
                            st.vertex_buffers.first().copied().flatten().and_then(
                                |(va, size, _)| {
                                    let bytes = mem.read(va, 72.min(size as usize))?;
                                    Some(
                                        bytes
                                            .chunks_exact(4)
                                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                            .collect(),
                                    )
                                },
                            )
                        } else {
                            None
                        };
                    let idx_vals: Option<Vec<u32>> = if trace_draw_tag.is_some()
                        && indexed.is_some()
                        && let Some((va, size, width)) = st.index
                    {
                        let byte_start = u64::from(args.first_vertex) * u64::from(width);
                        let take = (12usize * usize::from(width))
                            .min(size.saturating_sub(byte_start as u32) as usize);
                        mem.read(va + byte_start, take).map(|b| match width {
                            4 => b
                                .chunks_exact(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect(),
                            1 => b.into_iter().map(u32::from).collect(),
                            _ => b
                                .chunks_exact(2)
                                .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
                                .collect(),
                        })
                    } else {
                        None
                    };
                    crate::crash::log_line(&format!(
                        "TRACE_DRAW[{draw_label}] vs_spv_len={} args={args:?} idx={indexed:?} idx_buf={:?} idx_vals={idx_vals:?} sgprs0_12={:?} s31={:#x} vt_sgpr={:?} vbs={:?} vb0_f32={vb0_floats:?} rt0={rt0:?} targets={} tex={} stor={} imgs=[{}] state=(topo={:?} cull={:?} ff={:?} dt={} dw={} dcmp={:?} vp={:?} sc={:?} blend0={blend0:?})",
                        vs.len(),
                        st.index,
                        &sgprs[..12],
                        sgprs[31],
                        st.vertex_table_sgpr,
                        st.vertex_buffers,
                        targets.len(),
                        bindings.textures.len(),
                        bindings.storage.len(),
                        imgs.join("; "),
                        state.topology,
                        state.cull_mode,
                        state.front_face,
                        state.depth_test_enable,
                        state.depth_write_enable,
                        state.depth_compare_op,
                        state.viewport,
                        state.scissor,
                    ));
                }
            }
            // `STRATA_TRACE_BINK=1`: draws that sample a movie plane.
            let mut video_words: Vec<[u32; 8]> = Vec::new();
            let vs_words_for_trace: Option<&[u32]> = Some(vs);
            let video_tag: Option<String> = crate::bink::trace_on()
                .then(|| {
                    let mut read_t = |addr, words_n| mem.dwords(addr, words_n);
                    let planes: Vec<String> = entry
                        .images
                        .iter()
                        .filter_map(|(u, bind)| {
                            let w = TitleMemory::descriptor(&u.resource, 8, sgprs, &mut read_t)?;
                            let arr: [u32; 8] = w.try_into().unwrap_or([0; 8]);
                            video_words.push(arr);
                            let d = strata_shader::descriptor::ImageDescriptor::decode(arr);
                            Some(format!(
                                "{bind:?} {:#x} {}x{} fmt={} sw={}{}",
                                d.base_address,
                                d.width,
                                d.height,
                                d.format,
                                d.sw_mode,
                                if crate::tex_watch::is_video(d.base_address) { " VIDEO" } else { "" }
                            ))
                        })
                        .collect();
                    planes.iter().any(|p| p.ends_with("VIDEO")).then(|| planes.join("; "))
                })
                .flatten()
                .and_then(|planes| {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    (n < 6 || n.is_multiple_of(100)).then(|| {
                        let rt0 = colors.first().and_then(|s| s.as_ref()).map(|w| {
                            let d = strata_shader::descriptor::ImageDescriptor::decode(*w);
                            format!("{:#x} {}x{} fmt={} sw={}", d.base_address, d.width, d.height, d.format, d.sw_mode)
                        });
                        let tbl_hi = if sgprs[9] != 0 { sgprs[9] } else { sgprs[31] };
                        let tbl = u64::from(sgprs[8]) | (u64::from(tbl_hi) << 32);
                        let mut cbv = format!("sgprs={:#x?} tbl={tbl:#x}", &sgprs[..16]);
                        // The vertex buffer table (s28:s29) and the constants the
                        // movie shaders read (descriptor at table + 192).
                        {
                            let vtbl = u64::from(sgprs[28]) | (u64::from(sgprs[29]) << 32);
                            let v = mem.dwords(vtbl, 4).unwrap_or_default();
                            if v.len() >= 2 {
                                let base = u64::from(v[0]) | (u64::from(v[1] & 0xFFFF) << 32);
                                let stride = (v[1] >> 16) & 0x3FFF;
                                let bytes = mem.read(base, (stride as usize * 4).max(16)).unwrap_or_default();
                                let words: Vec<String> = bytes.chunks_exact(4).map(|c| {
                                    let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                                    format!("{w:08x}({})", f32::from_bits(w))
                                }).collect();
                                cbv += &format!(" VB base={base:#x} stride={stride} [{}]", words.join(" "));
                            }
                            let d = mem.dwords(tbl + 192, 4).unwrap_or_default();
                            if d.len() >= 2 {
                                let base = u64::from(d[0]) | (u64::from(d[1] & 0xFFFF) << 32);
                                let f = mem.read(base, 160).map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>());
                                cbv += &format!(" CB192 base={base:#x} f32={f:?}");
                            }
                            for (at, skip) in [(0u64, 0u64), (160, 352)] {
                                let d = mem.dwords(tbl + at, 4).unwrap_or_default();
                                if d.len() >= 2 {
                                    let base = u64::from(d[0]) | (u64::from(d[1] & 0xFFFF) << 32);
                                    let f = mem.read(base + skip, 64).map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>());
                                    cbv += &format!(" MAT{at}+{skip} base={base:#x} f32={f:?}");
                                }
                            }
                        }
                        for off in [0u64, 16, 32, 48, 64] {
                            let v = mem.dwords(tbl + off, 4).unwrap_or_default();
                            let base = if v.len() >= 2 { u64::from(v[0]) | (u64::from(v[1] & 0xFFFF) << 32) } else { 0 };
                            let f = (base != 0).then(|| mem.read(base, 96)).flatten().map(|b| {
                                b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>()
                            });
                            cbv += &format!(" [+{off}] v={v:#x?} base={base:#x} f32={f:?}");
                        }
                        crate::crash::log_line(&format!("[TRACE_BINK] video draw #{n} constants: {cbv}"));
                        if n == 0 {
                            crate::crash::log_line(&format!("[TRACE_BINK] movie pixel shader ps-{:016x}", spirv_fnv(&entry.spirv)));
                            let bytes: Vec<u8> = entry.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                            let _ = std::fs::write("bink-ps.spv", bytes);
                            if let Some(v) = vs_words_for_trace {
                                let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
                                let _ = std::fs::write("bink-vs.spv", bytes);
                            }
                        }
                        crate::crash::log_line(&format!(
                            "[TRACE_BINK] video draw #{n}: rt0={rt0:?} targets={} depth={} images=[{planes}] vp={:?} sc={:?} blend0={:?} dt={} args={args:?}",
                            targets.len(),
                            depth.is_some(),
                            state.viewport,
                            state.scissor,
                            state.blend_attachments.first().map(|b| (b.blend_enable, b.color_write_mask.as_raw())),
                            state.depth_test_enable,
                        ));
                        if n == 0 {
                            crate::crash::log_line(&format!(
                                "[TRACE_BINK] video draw state: blend={:?} topo={:?} cull={:?} ff={:?}",
                                state.blend_attachments.first(),
                                state.topology,
                                state.cull_mode,
                                state.front_face,
                            ));
                        }
                        format!("video draw #{n}")
                    })
                });
            let draw_res = runner.with_stage_hashes(entry.vertex_hash, entry.spirv_hash, || {
                runner.deferrable(|| {
                    let stages = strata_gpu::graphics::GraphicsStages::Classic {
                        vs,
                        hs: entry.hull.as_deref(),
                        ds: entry.domain.as_deref(),
                        gs: entry
                            .geometry
                            .as_deref()
                            .or(rect_gs.as_deref().map(Vec::as_slice)),
                        ps: &entry.spirv,
                    };
                    if let Some(ind) = indirect {
                        runner.draw_attachment_slots_indirect(
                            stages,
                            push,
                            ind,
                            &targets,
                            depth,
                            index,
                            &bindings,
                            &state,
                            want_query.then_some(&mut st.query_acc),
                        )
                    } else {
                        runner.draw_attachment_slots(
                            stages,
                            push,
                            Some(draw_args),
                            None,
                            &targets,
                            depth,
                            index,
                            &bindings,
                            &state,
                            want_query.then_some(&mut st.query_acc),
                        )
                    }
                })
            });
            if let Some(buf) = scratch_ib {
                runner.free_bda_buffer(buf);
            }
            match draw_res {
                Ok(()) => {
                    if let Some(ref tag) = trace_draw_tag.as_ref().or(video_tag.as_ref())
                        && let Some(Some(img)) = targets.first()
                    {
                        let _ = runner.flush_batch();
                        let byte_len = (img.width as usize)
                            .saturating_mul(img.height as usize)
                            .saturating_mul(4);
                        if byte_len > 0
                            && let Ok(pix) = runner.read_image(img, byte_len)
                        {
                            let nz = pix.chunks_exact(4).filter(|c| *c != [0, 0, 0, 0]).count();
                            let max_b = pix.iter().copied().max().unwrap_or(0);
                            let mid = ((img.height / 2) as usize * img.width as usize
                                + (img.width / 2) as usize)
                                * 4;
                            let center = pix.get(mid..mid + 4).unwrap_or(&[]);
                            crate::crash::log_line(&format!(
                                "TRACE_RT_PIXELS[{tag}] nonzero={nz} max={max_b} center_rgba={center:?}"
                            ));
                        }
                    }
                    if video_tag.is_some() {
                        let mut line = String::from("[TRACE_BINK] video draw inputs (GPU copies):");
                        for w in &video_words {
                            let d = strata_shader::descriptor::ImageDescriptor::decode(*w);
                            match textures.image(w) {
                                Some(img) => {
                                    let bpp = if d.width <= 1 { 4 } else { 1 };
                                    let len = (img.width as usize) * (img.height as usize) * bpp;
                                    let got = runner.read_image(img, len);
                                    match got {
                                        Ok(pix) => {
                                            let sum: u64 =
                                                pix.iter().step_by(97).map(|&b| u64::from(b)).sum();
                                            let n = pix.len().div_ceil(97).max(1) as u64;
                                            line += &format!(
                                                " {:#x} {}x{} {:?}: mean {:.1} first {:?};",
                                                d.base_address,
                                                img.width,
                                                img.height,
                                                img.format,
                                                sum as f64 / n as f64,
                                                &pix[..pix.len().min(8)]
                                            );
                                        }
                                        Err(e) => {
                                            line +=
                                                &format!(" {:#x}: read failed {e};", d.base_address)
                                        }
                                    }
                                }
                                None => line += &format!(" {:#x}: no GPU copy;", d.base_address),
                            }
                        }
                        crate::crash::log_line(&line);
                    }
                    true
                }
                Err(e) => {
                    crate::crash::log_line(&format!(
                        "draw failed: {e}{}",
                        video_tag.map(|t| format!(" ({t})")).unwrap_or_default()
                    ));
                    false
                }
            }
        };
        if let Some(ms) = st.query_acc.gpu_ms {
            strata_gpu::perf::graphics_gpu_ns((ms * 1_000_000.0) as u64);
        }
        if probed {
            draw_stats::log("draw", entry, &st.query_acc, ok);
            st.query_acc.capture_occlusion = false;
            st.query_acc.capture_pipeline_stats = false;
        }
        for t in colors.iter().flatten().chain(&writes) {
            if let Err(e) =
                textures.write_back_later(runner, *t, None, &write, &read_for_write_back)
            {
                crate::crash::log_line(&format!("render target write-back: {e}"));
            }
        }
        if use_depth
            && let (Some(d), Some(f)) = (st.depth, depth_fmt)
            && state.depth_write_enable
            && let Err(e) =
                textures.write_back_later(runner, d, Some(f), &write, &read_for_write_back)
        {
            crate::crash::log_line(&format!("depth target write-back: {e}"));
        }
        ok
    }

    /// Runs one mesh/amplification draw (`DispatchMesh`) via `VK_EXT_mesh_shader`.
    fn run_mesh(
        &self,
        runner: &ComputeRunner,
        entry: &PipelineEntry,
        sgprs: &[u32; 32],
        ms_sgprs: &StageSgprs,
        groups: [u32; 3],
        st: &mut DrawState,
    ) -> bool {
        self.run_mesh_inner(runner, entry, sgprs, ms_sgprs, groups, None, st)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mesh_inner(
        &self,
        runner: &ComputeRunner,
        entry: &PipelineEntry,
        sgprs: &[u32; 32],
        ms_sgprs: &StageSgprs,
        groups: [u32; 3],
        indirect_emu: Option<(ash::vk::Buffer, u64, u32)>,
        st: &mut DrawState,
    ) -> bool {
        let _gpu_label = strata_gpu::gpu_times::label(4, entry.spirv_hash);
        let emulate = !runner.mesh_shader;
        if emulate {
            if entry.mesh_emu.is_none() {
                self.log_once("DispatchMesh: host GPU does not expose VK_EXT_mesh_shader");
                return false;
            }
            if let Some(emu) = &entry.mesh_emu
                && crate::hang_guard::spirv_skipped(emu.compute_hash, !runner.ray_query)
            {
                static SEEN_SKIP_MESH: std::sync::OnceLock<
                    std::sync::Mutex<std::collections::HashSet<u64>>,
                > = std::sync::OnceLock::new();
                if SEEN_SKIP_MESH
                    .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(emu.compute_hash)
                {
                    crate::crash::log_line(&format!(
                        "SPIRV_SKIP_MESH hash={:#018x}",
                        emu.compute_hash
                    ));
                }
                self.log_once(
                    "hang guard: skipped hanging emulated mesh compute SPIR-V on non-RT GPU",
                );
                return false;
            }
        } else if entry.mesh.is_none() {
            return false;
        }
        let cap = crate::indirect_guard::IndirectGuardLimits::default().max_total_groups;
        if !emulate {
            let (axes, total) = runner.mesh_group_limits[usize::from(entry.task.is_some())];
            if !groups_fit(groups, axes, u64::from(total).min(cap)) {
                self.log_once(
                    "DispatchMesh skipped: workgroup count exceeds device or safety limit",
                );
                return false;
            }
        }
        // Native mesh: the mesh and task programs read their own values
        // where their reads were moved (none for the emulation).
        let Some(push) = self.geo_block(runner, entry, sgprs, ms_sgprs) else {
            return false;
        };
        let push = push.as_slice();
        let mem = TitleMemory {
            uma: self.uma.as_deref(),
            runner: Some(runner),
        };
        let read = |a: u64, n: usize| mem.read(a, n);
        let read_for_write_back = |a: u64, n: usize| mem.read_for_write_back(a, n);
        let write = |a: u64, b: &[u8]| mem.write(a, b);
        let colors = st.colors.clone();
        let depth_fmt = st.depth.map(|d| {
            let raw = crate::d3d12_types::trailer(&d).map_or(0, |t| t.1);
            if raw == 0 {
                ash::vk::Format::D32_SFLOAT
            } else {
                ash::vk::Format::from_raw(raw)
            }
        });
        let mut textures = self.textures.lock().unwrap();
        if !Self::prepare_shader_memory(runner, &mut textures, entry) {
            return false;
        }
        let t_bind = std::time::Instant::now();
        let (bindings, writes) = match bind_images_staged(
            entry,
            sgprs,
            Some((entry.ms_image_count, ms_sgprs)),
            &mut textures,
            runner,
            &mem,
        ) {
            Ok(x) => {
                list_timing::add_bind(t_bind.elapsed().as_micros() as u64);
                x
            }
            Err(why) => {
                crate::crash::log_line(&format!("mesh draw skipped: {why}"));
                return false;
            }
        };
        for w in colors.iter().flatten() {
            if let Err(e) = textures.color_target(runner, *w, &read) {
                crate::crash::log_line(&format!("mesh draw skipped: render target: {e}"));
                return false;
            }
        }
        if let (Some(d), Some(f)) = (st.depth, depth_fmt)
            && let Err(e) = textures.depth_target(runner, d, f, &read)
        {
            crate::crash::log_line(&format!("mesh draw skipped: depth target: {e}"));
            return false;
        }
        let mut state = entry.gfx.clone().unwrap_or_default();
        state.viewport = st.viewport;
        if st.extra_viewports.is_empty() {
            state.extra_viewports.clear();
        } else {
            state.extra_viewports = st.extra_viewports.clone();
        }
        state.scissor = st.scissor.map(|[l, t, r, b]| ash::vk::Rect2D {
            offset: ash::vk::Offset2D {
                x: l.max(0),
                y: t.max(0),
            },
            extent: ash::vk::Extent2D {
                width: (r - l.max(0)).max(0) as u32,
                height: (b - t.max(0)).max(0) as u32,
            },
        });
        if st.extra_scissors.is_empty() {
            state.extra_scissors.clear();
        } else {
            state.extra_scissors = st
                .extra_scissors
                .iter()
                .map(|&[l, t, r, b]| ash::vk::Rect2D {
                    offset: ash::vk::Offset2D {
                        x: l.max(0),
                        y: t.max(0),
                    },
                    extent: ash::vk::Extent2D {
                        width: (r - l.max(0)).max(0) as u32,
                        height: (b - t.max(0)).max(0) as u32,
                    },
                })
                .collect();
        }
        state.stencil_reference = st.stencil_ref;
        state.stencil_reference_back = st.stencil_ref_back;
        state.blend_constants = st.blend_factor;
        apply_list_depth_stencil(&mut state, st);
        self.report_unexecuted_state(st);
        state.shading_rate = st.shading_rate;
        state.shading_rate_combiners = st.shading_rate_combiners;
        // Diagnostic (STRATA_MESH_EMU_OPEN=1): no culling, depth test,
        // depth bounds or stencil test on mesh draws, to tell rejected
        // geometry from none.
        static MESH_OPEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *MESH_OPEN
            .get_or_init(|| crate::envx::var("STRATA_MESH_EMU_OPEN").is_ok_and(|v| v == "1"))
        {
            state.cull_mode = ash::vk::CullModeFlags::NONE;
            state.depth_test_enable = false;
            state.depth_bounds_test_enable = false;
            state.stencil_test_enable = false;
        }
        st.query_acc.capture_time = strata_gpu::perf::enabled();
        st.query_acc.gpu_ms = None;
        let fast_q = fast_queries();
        let want_query = (!fast_q
            && (st.active_occlusion_query.is_some() || st.active_stats_query.is_some()))
            || st.query_acc.capture_time;
        if want_query {
            st.query_acc.capture_occlusion = !fast_q && st.active_occlusion_query.is_some();
            st.query_acc.capture_pipeline_stats = !fast_q && st.active_stats_query.is_some();
        } else {
            st.query_acc.capture_occlusion = false;
            st.query_acc.capture_pipeline_stats = false;
        }
        // A sampled draw's counters (`STRATA_DRAW_STATS`), only where the
        // title has no query open.
        let probed = st.active_occlusion_query.is_none()
            && st.active_stats_query.is_none()
            && draw_stats::pick(entry.spirv_hash, true);
        let want_query = if probed {
            st.query_acc.capture_occlusion = true;
            st.query_acc.capture_pipeline_stats = true;
            st.query_acc.samples_passed = 0;
            st.query_acc.pipeline_stats = [0; 11];
            st.query_acc.left_out = false;
            true
        } else {
            want_query
        };
        // `STRATA_MESH_PROBE_AB=1`: every second sampled mesh draw runs with
        // cull, depth and stencil off, so one run tells a fixed-function
        // rejection (samples only when open) from geometry or a pixel
        // shader that never writes (no samples either way).
        let ab_open = probed && {
            static AB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            *AB.get_or_init(|| {
                crate::envx::var("STRATA_MESH_PROBE_AB").is_ok_and(|v| v.trim() == "1")
            }) && N.fetch_add(1, Ordering::Relaxed) % 2 == 1
        };
        if ab_open {
            state.cull_mode = ash::vk::CullModeFlags::NONE;
            state.depth_test_enable = false;
            state.depth_write_enable = false;
            state.depth_bounds_test_enable = false;
            state.stencil_test_enable = false;
        }
        let ok = {
            let targets: Vec<_> = colors
                .iter()
                .map(|slot| slot.as_ref().and_then(|w| textures.image(w)))
                .collect();
            let depth = match (st.depth, depth_fmt) {
                (Some(d), Some(f)) => textures.depth_image(&d, f),
                _ => None,
            };
            if emulate {
                let Some(emu) = &entry.mesh_emu else {
                    return false;
                };
                let vert_stride = u64::from(1 + emu.param_locations.len() as u32) * 16;
                let per_group_idx = u64::from(emu.max_primitives) * 12;
                let per_group_vert = u64::from(emu.max_vertices) * vert_stride;
                let per_group_total = per_group_idx + per_group_vert;
                if per_group_total == 0 {
                    return false;
                }
                let max_groups_cap = (((32u64 << 20) - strata_shader::geometry::EMU_DUMP_BYTES)
                    / per_group_total)
                    .max(1);
                let (emu_groups, total_groups) = if let Some((_, _, cap)) = indirect_emu {
                    let g = u64::from(cap).min(max_groups_cap);
                    ([g as u32, 1, 1], g)
                } else {
                    let mut emu_groups = groups;
                    let mut total_groups = u64::from(emu_groups[0])
                        * u64::from(emu_groups[1])
                        * u64::from(emu_groups[2]);
                    if total_groups > max_groups_cap {
                        if emu_groups[1] == 1 && emu_groups[2] == 1 {
                            emu_groups[0] = max_groups_cap as u32;
                            total_groups = max_groups_cap;
                        } else {
                            return false;
                        }
                    }
                    (emu_groups, total_groups)
                };
                let idx_bytes = (total_groups * per_group_idx).next_multiple_of(16);
                let vert_bytes = total_groups * per_group_vert;
                let dump_bytes = strata_shader::geometry::EMU_DUMP_BYTES;
                let (idx_buf, idx_off, idx_bda) = if let Some(vram) =
                    self.mesh_scratch(runner, idx_bytes + vert_bytes + dump_bytes)
                {
                    vram
                } else {
                    let Some((buf_va, idx_bda)) =
                        self.scratch(runner, idx_bytes + vert_bytes + dump_bytes)
                    else {
                        return false;
                    };
                    let Some((idx_buf, idx_off, _)) = self
                        .uma
                        .as_deref()
                        .and_then(|u| u.lock().unwrap().buffer_at(buf_va))
                    else {
                        return false;
                    };
                    (idx_buf, idx_off, idx_bda)
                };
                let vert_bda = idx_bda + idx_bytes;
                let dump_bda = vert_bda + vert_bytes;
                draw_stats::MESH_SCRATCH.set(Some((
                    idx_buf,
                    idx_off,
                    idx_bytes,
                    vert_stride,
                    emu.max_primitives,
                )));
                if runner
                    .deferrable(|| runner.fill_buffer(idx_buf, idx_off, idx_bytes, 0))
                    .is_err()
                {
                    return false;
                }
                runner.mark_compute_barrier_needed();
                emu_collision_check(entry, sgprs);
                // The draw's block: the pixel shader's SGPRs. The emulation's
                // compute pass runs the mesh program, which reads its own
                // (`ms_sgprs`, placed by its own root layout); the same
                // emulation words follow both.
                // The emulation's values go in words the stage reading them
                // was given when the PSO was made (32..=39 on a wide block,
                // else free title words), or the compute pass's in a
                // per-draw buffer.
                let values = [
                    vert_bda as u32,
                    (vert_bda >> 32) as u32,
                    idx_bda as u32,
                    (idx_bda >> 32) as u32,
                    emu_groups[0],
                    dump_bda as u32,
                    (dump_bda >> 32) as u32,
                    emu_groups[1],
                ];
                let mut emu_push = PushBlock::new(sgprs);
                if let Some(buf) = &entry.ps_buffer
                    && self.put_buffer(runner, &mut emu_push, buf, sgprs).is_none()
                {
                    return false;
                }
                for (&w, &v) in emu.vs_words.iter().zip(&values) {
                    emu_push.put(w, v);
                }
                let mut emu_push_ms = PushBlock::new(&ms_sgprs.sgprs);
                match emu.compute_words {
                    EmuWords::Push(words) => {
                        for (&w, &v) in words.iter().zip(&values) {
                            emu_push_ms.put(w, v);
                        }
                    }
                    EmuWords::Buffer(ptr) => {
                        let Some(bda) = self.push_buffer(runner, &values) else {
                            return false;
                        };
                        emu_push_ms.put(ptr[0], bda as u32);
                        emu_push_ms.put(ptr[1], (bda >> 32) as u32);
                    }
                }
                let (emu_push, emu_push_ms) = (emu_push.as_slice(), emu_push_ms.as_slice());
                if let Some((ind_buf, ind_off, _)) = indirect_emu {
                    if runner
                        .deferrable(|| {
                            runner.dispatch_spirv_indirect_bound(
                                emu.compute_hash,
                                &emu.compute,
                                emu_push_ms,
                                &bindings,
                                ind_buf,
                                ind_off,
                                1,
                                36,
                            )
                        })
                        .is_err()
                    {
                        return false;
                    }
                    runner.mark_compute_barrier_needed();
                    state.topology = ash::vk::PrimitiveTopology::TRIANGLE_LIST;
                    runner
                        .with_stage_hashes(emu.vertex_hash, entry.spirv_hash, || {
                            runner.deferrable(|| {
                                runner.draw_attachment_slots_indirect(
                                    strata_gpu::graphics::GraphicsStages::Classic {
                                        vs: &emu.vertex,
                                        hs: None,
                                        ds: None,
                                        gs: None,
                                        ps: &entry.spirv,
                                    },
                                    emu_push,
                                    strata_gpu::graphics::IndirectDrawArgs {
                                        buffer: ind_buf,
                                        offset: ind_off + 16,
                                        draw_count: 1,
                                        stride: 20,
                                        count_buffer: None,
                                        mesh_tasks: false,
                                    },
                                    &targets,
                                    depth,
                                    Some(strata_gpu::graphics::IndexBufferBinding {
                                        buffer: idx_buf,
                                        offset: idx_off,
                                        index_type: ash::vk::IndexType::UINT32,
                                        vertex_offset: 0,
                                    }),
                                    &bindings,
                                    &state,
                                    want_query.then_some(&mut st.query_acc),
                                )
                            })
                        })
                        .is_ok()
                } else {
                    let pairs = [(emu_push_ms, emu_groups)];
                    if runner
                        .deferrable(|| {
                            runner.dispatch_spirv_bound_batch(
                                emu.compute_hash,
                                &emu.compute,
                                &pairs,
                                &bindings,
                            )
                        })
                        .is_err()
                    {
                        return false;
                    }
                    runner.mark_compute_barrier_needed();
                    let index_count = (total_groups as u32).saturating_mul(emu.max_primitives * 3);
                    state.topology = ash::vk::PrimitiveTopology::TRIANGLE_LIST;
                    runner
                        .with_stage_hashes(emu.vertex_hash, entry.spirv_hash, || {
                            runner.deferrable(|| {
                                runner.draw_attachment_slots(
                                    strata_gpu::graphics::GraphicsStages::Classic {
                                        vs: &emu.vertex,
                                        hs: None,
                                        ds: None,
                                        gs: None,
                                        ps: &entry.spirv,
                                    },
                                    emu_push,
                                    Some(strata_gpu::graphics::DrawArgs {
                                        vertex_count: index_count,
                                        instance_count: 1,
                                        first_vertex: 0,
                                        first_instance: 0,
                                    }),
                                    None,
                                    &targets,
                                    depth,
                                    Some(strata_gpu::graphics::IndexBufferBinding {
                                        buffer: idx_buf,
                                        offset: idx_off,
                                        index_type: ash::vk::IndexType::UINT32,
                                        vertex_offset: 0,
                                    }),
                                    &bindings,
                                    &state,
                                    want_query.then_some(&mut st.query_acc),
                                )
                            })
                        })
                        .is_ok()
                }
            } else {
                let Some(mesh) = &entry.mesh else {
                    return false;
                };
                runner
                    .with_stage_hashes(entry.vertex_hash, entry.spirv_hash, || {
                        runner.deferrable(|| {
                            runner.draw_attachment_slots(
                                strata_gpu::graphics::GraphicsStages::Mesh {
                                    task: entry.task.as_deref(),
                                    mesh,
                                    ps: &entry.spirv,
                                },
                                push,
                                None,
                                Some(groups),
                                &targets,
                                depth,
                                None,
                                &bindings,
                                &state,
                                want_query.then_some(&mut st.query_acc),
                            )
                        })
                    })
                    .is_ok()
            }
        };
        if let Some(ms) = st.query_acc.gpu_ms {
            strata_gpu::perf::graphics_gpu_ns((ms * 1_000_000.0) as u64);
        }
        if probed && st.query_acc.left_out {
            draw_stats::log("mesh draw", entry, &st.query_acc, ok);
            draw_stats::MESH_SCRATCH.take();
            st.query_acc.capture_occlusion = false;
            st.query_acc.capture_pipeline_stats = false;
        } else if probed {
            draw_stats::log("mesh draw", entry, &st.query_acc, ok);
            crate::crash::log_line(&format!(
                "draw stats: mesh state{} depth test {} write {} op {:?} fmt {:?} bound {}, cull {:?} front {:?}, viewport {:?} scissor {:?}, stencil {} ref {} (pso refs {:?}) front [{}] back [{}], depth bounds {} (pso {:?}) {}..{}, targets {} (bound {}), blend {:?}",
                if ab_open { " (A/B open)" } else { "" },
                state.depth_test_enable,
                state.depth_write_enable,
                state.depth_compare_op,
                state.depth_format,
                st.depth.is_some(),
                state.cull_mode,
                state.front_face,
                state.viewport,
                state.scissor,
                state.stencil_test_enable,
                state.stencil_reference,
                state.pso_stencil_refs,
                stencil_face_text(&state.stencil_front),
                stencil_face_text(&state.stencil_back),
                state.depth_bounds_test_enable,
                state.pso_depth_bounds,
                state.min_depth_bounds,
                state.max_depth_bounds,
                colors.len(),
                colors.iter().filter(|c| c.is_some()).count(),
                state.blend_attachments.first().map(|b| b.color_write_mask),
            ));
            let positions = draw_stats::log_mesh(runner, &mem, indirect_emu.is_some(), groups);
            if let (Some(d), Some(f)) = (st.depth, depth_fmt)
                && let Some(img) = textures.depth_image(&d, f)
            {
                draw_stats::depth_check(runner, img, &state, &positions);
            }
            // The sampled mesh draw's own first target after it: are its
            // pixels there (run G126: samples ~0 from on-screen triangles)?
            if let Some(w) = colors.first().and_then(|s| s.as_ref())
                && let Some(img) = textures.image(w)
            {
                let _ = runner.flush_batch();
                let len = (img.width as usize)
                    .saturating_mul(img.height as usize)
                    .saturating_mul(4);
                if len > 0
                    && let Ok(pix) = runner.read_image(img, len)
                {
                    let nz = pix.chunks_exact(4).filter(|c| *c != [0, 0, 0, 0]).count();
                    crate::crash::log_line(&format!(
                        "draw stats: mesh target {:#x} {}x{} {:?}: nonzero {nz}/{}",
                        strata_shader::descriptor::ImageDescriptor::decode(*w).base_address,
                        img.width,
                        img.height,
                        img.format,
                        len / 4
                    ));
                }
            }
            st.query_acc.capture_occlusion = false;
            st.query_acc.capture_pipeline_stats = false;
        }
        for t in colors.iter().flatten().chain(&writes) {
            if let Err(e) =
                textures.write_back_later(runner, *t, None, &write, &read_for_write_back)
            {
                crate::crash::log_line(&format!("mesh render target write-back: {e}"));
            }
        }
        if let (Some(d), Some(f)) = (st.depth, depth_fmt)
            && state.depth_write_enable
            && let Err(e) =
                textures.write_back_later(runner, d, Some(f), &write, &read_for_write_back)
        {
            crate::crash::log_line(&format!("mesh depth target write-back: {e}"));
        }
        ok
    }

    /// Executes one closed command list's thin commands, in order.
    pub fn execute_thin(&self, list: &ThinCommandList) {
        let _replay = self.replay_guard.lock().unwrap_or_else(|e| e.into_inner());
        self.execute_thin_locked(list);
    }

    /// Replay one list with queued uploads under the same device-wide guard.
    pub(crate) fn execute_prepared_thin(&self, list: &ThinCommandList) {
        let _replay = self.replay_guard.lock().unwrap_or_else(|e| e.into_inner());
        self.prepare_submission();
        self.execute_thin_locked(list);
    }

    fn execute_thin_locked(&self, list: &ThinCommandList) {
        self.execute_thin_locked_with(list, true);
    }

    fn execute_thin_locked_with(&self, list: &ThinCommandList, settle_at_end: bool) {
        if let Some((frame, dir)) = present_target::take_probe_request()
            && let Some(runner) = self.gpu_runner.as_deref()
        {
            let _ = runner.flush_batch();
            present_target::probe_targets(runner, &self.textures, &dir, frame);
        }
        resolve_bound_pipelines([list]);
        if strata_gpu::batch::enabled() && self.execute_parallel(std::slice::from_ref(list)) {
            return;
        }
        let _mapped = MappedScope::enter();
        crate::frame_capture::record(list);
        self.submitted_lists.fetch_add(1, Ordering::Relaxed);
        self.submitted_commands
            .fetch_add(list.commands().len() as u32, Ordering::Relaxed);
        self.hoisted_clamps
            .fetch_add(list.hoisted_clamps.len() as u32, Ordering::Relaxed);
        let Some(runner) = &self.gpu_runner else {
            return;
        };
        let trace_list = trace_draws_enabled()
            .then(|| {
                static LIST_TRACE_COUNT: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                let n = LIST_TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (n < 25).then_some((n, std::time::Instant::now(), list.commands().len()))
            })
            .flatten();
        // 0. The title's CPU writes since the last list reach the mirrors.
        let t_sync = std::time::Instant::now();
        if let Some(uma) = &self.uma
            && let Ok(stats) = uma.lock().unwrap().sync_mirrors(runner)
        {
            self.synced_bytes.fetch_add(stats.bytes, Ordering::Relaxed);
        }
        let sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;

        // 1. Batched pre-pass for all hoisted indirect draw clamps (single GPU dispatch)
        if !list.hoisted_clamps.is_empty() {
            let count = list.hoisted_clamps.len();
            if let Ok(mut entries_buf) = runner.alloc_bda_buffer((count * 16) as u64) {
                unsafe {
                    let dst = entries_buf.as_mut_slice::<u32>(count * 4);
                    for (i, &(bda, max_c, max_i)) in list.hoisted_clamps.iter().enumerate() {
                        dst[i * 4] = bda as u32;
                        dst[i * 4 + 1] = (bda >> 32) as u32;
                        dst[i * 4 + 2] = max_c;
                        dst[i * 4 + 3] = max_i;
                    }
                }
                let mut pc = Vec::with_capacity(16);
                pc.extend_from_slice(&entries_buf.bda.to_le_bytes());
                pc.extend_from_slice(&(count as u32).to_le_bytes());
                pc.extend_from_slice(&0u32.to_le_bytes());
                let clamp_words: Vec<u32> = CLAMP_INDIRECT_SPV
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let groups = (count as u32).div_ceil(64);
                let _ =
                    runner.deferrable(|| runner.dispatch_spirv(&clamp_words, &pc, [groups, 1, 1]));
                runner.free_bda_buffer(entries_buf);
            }
        }

        // 2. Replay the list.
        let mem = TitleMemory {
            uma: self.uma.as_deref(),
            runner: Some(runner),
        };
        let mut active_pso: Option<PipelineKey> = None;
        let mut shadow = [0u32; 256];
        let mut st = DrawState::default();
        let trace_list_idx = self.submitted_lists.load(Ordering::Relaxed);
        struct SlowCmdGuard<'a> {
            start: std::time::Instant,
            list_idx: u32,
            cmd: &'a ThinCommand,
        }
        impl Drop for SlowCmdGuard<'_> {
            fn drop(&mut self) {
                let ms = self.start.elapsed().as_secs_f64() * 1000.0;
                if ms > 5.0 {
                    static SLOW_CMD_COUNT: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    let k = SLOW_CMD_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k < 20 {
                        crate::crash::log_line(&format!(
                            "TRACE_SLOW_CMD[{k}] list={} ms={ms:.2} cmd={:?}",
                            self.list_idx, self.cmd
                        ));
                    }
                }
            }
        }
        crate::thunks::flush_phys_section_imports();
        let t_replay = std::time::Instant::now();
        // Draws and dispatches go to the GPU together (`STRATA_BATCH_SUBMIT`).
        let batch = runner.open_batch();
        if !runner.batch_pending() {
            batch_raw_writes::clear();
        }
        for cmd in list.commands() {
            let _slow_guard = trace_draws_enabled().then(|| SlowCmdGuard {
                start: std::time::Instant::now(),
                list_idx: trace_list_idx,
                cmd,
            });
            if !stays_on_gpu(cmd) {
                let t_brk = std::time::Instant::now();
                let ok = self.settle_list_work(runner);
                list_timing::add_break(t_brk.elapsed().as_micros() as u64);
                if !ok {
                    break;
                }
            }
            let cmd_kind: u8 = match cmd {
                ThinCommand::DrawInstanced { .. }
                | ThinCommand::DrawIndexedInstanced { .. }
                | ThinCommand::DrawIndirect { .. }
                | ThinCommand::DispatchMesh { .. } => 0,
                ThinCommand::Dispatch { .. } | ThinCommand::DispatchIndirect { .. } => 1,
                ThinCommand::ExecuteIndirect { layout, .. } => {
                    if layout.args.iter().any(|a| {
                        matches!(
                            a,
                            strata_gpu::thin_list::IndirectArg::Draw
                                | strata_gpu::thin_list::IndirectArg::DrawIndexed
                                | strata_gpu::thin_list::IndirectArg::DispatchMesh
                        )
                    }) {
                        0
                    } else {
                        1
                    }
                }
                _ => 2,
            };
            let t_cmd = std::time::Instant::now();
            struct CmdTimer(u8, std::time::Instant);
            impl Drop for CmdTimer {
                fn drop(&mut self) {
                    list_timing::add_cmd(self.0, self.1.elapsed().as_micros() as u64);
                }
            }
            let _cmd_timer = CmdTimer(cmd_kind, t_cmd);
            // The title's barriers queued since the last GPU work go in
            // before this one (they were recorded only at the list's end:
            // work after a barrier ran alongside the work before it).
            if matches!(
                cmd,
                ThinCommand::Dispatch { .. }
                    | ThinCommand::DispatchIndirect { .. }
                    | ThinCommand::DrawInstanced { .. }
                    | ThinCommand::DrawIndexedInstanced { .. }
                    | ThinCommand::DrawIndirect { .. }
                    | ThinCommand::ExecuteIndirect { .. }
                    | ThinCommand::DispatchMesh { .. }
                    | ThinCommand::CopyBufferRegion { .. }
                    | ThinCommand::CopyMemory { .. }
                    | ThinCommand::FillMemory { .. }
                    | ThinCommand::CopyTexture(_)
                    | ThinCommand::ClearImage { .. }
            ) {
                let _ = runner.flush_barriers();
            }
            let _gpu_cmd_label = strata_gpu::gpu_times::label_command(
                || {
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    std::mem::discriminant(cmd).hash(&mut h);
                    h.finish()
                },
                || {
                    let d = format!("{cmd:?}");
                    d.split(|c: char| !c.is_alphanumeric())
                        .next()
                        .unwrap_or("?")
                        .to_string()
                },
            );
            match cmd {
                // Left out by the hang guard: its draws and dispatches are not run.
                ThinCommand::BindPipeline(k) => {
                    active_pso = (!crate::hang_guard::bind(k.0)).then_some(*k);
                }
                ThinCommand::PushUserSgprs { offset_dw, values } => {
                    for (i, &v) in values.iter().enumerate() {
                        let idx = (*offset_dw as usize) + i;
                        if idx < shadow.len() {
                            shadow[idx] = v;
                        }
                    }
                }
                ThinCommand::Dispatch {
                    x,
                    y,
                    z,
                    is_thread_count,
                } => {
                    let gpu_pred = self.gpu_predicate(runner, &st);
                    if gpu_pred.is_none() && self.predicated(&mem, runner, &st) {
                        continue;
                    }
                    let groups = if *is_thread_count {
                        // Console DispatchX with USE_THREAD_DIMENSIONS (0x20):
                        // convert thread counts into whole workgroups.
                        [(*x).div_ceil(64).max(1), (*y).max(1), (*z).max(1)]
                    } else {
                        [*x, *y, *z]
                    };
                    if !direct_groups_ok(groups, active_pso) {
                        continue;
                    }
                    let Some(sgprs) = self.push_sgprs(runner, &shadow, &st) else {
                        continue;
                    };
                    let pipes = self.pipelines.lock().unwrap();
                    if let Some(entry) = active_pso.and_then(|k| pipes.get(&k)) {
                        let sgprs = remap_sgprs(
                            sgprs,
                            &shadow,
                            &st,
                            &entry.user_data_remap,
                            self.uma.as_deref(),
                        );
                        if runner.with_predicate(gpu_pred, || {
                            self.run_dispatch(runner, entry, &sgprs, groups)
                        }) {
                            self.executed_gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                ThinCommand::SetRenderTargets(r) => {
                    st.explicit_no_targets = false;
                    st.legacy_rts = r.clone();
                    st.colors.clear();
                    st.depth = None;
                }
                ThinCommand::BindTargets { colors, depth } => {
                    st.explicit_no_targets = colors.is_empty() && depth.is_none();
                    st.colors = colors.clone();
                    st.depth = *depth;
                    st.legacy_rts.clear();
                }
                ThinCommand::DrawInstanced {
                    vertex_count,
                    instance_count,
                    start_vertex,
                    start_instance,
                } => {
                    let args = DrawArgs {
                        vertex_count: *vertex_count,
                        instance_count: *instance_count,
                        first_vertex: *start_vertex,
                        first_instance: *start_instance,
                    };
                    self.draw(runner, &mem, active_pso, &shadow, &mut st, args, None);
                }
                ThinCommand::DrawIndexedInstanced {
                    index_count,
                    instance_count,
                    start_index,
                    base_vertex,
                    start_instance,
                } => {
                    let args = DrawArgs {
                        vertex_count: *index_count,
                        instance_count: *instance_count,
                        first_vertex: *start_index,
                        first_instance: *start_instance,
                    };
                    self.draw(
                        runner,
                        &mem,
                        active_pso,
                        &shadow,
                        &mut st,
                        args,
                        Some(*base_vertex),
                    );
                }
                ThinCommand::DrawIndirect { args_bda, .. } => {
                    let gpu_pred = self.gpu_predicate(runner, &st);
                    if gpu_pred.is_none() && self.predicated(&mem, runner, &st) {
                        continue;
                    }
                    if let Some((buffer, offset, stride)) =
                        self.gpu_clamp_indirect(runner, *args_bda, 16, 1, 1, 0, [0, 0])
                    {
                        self.draw_indirect(
                            runner,
                            &mem,
                            active_pso,
                            &shadow,
                            &mut st,
                            strata_gpu::graphics::IndirectDrawArgs {
                                buffer,
                                offset,
                                draw_count: 1,
                                stride,
                                count_buffer: None,
                                mesh_tasks: false,
                            },
                            false,
                        );
                    } else if {
                        list_timing::add_pcr_site(1);
                        self.prepare_cpu_read(&mem, runner, *args_bda, 16)
                    } && let Some(a) = mem.dwords(*args_bda, 4)
                        && indirect_draw_ok(a[0], a[1])
                    {
                        let args = DrawArgs {
                            vertex_count: a[0],
                            instance_count: a[1],
                            first_vertex: a[2],
                            first_instance: a[3],
                        };
                        self.draw(runner, &mem, active_pso, &shadow, &mut st, args, None);
                    }
                }
                ThinCommand::DispatchIndirect { args_va } => {
                    let gpu_pred = self.gpu_predicate(runner, &st);
                    if gpu_pred.is_none() && self.predicated(&mem, runner, &st) {
                        continue;
                    }
                    if let Some((buffer, offset, stride)) =
                        self.gpu_clamp_indirect(runner, *args_va, 12, 1, 0, 0, [0, 0])
                    {
                        let Some(sgprs) = self.push_sgprs(runner, &shadow, &st) else {
                            continue;
                        };
                        let pipes = self.pipelines.lock().unwrap();
                        if let Some(entry) = active_pso.and_then(|k| pipes.get(&k)) {
                            if strata_gpu::gpu_times::enabled() {
                                static SEEN: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);
                                let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                                let n = g
                                    .get_or_insert_with(HashMap::new)
                                    .entry(entry.spirv_hash)
                                    .or_insert(0);
                                *n += 1;
                                if *n <= 3 {
                                    crate::crash::log_line(&format!(
                                        "indirect dispatch (single) {:016x}: groups {:?}",
                                        entry.spirv_hash,
                                        mem.dwords(*args_va, 3)
                                    ));
                                }
                            }
                            let sgprs = remap_sgprs(
                                sgprs,
                                &shadow,
                                &st,
                                &entry.user_data_remap,
                                self.uma.as_deref(),
                            );
                            draw_stats::note_cull_args(entry.spirv_hash, *args_va, 1, mem.dwords(*args_va, 3));
                            if runner.with_predicate(gpu_pred, || {
                                self.run_dispatch_indirect(
                                    runner,
                                    entry,
                                    &sgprs,
                                    buffer,
                                    offset,
                                    1,
                                    u64::from(stride),
                                    self.args_host_ptr(*args_va),
                                    (*args_va, 0),
                                )
                            }) {
                                self.executed_gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        continue;
                    }
                    list_timing::add_pcr_site(2);
                    if !self.prepare_cpu_read(&mem, runner, *args_va, 12) {
                        continue;
                    }
                    let groups = mem
                        .dwords(*args_va, 3)
                        .and_then(|words| <[u32; 3]>::try_from(words).ok())
                        .filter(|g| direct_groups_ok(*g, active_pso));
                    let Some(sgprs) = self.push_sgprs(runner, &shadow, &st) else {
                        continue;
                    };
                    let pipes = self.pipelines.lock().unwrap();
                    if let (Some(g), Some(entry)) = (groups, active_pso.and_then(|k| pipes.get(&k)))
                    {
                        let sgprs = remap_sgprs(
                            sgprs,
                            &shadow,
                            &st,
                            &entry.user_data_remap,
                            self.uma.as_deref(),
                        );
                        if self.run_dispatch(runner, entry, &sgprs, g) {
                            self.executed_gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                // Shader-written data the title's CPU code reads (e.g. ocean
                // height maps its physics samples) goes back to title memory.
                ThinCommand::ReadbackTexture {
                    console_va,
                    byte_len,
                } => {
                    if self.late_wb_len.load(Ordering::Acquire) != 0
                        && let Err(e) = mem.flush_image_alias(
                            runner,
                            &mut self.textures.lock().unwrap(),
                            *console_va,
                            *byte_len,
                        )
                    {
                        crate::crash::log_line(&format!("deferred write-back flush: {e}"));
                    }
                    if let Some(uma) = &self.uma
                        && let Ok(n) = uma.lock().unwrap().readback(runner, *console_va, *byte_len)
                    {
                        self.readback_bytes.fetch_add(n, Ordering::Relaxed);
                    }
                }
                ThinCommand::SetViewport(v) => {
                    st.viewport = Some(v.map(f32::from_bits));
                    st.extra_viewports.clear();
                }
                ThinCommand::SetViewports(vs) => {
                    st.viewport = vs.first().map(|v| v.map(f32::from_bits));
                    st.extra_viewports = vs.iter().skip(1).map(|v| v.map(f32::from_bits)).collect();
                }
                ThinCommand::SetScissor(r) => {
                    st.scissor = Some(*r);
                    st.extra_scissors.clear();
                }
                ThinCommand::SetScissors(rs) => {
                    st.scissor = rs.first().copied();
                    st.extra_scissors = rs.iter().skip(1).copied().collect();
                }
                ThinCommand::SetStencilRef(r) => {
                    st.stencil_ref = *r;
                    st.stencil_ref_back = None;
                }
                ThinCommand::SetFrontAndBackStencilRef(front, back) => {
                    st.stencil_ref = *front;
                    st.stencil_ref_back = Some(*back);
                }
                ThinCommand::SetBlendFactor(b) => st.blend_factor = b.map(f32::from_bits),
                ThinCommand::SetTopology(t) => st.topology = Some(*t),
                ThinCommand::SetIndexBuffer { va, size, index32 } => {
                    st.index = (*va != 0).then_some((*va, *size, if *index32 { 4 } else { 2 }));
                }
                ThinCommand::SetIndexBuffer8 { va, size } => {
                    st.index = (*va != 0).then_some((*va, *size, 1));
                }
                ThinCommand::SetVertexBuffers { start_slot, views } => {
                    let end = *start_slot as usize + views.len();
                    if st.vertex_buffers.len() < end {
                        st.vertex_buffers.resize(end, None);
                    }
                    for (i, v) in views.iter().enumerate() {
                        st.vertex_buffers[*start_slot as usize + i] = (v.0 != 0).then_some(*v);
                    }
                }
                ThinCommand::SetRootLayout {
                    dwords,
                    spilled,
                    vertex_table_sgpr,
                    param_offsets,
                    resource_heap_va,
                    sampler_heap_va,
                } => {
                    st.root_dwords = *dwords;
                    st.root_spilled = *spilled;
                    st.vertex_table_sgpr = Some(*vertex_table_sgpr);
                    st.root_param_offsets = param_offsets.clone();
                    if *resource_heap_va != 0 {
                        st.resource_heap_va = *resource_heap_va;
                    }
                    if *sampler_heap_va != 0 {
                        st.sampler_heap_va = *sampler_heap_va;
                    }
                }
                ThinCommand::ClearImage {
                    words,
                    aspects,
                    color,
                    depth,
                    stencil,
                } => self.clear(runner, &mem, words, *aspects, *color, *depth, *stencil),
                ThinCommand::FillMemory {
                    va,
                    len,
                    pattern,
                    dwords,
                } => {
                    strata_gpu::watch::note("FillMemory", *va, *len);
                    let gpu_done = (*dwords == 1 && *len >= 4 && *len % 4 == 0 && *va % 4 == 0)
                        .then(|| {
                            self.uma.as_ref().and_then(|u| {
                                u.lock()
                                    .unwrap()
                                    .gpu_fill_buffer(runner, *va, *len, pattern[0])
                                    .ok()
                            })
                        })
                        .flatten()
                        .unwrap_or(false);
                    if gpu_done {
                        crate::tex_watch::gpu_wrote(*va, *len);
                        batch_raw_writes::note_range(*va, *len);
                    } else {
                        self.settle_list_work(runner);
                        let n = (*dwords).clamp(1, 4) as usize;
                        let unit: Vec<u8> =
                            pattern[..n].iter().flat_map(|w| w.to_le_bytes()).collect();
                        let bytes: Vec<u8> =
                            unit.iter().copied().cycle().take(*len as usize).collect();
                        if !mem.write(*va, &bytes) {
                            self.log_once("FillMemory: destination is not title memory");
                        }
                    }
                }
                ThinCommand::CopyMemory { dst, src, len } => {
                    strata_gpu::watch::note("CopyMemory", *dst, *len);
                    crate::tex_watch::gpu_wrote(*dst, *len);
                    if self.late_wb_len.load(Ordering::Acquire) != 0 {
                        mem.drop_overwritten_write_backs(
                            &mut self.textures.lock().unwrap(),
                            *dst,
                            *len,
                        );
                    }
                    {
                        static N: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        let hi = |a: u64| (0xf_0000_0000..0x10_0000_0000).contains(&a);
                        if self.late_wb_len.load(Ordering::Acquire) != 0
                            && (hi(*src) || hi(*dst))
                            && N.fetch_add(1, Ordering::Relaxed) < 40
                        {
                            crate::crash::log_line(&format!(
                                "CopyMemory {src:#x} -> {dst:#x} len {len:#x}"
                            ));
                        }
                    }
                    // Out of an owed image into GPU-visible memory: copied
                    // on the GPU from the image, no wait (as vodka copies
                    // between host resources).
                    let mut from_owed = false;
                    if self.late_wb_len.load(Ordering::Acquire) != 0
                        && let Some(uma) = self.uma.as_ref()
                    {
                        let found = {
                            let u = uma.lock().unwrap();
                            u.buffer_at(*dst)
                                .filter(|b| b.2 >= *len)
                                .map(|b| (b.0, b.1, u.console_va_of(*src).unwrap_or(*src)))
                        };
                        if let Some((dst_buf, dst_off, src_cva)) = found {
                            let mut textures = self.textures.lock().unwrap();
                            let _ = mem.flush_image_alias(runner, &mut textures, *dst, *len);
                            from_owed =
                                textures.copy_from_owed(runner, src_cva, *len, dst_buf, dst_off);
                        }
                    }
                    if from_owed {
                        batch_raw_writes::note_range(*dst, *len);
                    } else {
                        self.flush_write_backs_for_ranges(
                            runner,
                            &mem,
                            &[(*src, *len), (*dst, *len)],
                        );
                        let gpu_done = self
                            .uma
                            .as_ref()
                            .and_then(|u| {
                                u.lock()
                                    .unwrap()
                                    .gpu_copy_buffer(runner, *dst, *src, *len)
                                    .ok()
                            })
                            .unwrap_or(false);
                        if gpu_done {
                            batch_raw_writes::note_range(*dst, *len);
                        } else {
                            self.settle_list_work(runner);
                            mem.sync_for_read(runner, *src, *len);
                            match mem.read(*src, *len as usize) {
                                Some(b) if mem.write(*dst, &b) => {}
                                _ => self.log_once("CopyMemory: a range is not title memory"),
                            }
                        }
                    }
                }
                ThinCommand::CopyTexture(c) => {
                    // Every row lands through `TitleMemory::write`, which
                    // logs its range (`dirty_log::note`): only the textures
                    // over it are read again. Counting it as a raw store
                    // made every cached texture be read again (run 233:
                    // 2.5 GB of re-reads every 10 s).
                    self.copy_texture(runner, &mem, c)
                }
                ThinCommand::WriteTimestamp { va } => match {
                    strata_gpu::watch::note("WriteTimestamp", *va, 8);
                    runner.query_gpu_timestamp_ns()
                } {
                    Ok(ns) => {
                        mem.write(*va, &ns.to_le_bytes());
                    }
                    Err(_) => self.log_once(
                        "WriteTimestamp: GPU timestamp unavailable; query slot left unwritten",
                    ),
                },
                ThinCommand::WriteU64 { va, value } => {
                    let gpu_done = self
                        .uma
                        .as_ref()
                        .and_then(|u| u.lock().unwrap().gpu_write_u64(runner, *va, *value).ok())
                        .unwrap_or(false);
                    if gpu_done {
                        crate::tex_watch::gpu_wrote(*va, 8);
                        batch_raw_writes::note_range(*va, 8);
                    } else {
                        self.settle_list_work(runner);
                        mem.write(*va, &value.to_le_bytes());
                    }
                }
                ThinCommand::WaitValue {
                    va,
                    cmp,
                    reference,
                    mask,
                    wide,
                } => {
                    let met = |cur: u64| -> bool {
                        let (a, b) = if *wide {
                            (cur & *mask, *reference)
                        } else {
                            let m = *mask & 0xffff_ffff;
                            let eff_mask = if m == 0 { 0xffff_ffff } else { m };
                            ((cur & 0xffff_ffff) & eff_mask, *reference & 0xffff_ffff)
                        };
                        match *cmp {
                            0 => false, // NEVER
                            1 => a < b,
                            2 => a == b,
                            3 => a <= b,
                            4 => a > b,
                            5 => a != b,
                            6 => a >= b,
                            _ => true, // ALWAYS
                        }
                    };
                    let read_val = || -> Option<u64> {
                        if *va == 0 {
                            return None;
                        }
                        if *wide {
                            let bytes = mem.read(*va, 8)?;
                            Some(u64::from_le_bytes(bytes.try_into().ok()?))
                        } else {
                            let bytes = mem.read(*va, 4)?;
                            Some(u64::from(u32::from_le_bytes(bytes.try_into().ok()?)))
                        }
                    };
                    if let Some(v) = read_val()
                        && !met(v)
                    {
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_millis(50);
                        let mut satisfied = false;
                        while std::time::Instant::now() < deadline {
                            std::thread::yield_now();
                            if read_val().is_some_and(met) {
                                satisfied = true;
                                break;
                            }
                        }
                        if !satisfied {
                            self.log_once(
                                "Wait*BitValueX: timed out waiting for memory value; continuing",
                            );
                        }
                    }
                }
                ThinCommand::SetPredication { va, skip_if_zero } => {
                    st.predicate = (*va != 0).then_some((*va, *skip_if_zero));
                    st.predicate_cache.set(None);
                }
                ThinCommand::ExecuteIndirect {
                    layout,
                    max_count,
                    args_va,
                    count_va,
                } => self.execute_indirect(
                    runner,
                    &mem,
                    active_pso,
                    &mut shadow,
                    &mut st,
                    layout,
                    *max_count,
                    *args_va,
                    *count_va,
                ),
                ThinCommand::DispatchMesh { x, y, z } => {
                    self.dispatch_mesh(runner, &mem, active_pso, &shadow, &mut st, [*x, *y, *z]);
                }
                ThinCommand::BuildAccel(build) => {
                    if crate::hang_guard::rx580_rt_skipped() {
                        continue;
                    }
                    match crate::d3d12_rt::build(&mem_reader(&mem, runner), build) {
                        // The latest top-level structure is the one BMA
                        // samples and shortcuts (`STRATA_BVH_BMA`).
                        Ok(written) => {
                            let mut rt = self.accel_structs.lock().unwrap();
                            if build.top_level {
                                let root_va = build.dest + crate::d3d12_rt::HEADER_BYTES;
                                rt.set_tlas_bda(root_va);
                                runner.bma_set_root(root_va);
                            } else {
                                if rt.stats().slab_count == 0 {
                                    rt.add_slab(build.dest, strata_gpu::raytracing::AS_SLAB_BYTES);
                                }
                                let _ = rt.register_blas(
                                    build.dest,
                                    written.max(256),
                                    (written / 128).max(1) as u32,
                                    true,
                                    u64::from(self.submitted_lists.load(Ordering::Relaxed)),
                                );
                            }
                        }
                        Err(e) => {
                            crate::crash::log_line(&format!("acceleration structure build: {e}"));
                        }
                    }
                }
                ThinCommand::CopyAccel { dst, src } => {
                    if crate::hang_guard::rx580_rt_skipped() {
                        continue;
                    }
                    // Strata's BVHs hold no absolute addresses: a byte copy
                    // of the used size is a valid clone (and compaction).
                    let used = mem.u64_at(*src + 8).unwrap_or(0).min(1 << 30);
                    mem.sync_for_read(runner, *src, used);
                    if let Some(b) = mem.read(*src, used as usize) {
                        mem.write(*dst, &b);
                    }
                    let epoch = u64::from(self.submitted_lists.load(Ordering::Relaxed));
                    let _ = self
                        .accel_structs
                        .lock()
                        .unwrap()
                        .retarget_copied_recipe(*src, *dst, epoch);
                }
                ThinCommand::SetDepthBounds { min, max } => {
                    st.depth_bounds = Some((f32::from_bits(*min), f32::from_bits(*max)));
                }
                ThinCommand::SetStreamOutputTargets { start_slot, views } => {
                    let s = *start_slot as usize;
                    if st.stream_output.len() < s + views.len() {
                        st.stream_output.resize(s + views.len(), None);
                    }
                    for (i, &(va, size, filled_va)) in views.iter().enumerate() {
                        st.stream_output[s + i] = (va != 0).then_some((va, size, filled_va));
                    }
                }
                ThinCommand::SetShadingRate {
                    width,
                    height,
                    combiners,
                } => {
                    st.shading_rate = [(*width).max(1), (*height).max(1)];
                    st.shading_rate_combiners = *combiners;
                }
                ThinCommand::SetShadingRateImage { va } => {
                    st.shading_rate_image = (*va != 0).then_some(*va);
                }
                ThinCommand::BeginQuery { va, query_type } => match *query_type {
                    0 | 1 => {
                        st.active_occlusion_query = Some((*va, *query_type == 1));
                        st.query_acc.samples_passed = 0;
                    }
                    3 => {
                        st.active_stats_query = Some(*va);
                        st.query_acc.pipeline_stats = [0; 11];
                    }
                    _ => {}
                },
                ThinCommand::EndQuery { va, query_type } => match {
                    strata_gpu::watch::note("EndQuery", *va, 8);
                    *query_type
                } {
                    0 | 1 => {
                        let samples = if fast_queries() {
                            // Vodka `query.rs:OLD`: report 1<<20 samples passed so
                            // occlusion tests see geometry without per-draw GPU stalls.
                            1u64 << 20
                        } else {
                            st.query_acc.samples_passed
                        };
                        let val = if *query_type == 1 {
                            u64::from(samples > 0)
                        } else {
                            samples
                        };
                        mem.write(*va, &val.to_le_bytes());
                        st.active_occlusion_query = None;
                        st.query_acc.capture_occlusion = false;
                    }
                    2 => {
                        let ts = if fast_queries() {
                            calibrated_gpu_timestamp_ns(runner)
                        } else {
                            runner.query_gpu_timestamp_ns().ok()
                        };
                        match ts {
                            Some(ns) => {
                                mem.write(*va, &ns.to_le_bytes());
                            }
                            // A host clock reading is in another time domain:
                            // deltas against GPU timestamps would be nonsense.
                            None => self.log_once(
                                "EndQuery(TIMESTAMP): GPU timestamp unavailable; query slot left unwritten",
                            ),
                        }
                    }
                    3 => {
                        let bytes: Vec<u8> = st
                            .query_acc
                            .pipeline_stats
                            .iter()
                            .flat_map(|c| c.to_le_bytes())
                            .collect();
                        mem.write(*va, &bytes);
                        st.active_stats_query = None;
                        st.query_acc.capture_pipeline_stats = false;
                    }
                    // Stream-output statistics: transform feedback is not
                    // executed, so there are no counts to report. The slot is
                    // left as it is rather than given a fabricated zero.
                    _ => self.log_once(
                        "EndQuery: stream-output statistics unsupported; query slot left unwritten",
                    ),
                },
                ThinCommand::DispatchRays {
                    raygen,
                    miss,
                    hit,
                    callable,
                    width,
                    height,
                    depth,
                } => {
                    self.dispatch_rays(
                        runner,
                        &mem,
                        active_pso,
                        &shadow,
                        &st,
                        *raygen,
                        *miss,
                        *hit,
                        *callable,
                        [*width, *height, *depth],
                    );
                }
                ThinCommand::ResolveSubresourceRegion {
                    dst,
                    dst_origin,
                    src,
                    src_rect,
                    sample_count,
                    format,
                    resolve_mode,
                } => {
                    let w = src_rect[2];
                    let h = src_rect[3];
                    let sc = (*sample_count).max(1);
                    if w == 0 || h == 0 || src.bpe == 0 || dst.bpe == 0 {
                        continue;
                    }
                    // DECOMPRESS keeps every sample (Strata stores samples
                    // uncompressed, so it is a copy, or nothing in place);
                    // MIN / MAX / AVERAGE write one sample per texel.
                    let decompress = *resolve_mode == 0;
                    let dst_samples = if decompress { sc } else { 1 };
                    if decompress && src.va == dst.va && dst_origin[..] == src_rect[..2] {
                        continue;
                    }
                    let Some(dst_row_bytes) = u64::from(w)
                        .checked_mul(u64::from(dst.bpe))
                        .and_then(|v| v.checked_mul(u64::from(dst_samples)))
                    else {
                        self.log_once("ResolveSubresourceRegion: dst row byte overflow");
                        continue;
                    };
                    let Some(src_row_bytes) = u64::from(w)
                        .checked_mul(u64::from(src.bpe))
                        .and_then(|v| v.checked_mul(u64::from(sc)))
                    else {
                        self.log_once("ResolveSubresourceRegion: src row byte overflow");
                        continue;
                    };
                    let shader_mode = if sc > 1 && !decompress {
                        resolve_shader_format_mode(*format, *resolve_mode, src.bpe, dst.bpe)
                    } else {
                        None
                    };
                    if sc > 1 && !decompress && shader_mode.is_none() {
                        self.log_once(
                            "ResolveSubresourceRegion: unsupported MSAA format/resolve_mode",
                        );
                        continue;
                    }
                    let span = u64::from(h).saturating_mul(src.row_pitch);
                    if let Some(s0_va) = src
                        .va
                        .checked_add(u64::from(src_rect[1]).saturating_mul(src.row_pitch))
                        .and_then(|v| {
                            v.checked_add(
                                u64::from(src_rect[0])
                                    .saturating_mul(u64::from(src.bpe))
                                    .saturating_mul(u64::from(sc)),
                            )
                        })
                    {
                        self.flush_write_backs_for_ranges(runner, &mem, &[(s0_va, span)]);
                        mem.sync_for_read(runner, s0_va, span);
                    }
                    if let Some(mode) = shader_mode {
                        let total_src = (src_row_bytes as usize).saturating_mul(h as usize);
                        let mut packed_src = Vec::with_capacity(total_src);
                        let mut src_ok = true;
                        for y in 0..h {
                            let Some(s_va) = src
                                .va
                                .checked_add(
                                    u64::from(src_rect[1] + y).saturating_mul(src.row_pitch),
                                )
                                .and_then(|v| {
                                    v.checked_add(
                                        u64::from(src_rect[0])
                                            .saturating_mul(u64::from(src.bpe))
                                            .saturating_mul(u64::from(sc)),
                                    )
                                })
                            else {
                                src_ok = false;
                                break;
                            };
                            if let Some(b) = mem.read(s_va, src_row_bytes as usize) {
                                packed_src.extend_from_slice(&b);
                            } else {
                                self.log_once(
                                    "ResolveSubresourceRegion: source row is not title memory",
                                );
                                src_ok = false;
                                break;
                            }
                        }
                        if src_ok {
                            let resolved = runner
                                .msaa_resolve_gpu(&packed_src, w, h, sc, mode)
                                .or_else(|_| {
                                    strata_gpu::passes::msaa_resolve_cpu_reference(
                                        &packed_src,
                                        w,
                                        h,
                                        sc,
                                        mode,
                                    )
                                });
                            match resolved {
                                Ok(out) => {
                                    let row_len = dst_row_bytes as usize;
                                    for y in 0..h {
                                        let Some(d_va) = dst
                                            .va
                                            .checked_add(
                                                u64::from(dst_origin[1] + y)
                                                    .saturating_mul(dst.row_pitch),
                                            )
                                            .and_then(|v| {
                                                v.checked_add(
                                                    u64::from(dst_origin[0])
                                                        .saturating_mul(u64::from(dst.bpe))
                                                        .saturating_mul(u64::from(dst_samples)),
                                                )
                                            })
                                        else {
                                            break;
                                        };
                                        let off = (y as usize).saturating_mul(row_len);
                                        if let Some(row) = out.get(off..off + row_len)
                                            && !mem.write(d_va, row)
                                        {
                                            self.log_once(
                                                "ResolveSubresourceRegion: destination row is not title memory",
                                            );
                                        }
                                    }
                                }
                                Err(_) => {
                                    self.log_once("ResolveSubresourceRegion: resolve failed");
                                }
                            }
                        }
                    } else {
                        for y in 0..h {
                            let Some(s_va) = src
                                .va
                                .checked_add(
                                    u64::from(src_rect[1] + y).saturating_mul(src.row_pitch),
                                )
                                .and_then(|v| {
                                    v.checked_add(
                                        u64::from(src_rect[0])
                                            .saturating_mul(u64::from(src.bpe))
                                            .saturating_mul(u64::from(sc)),
                                    )
                                })
                            else {
                                break;
                            };
                            let Some(d_va) = dst
                                .va
                                .checked_add(
                                    u64::from(dst_origin[1] + y).saturating_mul(dst.row_pitch),
                                )
                                .and_then(|v| {
                                    v.checked_add(
                                        u64::from(dst_origin[0])
                                            .saturating_mul(u64::from(dst.bpe))
                                            .saturating_mul(u64::from(dst_samples)),
                                    )
                                })
                            else {
                                break;
                            };
                            match mem.read(s_va, dst_row_bytes as usize) {
                                Some(b) if mem.write(d_va, &b) => {}
                                _ => self.log_once(
                                    "ResolveSubresourceRegion: a copied row is not title memory",
                                ),
                            }
                        }
                    }
                }
                ThinCommand::CopyTiles {
                    tiled_va,
                    buffer_va,
                    tile_count,
                    tile_bytes,
                    to_tiled,
                    start_coord,
                    region_extent,
                    use_box,
                    row_tiles,
                    slice_tiles,
                } => {
                    // Each tile lands through `TitleMemory::write`, which
                    // logs its range: not a raw store (see CopyTexture).
                    let tb = u64::from((*tile_bytes).max(1));
                    let r_tiles = u64::from((*row_tiles).max(1));
                    let s_tiles = u64::from((*slice_tiles).max(1));
                    if !*use_box {
                        let start_idx = u64::from(start_coord[2])
                            .saturating_mul(s_tiles)
                            .saturating_add(u64::from(start_coord[1]).saturating_mul(r_tiles))
                            .saturating_add(u64::from(start_coord[0]));
                        let Some(tiled_off) = start_idx.checked_mul(tb) else {
                            continue;
                        };
                        let Some(t_va) = tiled_va.checked_add(tiled_off) else {
                            continue;
                        };
                        let Some(len) = u64::from(*tile_count).checked_mul(tb) else {
                            continue;
                        };
                        let (src, dst) = if *to_tiled {
                            (*buffer_va, t_va)
                        } else {
                            (t_va, *buffer_va)
                        };
                        mem.sync_for_read(runner, src, len);
                        if let Some(b) = mem.read(src, len as usize) {
                            mem.write(dst, &b);
                        }
                    } else {
                        let mut copied = 0u32;
                        'tiles: for dz in 0..region_extent[2] {
                            for dy in 0..region_extent[1] {
                                for dx in 0..region_extent[0] {
                                    if copied >= *tile_count {
                                        break 'tiles;
                                    }
                                    let tile_idx = u64::from(start_coord[2] + dz)
                                        .saturating_mul(s_tiles)
                                        .saturating_add(
                                            u64::from(start_coord[1] + dy).saturating_mul(r_tiles),
                                        )
                                        .saturating_add(u64::from(start_coord[0] + dx));
                                    let (Some(t_off), Some(b_off)) = (
                                        tile_idx.checked_mul(tb),
                                        u64::from(copied).checked_mul(tb),
                                    ) else {
                                        break 'tiles;
                                    };
                                    let (Some(t_va), Some(b_va)) =
                                        (tiled_va.checked_add(t_off), buffer_va.checked_add(b_off))
                                    else {
                                        break 'tiles;
                                    };
                                    let (src, dst) = if *to_tiled {
                                        (b_va, t_va)
                                    } else {
                                        (t_va, b_va)
                                    };
                                    mem.sync_for_read(runner, src, tb);
                                    // Sparse holes (unmapped tiles) are skipped without aborting the region.
                                    if let Some(b) = mem.read(src, tb as usize) {
                                        let _ = mem.write(dst, &b);
                                    }
                                    copied += 1;
                                }
                            }
                        }
                    }
                }
                ThinCommand::WriteSamplerFeedback {
                    target_va,
                    mip_level,
                    tile_x,
                    tile_y,
                } => {
                    let off = (u64::from(*tile_y) * 64 + u64::from(*tile_x)) & 0xffff;
                    let va = target_va.saturating_add(off);
                    let cur = mem
                        .read(va, 1)
                        .and_then(|b| b.first().copied())
                        .unwrap_or(0xff);
                    if *mip_level < cur {
                        mem.write(va, &[*mip_level]);
                    }
                }
                ThinCommand::CopyBufferRegion {
                    dst_va,
                    dst_offset,
                    src_va,
                    src_offset,
                    num_bytes,
                } => {
                    let (dst, src) = (dst_va + dst_offset, src_va + src_offset);
                    strata_gpu::watch::note("CopyBufferRegion", dst, *num_bytes);
                    crate::tex_watch::gpu_wrote(dst, *num_bytes);
                    if self.late_wb_len.load(Ordering::Acquire) != 0 {
                        mem.drop_overwritten_write_backs(
                            &mut self.textures.lock().unwrap(),
                            dst,
                            *num_bytes,
                        );
                    }
                    self.flush_write_backs_for_ranges(
                        runner,
                        &mem,
                        &[(src, *num_bytes), (dst, *num_bytes)],
                    );
                    let gpu_done = self
                        .uma
                        .as_ref()
                        .and_then(|u| {
                            u.lock()
                                .unwrap()
                                .gpu_copy_buffer(runner, dst, src, *num_bytes)
                                .ok()
                        })
                        .unwrap_or(false);
                    if gpu_done {
                        batch_raw_writes::note_range(dst, *num_bytes);
                    } else {
                        // As `CopyMemory`: the list's earlier GPU work lands
                        // first, so none of it overwrites this copy after.
                        self.settle_list_work(runner);
                        mem.sync_for_read(runner, src, *num_bytes);
                        match mem.read(src, *num_bytes as usize) {
                            Some(b) if mem.write(dst, &b) => {}
                            _ => self.log_once("CopyBufferRegion: a range is not title memory"),
                        }
                    }
                }
                ThinCommand::UpdateTileMappings {
                    resource_va,
                    start_tile,
                    tile_count,
                    heap_va,
                    heap_start_tile,
                    unbind,
                } => {
                    if runner.sparse_aliased_images
                        && !self.sparse_mapping_succeeded(
                            "UpdateTileMappings",
                            runner.bind_sparse_heap_tiles(
                                *resource_va,
                                *start_tile,
                                *tile_count,
                                *heap_va,
                                *heap_start_tile,
                                *unbind,
                            ),
                        )
                    {
                        continue;
                    }
                    if let Some(uma) = &self.uma {
                        uma.lock().unwrap().update_heap_tile_mappings(
                            *resource_va,
                            *start_tile,
                            *tile_count,
                            *heap_va,
                            *heap_start_tile,
                            *unbind,
                        );
                    }
                }
                ThinCommand::CopyTileMappings {
                    dst_va,
                    src_va,
                    tile_count,
                } => {
                    if runner.sparse_aliased_images
                        && !self.sparse_mapping_succeeded(
                            "CopyTileMappings",
                            runner.copy_sparse_tiles(*dst_va, *src_va, *tile_count),
                        )
                    {
                        continue;
                    }
                    if let Some(uma) = &self.uma {
                        uma.lock()
                            .unwrap()
                            .copy_tile_mappings(*dst_va, *src_va, *tile_count);
                    }
                }
                ThinCommand::ResourceBarrier {
                    state_before,
                    state_after,
                    ..
                } => {
                    // Coalesce adjacent barriers in the runner's pending barrier
                    // queue instead of flushing on every command (which breaks
                    // active dynamic render passes and inserts redundant GPU
                    // stalls). Barriers flush automatically before the next
                    // draw/dispatch/copy/clear.
                    const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
                    if (*state_before | *state_after) & D3D12_RESOURCE_STATE_UNORDERED_ACCESS != 0 {
                        runner.mark_compute_barrier_needed();
                    }
                    runner.push_memory_barrier(*state_before, *state_after);
                }
            }
        }
        let replay_ms = t_replay.elapsed().as_secs_f64() * 1000.0;
        let t_settle = std::time::Instant::now();
        if settle_at_end {
            self.settle_list_work(runner);
        }
        let settle_ms = t_settle.elapsed().as_secs_f64() * 1000.0;
        list_timing::record(
            (sync_ms * 1000.0) as u64,
            (replay_ms * 1000.0) as u64,
            (settle_ms * 1000.0) as u64,
        );
        let _ = runner.flush_barriers();
        drop(batch);
        if let Some((n, t0, cmd_count)) = trace_list {
            crate::crash::log_line(&format!(
                "TRACE_LIST[{n}] cmds={cmd_count} total_ms={:.2} sync_ms={sync_ms:.2} replay_ms={replay_ms:.2} settle_ms={settle_ms:.2}",
                t0.elapsed().as_secs_f64() * 1000.0
            ));
        }
    }

    /// Brings title memory up to date with the GPU work replayed so far:
    /// owed render-target write-backs, then batched submissions.
    fn settle_list_work(&self, runner: &ComputeRunner) -> bool {
        let write_backs_ok = if !self.defer_image_write_back || Self::strict_write_back() {
            let mut textures = self.textures.lock().unwrap();
            if let Err(e) = textures.flush_write_backs(runner) {
                crate::crash::log_line(&format!("late write-back: {e}"));
                false
            } else {
                true
            }
        } else {
            true
        };
        if self.defer_image_write_back && !Self::strict_write_back() {
            // Coalesce tiny consecutive command lists into one Vulkan command
            // buffer; submit asynchronously once enough ops accumulate.
            if runner.pending_ops() >= 4096 {
                if let Err(e) = runner.flush_batch_async() {
                    batch_raw_writes::clear();
                    crate::crash::log_line(&format!("batched async submission: {e}"));
                    return false;
                }
            }
            return write_backs_ok;
        }
        if let Err(e) = runner.flush_batch() {
            batch_raw_writes::clear();
            crate::crash::log_line(&format!("batched submission: {e}"));
            return false;
        }
        batch_raw_writes::clear();
        write_backs_ok
    }

    pub(crate) fn sparse_mapping_succeeded(
        &self,
        operation: &'static str,
        result: Result<bool, strata_gpu::context::GpuError>,
    ) -> bool {
        match result {
            Ok(true) => true,
            Ok(false) => {
                self.log_once(
                    "Vulkan rejected a sparse mapping request; existing mappings retained",
                );
                false
            }
            Err(error) => {
                crate::crash::log_line(&format!("{operation}: Vulkan sparse bind failed: {error}"));
                false
            }
        }
    }

    /// One draw, honouring predication and the root/vertex tables.
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        runner: &ComputeRunner,
        mem: &TitleMemory<'_>,
        active_pso: Option<PipelineKey>,
        shadow: &[u32; 256],
        st: &mut DrawState,
        args: DrawArgs,
        indexed: Option<i32>,
    ) {
        let gpu_pred = self.gpu_predicate(runner, st);
        if gpu_pred.is_none() && self.predicated(mem, runner, st) {
            return;
        }
        let Some(sgprs) = self.push_sgprs(runner, shadow, st) else {
            return;
        };
        let pipes = self.pipelines.lock().unwrap();
        if let Some(key) = active_pso
            && let Some(entry) = pipes.get(&key)
        {
            let geo = mesh_stage_sgprs(entry, sgprs, shadow, st, self.uma.as_deref());
            let sgprs = remap_sgprs(
                sgprs,
                shadow,
                st,
                &entry.user_data_remap,
                self.uma.as_deref(),
            );
            let ok = runner.with_predicate(gpu_pred, || {
                self.run_draw(runner, entry, &sgprs, &geo, args, indexed, st)
            });
            if ok {
                self.executed_draws.fetch_add(1, Ordering::Relaxed);
                strata_gpu::perf::record_graphics_pipeline(key.0, st.query_acc.gpu_ms);
            }
            present_target::count(st, if ok { 0 } else { 1 });
        } else {
            present_target::count(st, 2);
        }
    }

    /// One GPU-indirect draw, honouring predication and the root/vertex tables.
    #[allow(clippy::too_many_arguments)]
    fn draw_indirect(
        &self,
        runner: &ComputeRunner,
        mem: &TitleMemory<'_>,
        active_pso: Option<PipelineKey>,
        shadow: &[u32; 256],
        st: &mut DrawState,
        indirect: strata_gpu::graphics::IndirectDrawArgs,
        indexed: bool,
    ) {
        let gpu_pred = self.gpu_predicate(runner, st);
        if gpu_pred.is_none() && self.predicated(mem, runner, st) {
            return;
        }
        let Some(sgprs) = self.push_sgprs(runner, shadow, st) else {
            return;
        };
        let pipes = self.pipelines.lock().unwrap();
        if let Some(key) = active_pso
            && let Some(entry) = pipes.get(&key)
        {
            let geo = mesh_stage_sgprs(entry, sgprs, shadow, st, self.uma.as_deref());
            let sgprs = remap_sgprs(
                sgprs,
                shadow,
                st,
                &entry.user_data_remap,
                self.uma.as_deref(),
            );
            let dummy_args = DrawArgs {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            };
            let ok = runner.with_predicate(gpu_pred, || {
                self.run_draw_inner(
                    runner,
                    entry,
                    &sgprs,
                    &geo,
                    dummy_args,
                    Some(indirect),
                    indexed.then_some(0),
                    st,
                )
            });
            if ok {
                self.executed_draws
                    .fetch_add(indirect.draw_count, Ordering::Relaxed);
                strata_gpu::perf::record_graphics_pipeline(key.0, st.query_acc.gpu_ms);
            }
            present_target::count(st, if ok { 0 } else { 1 });
        } else {
            present_target::count(st, 2);
        }
    }

    fn dispatch_mesh(
        &self,
        runner: &ComputeRunner,
        mem: &TitleMemory<'_>,
        active_pso: Option<PipelineKey>,
        shadow: &[u32; 256],
        st: &mut DrawState,
        groups: [u32; 3],
    ) {
        if self.predicated(mem, runner, st) {
            return;
        }
        let (gx, gy, gz) = strata_gpu::indirect_upload::normalize_dispatch_mesh_1d(
            groups[0], groups[1], groups[2], true,
        );
        let groups = [gx, gy, gz];
        if groups[0] == 0
            || groups[1] == 0
            || groups[2] == 0
            || groups[0] > 65535
            || groups[1] > 65535
            || groups[2] > 65535
            || u64::from(groups[0])
                .saturating_mul(u64::from(groups[1]))
                .saturating_mul(u64::from(groups[2]))
                > 65535
        {
            return;
        }
        let Some(sgprs) = self.push_sgprs(runner, shadow, st) else {
            return;
        };
        let pipes = self.pipelines.lock().unwrap();
        if let Some(key) = active_pso
            && let Some(entry) = pipes.get(&key)
        {
            let ms_sgprs = mesh_stage_sgprs(entry, sgprs, shadow, st, self.uma.as_deref());
            let sgprs = remap_sgprs(
                sgprs,
                shadow,
                st,
                &entry.user_data_remap,
                self.uma.as_deref(),
            );
            if self.run_mesh(runner, entry, &sgprs, &ms_sgprs, groups, st) {
                self.executed_draws.fetch_add(1, Ordering::Relaxed);
                strata_gpu::perf::record_graphics_pipeline(key.0, st.query_acc.gpu_ms);
            }
        }
    }

    /// Executes `DispatchRays` under Strata's No-API model: pushes the raygen,
    /// miss, hit-group, and callable SBT BDA ranges and ray dispatch dimensions
    /// into user SGPRs and dispatches the state object's translated raygen
    /// compute shader over `(ceil(w/8), ceil(h/8), d)` groups (walking Strata's
    /// BDA BVH directly via `image_bvh64_intersect_ray`).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_rays(
        &self,
        runner: &ComputeRunner,
        mem: &TitleMemory<'_>,
        active_pso: Option<PipelineKey>,
        shadow: &[u32; 256],
        st: &DrawState,
        raygen: (u64, u64),
        miss: (u64, u64, u64),
        hit: (u64, u64, u64),
        callable: (u64, u64, u64),
        dims: [u32; 3],
    ) {
        if self.predicated(mem, runner, st) || dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
            return;
        }
        let Some(mut sgprs) = self.push_sgprs(runner, shadow, st) else {
            return;
        };
        // Pack SBT descriptor pointers + dispatch dimensions in the high user SGPRs
        // (s16..s31) so No-API raygen shaders can fetch SBT records directly via BDA.
        sgprs[16] = dims[0];
        sgprs[17] = dims[1];
        sgprs[18] = dims[2];
        sgprs[20] = raygen.0 as u32;
        sgprs[21] = (raygen.0 >> 32) as u32;
        sgprs[22] = miss.0 as u32;
        sgprs[23] = (miss.0 >> 32) as u32;
        sgprs[24] = hit.0 as u32;
        sgprs[25] = (hit.0 >> 32) as u32;
        sgprs[26] = callable.0 as u32;
        sgprs[27] = (callable.0 >> 32) as u32;
        let groups = [dims[0].div_ceil(8), dims[1].div_ceil(8), dims[2].max(1)];
        let pipes = self.pipelines.lock().unwrap();
        if let Some(entry) = active_pso.and_then(|k| pipes.get(&k)) {
            let sgprs = remap_sgprs(
                sgprs,
                shadow,
                st,
                &entry.user_data_remap,
                self.uma.as_deref(),
            );
            if self.run_dispatch(runner, entry, &sgprs, groups) {
                self.executed_gpu_dispatches.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn clear(
        &self,
        runner: &ComputeRunner,
        mem: &TitleMemory<'_>,
        words: &[u32; 8],
        aspects: strata_gpu::thin_list::ClearAspects,
        color: [u32; 4],
        depth: u32,
        stencil: u32,
    ) {
        let read = |a: u64, n: usize| mem.read_for_write_back(a, n);
        let write = |a: u64, b: &[u8]| mem.write(a, b);
        let depth_fmt = (aspects.depth || aspects.stencil).then(|| {
            let raw = crate::d3d12_types::trailer(words).map_or(0, |t| t.1);
            if raw == 0 {
                ash::vk::Format::D32_SFLOAT
            } else {
                ash::vk::Format::from_raw(raw)
            }
        });
        let mut textures = self.textures.lock().unwrap();
        if let Err(e) = textures.clear_aspects(
            runner,
            *words,
            depth_fmt,
            aspects.depth,
            aspects.stencil,
            color,
            f32::from_bits(depth),
            stencil,
            &write,
            &read,
        ) {
            crate::crash::log_line(&format!("clear: {e}"));
        }
    }

    fn copy_texture(
        &self,
        runner: &ComputeRunner,
        mem: &TitleMemory<'_>,
        c: &strata_gpu::thin_list::TextureCopy,
    ) {
        // 8 to 4: the depth plane of a D32_FLOAT_S8X24 texture (the low dword
        // of each element), which `cl_copy_texture_region` admits only for that.
        let depth_plane = c.src.bpe == 8 && c.dst.bpe == 4;
        if c.src.bpe == 0
            || (c.src.bpe != c.dst.bpe && !depth_plane)
            || c.extent[0] == 0
            || c.extent[1] == 0
            || c.extent[2] == 0
        {
            self.log_once("CopyTextureRegion: invalid extent or incompatible element size");
            return;
        }
        if !depth_plane
            && c.extent[2] == 1
            && c.src_origin == [0, 0, 0]
            && c.dst_origin == [0, 0, 0]
            && self.textures.lock().unwrap().try_gpu_copy_by_va(
                runner,
                c.src.va,
                c.dst.va,
                c.extent[0],
                c.extent[1],
            )
        {
            return;
        }
        let Some(row_bytes) = u64::from(c.extent[0]).checked_mul(u64::from(c.src.bpe)) else {
            self.log_once("CopyTextureRegion: row_bytes overflow");
            return;
        };
        for z in 0..c.extent[2] {
            // Fast path: resolve the whole contiguous slice once instead of
            // locking UMA + MAPPED twice per scanline.
            if !depth_plane
                && let (Some(s0), Some(d0)) = (
                    c.src
                        .va
                        .checked_add(
                            u64::from(c.src_origin[2] + z).saturating_mul(c.src.slice_pitch),
                        )
                        .and_then(|v| {
                            v.checked_add(
                                u64::from(c.src_origin[1]).saturating_mul(c.src.row_pitch),
                            )
                        })
                        .and_then(|v| {
                            v.checked_add(
                                u64::from(c.src_origin[0]).saturating_mul(u64::from(c.src.bpe)),
                            )
                        }),
                    c.dst
                        .va
                        .checked_add(
                            u64::from(c.dst_origin[2] + z).saturating_mul(c.dst.slice_pitch),
                        )
                        .and_then(|v| {
                            v.checked_add(
                                u64::from(c.dst_origin[1]).saturating_mul(c.dst.row_pitch),
                            )
                        })
                        .and_then(|v| {
                            v.checked_add(
                                u64::from(c.dst_origin[0]).saturating_mul(u64::from(c.dst.bpe)),
                            )
                        }),
                )
            {
                let src_slice_bytes = u64::from(c.extent[1].saturating_sub(1))
                    .saturating_mul(c.src.row_pitch)
                    .saturating_add(row_bytes);
                let dst_slice_bytes = u64::from(c.extent[1].saturating_sub(1))
                    .saturating_mul(c.dst.row_pitch)
                    .saturating_add(row_bytes);
                if z == 0 {
                    let src_span = u64::from(c.extent[2])
                        .saturating_mul(
                            c.src
                                .slice_pitch
                                .max(u64::from(c.extent[1]).saturating_mul(c.src.row_pitch)),
                        )
                        .max(row_bytes);
                    let dst_span = u64::from(c.extent[2])
                        .saturating_mul(
                            c.dst
                                .slice_pitch
                                .max(u64::from(c.extent[1]).saturating_mul(c.dst.row_pitch)),
                        )
                        .max(row_bytes);
                    self.flush_write_backs_for_ranges(
                        runner,
                        mem,
                        &[(s0, src_span), (d0, dst_span)],
                    );
                    mem.sync_for_read(runner, s0, src_span);
                }
                if let (Ok(sh), Ok(dh)) = (
                    mem.resolve_host_or_runs(s0, src_slice_bytes as usize),
                    mem.resolve_host_or_runs(d0, dst_slice_bytes as usize),
                ) && ensure_readable(sh, src_slice_bytes as usize)
                    && ensure_readable(dh, dst_slice_bytes as usize)
                {
                    let rb = row_bytes as usize;
                    for y in 0..c.extent[1] {
                        let s_off = (u64::from(y) * c.src.row_pitch) as usize;
                        let d_off = (u64::from(y) * c.dst.row_pitch) as usize;
                        // SAFETY: both slices were checked readable for their full extent.
                        unsafe {
                            let src_s =
                                std::slice::from_raw_parts((sh as *const u8).add(s_off), rb);
                            let dst_s =
                                std::slice::from_raw_parts_mut((dh as *mut u8).add(d_off), rb);
                            let _ = strata_gpu::readback::land_changed_dwords(src_s, dst_s);
                        }
                    }
                    let base = mem
                        .uma
                        .and_then(|u| u.lock().unwrap().console_va_of(d0))
                        .unwrap_or(d0);
                    strata_gpu::dirty_log::note(base, dst_slice_bytes);
                    if let Some(u) = mem.uma
                        && let Err(error) =
                            u.lock()
                                .unwrap()
                                .publish_host_range(runner, base, dst_slice_bytes)
                    {
                        crate::crash::log_line(&format!("title memory mirror update: {error}"));
                        return;
                    }
                    continue;
                }
            }
            for y in 0..c.extent[1] {
                let Some(s) = c
                    .src
                    .va
                    .checked_add(u64::from(c.src_origin[2] + z).saturating_mul(c.src.slice_pitch))
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(c.src_origin[1] + y).saturating_mul(c.src.row_pitch),
                        )
                    })
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(c.src_origin[0]).saturating_mul(u64::from(c.src.bpe)),
                        )
                    })
                else {
                    self.log_once("CopyTextureRegion: source address overflow");
                    return;
                };
                let Some(d) = c
                    .dst
                    .va
                    .checked_add(u64::from(c.dst_origin[2] + z).saturating_mul(c.dst.slice_pitch))
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(c.dst_origin[1] + y).saturating_mul(c.dst.row_pitch),
                        )
                    })
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(c.dst_origin[0]).saturating_mul(u64::from(c.dst.bpe)),
                        )
                    })
                else {
                    self.log_once("CopyTextureRegion: destination address overflow");
                    return;
                };
                if z == 0 && y == 0 {
                    let src_span = u64::from(c.extent[2])
                        .saturating_mul(
                            c.src
                                .slice_pitch
                                .max(u64::from(c.extent[1]).saturating_mul(c.src.row_pitch)),
                        )
                        .max(row_bytes);
                    let dst_span = u64::from(c.extent[2])
                        .saturating_mul(
                            c.dst
                                .slice_pitch
                                .max(u64::from(c.extent[1]).saturating_mul(c.dst.row_pitch)),
                        )
                        .max(row_bytes);
                    self.flush_write_backs_for_ranges(runner, mem, &[(s, src_span), (d, dst_span)]);
                    mem.sync_for_read(runner, s, src_span);
                }
                let row = if depth_plane {
                    mem.read(s, row_bytes as usize).map(|b| {
                        b.chunks_exact(8)
                            .flat_map(|e| e[..4].to_vec())
                            .collect::<Vec<u8>>()
                    })
                } else {
                    mem.read(s, row_bytes as usize)
                };
                match row {
                    Some(b) if mem.write(d, &b) => {}
                    _ => {
                        self.log_once("CopyTextureRegion: a row is not title memory");
                        return;
                    }
                }
            }
        }
    }

    /// Sanitizes `count` indirect records at `src_va` (stride `src_stride`) on
    /// the GPU into a scratch buffer using `CLAMP_DISPATCH_INDIRECT_SPV`
    /// (`mode`: 0 = Dispatch, 1 = Draw, 2 = DrawIndexed), zeroing out-of-range
    /// counts so uninitialized/garbage indirect buffers never trigger a TDR.
    /// The BDA of this submission's clamp budget word, made (and zeroed)
    /// at the first clamp. `None` (no budget) when scratch is unavailable or
    /// `STRATA_INDIRECT_BUDGET=0`.
    /// A per-draw buffer holding `values` (scratch, title-identity UMA
    /// memory the CPU writes before the commands reading it are submitted):
    /// its GPU address.
    fn push_buffer(&self, runner: &ComputeRunner, values: &[u32]) -> Option<u64> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (va, bda) = self.scratch(runner, (bytes.len() as u64).next_multiple_of(16).max(16))?;
        let mem = TitleMemory {
            uma: self.uma.as_deref(),
            runner: Some(runner),
        };
        mem.write(va, &bytes);
        Some(bda)
    }

    /// The block a graphics draw pushes ([`draw_block`]), with the address
    /// of the geometry program's own SGPRs where it reads them from a
    /// per-draw buffer. `None`: no scratch for the buffer.
    fn geo_block(
        &self,
        runner: &ComputeRunner,
        entry: &PipelineEntry,
        merged: &[u32; 32],
        geo: &StageSgprs,
    ) -> Option<PushBlock> {
        let mut block = draw_block(entry, merged, geo);
        let buffers = std::iter::once((entry.ps_buffer.as_ref(), merged))
            .chain(std::iter::once((entry.geo_buffer.as_ref(), &geo.sgprs)))
            .chain(
                entry
                    .extra_stages
                    .iter()
                    .zip(&geo.extra)
                    .map(|(x, (sgprs, _))| (x.buffer.as_ref(), sgprs)),
            );
        for (buf, sgprs) in buffers {
            if let Some(buf) = buf {
                self.put_buffer(runner, &mut block, buf, sgprs)?;
            }
        }
        Some(block)
    }

    /// `buf`'s values (`sgprs` at its words) in a per-draw buffer, and its
    /// address in `block`.
    fn put_buffer(
        &self,
        runner: &ComputeRunner,
        block: &mut PushBlock,
        buf: &GeoBuffer,
        sgprs: &[u32; 32],
    ) -> Option<()> {
        let values: Vec<u32> = buf.from.iter().map(|&f| sgprs[usize::from(f)]).collect();
        let bda = self.push_buffer(runner, &values)?;
        block.put(buf.ptr[0], bda as u32);
        block.put(buf.ptr[1], (bda >> 32) as u32);
        Some(())
    }

    fn clamp_budget_word(&self, runner: &ComputeRunner) -> Option<u64> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| {
            crate::envx::var("STRATA_INDIRECT_BUDGET").is_ok_and(|v| v.trim() == "0")
        }) {
            return None;
        }
        if let Some((va, bda)) = *self.clamp_budget.lock().unwrap() {
            draw_stats::BUDGET.set(Some(va));
            return Some(bda);
        }
        let (va, bda) = self.scratch(runner, 16)?;
        // Scratch is title-identity UMA memory: the CPU zeroes the word
        // before any command that reads it is submitted.
        let mem = TitleMemory {
            uma: self.uma.as_deref(),
            runner: Some(runner),
        };
        mem.write(va, &[0u8; 16]);
        *self.clamp_budget.lock().unwrap() = Some((va, bda));
        Some(bda)
    }

    /// Host address of indirect arguments in title memory, for the GPU
    /// timing's group counts (`STRATA_GPU_TIMES`); `None` otherwise.
    fn args_host_ptr(&self, va: u64) -> Option<*const u8> {
        if !strata_gpu::gpu_times::enabled() {
            return None;
        }
        let uma = self.uma.as_deref()?.lock().ok()?;
        uma.host_ptr(va).map(|p| p.cast_const())
    }

    fn gpu_clamp_indirect(
        &self,
        runner: &ComputeRunner,
        src_va: u64,
        src_stride: u32,
        count: u32,
        mode: u32,
        count_va: u64,
        extra_params: [u32; 2],
    ) -> Option<(ash::vk::Buffer, u64, u32)> {
        let _gpu_label = strata_gpu::gpu_times::label_named("indirect clamp");
        draw_stats::LAST_CLAMP.set(0);
        if count == 0 || src_stride < 12 || src_stride % 4 != 0 {
            return None;
        }
        let need_src = u64::from(src_stride).checked_mul(u64::from(count))?;
        let (src_bda, count_bda) = {
            let Some(uma_arc) = self.uma.as_deref() else {
                self.log_once("gpu_clamp_indirect: no UMA");
                return None;
            };
            let uma = uma_arc.lock().unwrap();
            let Some((_, off, rem)) = uma.buffer_at(src_va) else {
                self.log_once("gpu_clamp_indirect: src_va not in UMA buffer_at");
                return None;
            };
            if rem < need_src || off % 4 != 0 {
                self.log_once("gpu_clamp_indirect: src_va out of bounds or misaligned");
                return None;
            }
            let Some(sb) = uma.translate_va(src_va) else {
                self.log_once("gpu_clamp_indirect: src_va translate_va failed");
                return None;
            };
            let cb = if count_va != 0 {
                let Some((_, coff, crem)) = uma.buffer_at(count_va) else {
                    self.log_once("gpu_clamp_indirect: count_va not in UMA");
                    return None;
                };
                if crem < 4 || coff % 4 != 0 {
                    return None;
                }
                uma.translate_va(count_va)?
            } else {
                0
            };
            (sb, cb)
        };
        let dst_stride: u32 = match mode {
            0 => 12,
            1 => 16,
            3 => 36,
            _ => 20,
        };
        let dst_bytes = u64::from(dst_stride).checked_mul(u64::from(count))?;
        let Some((dst_va, dst_bda)) = self.scratch(runner, dst_bytes) else {
            self.log_once("gpu_clamp_indirect: scratch alloc failed");
            return None;
        };
        let (dst_buf, dst_off, dst_rem) = {
            let uma = self.uma.as_deref()?.lock().unwrap();
            let Some(b) = uma.buffer_at(dst_va) else {
                self.log_once("gpu_clamp_indirect: dst_va not in UMA");
                return None;
            };
            b
        };
        if dst_rem < dst_bytes || dst_off % 4 != 0 {
            self.log_once("gpu_clamp_indirect: dst_va misaligned");
            return None;
        }
        static SPV: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
        let (spv_hash, words) = SPV.get_or_init(|| {
            let words: Vec<u32> = strata_runtime_shaders::CLAMP_DISPATCH_INDIRECT_SPV
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            (strata_gpu::runner::spirv_hash(&words), words)
        });
        let budget_bda = self.clamp_budget_word(runner).unwrap_or(0);
        let budget_limit = if budget_bda == 0 {
            0
        } else {
            self.clamp_budget_limit.load(Ordering::Relaxed)
        };
        let mut pc = [0u8; 56];
        pc[0..8].copy_from_slice(&src_bda.to_le_bytes());
        pc[8..16].copy_from_slice(&dst_bda.to_le_bytes());
        pc[16..24].copy_from_slice(&count_bda.to_le_bytes());
        pc[24..28].copy_from_slice(&src_stride.to_le_bytes());
        pc[28..32].copy_from_slice(&count.to_le_bytes());
        pc[32..36].copy_from_slice(&mode.to_le_bytes());
        pc[36..40].copy_from_slice(&extra_params[0].to_le_bytes());
        pc[40..44].copy_from_slice(&extra_params[1].to_le_bytes());
        pc[44..48].copy_from_slice(&budget_limit.to_le_bytes());
        pc[48..56].copy_from_slice(&budget_bda.to_le_bytes());
        // The records were written by earlier GPU work (the title's culling
        // dispatches): the clamp waits for it, as vodka orders indirect
        // executions after the title's syncs.
        runner.mark_compute_barrier_needed();
        if let Err(e) = runner.deferrable(|| {
            runner.dispatch_internal_spirv_hashed(*spv_hash, words, &pc, [count.div_ceil(64), 1, 1])
        }) {
            static ONCE_ERR: std::sync::Once = std::sync::Once::new();
            ONCE_ERR.call_once(|| eprintln!("[strata] gpu_clamp_indirect: dispatch failed: {e}"));
            return None;
        }
        runner.mark_compute_barrier_needed();
        draw_stats::LAST_CLAMP.set(dst_va);
        draw_stats::LAST_SRC.set((src_va, count_va, mode));
        Some((dst_buf, dst_off, dst_stride))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_indirect(
        &self,
        runner: &ComputeRunner,
        mem: &TitleMemory<'_>,
        active_pso: Option<PipelineKey>,
        shadow: &mut [u32; 256],
        st: &mut DrawState,
        layout: &strata_gpu::thin_list::IndirectLayout,
        max_count: u32,
        args_va: u64,
        count_va: u64,
    ) {
        use strata_gpu::thin_list::IndirectArg;
        let stride = u64::from(layout.stride);
        let record_bytes: u64 = layout.args.iter().map(|arg| u64::from(arg.bytes())).sum();
        if record_bytes == 0 || stride < record_bytes || stride % 4 != 0 {
            self.log_once("ExecuteIndirect: invalid argument stride");
            return;
        }
        if max_count == 0 {
            return;
        }
        if args_va.checked_add(stride * u64::from(max_count)).is_none() {
            self.log_once("ExecuteIndirect: argument address overflow");
            return;
        }
        let gpu_pred = self.gpu_predicate(runner, st);
        if gpu_pred.is_none() && self.predicated(mem, runner, st) {
            return;
        }
        // TDR-safe native GPU-indirect fast paths: sanitize counts on GPU into
        // scratch, then issue vkCmdDispatchIndirect / vkCmdDraw*Indirect* with
        // zero CPU readback (`pcr`) and zero batch flush (`subs`).
        if layout.args.as_slice() == [IndirectArg::Dispatch]
            && max_count <= 65536
            && let Some((buffer, offset, dst_stride)) = self.gpu_clamp_indirect(
                runner,
                args_va,
                layout.stride,
                max_count,
                0,
                count_va,
                [0, 0],
            )
        {
            let pipes = self.pipelines.lock().unwrap();
            if let Some(sgprs) = self.push_sgprs(runner, shadow, st)
                && let Some(entry) = active_pso.and_then(|k| pipes.get(&k))
            {
                // What these dispatches ask for (diagnostics): the records
                // as title memory holds them now, first few per shader.
                if strata_gpu::gpu_times::enabled() {
                    static SEEN: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);
                    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    let n = g
                        .get_or_insert_with(HashMap::new)
                        .entry(entry.spirv_hash)
                        .or_insert(0);
                    *n += 1;
                    if *n <= 3 {
                        let live = (count_va != 0).then(|| mem.dwords(count_va, 1).map(|c| c[0]));
                        let first: Vec<[u32; 3]> = (0..max_count.min(4))
                            .filter_map(|i| {
                                mem.dwords(args_va + u64::from(i) * stride, 3)
                                    .map(|d| [d[0], d[1], d[2]])
                            })
                            .collect();
                        let total: u64 = (0..max_count.min(65536))
                            .filter_map(|i| mem.dwords(args_va + u64::from(i) * stride, 3))
                            .map(|d| u64::from(d[0]) * u64::from(d[1]) * u64::from(d[2]))
                            .sum();
                        crate::crash::log_line(&format!(
                            "indirect dispatch {:016x}: max_count {max_count}, count {live:?}, stride {stride}, first {first:?}, groups in all records {total}",
                            entry.spirv_hash
                        ));
                    }
                }
                let sgprs = remap_sgprs(
                    sgprs,
                    shadow,
                    st,
                    &entry.user_data_remap,
                    self.uma.as_deref(),
                );
                draw_stats::note_cull_args(entry.spirv_hash, args_va, max_count, mem.dwords(args_va, 3));
                if runner.with_predicate(gpu_pred, || {
                    self.run_dispatch_indirect(
                        runner,
                        entry,
                        &sgprs,
                        buffer,
                        offset,
                        max_count,
                        u64::from(dst_stride),
                        self.args_host_ptr(args_va),
                        (args_va, draw_stats::LAST_CLAMP.get()),
                    )
                }) {
                    self.executed_gpu_dispatches
                        .fetch_add(max_count, Ordering::Relaxed);
                }
            }
            return;
        }
        if matches!(
            layout.args.as_slice(),
            [IndirectArg::Draw] | [IndirectArg::DrawIndexed]
        ) && max_count <= 65536
        {
            let indexed = layout.args[0] == IndirectArg::DrawIndexed;
            let count_ok = if count_va == 0 {
                Some(None)
            } else if runner.draw_indirect_count {
                let cb = self
                    .uma
                    .as_deref()
                    .and_then(|u| u.lock().unwrap().buffer_at(count_va));
                match cb {
                    Some((cbuf, coff, crem)) if crem >= 4 && coff % 4 == 0 => {
                        Some(Some((cbuf, coff)))
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(count_buffer) = count_ok
                && let Some((buffer, offset, dst_stride)) = self.gpu_clamp_indirect(
                    runner,
                    args_va,
                    layout.stride,
                    max_count,
                    if indexed { 2 } else { 1 },
                    0,
                    [0, 0],
                )
            {
                self.draw_indirect(
                    runner,
                    mem,
                    active_pso,
                    shadow,
                    st,
                    strata_gpu::graphics::IndirectDrawArgs {
                        buffer,
                        offset,
                        draw_count: max_count,
                        stride: dst_stride,
                        count_buffer,
                        mesh_tasks: false,
                    },
                    indexed,
                );
                return;
            }
        }
        // Before flushing the GPU batch for a CPU indirect readback, verify
        // that `active_pso` is actually bound and usable (avoiding thousands of
        // wasted `prepare_cpu_read` flushes for hang-guarded or non-mesh PSOs).
        let is_mesh_indirect = layout.args.as_slice() == [IndirectArg::DispatchMesh];
        {
            let needs_resolve = {
                let pipes = self.pipelines.lock().unwrap();
                is_mesh_indirect && active_pso.is_some_and(|k| !pipes.contains_key(&k))
            };
            if needs_resolve && let Some(k) = active_pso {
                resolve_pipeline(k);
            }
            let pipes = self.pipelines.lock().unwrap();
            let usable = match active_pso.and_then(|k| pipes.get(&k)) {
                Some(entry) if is_mesh_indirect => entry.mesh.is_some() || entry.mesh_emu.is_some(),
                Some(_) => true,
                None => false,
            };
            if !usable {
                if is_mesh_indirect {
                    static LOGGED_SKIP: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                    LOGGED_SKIP.get_or_init(|| {
                        crate::crash::log_line(&format!(
                            "ExecuteIndirect([DispatchMesh]): skipped CPU readback (active_pso={active_pso:?}, has_entry={})",
                            active_pso.is_some_and(|k| pipes.contains_key(&k))
                        ));
                    });
                }
                return;
            }
            if is_mesh_indirect && max_count <= 65536 {
                let mesh_mode = active_pso.and_then(|k| {
                    pipes.get(&k).and_then(|e| {
                        if runner.mesh_shader && e.mesh.is_some() {
                            Some(None)
                        } else if !runner.mesh_shader && max_count == 1 {
                            e.mesh_emu.as_ref().map(|emu| {
                                let vert_stride =
                                    u64::from(1 + emu.param_locations.len() as u32) * 16;
                                let per_group_total = u64::from(emu.max_primitives) * 12
                                    + u64::from(emu.max_vertices) * vert_stride;
                                let cap = if per_group_total == 0 {
                                    0
                                } else {
                                    (((32u64 << 20) - strata_shader::geometry::EMU_DUMP_BYTES)
                                        / per_group_total)
                                        .clamp(1, 65535) as u32
                                };
                                // Scratch is reserved on the CPU before the
                                // GPU writes the record, so every draw used
                                // to take the whole 32 MiB cap (most get 0
                                // groups from the title's culling: run G82),
                                // filling an arena every 4 draws and waiting
                                // on the ring (~11% of the replay, G85).
                                // Reserve twice what the record held last
                                // (its memory still has the previous frame's
                                // count), at least 64 groups; the clamp caps
                                // the GPU count to it, so nothing overflows.
                                let hint = mem.dwords(args_va, 1).map_or(u32::MAX, |d| d[0]);
                                let want = if hint > 65535 {
                                    cap
                                } else {
                                    hint.saturating_mul(2).max(64)
                                };
                                let cap = cap.min(want).max(1);
                                Some((cap, emu.max_primitives * 3))
                            })
                        } else {
                            None
                        }
                    })
                });
                drop(pipes);
                match mesh_mode {
                    Some(None) => {
                        let count_ok = if count_va == 0 {
                            Some(None)
                        } else if runner.draw_indirect_count {
                            let cb = self
                                .uma
                                .as_deref()
                                .and_then(|u| u.lock().unwrap().buffer_at(count_va));
                            match cb {
                                Some((cbuf, coff, crem)) if crem >= 4 && coff % 4 == 0 => {
                                    Some(Some((cbuf, coff)))
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(count_buffer) = count_ok
                            && let Some((buffer, offset, dst_stride)) = self.gpu_clamp_indirect(
                                runner,
                                args_va,
                                layout.stride,
                                max_count,
                                0,
                                0,
                                [0, 0],
                            )
                        {
                            self.draw_indirect(
                                runner,
                                mem,
                                active_pso,
                                shadow,
                                st,
                                strata_gpu::graphics::IndirectDrawArgs {
                                    buffer,
                                    offset,
                                    draw_count: max_count,
                                    stride: dst_stride,
                                    count_buffer,
                                    mesh_tasks: true,
                                },
                                false,
                            );
                            return;
                        }
                    }
                    Some(Some((cap, idx_per_group))) if cap > 0 => {
                        if let Some((ind_buf, ind_off, _)) = self.gpu_clamp_indirect(
                            runner,
                            args_va,
                            layout.stride,
                            1,
                            3,
                            count_va,
                            [cap, idx_per_group],
                        ) && let Some(sgprs) = self.push_sgprs(runner, shadow, st)
                        {
                            let pipes = self.pipelines.lock().unwrap();
                            if let Some(key) = active_pso
                                && let Some(entry) = pipes.get(&key)
                            {
                                let ms_sgprs =
                                    mesh_stage_sgprs(entry, sgprs, shadow, st, self.uma.as_deref());
                                let sgprs = remap_sgprs(
                                    sgprs,
                                    shadow,
                                    st,
                                    &entry.user_data_remap,
                                    self.uma.as_deref(),
                                );
                                if runner.with_predicate(gpu_pred, || {
                                    self.run_mesh_inner(
                                        runner,
                                        entry,
                                        &sgprs,
                                        &ms_sgprs,
                                        [cap, 1, 1],
                                        Some((ind_buf, ind_off, cap)),
                                        st,
                                    )
                                }) {
                                    self.executed_draws.fetch_add(1, Ordering::Relaxed);
                                    strata_gpu::perf::record_graphics_pipeline(
                                        key.0,
                                        st.query_acc.gpu_ms,
                                    );
                                }
                            }
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }
        let count = if count_va != 0 {
            // As `DispatchIndirect`: GPU results that alias an image are
            // flushed too, or the count is a stale copy.
            if !self.prepare_cpu_read(mem, runner, count_va, 4) {
                return;
            }
            mem.dwords(count_va, 1).map_or(0, |d| d[0]).min(max_count)
        } else {
            max_count
        };
        if count == 0 {
            return;
        }
        {
            static SEEN_EI: std::sync::Mutex<Vec<(String, u32)>> =
                std::sync::Mutex::new(Vec::new());
            let sig = format!("{:?}", layout.args);
            if let Ok(mut seen) = SEEN_EI.lock()
                && seen.len() < 8
                && !seen.iter().any(|(s, st)| s == &sig && *st == layout.stride)
            {
                seen.push((sig.clone(), layout.stride));
                crate::crash::log_line(&format!(
                    "pcr exec_indirect fallback: args={sig} stride={} max={max_count} count_va={count_va:#x}",
                    layout.stride
                ));
            }
        }
        list_timing::add_pcr_site(3);
        let total_bytes = stride * u64::from(count);
        if !self.prepare_cpu_read(mem, runner, args_va, total_bytes) {
            return;
        }
        let Some(args_bytes) = mem.read(args_va, total_bytes as usize) else {
            self.log_once("ExecuteIndirect: arguments are not title memory");
            return;
        };
        // Fast path: `[IndirectArg::Dispatch]` with `count > 1` shares one PSO,
        // one set of SGPRs, one `bind_images`, and one Vulkan descriptor set.
        if count > 1 && layout.args.as_slice() == [IndirectArg::Dispatch] {
            let mut groups_list: Vec<[u32; 3]> = Vec::with_capacity(count as usize);
            for i in 0..u64::from(count) {
                let off = (i * stride) as usize;
                let at = args_va + i * stride;
                let Some(slice) = args_bytes.get(off..off + 12) else {
                    break;
                };
                let g = [
                    u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
                    u32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]),
                    u32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]),
                ];
                if !g.contains(&0) && direct_groups_ok(g, Some(("ExecuteIndirect", at))) {
                    groups_list.push(g);
                }
            }
            if !groups_list.is_empty() {
                let pipes = self.pipelines.lock().unwrap();
                if let Some(sgprs) = self.push_sgprs(runner, shadow, st)
                    && let Some(entry) = active_pso.and_then(|k| pipes.get(&k))
                {
                    if crate::hang_guard::spirv_skipped(entry.spirv_hash, !runner.ray_query) {
                        static SEEN_SKIP_EI: std::sync::OnceLock<
                            std::sync::Mutex<std::collections::HashSet<u64>>,
                        > = std::sync::OnceLock::new();
                        if SEEN_SKIP_EI
                            .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(entry.spirv_hash)
                        {
                            crate::crash::log_line(&format!(
                                "SPIRV_SKIP_EI hash={:#018x} count={} images={}",
                                entry.spirv_hash,
                                groups_list.len(),
                                entry.images.len()
                            ));
                        }
                        self.log_once(
                            "hang guard: skipped hanging ExecuteIndirect compute SPIR-V on non-RT GPU",
                        );
                        return;
                    }
                    let sgprs = remap_sgprs(
                        sgprs,
                        shadow,
                        st,
                        &entry.user_data_remap,
                        self.uma.as_deref(),
                    );
                    let push = sgprs_to_bytes(&sgprs);
                    let pairs: Vec<(&[u8], [u32; 3])> =
                        groups_list.iter().map(|&g| (&push[..], g)).collect();
                    entry.note_stores(&sgprs, mem);
                    if entry.images.is_empty() {
                        if runner
                            .deferrable(|| {
                                runner.dispatch_spirv_bound_batch(
                                    entry.spirv_hash,
                                    &entry.spirv,
                                    &pairs,
                                    &Default::default(),
                                )
                            })
                            .is_ok()
                        {
                            self.executed_gpu_dispatches
                                .fetch_add(groups_list.len() as u32, Ordering::Relaxed);
                        }
                    } else {
                        let mut textures = self.textures.lock().unwrap();
                        let t_bind = std::time::Instant::now();
                        if let Ok((bindings, writes)) =
                            bind_images(entry, &sgprs, &mut textures, runner, mem)
                        {
                            list_timing::add_bind(t_bind.elapsed().as_micros() as u64);
                            if runner
                                .deferrable(|| {
                                    runner.dispatch_spirv_bound_batch(
                                        entry.spirv_hash,
                                        &entry.spirv,
                                        &pairs,
                                        &bindings,
                                    )
                                })
                                .is_ok()
                            {
                                self.executed_gpu_dispatches
                                    .fetch_add(groups_list.len() as u32, Ordering::Relaxed);
                                let write = |a: u64, b: &[u8]| mem.write(a, b);
                                let read_wb = |a: u64, n: usize| mem.read_for_write_back(a, n);
                                for t in writes {
                                    let _ = textures
                                        .write_back_later(runner, t, None, &write, &read_wb);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        for i in 0..u64::from(count) {
            let mut off = (i * stride) as usize;
            let mut at = args_va + i * stride;
            for arg in &layout.args {
                let bytes = arg.bytes() as usize;
                let Some(slice) = args_bytes.get(off..off + bytes) else {
                    self.log_once("ExecuteIndirect: arguments are not title memory");
                    return;
                };
                let n_dw = bytes / 4;
                let mut stack_d = [0u32; 32];
                let heap_d;
                let d: &[u32] = if n_dw <= stack_d.len() {
                    for (slot, c) in stack_d[..n_dw].iter_mut().zip(slice.chunks_exact(4)) {
                        *slot = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                    &stack_d[..n_dw]
                } else {
                    heap_d = slice
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect::<Vec<u32>>();
                    &heap_d
                };
                off += bytes;
                match *arg {
                    IndirectArg::Draw | IndirectArg::DrawIndexed
                        if !indirect_draw_ok(d[0], d[1]) =>
                    {
                        self.log_once("ExecuteIndirect: draw count exceeds safety limit");
                    }
                    IndirectArg::Draw => {
                        let args = DrawArgs {
                            vertex_count: d[0],
                            instance_count: d[1],
                            first_vertex: d[2],
                            first_instance: d[3],
                        };
                        self.draw(runner, mem, active_pso, shadow, st, args, None);
                    }
                    IndirectArg::DrawIndexed => {
                        let args = DrawArgs {
                            vertex_count: d[0],
                            instance_count: d[1],
                            first_vertex: d[2],
                            first_instance: d[4],
                        };
                        self.draw(runner, mem, active_pso, shadow, st, args, Some(d[3] as i32));
                    }
                    IndirectArg::Dispatch => {
                        if !direct_groups_ok([d[0], d[1], d[2]], Some(("ExecuteIndirect", at))) {
                            at += u64::from(arg.bytes());
                            continue;
                        }
                        let pipes = self.pipelines.lock().unwrap();
                        if let Some(sgprs) = self.push_sgprs(runner, shadow, st)
                            && let Some(entry) = active_pso.and_then(|k| pipes.get(&k))
                        {
                            let sgprs = remap_sgprs(
                                sgprs,
                                shadow,
                                st,
                                &entry.user_data_remap,
                                self.uma.as_deref(),
                            );
                            if self.run_dispatch(runner, entry, &sgprs, [d[0], d[1], d[2]]) {
                                self.executed_gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    IndirectArg::DispatchMesh => {
                        self.dispatch_mesh(runner, mem, active_pso, shadow, st, [d[0], d[1], d[2]]);
                    }
                    IndirectArg::DispatchRays => {
                        let q = |k: usize| u64::from(d[k]) | (u64::from(d[k + 1]) << 32);
                        self.dispatch_rays(
                            runner,
                            mem,
                            active_pso,
                            shadow,
                            st,
                            (q(0), q(2)),
                            (q(4), q(6), q(8)),
                            (q(10), q(12), q(14)),
                            (q(16), q(18), q(20)),
                            [d[22], d[23], d[24]],
                        );
                    }
                    IndirectArg::VertexBuffer { slot } => {
                        let s = slot as usize;
                        if st.vertex_buffers.len() <= s {
                            st.vertex_buffers.resize(s + 1, None);
                        }
                        let va = u64::from(d[0]) | (u64::from(d[1]) << 32);
                        st.vertex_buffers[s] = (va != 0).then_some((va, d[2], d[3]));
                    }
                    IndirectArg::IndexBuffer => {
                        let va = u64::from(d[0]) | (u64::from(d[1]) << 32);
                        st.index = (va != 0).then_some((va, d[2], if d[3] == 42 { 4 } else { 2 }));
                    }
                    IndirectArg::Constants { sgpr, .. } => {
                        for (k, &v) in d.iter().enumerate() {
                            if let Some(s) = shadow.get_mut(sgpr as usize + k) {
                                *s = v;
                            }
                        }
                    }
                    IndirectArg::RootAddress { sgpr } => {
                        for (k, &v) in d.iter().take(2).enumerate() {
                            if let Some(s) = shadow.get_mut(sgpr as usize + k) {
                                *s = v;
                            }
                        }
                    }
                }
                at += u64::from(arg.bytes());
            }
        }
    }
}

/// Title memory as the acceleration-structure builder reads and writes it.
fn mem_reader<'a>(
    mem: &'a TitleMemory<'a>,
    runner: &'a ComputeRunner,
) -> crate::d3d12_rt::Memory<'a> {
    crate::d3d12_rt::Memory {
        read: Box::new(move |a, n| {
            mem.sync_for_read(runner, a, n as u64);
            mem.read(a, n)
        }),
        write: Box::new(move |a, b| mem.write(a, b)),
    }
}

unsafe extern "system" fn queue_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_NOINTERFACE;
    }
    unsafe {
        queue_add_ref(this);
        *out = this;
    }
    S_OK
}

unsafe extern "system" fn queue_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12CommandQueueX) };
    obj.header.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn queue_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12CommandQueueX) };
    let prev = obj.header.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let q = unsafe { Box::from_raw(this as *mut D3D12CommandQueueX) };
        if let Some(runner) = &q.gpu_runner {
            let _replay = q.replay_guard.lock().unwrap_or_else(|e| e.into_inner());
            // Images are shared by a device's queues: the last owner frees them.
            if Arc::strong_count(&q.textures) == 1 {
                q.textures.lock().unwrap().destroy(runner);
            }
            {
                let mut m = q.mesh_scratch.lock().unwrap();
                let arenas: Vec<VramArena> = m
                    .cur
                    .take()
                    .map(|(a, _)| a)
                    .into_iter()
                    .chain(m.retired.drain(..).map(|(a, _)| a))
                    .collect();
                for a in arenas {
                    // Freed once the work still using it is done.
                    runner.free_bda_buffer(a.0);
                }
            }
            if let Some(uma) = &q.uma {
                let mut s = q.scratch.lock().unwrap();
                let arenas: Vec<ScratchArena> = s
                    .cur
                    .take()
                    .map(|(a, _)| a)
                    .into_iter()
                    .chain(s.retired.drain(..).map(|(a, _)| a))
                    .collect();
                if !arenas.is_empty() {
                    // Their work may still be on the GPU.
                    let _ = runner.flush_batch();
                    let mut u = uma.lock().unwrap();
                    for a in arenas {
                        u.free_allocation(runner, a.va);
                    }
                }
            }
        }
        drop(q);
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn queue_execute_command_lists(
    this: *mut c_void,
    num_lists: u32,
    lists: *const *mut c_void,
) {
    if lists.is_null() || num_lists == 0 {
        return;
    }
    // Title memory the GPU missed since the last submission is pinned now.
    crate::pin_demand::drain();
    let queue = unsafe { &*(this as *const D3D12CommandQueueX) };
    let slice = unsafe { std::slice::from_raw_parts(lists, num_lists as usize) };
    let live: Vec<&D3D12CommandListX> = slice
        .iter()
        .filter(|p| !p.is_null())
        .map(|&p| unsafe { &*(p as *const D3D12CommandListX) })
        .collect();
    if live.len() > 1 {
        // Multi-list batches go through the translation pool and, when
        // every list is compute-only, parallel command-buffer recording.
        let batch = live
            .iter()
            .map(|cl| {
                let guard = cl.list.lock().unwrap();
                let mut copy = ThinCommandList::new();
                for cmd in guard.commands() {
                    copy.push(cmd.clone());
                }
                copy.hoisted_clamps = guard.hoisted_clamps.clone();
                copy
            })
            .collect();
        queue.execute_command_lists(batch);
        return;
    }
    for cl in live {
        let guard = cl.list.lock().unwrap();
        queue.execute_prepared_thin(&guard);
    }
}

unsafe extern "system" fn queue_present_x(
    this: *mut c_void,
    plane_count: u32,
    planes: *const c_void,
    _params: *const c_void,
) -> i32 {
    let queue = unsafe { &*(this as *const D3D12CommandQueueX) };
    queue.frame_clock.lock().unwrap().record_present_x();
    unsafe { crate::thunks::present_frame(plane_count, planes) }
}

// ============================================================================
// ID3D12DeviceX COM VTable
// ============================================================================

#[repr(C)]
pub struct DeviceVTable {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub create_command_queue: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> i32,
    pub create_command_list: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> i32,
    pub create_committed_resource:
        unsafe extern "system" fn(*mut c_void, u64, *const c_void, *mut *mut c_void) -> i32,
    pub create_fence:
        unsafe extern "system" fn(*mut c_void, u64, u32, *const c_void, *mut *mut c_void) -> i32,
}

#[repr(C)]
pub struct D3D12DeviceX {
    pub header: ComHeader<DeviceVTable>,
    replay_guard: Arc<Mutex<()>>,
}

static DEVICE_VTABLE: DeviceVTable = DeviceVTable {
    query_interface: dev_qi,
    add_ref: dev_add_ref,
    release: dev_release,
    create_command_queue: dev_create_command_queue,
    create_command_list: dev_create_command_list,
    create_committed_resource: dev_create_committed_resource,
    create_fence: dev_create_fence,
};

impl D3D12DeviceX {
    pub fn new_boxed() -> *mut Self {
        Box::into_raw(Box::new(Self {
            header: ComHeader {
                vtable: &DEVICE_VTABLE,
                ref_count: AtomicU32::new(1),
            },
            replay_guard: Arc::new(Mutex::new(())),
        }))
    }
}

unsafe extern "system" fn dev_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_NOINTERFACE;
    }
    unsafe {
        dev_add_ref(this);
        *out = this;
    }
    S_OK
}

unsafe extern "system" fn dev_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12DeviceX) };
    obj.header.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn dev_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3D12DeviceX) };
    let prev = obj.header.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut D3D12DeviceX)) };
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn dev_create_command_queue(
    this: *mut c_void,
    _desc: *const c_void,
    _riid: *const c_void,
    out_queue: *mut *mut c_void,
) -> i32 {
    if out_queue.is_null() {
        return E_NOINTERFACE;
    }
    let queue = D3D12CommandQueueX::new_boxed();
    unsafe {
        (*queue).replay_guard = Arc::clone(&(*(this as *const D3D12DeviceX)).replay_guard);
        *out_queue = queue as *mut c_void;
    }
    S_OK
}

unsafe extern "system" fn dev_create_command_list(
    _this: *mut c_void,
    _node_mask: u32,
    _list_type: u32,
    _alloc: *mut c_void,
    _init_pso: *mut c_void,
    _riid: *const c_void,
    out_list: *mut *mut c_void,
) -> i32 {
    if out_list.is_null() {
        return E_NOINTERFACE;
    }
    unsafe { *out_list = D3D12CommandListX::new_boxed() as *mut c_void };
    S_OK
}

unsafe extern "system" fn dev_create_committed_resource(
    _this: *mut c_void,
    size_bytes: u64,
    _riid: *const c_void,
    out_res: *mut *mut c_void,
) -> i32 {
    if out_res.is_null() {
        return E_NOINTERFACE;
    }
    unsafe { *out_res = D3D12ResourceX::new_boxed(size_bytes as usize, 0) as *mut c_void };
    S_OK
}

unsafe extern "system" fn dev_create_fence(
    _this: *mut c_void,
    initial_value: u64,
    _flags: u32,
    _riid: *const c_void,
    out_fence: *mut *mut c_void,
) -> i32 {
    if out_fence.is_null() {
        return E_NOINTERFACE;
    }
    unsafe { *out_fence = D3D12FenceX::new_boxed(initial_value) as *mut c_void };
    S_OK
}

#[cfg(test)]
mod tests {
    #[test]
    fn indirect_draw_boundaries() {
        assert!(super::indirect_draw_ok(16_777_216, 1));
        assert!(!super::indirect_draw_ok(u32::MAX, 1));
        assert!(!super::indirect_draw_ok(3, 65_536));
    }

    #[test]
    fn dispatch_group_boundaries() {
        let axes = [65535; 3];
        assert!(super::groups_fit([65535, 1, 1], axes, 65535));
        assert!(!super::groups_fit([65536, 1, 1], axes, 100000));
        assert!(!super::groups_fit([256, 256, 1], axes, 65535));
        assert!(super::direct_groups_ok([1_310_720, 1, 1], Some(0)));
        assert!(!super::direct_groups_ok([3_516_214_472, 1, 1], Some(0)));
        // Product wraps to zero with unchecked u64 multiplication.
        assert!(!super::groups_fit(
            [1 << 31, 1 << 31, 4],
            [u32::MAX; 3],
            4_194_304
        ));
    }

    use super::*;

    #[test]
    fn a_scratch_arena_stays_busy_until_the_submission_after_its_retirement() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        // Retired now: the draw recorded next goes into submission `mark`,
        // which is not made yet. The old test (every submission before
        // `mark` done) passed here with nothing in flight (G139).
        let mark = runner.submission_mark();
        assert!(runner.submissions_done_before(mark));
        assert!(!D3D12CommandQueueX::arena_idle(&runner, mark));
        D3D12CommandQueueX::arena_wait(&runner, mark).unwrap();
        // An arena retired before a submission that has finished is free.
        let later = runner.submission_mark();
        assert!(
            later == mark || D3D12CommandQueueX::arena_idle(&runner, mark),
            "submission {mark} made and waited for, still busy"
        );
    }

    #[test]
    fn rejected_vulkan_sparse_ranges_do_not_change_uma_mappings() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let Some((_, tiles, _)) = runner.sparse_rgba8_tiling().unwrap() else {
            eprintln!("no Vulkan RGBA8 sparse tiling: skipped");
            return;
        };
        let runner = Arc::new(runner);
        let uma = Arc::new(Mutex::new(UmaManager::new()));
        let queue =
            D3D12CommandQueueX::new_boxed_with_memory(Arc::clone(&runner), Arc::clone(&uma));
        // SAFETY: the test owns the only reference to the new queue.
        let queue = unsafe { Box::from_raw(queue) };
        let src = 0x9800_0000;
        let dst = 0x9900_0000;
        let bind = |start_tile| ThinCommand::UpdateTileMappings {
            resource_va: src,
            start_tile,
            tile_count: 1,
            heap_va: 0,
            heap_start_tile: 0,
            unbind: false,
        };
        let mut list = ThinCommandList::new();
        list.push(bind(0));
        list.push(bind(tiles));
        list.push(ThinCommand::CopyTileMappings {
            dst_va: dst,
            src_va: src,
            tile_count: tiles + 1,
        });
        queue.execute_thin(&list);
        assert!(runner.sparse_image_info(src).is_some());
        assert!(runner.sparse_image_info(dst).is_none());
        assert_eq!(uma.lock().unwrap().sparse_pool.active_tile_count(), 1);
        runner.release_sparse_resource(src).unwrap();
    }

    #[test]
    fn raw_memory_barrier_ignores_unused_physical_pointer_types() {
        let mut words = vec![0x0723_0203, 0x0001_0600, 0, 8, 0];
        words.extend([(4 << 16) | 32, 1, 5349, 2]); // OpTypePointer
        words.extend([(4 << 16) | 124, 2, 3, 4]); // Scalar OpBitcast
        assert!(!spirv_may_access_raw_memory(&words));
        words.extend([(4 << 16) | 124, 1, 6, 7]); // Physical pointer OpBitcast
        assert!(spirv_may_access_raw_memory(&words));
    }

    #[cfg(windows)]
    #[test]
    fn image_written_bytes_reach_a_raw_shader_through_the_uma_mirror() {
        use crate::d3d12_types::{
            DIMENSION_TEXTURE2D, ResourceDesc, ViewResource, image_descriptor,
        };
        use strata_shader::descriptor::ImageKind;

        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        if runner.min_host_pointer_alignment == 0 {
            eprintln!("no Vulkan host-memory import: skipped");
            return;
        }
        let runner = Arc::new(runner);
        let uma = Arc::new(Mutex::new(UmaManager::new()));
        let va = 0x9000_0000;
        let bda = uma
            .lock()
            .unwrap()
            .alloc_shadowed_mirror(&runner, va, 65_536)
            .unwrap()
            .host_bda;
        let queue =
            D3D12CommandQueueX::new_boxed_with_memory(Arc::clone(&runner), Arc::clone(&uma));
        // SAFETY: the new queue's only reference is owned by the test.
        let queue = unsafe { Box::from_raw(queue) };
        let mem = TitleMemory {
            uma: Some(&uma),
            runner: Some(&runner),
        };
        let res = ViewResource {
            gpu_va: va,
            desc: ResourceDesc {
                dimension: DIMENSION_TEXTURE2D,
                width: 2,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28, // R8G8B8A8_UNORM
                sample_count: 1,
                ..Default::default()
            },
        };
        let image = image_descriptor(&res, 0, ImageKind::Tex2D, 0, 1, 0, 1, 0x1688).unwrap();
        let read = |addr, len| mem.read_for_write_back(addr, len);
        let write = |addr, bytes: &[u8]| mem.write(addr, bytes);
        {
            let mut textures = queue.textures.lock().unwrap();
            let target = textures.color_target(&runner, image, &read).unwrap();
            // scatter_upload interprets the first two pixels as (offset, value).
            let data = [0, 0, 0, 0, 0x11, 0x22, 0x33, 0x44];
            runner.upload_image_levels(target, &data, 1).unwrap();
            textures
                .write_back_later(&runner, image, None, &write, &read)
                .unwrap();
            assert_eq!(
                textures.late_write_back_count(),
                usize::from(queue.defer_image_write_back)
            );
        }
        let shader: Vec<_> = strata_runtime_shaders::SCATTER_UPLOAD_SPV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert!(spirv_may_access_raw_memory(&shader));
        let key = PipelineKey(0xA11A5);
        queue.register_pipeline(key, shader);
        let out = runner.alloc_bda_buffer(4).unwrap();
        let mut push = [0; 32];
        push[..5].copy_from_slice(&[
            out.bda as u32,
            (out.bda >> 32) as u32,
            bda as u32,
            (bda >> 32) as u32,
            1,
        ]);
        assert!(queue.run_dispatch(
            &runner,
            &queue.pipelines.lock().unwrap()[&key],
            &push,
            [1, 1, 1]
        ));
        let result = unsafe { out.as_slice::<u32>(1)[0] };
        runner.free_bda_buffer(out);
        queue.textures.lock().unwrap().destroy(&runner);
        uma.lock().unwrap().destroy_all(&runner);
        assert_eq!(result, 0x4433_2211);
    }

    #[test]
    fn single_compute_list_records_dependent_dispatches_together() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let runner = Arc::new(runner);
        let queue = D3D12CommandQueueX::new_boxed_with_runner(Some(Arc::clone(&runner)));
        // SAFETY: the new queue's only reference is owned by the test.
        let queue = unsafe { Box::from_raw(queue) };
        let shader = strata_runtime_shaders::SCATTER_UPLOAD_SPV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let key = PipelineKey(1);
        queue.register_pipeline(key, shader);
        let out = runner.alloc_bda_buffer(16).unwrap();
        let mut list = ThinCommandList::new();
        list.push(ThinCommand::BindPipeline(key));
        for (count, value) in [(4, 7), (1, 9)] {
            list.push_sgprs(
                0,
                &[
                    out.bda as u32,
                    (out.bda >> 32) as u32,
                    0,
                    0,
                    count,
                    1,
                    value,
                    0,
                ],
            );
            list.push(ThinCommand::Dispatch {
                x: 1,
                y: 1,
                z: 1,
                is_thread_count: false,
            });
        }
        let optimized = queue.execute_parallel(&[list]);
        let result = unsafe { out.as_slice::<u32>(4) }.to_vec();
        runner.free_bda_buffer(out);
        assert!(optimized);
        assert_eq!(result, [9, 7, 7, 7]);
        assert_eq!(queue.executed_gpu_dispatches.load(Ordering::Relaxed), 2);
        assert_eq!(queue.submitted_lists.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn com_vtable_roundtrip_records_thin_commands_and_executes() {
        unsafe {
            let dev = D3D12DeviceX::new_boxed();
            let dev_vt = (*dev).header.vtable;

            let mut queue_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dev_vt.create_command_queue)(
                    dev as *mut c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut queue_ptr
                ),
                S_OK
            );
            let queue = queue_ptr as *mut D3D12CommandQueueX;

            let mut list_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dev_vt.create_command_list)(
                    dev as *mut c_void,
                    0,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut list_ptr
                ),
                S_OK
            );
            let list = list_ptr as *mut D3D12CommandListX;
            let list_vt = (*list).header.vtable;

            // Record through C-ABI COM vtable
            (list_vt.set_pipeline_state)(list_ptr, 0xCAFE_BABE);
            (list_vt.set_pipeline_state)(list_ptr, 0xCAFE_BABE); // redundant -> deduplicated
            let sgprs = [1u32, 2, 3, 4];
            (list_vt.set_compute_root_32bit_constants)(list_ptr, 0, 4, sgprs.as_ptr(), 0);
            (list_vt.dispatch)(list_ptr, 4, 1, 1);
            (list_vt.draw_indirect)(list_ptr, 0x7F00_0000, 10_000, 16);
            assert_eq!((list_vt.close)(list_ptr), S_OK);

            // Submit via CommandQueue COM vtable
            let lists = [list_ptr];
            ((*queue).header.vtable.execute_command_lists)(queue_ptr, 1, lists.as_ptr());

            assert_eq!((*queue).submitted_lists.load(Ordering::Relaxed), 1);
            assert_eq!((*queue).submitted_commands.load(Ordering::Relaxed), 4); // 1 bind + push + dispatch + indirect
            assert_eq!((*queue).hoisted_clamps.load(Ordering::Relaxed), 1);

            assert_eq!((list_vt.release)(list_ptr), 0);
            assert_eq!(((*queue).header.vtable.release)(queue_ptr), 0);
            assert_eq!((dev_vt.release)(dev as *mut c_void), 0);
        }
    }
}

/// Maps D3D12 `ResolveSubresourceRegion` `(dxgi_format, d3d12_resolve_mode, src_bpe, dst_bpe)`
/// to `msaa_resolve.slang`'s `format_mode`:
/// `0` = RGBA8_UNORM avg, `1` = RGBA32F avg, `2` = R32F depth min, `3` = R32F depth max.
pub(crate) fn resolve_shader_format_mode(
    dxgi_format: u32,
    d3d12_resolve_mode: u32,
    src_bpe: u32,
    dst_bpe: u32,
) -> Option<u32> {
    if src_bpe != dst_bpe {
        return None;
    }
    // D3D12_RESOLVE_MODE: 1=MIN, 2=MAX, 3=AVERAGE (0, DECOMPRESS, is a
    // sample-preserving copy and never reaches the shader). The guest's
    // format must be typed: the shader's per-mode arithmetic is only right
    // for the formats listed. Integer, SNORM, sRGB and packed formats would
    // need their own conversions and are reported unsupported.
    match (d3d12_resolve_mode, dxgi_format) {
        // R32_FLOAT, D32_FLOAT: min / max as f32.
        (1, 40 | 41) if src_bpe == 4 => Some(2),
        (2, 40 | 41) if src_bpe == 4 => Some(3),
        // R8G8B8A8_UNORM, B8G8R8A8_UNORM, B8G8R8X8_UNORM: per-byte average.
        (3, 28 | 87 | 88) if src_bpe == 4 => Some(0),
        // R32G32B32A32_FLOAT: per-channel f32 average.
        (3, 2) if src_bpe == 16 => Some(1),
        _ => None,
    }
}

#[cfg(test)]
mod resolve_mode_tests {
    use super::resolve_shader_format_mode;

    #[test]
    fn maps_supported_resolve_formats_and_modes() {
        assert_eq!(resolve_shader_format_mode(28, 3, 4, 4), Some(0));
        assert_eq!(resolve_shader_format_mode(2, 3, 16, 16), Some(1));
        assert_eq!(resolve_shader_format_mode(40, 1, 4, 4), Some(2));
        assert_eq!(resolve_shader_format_mode(40, 2, 4, 4), Some(3));
        assert_eq!(resolve_shader_format_mode(40, 3, 4, 4), None);
        assert_eq!(resolve_shader_format_mode(28, 3, 4, 8), None);
        assert_eq!(resolve_shader_format_mode(28, 99, 4, 4), None);
        // Untyped, integer, sRGB, packed-float and decompress requests are
        // not averaged byte-wise.
        assert_eq!(resolve_shader_format_mode(0, 3, 4, 4), None);
        assert_eq!(resolve_shader_format_mode(27, 3, 4, 4), None);
        assert_eq!(resolve_shader_format_mode(29, 3, 4, 4), None);
        assert_eq!(resolve_shader_format_mode(26, 3, 4, 4), None);
        assert_eq!(resolve_shader_format_mode(42, 1, 4, 4), None);
        assert_eq!(resolve_shader_format_mode(3, 3, 16, 16), None);
        assert_eq!(resolve_shader_format_mode(28, 0, 4, 4), None);
        assert_eq!(resolve_shader_format_mode(39, 1, 4, 4), None);
        assert_eq!(resolve_shader_format_mode(87, 3, 4, 4), Some(0));
    }
}

#[cfg(test)]
mod deferred_pipeline_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn a_deferred_pipeline_runs_once_when_a_list_first_binds_it() {
        static RUNS: AtomicUsize = AtomicUsize::new(0);
        let key = PipelineKey(0xdef0_0000_0000_0001);
        let unbound = PipelineKey(0xdef0_0000_0000_0002);
        defer_pipeline(
            key,
            Box::new(|| {
                RUNS.fetch_add(1, Ordering::SeqCst);
            }),
        );
        defer_pipeline(unbound, Box::new(|| panic!("never bound")));
        let mut list = ThinCommandList::new();
        list.push(ThinCommand::BindPipeline(key));
        resolve_bound_pipelines([&list]);
        resolve_bound_pipelines([&list]);
        resolve_pipeline(key);
        assert_eq!(RUNS.load(Ordering::SeqCst), 1);
        assert!(!DEFERRED.lock().unwrap().contains_key(&key));
        assert!(DEFERRED.lock().unwrap().contains_key(&unbound));
        DEFERRED.lock().unwrap().remove(&unbound);
        DEFERRED_LEN.fetch_sub(1, Ordering::Release);
    }

    #[test]
    fn a_second_resolver_waits_for_the_running_job() {
        let key = PipelineKey(0xdef0_0000_0000_0003);
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&done);
        defer_pipeline(
            key,
            Box::new(move || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                flag.store(true, Ordering::SeqCst);
            }),
        );
        let first = std::thread::spawn(move || resolve_pipeline(key));
        std::thread::sleep(std::time::Duration::from_millis(10));
        resolve_pipeline(key);
        assert!(done.load(Ordering::SeqCst));
        first.join().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn readable_spans_adjacent_committed_regions() {
        unsafe extern "system" {
            fn VirtualAlloc(
                addr: *mut c_void,
                size: usize,
                alloc_type: u32,
                protect: u32,
            ) -> *mut c_void;
            fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
            fn VirtualProtect(
                addr: *mut c_void,
                size: usize,
                new_protect: u32,
                old: *mut u32,
            ) -> i32;
        }
        const MEM_RESERVE: u32 = 0x2000;
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RELEASE: u32 = 0x8000;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_READONLY: u32 = 0x02;
        const PAGE_NOACCESS: u32 = 0x01;
        let page = 0x10000usize; // 64 KiB
        let base =
            unsafe { VirtualAlloc(std::ptr::null_mut(), page * 3, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!base.is_null());
        let p0 = unsafe { VirtualAlloc(base, page, MEM_COMMIT, PAGE_READWRITE) };
        let p1 = unsafe { VirtualAlloc(base.add(page), page, MEM_COMMIT, PAGE_READONLY) };
        let p2 = unsafe { VirtualAlloc(base.add(page * 2), page, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!p0.is_null() && !p1.is_null() && !p2.is_null());
        // Different protections create distinct VirtualQuery regions; all three are readable.
        assert!(readable(base as u64, page * 3));
        // Making the middle region PAGE_NOACCESS must fail the multi-region check.
        let mut old = 0u32;
        assert_ne!(
            unsafe { VirtualProtect(p1, page, PAGE_NOACCESS, &mut old) },
            0
        );
        assert!(!readable(base as u64, page * 3));
        assert!(readable(base as u64, page));
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }

    #[cfg(windows)]
    #[test]
    fn title_memory_read_and_write_resolve_physical_page_aliases() {
        unsafe extern "system" {
            fn VirtualAlloc(
                addr: *mut c_void,
                size: usize,
                alloc_type: u32,
                protect: u32,
            ) -> *mut c_void;
            fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
        }
        const MEM_COMMIT_RESERVE: u32 = 0x3000;
        const MEM_RELEASE: u32 = 0x8000;
        const PAGE_READWRITE: u32 = 0x04;
        let page = strata_gpu::memory::AddressSpace::PAGE_SIZE as usize;
        let win_a = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                page,
                MEM_COMMIT_RESERVE,
                PAGE_READWRITE,
            )
        };
        let win_b = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                page,
                MEM_COMMIT_RESERVE,
                PAGE_READWRITE,
            )
        };
        assert!(!win_a.is_null() && !win_b.is_null());

        let va_a = win_a as u64;
        let va_b = win_b as u64;
        let payload = [0x11u8, 0x22, 0x33, 0x44, 0xde, 0xad, 0xbe, 0xef];
        unsafe {
            std::ptr::copy_nonoverlapping(payload.as_ptr(), win_a.cast::<u8>().add(64), 8);
        }

        let uma = Mutex::new(UmaManager::new());
        {
            let mut u = uma.lock().unwrap();
            u.address_space.map_physical_view(0x42, va_a);
            u.address_space.map_physical_view(0x42, va_b);
        }
        let mem = TitleMemory {
            uma: Some(&uma),
            runner: None,
        };
        assert_eq!(mem.read(va_b + 64, 8).as_deref(), Some(&payload[..]));

        let updated = [0xaa, 0xbb, 0xcc, 0xdd];
        assert!(mem.write(va_a + 128, &updated));
        assert_eq!(mem.read(va_b + 128, 4).as_deref(), Some(&updated[..]));

        unsafe {
            VirtualFree(win_a, 0, MEM_RELEASE);
            VirtualFree(win_b, 0, MEM_RELEASE);
        }
    }
}

/// Whether `cmd` leaves batched GPU work and owed write-backs pending: it
/// only sets state, or draws and dispatches on the GPU (reading indirect
/// arguments and predicates settles first, in `sync_for_read`). Anything
/// else may read or write on the CPU what that work touches.
fn stays_on_gpu(cmd: &ThinCommand) -> bool {
    matches!(
        cmd,
        ThinCommand::BindPipeline(_)
            | ThinCommand::PushUserSgprs { .. }
            | ThinCommand::Dispatch { .. }
            | ThinCommand::DispatchIndirect { .. }
            | ThinCommand::DispatchMesh { .. }
            | ThinCommand::DrawInstanced { .. }
            | ThinCommand::DrawIndexedInstanced { .. }
            | ThinCommand::DrawIndirect { .. }
            | ThinCommand::ExecuteIndirect { .. }
            | ThinCommand::ClearImage { .. }
            | ThinCommand::CopyMemory { .. }
            | ThinCommand::FillMemory { .. }
            | ThinCommand::SetRenderTargets(_)
            | ThinCommand::BindTargets { .. }
            | ThinCommand::SetViewport(_)
            | ThinCommand::SetViewports(_)
            | ThinCommand::SetScissor(_)
            | ThinCommand::SetScissors(_)
            | ThinCommand::SetStencilRef(_)
            | ThinCommand::SetFrontAndBackStencilRef(..)
            | ThinCommand::SetBlendFactor(_)
            | ThinCommand::SetTopology(_)
            | ThinCommand::SetIndexBuffer { .. }
            | ThinCommand::SetIndexBuffer8 { .. }
            | ThinCommand::SetVertexBuffers { .. }
            | ThinCommand::SetRootLayout { .. }
            | ThinCommand::SetDepthBounds { .. }
            | ThinCommand::SetShadingRate { .. }
            | ThinCommand::SetShadingRateImage { .. }
            | ThinCommand::SetStreamOutputTargets { .. }
            | ThinCommand::SetPredication { .. }
            | ThinCommand::BeginQuery { .. }
            | ThinCommand::WriteTimestamp { .. }
            | ThinCommand::WriteU64 { .. }
            | ThinCommand::EndQuery { query_type: 2, .. }
            | ThinCommand::ResourceBarrier { .. }
    )
}

/// Draws aimed at the surface the title last presented, by outcome, for
/// the periodic present log: run, failed, and no translated pipeline.
/// The list's depth-stencil state on a draw's pipeline state: the depth
/// bounds range, tested only where the pipeline enables the test (D3D12's
/// `DepthBoundsTestEnable`; pipelines of unknown origin keep the list's
/// word alone), and the diagnostic switches `STRATA_STENCIL_OFF=1` (no
/// stencil test on any draw) and `STRATA_PSO_STENCIL_REF=1` (the console
/// depth-stencil options' front test reference instead of `OMSetStencilRef`).
fn apply_list_depth_stencil(state: &mut strata_gpu::graphics::GraphicsPsoState, st: &DrawState) {
    static STENCIL_OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static PSO_REF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some((min_d, max_d)) = st.depth_bounds
        && state.pso_depth_bounds != Some(false)
    {
        state.depth_bounds_test_enable = true;
        state.min_depth_bounds = min_d;
        state.max_depth_bounds = max_d;
    }
    if state.pso_depth_bounds == Some(false) {
        state.depth_bounds_test_enable = false;
    }
    if *PSO_REF.get_or_init(|| crate::envx::var("STRATA_PSO_STENCIL_REF").is_ok_and(|v| v == "1"))
        && let Some(refs) = state.pso_stencil_refs
    {
        state.stencil_reference = u32::from(refs[0]);
    }
    if *STENCIL_OFF.get_or_init(|| crate::envx::var("STRATA_STENCIL_OFF").is_ok_and(|v| v == "1")) {
        state.stencil_test_enable = false;
    }
}

/// A stencil face in short: fail/depth-fail/pass ops, compare, masks.
fn stencil_face_text(f: &ash::vk::StencilOpState) -> String {
    format!(
        "{:?}/{:?}/{:?} {:?} r{:#x} w{:#x}",
        f.fail_op, f.depth_fail_op, f.pass_op, f.compare_op, f.compare_mask, f.write_mask
    )
}

pub(crate) mod present_target {
    use std::sync::atomic::{AtomicU64, Ordering};

    static BASE: AtomicU64 = AtomicU64::new(0);
    /// The surface presented before [`BASE`]: titles alternate two or
    /// three, and a frame draws into the one it presents next.
    static PREV: AtomicU64 = AtomicU64::new(0);
    static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static OTHER: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn set_base(words: &[u32; 8]) {
        let base = strata_shader::descriptor::ImageDescriptor::decode(*words).base_address;
        let old = BASE.swap(base, Ordering::Relaxed);
        if old != base {
            PREV.store(old, Ordering::Relaxed);
        }
    }

    /// Whether `base` is one of the surfaces the title presents.
    fn presented(base: u64) -> bool {
        base != 0 && (base == BASE.load(Ordering::Relaxed) || base == PREV.load(Ordering::Relaxed))
    }

    /// Whether any presented surface has been registered for feed diagnostics.
    pub(super) fn wants_reads() -> bool {
        BASE.load(Ordering::Relaxed) != 0
    }

    std::thread_local! {
        /// The sampled T#s the last `bind_images` on this thread bound:
        /// (base, format, width, height, whether a view was made).
        pub(crate) static READS: std::cell::RefCell<Vec<(u64, u16, u32, u32, bool)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// For a draw into a presented surface, now and then: what it read, and
    /// whether a draw (`d`) or dispatch (`c`) wrote each since the last
    /// present log (a black screen starts at the first input nothing wrote
    /// or that cannot be read).
    pub(super) fn report_inputs(st: &super::DrawState, looked_up: usize) -> Vec<u64> {
        let targets: Vec<u64> = st
            .colors
            .iter()
            .flatten()
            .map(|w| strata_shader::descriptor::ImageDescriptor::decode(*w).base_address)
            .collect();
        report_pass('d', &targets, looked_up)
    }

    /// Surfaces feeding the presented one, each with how many passes from
    /// it (`STRATA_TRACE_INPUTS`, 0 = the presented surface) and how many
    /// of its writing passes were seen.
    static FEEDS: std::sync::Mutex<Vec<(u64, u32, u64)>> = std::sync::Mutex::new(Vec::new());
    const FEED_DEPTH: u32 = 6;
    type PassInputs = (char, Vec<(u64, u16, u32, u32, bool)>);
    static LAST_PASS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<u64, PassInputs>>,
    > = std::sync::OnceLock::new();
    static BACKTRACE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// A pass (`d` draw, `c` dispatch) that wrote `targets`: when one of
    /// them feeds the presented surface, now and then its inputs are
    /// logged and become feeds one pass further back.
    /// A minute since the last render-target probe (the first call starts
    /// the clock); `take` restarts it.
    fn probe_due(take: bool) -> bool {
        static LAST_PROBE: std::sync::Mutex<Option<std::time::Instant>> =
            std::sync::Mutex::new(None);
        let mut last = LAST_PROBE.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        match *last {
            None => {
                *last = Some(now);
                false
            }
            Some(t) if now.duration_since(t).as_secs() >= 60 => {
                if take {
                    *last = Some(now);
                }
                true
            }
            _ => false,
        }
    }

    pub(super) fn report_pass(kind: char, targets: &[u64], looked_up: usize) -> Vec<u64> {
        if !targets.is_empty() {
            let reads_snap = READS.with(|r| r.borrow().clone());
            let mut last = LAST_PASS
                .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for &t in targets {
                if t != 0 && (last.len() < 4096 || last.contains_key(&t)) {
                    last.insert(t, (kind, reads_snap.clone()));
                }
            }
        }
        let depth = {
            let mut feeds = FEEDS.lock().unwrap_or_else(|e| e.into_inner());
            let mut hit: Option<(u32, u64)> = None;
            for &t in targets {
                if presented(t) {
                    if !feeds.iter().any(|f| f.0 == t) {
                        feeds.push((t, 0, 0));
                    }
                }
                if let Some(f) = feeds.iter_mut().find(|f| f.0 == t) {
                    f.2 += 1;
                    if hit.is_none_or(|h| f.1 < h.0) {
                        hit = Some((f.1, f.2));
                    }
                }
            }
            match hit {
                // The first 16 depth-0/1 passes (Plane 0 draws and their inputs), then every 400th.
                Some((d, n)) if (d <= 1 && n <= 16) || n % 400 == 1 => d,
                Some((0, _)) if probe_due(false) => 0,
                _ => return Vec::new(),
            }
        };
        let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut inputs = Vec::new();
        let mut line = format!(
            "feed depth {depth} {kind} pass into {:x?} ({looked_up} looked-up uses):",
            targets
        );
        READS.with(|r| {
            for &(base, format, w, h, ok) in r.borrow().iter() {
                let by: String = seen
                    .iter()
                    .filter(|e| e.1 == base)
                    .map(|e| format!("{}x{}", e.0, e.4))
                    .collect::<Vec<_>>()
                    .join("/");
                line.push_str(&format!(
                    " {base:#x} f{format} {w}x{h}{} [{}]",
                    if ok { "" } else { " NULL" },
                    if by.is_empty() { "unwritten" } else { &by }
                ));
                inputs.push(base);
            }
        });
        crate::crash::log_line(&line);
        let mut probe_bases = Vec::new();
        if depth == 0 && !inputs.is_empty() {
            let mut bt_idx = BACKTRACE_COUNT.fetch_add(1, Ordering::Relaxed);
            // Probe again once a minute: the first back-trace comes with
            // the world's first frames (run G112: every target zero at
            // 118 s, during the fade-in).
            if probe_due(true) {
                bt_idx = 0;
            }
            if bt_idx < 3 {
                let last = LAST_PASS
                    .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let mut visited: std::collections::HashSet<u64> = targets.iter().copied().collect();
                let mut frontier: Vec<u64> = inputs
                    .iter()
                    .copied()
                    .filter(|&b| b != 0 && visited.insert(b))
                    .collect();
                if bt_idx == 0 {
                    probe_bases.extend(frontier.iter().copied());
                }
                for hop in 1..=5 {
                    if frontier.is_empty() {
                        break;
                    }
                    let mut next_frontier = Vec::new();
                    for b in frontier {
                        if let Some((k, rds)) = last.get(&b) {
                            let mut bt =
                                format!("feed back-trace depth {hop} {k} pass into [{b:#x}]:");
                            for &(base, format, w, h, ok) in rds {
                                let by: String = seen
                                    .iter()
                                    .filter(|e| e.1 == base)
                                    .map(|e| format!("{}x{}", e.0, e.4))
                                    .collect::<Vec<_>>()
                                    .join("/");
                                bt.push_str(&format!(
                                    " {base:#x} f{format} {w}x{h}{} [{}]",
                                    if ok { "" } else { " NULL" },
                                    if by.is_empty() { "unwritten" } else { &by }
                                ));
                                if base != 0 && visited.insert(base) {
                                    next_frontier.push(base);
                                    if bt_idx == 0 && probe_bases.len() < 40 {
                                        probe_bases.push(base);
                                    }
                                }
                            }
                            crate::crash::log_line(&bt);
                        }
                    }
                    frontier = next_frontier;
                }
                if bt_idx == 0 {
                    let mut hd: Vec<(u64, u64)> = seen
                        .iter()
                        .filter(|e| e.2 == 1280 && e.3 == 720)
                        .map(|e| (e.1, e.4))
                        .collect();
                    hd.sort_by(|a, b| b.1.cmp(&a.1));
                    for (b, _) in hd.into_iter().take(6) {
                        if !probe_bases.contains(&b) {
                            probe_bases.push(b);
                        }
                    }
                }
            }
        }
        if depth < FEED_DEPTH {
            let mut feeds = FEEDS.lock().unwrap_or_else(|e| e.into_inner());
            for b in inputs {
                if b != 0
                    && !targets.contains(&b)
                    && !feeds.iter().any(|f| f.0 == b)
                    && feeds.len() < 64
                {
                    feeds.push((b, depth + 1, 0));
                }
            }
        }
        probe_bases
    }

    pub(super) fn count(st: &super::DrawState, outcome: usize) {
        let base = BASE.load(Ordering::Relaxed);
        let hits = base != 0
            && st.colors.iter().flatten().any(|w| {
                presented(strata_shader::descriptor::ImageDescriptor::decode(*w).base_address)
            });
        if hits {
            COUNTS[outcome].fetch_add(1, Ordering::Relaxed);
        } else {
            OTHER.fetch_add(1, Ordering::Relaxed);
        }
        for w in st.colors.iter().flatten() {
            note('d', w);
        }
    }

    static SEEN: std::sync::Mutex<Vec<(char, u64, u32, u32, u64)>> =
        std::sync::Mutex::new(Vec::new());

    /// A surface a draw (`d`) or dispatch (`c`) wrote.
    pub(crate) fn note(kind: char, w: &[u32; 8]) {
        let d = strata_shader::descriptor::ImageDescriptor::decode(*w);
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = seen
            .iter_mut()
            .find(|e| e.0 == kind && e.1 == d.base_address)
        {
            e.4 += 1;
        } else if seen.len() < 4096 {
            seen.push((kind, d.base_address, d.width, d.height, 1));
        }
    }

    /// The present surface and the most-written surfaces since the last call.
    /// The device's texture cache, for the scene probe.
    pub(crate) static PROBE_TEXTURES: std::sync::Mutex<
        Option<std::sync::Weak<std::sync::Mutex<strata_gpu::texture::TextureCache>>>,
    > = std::sync::Mutex::new(None);

    /// Render targets most written since the last [`summary`] (base,
    /// width, height), the scene probe's.
    static LAST_TOP: std::sync::Mutex<Vec<(u64, u32, u32)>> = std::sync::Mutex::new(Vec::new());

    /// Writes the images behind the most-written render targets to `dir`
    /// as PPM (`<frame>-rt<n>-<base>-<format>.ppm`), decoded for viewing.
    static REQUEST: std::sync::Mutex<Option<(u64, std::path::PathBuf)>> =
        std::sync::Mutex::new(None);

    /// Asks the next replayed list's thread to probe the render targets.
    pub(crate) fn request_probe(dir: &std::path::Path, frame: u64) {
        *REQUEST.lock().unwrap_or_else(|e| e.into_inner()) = Some((frame, dir.to_path_buf()));
    }

    pub(super) fn take_probe_request() -> Option<(u64, std::path::PathBuf)> {
        REQUEST.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    pub(crate) fn probe_targets(
        runner: &strata_gpu::runner::ComputeRunner,
        tex: &super::SharedTextures,
        dir: &std::path::Path,
        frame: u64,
    ) {
        let top = LAST_TOP.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let cache = tex.lock().unwrap_or_else(|e| e.into_inner());
        let mut notes = Vec::new();
        for (n, &(base, w, h)) in top.iter().enumerate() {
            for img in cache.images_at(base) {
                if img.width != w || img.height != h {
                    continue;
                }
                let note = match crate::scene_view::to_ppm(runner, img) {
                    Ok((ppm, stats)) => {
                        let name = format!("{frame:08}-rt{n}-{base:x}-{:?}.ppm", img.format);
                        let _ = std::fs::write(dir.join(&name), ppm);
                        format!("{base:#x} {:?}: {stats}", img.format)
                    }
                    Err(e) => format!("{base:#x} {:?}: not read ({e})", img.format),
                };
                notes.push(note);
            }
        }
        crate::crash::log_line(&format!(
            "scene probe targets at #{frame}: {}",
            notes.join("; ")
        ));
    }

    pub(crate) fn summary() -> String {
        let mut seen = std::mem::take(&mut *SEEN.lock().unwrap_or_else(|e| e.into_inner()));
        seen.sort_by_key(|e| std::cmp::Reverse(e.4));
        let mut s = format!("present base {:#x}; written:", BASE.load(Ordering::Relaxed));
        for e in seen.iter().take(8) {
            s.push_str(&format!(" {}{:#x} {}x{} x{}", e.0, e.1, e.2, e.3, e.4));
        }
        *LAST_TOP.lock().unwrap_or_else(|e| e.into_inner()) =
            seen.iter().take(10).map(|e| (e.1, e.2, e.3)).collect();
        s
    }

    /// (run, failed, no pipeline, draws elsewhere) since the last call.
    pub(crate) fn take() -> (u64, u64, u64, u64) {
        (
            COUNTS[0].swap(0, Ordering::Relaxed),
            COUNTS[1].swap(0, Ordering::Relaxed),
            COUNTS[2].swap(0, Ordering::Relaxed),
            OTHER.swap(0, Ordering::Relaxed),
        )
    }
}

/// FNV-1a of SPIR-V words (names `STRATA_PS_DUMP` files).
fn spirv_fnv(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, w| {
        (h ^ u64::from(*w)).wrapping_mul(0x100_0000_01b3)
    })
}

#[cfg(test)]
mod store_range_tests {
    use super::*;
    use strata_shader::rdna2::{decode_program, encode as e};

    fn program(parts: &[&[u32]]) -> Vec<strata_shader::rdna2::DecodedInst> {
        let mut words: Vec<u32> = parts.iter().flat_map(|p| p.iter().copied()).collect();
        words.push(e::s_endpgm());
        decode_program(&words).expect("decodes")
    }

    #[test]
    fn a_buffer_store_through_user_sgprs_is_followed() {
        let d = program(&[&e::buffer_store_dword(0, 1, 4, 0)]);
        let uses = trace_descriptors(&d);
        let stored = stored_buffers(&d, &uses).expect("followed");
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].resource, Origin::User(4));
    }

    #[test]
    fn a_global_store_is_not_followed() {
        let d = program(&[
            &e::buffer_store_dword(0, 1, 4, 0),
            &e::global_store_dword(2, 3, 0x7d, 0),
        ]);
        let uses = trace_descriptors(&d);
        assert!(stored_buffers(&d, &uses).is_none());
    }

    #[test]
    fn a_program_without_stores_stores_nowhere() {
        let d = program(&[&e::s_load_dwordx4(4, 0, 0)]);
        let uses = trace_descriptors(&d);
        assert_eq!(stored_buffers(&d, &uses), Some(Vec::new()));
    }

    #[test]
    fn a_v_sharp_reaches_its_records() {
        let raw = crate::d3d12_types::buffer_descriptor(0x1_2345_6000, 0, 0x1000, 0);
        assert_eq!(buffer_range(raw), Some((0x1_2345_6000, 0x1000)));
        let structured = crate::d3d12_types::buffer_descriptor(0x8000, 16, 10, 0);
        assert_eq!(buffer_range(structured), Some((0x8000, 160)));
        assert_eq!(buffer_range([0; 4]), None);
    }

    #[test]
    fn remap_sgprs_populates_high_word_from_resource_heap() {
        let mut st = DrawState::default();
        st.resource_heap_va = 0x0000_0003_05a8_cd60;
        let remap = [UserDataRemap {
            dst_sgpr: 5,
            source: UserDataSource::ResourceHeap(0),
        }];
        let out = remap_sgprs([0u32; 32], &[0u32; 256], &st, &remap, None);
        assert_eq!(out[5], 0x05a8_cd60);
        assert_eq!(out[31], 3);
    }

    #[test]
    fn pair_address_resolves_const_zero_hi_from_matching_sgpr_pair() {
        let mut sgprs = [0u32; 32];
        sgprs[0] = 0x0461_5300;
        sgprs[1] = 3;
        sgprs[2] = 0x05a8_cd60;
        sgprs[3] = 3;
        sgprs[4] = 0x0461_5300;
        sgprs[5] = 0x05a8_cd60;
        let origin = Origin::Pair {
            lo: Box::new(Origin::User(5)),
            hi: Box::new(Origin::Const(0)),
        };
        let mut read_into = |_addr: u64, _dst: &mut [u32]| false;
        assert_eq!(
            TitleMemory::pair_address_into(&origin, &sgprs, &mut read_into),
            Some(0x0000_0003_05a8_cd60)
        );
        let mut read_vec = |_addr: u64, _n: usize| None;
        assert_eq!(
            TitleMemory::pair_address(&origin, &sgprs, &mut read_vec),
            Some(0x0000_0003_05a8_cd60)
        );
    }

    #[test]
    fn remap_sgprs_applies_table_offset_dwords() {
        let mut st = DrawState::default();
        st.root_param_offsets = vec![0, 2];
        let mut shadow = [0u32; 256];
        shadow[2] = 0x05be_cd60;
        shadow[3] = 0x0000_0003;
        let remap = [UserDataRemap {
            dst_sgpr: 5,
            source: UserDataSource::RootSlot {
                slot: 1,
                src_dword: 0,
                table_offset_dwords: 0x10,
            },
        }];
        let out = remap_sgprs([0u32; 32], &shadow, &st, &remap, None);
        assert_eq!(out[5], 0x05be_cd60 + 0x40);
        assert_eq!(out[31], 3);
    }

    #[test]
    fn a_mesh_program_reads_its_own_root_layout_where_the_pixel_shader_differs() {
        // Root slot 0 (dwords 0..1) is the pixel shader's s[2..3]; the mesh
        // program has root slot 1 (dwords 2..3) there. Merged, the pixel
        // shader (first) wins and the mesh program read slot 0's pointer.
        let mut st = DrawState::default();
        st.root_param_offsets = vec![0, 2];
        let mut shadow = [0u32; 256];
        shadow[..4].copy_from_slice(&[0xaaaa_0000, 0xa, 0xbbbb_0000, 0xb]);
        let at = |slot: u8, dst_sgpr: u8, src_dword: u8| UserDataRemap {
            source: UserDataSource::RootSlot {
                slot,
                src_dword,
                table_offset_dwords: 0,
            },
            dst_sgpr,
        };
        let ps = [at(0, 2, 0), at(0, 3, 1)];
        let ms = [at(1, 2, 0), at(1, 3, 1)];
        let mut merged = ps.to_vec();
        for r in ms {
            if !merged.iter().any(|m| m.dst_sgpr == r.dst_sgpr) {
                merged.push(r);
            }
        }
        let entry = PipelineEntry {
            spirv: Vec::new(),
            spirv_hash: 0,
            vertex: None,
            vertex_hash: 0,
            hull: None,
            domain: None,
            geometry: None,
            task: None,
            mesh: None,
            mesh_emu: None,
            images: Vec::new(),
            gfx: None,
            half_views: Vec::new(),
            user_data_remap: merged,
            ms_user_data_remap: ms.to_vec(),
            ms_image_count: 0,
            geo_push_moves: Vec::new(),
            geo_buffer: None,
            extra_stages: Vec::new(),
            ps_buffer: None,
            raw_memory_access: Default::default(),
            stored_buffers: None,
        };
        let ps_sgprs = remap_sgprs([0; 32], &shadow, &st, &entry.user_data_remap, None);
        let ms_sgprs = mesh_stage_sgprs(&entry, [0; 32], &shadow, &st, None);
        assert_eq!(ps_sgprs[2..4], [0xaaaa_0000, 0xa]);
        assert_eq!(ms_sgprs.sgprs[2..4], [0xbbbb_0000, 0xb]);
        // Without its own layout the mesh program keeps the merged one.
        let entry = PipelineEntry {
            ms_user_data_remap: Vec::new(),
            ..entry
        };
        let old = mesh_stage_sgprs(&entry, [0; 32], &shadow, &st, None);
        assert_eq!(old.sgprs[2..4], [0xaaaa_0000, 0xa]);
    }

    #[test]
    fn the_mesh_emulation_words_go_in_free_title_words_of_each_stage() {
        use strata_shader::push_scan::{push_array_words, push_sgprs_read};
        use strata_shader::rdna2::encode::*;
        let desc = strata_shader::geometry::MeshShaderDesc {
            workgroup_size: [32, 1, 1],
            max_vertices: 64,
            max_primitives: 64,
            output_topology: strata_shader::geometry::GsOutputPrimitive::TriangleStrip,
            console_wave: 0,
        };
        let mut ms = vec![v_mov_b32_sgpr(0, 31)];
        ms.extend(v_mov_b32_literal(1, 0.0f32.to_bits()));
        ms.extend(exp(12, 15, [0, 1, 1, 1], false, false));
        ms.extend(v_mov_b32_literal(2, (2 << 20) | (1 << 10)));
        ms.extend(exp(20, 1, [2, 2, 2, 2], true, false));
        ms.push(s_endpgm());
        let emu = strata_shader::geometry::translate_mesh_emulated_for_pixel(&ms, &desc, &[])
            .expect("emulates");
        // A pixel shader reading s30 and s31.
        let mut ps = vec![v_mov_b32_sgpr(0, 30), v_mov_b32_sgpr(1, 31)];
        ps.extend(exp(0, 15, [0, 1, 0, 1], true, false));
        ps.push(s_endpgm());
        let opts = BuildOptions {
            stage: Stage::Pixel,
            ..Default::default()
        };
        let ps = strata_shader::compile_rdna2_with(&ps, [1, 1, 1], &opts)
            .expect("compiles")
            .spirv;
        let ps_read = push_sgprs_read(&ps);
        // A wide block keeps the translator's words 32..=39 as they are.
        let (same, wide_cw, wide_vw, _) =
            place_emulation_words(emu.clone(), &ps, true).expect("places wide");
        assert_eq!(same.compute, emu.compute);
        assert_eq!(wide_cw, EmuWords::Push([32, 33, 34, 35, 36, 37, 38, 39]));
        assert_eq!(wide_vw, [32, 33]);
        let (moved, cw, vw, ps_moved) = place_emulation_words(emu, &ps, false).expect("places");
        assert!(ps_moved.is_none());
        let EmuWords::Push(cw) = cw else {
            panic!("{cw:?}")
        };
        let cs_read = push_sgprs_read(&moved.compute);
        let vs_read = push_sgprs_read(&moved.vertex);
        assert_eq!(cs_read >> 32, 0, "{cs_read:#x}");
        assert_eq!(vs_read >> 32, 0, "{vs_read:#x}");
        // The mesh program keeps s31; the emulation's words avoid it.
        assert_ne!(cs_read & (1 << 31), 0);
        assert!(cw.iter().all(|&w| w != 31), "{cw:?}");
        // The vertex shader's words avoid what the pixel shader reads.
        assert!(vw.iter().all(|&w| ps_read & (1 << w) == 0), "{vw:?}");
        assert_eq!(push_array_words(&moved.compute), Some(32));
        assert_eq!(push_array_words(&moved.vertex), Some(32));
    }

    #[test]
    fn a_vertex_shader_reads_its_own_sgpr_where_the_pixel_shader_put_another() {
        use strata_shader::push_scan::push_sgprs_read;
        use strata_shader::rdna2::encode::*;
        let compile = |words: &[u32], stage| {
            let opts = BuildOptions {
                stage,
                ..Default::default()
            };
            strata_shader::compile_rdna2_with(words, [1, 1, 1], &opts)
                .expect("compiles")
                .spirv
        };
        // Both read s2: the vertex shader as its position, the pixel shader
        // as its colour.
        let mut vs = vec![v_mov_b32_sgpr(0, 2)];
        vs.extend(v_mov_b32_literal(1, 1.0f32.to_bits()));
        vs.extend(exp(12, 15, [0, 1, 1, 1], true, false));
        vs.push(s_endpgm());
        let mut ps = vec![v_mov_b32_sgpr(0, 2)];
        ps.extend(exp(0, 15, [0, 0, 0, 0], true, false));
        ps.push(s_endpgm());
        let vs = compile(&vs, Stage::Vertex);
        let ps = compile(&ps, Stage::Pixel);
        assert_ne!(push_sgprs_read(&vs) & (1 << 2), 0);
        assert_ne!(push_sgprs_read(&ps) & (1 << 2), 0);
        let at = |slot, dst_sgpr| UserDataRemap {
            source: UserDataSource::RootSlot {
                slot,
                src_dword: 0,
                table_offset_dwords: 0,
            },
            dst_sgpr,
        };
        let mut entry = PipelineEntry {
            spirv: ps,
            spirv_hash: 0,
            vertex: Some(vs),
            vertex_hash: 0,
            hull: None,
            domain: None,
            geometry: None,
            task: None,
            mesh: None,
            mesh_emu: None,
            images: Vec::new(),
            gfx: None,
            half_views: Vec::new(),
            user_data_remap: vec![at(0, 2)],
            ms_user_data_remap: vec![at(1, 2)],
            ms_image_count: 0,
            geo_push_moves: Vec::new(),
            geo_buffer: None,
            extra_stages: Vec::new(),
            ps_buffer: None,
            raw_memory_access: Default::default(),
            stored_buffers: None,
        };
        let before = entry.clone();
        assert_eq!(separate_geometry_stage_words(&mut entry, false), Ok(1));
        let [(from, to)] = entry.geo_push_moves[..] else {
            panic!("{:?}", entry.geo_push_moves)
        };
        assert_eq!(from, 2);
        let vs_read = push_sgprs_read(entry.vertex.as_deref().unwrap());
        assert_eq!(vs_read & (1 << 2), 0, "{vs_read:#x}");
        assert_ne!(vs_read & (1 << to), 0, "{vs_read:#x}");
        assert_eq!(push_sgprs_read(&entry.spirv) & (1 << to), 0);
        assert_ne!(entry.vertex_hash, 0);
        // The draw's block: the pixel shader's s2, the vertex shader's in `to`.
        let mut merged = [0u32; 32];
        merged[2] = 0xaaaa;
        let mut geo = StageSgprs {
            sgprs: [0; 32],
            hi: [0; 32],
            extra: Vec::new(),
        };
        geo.sgprs[2] = 0xbbbb;
        let block = draw_block(&entry, &merged, &geo);
        assert_eq!(block.as_slice().len(), 128);
        assert_eq!((word(&block, 2), word(&block, to)), (0xaaaa, 0xbbbb));
        // A wide block: the vertex shader's value past the title's words.
        let mut wide = before.clone();
        assert_eq!(separate_geometry_stage_words(&mut wide, true), Ok(1));
        assert_eq!(wide.geo_push_moves, [(2, 32)]);
        assert_eq!(
            strata_shader::push_scan::push_array_words(wide.vertex.as_deref().unwrap()),
            Some(40)
        );
        let block = draw_block(&wide, &merged, &geo);
        assert_eq!(block.as_slice().len(), 160);
        assert_eq!((word(&block, 2), word(&block, 32)), (0xaaaa, 0xbbbb));
        // Same parameter in both: nothing moves.
        let mut same = PipelineEntry {
            user_data_remap: vec![at(1, 2)],
            geo_push_moves: Vec::new(),
            geo_buffer: None,
            extra_stages: Vec::new(),
            ps_buffer: None,
            ..entry.clone()
        };
        same.vertex = Some(compile(
            &{
                let mut w = vec![v_mov_b32_sgpr(0, 2)];
                w.extend(v_mov_b32_literal(1, 1.0f32.to_bits()));
                w.extend(exp(12, 15, [0, 1, 1, 1], true, false));
                w.push(s_endpgm());
                w
            },
            Stage::Vertex,
        ));
        assert_eq!(separate_geometry_stage_words(&mut same, false), Ok(0));
    }

    fn word(block: &PushBlock, i: u8) -> u32 {
        let at = usize::from(i) * 4;
        u32::from_le_bytes(block.as_slice()[at..at + 4].try_into().unwrap())
    }

    /// A program reading SGPRs `sgprs` (all of them live: summed and
    /// exported) as `stage`.
    fn reading(sgprs: std::ops::RangeInclusive<u8>, stage: Stage) -> Vec<u32> {
        use strata_shader::rdna2::encode::*;
        let mut w = vec![v_mov_b32_sgpr(0, *sgprs.start())];
        for k in sgprs.clone().skip(1) {
            w.push(v_mov_b32_sgpr(1, k));
            w.push(v_add_nc_u32(0, 0, 1));
        }
        w.extend(v_mov_b32_literal(1, 1.0f32.to_bits()));
        if stage == Stage::Vertex {
            w.extend(exp(12, 15, [0, 1, 1, 1], true, false));
        } else {
            w.extend(exp(0, 15, [0, 0, 0, 0], true, false));
        }
        w.push(s_endpgm());
        let opts = BuildOptions {
            stage,
            ..Default::default()
        };
        strata_shader::compile_rdna2_with(&w, [1, 1, 1], &opts)
            .expect("compiles")
            .spirv
    }

    #[test]
    fn a_vertex_shader_with_no_room_reads_its_own_sgprs_from_a_per_draw_buffer() {
        use strata_shader::push_scan::{push_array_words, push_sgprs_read};
        // The pixel shader reads s1..=s30; the vertex shader s2..=s4, laid
        // out differently: three clashes, two free words (s0, s31).
        let ps = reading(1..=30, Stage::Pixel);
        let vs = reading(2..=4, Stage::Vertex);
        assert_eq!(push_sgprs_read(&ps) & 0xffff_ffff, 0x7fff_fffe);
        let at = |slot, dst_sgpr| UserDataRemap {
            source: UserDataSource::RootSlot {
                slot,
                src_dword: 0,
                table_offset_dwords: 0,
            },
            dst_sgpr,
        };
        let mut entry = PipelineEntry {
            spirv: ps,
            spirv_hash: 0,
            vertex: Some(vs),
            vertex_hash: 0,
            hull: None,
            domain: None,
            geometry: None,
            task: None,
            mesh: None,
            mesh_emu: None,
            images: Vec::new(),
            gfx: None,
            half_views: Vec::new(),
            user_data_remap: vec![at(0, 2), at(0, 3), at(0, 4)],
            ms_user_data_remap: vec![at(1, 2), at(1, 3), at(1, 4)],
            ms_image_count: 0,
            geo_push_moves: Vec::new(),
            geo_buffer: None,
            extra_stages: Vec::new(),
            ps_buffer: None,
            raw_memory_access: Default::default(),
            stored_buffers: None,
        };
        let wide_entry = entry.clone();
        assert_eq!(separate_geometry_stage_words(&mut entry, false), Ok(3));
        assert!(entry.geo_push_moves.is_empty());
        let buf = entry.geo_buffer.clone().expect("a per-draw buffer");
        assert_eq!(buf.from, [2, 3, 4]);
        assert_eq!(buf.ptr, [31, 0]);
        let vs = entry.vertex.as_deref().unwrap();
        assert_eq!(push_sgprs_read(vs), 1 << 31 | 1);
        assert_eq!(push_array_words(vs), Some(32));
        spirv_val(vs, "vs_per_draw_buffer");
        // A wide block has room: no buffer.
        let mut wide = wide_entry;
        assert_eq!(separate_geometry_stage_words(&mut wide, true), Ok(3));
        assert_eq!(wide.geo_push_moves, [(2, 32), (3, 33), (4, 34)]);
        assert!(wide.geo_buffer.is_none());
        spirv_val(wide.vertex.as_deref().unwrap(), "vs_wide_words");
    }

    #[test]
    fn a_mesh_program_with_no_room_reads_the_emulation_words_from_a_per_draw_buffer() {
        use strata_shader::push_scan::{push_array_words, push_sgprs_read};
        use strata_shader::rdna2::encode::*;
        let desc = strata_shader::geometry::MeshShaderDesc {
            workgroup_size: [32, 1, 1],
            max_vertices: 64,
            max_primitives: 64,
            output_topology: strata_shader::geometry::GsOutputPrimitive::TriangleStrip,
            console_wave: 0,
        };
        // Reads s0..=s27: four free words, fewer than the emulation's eight.
        let mut ms = vec![v_mov_b32_sgpr(0, 0)];
        for k in 1..=27 {
            ms.push(v_mov_b32_sgpr(1, k));
            ms.push(v_add_nc_u32(0, 0, 1));
        }
        ms.extend(v_mov_b32_literal(1, 1.0f32.to_bits()));
        ms.extend(exp(12, 15, [0, 1, 1, 1], false, false));
        ms.extend(v_mov_b32_literal(2, (2 << 20) | (1 << 10)));
        ms.extend(exp(20, 1, [2, 2, 2, 2], true, false));
        ms.push(s_endpgm());
        let emu = strata_shader::geometry::translate_mesh_emulated_for_pixel(&ms, &desc, &[])
            .expect("emulates");
        // (s3 is the translator's own in a mesh program, not a push word.)
        let title = push_sgprs_read(&emu.compute) & 0xffff_ffff;
        assert!(32 - title.count_ones() < 8, "{title:#x}");
        let ps = reading(0..=3, Stage::Pixel);
        let (moved, cw, vw, ps_moved) = place_emulation_words(emu, &ps, false).expect("places");
        assert!(ps_moved.is_none());
        assert_eq!(cw, EmuWords::Buffer([31, 30]));
        let cs_read = push_sgprs_read(&moved.compute);
        assert_eq!(cs_read, title | 1 << 31 | 1 << 30, "{cs_read:#x}");
        assert_eq!(push_array_words(&moved.compute), Some(32));
        spirv_val(&moved.compute, "emu_compute_per_draw_buffer");
        assert!(vw.iter().all(|&w| w > 3), "{vw:?}");
    }

    fn at_slot(slot: u8, dst_sgpr: u8) -> UserDataRemap {
        UserDataRemap {
            source: UserDataSource::RootSlot {
                slot,
                src_dword: 0,
                table_offset_dwords: 0,
            },
            dst_sgpr,
        }
    }

    fn bare_entry(ps: Vec<u32>, vs: Option<Vec<u32>>) -> PipelineEntry {
        PipelineEntry {
            spirv: ps,
            spirv_hash: 0,
            vertex: vs,
            vertex_hash: 0,
            hull: None,
            domain: None,
            geometry: None,
            task: None,
            mesh: None,
            mesh_emu: None,
            images: Vec::new(),
            gfx: None,
            half_views: Vec::new(),
            user_data_remap: Vec::new(),
            ms_user_data_remap: Vec::new(),
            ms_image_count: 0,
            geo_push_moves: Vec::new(),
            geo_buffer: None,
            extra_stages: Vec::new(),
            ps_buffer: None,
            raw_memory_access: Default::default(),
            stored_buffers: None,
        }
    }

    #[test]
    fn a_pixel_shader_reading_every_word_lends_four_to_the_emulation() {
        use strata_shader::push_scan::push_sgprs_read;
        use strata_shader::rdna2::encode::*;
        let desc = strata_shader::geometry::MeshShaderDesc {
            workgroup_size: [32, 1, 1],
            max_vertices: 64,
            max_primitives: 64,
            output_topology: strata_shader::geometry::GsOutputPrimitive::TriangleStrip,
            console_wave: 0,
        };
        let mut ms = Vec::new();
        ms.extend(v_mov_b32_literal(0, 1.0f32.to_bits()));
        ms.extend(exp(12, 15, [0, 0, 0, 0], false, false));
        ms.extend(v_mov_b32_literal(2, (2 << 20) | (1 << 10)));
        ms.extend(exp(20, 1, [2, 2, 2, 2], true, false));
        ms.push(s_endpgm());
        let emu = strata_shader::geometry::translate_mesh_emulated_for_pixel(&ms, &desc, &[])
            .expect("emulates");
        let ps = reading(0..=31, Stage::Pixel);
        assert_eq!(push_sgprs_read(&ps) & 0xffff_ffff, 0xffff_ffff);
        let (moved, _, vw, ps_moved) =
            place_emulation_words(emu, &ps, false).expect("places past the pixel shader's");
        let (ps2, buf) = ps_moved.expect("the pixel shader lends words");
        assert_eq!(buf.from, [31, 30, 29, 28]);
        assert_eq!(buf.ptr, [31, 30]);
        assert_eq!(vw, [29, 28]);
        let after = push_sgprs_read(&ps2);
        assert_eq!(after & (1 << 29 | 1 << 28), 0, "{after:#x}");
        assert_ne!(after & (1 << 31 | 1 << 30), 0);
        spirv_val(&ps2, "ps_lends_words");
        let vs_read = push_sgprs_read(&moved.vertex);
        assert_eq!(vs_read, 1 << 29 | 1 << 28, "{vs_read:#x}");
    }

    #[test]
    fn a_hull_shader_reads_its_own_sgprs_and_images_after_the_others() {
        use strata_shader::push_scan::push_sgprs_read;
        // The hull shader's program (any SPIR-V reading s2 does here).
        let hs = reading(2..=2, Stage::Vertex);
        let mut e = bare_entry(
            reading(5..=6, Stage::Pixel),
            Some(reading(7..=7, Stage::Vertex)),
        );
        e.user_data_remap = vec![at_slot(0, 2)];
        e.ms_user_data_remap = vec![at_slot(0, 2)];
        e.hull = Some(hs);
        e.extra_stages.push(ExtraStage {
            kind: ExtraStageKind::Hull,
            remap: vec![at_slot(3, 2)],
            images: 0..0,
            push_moves: Vec::new(),
            buffer: None,
        });
        assert_eq!(separate_geometry_stage_words(&mut e, false), Ok(1));
        assert!(e.geo_push_moves.is_empty());
        let [(2, to)] = e.extra_stages[0].push_moves[..] else {
            panic!("{:?}", e.extra_stages[0].push_moves)
        };
        let hs_read = push_sgprs_read(e.hull.as_deref().unwrap());
        assert_eq!(hs_read, 1 << to, "{hs_read:#x}");
        let mut merged = [0u32; 32];
        merged[2] = 0xaaaa;
        let mut hull_sgprs = [0u32; 32];
        hull_sgprs[2] = 0xcccc;
        let geo = StageSgprs {
            sgprs: merged,
            hi: [0; 32],
            extra: vec![(hull_sgprs, [0; 32])],
        };
        let block = draw_block(&e, &merged, &geo);
        assert_eq!((word(&block, 2), word(&block, to)), (0xaaaa, 0xcccc));
        assert_eq!(next_slot_bases(&[]), (0, 0));
    }

    #[test]
    fn with_no_two_free_words_the_pixel_shader_lends_some_for_the_vertex_buffer() {
        use strata_shader::push_scan::push_sgprs_read;
        // The pixel shader reads s1..=s31; the vertex shader s2..=s4 laid
        // out differently: one free word (s0), three clashes.
        let mut e = bare_entry(
            reading(1..=31, Stage::Pixel),
            Some(reading(2..=4, Stage::Vertex)),
        );
        e.user_data_remap = vec![at_slot(0, 2), at_slot(0, 3), at_slot(0, 4)];
        e.ms_user_data_remap = vec![at_slot(1, 2), at_slot(1, 3), at_slot(1, 4)];
        assert_eq!(separate_geometry_stage_words(&mut e, false), Ok(3));
        let ps_buf = e.ps_buffer.clone().expect("the pixel shader lends words");
        assert_eq!(ps_buf.from, [31, 30, 29]);
        assert_eq!(ps_buf.ptr, [31, 30]);
        let vs_buf = e.geo_buffer.clone().expect("the vertex shader's buffer");
        assert_eq!(vs_buf.from, [2, 3, 4]);
        assert_eq!(vs_buf.ptr, [0, 29]);
        let ps_read = push_sgprs_read(&e.spirv);
        assert_eq!(ps_read & (1 << 29), 0, "{ps_read:#x}");
        assert_eq!(push_sgprs_read(e.vertex.as_deref().unwrap()), 1 | 1 << 29);
        spirv_val(&e.spirv, "ps_lends_for_vs");
        spirv_val(e.vertex.as_deref().unwrap(), "vs_after_ps_lends");
    }

    fn spirv_val(words: &[u32], tag: &str) {
        let tmp = std::env::temp_dir().join(format!("strata_hle_{tag}.spv"));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&tmp, &bytes).unwrap();
        let out = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&tmp)
            .output();
        let _ = std::fs::remove_file(&tmp);
        match out {
            Ok(o) => assert!(
                o.status.success(),
                "spirv-val failed for {tag}:\n{}",
                String::from_utf8_lossy(&o.stderr)
            ),
            Err(e) => eprintln!("SKIPPED spirv-val: {tag}: {e}"),
        }
    }
}

/// Counters of sampled draws (`STRATA_DRAW_STATS=1`): one draw per pixel
/// shader, after `STRATA_DRAW_STATS_AFTER` seconds (default 120), at most 80.
mod draw_stats {
    use std::collections::HashSet;
    use std::sync::Mutex;

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            crate::envx::var("STRATA_DRAW_STATS")
                .is_ok_and(|v| v.trim() == "1" || v.trim() == "mesh")
        })
    }

    /// `STRATA_DRAW_STATS=mesh`: only mesh draws are sampled.
    fn mesh_only() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::envx::var("STRATA_DRAW_STATS").is_ok_and(|v| v.trim() == "mesh"))
    }

    pub(super) fn pick(hash: u64, mesh: bool) -> bool {
        if !on() || (mesh_only() && !mesh) {
            return false;
        }
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        static AFTER: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let after = *AFTER.get_or_init(|| {
            crate::envx::var("STRATA_DRAW_STATS_AFTER")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(120)
        });
        if START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs()
            < after
        {
            return false;
        }
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = g.get_or_insert_with(HashSet::new);
        seen.len() < 80 && seen.insert(hash)
    }

    /// Pixel shaders already sampled.
    static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

    /// A picked draw that was left out (its pipeline still building) is
    /// given back, so a later draw of the same shader is sampled instead:
    /// before G141 every sampled draw was a shader's first, the one whose
    /// pipeline was never ready, and all 80 of G140's read 0 samples.
    fn unpick(hash: u64) {
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(seen) = g.as_mut() {
            seen.remove(&hash);
        }
    }

    std::thread_local! {
        /// The emulated mesh draw's UMA scratch: (VA, index bytes, vertex
        /// stride, max primitives per group).
        pub(super) static MESH_SCRATCH: std::cell::Cell<Option<(ash::vk::Buffer, u64, u64, u64, u32)>> =
            const { std::cell::Cell::new(None) };
        /// The last indirect clamp's output (VA).
        pub(super) static LAST_CLAMP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The last clamp's source record, count address and mode.
        /// The clamp budget word's VA.
        pub(super) static BUDGET: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
        pub(super) static LAST_SRC: std::cell::Cell<(u64, u64, u32)> = const { std::cell::Cell::new((0, 0, 0)) };
    }

    /// Recent shader stores (pipeline hash, base, len), newest last, for
    /// naming the producer of an indirect record.
    static STORES: Mutex<std::collections::VecDeque<(u64, u64, u64)>> =
        Mutex::new(std::collections::VecDeque::new());

    /// Dispatches since the indirect-args reset shader last ran (hash,
    /// writes through raw addresses, groups; indirect: zeros), printed
    /// with sampled mesh draws to name the pass that should raise the
    /// group counts (run G120: 45 of 80 sampled mesh draws had 0 groups).
    /// `(hash, raw writer, groups, indirect args)`: for an indirect
    /// dispatch, groups are unknown at record time (zeros) and `args` holds
    /// the title's argument VA and the clamped copy the GPU reads, so the
    /// trail prints what the GPU actually ran (G129: the zeros were read as
    /// "0 groups").
    static TRAIL: Mutex<Option<Vec<(u64, bool, [u32; 3], Option<(u64, u64)>)>>> = Mutex::new(None);
    /// The reset by its SPIR-V hash (compiler version 35 and before) ...
    const ARGS_RESET: u64 = 0x60d7_e3d5_60db_ccbc;
    /// ... and by the title's own shader hash, which no compiler version
    /// changes (`BatchCullInitArgs`, DarlingLucia `indirect.rs`).
    const ARGS_RESET_TITLE: u64 = 0x9146_291b_38ea_9ce1;

    /// The culling chain's programs DarlingLucia names by title hash
    /// (`indirect.rs` BOUNDED), for the trail.
    fn title_name(title: u64) -> Option<&'static str> {
        Some(match title {
            0x9146_291b_38ea_9ce1 => "BatchCullInitArgs",
            0x3b47_1c12_2be7_9b3e => "BatchCullMeshlets",
            0xfc5e_66f8_f873_d3bb => "BatchCullMeshlets_Prev",
            0x764c_a63d_aec9_c616 => "BatchCullMeshlets_ParaboloidShadows",
            0xe8da_e012_dd07_a9ba => "BatchCullMeshlets_ParaboloidShadows_Prev",
            _ => return None,
        })
    }

    /// A pass as the trail names it: the title's program name or hash
    /// (`t:`), else Strata's SPIR-V hash.
    fn pass_name(spirv: u64) -> String {
        match crate::hang_guard::title_of_spirv(spirv) {
            Some(t) => match title_name(t) {
                Some(n) => n.to_string(),
                None => format!("t:{t:016x}"),
            },
            None => format!("{spirv:016x}"),
        }
    }

    /// The CPU view of a cull program's indirect record as it is
    /// recorded (DarlingLucia `indirect.rs`: `BatchCullMeshlets` is
    /// `Bound::Cpu`, the title's CPU writes its record).
    pub(super) fn note_cull_args(hash: u64, va: u64, count: u32, words: Option<Vec<u32>>) {
        if !on() {
            return;
        }
        let Some(name) = crate::cull_first::name_of_spirv(hash).filter(|n| n.contains("Cull")) else {
            return;
        };
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 120 {
            return;
        }
        crate::crash::log_line(&format!(
            "cull args: {name} ({hash:016x}) record 0x{va:x} x{count} CPU view {words:?}"
        ));
    }

    pub(super) fn note_dispatch(
        hash: u64,
        raw_writer: bool,
        groups: [u32; 3],
        args: Option<(u64, u64)>,
    ) {
        if !on() {
            return;
        }
        // The culling chain's order as Strata runs it (DarlingLucia names
        // the programs): the init must come before the culls it resets.
        if let Some(name) = crate::cull_first::name_of_spirv(hash).filter(|n| n.contains("Cull"))
        {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 200 {
                crate::crash::log_line(&format!(
                    "cull chain #{n}: {name} ({hash:016x}) groups {groups:?} indirect {:?} batch epoch {}",
                    args.map(|(src, _)| src),
                    strata_gpu::batch::flush_epoch()
                ));
            }
        }
        let mut g = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
        if hash == ARGS_RESET || crate::hang_guard::title_of_spirv(hash) == Some(ARGS_RESET_TITLE) {
            *g = Some(Vec::new());
        } else if let Some(t) = g.as_mut()
            && t.len() < 96
        {
            t.push((hash, raw_writer, groups, args));
        }
    }

    fn trail(mem: &super::TitleMemory<'_>) -> String {
        static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 6 {
            return String::new();
        }
        let g = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
        match g.as_ref() {
            None => "; no args reset seen".into(),
            Some(t) => {
                let mut hashes: Vec<u64> = Vec::new();
                for (h, _, _, _) in t {
                    if !hashes.contains(h) {
                        hashes.push(*h);
                    }
                }
                // Dropped before the dispatch list below: `producer` takes
                // STORES again, and a std Mutex is not re-entrant (G137 and
                // G138 hung on the first draw that printed a trail).
                let stores = STORES.lock().unwrap_or_else(|e| e.into_inner());
                let ranges: Vec<String> = hashes
                    .iter()
                    .map(|h| {
                        let mut r: Vec<String> = stores
                            .iter()
                            .rev()
                            .filter(|s| s.0 == *h)
                            .map(|s| format!("{:#x}+{:#x}", s.1, s.2))
                            .collect();
                        r.dedup();
                        r.truncate(4);
                        format!("{}=[{}]", pass_name(*h), r.join(","))
                    })
                    .collect();
                drop(stores);
                format!(
                    "; dispatches since the args reset: {}; their stores: {}",
                    t.iter()
                        .map(|(h, raw, gr, args)| {
                            let groups = match args {
                                // Title record, then the clamped copy run.
                                Some((src, clamp)) => format!(
                                    "<indirect {:?} @0x{src:x} by {} ran {:?}>",
                                    mem.dwords(*src, 3),
                                    producer(*src),
                                    (*clamp != 0).then(|| mem.dwords(*clamp, 3)).flatten(),
                                ),
                                None => format!("{gr:?}"),
                            };
                            format!("{}{}{groups}", pass_name(*h), if *raw { "*" } else { "" })
                        })
                        .collect::<Vec<_>>()
                        .join(" "),
                    ranges.join(" ")
                )
            }
        }
    }

    pub(super) fn note_store(hash: u64, base: u64, len: u64) {
        if !on() {
            return;
        }
        let mut g = STORES.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() >= 8192 {
            g.pop_front();
        }
        g.push_back((hash, base, len));
    }

    fn producer(va: u64) -> String {
        let g = STORES.lock().unwrap_or_else(|e| e.into_inner());
        let hits: Vec<String> = g
            .iter()
            .rev()
            .filter(|&&(_, b, l)| va >= b && va < b.saturating_add(l))
            .take(3)
            .map(|&(h, b, l)| format!("{h:016x} [0x{b:x}+0x{l:x}]"))
            .collect();
        if hits.is_empty() {
            "none tracked".into()
        } else {
            hits.join(", ")
        }
    }

    pub(super) fn log_mesh(
        runner: &strata_gpu::runner::ComputeRunner,
        mem: &super::TitleMemory<'_>,
        indirect: bool,
        groups: [u32; 3],
    ) -> Vec<[f32; 4]> {
        let args = if indirect {
            let va = LAST_CLAMP.get();
            let (src, cnt, mode) = LAST_SRC.get();
            format!(
                "clamped args {:?} from {:?} at 0x{src:x} written by {} (mode {mode}, count {:?}, budget used {:?})",
                // The CPU view of the scratch: G136 read zeros for args the
                // draw had used, and reading the buffer on the GPU here hung
                // G137's render thread, so it is not trusted for zeros.
                (va != 0).then(|| mem.dwords(va, 9)).flatten(),
                (src != 0).then(|| mem.dwords(src, 4)).flatten(),
                producer(src),
                (cnt != 0).then(|| mem.dwords(cnt, 1)).flatten(),
                BUDGET.get().and_then(|b| mem.dwords(b, 1)),
            )
        } else {
            format!("groups {groups:?}")
        };
        let Some((buf, off, idx_bytes, stride, maxp)) = MESH_SCRATCH.take() else {
            crate::crash::log_line(&format!("draw stats: mesh {args}; no scratch"));
            return Vec::new();
        };
        let words = |o: u64, n: u64| -> Option<Vec<u32>> {
            let b = runner.read_buffer_region(buf, off + o, n * 4).ok()?;
            Some(
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )
        };
        let tris = words(0, (idx_bytes / 4).min(3 * 4096));
        // Triangles with three different corners (before G140 this counted
        // any with a nonzero index: group 1's (128, 128, 128) counted).
        let nonzero = tris.as_ref().map(|d| {
            d.chunks_exact(3)
                .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
                .count()
        });
        let first: Option<Vec<u32>> = tris.as_ref().map(|d| d.iter().take(24).copied().collect());
        // Group 1's first indices: global ones start at its vertex base.
        let second: Option<Vec<u32>> = tris
            .as_ref()
            .map(|d| d.iter().skip(maxp as usize * 3).take(12).copied().collect());
        let verts = words(idx_bytes, (stride / 4) * 4).map(|d| {
            d.chunks_exact((stride / 4) as usize)
                .map(|v| {
                    v[..4]
                        .iter()
                        .map(|&x| f32::from_bits(x))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        });
        crate::crash::log_line(&format!(
            "draw stats: mesh {args}; max prims {maxp}, stride {stride}; first indices {first:?}; group 1 indices {second:?}; non-degenerate (3 distinct corners) tris in first 4096 {nonzero:?}; first positions {verts:?}{}",
            trail(mem)
        ));
        // Positions of up to 4096 emulated vertices, for the depth check.
        let n = (stride / 4).max(4);
        [4096u64, 512, 64, 4]
            .into_iter()
            .find_map(|count| words(idx_bytes, n * count))
            .map(|d| {
                d.chunks_exact(n as usize)
                    .map(|v| std::array::from_fn(|i| f32::from_bits(v[i])))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// For a sampled mesh draw: its on-screen vertices' depth (z/w) against
    /// the bound depth target at their pixels, under the draw's compare op,
    /// to tell a depth-test rejection from geometry that never rasterizes
    /// (G129: on-screen triangles, 0 samples, depth target 20% filled).
    pub(super) fn depth_check(
        runner: &strata_gpu::runner::ComputeRunner,
        depth: &strata_gpu::images::GpuImage,
        state: &strata_gpu::graphics::GraphicsPsoState,
        positions: &[[f32; 4]],
    ) {
        let (w, h) = (depth.width as usize, depth.height as usize);
        let texel = if depth.format == ash::vk::Format::D32_SFLOAT_S8_UINT {
            8
        } else {
            4
        };
        if w == 0
            || h == 0
            || !matches!(
                depth.format,
                ash::vk::Format::D32_SFLOAT_S8_UINT | ash::vk::Format::D32_SFLOAT
            )
        {
            return;
        }
        let _ = runner.flush_batch();
        let Ok(pix) = runner.read_image(depth, w * h * texel) else {
            return;
        };
        let [vx, vy, vw, vh, _, _] = state
            .viewport
            .unwrap_or([0.0, 0.0, w as f32, h as f32, 0.0, 1.0]);
        let op = state.depth_compare_op;
        let (mut on, mut pass, mut behind, mut off) = (0u32, 0u32, 0u32, 0u32);
        let mut shown: Vec<String> = Vec::new();
        for p in positions {
            if p[3] <= 0.0 {
                if p[3] < 0.0 {
                    behind += 1;
                }
                continue;
            }
            let (nx, ny, nz) = (p[0] / p[3], p[1] / p[3], p[2] / p[3]);
            if !(-1.0..=1.0).contains(&nx)
                || !(-1.0..=1.0).contains(&ny)
                || !(0.0..=1.0).contains(&nz)
            {
                off += 1;
                continue;
            }
            // D3D convention: +y up, the viewport's origin at its top left.
            let px = (vx + (nx * 0.5 + 0.5) * vw) as usize;
            let py = (vy + (0.5 - ny * 0.5) * vh) as usize;
            if px >= w || py >= h {
                off += 1;
                continue;
            }
            on += 1;
            let at = (py * w + px) * texel;
            let stored = f32::from_le_bytes([pix[at], pix[at + 1], pix[at + 2], pix[at + 3]]);
            let ok = match op {
                ash::vk::CompareOp::GREATER_OR_EQUAL => nz >= stored,
                ash::vk::CompareOp::GREATER => nz > stored,
                ash::vk::CompareOp::LESS_OR_EQUAL => nz <= stored,
                ash::vk::CompareOp::LESS => nz < stored,
                ash::vk::CompareOp::EQUAL => nz == stored,
                ash::vk::CompareOp::NEVER => false,
                _ => true,
            };
            pass += u32::from(ok);
            if shown.len() < 6 {
                let stencil = if texel == 8 { pix[at + 4] } else { 0 };
                shown.push(format!("({px},{py}) z {nz:.5} vs {stored:.5} s{stencil}"));
            }
        }
        crate::crash::log_line(&format!(
            "draw stats: mesh depth check {}x{} {:?} op {op:?}: {} vertices, on screen {on} (passing {pass}), behind {behind}, off screen {off}; {}",
            w,
            h,
            depth.format,
            positions.len(),
            shown.join(", ")
        ));
    }

    pub(super) fn log(
        kind: &str,
        entry: &super::PipelineEntry,
        q: &strata_gpu::graphics::DrawQueryResults,
        ok: bool,
    ) {
        if q.left_out {
            unpick(entry.spirv_hash);
            static LEFT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = LEFT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                crate::crash::log_line(&format!(
                    "draw stats: {kind} ps {:016x} left out (pipeline still building; {n} so far), sampled again later",
                    entry.spirv_hash
                ));
            }
            return;
        }
        let s = &q.pipeline_stats;
        crate::crash::log_line(&format!(
            "draw stats: {kind} ps {:016x} vs {:016x} ok={ok}: samples {}; IA verts {} prims {}, VS {}, GS {} -> {}, clip in {} out {}, PS {}, HS {}, DS {}, CS {}",
            entry.spirv_hash,
            entry.vertex_hash,
            q.samples_passed,
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            s[9],
            s[10]
        ));
    }
}
