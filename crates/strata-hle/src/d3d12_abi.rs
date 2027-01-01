//! The title-facing Direct3D 12 objects: COM objects whose vtables follow
//! the published `d3d12.h` slot order (`IUnknown` → `ID3D12Object` →
//! `ID3D12DeviceChild` → each interface and its numbered successors), so
//! titles calling methods by slot reach real implementations.
//!
//! Coverage: `ID3D12Device` through `ID3D12Device5` (65 slots),
//! `ID3D12GraphicsCommandList` through `ID3D12GraphicsCommandList6` (80
//! slots), command queues, fences (with events and waits), resources
//! (committed, placed, reserved), descriptor heaps, root signatures,
//! pipeline states (desc and stream forms), command allocators, heaps, query
//! heaps and command signatures.
//!
//! No-API model: every resource, heap and descriptor lives in title memory
//! the GPU addresses directly (UMA, 64-bit BDA). Views are console
//! descriptor dwords written into heap memory (see [`crate::d3d12_types`]);
//! command lists record [`ThinCommand`]s; queues hand them to the engine
//! ([`crate::d3d12x::D3D12CommandQueueX`]), which runs translated shaders
//! with dynamic rendering, one bindless set and push constants. Nothing
//! Vulkan exists per D3D12 object.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use strata_gpu::graphics::GraphicsPsoState;
use strata_gpu::runner::ComputeRunner;
use strata_gpu::texture::TextureCache;
use strata_gpu::thin_list::{
    AccelBuild, AccelGeometry, ClearAspects, IndirectArg, IndirectLayout, PipelineKey, Surface,
    TextureCopy, ThinCommand, ThinCommandList,
};
use strata_gpu::uma::UmaManager;
use strata_shader::descriptor::ImageKind;

use crate::d3d12_types::*;
use crate::d3d12x::{D3D12CommandQueueX, PipelineTable, SharedTextures};

pub const S_OK: i32 = 0;
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
pub const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_FAIL: i32 = 0x8000_4005u32 as i32;
const HRESULT_WAIT_TIMEOUT: i32 = 0x8007_0102u32 as i32;
pub const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
pub const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
pub const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
pub const DXGI_ERROR_UNSUPPORTED: i32 = 0x887A_0004u32 as i32;
pub const DXGI_ERROR_DEVICE_REMOVED: i32 = 0x887A_0005u32 as i32;

/// `IUnknown` slots (0..3).
pub const SLOT_QUERY_INTERFACE: usize = 0;
pub const SLOT_ADD_REF: usize = 1;
pub const SLOT_RELEASE: usize = 2;
/// `ID3D12Object` slots (3..7).
pub const SLOT_GET_PRIVATE_DATA: usize = 3;
pub const SLOT_SET_PRIVATE_DATA: usize = 4;
pub const SLOT_SET_PRIVATE_DATA_INTERFACE: usize = 5;
pub const SLOT_SET_NAME: usize = 6;
/// `ID3D12DeviceChild` slot (7).
pub const SLOT_GET_DEVICE: usize = 7;

/// `ID3D12Fence` slots (8..11).
pub const FENCE_SLOT_GET_COMPLETED_VALUE: usize = 8;
pub const FENCE_SLOT_SET_EVENT_ON_COMPLETION: usize = 9;
pub const FENCE_SLOT_SIGNAL: usize = 10;
pub const FENCE_VTABLE_LEN: usize = 11;

/// `ID3D12Resource` slots (8..15).
pub const RESOURCE_SLOT_MAP: usize = 8;
pub const RESOURCE_SLOT_UNMAP: usize = 9;
pub const RESOURCE_SLOT_GET_DESC: usize = 10;
pub const RESOURCE_SLOT_GET_GPU_VA: usize = 11;
pub const RESOURCE_SLOT_WRITE_TO_SUBRESOURCE: usize = 12;
pub const RESOURCE_SLOT_READ_FROM_SUBRESOURCE: usize = 13;
pub const RESOURCE_SLOT_GET_HEAP_PROPERTIES: usize = 14;
pub const RESOURCE_VTABLE_LEN: usize = 15;

/// `ID3D12CommandQueue` slots (8..19).
pub const QUEUE_SLOT_UPDATE_TILE_MAPPINGS: usize = 8;
pub const QUEUE_SLOT_COPY_TILE_MAPPINGS: usize = 9;
pub const QUEUE_SLOT_EXECUTE_COMMAND_LISTS: usize = 10;
pub const QUEUE_SLOT_SET_MARKER: usize = 11;
pub const QUEUE_SLOT_BEGIN_EVENT: usize = 12;
pub const QUEUE_SLOT_END_EVENT: usize = 13;
pub const QUEUE_SLOT_SIGNAL: usize = 14;
pub const QUEUE_SLOT_WAIT: usize = 15;
pub const QUEUE_SLOT_GET_TIMESTAMP_FREQUENCY: usize = 16;
pub const QUEUE_SLOT_GET_CLOCK_CALIBRATION: usize = 17;
pub const QUEUE_SLOT_GET_DESC: usize = 18;
pub const QUEUE_SLOT_SUSPEND_X: usize = 23;
pub const QUEUE_SLOT_RESUME_X: usize = 24;
pub const QUEUE_SLOT_PRESENT_X: usize = 32;
pub const QUEUE_VTABLE_LEN: usize = QUEUE_SLOT_PRESENT_X + 1;

/// `ID3D12GraphicsCommandList` slots (8..60), then `…List1`..`…List6`.
pub const CMDLIST_SLOT_GET_TYPE: usize = 8;
pub const CMDLIST_SLOT_CLOSE: usize = 9;
pub const CMDLIST_SLOT_RESET: usize = 10;
pub const CMDLIST_SLOT_CLEAR_STATE: usize = 11;
pub const CMDLIST_SLOT_DRAW_INSTANCED: usize = 12;
pub const CMDLIST_SLOT_DRAW_INDEXED_INSTANCED: usize = 13;
pub const CMDLIST_SLOT_DISPATCH: usize = 14;
pub const CMDLIST_SLOT_COPY_BUFFER_REGION: usize = 15;
pub const CMDLIST_SLOT_COPY_TEXTURE_REGION: usize = 16;
pub const CMDLIST_SLOT_COPY_RESOURCE: usize = 17;
pub const CMDLIST_SLOT_COPY_TILES: usize = 18;
pub const CMDLIST_SLOT_RESOLVE_SUBRESOURCE: usize = 19;
pub const CMDLIST_SLOT_IA_SET_PRIMITIVE_TOPOLOGY: usize = 20;
pub const CMDLIST_SLOT_RS_SET_VIEWPORTS: usize = 21;
pub const CMDLIST_SLOT_RS_SET_SCISSOR_RECTS: usize = 22;
pub const CMDLIST_SLOT_OM_SET_BLEND_FACTOR: usize = 23;
pub const CMDLIST_SLOT_OM_SET_STENCIL_REF: usize = 24;
pub const CMDLIST_SLOT_SET_PIPELINE_STATE: usize = 25;
pub const CMDLIST_SLOT_RESOURCE_BARRIER: usize = 26;
pub const CMDLIST_SLOT_EXECUTE_BUNDLE: usize = 27;
pub const CMDLIST_SLOT_SET_DESCRIPTOR_HEAPS: usize = 28;
pub const CMDLIST_SLOT_SET_COMPUTE_ROOT_SIGNATURE: usize = 29;
pub const CMDLIST_SLOT_SET_GRAPHICS_ROOT_SIGNATURE: usize = 30;
pub const CMDLIST_SLOT_SET_COMPUTE_ROOT_DESCRIPTOR_TABLE: usize = 31;
pub const CMDLIST_SLOT_SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE: usize = 32;
pub const CMDLIST_SLOT_SET_COMPUTE_ROOT_32BIT_CONSTANT: usize = 33;
pub const CMDLIST_SLOT_SET_GRAPHICS_ROOT_32BIT_CONSTANT: usize = 34;
pub const CMDLIST_SLOT_SET_COMPUTE_ROOT_32BIT_CONSTANTS: usize = 35;
pub const CMDLIST_SLOT_SET_GRAPHICS_ROOT_32BIT_CONSTANTS: usize = 36;
pub const CMDLIST_SLOT_SET_COMPUTE_ROOT_CBV: usize = 37;
pub const CMDLIST_SLOT_SET_GRAPHICS_ROOT_CBV: usize = 38;
pub const CMDLIST_SLOT_SET_COMPUTE_ROOT_SRV: usize = 39;
pub const CMDLIST_SLOT_SET_GRAPHICS_ROOT_SRV: usize = 40;
pub const CMDLIST_SLOT_SET_COMPUTE_ROOT_UAV: usize = 41;
pub const CMDLIST_SLOT_SET_GRAPHICS_ROOT_UAV: usize = 42;
pub const CMDLIST_SLOT_IA_SET_INDEX_BUFFER: usize = 43;
pub const CMDLIST_SLOT_IA_SET_VERTEX_BUFFERS: usize = 44;
pub const CMDLIST_SLOT_SO_SET_TARGETS: usize = 45;
pub const CMDLIST_SLOT_OM_SET_RENDER_TARGETS: usize = 46;
pub const CMDLIST_SLOT_CLEAR_DEPTH_STENCIL_VIEW: usize = 47;
pub const CMDLIST_SLOT_CLEAR_RENDER_TARGET_VIEW: usize = 48;
pub const CMDLIST_SLOT_CLEAR_UAV_UINT: usize = 49;
pub const CMDLIST_SLOT_CLEAR_UAV_FLOAT: usize = 50;
pub const CMDLIST_SLOT_DISCARD_RESOURCE: usize = 51;
pub const CMDLIST_SLOT_BEGIN_QUERY: usize = 52;
pub const CMDLIST_SLOT_END_QUERY: usize = 53;
pub const CMDLIST_SLOT_RESOLVE_QUERY_DATA: usize = 54;
pub const CMDLIST_SLOT_SET_PREDICATION: usize = 55;
pub const CMDLIST_SLOT_SET_MARKER: usize = 56;
pub const CMDLIST_SLOT_BEGIN_EVENT: usize = 57;
pub const CMDLIST_SLOT_END_EVENT: usize = 58;
pub const CMDLIST_SLOT_EXECUTE_INDIRECT: usize = 59;
pub const CMDLIST_SLOT_ATOMIC_COPY_BUFFER_UINT: usize = 60;
pub const CMDLIST_SLOT_ATOMIC_COPY_BUFFER_UINT64: usize = 61;
pub const CMDLIST_SLOT_OM_SET_DEPTH_BOUNDS: usize = 62;
pub const CMDLIST_SLOT_SET_SAMPLE_POSITIONS: usize = 63;
pub const CMDLIST_SLOT_RESOLVE_SUBRESOURCE_REGION: usize = 64;
pub const CMDLIST_SLOT_SET_VIEW_INSTANCE_MASK: usize = 65;
pub const CMDLIST_SLOT_WRITE_BUFFER_IMMEDIATE: usize = 66;
pub const CMDLIST_SLOT_SET_PROTECTED_RESOURCE_SESSION: usize = 67;
pub const CMDLIST_SLOT_BEGIN_RENDER_PASS: usize = 68;
pub const CMDLIST_SLOT_END_RENDER_PASS: usize = 69;
pub const CMDLIST_SLOT_INITIALIZE_META_COMMAND: usize = 70;
pub const CMDLIST_SLOT_EXECUTE_META_COMMAND: usize = 71;
pub const CMDLIST_SLOT_BUILD_RAYTRACING_AS: usize = 72;
pub const CMDLIST_SLOT_EMIT_RAYTRACING_AS_POSTBUILD_INFO: usize = 73;
pub const CMDLIST_SLOT_COPY_RAYTRACING_AS: usize = 74;
pub const CMDLIST_SLOT_SET_PIPELINE_STATE1: usize = 75;
pub const CMDLIST_SLOT_DISPATCH_RAYS: usize = 76;
pub const CMDLIST_SLOT_RS_SET_SHADING_RATE: usize = 77;
pub const CMDLIST_SLOT_RS_SET_SHADING_RATE_IMAGE: usize = 78;
pub const CMDLIST_SLOT_DISPATCH_MESH: usize = 79;
/// Console command lists have slots past the PC interface (#148
/// `AllocateUploadMemory`).
pub const CMDLIST_VTABLE_LEN: usize = 160;
pub const CMDLIST_SLOT_ALLOCATE_UPLOAD_MEMORY: usize = 148;

/// `ID3D12Device` slots (7..44), then `ID3D12Device1`..`ID3D12Device5`.
pub const DEVICE_SLOT_GET_NODE_COUNT: usize = 7;
pub const DEVICE_SLOT_CREATE_COMMAND_QUEUE: usize = 8;
pub const DEVICE_SLOT_CREATE_COMMAND_ALLOCATOR: usize = 9;
pub const DEVICE_SLOT_CREATE_GRAPHICS_PSO: usize = 10;
pub const DEVICE_SLOT_CREATE_COMPUTE_PSO: usize = 11;
pub const DEVICE_SLOT_CREATE_COMMAND_LIST: usize = 12;
pub const DEVICE_SLOT_CHECK_FEATURE_SUPPORT: usize = 13;
pub const DEVICE_SLOT_CREATE_DESCRIPTOR_HEAP: usize = 14;
pub const DEVICE_SLOT_GET_DESCRIPTOR_HANDLE_INC: usize = 15;
pub const DEVICE_SLOT_CREATE_ROOT_SIGNATURE: usize = 16;
pub const DEVICE_SLOT_CREATE_CBV: usize = 17;
pub const DEVICE_SLOT_CREATE_SRV: usize = 18;
pub const DEVICE_SLOT_CREATE_UAV: usize = 19;
pub const DEVICE_SLOT_CREATE_RTV: usize = 20;
pub const DEVICE_SLOT_CREATE_DSV: usize = 21;
pub const DEVICE_SLOT_CREATE_SAMPLER: usize = 22;
pub const DEVICE_SLOT_COPY_DESCRIPTORS: usize = 23;
pub const DEVICE_SLOT_COPY_DESCRIPTORS_SIMPLE: usize = 24;
pub const DEVICE_SLOT_GET_RESOURCE_ALLOCATION_INFO: usize = 25;
pub const DEVICE_SLOT_GET_CUSTOM_HEAP_PROPERTIES: usize = 26;
pub const DEVICE_SLOT_CREATE_COMMITTED_RESOURCE: usize = 27;
pub const DEVICE_SLOT_CREATE_HEAP: usize = 28;
pub const DEVICE_SLOT_CREATE_PLACED_RESOURCE: usize = 29;
pub const DEVICE_SLOT_CREATE_RESERVED_RESOURCE: usize = 30;
pub const DEVICE_SLOT_CREATE_SHARED_HANDLE: usize = 31;
pub const DEVICE_SLOT_OPEN_SHARED_HANDLE: usize = 32;
pub const DEVICE_SLOT_OPEN_SHARED_HANDLE_BY_NAME: usize = 33;
pub const DEVICE_SLOT_MAKE_RESIDENT: usize = 34;
pub const DEVICE_SLOT_EVICT: usize = 35;
pub const DEVICE_SLOT_CREATE_FENCE: usize = 36;
pub const DEVICE_SLOT_GET_DEVICE_REMOVED_REASON: usize = 37;
pub const DEVICE_SLOT_GET_COPYABLE_FOOTPRINTS: usize = 38;
pub const DEVICE_SLOT_CREATE_QUERY_HEAP: usize = 39;
pub const DEVICE_SLOT_SET_STABLE_POWER_STATE: usize = 40;
pub const DEVICE_SLOT_CREATE_COMMAND_SIGNATURE: usize = 41;
pub const DEVICE_SLOT_GET_RESOURCE_TILING: usize = 42;
pub const DEVICE_SLOT_GET_ADAPTER_LUID: usize = 43;
pub const DEVICE_SLOT_CREATE_PIPELINE_LIBRARY: usize = 44;
pub const DEVICE_SLOT_SET_EVENT_ON_MULTIPLE_FENCE_COMPLETION: usize = 45;
pub const DEVICE_SLOT_SET_RESIDENCY_PRIORITY: usize = 46;
pub const DEVICE_SLOT_CREATE_PIPELINE_STATE: usize = 47;
pub const DEVICE_SLOT_OPEN_EXISTING_HEAP_FROM_ADDRESS: usize = 48;
pub const DEVICE_SLOT_OPEN_EXISTING_HEAP_FROM_FILE_MAPPING: usize = 49;
pub const DEVICE_SLOT_ENQUEUE_MAKE_RESIDENT: usize = 50;
pub const DEVICE_SLOT_CREATE_COMMAND_LIST1: usize = 51;
pub const DEVICE_SLOT_CREATE_PROTECTED_RESOURCE_SESSION: usize = 52;
pub const DEVICE_SLOT_CREATE_COMMITTED_RESOURCE1: usize = 53;
pub const DEVICE_SLOT_CREATE_HEAP1: usize = 54;
pub const DEVICE_SLOT_CREATE_RESERVED_RESOURCE1: usize = 55;
pub const DEVICE_SLOT_GET_RESOURCE_ALLOCATION_INFO1: usize = 56;
pub const DEVICE_SLOT_CREATE_LIFETIME_TRACKER: usize = 57;
pub const DEVICE_SLOT_REMOVE_DEVICE: usize = 58;
pub const DEVICE_SLOT_ENUMERATE_META_COMMANDS: usize = 59;
pub const DEVICE_SLOT_ENUMERATE_META_COMMAND_PARAMETERS: usize = 60;
pub const DEVICE_SLOT_CREATE_META_COMMAND: usize = 61;
pub const DEVICE_SLOT_CREATE_STATE_OBJECT: usize = 62;
pub const DEVICE_SLOT_GET_RAYTRACING_AS_PREBUILD_INFO: usize = 63;
pub const DEVICE_SLOT_CHECK_DRIVER_MATCHING_IDENTIFIER: usize = 64;
pub const DEVICE_VTABLE_LEN: usize = 65;

/// Legacy names kept for callers of the earlier ABI module.
pub type D3D12ResourceDesc = ResourceDesc;
pub type D3D12HeapProperties = HeapProperties;

/// ABI-compatible `D3D12_COMMAND_QUEUE_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3D12CommandQueueDesc {
    pub list_type: u32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

/// A single ABI-compatible COM vtable function pointer slot.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct VTableSlot(pub *const ());

// SAFETY: VTableSlot only holds immutable static function pointers.
unsafe impl Sync for VTableSlot {}
unsafe impl Send for VTableSlot {}

macro_rules! slot {
    ($f:expr) => {
        VTableSlot($f as *const ())
    };
}

mod console;
mod dxgi;
pub(crate) mod standing;
pub use console::{
    CHECKED_VERSION, CONSOLE_DEVICE_VTABLE, CONSOLE_LIST_VTABLE, CONSOLE_QUEUE_VTABLE, Edition,
    console_device_made, gxdk_edition_in_image, gxdk_edition_of_xbld, is_console_device,
    set_title_gxdk_edition, title_edition, xbox_create_device,
};

unsafe extern "win64" fn stub_ok(_this: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "win64" fn stub_void(_this: *mut c_void) {}

unsafe extern "win64" fn stub_notimpl(_this: *mut c_void) -> i32 {
    E_NOTIMPL
}

/// Logs `what` once per process (unsupported paths a title reaches).
fn log_once(what: &'static str) {
    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&what) {
        seen.push(what);
        crate::crash::log_line(what);
    }
}

// ============================================================================
// Shared COM plumbing
// ============================================================================

/// `ID3D12Object` private data and debug name.
#[derive(Default)]
pub struct ObjectMeta {
    pub name: String,
    pub private_data: HashMap<[u8; 16], Vec<u8>>,
    /// `SetPrivateDataInterface` objects (AddRef'd, released with us).
    pub interfaces: HashMap<[u8; 16], usize>,
}

/// The header every Strata D3D12 object starts with.
#[repr(C)]
pub struct ComBase {
    pub vtable: *const VTableSlot,
    /// `+0x8`: zero. Console titles' inlined code reads a device index
    /// (bits 0-2) and flag bits here, so the count is not kept here.
    pub flags: AtomicU32,
    /// `+0xC`: the reference count.
    pub refs: AtomicU32,
    /// `+0x10`: a pipeline state's packet head (`+0x10..+0x2C`, the 28
    /// bytes a title's inlined `SetPipelineState` copies into the stream:
    /// marker, 0, the object's own address, flags, tail). 0 elsewhere.
    pub packet_head: std::sync::atomic::AtomicU64,
    /// `+0x18..+0x38`: the console inline-writer fields (write cursor,
    /// buffer start / end). Command lists point them at their own inline
    /// buffer; pipeline states hold the rest of their packet there (self,
    /// flags, tail 0); other objects leave them null.
    pub inline: crate::console_list::InlineRecordSlots,
    /// `+0x38..+0x960`: further fields a title's inlined code reads and
    /// writes (`+0x140` flags, `+0x144` graphics root parameter headers,
    /// `+0x344` compute root parameter headers, `+0x544..+0x564` current
    /// pipeline shadow, plus forward console-layout padding). Nothing Strata
    /// keeps lives here.
    pub console: crate::console_list::ConsoleFields,
    /// The `ID3D12Device` that made the object (`GetDevice`).
    pub device: *mut c_void,
    pub meta: Mutex<ObjectMeta>,
    /// Lock-free fast-path flag: `false` until `SetPrivateData`/`SetPrivateDataInterface`
    /// is called, letting `com_release` and `com_get_private_data` skip locking `meta`.
    pub has_meta: std::sync::atomic::AtomicBool,
    drop_fn: unsafe fn(*mut c_void),
}

const _: () = {
    assert!(std::mem::offset_of!(ComBase, flags) == 0x8);
    assert!(std::mem::offset_of!(ComBase, refs) == 0xC);
    assert!(std::mem::offset_of!(ComBase, packet_head) == 0x10);
    assert!(std::mem::offset_of!(ComBase, inline) == 0x18);
    assert!(std::mem::offset_of!(ComBase, console) == crate::console_list::CONSOLE_FIELDS_START);
    assert!(
        std::mem::offset_of!(ComBase, console)
            + std::mem::size_of::<crate::console_list::ConsoleFields>()
            == crate::console_list::CONSOLE_FIELDS_END
    );
    assert!(
        std::mem::offset_of!(ComBase, inline)
            + std::mem::offset_of!(crate::console_list::InlineRecordSlots, buf_start)
            == 0x28
    );
    assert!(
        std::mem::offset_of!(ComBase, inline)
            + std::mem::offset_of!(crate::console_list::InlineRecordSlots, buf_end)
            == 0x30
    );
};

/// A COM object: the header, then the interface's own state.
#[repr(C)]
pub struct Com<T> {
    pub base: ComBase,
    pub inner: T,
}

unsafe fn drop_com<T>(p: *mut c_void) {
    unsafe { drop(Box::from_raw(p as *mut Com<T>)) };
}

impl<T> Com<T> {
    pub fn boxed(vtable: &'static [VTableSlot], device: *mut c_void, inner: T) -> *mut Self {
        if !device.is_null() {
            // Children keep their device alive (GetDevice hands it out).
            unsafe { com_add_ref(device) };
        }
        // A console device's children get the console's form of their
        // interface (more methods after PC's).
        let vtable = if console::is_console_device(device) {
            console::child_vtable(vtable)
        } else {
            vtable
        };
        Box::into_raw(Box::new(Self {
            base: ComBase {
                vtable: vtable.as_ptr(),
                flags: AtomicU32::new(0),
                refs: AtomicU32::new(1),
                packet_head: Default::default(),
                inline: Default::default(),
                console: Default::default(),
                device,
                meta: Mutex::new(ObjectMeta::default()),
                has_meta: std::sync::atomic::AtomicBool::new(false),
                drop_fn: drop_com::<T>,
            },
            inner,
        }))
    }

    /// # Safety
    /// `p` is a live `Com<T>`.
    pub unsafe fn from<'a>(p: *mut c_void) -> &'a Self {
        unsafe { &*(p as *const Self) }
    }

    /// The object's vtable as a slice of `n` slots (tests).
    ///
    /// # Safety
    /// The vtable has at least `n` slots.
    pub unsafe fn vtable(&self, n: usize) -> &[VTableSlot] {
        unsafe { std::slice::from_raw_parts(self.base.vtable, n) }
    }
}

/// `inner` of a `Com<T>` behind `p`, or `None` for null.
unsafe fn inner<'a, T>(p: *mut c_void) -> Option<&'a T> {
    (!p.is_null()).then(|| unsafe { &Com::<T>::from(p).inner })
}

unsafe extern "win64" fn com_qi(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if console::is_console_device(this) {
        if riid.is_null() {
            // SAFETY: `out` checked non-null above.
            unsafe { *out = std::ptr::null_mut() };
            return E_NOINTERFACE;
        }
        // SAFETY: the title's IID.
        let iid = unsafe { riid.cast::<[u8; 16]>().read_unaligned() };
        if dxgi::is_dxgi_device_iid(&iid) {
            // SAFETY: `this` is one of our devices; `out` checked above.
            return unsafe { dxgi::hand_out_dxgi_device(this, out) };
        }
        if iid == dxgi::IID_IUNKNOWN || console::is_device_iid(&iid) {
            unsafe {
                com_add_ref(this);
                *out = this;
            }
            return S_OK;
        }
        // SAFETY: `out` checked non-null above.
        unsafe { *out = std::ptr::null_mut() };
        return E_NOINTERFACE;
    }
    // A device asked for `IDXGIDevice` hands out its DXGI view: answering
    // with the device itself sent the title's `GetAdapter` (slot 7) to
    // `GetNodeCount`, which left the adapter null.
    if !riid.is_null() && starts_with_table(this, &device_tables()) {
        // SAFETY: the title's IID.
        let iid = unsafe { riid.cast::<[u8; 16]>().read_unaligned() };
        if dxgi::is_dxgi_device_iid(&iid) {
            // SAFETY: `this` is one of our devices; `out` checked above.
            return unsafe { dxgi::hand_out_dxgi_device(this, out) };
        }
    }
    unsafe {
        com_add_ref(this);
        *out = this;
    }
    S_OK
}

unsafe extern "win64" fn com_add_ref(this: *mut c_void) -> u32 {
    let b = unsafe { &*(this as *const ComBase) };
    b.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn com_release(this: *mut c_void) -> u32 {
    let b = unsafe { &*(this as *const ComBase) };
    let prev = b.refs.fetch_sub(1, Ordering::Release);
    if prev != 1 {
        return prev - 1;
    }
    std::sync::atomic::fence(Ordering::Acquire);
    let device = b.device;
    let interfaces: Vec<usize> = if b.has_meta.load(Ordering::Acquire) {
        b.meta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .interfaces
            .values()
            .copied()
            .collect()
    } else {
        Vec::new()
    };
    let drop_fn = b.drop_fn;
    unsafe {
        drop_fn(this);
        for i in interfaces {
            release(i as *mut c_void);
        }
        if !device.is_null() {
            release(device);
        }
    }
    0
}

/// Calls `Release` (slot 2) on any COM object.
unsafe fn release(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    unsafe {
        let vt = *(p as *const *const VTableSlot);
        let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute((*vt.add(2)).0);
        f(p);
    }
}

/// Calls `AddRef` (slot 1) on any COM object.
unsafe fn add_ref(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    unsafe {
        let vt = *(p as *const *const VTableSlot);
        let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute((*vt.add(1)).0);
        f(p);
    }
}

unsafe extern "win64" fn com_get_private_data(
    this: *mut c_void,
    guid: *const [u8; 16],
    data_size: *mut u32,
    out_data: *mut c_void,
) -> i32 {
    if guid.is_null() || data_size.is_null() {
        return E_INVALIDARG;
    }
    let b = unsafe { &*(this as *const ComBase) };
    if !b.has_meta.load(Ordering::Acquire) {
        unsafe { *data_size = 0 };
        return DXGI_ERROR_NOT_FOUND;
    }
    let key = unsafe { *guid };
    let guard = b.meta.lock().unwrap_or_else(|e| e.into_inner());
    let bytes: Vec<u8> = if let Some(bytes) = guard.private_data.get(&key) {
        bytes.clone()
    } else if let Some(&iface) = guard.interfaces.get(&key) {
        if !out_data.is_null() {
            unsafe { add_ref(iface as *mut c_void) };
        }
        (iface as u64).to_le_bytes().to_vec()
    } else {
        unsafe { *data_size = 0 };
        return DXGI_ERROR_NOT_FOUND;
    };
    let cap = unsafe { *data_size } as usize;
    unsafe { *data_size = bytes.len() as u32 };
    if !out_data.is_null() {
        if cap < bytes.len() {
            return 0x887A_0003u32 as i32; // DXGI_ERROR_MORE_DATA
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_data.cast::<u8>(), bytes.len())
        };
    }
    S_OK
}

unsafe extern "win64" fn com_set_private_data(
    this: *mut c_void,
    guid: *const [u8; 16],
    data_size: u32,
    data: *const c_void,
) -> i32 {
    if guid.is_null() {
        return E_INVALIDARG;
    }
    let b = unsafe { &*(this as *const ComBase) };
    let key = unsafe { *guid };
    let mut guard = b.meta.lock().unwrap_or_else(|e| e.into_inner());
    if data.is_null() || data_size == 0 {
        guard.private_data.remove(&key);
    } else {
        let slice = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), data_size as usize) };
        guard.private_data.insert(key, slice.to_vec());
        b.has_meta.store(true, Ordering::Release);
    }
    S_OK
}

unsafe extern "win64" fn com_set_private_data_interface(
    this: *mut c_void,
    guid: *const [u8; 16],
    iface: *mut c_void,
) -> i32 {
    if guid.is_null() {
        return E_INVALIDARG;
    }
    let b = unsafe { &*(this as *const ComBase) };
    let key = unsafe { *guid };
    let old = {
        let mut guard = b.meta.lock().unwrap_or_else(|e| e.into_inner());
        if iface.is_null() {
            guard.interfaces.remove(&key)
        } else {
            unsafe { add_ref(iface) };
            b.has_meta.store(true, Ordering::Release);
            guard.interfaces.insert(key, iface as usize)
        }
    };
    if let Some(o) = old {
        unsafe { release(o as *mut c_void) };
    }
    S_OK
}

unsafe extern "win64" fn com_set_name(this: *mut c_void, name: *const u16) -> i32 {
    if name.is_null() {
        return E_INVALIDARG;
    }
    let b = unsafe { &*(this as *const ComBase) };
    let mut len = 0usize;
    unsafe {
        while *name.add(len) != 0 && len < 4096 {
            len += 1;
        }
        b.meta.lock().unwrap_or_else(|e| e.into_inner()).name =
            String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
    }
    S_OK
}

unsafe extern "win64" fn com_get_device(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let b = unsafe { &*(this as *const ComBase) };
    if b.device.is_null() {
        unsafe { *out = std::ptr::null_mut() };
        return E_NOINTERFACE;
    }
    unsafe { com_qi(b.device, riid, out) }
}

/// Slots 0..8 every device child shares.
const fn base_slots<const N: usize>() -> [VTableSlot; N] {
    let mut vt = [VTableSlot(stub_notimpl as *const ()); N];
    vt[SLOT_QUERY_INTERFACE] = slot!(com_qi);
    vt[SLOT_ADD_REF] = slot!(com_add_ref);
    vt[SLOT_RELEASE] = slot!(com_release);
    vt[SLOT_GET_PRIVATE_DATA] = slot!(com_get_private_data);
    vt[SLOT_SET_PRIVATE_DATA] = slot!(com_set_private_data);
    vt[SLOT_SET_PRIVATE_DATA_INTERFACE] = slot!(com_set_private_data_interface);
    vt[SLOT_SET_NAME] = slot!(com_set_name);
    if N > SLOT_GET_DEVICE {
        vt[SLOT_GET_DEVICE] = slot!(com_get_device);
    }
    vt
}

/// Writes a freshly made object to `out` (`QueryInterface` semantics: `out`
/// null only checks parameters).
unsafe fn hand_out<T>(obj: *mut Com<T>, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        unsafe { com_release(obj.cast()) };
        return 1; // S_FALSE: parameters valid, nothing created
    }
    unsafe { *out = obj.cast() };
    S_OK
}

// ============================================================================
// The device backend
// ============================================================================

/// What a device shares with every object it makes: the GPU, console
/// memory, and the pipeline and texture tables its queues execute with.
pub struct Backend {
    pub runner: Arc<ComputeRunner>,
    pub uma: Arc<Mutex<UmaManager>>,
    pub pipelines: PipelineTable,
    pub textures: SharedTextures,
    replay_guard: Arc<Mutex<()>>,
    /// Image write-backs `textures` still owes title memory.
    late_wb: Arc<std::sync::atomic::AtomicUsize>,
    pub residency: crate::d3d12x::SharedResidency,
    pub(crate) precompiler: Option<crate::pipeline_warm::Precompiler>,
    /// The key of each pipeline content made so far (`PsoDigest::wide`):
    /// a creation identical to an earlier one shares its key and entry.
    pipeline_keys: Mutex<HashMap<u128, PipelineKey>>,
    /// Shader bytecode kept for deferred translation, one copy per content.
    shader_bytes: Mutex<HashMap<u128, Arc<[u8]>>>,
}

static SHARED_PIPELINES: AtomicU64 = AtomicU64::new(0);

/// Pipeline creations that matched an earlier one and shared its entry.
pub fn shared_pipeline_count() -> u64 {
    SHARED_PIPELINES.load(Ordering::Relaxed)
}

/// `STRATA_EAGER_PSO=1`: translate every pipeline when the title creates
/// it, as before deferral, instead of at the first submission binding it.
fn eager_pipelines() -> bool {
    static EAGER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EAGER.get_or_init(|| {
        crate::envx::var("STRATA_EAGER_PSO").is_ok_and(|v| v != "0" && !v.is_empty())
    })
}

static SHADER_TRANSLATIONS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub fn shader_translation_counts() -> (u64, u64) {
    (
        SHADER_TRANSLATIONS[1].load(Ordering::Relaxed),
        SHADER_TRANSLATIONS[0].load(Ordering::Relaxed),
    )
}

fn record_shader_translation(backend: &Backend, key: PipelineKey) {
    let translated = backend
        .pipelines
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&key);
    SHADER_TRANSLATIONS[usize::from(translated)].fetch_add(1, Ordering::Relaxed);
}

// SAFETY: the runner is internally synchronised; the rest is behind mutexes.
unsafe impl Send for Backend {}
unsafe impl Sync for Backend {}

/// Title-visible memory: a console allocation, its host pointer and its GPU
/// address.
#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub console_va: u64,
    pub host: u64,
    pub gpu_va: u64,
    pub size: u64,
    /// Freed when its owner goes (false for placed resources and views).
    pub owned: bool,
    /// From the GPU's UMA (false: plain host memory without a GPU address).
    pub uma: bool,
}

impl Backend {
    /// The key for a pipeline whose content digest is `wide`. A content
    /// seen before gets the earlier key: its translation is shared. A new
    /// one gets a new key, whose translation `job` makes and which runs at
    /// the first submission that binds it (`d3d12x::defer_pipeline`), or
    /// now under `STRATA_EAGER_PSO`.
    fn pipeline_key(
        &self,
        wide: u128,
        compute: bool,
        job: impl FnOnce(PipelineKey) -> crate::d3d12x::PipelineJob,
    ) -> PipelineKey {
        let key = {
            let mut keys = self.pipeline_keys.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&key) = keys.get(&wide) {
                SHARED_PIPELINES.fetch_add(1, Ordering::Relaxed);
                return key;
            }
            let key = next_pso_key();
            // Deferred before the key is published, so a creation that
            // shares it always finds either the job or the entry.
            crate::d3d12x::defer_pipeline(key, job(key));
            keys.insert(wide, key);
            key
        };
        crate::d3d12x::pipeline_created(key, wide, compute);
        if eager_pipelines() {
            crate::d3d12x::resolve_pipeline(key);
        }
        key
    }

    /// One shared copy of a shader's bytecode.
    fn keep_shader(&self, bytes: &[u8]) -> Arc<[u8]> {
        let mut d = PsoDigest::new(b"shader");
        d.field(bytes);
        self.shader_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(d.wide())
            .or_insert_with(|| Arc::from(bytes))
            .clone()
    }

    /// GPU-visible memory of `size` bytes, zeroed.
    fn alloc(&self, size: u64) -> Option<Block> {
        let mut u = self.uma.lock().unwrap_or_else(|e| e.into_inner());
        let a = u.allocate_resource(&self.runner, size.max(256)).ok()?;
        let host = a.cpu_ptr()? as u64;
        Some(Block {
            console_va: a.console_va,
            host,
            gpu_va: a.host_bda,
            size: a.size,
            owned: true,
            uma: true,
        })
    }

    fn free(&self, b: &Block) {
        if b.owned && b.uma {
            self.uma
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .free_allocation(&self.runner, b.console_va);
        }
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        drop(self.precompiler.take());
        // A queue keeps its device alive, so the backend outlives all of
        // its queues and can retire their shared images and upload tickets.
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .destroy(&self.runner);
        if let Err(error) = self.runner.flush_pipeline_cache() {
            crate::crash::log_line(&format!("pipeline cache: {error}"));
        }
        crate::pipeline_cache::released(self);
    }
}

fn trace_xres() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_TRACE_XRES").is_some())
}

/// Memory an object owns, freed through its device (or the title's
/// `__XMemAllocationHooks__` when `xmem_attrs` is `Some`) when the object goes.
pub struct Owned {
    pub dev: *mut c_void,
    pub mem: Block,
    pub xmem_attrs: Option<u64>,
}

impl Owned {
    pub fn block(dev: *mut c_void, mem: Block) -> Self {
        Self {
            dev,
            mem,
            xmem_attrs: None,
        }
    }

    pub fn xmem_hook(dev: *mut c_void, mem: Block, attrs: u64) -> Self {
        Self {
            dev,
            mem,
            xmem_attrs: Some(attrs),
        }
    }
}

// SAFETY: the device pointer is a COM reference the owner keeps alive.
unsafe impl Send for Owned {}
unsafe impl Sync for Owned {}

impl Drop for Owned {
    fn drop(&mut self) {
        if let Some(attrs) = self.xmem_attrs {
            if trace_xres() {
                crate::crash::log_line(&format!(
                    "XRES free {:#x}+{:#x}",
                    self.mem.host, self.mem.size
                ));
            }
            // SAFETY: allocated through the title's `__XMemAllocationHooks__` with `attrs`.
            unsafe {
                let _ = crate::thunks::xmem_title_hook_free(self.mem.host as *mut c_void, attrs);
            }
            return;
        }
        free_block(self.dev, &self.mem);
    }
}

/// Plain host memory for a device without a GPU (headless tests): the GPU
/// address is the host address.
fn host_layout(size: u64) -> Option<std::alloc::Layout> {
    // 64 KiB alignment, like D3D12 resource placement (and T# base addresses
    // need 256 bytes).
    let aligned = size.max(256).checked_next_multiple_of(65536)?;
    std::alloc::Layout::from_size_align(usize::try_from(aligned).ok()?, 65536).ok()
}

fn host_block(size: u64) -> Option<Block> {
    let layout = host_layout(size)?;
    // SAFETY: a non-zero-sized layout.
    let p = unsafe { std::alloc::alloc_zeroed(layout) } as u64;
    (p != 0).then_some(Block {
        console_va: p,
        host: p,
        gpu_va: p,
        size: layout.size() as u64,
        owned: true,
        uma: false,
    })
}

fn free_host_block(b: &Block) {
    if b.owned && !b.uma && b.host != 0 {
        // SAFETY: allocated by host_block with this layout.
        unsafe {
            std::alloc::dealloc(
                b.host as *mut u8,
                host_layout(b.size).expect("allocated layout"),
            )
        };
    }
}

/// `ID3D12Device` state.
pub struct DeviceInner {
    pub backend: Option<Arc<Backend>>,
}

pub type StandardDevice = Com<DeviceInner>;

fn device_inner<'a>(dev: *mut c_void) -> &'a DeviceInner {
    // SAFETY: callers pass the device that made them (a live StandardDevice).
    unsafe { &Com::<DeviceInner>::from(dev).inner }
}

fn alloc_block(dev: *mut c_void, size: u64) -> Option<Block> {
    if size > isize::MAX as u64 {
        return None;
    }
    if dev.is_null() {
        return host_block(size);
    }
    match &device_inner(dev).backend {
        Some(b) => b.alloc(size),
        None => host_block(size),
    }
}

fn free_block(dev: *mut c_void, b: &Block) {
    if !b.uma {
        free_host_block(b);
        return;
    }
    if !dev.is_null()
        && let Some(be) = &device_inner(dev).backend
    {
        be.free(b);
    }
}

// ============================================================================
// ID3D12Fence (11 slots)
// ============================================================================

pub struct FenceInner {
    progress: Arc<FenceProgress>,
    /// `(value, event)` pairs `SetEventOnCompletion` is waiting on.
    waiters: Mutex<Vec<(u64, FenceEvent)>>,
    pub cv: Condvar,
    pub cv_lock: Mutex<()>,
}

struct FenceProgress {
    value: AtomicU64,
    /// The highest value a queue has signalled whose work the card has yet
    /// to finish, and the thread that gave it to the card.
    promised: Mutex<Option<(u64, std::thread::ThreadId)>>,
    released: AtomicBool,
}

impl Drop for FenceInner {
    fn drop(&mut self) {
        self.progress.released.store(true, Ordering::SeqCst);
        multi_fence_hub_notify();
    }
}

struct MultiFenceWaiter {
    pairs: Vec<(Arc<FenceProgress>, u64)>,
    flags: u32,
    runner: Option<std::sync::Weak<strata_gpu::runner::ComputeRunner>>,
    event: FenceEvent,
}

impl MultiFenceWaiter {
    fn eval(&self) -> Result<bool, i32> {
        eval_multi_fence(&self.pairs, self.flags, self.runner.as_ref())
    }
}

#[cfg(test)]
static TEST_MULTI_FENCE_DEVICE_LOST: AtomicBool = AtomicBool::new(false);

fn eval_multi_fence(
    pairs: &[(Arc<FenceProgress>, u64)],
    flags: u32,
    runner: Option<&std::sync::Weak<strata_gpu::runner::ComputeRunner>>,
) -> Result<bool, i32> {
    #[cfg(test)]
    if TEST_MULTI_FENCE_DEVICE_LOST.load(Ordering::SeqCst) {
        return Err(DXGI_ERROR_DEVICE_REMOVED);
    }
    if runner
        .and_then(std::sync::Weak::upgrade)
        .is_some_and(|runner| runner.is_device_lost())
    {
        return Err(DXGI_ERROR_DEVICE_REMOVED);
    }
    let mut ready = 0;
    let mut pending = 0;
    for (fence, target) in pairs {
        let released = fence.released.load(Ordering::SeqCst);
        if fence.value.load(Ordering::SeqCst) >= *target {
            ready += 1;
        } else if !released {
            pending += 1;
        }
    }
    if flags == 1 {
        if ready + pending == 0 {
            Err(E_FAIL)
        } else {
            Ok(ready > 0)
        }
    } else if ready + pending == pairs.len() {
        Ok(pending == 0)
    } else {
        Err(E_FAIL)
    }
}

struct MultiFenceHub {
    waiters: Mutex<Vec<MultiFenceWaiter>>,
    cv: Condvar,
}

static MULTI_FENCE_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn multi_fence_hub() -> &'static MultiFenceHub {
    static HUB: std::sync::OnceLock<MultiFenceHub> = std::sync::OnceLock::new();
    HUB.get_or_init(|| MultiFenceHub {
        waiters: Mutex::new(Vec::new()),
        cv: Condvar::new(),
    })
}

fn multi_fence_hub_notify() {
    if MULTI_FENCE_ACTIVE.load(Ordering::SeqCst) == 0 {
        return;
    }
    let hub = multi_fence_hub();
    let mut to_signal = Vec::new();
    {
        let mut waiters = hub.waiters.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0usize;
        let mut i = 0;
        while i < waiters.len() {
            match waiters[i].eval() {
                Ok(false) => i += 1,
                Ok(true) | Err(DXGI_ERROR_DEVICE_REMOVED) => {
                    let w = waiters.swap_remove(i);
                    to_signal.push(w.event);
                    removed += 1;
                }
                Err(_) => {
                    waiters.swap_remove(i);
                    removed += 1;
                }
            }
        }
        if removed > 0 {
            MULTI_FENCE_ACTIVE.fetch_sub(removed, Ordering::SeqCst);
        }
        hub.cv.notify_all();
    }
    for event in to_signal {
        event.signal();
    }
}

/// Wakes any parked `SetEventOnMultipleFenceCompletion` waiters when the
/// underlying Vulkan device reports `VK_ERROR_DEVICE_LOST`.
pub(crate) fn notify_device_lost() {
    std::sync::atomic::fence(Ordering::SeqCst);
    multi_fence_hub_notify();
}

pub type StandardFence = Com<FenceInner>;

#[cfg(windows)]
unsafe extern "system" {
    fn SetEvent(h_event: *mut c_void) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn DuplicateHandle(
        source_process: *mut c_void,
        source: *mut c_void,
        target_process: *mut c_void,
        target: *mut *mut c_void,
        access: u32,
        inherit: i32,
        options: u32,
    ) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn QueryPerformanceCounter(count: *mut i64) -> i32;
}

#[cfg(not(windows))]
unsafe fn SetEvent(_h: *mut c_void) -> i32 {
    1
}

struct FenceEvent(usize);

impl FenceEvent {
    fn duplicate(event: *mut c_void) -> Result<Self, i32> {
        #[cfg(windows)]
        unsafe {
            let process = GetCurrentProcess();
            let mut handle = std::ptr::null_mut();
            const DUPLICATE_SAME_ACCESS: u32 = 2;
            if DuplicateHandle(
                process,
                event,
                process,
                &mut handle,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            ) == 0
            {
                return Err(E_INVALIDARG);
            }
            Ok(Self(handle as usize))
        }
        #[cfg(not(windows))]
        Ok(Self(event as usize))
    }

    fn signal(self) {
        if crate::wait_handles::enabled() {
            crate::wait_handles::record_signal(self.0, crate::wait_handles::capture_callers());
        }
        unsafe { SetEvent(self.0 as *mut c_void) };
    }
}

impl Drop for FenceEvent {
    fn drop(&mut self) {
        if crate::wait_handles::enabled() {
            crate::wait_handles::record_close(self.0);
        }
        #[cfg(windows)]
        unsafe {
            CloseHandle(self.0 as *mut c_void)
        };
    }
}

impl FenceInner {
    /// Completes the fence to `v`: fires the events waiting for it and wakes
    /// blocked waiters.
    pub fn signal(&self, v: u64) {
        let ready = {
            let mut waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            self.progress.value.store(v, Ordering::SeqCst);
            let (ready, pending): (Vec<_>, Vec<_>) =
                waiters.drain(..).partition(|(target, _)| *target <= v);
            *waiters = pending;
            ready
        };
        for (_, event) in ready {
            event.signal();
        }
        let _g = self.cv_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
        drop(_g);
        multi_fence_hub_notify();
    }

    /// Notes a queue's signal the card has yet to reach.
    fn promise(&self, v: u64) {
        let me = std::thread::current().id();
        let mut p = self
            .progress
            .promised
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if p.is_none_or(|(old, _)| old < v) {
            *p = Some((v, me));
        }
    }

    /// Whether what this thread gives the card next runs behind the signal
    /// of `v`: the card has passed it, or this thread sent it.
    fn reached_for_queue(&self, v: u64) -> bool {
        self.progress.value.load(Ordering::Acquire) >= v
            || self
                .progress
                .promised
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some_and(|(p, by)| p >= v && by == std::thread::current().id())
    }

    fn wait(&self, v: u64, timeout: std::time::Duration, device: *mut c_void) -> i32 {
        let _stall_guard = crate::live_stall::enter_stage(crate::live_stall::StallSample {
            stage: crate::live_stall::Stage::FenceWait,
            since: std::time::Instant::now(),
            tid: 0,
            pipeline: 0,
            shader: 0,
            target: Some(v),
            queue: None,
        });
        let deadline = std::time::Instant::now() + timeout;
        let mut g = self.cv_lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if device_removed(device) {
                return DXGI_ERROR_DEVICE_REMOVED;
            }
            if self.progress.value.load(Ordering::Acquire) >= v {
                return S_OK;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return HRESULT_WAIT_TIMEOUT;
            }
            let interval = (deadline - now).min(std::time::Duration::from_millis(50));
            g = self
                .cv
                .wait_timeout(g, interval)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

unsafe extern "win64" fn fence_get_completed(this: *mut c_void) -> u64 {
    let fence = unsafe { Com::<FenceInner>::from(this) };
    if device_removed(fence.base.device) {
        u64::MAX
    } else {
        fence.inner.progress.value.load(Ordering::Acquire)
    }
}

unsafe extern "win64" fn fence_set_event_on_completion(
    this: *mut c_void,
    value: u64,
    h_event: *mut c_void,
) -> i32 {
    let fence = unsafe { Com::<FenceInner>::from(this) };
    let f = &fence.inner;
    if device_removed(fence.base.device) {
        return DXGI_ERROR_DEVICE_REMOVED;
    }
    if h_event.is_null() {
        // A null event blocks until the value is reached.
        return f.wait(value, std::time::Duration::from_secs(10), fence.base.device);
    }
    let event = match FenceEvent::duplicate(h_event) {
        Ok(event) => event,
        Err(error) => return error,
    };
    let mut waiters = f.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if f.progress.value.load(Ordering::Acquire) < value {
        waiters.push((value, event));
        watch_fence_wait(this as usize, &f.progress, value);
    } else {
        drop(waiters);
        event.signal();
    }
    S_OK
}

/// Fence waits a title armed with `SetEventOnCompletion` and not yet reached.
static FENCE_WAITS: Mutex<
    Vec<(
        usize,
        std::sync::Weak<FenceProgress>,
        u64,
        std::time::Instant,
        bool,
    )>,
> = Mutex::new(Vec::new());

/// Logs (once each) fence waits still unmet after 15 s: a title blocked on
/// a fence its GPU work never reaches stops presenting with no other sign.
fn watch_fence_wait(fence: usize, progress: &Arc<FenceProgress>, value: u64) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("strata-fence-watch".into())
            .spawn(|| loop {
                std::thread::sleep(std::time::Duration::from_secs(5));
                let mut waits = FENCE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
                waits.retain(|(_, p, target, _, _)| {
                    p.upgrade().is_some_and(|p| {
                        !p.released.load(Ordering::Acquire) && p.value.load(Ordering::Acquire) < *target
                    })
                });
                for (fence, p, target, since, logged) in waits.iter_mut() {
                    if !*logged && since.elapsed() > std::time::Duration::from_secs(15) {
                        *logged = true;
                        let now = p.upgrade().map_or(0, |p| p.value.load(Ordering::Acquire));
                        crate::crash::log_line(&format!(
                            "fence {fence:#x} still at {now} after {:.0}s; a title event waits for {target}",
                            since.elapsed().as_secs_f64()
                        ));
                    }
                }
            });
    });
    let mut waits = FENCE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    if waits.len() < 4096 {
        waits.push((
            fence,
            Arc::downgrade(progress),
            value,
            std::time::Instant::now(),
            false,
        ));
    }
}

unsafe extern "win64" fn fence_signal(this: *mut c_void, val: u64) -> i32 {
    let fence = unsafe { Com::<FenceInner>::from(this) };
    if device_removed(fence.base.device) {
        return DXGI_ERROR_DEVICE_REMOVED;
    }
    // Set back: what queues signalled before no longer stands for it.
    fence
        .inner
        .progress
        .promised
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_if(|(p, _)| *p > val);
    fence.inner.signal(val);
    standing::go_on();
    S_OK
}

const FENCE_TABLE: [VTableSlot; FENCE_VTABLE_LEN] = {
    let mut vt = base_slots::<FENCE_VTABLE_LEN>();
    vt[FENCE_SLOT_GET_COMPLETED_VALUE] = slot!(fence_get_completed);
    vt[FENCE_SLOT_SET_EVENT_ON_COMPLETION] = slot!(fence_set_event_on_completion);
    vt[FENCE_SLOT_SIGNAL] = slot!(fence_signal);
    vt
};
static FENCE_VTABLE: [VTableSlot; FENCE_VTABLE_LEN] = FENCE_TABLE;

impl Com<FenceInner> {
    pub fn new_boxed(initial: u64) -> *mut Self {
        Self::new_boxed_with_device(initial, std::ptr::null_mut())
    }

    pub fn new_boxed_with_device(initial: u64, device: *mut c_void) -> *mut Self {
        Com::boxed(
            &FENCE_VTABLE,
            device,
            FenceInner {
                progress: Arc::new(FenceProgress {
                    value: AtomicU64::new(initial),
                    promised: Mutex::new(None),
                    released: AtomicBool::new(false),
                }),
                waiters: Mutex::new(Vec::new()),
                cv: Condvar::new(),
                cv_lock: Mutex::new(()),
            },
        )
    }
}

// ============================================================================
// ID3D12Resource (15 slots)
// ============================================================================

pub struct ResourceInner {
    pub desc: ResourceDesc,
    pub heap_props: HeapProperties,
    pub mem: Block,
    /// A placed resource's heap (kept alive while the resource lives).
    pub heap: *mut c_void,
    /// True when registered with `strata_gpu::card_only::take` at creation.
    gpu_only_registered: bool,
    /// The resource's own memory (committed and reserved resources).
    _owned: Option<Owned>,
}

/// Whether D3D12 resource-level GPU-only tracking is enabled
/// (`STRATA_GPU_ONLY_BUFFERS`, default on; `0` disables).
fn gpu_only_buffers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_GPU_ONLY_BUFFERS").is_ok_and(|v| v.trim() == "0"))
}

/// Returns `true` when a buffer resource belongs to a GPU-only heap (or a
/// large write-combine custom heap) and should avoid per-batch copy-backs
/// unless explicitly read by the CPU.
fn should_register_gpu_only(desc: &ResourceDesc, hp: &HeapProperties, size: u64) -> bool {
    if !gpu_only_buffers_enabled()
        || desc.dimension != DIMENSION_BUFFER
        || size < strata_gpu::card_home::BLOCK
    {
        return false;
    }
    match (hp.heap_type, hp.cpu_page_property) {
        (1, _) => true, // D3D12_HEAP_TYPE_DEFAULT
        (4, 1) => true, // CUSTOM + CPU_PAGE_PROPERTY_NOT_AVAILABLE
        (4, 2) => strata_gpu::card_only::wc_cutoff().is_some_and(|min| size >= min), // CUSTOM + WRITE_COMBINE
        _ => false,
    }
}

// SAFETY: the heap pointer is a COM object reference only.
unsafe impl Send for ResourceInner {}
unsafe impl Sync for ResourceInner {}

impl Drop for ResourceInner {
    fn drop(&mut self) {
        if straight_sparse_rgba8(&self.desc)
            && let Some(owner) = &self._owned
            && !owner.dev.is_null()
            && let Some(backend) = &device_inner(owner.dev).backend
        {
            if let Err(error) = backend.runner.release_sparse_resource(self.mem.gpu_va) {
                crate::crash::log_line(&format!("Sparse resource release: {error}"));
            }
            backend
                .uma
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sparse_pool
                .release_range(self.mem.gpu_va, self.mem.size);
        }

        if self.gpu_only_registered && self.mem.console_va != 0 {
            strata_gpu::card_only::give_back(self.mem.console_va);
        }
        if !self.heap.is_null() {
            unsafe { release(self.heap) };
        }
    }
}

pub type StandardResource = Com<ResourceInner>;

/// Recognises a resource produced by our device before interpreting its COM body.
pub(crate) unsafe fn is_present_resource(p: *mut c_void) -> bool {
    crate::d3d12x::readable(p as u64, size_of::<StandardResource>())
        && console::is_resource_vtable(unsafe { p.cast::<*const VTableSlot>().read_unaligned() })
}

impl ResourceInner {
    fn layout(&self) -> TextureLayout {
        TextureLayout::of(&self.desc)
    }

    /// Byte offset of subresource `sub` (0 for buffers).
    fn subresource_offset(&self, sub: u32) -> u64 {
        if self.desc.dimension == DIMENSION_BUFFER {
            return 0;
        }
        let t = self.layout();
        let (m, s) = t.subresource(sub);
        t.offset(m, s)
    }

    pub fn view(&self) -> ViewResource {
        ViewResource {
            gpu_va: self.mem.gpu_va,
            desc: self.desc,
        }
    }
}

/// The device that made the resource `p` (non-null, checked by `resource`).
unsafe fn device_of(p: *mut c_void) -> *mut c_void {
    unsafe { Com::<ResourceInner>::from(p) }.base.device
}

unsafe fn resource<'a>(p: *mut c_void) -> Option<&'a ResourceInner> {
    unsafe { inner::<ResourceInner>(p) }
}

unsafe extern "win64" fn res_map(
    this: *mut c_void,
    sub: u32,
    read_range: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let resource = unsafe { Com::<ResourceInner>::from(this) };
    let r = &resource.inner;
    if !out.is_null() {
        if r.mem.uma && !resource.base.device.is_null() {
            let start = r.subresource_offset(sub);
            let length = r.mem.size.saturating_sub(start);
            let [begin, end] = if read_range.is_null() {
                [0, length as usize]
            } else {
                unsafe { read_range.cast::<[usize; 2]>().read_unaligned() }
            };
            let end = (end as u64).min(length);
            let device = unsafe { Com::<DeviceInner>::from(resource.base.device) };
            if end > begin as u64
                && let Some(backend) = &device.inner.backend
            {
                let (va, len) = (r.mem.console_va + start + begin as u64, end - begin as u64);
                // A render target or storage image over these bytes may still
                // be owed to title memory: the CPU is about to read it.
                if backend.late_wb.load(Ordering::Acquire) != 0
                    && !crate::d3d12x::mapped_images::lands(va, len)
                {
                    let _replay = backend
                        .replay_guard
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let mem = crate::d3d12x::TitleMemory {
                        uma: Some(&backend.uma),
                        runner: Some(&backend.runner),
                    };
                    let mut textures = backend.textures.lock().unwrap_or_else(|e| e.into_inner());
                    if textures.owes_over(va, len) {
                        crate::d3d12x::mapped_images::mapped(va, len);
                    }
                    if let Err(error) =
                        mem.flush_image_alias(&backend.runner, &mut textures, va, len)
                    {
                        crate::crash::log_line(&format!("resource map write-back: {error}"));
                        return E_FAIL;
                    }
                }
                if let Err(error) = backend
                    .uma
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .readback(&backend.runner, va, len)
                {
                    crate::crash::log_line(&format!("resource map readback: {error}"));
                    return E_FAIL;
                }
            }
        }
        unsafe { *out = (r.mem.host + r.subresource_offset(sub)) as *mut c_void };
    }
    S_OK
}

unsafe extern "win64" fn res_unmap(_this: *mut c_void, _sub: u32, _range: *const c_void) {}

unsafe extern "win64" fn res_get_desc(
    this: *mut c_void,
    out: *mut ResourceDesc,
) -> *mut ResourceDesc {
    let r = unsafe { &Com::<ResourceInner>::from(this).inner };
    if !out.is_null() {
        unsafe { *out = r.desc };
    }
    out
}

unsafe extern "win64" fn res_get_gpu_va(this: *mut c_void) -> u64 {
    unsafe { Com::<ResourceInner>::from(this) }.inner.mem.gpu_va
}

/// Copies between a subresource and caller memory, row by row.
#[allow(clippy::too_many_arguments)]
unsafe fn subresource_copy(
    r: &ResourceInner,
    sub: u32,
    bx: *const Box3,
    user: *mut u8,
    row_pitch: u32,
    depth_pitch: u32,
    to_resource: bool,
) -> i32 {
    if user.is_null() {
        return E_INVALIDARG;
    }
    if r.desc.dimension == DIMENSION_BUFFER {
        let (start, end) = if bx.is_null() {
            (0, r.mem.size)
        } else {
            let b = unsafe { *bx };
            (u64::from(b.left), u64::from(b.right).min(r.mem.size))
        };
        let n = end.saturating_sub(start) as usize;
        unsafe {
            let res = (r.mem.host + start) as *mut u8;
            if to_resource {
                std::ptr::copy_nonoverlapping(user, res, n);
            } else {
                std::ptr::copy_nonoverlapping(res, user, n);
            }
        }
        return S_OK;
    }
    let t = r.layout();
    let (m, s) = t.subresource(sub);
    let (w, h) = t.extent(m);
    let b = if bx.is_null() {
        Box3 {
            left: 0,
            top: 0,
            front: 0,
            right: w,
            bottom: h,
            back: if t.is_3d { t.slices(m) } else { 1 },
        }
    } else {
        unsafe { *bx }
    };
    let bpe = u64::from(t.bytes);
    let blk = t.block;
    let row_bytes = u64::from(b.right.saturating_sub(b.left).div_ceil(blk)) * bpe;
    let rows = b.bottom.saturating_sub(b.top).div_ceil(blk);
    let pitch = t.row_pitch(m);
    let surface = texture_surface(&r.desc, r.mem.host, sub);
    if surface.tiling.is_some() {
        let Some(at) = surface.locator() else {
            return E_INVALIDARG;
        };
        for z in b.front..b.back {
            for y in 0..rows {
                for x in 0..b.right.saturating_sub(b.left).div_ceil(blk) {
                    let Some(res) = at(b.left / blk + x, b.top / blk + y, z) else {
                        return E_INVALIDARG;
                    };
                    let usr = (z - b.front) as usize * depth_pitch as usize
                        + y as usize * row_pitch as usize
                        + x as usize * bpe as usize;
                    // SAFETY: inside the subresource, and the caller's copy
                    // of it at the pitches given.
                    unsafe {
                        let usr = user.add(usr);
                        if to_resource {
                            std::ptr::copy_nonoverlapping(usr, res as *mut u8, bpe as usize);
                        } else {
                            std::ptr::copy_nonoverlapping(res as *const u8, usr, bpe as usize);
                        }
                    }
                }
            }
        }
        return S_OK;
    }
    for z in b.front..b.back {
        let slice = if t.is_3d { z } else { s };
        let base = r.mem.host + t.offset(m, slice);
        for y in 0..rows {
            let res = base + u64::from(b.top / blk + y) * pitch + u64::from(b.left / blk) * bpe;
            let usr = unsafe {
                user.add(
                    ((z - b.front) as usize) * depth_pitch as usize
                        + y as usize * row_pitch as usize,
                )
            };
            unsafe {
                if to_resource {
                    std::ptr::copy_nonoverlapping(usr, res as *mut u8, row_bytes as usize);
                } else {
                    std::ptr::copy_nonoverlapping(res as *const u8, usr, row_bytes as usize);
                }
            }
        }
    }
    S_OK
}

unsafe extern "win64" fn res_write_to_subresource(
    this: *mut c_void,
    dst_sub: u32,
    dst_box: *const Box3,
    src: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) -> i32 {
    let r = unsafe { &Com::<ResourceInner>::from(this).inner };
    unsafe {
        subresource_copy(
            r,
            dst_sub,
            dst_box,
            src as *mut u8,
            src_row_pitch,
            src_depth_pitch,
            true,
        )
    }
}

unsafe extern "win64" fn res_read_from_subresource(
    this: *mut c_void,
    dst: *mut c_void,
    dst_row_pitch: u32,
    dst_depth_pitch: u32,
    src_sub: u32,
    src_box: *const Box3,
) -> i32 {
    let r = unsafe { &Com::<ResourceInner>::from(this).inner };
    unsafe {
        subresource_copy(
            r,
            src_sub,
            src_box,
            dst as *mut u8,
            dst_row_pitch,
            dst_depth_pitch,
            false,
        )
    }
}

unsafe extern "win64" fn res_get_heap_props(
    this: *mut c_void,
    out_props: *mut HeapProperties,
    out_flags: *mut u32,
) -> i32 {
    let r = unsafe { &Com::<ResourceInner>::from(this).inner };
    if !out_props.is_null() {
        unsafe { *out_props = r.heap_props };
    }
    if !out_flags.is_null() {
        unsafe { *out_flags = 0 };
    }
    S_OK
}

const RESOURCE_TABLE: [VTableSlot; RESOURCE_VTABLE_LEN] = {
    let mut vt = base_slots::<RESOURCE_VTABLE_LEN>();
    vt[RESOURCE_SLOT_MAP] = slot!(res_map);
    vt[RESOURCE_SLOT_UNMAP] = slot!(res_unmap);
    vt[RESOURCE_SLOT_GET_DESC] = slot!(res_get_desc);
    vt[RESOURCE_SLOT_GET_GPU_VA] = slot!(res_get_gpu_va);
    vt[RESOURCE_SLOT_WRITE_TO_SUBRESOURCE] = slot!(res_write_to_subresource);
    vt[RESOURCE_SLOT_READ_FROM_SUBRESOURCE] = slot!(res_read_from_subresource);
    vt[RESOURCE_SLOT_GET_HEAP_PROPERTIES] = slot!(res_get_heap_props);
    vt
};
static RESOURCE_VTABLE: [VTableSlot; RESOURCE_VTABLE_LEN] = RESOURCE_TABLE;

/// Xbox `XALLOC_ATTRIBUTES` for committed D3D12 resource memory routed through
/// the title's `__XMemAllocationHooks__`: allocator ID `0x80` (`eXALLOCAllocatorId_D3D`),
/// page size (bits 14..15: 2 = 2 MiB for `>= 2 MiB`, else 1 = 64 KiB),
/// alignment log2 (bits 24..28), and memory type (bits 29..32: 1 for DEFAULT,
/// 3 for CPU-visible heaps).
fn console_resource_xmem_attributes(size: u64, alignment: u64, heap_type: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if size >= (2 << 20) { 2 } else { 1 };
    let memory: u64 = if heap_type == DEFAULT_HEAP { 1 } else { 3 };
    let align_log2 = u64::from(alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | (pages << 14) | (align_log2 << 24) | (memory << 29)
}

/// Per-resource alignment in bytes: honors explicit power-of-two
/// `desc.alignment`, uses 4 MiB for MSAA textures (`sample_count > 1`),
/// and defaults to 64 KiB otherwise.
pub(super) fn resource_alignment(desc: &ResourceDesc) -> u64 {
    if desc.alignment != 0 && desc.alignment.is_power_of_two() {
        return desc.alignment;
    }
    if desc.dimension != DIMENSION_BUFFER && desc.sample_count > 1 {
        return 4 << 20;
    }
    65_536
}

/// `(size, alignment)` of a texture in the console's own layout: what the
/// title is told it takes.
pub(super) fn console_size(desc: &ResourceDesc) -> Option<(u64, u64)> {
    if desc.dimension == DIMENSION_BUFFER {
        return None;
    }
    let xg_desc = crate::xg::XgResourceDesc {
        dimension: desc.dimension,
        alignment: desc.alignment,
        width: desc.width,
        height: desc.height,
        depth_or_array: desc.depth_or_array_size,
        mips: desc.mip_levels,
        format: desc.format,
        samples: desc.sample_count,
        quality: desc.sample_quality,
        layout: desc.layout,
        flags: desc.flags,
    };
    crate::xg::resource_footprint(&xg_desc)
}

/// Resource byte size rounded up to its effective alignment.
pub(super) fn aligned_resource_size(desc: &ResourceDesc) -> (u64, u64) {
    if let Some(footprint) = console_size(desc) {
        return footprint;
    }
    let align = resource_alignment(desc);
    let size = resource_size(desc)
        .checked_next_multiple_of(align)
        .unwrap_or(u64::MAX);
    (size, align)
}

impl Com<ResourceInner> {
    /// A committed resource: on a console device with `__XMemAllocationHooks__`
    /// installed, allocates through the title's hook (so scanout/render-target
    /// pool trackers count it); otherwise allocates through Strata's `alloc_block`.
    pub fn new_boxed(
        desc: ResourceDesc,
        heap_props: HeapProperties,
        device: *mut c_void,
    ) -> *mut Self {
        let (size, alignment) = aligned_resource_size(&desc);
        if console::is_console_device(device)
            && usize::try_from(size).is_ok_and(|s| s > 0 && s <= isize::MAX as usize)
        {
            let attrs = console_resource_xmem_attributes(size, alignment, heap_props.heap_type);
            if let Some(ptr) = unsafe { crate::thunks::xmem_title_hook_alloc(size as usize, attrs) }
                && !ptr.is_null()
            {
                let addr = ptr as u64;
                if crate::xmem_reserve::range_tracked(addr, size) {
                    let _ = crate::thunks::ensure_xmem_reserved_committed(addr, size);
                }
                if strata_gpu::guard_blocks::enabled() {
                    strata_gpu::guard_blocks::open_for_kernel(addr as usize, size as usize, false);
                }
                crate::tex_watch::open(addr, size, false);
                if trace_xres() {
                    crate::crash::log_line(&format!(
                        "XRES alloc {addr:#x}+{size:#x} dim={} {}x{}x{} fmt={} flags={:#x} heap={}",
                        desc.dimension,
                        desc.width,
                        desc.height,
                        desc.depth_or_array_size,
                        desc.format,
                        desc.flags,
                        heap_props.heap_type
                    ));
                }
                // SAFETY: the title's hook handed out `size` writable bytes.
                unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, size as usize) };
                let in_uma = !device.is_null()
                    && device_inner(device).backend.as_ref().is_some_and(|b| {
                        b.uma
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .translate_va(addr)
                            .is_some()
                    });
                let mem = Block {
                    console_va: addr,
                    host: addr,
                    gpu_va: addr,
                    size,
                    owned: true,
                    uma: in_uma,
                };
                let gpu_only_registered =
                    addr != 0 && should_register_gpu_only(&desc, &heap_props, mem.size);
                if gpu_only_registered {
                    strata_gpu::card_only::take(addr, mem.size);
                }
                return Com::boxed(
                    &RESOURCE_VTABLE,
                    device,
                    ResourceInner {
                        desc,
                        heap_props,
                        mem,
                        heap: std::ptr::null_mut(),
                        gpu_only_registered,
                        _owned: Some(Owned::xmem_hook(device, mem, attrs)),
                    },
                );
            }
        }
        let Some(mem) = alloc_block(device, size) else {
            return std::ptr::null_mut();
        };
        Self::with_memory(desc, heap_props, device, mem, std::ptr::null_mut())
    }

    fn with_memory(
        desc: ResourceDesc,
        heap_props: HeapProperties,
        device: *mut c_void,
        mem: Block,
        heap: *mut c_void,
    ) -> *mut Self {
        // Every resource is made here: views and copies must agree on where
        // a texture's blocks are.
        let desc = if console::is_console_device(device) && !unknown_layout_linear() {
            let out = resolve_console_layout(desc);
            if out.layout != desc.layout {
                log_once("texture without a layout: tiled as the console has it");
            }
            out
        } else {
            desc
        };
        let gpu_only_registered =
            mem.console_va != 0 && should_register_gpu_only(&desc, &heap_props, mem.size);
        if gpu_only_registered {
            strata_gpu::card_only::take(mem.console_va, mem.size);
        }
        Com::boxed(
            &RESOURCE_VTABLE,
            device,
            ResourceInner {
                desc,
                heap_props,
                mem,
                heap,
                gpu_only_registered,
                _owned: mem.owned.then_some(Owned::block(device, mem)),
            },
        )
    }
}

/// `STRATA_UNKNOWN_LAYOUT=linear`: take console textures without a layout
/// for linear, as before (copies behind the allocation are still left out).
fn unknown_layout_linear() -> bool {
    static LINEAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LINEAR.get_or_init(|| std::env::var("STRATA_UNKNOWN_LAYOUT").is_ok_and(|v| v == "linear"))
}

/// Report (the first few) a copy that would have written behind a texture.
/// The description names the layout that was not understood.
fn note_past_allocation(r: &ResourceInner, sub: u32, end: u64, told: u64) {
    static SEEN: AtomicU32 = AtomicU32::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
        let d = &r.desc;
        crate::crash::log_line(&format!(
            "CopyTextureRegion: left out, it ends behind the title's allocation: {end:#x} of {told:#x} at {:#x}, sub {sub}, {}x{}x{} mips {} format {} layout {:#x} flags {:#x}",
            r.mem.gpu_va,
            d.width,
            d.height,
            d.depth_or_array_size,
            d.mip_levels,
            d.format,
            d.layout,
            d.flags
        ));
    }
}

// ============================================================================
// Simple device children
// ============================================================================

pub struct DescriptorHeapInner {
    pub desc: DescriptorHeapDesc,
    pub mem: Block,
    _owned: Option<Owned>,
}

unsafe extern "win64" fn heap_get_desc(
    this: *mut c_void,
    out: *mut DescriptorHeapDesc,
) -> *mut DescriptorHeapDesc {
    if !out.is_null() {
        unsafe { *out = Com::<DescriptorHeapInner>::from(this).inner.desc };
    }
    out
}

unsafe extern "win64" fn heap_cpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
    if !out.is_null() {
        unsafe { *out = Com::<DescriptorHeapInner>::from(this).inner.mem.host };
    }
    out
}

unsafe extern "win64" fn heap_gpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
    if !out.is_null() {
        unsafe { *out = Com::<DescriptorHeapInner>::from(this).inner.mem.gpu_va };
    }
    out
}

const DESCRIPTOR_HEAP_TABLE: [VTableSlot; 11] = {
    let mut vt = base_slots::<11>();
    vt[8] = slot!(heap_get_desc);
    vt[9] = slot!(heap_cpu_start);
    vt[10] = slot!(heap_gpu_start);
    vt
};
static DESCRIPTOR_HEAP_VTABLE: [VTableSlot; 11] = DESCRIPTOR_HEAP_TABLE;

pub struct RootSignatureInner {
    pub layout: Arc<RootLayout>,
    /// The static samplers' S# table.
    pub samplers: Option<Block>,
    _owned: Option<Owned>,
}

const ROOT_SIGNATURE_TABLE: [VTableSlot; 8] = base_slots::<8>();
static ROOT_SIGNATURE_VTABLE: [VTableSlot; 8] = ROOT_SIGNATURE_TABLE;

pub struct PipelineStateInner {
    pub key: PipelineKey,
    pub compute: bool,
    pub root: Option<Arc<RootLayout>>,
    /// Digest of the creating descriptor's content (shaders, fixed state,
    /// input layout, root layout): the identity a pipeline library stores
    /// and checks, stable across processes because it holds no addresses.
    pub identity: u64,
}

/// FNV-1a over length-prefixed fields of a pipeline descriptor (`.0`, the
/// identity a pipeline library stores), beside SipHash over the same bytes
/// (`.1`): together the 128-bit [`Self::wide`] that tells identical
/// creations apart within a run.
struct PsoDigest(u64, std::hash::DefaultHasher);

impl PsoDigest {
    fn new(kind: &[u8]) -> Self {
        let mut d = Self(0xcbf2_9ce4_8422_2325, std::hash::DefaultHasher::new());
        d.field(kind);
        d
    }

    fn raw(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        std::hash::Hasher::write(&mut self.1, bytes);
    }

    /// Both digests: equal for equal descriptors, and for different ones
    /// only by a collision of two unrelated 64-bit hashes at once.
    fn wide(&self) -> u128 {
        (u128::from(std::hash::Hasher::finish(&self.1)) << 64) | u128::from(self.0)
    }

    fn field(&mut self, bytes: &[u8]) {
        self.raw(&(bytes.len() as u64).to_le_bytes());
        self.raw(bytes);
    }

    fn u32(&mut self, v: u32) {
        self.raw(&v.to_le_bytes());
    }

    /// A root signature by its parsed layout (absent: an empty field).
    fn root(&mut self, root: Option<&RootLayout>) {
        self.field(
            root.map(|r| format!("{r:?}"))
                .unwrap_or_default()
                .as_bytes(),
        );
    }

    /// A NUL-terminated guest string (semantic names), bounded.
    ///
    /// # Safety
    /// `p` is null or a readable C string.
    unsafe fn c_str(&mut self, p: *const u8) {
        let mut len = 0usize;
        if !p.is_null() {
            while len < 256 && unsafe { *p.add(len) } != 0 {
                len += 1;
            }
        }
        let bytes = if len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(p, len) }
        };
        self.field(bytes);
    }
}

/// D3D12_IA_VERTEX_INPUT_STRUCTURE_ELEMENT_COUNT.
const MAX_INPUT_ELEMENTS: u32 = 32;
/// Stream-output declaration entries beyond which a desc is not walked.
const MAX_SO_ENTRIES: u32 = 512;

fn compute_pso_identity(cs: &[u8], root: Option<&RootLayout>) -> u64 {
    compute_pso_digest(cs, root).0
}

fn compute_pso_digest(cs: &[u8], root: Option<&RootLayout>) -> PsoDigest {
    let mut d = PsoDigest::new(b"compute");
    d.field(cs);
    d.root(root);
    d
}

/// The identity of a graphics descriptor: every field that defines the
/// pipeline, with pointers replaced by what they point at.
///
/// # Safety
/// The descriptor's shader, input-layout and stream-output pointers are
/// null or readable for their stated counts.
unsafe fn graphics_pso_identity(
    g: &GraphicsPipelineStateDesc,
    as_bytes: Option<&[u8]>,
    ms: Option<&[u8]>,
    x: &PsoExtras,
) -> u64 {
    unsafe { graphics_pso_digest(g, as_bytes, ms, x) }.0
}

/// [`graphics_pso_identity`] with its wide digest.
///
/// # Safety
/// As [`graphics_pso_identity`].
unsafe fn graphics_pso_digest(
    g: &GraphicsPipelineStateDesc,
    as_bytes: Option<&[u8]>,
    ms: Option<&[u8]>,
    x: &PsoExtras,
) -> PsoDigest {
    let mut d = PsoDigest::new(b"graphics");
    for stage in [g.vs, g.ps, g.ds, g.hs, g.gs] {
        d.field(unsafe { stage.bytes() });
    }
    d.field(as_bytes.unwrap_or_default());
    d.field(ms.unwrap_or_default());
    d.root(root_of(g.root_signature).as_deref());
    d.field(format!("{:?}{:?}{:?}", g.blend, g.rasterizer, g.depth_stencil).as_bytes());
    if *x != PsoExtras::default() {
        d.field(format!("{x:?}").as_bytes());
    }
    for v in [
        g.sample_mask,
        g.ib_strip_cut_value,
        g.primitive_topology_type,
        g.num_render_targets,
        g.dsv_format,
        g.sample_count,
        g.sample_quality,
        g.flags,
    ]
    .into_iter()
    .chain(g.rtv_formats)
    {
        d.u32(v);
    }
    // D3D12_INPUT_ELEMENT_DESC (32 bytes): SemanticName, then six dwords.
    let il = g.input_layout;
    d.u32(il.num_elements);
    if !il.elements.is_null() && il.num_elements <= MAX_INPUT_ELEMENTS {
        for i in 0..il.num_elements as usize {
            let e = unsafe { il.elements.add(32 * i) };
            unsafe {
                d.c_str((e as *const *const u8).read_unaligned());
                d.raw(std::slice::from_raw_parts(e.add(8), 24));
            }
        }
    }
    // D3D12_SO_DECLARATION_ENTRY (24 bytes): Stream, SemanticName,
    // SemanticIndex, StartComponent, ComponentCount, OutputSlot.
    let so = g.stream_output;
    d.u32(so.num_entries);
    if !so.decl.is_null() && so.num_entries <= MAX_SO_ENTRIES {
        for i in 0..so.num_entries as usize {
            let e = unsafe { so.decl.add(24 * i) };
            unsafe {
                d.u32((e as *const u32).read_unaligned());
                d.c_str((e.add(8) as *const *const u8).read_unaligned());
                d.raw(std::slice::from_raw_parts(e.add(16), 7));
            }
        }
    }
    d.u32(so.num_strides);
    if !so.strides.is_null() && so.num_strides <= 4 {
        for i in 0..so.num_strides as usize {
            d.u32(unsafe { so.strides.add(i).read_unaligned() });
        }
    }
    d.u32(so.rasterized_stream);
    d
}

unsafe extern "win64" fn pso_get_cached_blob(_this: *mut c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = crate::thunks::ComBlob::new_boxed(Vec::new()) as *mut c_void };
    S_OK
}

const PIPELINE_STATE_TABLE: [VTableSlot; 9] = {
    let mut vt = base_slots::<9>();
    vt[8] = slot!(pso_get_cached_blob);
    vt
};
static PIPELINE_STATE_VTABLE: [VTableSlot; 9] = PIPELINE_STATE_TABLE;

pub struct AllocatorInner {
    pub list_type: u32,
}

const ALLOCATOR_TABLE: [VTableSlot; 9] = {
    let mut vt = base_slots::<9>();
    vt[8] = slot!(stub_ok); // Reset
    vt
};
static ALLOCATOR_VTABLE: [VTableSlot; 9] = ALLOCATOR_TABLE;

pub struct HeapInner {
    pub desc: HeapDesc,
    pub mem: Block,
    _owned: Owned,
}

impl Drop for HeapInner {
    fn drop(&mut self) {
        if !self._owned.dev.is_null()
            && let Some(backend) = &device_inner(self._owned.dev).backend
        {
            backend.runner.release_sparse_heap(self.mem.gpu_va);
            backend
                .uma
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sparse_pool
                .release_heap(self.mem.gpu_va);
        }
    }
}

unsafe extern "win64" fn d3d_heap_get_desc(this: *mut c_void, out: *mut HeapDesc) -> *mut HeapDesc {
    if !out.is_null() {
        unsafe { *out = Com::<HeapInner>::from(this).inner.desc };
    }
    out
}

const HEAP_TABLE: [VTableSlot; 9] = {
    let mut vt = base_slots::<9>();
    vt[8] = slot!(d3d_heap_get_desc);
    vt
};
static HEAP_VTABLE: [VTableSlot; 9] = HEAP_TABLE;

pub struct QueryHeapInner {
    pub desc: QueryHeapDesc,
    pub mem: Block,
    pub stride: u64,
    _owned: Owned,
}

static QUERY_HEAP_VTABLE: [VTableSlot; 8] = base_slots::<8>();

// Heap types and query types are distinct D3D12 enums. In particular,
// pipeline-statistics heaps are type 2 while their queries are type 3.
fn query_heap_stride(heap_type: u32) -> Option<u64> {
    match heap_type {
        0 | 1 | 5 => Some(8), // occlusion and timestamps
        2 => Some(88),        // pipeline statistics
        3 => Some(16),        // stream-output statistics
        8 => Some(112),       // pipeline statistics1 (mesh/amplification shader counters)
        _ => None,
    }
}

fn query_type_matches_heap(heap_type: u32, query_type: u32) -> bool {
    matches!(
        (heap_type, query_type),
        (0, 0 | 1) | (1 | 5, 2) | (2, 3) | (3, 4..=7) | (8, 10)
    )
}

fn query_range_address(
    h: &QueryHeapInner,
    query_type: u32,
    start: u32,
    count: u32,
) -> Option<(u64, u64)> {
    if !query_type_matches_heap(h.desc.query_type, query_type)
        || count == 0
        || start.checked_add(count)? > h.desc.count
    {
        return None;
    }
    let offset = h.stride.checked_mul(u64::from(start))?;
    let len = h.stride.checked_mul(u64::from(count))?;
    if offset.checked_add(len)? > h.mem.size {
        return None;
    }
    Some((h.mem.gpu_va.checked_add(offset)?, len))
}

pub struct CommandSignatureInner {
    pub layout: Arc<IndirectLayout>,
}

static COMMAND_SIGNATURE_VTABLE: [VTableSlot; 8] = base_slots::<8>();

// ============================================================================
// ID3D12GraphicsCommandList (80 slots)
// ============================================================================

/// What the root of one pipeline type (graphics or compute) holds.
#[derive(Clone)]
struct RootState {
    layout: Option<Arc<RootLayout>>,
    shadow: [u32; 256],
    sampler_table: u64,
}

impl Default for RootState {
    fn default() -> Self {
        Self {
            layout: None,
            shadow: [0; 256],
            sampler_table: 0,
        }
    }
}

#[derive(Default)]
struct ListState {
    graphics: RootState,
    compute: RootState,
    /// Which root signature (graphics or compute) was most recently bound.
    active_root_graphics: bool,
    /// Which root the engine last received (graphics or compute), and
    /// whether it changed since.
    pushed: Option<bool>,
    dirty: bool,
    /// Ending-access resolves recorded in `BeginRenderPass`, flushed by `EndRenderPass`.
    render_pass_resolves: Vec<ThinCommand>,
    resource_heap_va: u64,
    sampler_heap_va: u64,
}

pub struct CommandListInner {
    pub list_type: u32,
    pub closed: AtomicBool,
    pub thin: Mutex<ThinCommandList>,
    state: Mutex<ListState>,
    /// The buffer `+0x18` / `+0x28` / `+0x30` point at: what a title's
    /// inlined fast paths write ([`crate::console_list`]).
    pub inline_buf: crate::console_list::InlineBuffer,
    inline_draining: AtomicBool,
    /// `AllocateUploadMemory` blocks of this list.
    upload: Mutex<UploadArena>,
}

/// GPU-visible title memory a list hands out with `AllocateUploadMemory`.
/// A recording's blocks are reused only three recordings later: the GPU
/// may still read them after the list is reset (only an allocator reset
/// guarantees it has finished, and Strata does not track allocators).
#[derive(Default)]
struct UploadArena {
    /// `(start, capacity)` of the block being carved, and bytes used in it.
    cur: Option<(usize, usize)>,
    used: usize,
    /// Blocks of the current recording.
    blocks: Vec<(usize, usize)>,
    /// Blocks of the previous recordings, newest last.
    retired: std::collections::VecDeque<Vec<(usize, usize)>>,
    /// Blocks free for reuse.
    free: Vec<(usize, usize)>,
}

const UPLOAD_BLOCK: usize = 1 << 20;
const UPLOAD_KEEP_RECORDINGS: usize = 3;

impl UploadArena {
    fn take(&mut self, size: usize, align: usize) -> Option<usize> {
        let align = align.max(16).next_power_of_two();
        let size = size.max(16);
        if let Some((start, cap)) = self.cur {
            let at = (start + self.used).next_multiple_of(align);
            if at + size <= start + cap {
                self.used = at + size - start;
                return Some(at);
            }
        }
        let need = (size + align).max(UPLOAD_BLOCK);
        let block = match self.free.iter().position(|&(_, c)| c >= need) {
            Some(i) => self.free.swap_remove(i),
            None => {
                // SAFETY: XMem allocation, GPU-visible through the UMA.
                let p = unsafe {
                    crate::thunks::xmem_virtual_alloc(std::ptr::null_mut(), need, 0x3000, 0, 4)
                };
                if p.is_null() {
                    return None;
                }
                (p as usize, need)
            }
        };
        self.blocks.push(block);
        self.cur = Some(block);
        let at = block.0.next_multiple_of(align);
        self.used = at + size - block.0;
        Some(at)
    }

    /// A new recording: this one's blocks retire; old enough ones are reused.
    fn next_recording(&mut self) {
        let done = std::mem::take(&mut self.blocks);
        self.retired.push_back(done);
        while self.retired.len() > UPLOAD_KEEP_RECORDINGS {
            let old = self.retired.pop_front().unwrap_or_default();
            self.free.extend(old);
        }
        self.cur = None;
        self.used = 0;
    }
}

impl Drop for UploadArena {
    fn drop(&mut self) {
        let all = self
            .blocks
            .drain(..)
            .chain(self.retired.drain(..).flatten())
            .chain(self.free.drain(..));
        for (p, _) in all {
            // SAFETY: blocks from `xmem_virtual_alloc`; MEM_RELEASE.
            unsafe { crate::thunks::xmem_virtual_free(p as *mut c_void, 0, 0x8000) };
        }
    }
}

/// #148 `AllocateUploadMemory(size, alignment)`: CPU-writable, GPU-visible
/// memory for this recording (null when it cannot be had).
unsafe extern "win64" fn cl_allocate_upload_memory(
    this: *mut c_void,
    size: usize,
    align: usize,
) -> *mut u8 {
    let l = cl(this);
    let mut a = l.upload.lock().unwrap_or_else(|e| e.into_inner());
    a.take(size, align)
        .map_or(std::ptr::null_mut(), |p| p as *mut u8)
}

pub type StandardCommandList = Com<CommandListInner>;

/// The list behind `this`, after draining what the title wrote inline
/// since the last call: every vtable method goes through here, so inline
/// and vtable-recorded commands keep the title's order.
fn cl<'a>(this: *mut c_void) -> &'a CommandListInner {
    // SAFETY: called from this list's own vtable methods.
    let com = unsafe { Com::<CommandListInner>::from(this) };
    drain_inline(this, com);
    &com.inner
}

fn inline_index_buffer(va: u64, count: u32, index_type: u32) -> ThinCommand {
    let size = (crate::console_list::index_size(index_type) * u64::from(count))
        .min(u64::from(u32::MAX)) as u32;
    match index_type {
        0 | 1 => ThinCommand::SetIndexBuffer {
            va,
            size,
            index32: index_type == 1,
        },
        2 => ThinCommand::SetIndexBuffer8 { va, size },
        _ => ThinCommand::SetIndexBuffer {
            va: 0,
            size: 0,
            index32: false,
        },
    }
}

fn indexed_draw_signature() -> Arc<IndirectLayout> {
    static SIGNATURE: std::sync::OnceLock<Arc<IndirectLayout>> = std::sync::OnceLock::new();
    Arc::clone(SIGNATURE.get_or_init(|| {
        Arc::new(IndirectLayout {
            stride: IndirectArg::DrawIndexed.bytes(),
            args: vec![IndirectArg::DrawIndexed],
        })
    }))
}

fn drain_inline(this: *mut c_void, com: &Com<CommandListInner>) {
    let l = &com.inner;
    if l.inline_buf.read.load(Ordering::Acquire) >= com.base.inline.written() {
        return;
    }
    // Decoded draws flush the root through `cl` again: no re-entry.
    if l.inline_draining.swap(true, Ordering::AcqRel) {
        return;
    }
    let before = l.inline_buf.undecoded.load(Ordering::Relaxed);
    use crate::console_list::InlineOp as Op;
    use crate::console_list::RecordParam;
    let map_params = |lay: &Arc<RootLayout>| {
        lay.params
            .iter()
            .map(|p| match p {
                RootParam::Constants { .. } => RecordParam::Constants,
                RootParam::Table { .. } => RecordParam::Table,
                RootParam::Descriptor { .. } => RecordParam::Descriptor,
            })
            .collect()
    };
    let (compute_params, graphics_params, graphics_active) = {
        let st = l.state.lock().unwrap_or_else(|e| e.into_inner());
        (
            st.compute.layout.as_ref().map(map_params),
            st.graphics.layout.as_ref().map(map_params),
            st.active_root_graphics,
        )
    };
    for op in l.inline_buf.drain(
        &com.base.inline,
        &crate::console_list::HostMemory,
        compute_params,
        graphics_params,
        graphics_active,
    ) {
        match op {
            Op::Draw {
                vertex_count,
                instance_count,
            } => {
                crate::d3d12x::LAST_DRAW_SRC.store(1, Ordering::Relaxed);
                flush_root(this, true);
                l.thin
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .draw_instanced(vertex_count, instance_count, 0, 0);
            }
            Op::DrawIndexed {
                index_va,
                max_indices,
                index_type,
                index_count,
                first_index,
                instance_count,
            } => {
                flush_root(this, true);
                let mut thin = l.thin.lock().unwrap_or_else(|e| e.into_inner());
                thin.push(inline_index_buffer(index_va, max_indices, index_type));
                thin.draw_indexed_instanced(index_count, instance_count, first_index, 0, 0);
            }
            Op::DrawIndirect {
                args_va,
                indexed,
                index_va,
                max_indices,
                index_type,
            } => {
                flush_root(this, true);
                let mut thin = l.thin.lock().unwrap_or_else(|e| e.into_inner());
                if indexed {
                    thin.push(inline_index_buffer(index_va, max_indices, index_type));
                    thin.push(ThinCommand::ExecuteIndirect {
                        layout: indexed_draw_signature(),
                        max_count: 1,
                        args_va,
                        count_va: 0,
                    });
                } else {
                    thin.draw_indirect(args_va, u32::MAX, u32::MAX);
                }
            }
            Op::DrawIndirectMulti {
                args_va,
                count_va,
                max_count,
                stride,
                indexed,
                index_va,
                max_indices,
                index_type,
            } => {
                flush_root(this, true);
                let mut thin = l.thin.lock().unwrap_or_else(|e| e.into_inner());
                let arg = if indexed {
                    thin.push(inline_index_buffer(index_va, max_indices, index_type));
                    IndirectArg::DrawIndexed
                } else {
                    IndirectArg::Draw
                };
                let stride = if stride != 0 { stride } else { arg.bytes() };
                thin.push(ThinCommand::ExecuteIndirect {
                    layout: Arc::new(IndirectLayout {
                        stride,
                        args: vec![arg],
                    }),
                    max_count,
                    args_va,
                    count_va,
                });
            }
            Op::Dispatch {
                x,
                y,
                z,
                is_thread_count,
            } => {
                flush_root(this, false);
                record_dispatch(
                    &mut l.thin.lock().unwrap_or_else(|e| e.into_inner()),
                    [x, y, z],
                    is_thread_count,
                );
            }
            Op::Wait => {
                log_once("inline command stream: waits written as raw packets, kept");
                unsafe { console::cl_sync_full(this) };
            }
            Op::DispatchIndirect { args_va } => {
                flush_root(this, false);
                l.thin
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .dispatch_indirect(args_va);
            }
            Op::DispatchMesh { x, y, z } => {
                flush_root(this, true);
                l.thin
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(ThinCommand::DispatchMesh { x, y, z });
            }
            Op::DispatchMeshIndirectMulti {
                args_va,
                count_va,
                max_count,
                stride,
            } => {
                flush_root(this, true);
                let stride = if stride != 0 {
                    stride
                } else {
                    IndirectArg::DispatchMesh.bytes()
                };
                l.thin.lock().unwrap_or_else(|e| e.into_inner()).push(
                    ThinCommand::ExecuteIndirect {
                        layout: Arc::new(IndirectLayout {
                            stride,
                            args: vec![IndirectArg::DispatchMesh],
                        }),
                        max_count,
                        args_va,
                        count_va,
                    },
                );
            }
            Op::UserData {
                offset_dw, values, ..
            } => l
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_sgprs(offset_dw, &values),
            Op::Topology(t) => {
                crate::d3d12x::LAST_TOPO_INFO
                    .store((1u64 << 32) | (t as u32 as u64), Ordering::Relaxed);
                l.thin
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(ThinCommand::SetTopology(t));
            }
            Op::WriteMemory { va, values } => {
                let mut thin = l.thin.lock().unwrap_or_else(|e| e.into_inner());
                for (k, v) in values.into_iter().enumerate() {
                    thin.push(ThinCommand::FillMemory {
                        va: va + 4 * k as u64,
                        len: 4,
                        pattern: [v, 0, 0, 0],
                        dwords: 1,
                    });
                }
            }
            Op::CopyMemory { dst, src, bytes } => l
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ThinCommand::CopyMemory {
                    dst,
                    src,
                    len: bytes,
                }),
            Op::FillMemory { va, bytes, value } => l
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ThinCommand::FillMemory {
                    va,
                    len: bytes,
                    pattern: [value; 4],
                    dwords: 1,
                }),
            Op::Timestamp { va } => l
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ThinCommand::WriteTimestamp { va }),
            Op::RootArg {
                graphics,
                index,
                kind,
                offset_dw,
                values,
            } => match kind {
                RecordParam::Constants => root_constants(this, graphics, index, &values, offset_dw),
                RecordParam::Table => root_address(this, graphics, index, u64::from(values[0])),
                RecordParam::Descriptor => root_address(
                    this,
                    graphics,
                    index,
                    u64::from(values[0]) | (u64::from(values[1]) << 32),
                ),
            },
            Op::SetPipeline { pso } => unsafe { cl_set_pso(this, pso as usize as *mut c_void) },
            Op::Predication { va, skip_if_zero } => l
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ThinCommand::SetPredication { va, skip_if_zero }),
            Op::WaitValue {
                va,
                cmp,
                reference,
                wide,
            } => l
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ThinCommand::WaitValue {
                    va,
                    cmp,
                    reference,
                    mask: if wide { u64::MAX } else { u64::from(u32::MAX) },
                    wide,
                }),
        }
    }
    if l.inline_buf.overflowed() {
        log_once("inline command stream: write cursor overflowed inline buffer");
    }
    let after = l.inline_buf.undecoded.load(Ordering::Relaxed);
    if after != before {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let opcodes = crate::console_list::unknown_packets();
            if opcodes.is_empty() {
                crate::crash::log_line(&format!(
                    "inline command stream: {} undecoded packet(s) skipped (non-PM4 stop)",
                    after.saturating_sub(before)
                ));
            } else {
                crate::crash::log_line(&format!(
                    "inline command stream: {} undecoded packet(s) skipped (opcodes={opcodes:?})",
                    after.saturating_sub(before)
                ));
            }
        });
    }
    l.inline_draining.store(false, Ordering::Release);
}

fn record(this: *mut c_void, cmd: ThinCommand) {
    cl(this)
        .thin
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(cmd);
}

/// Before a draw (`graphics`) or dispatch: the engine gets that root's
/// SGPRs and layout if they changed or the other root was pushed last.
fn flush_root(this: *mut c_void, graphics: bool) {
    let l = cl(this);
    let mut st = l.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.pushed == Some(graphics) && !st.dirty {
        return;
    }
    let root = if graphics { &st.graphics } else { &st.compute };
    let (dwords, spilled, vt, param_offsets) =
        root.layout
            .as_ref()
            .map_or((32, false, 30, Vec::new()), |r| {
                (
                    r.dwords.max(32),
                    r.spilled,
                    r.vertex_table_sgpr,
                    r.params.iter().map(|p| p.sgpr() as u16).collect(),
                )
            });
    let values = root.shadow[..dwords.min(256) as usize].to_vec();
    let mut thin = l.thin.lock().unwrap_or_else(|e| e.into_inner());
    thin.push(ThinCommand::SetRootLayout {
        dwords,
        spilled,
        vertex_table_sgpr: vt,
        param_offsets,
        resource_heap_va: st.resource_heap_va,
        sampler_heap_va: st.sampler_heap_va,
    });
    thin.push_sgprs(0, &values);
    st.pushed = Some(graphics);
    st.dirty = false;
}

/// Writes root values: `sgpr` onward of the chosen root.
fn set_root(this: *mut c_void, graphics: bool, sgpr: usize, values: &[u32]) {
    let mut st = cl(this).state.lock().unwrap_or_else(|e| e.into_inner());
    let root = if graphics {
        &mut st.graphics
    } else {
        &mut st.compute
    };
    for (i, &v) in values.iter().enumerate() {
        if let Some(s) = root.shadow.get_mut(sgpr + i) {
            *s = v;
        }
    }
    st.dirty = true;
}

/// The user SGPR of root parameter `idx` of the chosen root.
fn param_sgpr(this: *mut c_void, graphics: bool, idx: u32) -> Option<(usize, RootParam)> {
    let st = cl(this).state.lock().unwrap_or_else(|e| e.into_inner());
    let root = if graphics { &st.graphics } else { &st.compute };
    let p = root.layout.as_ref()?.params.get(idx as usize)?.clone();
    Some((p.sgpr() as usize, p))
}

unsafe extern "win64" fn cl_get_type(this: *mut c_void) -> u32 {
    cl(this).list_type
}

unsafe extern "win64" fn cl_close(this: *mut c_void) -> i32 {
    cl(this).closed.store(true, Ordering::Release);
    S_OK
}

unsafe extern "win64" fn cl_reset(this: *mut c_void, _alloc: *mut c_void, pso: *mut c_void) -> i32 {
    let l = cl(this);
    l.closed.store(false, Ordering::Release);
    l.thin.lock().unwrap_or_else(|e| e.into_inner()).reset();
    l.upload
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .next_recording();
    let slots = unsafe { &Com::<CommandListInner>::from(this).base.inline };
    if slots.is_attached() {
        l.inline_buf.reset(slots);
    } else {
        l.inline_buf.reset_detached();
    }
    *l.state.lock().unwrap_or_else(|e| e.into_inner()) = ListState::default();
    if !pso.is_null() {
        unsafe { cl_set_pso(this, pso) };
    }
    S_OK
}

unsafe extern "win64" fn cl_clear_state(this: *mut c_void, pso: *mut c_void) {
    *cl(this).state.lock().unwrap_or_else(|e| e.into_inner()) = ListState::default();
    if !pso.is_null() {
        unsafe { cl_set_pso(this, pso) };
    }
}

unsafe extern "win64" fn cl_draw_instanced(this: *mut c_void, vc: u32, ic: u32, sv: u32, si: u32) {
    crate::d3d12x::LAST_DRAW_SRC.store(2, Ordering::Relaxed);
    flush_root(this, true);
    cl(this)
        .thin
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .draw_instanced(vc, ic, sv, si);
}

unsafe extern "win64" fn cl_draw_indexed_instanced(
    this: *mut c_void,
    index_count: u32,
    ic: u32,
    start_index: u32,
    base_vertex: i32,
    si: u32,
) {
    flush_root(this, true);
    cl(this)
        .thin
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .draw_indexed_instanced(index_count, ic, start_index, base_vertex, si);
}

unsafe extern "win64" fn cl_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    flush_root(this, false);
    cl(this)
        .thin
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .dispatch(x, y, z, [1, 1, 1], false);
}

/// Thread counts stay as they are: only the executor knows the group size
/// of the shader they run.
fn record_dispatch(thin: &mut ThinCommandList, [x, y, z]: [u32; 3], is_thread_count: bool) {
    thin.push(ThinCommand::Dispatch {
        x,
        y,
        z,
        is_thread_count,
    });
}

/// `DispatchX(x, y, z, flags)`: bit 5 (`USE_THREAD_DIMENSIONS`) makes x, y
/// and z count threads.
unsafe extern "win64" fn cl_dispatch_x(this: *mut c_void, x: u32, y: u32, z: u32, flags: u32) {
    flush_root(this, false);
    let mut thin = cl(this).thin.lock().unwrap_or_else(|e| e.into_inner());
    record_dispatch(&mut thin, [x, y, z], flags & 0x20 != 0);
}

unsafe extern "win64" fn cl_copy_buffer_region(
    this: *mut c_void,
    dst: *mut c_void,
    dst_offset: u64,
    src: *mut c_void,
    src_offset: u64,
    num_bytes: u64,
) {
    let (Some(d), Some(s)) = (unsafe { resource(dst) }, unsafe { resource(src) }) else {
        return;
    };
    record(
        this,
        ThinCommand::CopyMemory {
            dst: d.mem.gpu_va + dst_offset,
            src: s.mem.gpu_va + src_offset,
            len: num_bytes,
        },
    );
}

/// D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: placed footprint offsets.
const TEXTURE_DATA_PLACEMENT_ALIGNMENT: u64 = 512;
/// D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: placed footprint row pitches.
const TEXTURE_DATA_PITCH_ALIGNMENT: u64 = 256;

/// Bytes a placed footprint of `rows` block rows and `depth` slices spans
/// from its offset: whole pitches except the last row, which only needs
/// `row_bytes`. `None` on an invalid footprint or overflow.
fn placed_footprint_span(row_bytes: u64, pitch: u64, rows: u32, depth: u32) -> Option<u64> {
    if row_bytes == 0 || rows == 0 || depth == 0 || pitch < row_bytes {
        return None;
    }
    let slice_pitch = pitch.checked_mul(u64::from(rows))?;
    slice_pitch
        .checked_mul(u64::from(depth - 1))?
        .checked_add(pitch.checked_mul(u64::from(rows - 1))?)?
        .checked_add(row_bytes)
}

/// A copy location as a surface: address, pitches, element size, and the
/// subresource's extent in elements. `None` (after logging) for a location
/// whose subresource or footprint does not lie inside its resource.
fn copy_surface(loc: &TextureCopyLocation) -> Option<(Surface, [u32; 3], u32)> {
    let r = unsafe { resource(loc.resource) }?;
    if loc.copy_type > 1 {
        log_once("CopyTextureRegion: unknown texture copy location type");
        return None;
    }
    if loc.copy_type == 1 {
        // Placed footprint: offset, then format, width, height, depth, row pitch.
        if r.desc.dimension != DIMENSION_BUFFER {
            log_once("CopyTextureRegion: placed footprint on a non-buffer resource");
            return None;
        }
        let offset = u64::from(loc.u[0]) | (u64::from(loc.u[1]) << 32);
        let (fmt, w, h, d, pitch) = (loc.u[2], loc.u[3], loc.u[4], loc.u[5], loc.u[6]);
        if dxgi_format(fmt).is_none() {
            log_once("CopyTextureRegion: placed footprint has an unknown format");
            static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&fmt) && seen.len() < 32 {
                seen.push(fmt);
                crate::crash::log_line(&format!(
                    "CopyTextureRegion: footprint DXGI format {fmt} ({w}x{h}x{d}, pitch {pitch}) unknown"
                ));
            }
            return None;
        }
        let (bytes, block) = dxgi_bytes(fmt);
        let pitch = u64::from(pitch);
        let rows = h.div_ceil(block);
        let row_bytes = u64::from(w.div_ceil(block)) * u64::from(bytes);
        let span = placed_footprint_span(row_bytes, pitch, rows, d);
        if offset % TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0
            || pitch % TEXTURE_DATA_PITCH_ALIGNMENT != 0
            || span
                .and_then(|span| offset.checked_add(span))
                .is_none_or(|end| end > r.mem.size)
        {
            log_once("CopyTextureRegion: placed footprint is misaligned or exceeds its buffer");
            return None;
        }
        Some((
            Surface {
                va: r.mem.gpu_va.checked_add(offset)?,
                row_pitch: pitch,
                slice_pitch: pitch * u64::from(rows),
                bpe: bytes,
                tiling: None,
            },
            [w.div_ceil(block), rows, d],
            block,
        ))
    } else if r.desc.dimension == DIMENSION_BUFFER {
        None
    } else {
        let t = TextureLayout::of(&r.desc);
        let layers = if t.is_3d { 1 } else { t.depth_or_layers };
        if u64::from(loc.u[0]) >= u64::from(t.mips) * u64::from(layers) {
            log_once("CopyTextureRegion: subresource index out of range");
            return None;
        }
        let (m, _) = t.subresource(loc.u[0]);
        let (w, h) = t.extent(m);
        if console::is_console_device(unsafe { device_of(loc.resource) })
            && let Some((end, told)) = copy_past_allocation(&r.desc, loc.u[0])
        {
            note_past_allocation(r, loc.u[0], end, told);
            return None;
        }
        Some((
            texture_surface(&r.desc, r.mem.gpu_va, loc.u[0]),
            [
                w.div_ceil(t.block),
                h.div_ceil(t.block),
                if t.is_3d { t.slices(m) } else { 1 },
            ],
            t.block,
        ))
    }
}

/// The source box of a `CopyTextureRegion` in elements (blocks for BCn):
/// `(origin, extent)`. A block-compressed box must start on a block and end
/// on a block or at the subresource edge (`ext`, in blocks).
fn copy_source_box(b: Box3, blk: u32, ext: [u32; 3]) -> Option<([u32; 3], [u32; 3])> {
    if b.left >= b.right || b.top >= b.bottom || b.front >= b.back {
        return None;
    }
    if blk > 1 {
        let edge_ok = |end: u32, lim: u32| end % blk == 0 || end.div_ceil(blk) == lim;
        if b.left % blk != 0
            || b.top % blk != 0
            || !edge_ok(b.right, ext[0])
            || !edge_ok(b.bottom, ext[1])
        {
            return None;
        }
    }
    Some((
        [b.left / blk, b.top / blk, b.front],
        [
            b.right.div_ceil(blk) - b.left / blk,
            b.bottom.div_ceil(blk) - b.top / blk,
            b.back - b.front,
        ],
    ))
}

unsafe extern "win64" fn cl_copy_texture_region(
    this: *mut c_void,
    dst: *const TextureCopyLocation,
    dx: u32,
    dy: u32,
    dz: u32,
    src: *const TextureCopyLocation,
    src_box: *const Box3,
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let (Some((ds, dext, dblk)), Some((ss, sext, sblk))) = (
        copy_surface(unsafe { &*dst }),
        copy_surface(unsafe { &*src }),
    ) else {
        log_once("CopyTextureRegion: buffer-to-buffer or unknown resource location");
        return;
    };
    // Elements copy one to one: D3D12 lets a block-compressed texture and
    // an uncompressed one whose texel is the size of a block (BC1 and
    // R32G32_UINT, BC3 and R32G32B32A32_UINT) copy to each other, a block
    // per texel. Box and origins are in each side's own elements.
    // The depth plane of a 64-bit depth-stencil texture (D32_FLOAT_S8X24 and
    // its typeless forms) copies to a 32-bit texture or footprint: D3D12
    // addresses plane 0 as R32. The executor takes each element's low dword.
    let depth_plane = ds.bpe == 4 && ss.bpe == 8 && sblk == 1 && dblk == 1 && {
        let s = unsafe { &*src };
        s.copy_type == 0
            && unsafe { resource(s.resource) }.is_some_and(|r| (19..=22).contains(&r.desc.format))
    };
    if ds.bpe == 0 || (ds.bpe != ss.bpe && !depth_plane) {
        log_once("CopyTextureRegion: incompatible source/destination element or block size");
        static SEEN: std::sync::Mutex<Vec<(u32, u32, u32, u32)>> =
            std::sync::Mutex::new(Vec::new());
        let k = (ds.bpe, ss.bpe, dblk, sblk);
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&k) && seen.len() < 32 {
            seen.push(k);
            let fmt = |l: &TextureCopyLocation| -> (u32, u32) {
                if l.copy_type == 1 {
                    (l.u[2], u32::MAX)
                } else {
                    (
                        unsafe { resource(l.resource) }.map_or(0, |r| r.desc.format),
                        l.u[0],
                    )
                }
            };
            let (df, dsub) = fmt(unsafe { &*dst });
            let (sf, ssub) = fmt(unsafe { &*src });
            crate::crash::log_line(&format!(
                "CopyTextureRegion: element bytes dst {} src {}, blocks dst {dblk} src {sblk}; formats dst {df} (sub {dsub:#x}) src {sf} (sub {ssub:#x}), extents dst {dext:?} src {sext:?}",
                ds.bpe, ss.bpe
            ));
        }
        return;
    }
    if dblk > 1 && (dx % dblk != 0 || dy % dblk != 0) {
        log_once("CopyTextureRegion: unaligned block-compressed destination origin");
        return;
    }
    let (origin, extent) = if src_box.is_null() {
        ([0, 0, 0], sext)
    } else {
        match copy_source_box(unsafe { *src_box }, sblk, sext) {
            Some(b) => b,
            None => {
                log_once("CopyTextureRegion: empty, inverted or block-misaligned source box");
                return;
            }
        }
    };
    let dst_origin = [dx / dblk, dy / dblk, dz];
    let in_bounds = |orig: [u32; 3], ext: [u32; 3], lim: [u32; 3]| -> bool {
        orig[0].checked_add(ext[0]).is_some_and(|e| e <= lim[0])
            && orig[1].checked_add(ext[1]).is_some_and(|e| e <= lim[1])
            && orig[2].checked_add(ext[2]).is_some_and(|e| e <= lim[2])
    };
    if !in_bounds(origin, extent, sext) || !in_bounds(dst_origin, extent, dext) {
        log_once("CopyTextureRegion: copy box exceeds source or destination bounds");
        return;
    }
    let (dst_loc, src_loc) = (unsafe { &*dst }, unsafe { &*src });
    if dst_loc.copy_type == 0
        && src_loc.copy_type == 0
        && dst_loc.resource == src_loc.resource
        && dst_loc.u[0] == src_loc.u[0]
    {
        let overlaps = (0..3).all(|i| {
            origin[i] < dst_origin[i].saturating_add(extent[i])
                && dst_origin[i] < origin[i].saturating_add(extent[i])
        });
        if overlaps {
            log_once("CopyTextureRegion: overlapping same-subresource copy");
            return;
        }
    }
    let mut copy = TextureCopy {
        dst: ds,
        dst_origin,
        src: ss,
        src_origin: origin,
        extent,
    };
    crate::hair_tables::early(&mut copy, |bytes, align| {
        let mut own = cl(this).upload.lock().unwrap_or_else(|e| e.into_inner());
        own.take(bytes, align)
    });
    record(this, ThinCommand::CopyTexture(Box::new(copy)));
}

unsafe extern "win64" fn cl_copy_resource(this: *mut c_void, dst: *mut c_void, src: *mut c_void) {
    let (Some(d), Some(s)) = (unsafe { resource(dst) }, unsafe { resource(src) }) else {
        return;
    };
    // Same desc, same layout: the bytes copy as they are.
    let len = if s.desc.dimension == DIMENSION_BUFFER {
        s.desc.width
    } else {
        texture_bytes(&s.desc)
    };
    record(
        this,
        ThinCommand::CopyMemory {
            dst: d.mem.gpu_va,
            src: s.mem.gpu_va,
            len: len.min(d.mem.size).min(s.mem.size),
        },
    );
}

/// `D3D12_RESOLVE_MODE_DECOMPRESS`: same sample count on both sides.
const RESOLVE_MODE_DECOMPRESS: u32 = 0;
/// `D3D12_RESOLVE_MODE_AVERAGE`: what `ResolveSubresource` performs.
const RESOLVE_MODE_AVERAGE: u32 = 3;

unsafe extern "win64" fn cl_resolve_subresource(
    this: *mut c_void,
    dst: *mut c_void,
    dst_sub: u32,
    src: *mut c_void,
    src_sub: u32,
    format: u32,
) {
    // The whole subresource, averaged: the region path with a null rect.
    unsafe {
        cl_resolve_subresource_region(
            this,
            dst,
            dst_sub,
            0,
            0,
            src,
            src_sub,
            std::ptr::null(),
            format,
            RESOLVE_MODE_AVERAGE,
        )
    };
}

unsafe extern "win64" fn cl_ia_set_topology(this: *mut c_void, t: u32) {
    crate::d3d12x::LAST_TOPO_INFO.store((2u64 << 32) | u64::from(t), Ordering::Relaxed);
    if t != 4 && t != 5 {
        static SEEN: std::sync::Mutex<u64> = std::sync::Mutex::new(0);
        let bit = if t < 64 { 1u64 << t } else { 0 };
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if bit != 0 && (*seen & bit) == 0 {
            *seen |= bit;
            crate::crash::log_line(&format!("IASetPrimitiveTopology: raw={t}"));
        }
    }
    // Console D3D_PRIMITIVE_TOPOLOGY_RECTLIST (17 / 0x11): marked so the draw runs
    // as a triangle list through the rect geometry shader (`strata_shader::rect`).
    let vk_t = if t == strata_shader::rect::RECTLIST_TOPOLOGY_ID {
        strata_shader::rect::RECTLIST_VK_MARKER
    } else {
        vk_topology(t)
    };
    record(this, ThinCommand::SetTopology(vk_t));
}

/// D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE.
const MAX_VIEWPORTS: u32 = 16;

/// How many of `items` a draw sees: Strata's draw state holds one viewport
unsafe extern "win64" fn cl_rs_set_viewports(this: *mut c_void, n: u32, vps: *const Viewport) {
    if n == 0 || vps.is_null() || n > MAX_VIEWPORTS {
        log_once("RSSetViewports: empty, null or over-long viewport list ignored");
        return;
    }
    let list = unsafe { std::slice::from_raw_parts(vps, n as usize) };
    if list.len() == 1 {
        let v = list[0];
        record(
            this,
            ThinCommand::SetViewport(
                [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits),
            ),
        );
    } else {
        let packed: Vec<[u32; 6]> = list
            .iter()
            .map(|v| [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits))
            .collect();
        record(this, ThinCommand::SetViewports(packed.into_boxed_slice()));
    }
}

unsafe extern "win64" fn cl_rs_set_scissor_rects(this: *mut c_void, n: u32, rects: *const Rect) {
    if n == 0 || rects.is_null() || n > MAX_VIEWPORTS {
        log_once("RSSetScissorRects: empty, null or over-long rect list ignored");
        return;
    }
    let list = unsafe { std::slice::from_raw_parts(rects, n as usize) };
    if list.len() == 1 {
        let r = list[0];
        record(
            this,
            ThinCommand::SetScissor([r.left, r.top, r.right, r.bottom]),
        );
    } else {
        let packed: Vec<[i32; 4]> = list
            .iter()
            .map(|r| [r.left, r.top, r.right, r.bottom])
            .collect();
        record(this, ThinCommand::SetScissors(packed.into_boxed_slice()));
    }
}

unsafe extern "win64" fn cl_om_set_blend_factor(this: *mut c_void, f: *const f32) {
    let v = if f.is_null() {
        [1.0; 4]
    } else {
        unsafe { std::ptr::read_unaligned(f as *const [f32; 4]) }
    };
    record(this, ThinCommand::SetBlendFactor(v.map(f32::to_bits)));
}

unsafe extern "win64" fn cl_om_set_stencil_ref(this: *mut c_void, r: u32) {
    record(this, ThinCommand::SetStencilRef(r));
}

unsafe extern "win64" fn cl_set_pso(this: *mut c_void, pso: *mut c_void) {
    let Some(p) = (unsafe { inner::<PipelineStateInner>(pso) }) else {
        return;
    };
    let key = p.key;
    cl(this)
        .thin
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .bind_pipeline(key);
    let com = unsafe { Com::<CommandListInner>::from(this) };
    com.base.console.set_current_pipeline(pso as u64);
}

unsafe extern "win64" fn cl_resource_barrier(
    this: *mut c_void,
    n: u32,
    barriers: *const ResourceBarrier,
) {
    if n == 0 || barriers.is_null() {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(barriers, n as usize) };
    let mut thin = cl(this).thin.lock().unwrap_or_else(|e| e.into_inner());
    for b in slice {
        let va = unsafe { resource(b.resource) }.map_or(0, |r| r.mem.gpu_va);
        // Only a transition names states: an unordered access or aliasing
        // barrier's words are whatever was there, and it waits for all.
        const TRANSITION: u32 = 0;
        const UNORDERED_ACCESS: u32 = 0x8;
        let (before, after) = match b.barrier_type {
            TRANSITION => (b.u[1], b.u[2]),
            _ => (UNORDERED_ACCESS, 0),
        };
        thin.resource_barrier(va, before, after);
    }
}

unsafe extern "win64" fn cl_execute_bundle(this: *mut c_void, bundle: *mut c_void) {
    let Some(b) = (unsafe { inner::<CommandListInner>(bundle) }) else {
        return;
    };
    let cmds: Vec<ThinCommand> = b
        .thin
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .commands()
        .to_vec();
    let mut t = cl(this).thin.lock().unwrap_or_else(|e| e.into_inner());
    for c in cmds {
        t.push(c);
    }
    // The bundle's binds may have changed the engine's root.
    cl(this)
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .dirty = true;
}

unsafe extern "win64" fn cl_set_descriptor_heaps(
    this: *mut c_void,
    n: u32,
    heaps: *const *mut c_void,
) {
    if heaps.is_null() || n == 0 {
        return;
    }
    let mut st = cl(this).state.lock().unwrap_or_else(|e| e.into_inner());
    for i in 0..n.min(4) as usize {
        // SAFETY: `heaps` points to at least `n` pointers from the title.
        let ptr = unsafe { *heaps.add(i) };
        if let Some(h) = unsafe { inner::<DescriptorHeapInner>(ptr) } {
            match h.desc.heap_type {
                0 => st.resource_heap_va = h.mem.gpu_va,
                1 => st.sampler_heap_va = h.mem.gpu_va,
                _ => {}
            }
            st.dirty = true;
        }
    }
}

fn set_root_signature(this: *mut c_void, rs: *mut c_void, graphics: bool) {
    let Some(r) = (unsafe { inner::<RootSignatureInner>(rs) }) else {
        return;
    };
    let mut st = cl(this).state.lock().unwrap_or_else(|e| e.into_inner());
    st.active_root_graphics = graphics;
    let root = if graphics {
        &mut st.graphics
    } else {
        &mut st.compute
    };
    if root
        .layout
        .as_ref()
        .is_some_and(|l| Arc::ptr_eq(l, &r.layout))
    {
        return;
    }
    root.layout = Some(Arc::clone(&r.layout));
    // The headers a title's inlined root-argument writes start from.
    let com = unsafe { Com::<CommandListInner>::from(this) };
    for i in 0..crate::console_list::MAX_ROOT_PARAMS {
        if graphics {
            com.base.console.set_graphics_param_header(i);
        } else {
            com.base.console.set_param_header(i);
        }
    }
    root.shadow = [0; 256];
    root.sampler_table = r.samplers.map_or(0, |b| b.gpu_va);
    if let (Some(s), true) = (r.layout.sampler_table_sgpr, root.sampler_table != 0) {
        let a = root.sampler_table;
        root.shadow[s as usize] = a as u32;
        root.shadow[s as usize + 1] = (a >> 32) as u32;
    }
    st.dirty = true;
}

unsafe extern "win64" fn cl_set_compute_root_signature(this: *mut c_void, rs: *mut c_void) {
    set_root_signature(this, rs, false);
}

unsafe extern "win64" fn cl_set_graphics_root_signature(this: *mut c_void, rs: *mut c_void) {
    set_root_signature(this, rs, true);
}

fn root_address(this: *mut c_void, graphics: bool, idx: u32, va: u64) {
    let gpu_va = if va == 0 {
        0
    } else {
        let dev = unsafe { Com::<CommandListInner>::from(this).base.device };
        let uma = (!dev.is_null())
            .then(|| device_inner(dev).backend.as_ref().map(|b| b.uma.as_ref()))
            .flatten();
        crate::d3d12x::translate_gpu_va(uma, va)
    };
    match param_sgpr(this, graphics, idx) {
        Some((s, _)) => set_root(this, graphics, s, &[gpu_va as u32, (gpu_va >> 32) as u32]),
        None => log_once("root parameter set without a root signature"),
    }
}

unsafe extern "win64" fn cl_set_compute_root_table(this: *mut c_void, idx: u32, handle: u64) {
    root_address(this, false, idx, handle);
}

unsafe extern "win64" fn cl_set_graphics_root_table(this: *mut c_void, idx: u32, handle: u64) {
    root_address(this, true, idx, handle);
}

fn root_constants(this: *mut c_void, graphics: bool, idx: u32, values: &[u32], offset: u32) {
    match param_sgpr(this, graphics, idx) {
        Some((s, _)) => set_root(this, graphics, s + offset as usize, values),
        // No root signature yet (the D3D12.X test path): constants go to SGPRs from 0.
        None => set_root(this, graphics, offset as usize, values),
    }
}

unsafe extern "win64" fn cl_set_compute_root_constant(
    this: *mut c_void,
    idx: u32,
    v: u32,
    off: u32,
) {
    root_constants(this, false, idx, &[v], off);
}

unsafe extern "win64" fn cl_set_graphics_root_constant(
    this: *mut c_void,
    idx: u32,
    v: u32,
    off: u32,
) {
    root_constants(this, true, idx, &[v], off);
}

unsafe fn slice_u32<'a>(p: *const u32, n: u32) -> &'a [u32] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

unsafe extern "win64" fn cl_set_compute_root_constants(
    this: *mut c_void,
    idx: u32,
    n: u32,
    src: *const u32,
    off: u32,
) {
    root_constants(this, false, idx, unsafe { slice_u32(src, n) }, off);
}

unsafe extern "win64" fn cl_set_graphics_root_constants(
    this: *mut c_void,
    idx: u32,
    n: u32,
    src: *const u32,
    off: u32,
) {
    root_constants(this, true, idx, unsafe { slice_u32(src, n) }, off);
}

unsafe extern "win64" fn cl_set_compute_root_view(this: *mut c_void, idx: u32, va: u64) {
    root_address(this, false, idx, va);
}

unsafe extern "win64" fn cl_set_graphics_root_view(this: *mut c_void, idx: u32, va: u64) {
    root_address(this, true, idx, va);
}

unsafe extern "win64" fn cl_ia_set_index_buffer(this: *mut c_void, view: *const IndexBufferView) {
    let cmd = if view.is_null() {
        ThinCommand::SetIndexBuffer {
            va: 0,
            size: 0,
            index32: false,
        }
    } else {
        let v = unsafe { *view };
        ThinCommand::SetIndexBuffer {
            va: v.location,
            size: v.size,
            index32: v.format == 42,
        }
    };
    record(this, cmd);
}

unsafe extern "win64" fn cl_ia_set_vertex_buffers(
    this: *mut c_void,
    start: u32,
    n: u32,
    views: *const VertexBufferView,
) {
    let views = if views.is_null() {
        vec![(0, 0, 0); n as usize]
    } else {
        unsafe { std::slice::from_raw_parts(views, n as usize) }
            .iter()
            .map(|v| (v.location, v.size, v.stride))
            .collect()
    };
    record(
        this,
        ThinCommand::SetVertexBuffers {
            start_slot: start,
            views,
        },
    );
}

unsafe extern "win64" fn cl_so_set_targets(
    this: *mut c_void,
    start: u32,
    n: u32,
    views: *const c_void,
) {
    if n == 0 || views.is_null() {
        record(
            this,
            ThinCommand::SetStreamOutputTargets {
                start_slot: start,
                views: Vec::new(),
            },
        );
        return;
    }
    // D3D12_SO_BUFFER_SLOT_COUNT: slots past it do not exist.
    if start.checked_add(n).is_none_or(|end| end > 4) {
        log_once("SOSetTargets: slot range exceeds the 4 stream-output slots");
        return;
    }
    // D3D12_STREAM_OUTPUT_BUFFER_VIEW: BufferLocation (u64), SizeInBytes (u64), BufferFilledSizeLocation (u64)
    let raw = unsafe { std::slice::from_raw_parts(views as *const [u64; 3], n as usize) };
    let out = raw.iter().map(|v| (v[0], v[1], v[2])).collect();
    record(
        this,
        ThinCommand::SetStreamOutputTargets {
            start_slot: start,
            views: out,
        },
    );
}

/// The 8 dwords a CPU descriptor handle points at.
fn read_descriptor(handle: u64) -> Option<[u32; 8]> {
    (handle != 0).then(|| unsafe { std::ptr::read_unaligned(handle as *const [u32; 8]) })
}

unsafe extern "win64" fn cl_om_set_render_targets(
    this: *mut c_void,
    n: u32,
    rtvs: *const u64,
    single_range: i32,
    dsv: *const u64,
) {
    let colors = (0..n.min(8) as usize)
        .map(|i| {
            if rtvs.is_null() {
                return None;
            }
            let h = if single_range != 0 {
                (unsafe { *rtvs }) + 32 * i as u64
            } else {
                unsafe { *rtvs.add(i) }
            };
            read_descriptor(h).filter(|words| *words != [0; 8])
        })
        .collect();
    let depth = if dsv.is_null() {
        None
    } else {
        read_descriptor(unsafe { *dsv }).filter(|words| *words != [0; 8])
    };
    record(this, ThinCommand::BindTargets { colors, depth });
}

unsafe extern "win64" fn cl_clear_dsv(
    this: *mut c_void,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    _n: u32,
    _rects: *const Rect,
) {
    if flags & 3 == 0 {
        return;
    }
    let Some(words) = read_descriptor(handle) else {
        return;
    };
    record(
        this,
        ThinCommand::ClearImage {
            words,
            aspects: ClearAspects {
                color: false,
                depth: flags & 1 != 0,
                stencil: flags & 2 != 0,
            },
            color: [0; 4],
            depth: depth.to_bits(),
            stencil: u32::from(stencil),
        },
    );
}

unsafe extern "win64" fn cl_clear_rtv(
    this: *mut c_void,
    handle: u64,
    color: *const f32,
    _n: u32,
    _rects: *const Rect,
) {
    let Some(words) = read_descriptor(handle) else {
        return;
    };
    let c = if color.is_null() {
        [0.0; 4]
    } else {
        unsafe { std::ptr::read_unaligned(color as *const [f32; 4]) }
    };
    record(
        this,
        ThinCommand::ClearImage {
            words,
            aspects: ClearAspects {
                color: true,
                ..Default::default()
            },
            color: target_clear_color(&words, c),
            depth: 0,
            stencil: 0,
        },
    );
}

/// Strata marks buffer views it writes into heaps: `'SB'` in dword 5's top
/// half, the byte length in dwords 6–7.
const BUFFER_VIEW_MAGIC: u32 = 0x5342_0000;

fn clear_uav(this: *mut c_void, cpu_handle: u64, values: [u32; 4]) {
    let Some(w) = read_descriptor(cpu_handle) else {
        return;
    };
    if w[5] & 0xffff_0000 == BUFFER_VIEW_MAGIC {
        let va = u64::from(w[0]) | (u64::from(w[1] & 0xffff) << 32);
        let len = u64::from(w[6]) | (u64::from(w[7]) << 32);
        record(
            this,
            ThinCommand::FillMemory {
                va,
                len,
                pattern: [values[0]; 4],
                dwords: 1,
            },
        );
    } else {
        record(
            this,
            ThinCommand::ClearImage {
                words: w,
                aspects: ClearAspects {
                    color: true,
                    ..Default::default()
                },
                color: values,
                depth: 0,
                stencil: 0,
            },
        );
    }
}

unsafe extern "win64" fn cl_clear_uav_uint(
    this: *mut c_void,
    _gpu: u64,
    cpu: u64,
    _res: *mut c_void,
    values: *const u32,
    _n: u32,
    _rects: *const Rect,
) {
    let v = if values.is_null() {
        [0; 4]
    } else {
        unsafe { std::ptr::read_unaligned(values as *const [u32; 4]) }
    };
    let v = match read_descriptor(cpu) {
        Some(w) if w[5] & 0xffff_0000 != BUFFER_VIEW_MAGIC => {
            uint_clear_color((w[1] >> 20 & 0x1ff) as u16, v)
        }
        _ => v,
    };
    clear_uav(this, cpu, v);
}

/// What `ClearUnorderedAccessViewUint` with `v` leaves in the host's image
/// of a texture of GFX10 format `code`, as the bits of a clear colour. D3D12
/// writes the low bits of each value unconverted. The host holds integers in
/// a float image as their own bits (`strata_gpu::texture::texel_format`), so
/// they clear as those: as numbers, a mask cleared to 1 read 0x3f800000, and
/// one cleared to "none" (all bits) 0x4f800000.
fn uint_clear_color(code: u16, v: [u32; 4]) -> [u32; 4] {
    use strata_shader::format::NumFormat;
    let Some(info) = strata_shader::format::gfx10_format(code) else {
        return v;
    };
    let bits = u32::from(info.bits);
    if bits >= 32 {
        return v;
    }
    let max = (1u32 << bits) - 1;
    let signed = |x: u32| ((x << (32 - bits)) as i32) >> (32 - bits);
    v.map(|x| match info.num {
        NumFormat::Unorm => ((x & max) as f32 / max as f32).to_bits(),
        NumFormat::Snorm => (signed(x) as f32 / (max >> 1) as f32).max(-1.0).to_bits(),
        NumFormat::Float => crate::avx2_emu::f16_to_f32(x as u16).to_bits(),
        NumFormat::Sint | NumFormat::Sscaled => signed(x) as u32,
        _ => x & max,
    })
}

/// The bits a clear of a render target to `c` leaves in the host's image: a
/// target of integers holds them as their own bits ([`uint_clear_color`]).
fn target_clear_color(words: &[u32; 8], c: [f32; 4]) -> [u32; 4] {
    use strata_shader::format::NumFormat;
    let code = (words[1] >> 20 & 0x1ff) as u16;
    match strata_shader::format::gfx10_format(code).map(|i| i.num) {
        Some(NumFormat::Uint) => uint_clear_color(code, c.map(|x| x as u32)),
        Some(NumFormat::Sint) => uint_clear_color(code, c.map(|x| x as i32 as u32)),
        _ => c.map(f32::to_bits),
    }
}

#[cfg(test)]
#[test]
fn an_integer_clear_leaves_the_integers_bits() {
    let target = |code: u32, x| target_clear_color(&[0, code << 20, 0, 0, 0, 0, 0, 0], [x; 4])[0];
    assert_eq!(target(20, 3.0), 3);
    assert_eq!(target(22, 3.0), 3.0f32.to_bits());
    assert_eq!(target(1, 1.0), 1.0f32.to_bits());
    let clear = |code, x| uint_clear_color(code, [x; 4])[0];
    // R32_UINT, R8_UINT, R32_FLOAT, R8_UNORM.
    assert_eq!(clear(20, 1), 1);
    assert_eq!(clear(20, u32::MAX), u32::MAX);
    assert_eq!(clear(5, 0x1ff), 0xff);
    assert_eq!(clear(22, 0x3f80_0000), 1.0f32.to_bits());
    assert_eq!(clear(1, 255), 1.0f32.to_bits());
}

unsafe extern "win64" fn cl_clear_uav_float(
    this: *mut c_void,
    _gpu: u64,
    cpu: u64,
    _res: *mut c_void,
    values: *const f32,
    _n: u32,
    _rects: *const Rect,
) {
    let v = if values.is_null() {
        [0.0; 4]
    } else {
        unsafe { std::ptr::read_unaligned(values as *const [f32; 4]) }
    };
    clear_uav(this, cpu, v.map(f32::to_bits));
}

unsafe extern "win64" fn cl_discard_resource(
    _this: *mut c_void,
    _res: *mut c_void,
    _region: *const c_void,
) {
}

unsafe extern "win64" fn cl_begin_query(this: *mut c_void, heap: *mut c_void, t: u32, i: u32) {
    let Some(h) = (unsafe { inner::<QueryHeapInner>(heap) }) else {
        return;
    };
    if t == 2 {
        log_once("BeginQuery: timestamp queries have no begin operation");
        return;
    }
    let Some((va, _)) = query_range_address(h, t, i, 1) else {
        log_once("BeginQuery: query type does not match its heap or index out of range");
        return;
    };
    if (4..=7).contains(&t) {
        log_once("BeginQuery: stream-output statistics are not collected (no transform feedback)");
    }
    record(this, ThinCommand::BeginQuery { va, query_type: t });
}

unsafe extern "win64" fn cl_end_query(this: *mut c_void, heap: *mut c_void, t: u32, i: u32) {
    let Some(h) = (unsafe { inner::<QueryHeapInner>(heap) }) else {
        return;
    };
    let Some((va, _)) = query_range_address(h, t, i, 1) else {
        log_once("EndQuery: query type does not match its heap or index out of range");
        return;
    };
    record(this, ThinCommand::EndQuery { va, query_type: t });
}

unsafe extern "win64" fn cl_resolve_query_data(
    this: *mut c_void,
    heap: *mut c_void,
    t: u32,
    start: u32,
    n: u32,
    dst: *mut c_void,
    dst_offset: u64,
) {
    let (Some(h), Some(d)) = (unsafe { inner::<QueryHeapInner>(heap) }, unsafe {
        resource(dst)
    }) else {
        return;
    };
    let Some((src, len)) = query_range_address(h, t, start, n) else {
        log_once("ResolveQueryData: query type does not match its heap or range out of bounds");
        return;
    };
    // D3D12 requires 8-byte aligned destination offsets.
    if dst_offset % 8 != 0
        || dst_offset
            .checked_add(len)
            .is_none_or(|end| end > d.mem.size)
    {
        log_once("ResolveQueryData: destination misaligned or out of bounds");
        return;
    }
    let Some(dst) = d.mem.gpu_va.checked_add(dst_offset) else {
        return;
    };
    record(this, ThinCommand::CopyMemory { dst, src, len });
}

unsafe extern "win64" fn cl_set_predication(
    this: *mut c_void,
    buf: *mut c_void,
    offset: u64,
    op: u32,
) {
    let va = unsafe { resource(buf) }.map_or(0, |r| r.mem.gpu_va + offset);
    record(
        this,
        ThinCommand::SetPredication {
            va,
            skip_if_zero: op == 0,
        },
    );
}

unsafe extern "win64" fn cl_marker(
    _this: *mut c_void,
    _meta: u32,
    _data: *const c_void,
    _size: u32,
) {
}

unsafe extern "win64" fn cl_end_event(_this: *mut c_void) {}

unsafe extern "win64" fn cl_execute_indirect(
    this: *mut c_void,
    sig: *mut c_void,
    max_count: u32,
    args: *mut c_void,
    args_offset: u64,
    count: *mut c_void,
    count_offset: u64,
) {
    let (Some(s), Some(a)) = (unsafe { inner::<CommandSignatureInner>(sig) }, unsafe {
        resource(args)
    }) else {
        return;
    };
    let graphics = s.layout.args.iter().any(|x| {
        matches!(
            x,
            IndirectArg::Draw | IndirectArg::DrawIndexed | IndirectArg::DispatchMesh
        )
    });
    flush_root(this, graphics);
    let limits = crate::indirect_guard::IndirectGuardLimits::default();
    let clamped_max_count = max_count.min(limits.max_command_count);
    // Arguments can be produced by earlier GPU work. Read and validate them
    // during replay, after that work has completed, without modifying the buffer.
    let count_va = unsafe { resource(count) }.map_or(0, |c| c.mem.gpu_va + count_offset);
    record(
        this,
        ThinCommand::ExecuteIndirect {
            layout: Arc::clone(&s.layout),
            max_count: clamped_max_count,
            args_va: a.mem.gpu_va + args_offset,
            count_va,
        },
    );
}

unsafe extern "win64" fn cl_atomic_copy_buffer_uint(
    this: *mut c_void,
    dst: *mut c_void,
    dst_offset: u64,
    src: *mut c_void,
    src_offset: u64,
    _n_deps: u32,
    _deps: *const *mut c_void,
    _ranges: *const c_void,
) {
    atomic_copy(this, dst, dst_offset, src, src_offset, 4);
}

unsafe extern "win64" fn cl_atomic_copy_buffer_uint64(
    this: *mut c_void,
    dst: *mut c_void,
    dst_offset: u64,
    src: *mut c_void,
    src_offset: u64,
    _n_deps: u32,
    _deps: *const *mut c_void,
    _ranges: *const c_void,
) {
    atomic_copy(this, dst, dst_offset, src, src_offset, 8);
}

/// One `UINT` (4 bytes) or `UINT64` (8): the next dword is not the call's.
fn atomic_copy(
    this: *mut c_void,
    dst: *mut c_void,
    dst_offset: u64,
    src: *mut c_void,
    src_offset: u64,
    len: u64,
) {
    // Execution is serial: a plain copy is atomic with respect to the GPU.
    let (Some(d), Some(s)) = (unsafe { resource(dst) }, unsafe { resource(src) }) else {
        return;
    };
    record(
        this,
        ThinCommand::CopyMemory {
            dst: d.mem.gpu_va + dst_offset,
            src: s.mem.gpu_va + src_offset,
            len,
        },
    );
}

unsafe extern "win64" fn cl_om_set_depth_bounds(this: *mut c_void, min: f32, max: f32) {
    record(
        this,
        ThinCommand::SetDepthBounds {
            min: min.to_bits(),
            max: max.to_bits(),
        },
    );
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TiledResourceCoordinate {
    x: u32,
    y: u32,
    z: u32,
    subresource: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TileRegionSize {
    num_tiles: u32,
    use_box: i32,
    width: u32,
    height: u16,
    depth: u16,
}

/// Bytes in one D3D12 tile.
const TILE_BYTES: u64 = 65_536;

/// D3D12's standard 64 KiB tile shape in elements (texels, or blocks for
/// BCn) for an element size, as documented for `D3D12_TILE_SHAPE`.
/// `None` for element sizes without a standard shape.
fn standard_tile_shape(bpe: u32, is_3d: bool) -> Option<[u32; 3]> {
    Some(match (bpe, is_3d) {
        (1, false) => [256, 256, 1],
        (2, false) => [256, 128, 1],
        (4, false) => [128, 128, 1],
        (8, false) => [128, 64, 1],
        (16, false) => [64, 64, 1],
        (1, true) => [64, 32, 32],
        (2, true) => [32, 32, 32],
        (4, true) => [32, 32, 16],
        (8, true) => [32, 16, 16],
        (16, true) => [16, 16, 16],
        _ => return None,
    })
}

/// The tile coordinates a `CopyTiles` region covers, in copy order, inside a
/// subresource of `grid` tiles. A box region (`use_box`) must hold exactly
/// `num_tiles` tiles; a linear region runs `num_tiles` tiles in x, then y,
/// then z order from `start`. Regions leaving the subresource are rejected.
fn copy_tile_coords(
    start: [u32; 3],
    use_box: bool,
    extent: [u32; 3],
    num_tiles: u32,
    grid: [u32; 3],
) -> Result<Vec<[u32; 3]>, &'static str> {
    if grid.contains(&0) {
        return Err("CopyTiles: empty tile grid");
    }
    if start[0] >= grid[0] || start[1] >= grid[1] || start[2] >= grid[2] {
        return Err("CopyTiles: start coordinate outside the subresource");
    }
    let total = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2]);
    if use_box {
        let n = u64::from(extent[0]) * u64::from(extent[1]) * u64::from(extent[2]);
        if n == 0 || n != u64::from(num_tiles) {
            return Err("CopyTiles: box region size does not match NumTiles");
        }
        if (0..3).any(|i| u64::from(start[i]) + u64::from(extent[i]) > u64::from(grid[i])) {
            return Err("CopyTiles: box region exceeds the subresource");
        }
        let mut out = Vec::with_capacity(n as usize);
        for z in 0..extent[2] {
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    out.push([start[0] + x, start[1] + y, start[2] + z]);
                }
            }
        }
        Ok(out)
    } else {
        let first = (u64::from(start[2]) * u64::from(grid[1]) + u64::from(start[1]))
            * u64::from(grid[0])
            + u64::from(start[0]);
        if first + u64::from(num_tiles) > total {
            // Spanning into following subresources is not modelled.
            return Err("CopyTiles: linear region runs past the subresource");
        }
        let (gx, gy) = (u64::from(grid[0]), u64::from(grid[1]));
        Ok((first..first + u64::from(num_tiles))
            .map(|i| {
                [
                    (i % gx) as u32,
                    ((i / gx) % gy) as u32,
                    (i / (gx * gy)) as u32,
                ]
            })
            .collect())
    }
}

/// `CopyTiles`: Strata stores textures linearly, so each 64 KiB tile becomes
/// a texture copy between the tile's texel box and a row-major tile in the
/// buffer (the documented linear-buffer side of the copy). Edge tiles are
/// clipped to the subresource; the buffer still advances a whole tile.
unsafe extern "win64" fn cl_copy_tiles(
    this: *mut c_void,
    tiled_resource: *mut c_void,
    tile_region_start_coordinate: *const c_void,
    tile_region_size: *const u32,
    buffer: *mut c_void,
    buffer_start_offset: u64,
    flags: u32,
) {
    let (Some(tr), Some(buf)) = (unsafe { resource(tiled_resource) }, unsafe {
        resource(buffer)
    }) else {
        return;
    };
    if tile_region_start_coordinate.is_null() || tile_region_size.is_null() {
        log_once("CopyTiles: null region start or size");
        return;
    }
    // D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE = 2,
    // ..._SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER = 4.
    if flags & 6 == 0 || flags & 6 == 6 {
        log_once("CopyTiles: exactly one copy direction flag must be set");
        return;
    }
    if buf.desc.dimension != DIMENSION_BUFFER {
        log_once("CopyTiles: linear source/destination must be a buffer resource");
        return;
    }
    let to_tiled = flags & 2 != 0;
    let start = unsafe { *(tile_region_start_coordinate as *const TiledResourceCoordinate) };
    let r = unsafe { *(tile_region_size as *const TileRegionSize) };
    if r.num_tiles == 0 {
        return;
    }
    if tr.desc.dimension == DIMENSION_BUFFER || tr.desc.sample_count > 1 {
        log_once("CopyTiles: buffer or multisampled tiled resources are not supported");
        return;
    }
    let tl = TextureLayout::of(&tr.desc);
    let layers = if tl.is_3d { 1 } else { tl.depth_or_layers };
    if u64::from(start.subresource) >= u64::from(tl.mips) * u64::from(layers) {
        log_once("CopyTiles: subresource index out of range");
        return;
    }
    let Some(shape) = standard_tile_shape(tl.bytes, tl.is_3d) else {
        log_once("CopyTiles: element size has no standard tile shape");
        return;
    };
    let (mip, _) = tl.subresource(start.subresource);
    let (mw, mh) = tl.extent(mip);
    let ext = [
        mw.div_ceil(tl.block),
        mh.div_ceil(tl.block),
        if tl.is_3d { tl.slices(mip) } else { 1 },
    ];
    let grid = [0, 1, 2].map(|i| ext[i].div_ceil(shape[i]));
    let box_extent = [r.width, u32::from(r.height), u32::from(r.depth)];
    let coords = match copy_tile_coords(
        [start.x, start.y, start.z],
        r.use_box != 0,
        box_extent,
        r.num_tiles,
        grid,
    ) {
        Ok(c) => c,
        Err(what) => {
            log_once(what);
            return;
        }
    };
    let bytes = u64::from(r.num_tiles) * TILE_BYTES;
    if buffer_start_offset
        .checked_add(bytes)
        .is_none_or(|end| end > buf.mem.size)
    {
        log_once("CopyTiles: buffer range exceeds the buffer");
        return;
    }
    let texture = texture_surface(&tr.desc, tr.mem.gpu_va, start.subresource);
    let row = u64::from(shape[0]) * u64::from(tl.bytes);
    for (i, c) in coords.into_iter().enumerate() {
        let origin = [0, 1, 2].map(|k| c[k] * shape[k]);
        let extent = [0, 1, 2].map(|k| shape[k].min(ext[k] - origin[k]));
        let tile = Surface {
            va: buf.mem.gpu_va + buffer_start_offset + i as u64 * TILE_BYTES,
            row_pitch: row,
            slice_pitch: row * u64::from(shape[1]),
            bpe: tl.bytes,
            tiling: None,
        };
        let copy = if to_tiled {
            TextureCopy {
                dst: texture,
                dst_origin: origin,
                src: tile,
                src_origin: [0; 3],
                extent,
            }
        } else {
            TextureCopy {
                dst: tile,
                dst_origin: [0; 3],
                src: texture,
                src_origin: origin,
                extent,
            }
        };
        record(this, ThinCommand::CopyTexture(Box::new(copy)));
    }
}

/// Checks a resolve against the D3D12 contract Strata can execute: both
/// subresources exist, both resources are textures, DECOMPRESS keeps the
/// sample count, MIN/MAX/AVERAGE write a single-sampled destination, and the
/// sampler-feedback transcodes (modes 4 and 5) are reported unsupported.
fn resolve_contract(
    dst: &ResourceDesc,
    dst_sub: u32,
    src: &ResourceDesc,
    src_sub: u32,
    mode: u32,
) -> Result<(), &'static str> {
    if dst.dimension == DIMENSION_BUFFER || src.dimension == DIMENSION_BUFFER {
        return Err("ResolveSubresource: buffer resources cannot be resolved");
    }
    let in_range = |desc: &ResourceDesc, sub: u32| {
        let t = TextureLayout::of(desc);
        let layers = if t.is_3d { 1 } else { t.depth_or_layers };
        u64::from(sub) < u64::from(t.mips) * u64::from(layers)
    };
    if !in_range(dst, dst_sub) || !in_range(src, src_sub) {
        return Err("ResolveSubresource: subresource index out of range");
    }
    let (dst_bpe, _) = dxgi_bytes(dst.format);
    let (src_bpe, _) = dxgi_bytes(src.format);
    if dst_bpe != 0 && src_bpe != 0 && dst_bpe != src_bpe {
        return Err("ResolveSubresource: incompatible source/destination element size");
    }
    let (ds, ss) = (dst.sample_count.max(1), src.sample_count.max(1));
    match mode {
        RESOLVE_MODE_DECOMPRESS if ds != ss => {
            Err("ResolveSubresource: DECOMPRESS needs matching sample counts")
        }
        RESOLVE_MODE_DECOMPRESS => Ok(()),
        1..=3 if ds != 1 => Err("ResolveSubresource: destination must be single-sampled"),
        1..=3 => Ok(()),
        4 | 5 => Err("ResolveSubresource: sampler-feedback transcoding is not supported"),
        _ => Err("ResolveSubresource: unknown resolve mode"),
    }
}

unsafe extern "win64" fn cl_resolve_subresource_region(
    this: *mut c_void,
    dst: *mut c_void,
    dst_sub: u32,
    dst_x: u32,
    dst_y: u32,
    src: *mut c_void,
    src_sub: u32,
    src_rect: *const Rect,
    format: u32,
    mode: u32,
) {
    let (Some(d), Some(s)) = (unsafe { resource(dst) }, unsafe { resource(src) }) else {
        return;
    };
    if let Err(what) = resolve_contract(&d.desc, dst_sub, &s.desc, src_sub, mode) {
        log_once(what);
        return;
    }
    let dt = TextureLayout::of(&d.desc);
    let st = TextureLayout::of(&s.desc);
    let (dm, _) = dt.subresource(dst_sub);
    let (sm, _) = st.subresource(src_sub);
    let (dw, dh) = dt.extent(dm);
    let (sw, sh) = st.extent(sm);
    let [sx, sy, rw, rh] = if src_rect.is_null() {
        [0, 0, sw, sh]
    } else {
        let r = unsafe { *src_rect };
        if r.left < 0 || r.top < 0 || r.right <= r.left || r.bottom <= r.top {
            log_once("ResolveSubresourceRegion: invalid or empty source rect");
            return;
        }
        [
            r.left as u32,
            r.top as u32,
            (r.right - r.left) as u32,
            (r.bottom - r.top) as u32,
        ]
    };
    if sx.checked_add(rw).is_none_or(|e| e > sw)
        || sy.checked_add(rh).is_none_or(|e| e > sh)
        || dst_x.checked_add(rw).is_none_or(|e| e > dw)
        || dst_y.checked_add(rh).is_none_or(|e| e > dh)
    {
        log_once("ResolveSubresourceRegion: rect exceeds source or destination bounds");
        return;
    }
    record(
        this,
        ThinCommand::ResolveSubresourceRegion {
            dst: Surface {
                va: d.mem.gpu_va + d.subresource_offset(dst_sub),
                row_pitch: dt.row_pitch(dm),
                slice_pitch: dt.slice_bytes(dm),
                bpe: dt.bytes,
                tiling: None,
            },
            dst_origin: [dst_x, dst_y],
            src: Surface {
                va: s.mem.gpu_va + s.subresource_offset(src_sub),
                row_pitch: st.row_pitch(sm),
                slice_pitch: st.slice_bytes(sm),
                bpe: st.bytes,
                tiling: None,
            },
            src_rect: [sx, sy, rw, rh],
            sample_count: s.desc.sample_count.max(1),
            format,
            resolve_mode: mode,
        },
    );
}

unsafe extern "win64" fn cl_end_render_pass(this: *mut c_void) {
    let resolves = {
        let Some(cl) = (unsafe { inner::<CommandListInner>(this) }) else {
            return;
        };
        let mut s = cl.state.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut s.render_pass_resolves)
    };
    for cmd in resolves {
        record(this, cmd);
    }
}

unsafe extern "win64" fn cl_write_buffer_immediate(
    this: *mut c_void,
    n: u32,
    params: *const [u32; 4],
    _modes: *const u32,
) {
    if params.is_null() {
        return;
    }
    // D3D12_WRITEBUFFERIMMEDIATE_PARAMETER: Dest (u64), Value (u32), padding.
    for p in unsafe { std::slice::from_raw_parts(params, n as usize) } {
        let va = u64::from(p[0]) | (u64::from(p[1]) << 32);
        record(
            this,
            ThinCommand::FillMemory {
                va,
                len: 4,
                pattern: [p[2]; 4],
                dwords: 1,
            },
        );
    }
}

/// `BeginRenderPass`: binds the targets and runs the `CLEAR` beginning
/// accesses. Layouts: `D3D12_RENDER_PASS_RENDER_TARGET_DESC` is 88 bytes
/// (handle, beginning access type at 8, clear format at 12, colour at 16);
/// `D3D12_RENDER_PASS_DEPTH_STENCIL_DESC` is 168 bytes (handle, depth
/// beginning access at 8 with its depth at 16, stencil access at 32 with its
/// stencil at 44).
unsafe extern "win64" fn cl_begin_render_pass(
    this: *mut c_void,
    n: u32,
    rts: *const u8,
    ds: *const u8,
    _flags: u32,
) {
    let rd32 = |p: *const u8, o: usize| unsafe { (p.add(o) as *const u32).read_unaligned() };
    let rd64 = |p: *const u8, o: usize| unsafe { (p.add(o) as *const u64).read_unaligned() };
    let mut colors = Vec::new();
    for i in 0..n.min(8) as usize {
        if rts.is_null() {
            colors.push(None);
            continue;
        }
        let d = unsafe { rts.add(88 * i) };
        let handle = rd64(d, 0);
        let Some(words) = read_descriptor(handle).filter(|words| *words != [0; 8]) else {
            colors.push(None);
            continue;
        };
        if rd32(d, 8) == 2 {
            let c = [rd32(d, 16), rd32(d, 20), rd32(d, 24), rd32(d, 28)];
            let c = target_clear_color(&words, c.map(f32::from_bits));
            record(
                this,
                ThinCommand::ClearImage {
                    words,
                    aspects: ClearAspects {
                        color: true,
                        ..Default::default()
                    },
                    color: c,
                    depth: 0,
                    stencil: 0,
                },
            );
        }
        colors.push(Some(words));
    }
    let depth = if ds.is_null() {
        None
    } else {
        let words = read_descriptor(rd64(ds, 0));
        if let Some(w) = words {
            let (cd, cs) = (rd32(ds, 8) == 2, rd32(ds, 32) == 2);
            if cd || cs {
                record(
                    this,
                    ThinCommand::ClearImage {
                        words: w,
                        aspects: ClearAspects {
                            color: false,
                            depth: cd,
                            stencil: cs,
                        },
                        color: [0; 4],
                        depth: rd32(ds, 16),
                        stencil: rd32(ds, 44) & 0xff,
                    },
                );
            }
        }
        words
    };
    record(this, ThinCommand::BindTargets { colors, depth });
}

/// The geometries of a bottom-level build, from title memory.
unsafe fn build_inputs(inputs: &BuildRaytracingInputs) -> (Vec<AccelGeometry>, (u64, u32)) {
    if inputs.as_type == 0 {
        // TOP_LEVEL: `descs` is the instance array's GPU address.
        return (Vec::new(), (inputs.descs, inputs.num_descs));
    }
    let mut geoms = Vec::new();
    for i in 0..inputs.num_descs as usize {
        let d: RaytracingGeometryDesc = unsafe {
            if inputs.descs_layout == 1 {
                // ARRAY_OF_POINTERS
                let pp = *(inputs.descs as *const *const RaytracingGeometryDesc).add(i);
                *pp
            } else {
                *(inputs.descs as *const RaytracingGeometryDesc).add(i)
            }
        };
        let q = |k: usize| u64::from(d.u[k]) | (u64::from(d.u[k + 1]) << 32);
        let opaque = d.flags & 1 != 0;
        geoms.push(if d.geometry_type == 0 {
            AccelGeometry::Triangles {
                transform: q(0),
                index_format: d.u[2],
                vertex_format: d.u[3],
                index_count: d.u[4],
                vertex_count: d.u[5],
                index_va: q(6),
                vertex_va: q(8),
                vertex_stride: q(10),
                opaque,
            }
        } else {
            AccelGeometry::Aabbs {
                count: q(0),
                va: q(2),
                stride: q(4),
                opaque,
            }
        });
    }
    (geoms, (0, 0))
}

unsafe extern "win64" fn cl_build_raytracing_as(
    this: *mut c_void,
    desc: *const BuildRaytracingDesc,
    n_post: u32,
    post: *const [u64; 2],
) {
    if desc.is_null() {
        return;
    }
    let d = unsafe { *desc };
    let (geometries, instances) = unsafe { build_inputs(&d.inputs) };
    let prims: u64 = if d.inputs.as_type == 0 {
        u64::from(d.inputs.num_descs)
    } else {
        geometries
            .iter()
            .map(|g| match g {
                AccelGeometry::Triangles {
                    index_count,
                    vertex_count,
                    index_format,
                    ..
                } => u64::from(
                    if *index_format == 0 {
                        *vertex_count
                    } else {
                        *index_count
                    } / 3,
                ),
                AccelGeometry::Aabbs { count, .. } => *count,
            })
            .sum()
    };
    let leaf = if d.inputs.as_type == 0 {
        crate::d3d12_rt::INSTANCE_BYTES
    } else {
        crate::d3d12_rt::TRIANGLE_BYTES
    };
    record(
        this,
        ThinCommand::BuildAccel(Box::new(AccelBuild {
            dest: d.dest,
            dest_size: crate::d3d12_rt::max_size(prims, leaf),
            top_level: d.inputs.as_type == 0,
            geometries,
            instances,
            source: d.source,
            flags: crate::d3d12_rt::sanitize_build_flags(d.inputs.flags),
        })),
    );
    if n_post > 0 && !post.is_null() {
        let srcs = [d.dest];
        unsafe { cl_emit_postbuild(this, post as *const u8, 1, srcs.as_ptr()) };
    }
}

/// `EmitRaytracingAccelerationStructurePostbuildInfo`: every info type is
/// answered from the structure's used size (header bytes 8..16).
unsafe extern "win64" fn cl_emit_postbuild(
    this: *mut c_void,
    desc: *const u8,
    n: u32,
    srcs: *const u64,
) {
    if desc.is_null() || srcs.is_null() {
        return;
    }
    let dest = unsafe { (desc as *const u64).read_unaligned() };
    let info = unsafe { (desc.add(8) as *const u32).read_unaligned() };
    for i in 0..n as u64 {
        let src = unsafe { *srcs.add(i as usize) };
        let stride = if info == 2 { 16 } else { 8 };
        record(
            this,
            ThinCommand::CopyMemory {
                dst: dest + i * stride,
                src: src + 8,
                len: 8,
            },
        );
        if info == 2 {
            record(
                this,
                ThinCommand::WriteU64 {
                    va: dest + i * stride + 8,
                    value: 0,
                },
            );
        }
    }
}

unsafe extern "win64" fn cl_copy_raytracing_as(this: *mut c_void, dst: u64, src: u64, _mode: u32) {
    record(this, ThinCommand::CopyAccel { dst, src });
}

unsafe extern "win64" fn cl_set_pipeline_state1(this: *mut c_void, so: *mut c_void) {
    if let Some(s) = unsafe { inner::<StateObjectInner>(so) } {
        record(this, ThinCommand::BindPipeline(s.key));
    }
}

unsafe extern "win64" fn cl_dispatch_rays(this: *mut c_void, desc: *const c_void) {
    if desc.is_null() {
        return;
    }
    // D3D12_DISPATCH_RAYS_DESC (104 bytes = 26 u32s):
    //   0..4:   RayGenerationShaderRecord { StartAddress: u64, SizeInBytes: u64 }
    //   4..10:  MissShaderTable { StartAddress: u64, SizeInBytes: u64, StrideInBytes: u64 }
    //   10..16: HitGroupTable { StartAddress: u64, SizeInBytes: u64, StrideInBytes: u64 }
    //   16..22: CallableShaderTable { StartAddress: u64, SizeInBytes: u64, StrideInBytes: u64 }
    //   22..25: Width, Height, Depth (u32 each)
    let d = unsafe { std::slice::from_raw_parts(desc as *const u32, 26) };
    let q = |k: usize| u64::from(d[k]) | (u64::from(d[k + 1]) << 32);
    flush_root(this, false);
    record(
        this,
        ThinCommand::DispatchRays {
            raygen: (q(0), q(2)),
            miss: (q(4), q(6), q(8)),
            hit: (q(10), q(12), q(14)),
            callable: (q(16), q(18), q(20)),
            width: d[22],
            height: d[23],
            depth: d[24],
        },
    );
}

unsafe extern "win64" fn cl_rs_set_shading_rate(
    this: *mut c_void,
    rate: u32,
    combiners: *const u32,
) {
    // D3D12_SHADING_RATE: X shift in bits [3:2], Y shift in bits [1:0].
    let width = 1u32 << ((rate >> 2) & 0x3);
    let height = 1u32 << (rate & 0x3);
    let comb = if combiners.is_null() {
        [0, 0]
    } else {
        unsafe { [*combiners, *combiners.add(1)] }
    };
    record(
        this,
        ThinCommand::SetShadingRate {
            width,
            height,
            combiners: comb,
        },
    );
}

unsafe extern "win64" fn cl_rs_set_shading_rate_image(this: *mut c_void, image: *mut c_void) {
    let va = unsafe { resource(image) }.map_or(0, |r| r.mem.gpu_va);
    record(this, ThinCommand::SetShadingRateImage { va });
}

unsafe extern "win64" fn cl_dispatch_mesh(this: *mut c_void, x: u32, y: u32, z: u32) {
    flush_root(this, true);
    record(this, ThinCommand::DispatchMesh { x, y, z });
}

/// A command-list method Strata does not implement (sample positions,
/// view-instance masks, meta commands, protected sessions, ...). These
/// return nothing, so the drop cannot be reported to the caller; it is
/// logged instead of passing silently.
unsafe extern "win64" fn cl_unimplemented(_this: *mut c_void) {
    log_once("ID3D12GraphicsCommandList: an unimplemented method was called and dropped");
}

/// The PC command list table (also the source of the console ones).
const CMDLIST_TABLE: [VTableSlot; CMDLIST_VTABLE_LEN] = {
    let mut vt = base_slots::<CMDLIST_VTABLE_LEN>();
    let mut i = 8;
    while i < CMDLIST_VTABLE_LEN {
        vt[i] = slot!(cl_unimplemented);
        i += 1;
    }
    vt[CMDLIST_SLOT_GET_TYPE] = slot!(cl_get_type);
    vt[CMDLIST_SLOT_ALLOCATE_UPLOAD_MEMORY] = slot!(cl_allocate_upload_memory);
    vt[CMDLIST_SLOT_CLOSE] = slot!(cl_close);
    vt[CMDLIST_SLOT_RESET] = slot!(cl_reset);
    vt[CMDLIST_SLOT_CLEAR_STATE] = slot!(cl_clear_state);
    vt[CMDLIST_SLOT_DRAW_INSTANCED] = slot!(cl_draw_instanced);
    vt[CMDLIST_SLOT_DRAW_INDEXED_INSTANCED] = slot!(cl_draw_indexed_instanced);
    vt[CMDLIST_SLOT_DISPATCH] = slot!(cl_dispatch);
    vt[CMDLIST_SLOT_COPY_BUFFER_REGION] = slot!(cl_copy_buffer_region);
    vt[CMDLIST_SLOT_COPY_TEXTURE_REGION] = slot!(cl_copy_texture_region);
    vt[CMDLIST_SLOT_COPY_RESOURCE] = slot!(cl_copy_resource);
    vt[CMDLIST_SLOT_COPY_TILES] = slot!(cl_copy_tiles);
    vt[CMDLIST_SLOT_RESOLVE_SUBRESOURCE] = slot!(cl_resolve_subresource);
    vt[CMDLIST_SLOT_IA_SET_PRIMITIVE_TOPOLOGY] = slot!(cl_ia_set_topology);
    vt[CMDLIST_SLOT_RS_SET_VIEWPORTS] = slot!(cl_rs_set_viewports);
    vt[CMDLIST_SLOT_RS_SET_SCISSOR_RECTS] = slot!(cl_rs_set_scissor_rects);
    vt[CMDLIST_SLOT_OM_SET_BLEND_FACTOR] = slot!(cl_om_set_blend_factor);
    vt[CMDLIST_SLOT_OM_SET_STENCIL_REF] = slot!(cl_om_set_stencil_ref);
    vt[CMDLIST_SLOT_SET_PIPELINE_STATE] = slot!(cl_set_pso);
    vt[CMDLIST_SLOT_RESOURCE_BARRIER] = slot!(cl_resource_barrier);
    vt[CMDLIST_SLOT_EXECUTE_BUNDLE] = slot!(cl_execute_bundle);
    vt[CMDLIST_SLOT_SET_DESCRIPTOR_HEAPS] = slot!(cl_set_descriptor_heaps);
    vt[CMDLIST_SLOT_SET_COMPUTE_ROOT_SIGNATURE] = slot!(cl_set_compute_root_signature);
    vt[CMDLIST_SLOT_SET_GRAPHICS_ROOT_SIGNATURE] = slot!(cl_set_graphics_root_signature);
    vt[CMDLIST_SLOT_SET_COMPUTE_ROOT_DESCRIPTOR_TABLE] = slot!(cl_set_compute_root_table);
    vt[CMDLIST_SLOT_SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE] = slot!(cl_set_graphics_root_table);
    vt[CMDLIST_SLOT_SET_COMPUTE_ROOT_32BIT_CONSTANT] = slot!(cl_set_compute_root_constant);
    vt[CMDLIST_SLOT_SET_GRAPHICS_ROOT_32BIT_CONSTANT] = slot!(cl_set_graphics_root_constant);
    vt[CMDLIST_SLOT_SET_COMPUTE_ROOT_32BIT_CONSTANTS] = slot!(cl_set_compute_root_constants);
    vt[CMDLIST_SLOT_SET_GRAPHICS_ROOT_32BIT_CONSTANTS] = slot!(cl_set_graphics_root_constants);
    vt[CMDLIST_SLOT_SET_COMPUTE_ROOT_CBV] = slot!(cl_set_compute_root_view);
    vt[CMDLIST_SLOT_SET_GRAPHICS_ROOT_CBV] = slot!(cl_set_graphics_root_view);
    vt[CMDLIST_SLOT_SET_COMPUTE_ROOT_SRV] = slot!(cl_set_compute_root_view);
    vt[CMDLIST_SLOT_SET_GRAPHICS_ROOT_SRV] = slot!(cl_set_graphics_root_view);
    vt[CMDLIST_SLOT_SET_COMPUTE_ROOT_UAV] = slot!(cl_set_compute_root_view);
    vt[CMDLIST_SLOT_SET_GRAPHICS_ROOT_UAV] = slot!(cl_set_graphics_root_view);
    vt[CMDLIST_SLOT_IA_SET_INDEX_BUFFER] = slot!(cl_ia_set_index_buffer);
    vt[CMDLIST_SLOT_IA_SET_VERTEX_BUFFERS] = slot!(cl_ia_set_vertex_buffers);
    vt[CMDLIST_SLOT_SO_SET_TARGETS] = slot!(cl_so_set_targets);
    vt[CMDLIST_SLOT_OM_SET_RENDER_TARGETS] = slot!(cl_om_set_render_targets);
    vt[CMDLIST_SLOT_CLEAR_DEPTH_STENCIL_VIEW] = slot!(cl_clear_dsv);
    vt[CMDLIST_SLOT_CLEAR_RENDER_TARGET_VIEW] = slot!(cl_clear_rtv);
    vt[CMDLIST_SLOT_CLEAR_UAV_UINT] = slot!(cl_clear_uav_uint);
    vt[CMDLIST_SLOT_CLEAR_UAV_FLOAT] = slot!(cl_clear_uav_float);
    vt[CMDLIST_SLOT_DISCARD_RESOURCE] = slot!(cl_discard_resource);
    vt[CMDLIST_SLOT_BEGIN_QUERY] = slot!(cl_begin_query);
    vt[CMDLIST_SLOT_END_QUERY] = slot!(cl_end_query);
    vt[CMDLIST_SLOT_RESOLVE_QUERY_DATA] = slot!(cl_resolve_query_data);
    vt[CMDLIST_SLOT_SET_PREDICATION] = slot!(cl_set_predication);
    vt[CMDLIST_SLOT_SET_MARKER] = slot!(cl_marker);
    vt[CMDLIST_SLOT_BEGIN_EVENT] = slot!(cl_marker);
    vt[CMDLIST_SLOT_END_EVENT] = slot!(cl_end_event);
    vt[CMDLIST_SLOT_EXECUTE_INDIRECT] = slot!(cl_execute_indirect);
    vt[CMDLIST_SLOT_ATOMIC_COPY_BUFFER_UINT] = slot!(cl_atomic_copy_buffer_uint);
    vt[CMDLIST_SLOT_ATOMIC_COPY_BUFFER_UINT64] = slot!(cl_atomic_copy_buffer_uint64);
    vt[CMDLIST_SLOT_OM_SET_DEPTH_BOUNDS] = slot!(cl_om_set_depth_bounds);
    vt[CMDLIST_SLOT_RESOLVE_SUBRESOURCE_REGION] = slot!(cl_resolve_subresource_region);
    vt[CMDLIST_SLOT_WRITE_BUFFER_IMMEDIATE] = slot!(cl_write_buffer_immediate);
    vt[CMDLIST_SLOT_BEGIN_RENDER_PASS] = slot!(cl_begin_render_pass);
    vt[CMDLIST_SLOT_END_RENDER_PASS] = slot!(cl_end_render_pass);
    vt[CMDLIST_SLOT_BUILD_RAYTRACING_AS] = slot!(cl_build_raytracing_as);
    vt[CMDLIST_SLOT_EMIT_RAYTRACING_AS_POSTBUILD_INFO] = slot!(cl_emit_postbuild);
    vt[CMDLIST_SLOT_COPY_RAYTRACING_AS] = slot!(cl_copy_raytracing_as);
    vt[CMDLIST_SLOT_SET_PIPELINE_STATE1] = slot!(cl_set_pipeline_state1);
    vt[CMDLIST_SLOT_DISPATCH_RAYS] = slot!(cl_dispatch_rays);
    vt[CMDLIST_SLOT_RS_SET_SHADING_RATE] = slot!(cl_rs_set_shading_rate);
    vt[CMDLIST_SLOT_RS_SET_SHADING_RATE_IMAGE] = slot!(cl_rs_set_shading_rate_image);
    vt[CMDLIST_SLOT_DISPATCH_MESH] = slot!(cl_dispatch_mesh);
    vt
};
static CMDLIST_VTABLE: [VTableSlot; CMDLIST_VTABLE_LEN] = CMDLIST_TABLE;

impl Com<CommandListInner> {
    pub fn new_boxed(list_type: u32, device: *mut c_void) -> *mut Self {
        let l = Com::boxed(
            console::list_vtable(device, list_type),
            device,
            CommandListInner {
                list_type,
                closed: AtomicBool::new(false),
                thin: Mutex::new(ThinCommandList::new()),
                state: Mutex::new(ListState::default()),
                inline_buf: crate::console_list::InlineBuffer::default(),
                inline_draining: AtomicBool::new(false),
                upload: Mutex::new(UploadArena::default()),
            },
        );
        // Console titles read the list type at `+0x10`, and keep `+0x18..+0x38`
        // zeroed so inlined D3D12.X fast paths (`cur < end`) route through the
        // COM vtable instead of emitting undecoded console-private PM4 packets.
        unsafe {
            (*l).base
                .packet_head
                .store(u64::from(list_type), Ordering::Release);
        }
        l
    }

    #[cfg(test)]
    pub unsafe fn attach_inline_for_test(this: *mut Self) {
        unsafe { (*this).base.inline.attach(&(*this).inner.inline_buf) };
    }
}

// ============================================================================
// ID3D12CommandQueue (19 slots)
// ============================================================================

pub struct QueueInner {
    pub desc: D3D12CommandQueueDesc,
    /// The engine that executes this queue's lists (`None`: no GPU).
    pub engine: Option<EnginePtr>,
    pub executed_batches: AtomicU64,
    pub executed_lists: AtomicU64,
    pub suspended: AtomicBool,
    /// Keeps a CPU-visible Signal after earlier list work on this logical queue.
    submission: Mutex<()>,
    /// What waits behind the wait this queue stands at.
    held: standing::Line,
}

/// An owned engine queue (released with the D3D12 queue).
pub struct EnginePtr(pub *mut D3D12CommandQueueX);

// SAFETY: the engine is internally synchronised.
unsafe impl Send for EnginePtr {}
unsafe impl Sync for EnginePtr {}

impl Drop for EnginePtr {
    fn drop(&mut self) {
        unsafe { release(self.0.cast()) };
    }
}

pub type StandardCommandQueue = Com<QueueInner>;

unsafe extern "win64" fn q_execute_command_lists(
    this: *mut c_void,
    n: u32,
    lists: *const *mut c_void,
) {
    let q = unsafe { &Com::<QueueInner>::from(this).inner };
    q.executed_batches.fetch_add(1, Ordering::Relaxed);
    q.executed_lists.fetch_add(u64::from(n), Ordering::Relaxed);
    if lists.is_null() || n == 0 {
        return;
    }
    let Some(e) = &q.engine else {
        return;
    };
    // Title memory the GPU missed since the last submission gets its GPU
    // copy now (`crate::pin_demand`; only the legacy queue entry drained it,
    // so chunks the CPU touched first never reached the GPU: run G110).
    crate::pin_demand::drain();
    {
        let _submission = q.submission.lock().unwrap_or_else(|e| e.into_inner());
        if unsafe { (*e.0).gpu_runner.as_ref() }.is_some_and(|runner| runner.is_device_lost()) {
            return;
        }
        let slice = unsafe { std::slice::from_raw_parts(lists, n as usize) };
        if !standing::take(this, q, slice) {
            let _running = standing::Running::enter();
            unsafe { run_lists(e, slice) };
        }
    }
    // Another queue may wait for what this work writes.
    standing::go_on();
}

/// Replays the title's closed lists `slice`.
unsafe fn run_lists(e: &EnginePtr, slice: &[*mut c_void]) {
    if slice.len() == 1 {
        if let Some(l) = unsafe { inner::<CommandListInner>(slice[0]) } {
            let thin = l.thin.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { (*e.0).execute_prepared_thin(&thin) };
        }
        return;
    }
    // Replayed where they are, unless one is named twice (its lock is taken
    // once).
    let mut named = slice.to_vec();
    named.sort_unstable();
    if named.windows(2).all(|w| w[0] != w[1]) {
        let held: Vec<_> = slice
            .iter()
            .filter_map(|&p| unsafe { inner::<CommandListInner>(p) })
            .map(|l| l.thin.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let lists: Vec<&ThinCommandList> = held.iter().map(|l| &**l).collect();
        unsafe { (*e.0).execute_closed_lists(&lists) };
        return;
    }
    let prepare = strata_gpu::perf::start();
    let mut batch = Vec::with_capacity(slice.len());
    for &p in slice {
        if let Some(l) = unsafe { inner::<CommandListInner>(p) } {
            let thin = l.thin.lock().unwrap_or_else(|e| e.into_inner());
            let mut copy = ThinCommandList::new();
            for cmd in thin.commands() {
                copy.push(cmd.clone());
            }
            copy.hoisted_clamps = thin.hoisted_clamps.clone();
            batch.push(copy);
        }
    }
    if let Some(prepare) = prepare {
        strata_gpu::perf::preparation_ns(prepare.elapsed().as_nanos() as u64);
    }
    if !batch.is_empty() {
        unsafe { (*e.0).execute_command_lists(batch) };
    }
}

unsafe extern "win64" fn q_present_x(
    this: *mut c_void,
    plane_count: u32,
    planes: *const c_void,
    _params: *const c_void,
) -> i32 {
    static FRAME_SEQ: AtomicU64 = AtomicU64::new(0);
    let queue = unsafe { Com::<QueueInner>::from(this) };
    let device = queue.base.device;
    if device_removed(device) {
        return DXGI_ERROR_DEVICE_REMOVED;
    }
    standing::settle(&queue.inner);
    let result = unsafe { crate::thunks::present_frame(plane_count, planes) };
    if result >= 0
        && !device.is_null()
        && let Some(backend) = device_inner(device).backend.as_ref()
    {
        let frame_num = FRAME_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        backend.runner.on_frame_begin(frame_num, frame_num);
    }
    if device_removed(device) {
        DXGI_ERROR_DEVICE_REMOVED
    } else {
        result
    }
}

/// `STRATA_DEFERRED_SIGNAL=0`: `Signal` waits for the GPU on the calling
/// thread again (the old behaviour).
fn deferred_signals() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_DEFERRED_SIGNAL").is_ok_and(|v| v.trim() == "0"))
}

/// A queue `Signal` waiting for the GPU to finish the submissions before
/// `mark`. Holds a reference on the fence object until it is completed.
struct PendingSignal {
    mark: u64,
    fence: usize,
    value: u64,
    runner: Arc<ComputeRunner>,
}

/// Signals in submission order, and the completer's wake-up.
static DEFERRED_SIGNALS: (Mutex<std::collections::VecDeque<PendingSignal>>, Condvar) = (
    Mutex::new(std::collections::VecDeque::new()),
    Condvar::new(),
);

fn defer_signal(p: PendingSignal) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("strata-fence-complete".into())
            .spawn(signal_completer);
    });
    let (q, cv) = &DEFERRED_SIGNALS;
    q.lock().unwrap_or_else(|e| e.into_inner()).push_back(p);
    cv.notify_one();
}

/// Completes queued signals, oldest first, as the GPU finishes their work.
fn signal_completer() {
    let (q, cv) = &DEFERRED_SIGNALS;
    loop {
        let front = {
            let mut g = q.lock().unwrap_or_else(|e| e.into_inner());
            while g.is_empty() {
                g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            g.front().map(|p| (p.mark, Arc::clone(&p.runner)))
        };
        let Some((mark, runner)) = front else {
            continue;
        };
        // Polled, not waited: the replay thread owns the batch fences'
        // waits; this only watches them finish (a lost device ends it).
        let started = std::time::Instant::now();
        while !runner.submissions_done_before(mark) && !runner.is_device_lost() {
            let spun = started.elapsed();
            if spun < std::time::Duration::from_micros(200) {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
        }
        let Some(p) = q.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else {
            continue;
        };
        let fence = p.fence as *mut c_void;
        if let Some(f) = unsafe { inner::<FenceInner>(fence) } {
            // Never lower a value a later CPU `Signal` already set.
            if f.progress.value.load(Ordering::Acquire) < p.value {
                f.signal(p.value);
            }
        }
        unsafe { release(fence) };
    }
}

unsafe extern "win64" fn q_signal(this: *mut c_void, fence: *mut c_void, value: u64) -> i32 {
    if unsafe { inner::<FenceInner>(fence) }.is_none() {
        return E_INVALIDARG;
    }
    let queue = unsafe { Com::<QueueInner>::from(this) };
    let q = &queue.inner;
    {
        let _submission = q.submission.lock().unwrap_or_else(|e| e.into_inner());
        if device_removed(queue.base.device) {
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        if !standing::take_signal(q, fence, value) {
            unsafe { signal_now(q, fence, value) };
        }
    }
    standing::go_on();
    S_OK
}

/// Signals `fence` behind the work the queue has given the card. The queue's
/// submission lock is held.
unsafe fn signal_now(q: &QueueInner, fence: *mut c_void, value: u64) {
    let Some(f) = (unsafe { inner::<FenceInner>(fence) }) else {
        return;
    };
    if let Some(e) = &q.engine
        && let Some(runner) = unsafe { (*e.0).gpu_runner.as_ref() }
    {
        if deferred_signals() {
            // Completed when the GPU passes the work submitted so far,
            // as on the console: waiting here held the title's
            // submitting thread, which also replays the next lists (~10%
            // of the replay thread, run G90). Work still in the open
            // batch belongs before the signal: submit it (without
            // waiting) so the mark covers it. Left out, the fence
            // completed before that work ran and the title reused memory
            // it still read (run G91: a 10.6 s GPU hang and a lost
            // device at the world start).
            if runner.batch_pending() && runner.flush_batch_async().is_err() {
                let _ = runner.flush_batch();
            }
            let mark = runner.submission_mark();
            let queued = !DEFERRED_SIGNALS
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty();
            if queued || !runner.submissions_done_before(mark) {
                f.promise(value);
                unsafe { add_ref(fence) };
                defer_signal(PendingSignal {
                    mark,
                    fence: fence as usize,
                    value,
                    runner: Arc::clone(runner),
                });
                return;
            }
        } else if runner.has_in_flight() {
            let _ = runner.wait_in_flight();
        }
    }
    f.signal(value);
}

unsafe extern "win64" fn q_wait(this: *mut c_void, fence: *mut c_void, value: u64) -> i32 {
    let Some(f) = (unsafe { inner::<FenceInner>(fence) }) else {
        return E_INVALIDARG;
    };
    let queue = unsafe { Com::<QueueInner>::from(this) };
    // The synchronous path must keep later work on this logical queue behind
    // the dependency. Other logical queues and CPU fence signals can proceed.
    let _submission = queue
        .inner
        .submission
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if device_removed(queue.base.device) {
        return DXGI_ERROR_DEVICE_REMOVED;
    }
    let runs = queue
        .inner
        .engine
        .as_ref()
        .is_some_and(|e| unsafe { (*e.0).gpu_runner.is_some() });
    if runs {
        // The title's thread goes on: it may be the one whose next work
        // signals the fence, and the card needs no pause here.
        standing::take_wait(this, &queue.inner, fence, value);
        return S_OK;
    }
    let status = f.wait(value, std::time::Duration::from_secs(2), queue.base.device);
    if status == HRESULT_WAIT_TIMEOUT {
        log_once("ID3D12CommandQueue::Wait timed out (fence never signalled)");
    }
    status
}

unsafe extern "win64" fn q_get_timestamp_frequency(this: *mut c_void, out: *mut u64) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let device = unsafe { Com::<QueueInner>::from(this).base.device };
    if !device.is_null()
        && let Some(backend) = device_inner(device).backend.as_ref()
        && !backend.runner.timestamp_supported()
    {
        return E_FAIL;
    }
    unsafe { *out = 1_000_000_000 };
    S_OK
}

unsafe extern "win64" fn q_get_clock_calibration(
    this: *mut c_void,
    gpu: *mut u64,
    cpu: *mut u64,
) -> i32 {
    let q = unsafe { &Com::<QueueInner>::from(this).inner };
    if !gpu.is_null() {
        // The engine's timestamps count nanoseconds from the queue's start.
        let ns = match &q.engine {
            Some(e) => unsafe { (*e.0).timestamp_ns() },
            None => 0,
        };
        unsafe { *gpu = ns };
    }
    if !cpu.is_null() {
        #[cfg(windows)]
        unsafe {
            let mut c = 0i64;
            QueryPerformanceCounter(&mut c);
            *cpu = c as u64;
        }
    }
    S_OK
}

unsafe extern "win64" fn q_get_desc(
    this: *mut c_void,
    out: *mut D3D12CommandQueueDesc,
) -> *mut D3D12CommandQueueDesc {
    if !out.is_null() {
        unsafe { *out = Com::<QueueInner>::from(this).inner.desc };
    }
    out
}

fn straight_sparse_rgba8(desc: &ResourceDesc) -> bool {
    desc.dimension == DIMENSION_TEXTURE2D
        && desc.width == 256
        && desc.height == 256
        && desc.depth_or_array_size == 1
        && desc.mip_levels == 1
        && desc.format == 28 // DXGI_FORMAT_R8G8B8A8_UNORM
        && desc.sample_count == 1
        && desc.layout == 2 // D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
}

fn straight_sparse_tile_index(coords: [u32; 4], tile_shape: [u32; 3]) -> Option<u32> {
    let [x, y, z, subresource] = coords;
    if coords == [0; 4] {
        return Some(0);
    }
    let [w, h, _] = tile_shape;
    if z != 0 || subresource != 0 || w == 0 || h == 0 {
        return None;
    }
    let columns = 256u32.div_ceil(w);
    let rows = 256u32.div_ceil(h);
    (x < columns && y < rows).then(|| y * columns + x)
}

fn tile_range_origin(
    runner: Option<&strata_gpu::runner::ComputeRunner>,
    desc: &ResourceDesc,
    coords: [u32; 4],
) -> Option<u32> {
    if coords == [0; 4] {
        return Some(0);
    }
    if !straight_sparse_rgba8(desc) {
        return None;
    }
    let (shape, _, tail) = runner?.sparse_rgba8_tiling().ok()??;
    if tail {
        return None;
    }
    straight_sparse_tile_index(coords, shape)
}

unsafe extern "win64" fn q_update_tile_mappings(
    this: *mut c_void,
    res: *mut c_void,
    num_regions: u32,
    region_coords: *const c_void,
    region_sizes: *const c_void,
    heap: *mut c_void,
    num_ranges: u32,
    range_flags: *const u32,
    heap_offsets: *const u32,
    range_tile_counts: *const u32,
    _flags: u32,
) {
    let q = unsafe { &Com::<QueueInner>::from(this).inner };
    let (Some(e), Some(r)) = (&q.engine, unsafe { resource(res) }) else {
        return;
    };
    standing::settle(q);
    let _submission = q.submission.lock().unwrap_or_else(|e| e.into_inner());
    let engine = unsafe { &*e.0 };
    if num_regions != 1
        || (!region_sizes.is_null() && unsafe { *region_sizes.cast::<u32>().add(1) != 0 })
    {
        return;
    }
    let _replay = engine
        .replay_guard
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let coords = if region_coords.is_null() {
        [0; 4]
    } else {
        unsafe { region_coords.cast::<[u32; 4]>().read() }
    };
    let Some(first_tile) = tile_range_origin(engine.gpu_runner.as_deref(), &r.desc, coords) else {
        return;
    };
    let compat = straight_sparse_rgba8(&r.desc);
    let region_end = if region_sizes.is_null() {
        r.mem.size.div_ceil(65_536)
    } else {
        u64::from(first_tile) + u64::from(unsafe { *region_sizes.cast::<u32>() })
    };
    let h = unsafe { inner::<HeapInner>(heap) };
    let heap_va = h.map_or(0, |h| h.mem.gpu_va);
    let mut tile_cursor = first_tile;
    let mut validated = Vec::new();
    for i in 0..num_ranges as usize {
        let flags = if range_flags.is_null() {
            0
        } else {
            unsafe { *range_flags.add(i) }
        };
        let count = if range_tile_counts.is_null() {
            h.map_or(1, |h| {
                (h.desc.size / 65_536).min(u64::from(u32::MAX)) as u32
            })
        } else {
            unsafe { *range_tile_counts.add(i) }
        };
        let Some(next) = tile_cursor.checked_add(count) else {
            return;
        };
        if u64::from(next) > region_end.min(r.mem.size.div_ceil(65_536)) {
            return;
        }
        let start = tile_cursor;
        tile_cursor = next;
        if count == 0 || flags == 2 {
            continue; // Skip this region without modifying existing mappings.
        }
        if !matches!(flags, 0 | 1 | 4) {
            return;
        }
        let unbind = flags == 1 || heap.is_null();
        let heap_offset = if heap_offsets.is_null() {
            0
        } else {
            unsafe { *heap_offsets.add(i) }
        };
        let reuse_single = flags == 4;
        let heap_count = if reuse_single { 1 } else { count };
        if !unbind
            && h.is_none_or(|h| {
                heap_va == 0
                    || u64::from(heap_offset) + u64::from(heap_count) > h.desc.size / 65_536
            })
        {
            return;
        }
        validated.push((start, count, heap_offset, unbind, reuse_single));
    }
    for (start, count, heap_offset, unbind, reuse_single) in validated {
        if compat
            && let Some(runner) = &engine.gpu_runner
            && runner.sparse_aliased_images
            && !engine.sparse_mapping_succeeded(
                "UpdateTileMappings",
                runner.bind_sparse_heap_range(
                    r.mem.gpu_va,
                    start,
                    count,
                    heap_va,
                    heap_offset,
                    unbind,
                    reuse_single,
                ),
            )
        {
            return;
        }
        if let Some(uma) = &engine.uma {
            let mut uma = uma.lock().unwrap_or_else(|e| e.into_inner());
            if reuse_single && !unbind {
                if let Some(base) = r.mem.gpu_va.checked_add(u64::from(start) * 65_536) {
                    uma.sparse_pool.map_heap_range_with_reuse(
                        base,
                        count,
                        heap_va,
                        heap_offset,
                        true,
                    );
                }
            } else {
                uma.update_heap_tile_mappings(
                    r.mem.gpu_va,
                    start,
                    count,
                    heap_va,
                    heap_offset,
                    unbind,
                );
            }
        }
    }
}

unsafe extern "win64" fn q_copy_tile_mappings(
    this: *mut c_void,
    dst_res: *mut c_void,
    dst_coord: *const c_void,
    src_res: *mut c_void,
    src_coord: *const c_void,
    region_size: *const c_void,
    _flags: u32,
) {
    let q = unsafe { &Com::<QueueInner>::from(this).inner };
    let (Some(e), Some(dst), Some(src)) = (&q.engine, unsafe { resource(dst_res) }, unsafe {
        resource(src_res)
    }) else {
        return;
    };
    standing::settle(q);
    let _submission = q.submission.lock().unwrap_or_else(|e| e.into_inner());
    let engine = unsafe { &*e.0 };
    if !region_size.is_null() && unsafe { *region_size.cast::<u32>().add(1) != 0 } {
        return;
    }
    let _replay = engine
        .replay_guard
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let coord = |p: *const c_void| {
        if p.is_null() {
            [0; 4]
        } else {
            unsafe { p.cast::<[u32; 4]>().read() }
        }
    };
    let runner = engine.gpu_runner.as_deref();
    let (Some(dst_start), Some(src_start)) = (
        tile_range_origin(runner, &dst.desc, coord(dst_coord)),
        tile_range_origin(runner, &src.desc, coord(src_coord)),
    ) else {
        return;
    };
    let remaining = dst
        .mem
        .size
        .div_ceil(65_536)
        .saturating_sub(u64::from(dst_start))
        .min(
            src.mem
                .size
                .div_ceil(65_536)
                .saturating_sub(u64::from(src_start)),
        );
    let tiles = if region_size.is_null() {
        remaining.min(u64::from(u32::MAX)) as u32
    } else {
        unsafe { *region_size.cast::<u32>() }
    };
    if tiles == 0 || u64::from(tiles) > remaining {
        return;
    }
    if straight_sparse_rgba8(&dst.desc)
        && straight_sparse_rgba8(&src.desc)
        && let Some(runner) = runner
        && runner.sparse_aliased_images
        && !engine.sparse_mapping_succeeded(
            "CopyTileMappings",
            runner.copy_sparse_tile_range(
                dst.mem.gpu_va,
                dst_start,
                src.mem.gpu_va,
                src_start,
                tiles,
            ),
        )
    {
        return;
    }
    if let Some(uma) = &engine.uma
        && let (Some(dst), Some(src)) = (
            dst.mem.gpu_va.checked_add(u64::from(dst_start) * 65_536),
            src.mem.gpu_va.checked_add(u64::from(src_start) * 65_536),
        )
    {
        uma.lock()
            .unwrap_or_else(|e| e.into_inner())
            .copy_tile_mappings(dst, src, tiles);
    }
}
unsafe extern "win64" fn q_suspend_x(this: *mut c_void, _flags: u32) -> i32 {
    if !this.is_null() {
        let q = unsafe { &(*(this as *const Com<QueueInner>)).inner };
        q.suspended.store(true, Ordering::Release);
    }
    S_OK
}

unsafe extern "win64" fn q_resume_x(this: *mut c_void) -> i32 {
    if !this.is_null() {
        let q = unsafe { &(*(this as *const Com<QueueInner>)).inner };
        q.suspended.store(false, Ordering::Release);
    }
    S_OK
}

/// The PC queue table (also the source of the console ones).
const QUEUE_TABLE: [VTableSlot; QUEUE_VTABLE_LEN] = {
    let mut vt = base_slots::<QUEUE_VTABLE_LEN>();
    vt[QUEUE_SLOT_UPDATE_TILE_MAPPINGS] = slot!(q_update_tile_mappings);
    vt[QUEUE_SLOT_COPY_TILE_MAPPINGS] = slot!(q_copy_tile_mappings);
    vt[QUEUE_SLOT_EXECUTE_COMMAND_LISTS] = slot!(q_execute_command_lists);
    vt[QUEUE_SLOT_SET_MARKER] = slot!(stub_void);
    vt[QUEUE_SLOT_BEGIN_EVENT] = slot!(stub_void);
    vt[QUEUE_SLOT_END_EVENT] = slot!(stub_void);
    vt[QUEUE_SLOT_SIGNAL] = slot!(q_signal);
    vt[QUEUE_SLOT_WAIT] = slot!(q_wait);
    vt[QUEUE_SLOT_GET_TIMESTAMP_FREQUENCY] = slot!(q_get_timestamp_frequency);
    vt[QUEUE_SLOT_GET_CLOCK_CALIBRATION] = slot!(q_get_clock_calibration);
    vt[QUEUE_SLOT_GET_DESC] = slot!(q_get_desc);
    let mut i = QUEUE_SLOT_GET_DESC + 1;
    while i < QUEUE_VTABLE_LEN {
        vt[i] = slot!(stub_ok);
        i += 1;
    }
    vt[QUEUE_SLOT_SUSPEND_X] = slot!(q_suspend_x);
    vt[QUEUE_SLOT_RESUME_X] = slot!(q_resume_x);
    vt[QUEUE_SLOT_PRESENT_X] = slot!(q_present_x);
    vt
};
static QUEUE_VTABLE: [VTableSlot; QUEUE_VTABLE_LEN] = QUEUE_TABLE;

impl Com<QueueInner> {
    pub fn new_boxed(desc: D3D12CommandQueueDesc, device: *mut c_void) -> *mut Self {
        let engine = (!device.is_null())
            .then(|| device_inner(device).backend.clone())
            .flatten()
            .map(|b| {
                let engine = D3D12CommandQueueX::new_boxed_shared(
                    Some(Arc::clone(&b.runner)),
                    Some(Arc::clone(&b.uma)),
                    Arc::clone(&b.pipelines),
                    Arc::clone(&b.textures),
                );
                // SAFETY: just created; nothing else references it yet.
                unsafe {
                    (*engine).residency = Arc::clone(&b.residency);
                    (*engine).replay_guard = Arc::clone(&b.replay_guard);
                }
                EnginePtr(engine)
            });
        Com::boxed(
            console::queue_vtable(device),
            device,
            QueueInner {
                desc,
                engine,
                executed_batches: AtomicU64::new(0),
                executed_lists: AtomicU64::new(0),
                suspended: AtomicBool::new(false),
                submission: Mutex::new(()),
                held: Mutex::default(),
            },
        )
    }
}

// ============================================================================
// ID3D12Device (65 slots)
// ============================================================================

unsafe extern "win64" fn dev_get_node_count(_this: *mut c_void) -> u32 {
    1
}

fn device_removed(device: *mut c_void) -> bool {
    !device.is_null()
        && device_inner(device)
            .backend
            .as_ref()
            .is_some_and(|backend| backend.runner.is_device_lost())
}

unsafe extern "win64" fn dev_get_removed_reason(this: *mut c_void) -> i32 {
    if device_removed(this) {
        DXGI_ERROR_DEVICE_REMOVED
    } else {
        S_OK
    }
}

unsafe extern "win64" fn dev_create_command_queue(
    this: *mut c_void,
    desc: *const D3D12CommandQueueDesc,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let d = if desc.is_null() {
        D3D12CommandQueueDesc::default()
    } else {
        unsafe { *desc }
    };
    unsafe { hand_out(Com::<QueueInner>::new_boxed(d, this), out) }
}

unsafe extern "win64" fn dev_create_command_allocator(
    this: *mut c_void,
    list_type: u32,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe {
        hand_out(
            Com::boxed(&ALLOCATOR_VTABLE, this, AllocatorInner { list_type }),
            out,
        )
    }
}

/// The first RDNA2 program in shader bytecode (XBCH / FSSM containers, or
/// raw code).
fn program_of(bytes: &[u8]) -> Option<Vec<u32>> {
    if bytes.is_empty() {
        return None;
    }
    let name = if bytes.starts_with(b"DXBC") {
        "pso.dxbc"
    } else {
        "pso.rdna2"
    };
    let words = strata_shader::coverage::extract_programs(name, bytes)
        .into_iter()
        .next()
        .map(|p| p.words)?;
    // Some programs are fixed by their container, which the translator never sees.
    let hash = blake3::hash(bytes);
    let mut first = [0; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    strata_shader::title_fixes::note_container(u64::from_be_bytes(first), &words);
    Some(words)
}

fn next_pso_key() -> PipelineKey {
    static NEXT_PSO: AtomicU64 = AtomicU64::new(1);
    // Keys above 2^48 never collide with addresses older callers used.
    PipelineKey((1 << 48) | NEXT_PSO.fetch_add(1, Ordering::Relaxed))
}

/// Fixed-function state of a graphics PSO description.
fn pso_state(d: &GraphicsPipelineStateDesc, x: &PsoExtras) -> GraphicsPsoState {
    use ash::vk;
    let mut s = GraphicsPsoState {
        topology: match d.primitive_topology_type {
            1 => vk::PrimitiveTopology::POINT_LIST,
            2 => vk::PrimitiveTopology::LINE_LIST,
            4 => vk::PrimitiveTopology::PATCH_LIST,
            _ => vk::PrimitiveTopology::TRIANGLE_LIST,
        },
        is_rectlist: d.primitive_topology_type == 19,
        ..Default::default()
    };
    let r = &d.rasterizer;
    s.polygon_mode = if r.fill_mode == 2 {
        vk::PolygonMode::LINE
    } else {
        vk::PolygonMode::FILL
    };
    s.cull_mode = match r.cull_mode {
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => vk::CullModeFlags::NONE,
    };
    s.front_face = if r.front_counter_clockwise != 0 {
        vk::FrontFace::COUNTER_CLOCKWISE
    } else {
        vk::FrontFace::CLOCKWISE
    };
    s.depth_bias_enable = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0;
    s.depth_bias_constant = r.depth_bias as f32;
    s.depth_bias_slope = r.slope_scaled_depth_bias;
    s.depth_clamp = r.depth_clip_enable == 0;
    let ds = &d.depth_stencil;
    s.depth_test_enable = ds.depth_enable != 0;
    s.depth_write_enable = ds.depth_enable != 0 && ds.depth_write_mask != 0;
    s.depth_compare_op = vk::CompareOp::from_raw(vk_compare(ds.depth_func));
    s.stencil_test_enable = ds.stencil_enable != 0;
    let face = |f: &DepthStencilOpDesc| {
        vk::StencilOpState::default()
            .fail_op(vk::StencilOp::from_raw(vk_stencil_op(f.fail_op)))
            .depth_fail_op(vk::StencilOp::from_raw(vk_stencil_op(f.depth_fail_op)))
            .pass_op(vk::StencilOp::from_raw(vk_stencil_op(f.pass_op)))
            .compare_op(vk::CompareOp::from_raw(vk_compare(f.func)))
            .compare_mask(u32::from(ds.stencil_read_mask))
            .write_mask(u32::from(ds.stencil_write_mask))
    };
    s.stencil_front = face(&ds.front);
    s.stencil_back = face(&ds.back);
    if let Some((read, write)) = x.back_masks {
        s.stencil_back = s
            .stencil_back
            .compare_mask(u32::from(read))
            .write_mask(u32::from(write));
    }
    if let Some(bias) = x.depth_bias {
        s.depth_bias_constant = bias;
        s.depth_bias_enable = bias != 0.0 || r.slope_scaled_depth_bias != 0.0;
    }
    s.pso_depth_bounds = Some(x.depth_bounds);
    s.pso_stencil_refs = x.stencil_refs;
    s.alpha_to_coverage = d.blend.alpha_to_coverage != 0;
    s.depth_format = dxgi_format(d.dsv_format)
        .and_then(|f| f.depth)
        .map(vk::Format::from_raw);
    s.blend_attachments = (0..d.num_render_targets.min(8) as usize)
        .map(|i| {
            let b = if d.blend.independent_blend != 0 {
                &d.blend.render_target[i]
            } else {
                &d.blend.render_target[0]
            };
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(b.blend_enable != 0)
                .src_color_blend_factor(vk::BlendFactor::from_raw(vk_blend(b.src_blend)))
                .dst_color_blend_factor(vk::BlendFactor::from_raw(vk_blend(b.dest_blend)))
                .color_blend_op(vk::BlendOp::from_raw(vk_blend_op(b.blend_op)))
                .src_alpha_blend_factor(vk::BlendFactor::from_raw(vk_blend(b.src_blend_alpha)))
                .dst_alpha_blend_factor(vk::BlendFactor::from_raw(vk_blend(b.dest_blend_alpha)))
                .alpha_blend_op(vk::BlendOp::from_raw(vk_blend_op(b.blend_op_alpha)))
                .color_write_mask(vk::ColorComponentFlags::from_raw(u32::from(
                    b.write_mask & 0xf,
                )))
        })
        .collect();
    s
}

fn root_of(rs: *mut c_void) -> Option<Arc<RootLayout>> {
    unsafe { inner::<RootSignatureInner>(rs) }.map(|r| Arc::clone(&r.layout))
}

fn translate_dxil_graphics_pso(
    vertex: &[u8],
    pixel: &[u8],
    state: GraphicsPsoState,
) -> Result<crate::d3d12x::PipelineEntry, strata_shader::dxil::DxilError> {
    let (vertex, pixel) = strata_shader::dxil::compile_dxil_graphics_pair(vertex, pixel)?;
    let spirv_hash = strata_gpu::runner::spirv_hash(&pixel);
    let vertex_hash = strata_gpu::runner::spirv_hash(&vertex);
    Ok(crate::d3d12x::PipelineEntry {
        spirv: pixel,
        spirv_hash,
        vertex: Some(vertex),
        vertex_hash,
        hull: None,
        domain: None,
        geometry: None,
        task: None,
        mesh: None,
        mesh_emu: None,
        images: Vec::new(),
        gfx: Some(state),
        half_views: Vec::new(),
        user_data_remap: Vec::new(),
        ms_user_data_remap: Vec::new(),
        ms_image_count: 0,
        geo_push_moves: Vec::new(),
        geo_buffer: None,
        extra_stages: Vec::new(),
        ps_buffer: None,
        raw_memory_access: Default::default(),
        bind_regs: Default::default(),
        only_requests: false,
        stored_buffers: None,
        read_buffers: Default::default(),
    })
}

/// Byte size of common `DXGI_FORMAT` vertex attributes (for `D3D12_APPEND_ALIGNED_ELEMENT`).
fn dxgi_format_byte_size(fmt: u32) -> u32 {
    match fmt {
        1..=4 => 16,
        5..=8 => 12,
        9..=18 => 8,
        23..=43 | 87 | 88 | 90 | 91 => 4,
        48..=59 => 2,
        60..=64 => 1,
        _ => 4,
    }
}

/// Parses `D3D12_INPUT_LAYOUT_DESC` (`D3D12_INPUT_ELEMENT_DESC`, 32 bytes each).
unsafe fn parse_vertex_inputs(il: &InputLayoutDesc) -> Vec<strata_shader::VertexInputElement> {
    if il.elements.is_null() || il.num_elements == 0 {
        return Vec::new();
    }
    let count = (il.num_elements as usize).min(MAX_INPUT_ELEMENTS as usize);
    let mut slot_offsets = [0u32; 32];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let e = unsafe { il.elements.add(32 * i) };
        let read_u32 = |off: usize| unsafe { (e.add(off) as *const u32).read_unaligned() };
        let dxgi_format = read_u32(12);
        let input_slot = read_u32(16);
        let aligned_offset = read_u32(20);
        let slot_idx = (input_slot as usize).min(slot_offsets.len() - 1);
        let byte_offset = if aligned_offset == 0xFFFF_FFFF {
            slot_offsets[slot_idx]
        } else {
            aligned_offset
        };
        slot_offsets[slot_idx] = byte_offset.saturating_add(dxgi_format_byte_size(dxgi_format));
        out.push(strata_shader::VertexInputElement {
            dxgi_format,
            input_slot,
            byte_offset,
            per_instance: read_u32(24) != 0,
            instance_step_rate: read_u32(28),
            vgpr: None,
            unused: false,
        });
    }
    out
}

/// The semantic (name, index) of each input-layout element.
///
/// # Safety
/// `il` is the title's input layout, valid for the call.
unsafe fn parse_vertex_semantics(il: &InputLayoutDesc) -> Vec<(String, u32)> {
    if il.elements.is_null() || il.num_elements == 0 {
        return Vec::new();
    }
    let count = (il.num_elements as usize).min(MAX_INPUT_ELEMENTS as usize);
    (0..count)
        .map(|i| {
            // SAFETY: element `i` of the title's array (32 bytes each).
            let e = unsafe { il.elements.add(32 * i) };
            let name_ptr = unsafe { (e as *const *const std::ffi::c_char).read_unaligned() };
            let index = unsafe { (e.add(8) as *const u32).read_unaligned() };
            let name = if name_ptr.is_null() {
                String::new()
            } else {
                // SAFETY: a NUL-terminated semantic name the title passed.
                unsafe { std::ffi::CStr::from_ptr(name_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            (name, index)
        })
        .collect()
}

/// Gives each input-layout element the VGPR the vertex shader reads it from, as
/// the console links them: the element's semantic names a row of the shader's
/// input signature (`ISG1`), and the stage data names that row's VGPR. Elements
/// the shader has no row for are not fetched. Left as they are (layout order)
/// when the shader carries no such metadata.
fn link_vertex_inputs(
    vs: &[u8],
    semantics: &[(String, u32)],
    inputs: &mut [strata_shader::VertexInputElement],
) {
    use strata_shader::container::{fssm_blocks, fssm_stage_io};
    let Some(fssm) = fssm_blocks(vs).into_iter().next() else {
        return;
    };
    let rows = fssm_stage_io(&fssm).vs_inputs;
    let isg = strata_shader::dxil::signature_part(vs, *b"ISG1");
    if rows.is_empty() || isg.is_empty() || semantics.len() != inputs.len() {
        return;
    }
    let mut moved = Vec::new();
    for (i, (elem, (name, index))) in inputs.iter_mut().zip(semantics).enumerate() {
        let row = isg
            .iter()
            .find(|e| {
                e.system_value == 0
                    && e.semantic_index == *index
                    && e.semantic_name.eq_ignore_ascii_case(name)
            })
            .map(|e| e.register);
        match row.and_then(|r| rows.iter().find(|&&(row, _)| u32::from(row) == r)) {
            Some(&(_, vgpr)) => {
                if usize::from(vgpr) != 4 + 4 * i {
                    moved.push(format!("{name}{index}->v{vgpr}"));
                }
                elem.vgpr = Some(vgpr);
            }
            None => elem.unused = true,
        }
    }
    if !moved.is_empty() {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::crash::log_line(&format!(
                "vertex inputs fetched into the shader's own registers by semantic: {}",
                moved.join(", ")
            ));
        }
    }
}

/// A graphics PSO's inputs to translation, kept until it is first bound.
struct GraphicsSource {
    vs: Arc<[u8]>,
    ps: Arc<[u8]>,
    hs: Arc<[u8]>,
    ds: Arc<[u8]>,
    gs: Arc<[u8]>,
    task: Option<Arc<[u8]>>,
    mesh: Option<Arc<[u8]>>,
    state: GraphicsPsoState,
    /// Render-target formats for the background precompiler, when known.
    formats: Option<Vec<ash::vk::Format>>,
    /// Input-layout elements for VS fetch-shader synthesis (`s_swappc_b64`).
    vertex_inputs: Vec<strata_shader::VertexInputElement>,
}

/// Registers a graphics PSO; its translation runs when a submission first
/// binds it (or at once under `STRATA_EAGER_PSO`), and a PSO identical to
/// an earlier one shares that one's translation. The PSO object exists even
/// when translation fails (its draws are then skipped and logged), since
/// titles treat creation failure as fatal.
fn make_graphics_pso(
    dev: *mut c_void,
    d: &GraphicsPipelineStateDesc,
    as_bytes: Option<&[u8]>,
    ms: Option<&[u8]>,
    x: &PsoExtras,
) -> *mut Com<PipelineStateInner> {
    let digest = unsafe { graphics_pso_digest(d, as_bytes, ms, x) };
    let key = match &device_inner(dev).backend {
        Some(b) => b.pipeline_key(digest.wide(), false, |key| {
            let source = GraphicsSource {
                vs: b.keep_shader(unsafe { d.vs.bytes() }),
                ps: b.keep_shader(unsafe { d.ps.bytes() }),
                hs: b.keep_shader(unsafe { d.hs.bytes() }),
                ds: b.keep_shader(unsafe { d.ds.bytes() }),
                gs: b.keep_shader(unsafe { d.gs.bytes() }),
                task: as_bytes.map(|s| b.keep_shader(s)),
                mesh: ms.map(|s| b.keep_shader(s)),
                state: pso_state(d, x),
                formats: precompile_formats(d),
                vertex_inputs: {
                    let mut inputs = unsafe { parse_vertex_inputs(&d.input_layout) };
                    let semantics = unsafe { parse_vertex_semantics(&d.input_layout) };
                    link_vertex_inputs(unsafe { d.vs.bytes() }, &semantics, &mut inputs);
                    inputs
                },
            };
            let backend = Arc::downgrade(b);
            Box::new(move || {
                if let Some(b) = backend.upgrade() {
                    translate_graphics_pso(&b, key, source);
                }
            })
        }),
        None => next_pso_key(),
    };
    // SAFETY: the title's descriptor, valid for this call.
    let stages = unsafe {
        [
            ("vertex", d.vs.bytes()),
            ("pixel", d.ps.bytes()),
            ("hull", d.hs.bytes()),
            ("domain", d.ds.bytes()),
            ("geometry", d.gs.bytes()),
            ("amplification", as_bytes.unwrap_or(&[])),
            ("mesh", ms.unwrap_or(&[])),
        ]
    };
    let caps = DeviceCaps::of(dev);
    crate::hang_guard::pipeline_made(key.0, &stages, !caps.ray_query, caps.vendor_id);
    if d.num_render_targets == 0 {
        crate::cull_first::depth_only(key.0);
    }
    if crate::cull_first::writes_once(key.0) {
        crate::d3d12x::queue_once_work(key);
    }
    pso_boxed(
        dev,
        PipelineStateInner {
            key,
            compute: false,
            root: root_of(d.root_signature),
            identity: digest.0,
        },
    )
}

/// The Vulkan formats of a graphics PSO's render targets; `None` when one
/// has no Vulkan equivalent.
fn precompile_formats(d: &GraphicsPipelineStateDesc) -> Option<Vec<ash::vk::Format>> {
    d.rtv_formats[..d.num_render_targets.min(8) as usize]
        .iter()
        .map(|&format| {
            if format == 0 {
                return Some(ash::vk::Format::UNDEFINED);
            }
            let format = dxgi_format(format)?;
            let (vk, _, _) = strata_gpu::texture::texel_format(format.gfx10).ok()?;
            Some(strata_gpu::texture::rgba8_order(
                vk,
                format.bgra,
                format.srgb,
            ))
        })
        .collect()
}

/// Translates a graphics PSO into `b`'s pipeline table under `key`.
fn translate_graphics_pso(b: &Backend, key: PipelineKey, s: GraphicsSource) {
    let insert = |e: crate::d3d12x::PipelineEntry| {
        crate::cull_first::translated(key.0, e.spirv_hash);
        if let Some(emu) = &e.mesh_emu {
            crate::cull_first::expansion_translated(key.0, emu.compute_hash);
        }
        b.pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, e);
        crate::d3d12x::bump_pipelines_gen();
    };
    let traced_inputs = crate::d3d12x::trace_draws_enabled().then(|| s.vertex_inputs.clone());
    let ps_io = strata_shader::container::fssm_blocks(&s.ps)
        .into_iter()
        .map(|block| strata_shader::container::fssm_stage_io(&block))
        .find(|io| io.ps_cb_shader_mask.is_some())
        .unwrap_or_default();
    let ps_cb_shader_mask = ps_io.ps_cb_shader_mask.unwrap_or(0);
    let mesh_desc = s.mesh.as_deref().and_then(|ms_raw| {
        strata_shader::container::fssm_blocks(ms_raw)
            .into_iter()
            .map(|block| strata_shader::container::fssm_stage_io(&block))
            .find_map(|io| Some((io.ms_info?, io.ms_wave64)))
            .map(|(info, wave64)| strata_shader::geometry::MeshShaderDesc {
                console_wave: match wave64 {
                    Some(true) => 64,
                    Some(false) => 32,
                    None => 0,
                },
                workgroup_size: [info.threads.clamp(1, 1024), 1, 1],
                max_vertices: info.max_vertices.clamp(1, 256),
                max_primitives: info.max_primitives.clamp(1, 256),
                output_topology: match info.topology {
                    1 => strata_shader::geometry::GsOutputPrimitive::LineStrip,
                    _ => strata_shader::geometry::GsOutputPrimitive::TriangleStrip,
                },
            })
    });
    if let Some(d) = &mesh_desc {
        crate::d3d12x::note_console_wave("mesh", d.console_wave);
    }
    let flags = crate::d3d12x::TranslateFlags {
        early_fragment_tests: crate::d3d12x::early_fragment_tests_from_bytecode(&s.ps),
        ps_cb_shader_mask,
        ps_output_kinds: strata_shader::dxil::integer_targets(&s.ps),
        ps_dual_source: s.state.dual_source(),
        ps_input_vgprs: ps_io
            .ps_input_addr
            .map(strata_shader::geometry::PsInputVgprs::from_spi_ps_input_ena),
        emulate_mesh: !b.runner.mesh_shader
            || crate::virtual_geometry::enabled() && s.task.is_none(),
        mesh_desc,
        amd_rdna4_get_dimensions_split: b.runner.quirks.amd_rdna4_get_dimensions_split,
        vertex_inputs: s.vertex_inputs,
        ps_links: crate::d3d12x::ps_linkage(s.mesh.as_deref().unwrap_or(&s.vs), &s.ps),
    };
    if let Some(ms_raw) = &s.mesh {
        let ms_prog = program_of(ms_raw);
        let as_prog = s.task.as_deref().and_then(program_of);
        let ps_prog = program_of(&s.ps);
        if let Some(ms_w) = ms_prog {
            match crate::d3d12x::translate_mesh_with_flags(
                as_prog.as_deref(),
                &ms_w,
                ps_prog.as_deref(),
                b.runner.quad_control,
                Some(s.state),
                flags,
            ) {
                Ok(mut e) => {
                    let task_bytes: &[&[u8]] = match s.task.as_deref() {
                        Some(t) => &[&s.ps, ms_raw, t],
                        None => &[&s.ps, ms_raw],
                    };
                    e.user_data_remap = crate::d3d12x::build_user_data_remap(task_bytes);
                    e.ms_user_data_remap = match s.task.as_deref() {
                        Some(t) => crate::d3d12x::build_user_data_remap(&[ms_raw, t]),
                        None => crate::d3d12x::build_user_data_remap(&[ms_raw]),
                    };
                    separate_stage_words(&mut e);
                    // Where the pixel shader's layout put another parameter in
                    // an SGPR the mesh program reads, the merged table gave the
                    // mesh program the pixel shader's (before G140).
                    {
                        static CLASHES: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        let ps_remap = crate::d3d12x::build_user_data_remap(&[&s.ps]);
                        let clash: Vec<String> = e
                            .ms_user_data_remap
                            .iter()
                            .filter_map(|m| {
                                ps_remap
                                    .iter()
                                    .find(|p| p.dst_sgpr == m.dst_sgpr && p.source != m.source)
                                    .map(|p| {
                                        format!(
                                            "s{}: ps {:?} ms {:?}",
                                            m.dst_sgpr, p.source, m.source
                                        )
                                    })
                            })
                            .collect();
                        if !clash.is_empty() {
                            let n = CLASHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if n < 8 {
                                crate::crash::log_line(&format!(
                                    "mesh PSO user SGPR clash #{n} (mesh program now reads its own): {}",
                                    clash.join(", ")
                                ));
                            }
                        }
                    }
                    insert(e);
                }
                Err(e) => crate::crash::log_line(&format!("mesh PSO not translated: {e}")),
            }
        } else {
            log_once("mesh PSO has no RDNA2 program");
        }
    } else {
        let hs = program_of(&s.hs);
        let ds = program_of(&s.ds);
        let gs = program_of(&s.gs);
        match (program_of(&s.vs), program_of(&s.ps)) {
            (Some(vs), Some(ps)) => match crate::d3d12x::translate_graphics_full_with_flags(
                &vs,
                &ps,
                hs.as_deref(),
                ds.as_deref(),
                gs.as_deref(),
                b.runner.quad_control,
                Some(s.state),
                flags,
            ) {
                Ok(mut e) => {
                    e.user_data_remap = crate::d3d12x::build_user_data_remap(&[&s.ps, &s.vs]);
                    e.ms_user_data_remap = crate::d3d12x::build_user_data_remap(&[&s.vs]);
                    for x in &mut e.extra_stages {
                        x.remap = crate::d3d12x::build_user_data_remap(&[match x.kind {
                            crate::d3d12x::ExtraStageKind::Hull => &s.hs,
                            crate::d3d12x::ExtraStageKind::Domain => &s.ds,
                            crate::d3d12x::ExtraStageKind::Geometry => &s.gs,
                        }]);
                    }
                    separate_stage_words(&mut e);
                    if crate::d3d12x::trace_draws_enabled() {
                        static PSO_TRACE_COUNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        let n = PSO_TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 20 {
                            let vs_layout =
                                strata_shader::container::extract_fssm_root_layout(&s.vs);
                            let ps_layout =
                                strata_shader::container::extract_fssm_root_layout(&s.ps);
                            let imgs: Vec<String> = e
                                .images
                                .iter()
                                .map(|(u, bind)| {
                                    format!(
                                        "pc={}:bind={:?}:res={}:samp={:?}:contig={}",
                                        u.pc, bind, u.resource, u.sampler, u.contiguous
                                    )
                                })
                                .collect();
                            crate::crash::log_line(&format!(
                                "TRACE_PSO[{n}] key={:#x} vs_layout={vs_layout:?} ps_layout={ps_layout:?} remap={:?} inputs={:?} images=[{}]",
                                key.0,
                                e.user_data_remap,
                                traced_inputs.as_deref().unwrap_or(&[]),
                                imgs.join("; ")
                            ));
                        }
                    }
                    insert(e);
                }
                Err(e) => crate::crash::log_line(&format!("graphics PSO not translated: {e}")),
            },
            (Some(vs), None) => match crate::d3d12x::translate_graphics_depth_only_with_flags(
                &vs,
                hs.as_deref(),
                ds.as_deref(),
                gs.as_deref(),
                Some(s.state),
                flags,
            ) {
                Ok(mut e) => {
                    e.user_data_remap = crate::d3d12x::build_user_data_remap(&[&s.vs]);
                    e.ms_user_data_remap = e.user_data_remap.clone();
                    for x in &mut e.extra_stages {
                        x.remap = crate::d3d12x::build_user_data_remap(&[match x.kind {
                            crate::d3d12x::ExtraStageKind::Hull => &s.hs,
                            crate::d3d12x::ExtraStageKind::Domain => &s.ds,
                            crate::d3d12x::ExtraStageKind::Geometry => &s.gs,
                        }]);
                    }
                    separate_stage_words(&mut e);
                    insert(e);
                }
                Err(e) => {
                    crate::crash::log_line(&format!("depth-only graphics PSO not translated: {e}"))
                }
            },
            _ if s.vs.starts_with(b"DXBC")
                && s.ps.starts_with(b"DXBC")
                && s.hs.is_empty()
                && s.ds.is_empty()
                && s.gs.is_empty() =>
            {
                match translate_dxil_graphics_pso(&s.vs, &s.ps, s.state) {
                    Ok(entry) => insert(entry),
                    Err(e) => {
                        crate::crash::log_line(&format!("DXIL graphics PSO not translated: {e}"))
                    }
                }
            }
            _ => log_once("graphics PSO has no usable vertex/pixel programs"),
        }
    }
    record_shader_translation(b, key);
    if let Some(worker) = &b.precompiler
        && let Some(formats) = s.formats
        && let Some(pipeline) = b
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
    {
        worker.enqueue(Some(key.0), pipeline, formats, false);
    }
}

fn workgroup_size_of(bytes: &[u8]) -> [u32; 3] {
    // The title's are `DXBC` with the packed block inside.
    strata_shader::container::fssm_blocks(bytes)
        .iter()
        .find_map(|fssm| {
            strata_shader::container::parse_fssm(fssm)
                .ok()?
                .workgroup_size
        })
        .unwrap_or([64, 1, 1])
}

/// A pipeline state with its console packet at `+0x10`: what a title's
/// inlined `SetPipelineState` copies into the command stream.
fn pso_boxed(dev: *mut c_void, inner: PipelineStateInner) -> *mut Com<PipelineStateInner> {
    let p = Com::boxed(&PIPELINE_STATE_VTABLE, dev, inner);
    // SAFETY: just boxed.
    let base = unsafe { &(*p).base };
    base.packet_head.store(
        u64::from(crate::console_list::PIPE_MARKER),
        Ordering::Release,
    );
    base.inline.write_ptr.store(p.cast(), Ordering::Release);
    p
}

fn make_compute_pso(
    dev: *mut c_void,
    cs: &[u8],
    rs: *mut c_void,
) -> Result<*mut Com<PipelineStateInner>, i32> {
    let root = root_of(rs);
    let digest = compute_pso_digest(cs, root.as_deref());
    let caps = DeviceCaps::of(dev);
    // Never bound ([`crate::hang_guard::bind`]), so never made either.
    let left_out = crate::hang_guard::ray_resolve_left_out(cs, !caps.ray_query);
    let key = match &device_inner(dev).backend {
        Some(b) => {
            let key = b.pipeline_key(digest.wide(), true, |key| {
                let cs = b.keep_shader(cs);
                let root = root.clone();
                let backend = Arc::downgrade(b);
                Box::new(move || {
                    if let Some(b) = backend.upgrade() {
                        if left_out {
                            return;
                        }
                        translate_compute_pso(&b, key, &cs, root.as_deref());
                    }
                })
            });
            // A DX compute shader Strata cannot translate fails creation, so
            // it is translated now rather than at its first use.
            if program_of(cs).is_none() && cs.starts_with(b"DXBC") {
                crate::d3d12x::resolve_pipeline(key);
                if !b
                    .pipelines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key)
                {
                    return Err(E_NOTIMPL);
                }
            }
            key
        }
        None => next_pso_key(),
    };
    crate::hang_guard::pipeline_made(key.0, &[("compute", cs)], !caps.ray_query, caps.vendor_id);
    Ok(pso_boxed(
        dev,
        PipelineStateInner {
            key,
            compute: true,
            identity: digest.0,
            root,
        },
    ))
}

/// Translates a compute PSO into `b`'s pipeline table under `key`.
fn translate_compute_pso(b: &Backend, key: PipelineKey, cs: &[u8], root: Option<&RootLayout>) {
    let wg = workgroup_size_of(cs);
    match program_of(cs) {
        Some(words) => match crate::d3d12x::translate_compute(&words, wg) {
            Ok(mut e) => {
                e.user_data_remap = crate::d3d12x::build_user_data_remap(&[cs]);
                crate::hang_guard::note_spirv(key.0, e.spirv_hash);
                crate::hair_tables::made(cs, e.spirv_hash);
                b.pipelines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, e);
                crate::d3d12x::bump_pipelines_gen();
            }
            Err(e) => crate::crash::log_line(&format!("compute PSO not translated: {e}")),
        },
        None if cs.starts_with(b"DXBC") => match translate_dx_compute(cs, root) {
            Ok(entry) => {
                crate::hang_guard::note_spirv(key.0, entry.spirv_hash);
                b.pipelines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, entry);
                crate::d3d12x::bump_pipelines_gen();
            }
            Err(error) => {
                crate::crash::log_line(&format!("DX compute PSO not translated: {error}"))
            }
        },
        None => log_once("compute PSO has no supported program"),
    }
    record_shader_translation(b, key);
    if let Some(worker) = &b.precompiler
        && let Some(pipeline) = b
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
    {
        let used = crate::d3d12x::bound_in_an_earlier_run(key);
        worker.enqueue(None, pipeline, Vec::new(), used);
    }
}

fn translate_dx_compute(
    bytes: &[u8],
    root: Option<&RootLayout>,
) -> Result<crate::d3d12x::PipelineEntry, strata_shader::dxil::DxilError> {
    use strata_shader::dxil::{DxilError, RawBuffer, RootBuffer, compile_dx_compute};
    if root.is_some_and(|root| root.spilled) {
        return Err(DxilError::InvalidProgram(
            "DX compute root descriptor spill is unsupported",
        ));
    }
    let bindings: Vec<_> = root
        .into_iter()
        .flat_map(|root| &root.params)
        .filter_map(|param| {
            let RootParam::Descriptor {
                sgpr,
                kind,
                register,
                space,
                visibility: 0,
            } = *param
            else {
                return None;
            };
            let resource = match kind {
                3 => RawBuffer::Srv { register, space },
                4 => RawBuffer::Uav { register, space },
                _ => return None,
            };
            Some(RootBuffer { resource, sgpr })
        })
        .collect();
    let spirv = compile_dx_compute(bytes, &bindings)?;
    let spirv_hash = strata_gpu::runner::spirv_hash(&spirv);
    Ok(crate::d3d12x::PipelineEntry {
        spirv,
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
        bind_regs: Default::default(),
        only_requests: false,
        stored_buffers: None,
        read_buffers: Default::default(),
    })
}

unsafe extern "win64" fn dev_create_graphics_pso(
    this: *mut c_void,
    desc: *const GraphicsPipelineStateDesc,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    unsafe {
        hand_out(
            make_graphics_pso(this, &*desc, None, None, &PsoExtras::default()),
            out,
        )
    }
}

unsafe extern "win64" fn dev_create_compute_pso(
    this: *mut c_void,
    desc: *const ComputePipelineStateDesc,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let d = unsafe { &*desc };
    unsafe { create_compute_pso(this, d.cs.bytes(), d.root_signature, out) }
}

unsafe fn create_compute_pso(
    dev: *mut c_void,
    cs: &[u8],
    rs: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    match make_compute_pso(dev, cs, rs) {
        Ok(pso) => unsafe { hand_out(pso, out) },
        Err(hr) => {
            if !out.is_null() {
                unsafe { out.write(std::ptr::null_mut()) };
            }
            hr
        }
    }
}
unsafe extern "win64" fn dev_create_command_list(
    this: *mut c_void,
    _node: u32,
    list_type: u32,
    _alloc: *mut c_void,
    pso: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let l = Com::<CommandListInner>::new_boxed(list_type, this);
    if !pso.is_null() {
        unsafe { cl_set_pso(l.cast(), pso) };
    }
    unsafe { hand_out(l, out) }
}

unsafe extern "win64" fn dev_create_command_list1(
    this: *mut c_void,
    _node: u32,
    list_type: u32,
    _flags: u32,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let l = Com::<CommandListInner>::new_boxed(list_type, this);
    unsafe { (*l).inner.closed.store(true, Ordering::Release) };
    unsafe { hand_out(l, out) }
}

/// What the device's backend provides, for `CheckFeatureSupport`. A
/// headless device (no GPU) reports Strata's model without hardware limits.
#[derive(Debug, Clone, Copy)]
struct DeviceCaps {
    sparse: bool,
    conservative_raster: bool,
    feature_level_12_2: bool,
    ray_query: bool,
    fragment_shading_rate: bool,
    mesh_shader: bool,
    depth_bounds: bool,
    subgroup_size: u32,
    vendor_id: u32,
}

impl DeviceCaps {
    fn of(dev: *mut c_void) -> Self {
        let runner = (!dev.is_null())
            .then(|| device_inner(dev).backend.as_ref().map(|b| b.runner.clone()))
            .flatten();
        match runner {
            Some(r) => Self {
                sparse: r.sparse_aliased_images,
                conservative_raster: r.optional.conservative_rasterization,
                // 12_2 needs mesh shaders, DXR 1.1 (inline ray queries) and
                // variable-rate shading on top of 12_1.
                feature_level_12_2: r.mesh_shader && r.ray_query && r.fragment_shading_rate,
                ray_query: r.ray_query,
                fragment_shading_rate: r.fragment_shading_rate,
                mesh_shader: r.mesh_shader,
                depth_bounds: r.depth_bounds_supported(),
                subgroup_size: r.subgroup_size.max(4),
                vendor_id: r.vendor_id,
            },
            None => Self {
                sparse: false,
                conservative_raster: false,
                feature_level_12_2: true,
                ray_query: true,
                fragment_shading_rate: true,
                mesh_shader: true,
                depth_bounds: true,
                subgroup_size: 32,
                vendor_id: 0,
            },
        }
    }

    /// The highest D3D_FEATURE_LEVEL reported.
    fn max_feature_level(self) -> u32 {
        if self.feature_level_12_2 {
            0xc200
        } else {
            0xc000
        }
    }
}

/// Sizes of the `D3D12_FEATURE_DATA_*` structures Strata answers, by
/// `D3D12_FEATURE` value (64-bit layouts from `d3d12.h`). Shorter buffers
/// are rejected rather than partly filled.
fn feature_data_size(feature: u32) -> Option<u32> {
    Some(match feature {
        0 => 60,  // D3D12_OPTIONS
        1 => 16,  // ARCHITECTURE
        2 => 24,  // FEATURE_LEVELS
        3 => 12,  // FORMAT_SUPPORT
        4 => 16,  // MULTISAMPLE_QUALITY_LEVELS
        5 => 8,   // FORMAT_INFO
        6 => 8,   // GPU_VIRTUAL_ADDRESS_SUPPORT
        7 => 4,   // SHADER_MODEL
        8 => 24,  // D3D12_OPTIONS1
        12 => 4,  // ROOT_SIGNATURE
        16 => 20, // ARCHITECTURE1
        18 => 8,  // D3D12_OPTIONS2
        19 => 4,  // SHADER_CACHE
        20 => 12, // COMMAND_QUEUE_PRIORITY
        21 => 20, // D3D12_OPTIONS3
        22 => 4,  // EXISTING_HEAPS
        23 => 12, // D3D12_OPTIONS4
        27 => 12, // D3D12_OPTIONS5
        30 => 20, // D3D12_OPTIONS6
        32 => 8,  // D3D12_OPTIONS7
        _ => return None,
    })
}

/// DXGI integer (UINT / SINT) formats: not filterable, blendable or
/// resolvable.
fn dxgi_is_integer(f: u32) -> bool {
    matches!(
        f,
        3 | 4
            | 7
            | 8
            | 12
            | 14
            | 17
            | 18
            | 25
            | 30
            | 32
            | 36
            | 38
            | 42
            | 43
            | 50
            | 52
            | 57
            | 59
            | 62
            | 64
    )
}

/// DXGI typeless formats: storage only until a view types them.
fn dxgi_is_typeless(f: u32) -> bool {
    matches!(
        f,
        1 | 5
            | 9
            | 15
            | 19
            | 23
            | 27
            | 33
            | 39
            | 44
            | 48
            | 53
            | 60
            | 70
            | 73
            | 76
            | 79
            | 82
            | 90
            | 92
            | 94
            | 97
    )
}

/// `(Support1, Support2)` for a format Strata maps: only the uses Strata's
/// model implements (no stream output, video, display-only or logic-op
/// claims; MSAA resolve only where `ResolveSubresource` executes it).
fn format_support(dxgi: u32, caps: DeviceCaps) -> (u32, u32) {
    let Some(f) = dxgi_format(dxgi) else {
        return (0, 0);
    };
    // D3D12_FORMAT_SUPPORT1 bits.
    const BUFFER: u32 = 0x1;
    const IA_VERTEX_BUFFER: u32 = 0x2;
    const IA_INDEX_BUFFER: u32 = 0x4;
    const TEXTURES: u32 = 0x10 | 0x20 | 0x40 | 0x80;
    const SHADER_LOAD: u32 = 0x100;
    const SHADER_SAMPLE: u32 = 0x200;
    const SHADER_SAMPLE_COMPARISON: u32 = 0x400;
    const MIP: u32 = 0x1000;
    const RENDER_TARGET: u32 = 0x4000;
    const BLENDABLE: u32 = 0x8000;
    const DEPTH_STENCIL: u32 = 0x10000;
    const MULTISAMPLE_RESOLVE: u32 = 0x40000;
    const CAST_WITHIN_BIT_LAYOUT: u32 = 0x10_0000;
    const SHADER_GATHER: u32 = 0x80_0000;
    const TYPED_UAV: u32 = 0x200_0000;
    const SHADER_GATHER_COMPARISON: u32 = 0x400_0000;
    // D3D12_FORMAT_SUPPORT2 bits.
    const UAV_ATOMICS: u32 = 0x3f;
    const UAV_TYPED_LOAD_STORE: u32 = 0x40 | 0x80;
    const TILED: u32 = 0x200;

    let block = f.block > 1;
    let mut s1 = TEXTURES | MIP | CAST_WITHIN_BIT_LAYOUT;
    let mut s2 = if caps.sparse { TILED } else { 0 };
    if !block {
        s1 |= BUFFER;
    }
    if dxgi_is_typeless(dxgi) {
        return (s1, s2);
    }
    s1 |= SHADER_LOAD;
    if f.depth.is_some() {
        s1 |= DEPTH_STENCIL | SHADER_SAMPLE | SHADER_SAMPLE_COMPARISON | SHADER_GATHER_COMPARISON;
        return (s1, s2);
    }
    if !dxgi_is_integer(dxgi) {
        s1 |= SHADER_SAMPLE | SHADER_GATHER;
    }
    if block {
        return (s1, s2);
    }
    s1 |= IA_VERTEX_BUFFER | RENDER_TARGET | TYPED_UAV;
    s2 |= UAV_TYPED_LOAD_STORE;
    if !dxgi_is_integer(dxgi) {
        s1 |= BLENDABLE;
    }
    if matches!(dxgi, 42 | 57) {
        s1 |= IA_INDEX_BUFFER;
    }
    if matches!(dxgi, 42 | 43) {
        s2 |= UAV_ATOMICS;
    }
    if (1..=3).any(|mode| {
        crate::d3d12x::resolve_shader_format_mode(dxgi, mode, f.bytes, f.bytes).is_some()
    }) {
        s1 |= MULTISAMPLE_RESOLVE;
    }
    (s1, s2)
}

/// `CheckFeatureSupport`: what Strata's model and the device's backend
/// provide. Unknown features and undersized structures return
/// `E_INVALIDARG`.
unsafe extern "win64" fn dev_check_feature_support(
    this: *mut c_void,
    feature: u32,
    data: *mut u8,
    size: u32,
) -> i32 {
    if data.is_null() {
        return E_INVALIDARG;
    }
    let Some(need) = feature_data_size(feature) else {
        return E_INVALIDARG;
    };
    if size != need && !(feature == 0 && size == 64) {
        return E_INVALIDARG;
    }
    let caps = DeviceCaps::of(this);
    let w32 = |o: usize, v: u32| unsafe { (data.add(o) as *mut u32).write_unaligned(v) };
    let r32 = |o: usize| unsafe { (data.add(o) as *const u32).read_unaligned() };
    match feature {
        0 => {
            if console::is_console_device(this) && size >= 64 {
                // Console D3D12_FEATURE_DATA_D3D12_OPTIONS (64 bytes / 16 u32s): includes a
                // console-only field at index 11, shifting ResourceHeapTier to index 15
                // (offset 60).
                unsafe { std::ptr::write_bytes(data, 0, 64) };
                let options: [u32; 16] = [
                    1,                                            // DoublePrecisionFloatShaderOps
                    1,                                            // OutputMergerLogicOp
                    2,                                            // MinPrecisionSupport (16-bit)
                    if caps.sparse { 3 } else { 2 },              // TiledResourcesTier
                    3,                                            // ResourceBindingTier
                    1,                                            // PSSpecifiedStencilRefSupported
                    1,                                            // TypedUAVLoadAdditionalFormats
                    1,                                            // ROVsSupported
                    if caps.conservative_raster { 3 } else { 0 }, // ConservativeRasterizationTier
                    40, // MaxGPUVirtualAddressBitsPerResource
                    0,  // StandardSwizzle64KBSupported
                    0,  // console-only field
                    0,  // CrossNodeSharingTier
                    0,  // CrossAdapterRowMajorTextureSupported
                    1,  // VPAndRTArrayIndexFromAnyShaderFeedingRasterizer
                    2,  // ResourceHeapTier (offset 60)
                ];
                for (i, v) in options.into_iter().enumerate() {
                    w32(i * 4, v);
                }
            } else {
                // PC D3D12_FEATURE_DATA_D3D12_OPTIONS (60 bytes): zero, then what
                // Strata implements. Double precision, min precision, typed UAV
                // load formats, ROVs, stencil export, standard swizzle and
                // VP/RT array index from any stage stay 0 (unsupported).
                unsafe { std::ptr::write_bytes(data, 0, need as usize) };
                w32(12, if caps.sparse { 2 } else { 0 }); // TiledResourcesTier
                w32(16, 3); // ResourceBindingTier (bindless heaps)
                w32(32, u32::from(caps.conservative_raster)); // ConservativeRasterizationTier
                w32(36, 40); // MaxGPUVirtualAddressBitsPerResource
                w32(56, 2); // ResourceHeapTier (one UMA heap holds every kind)
            }
        }
        1 => {
            // ARCHITECTURE: NodeIndex (in), TileBasedRenderer, UMA, CacheCoherentUMA.
            if r32(0) != 0 {
                return E_INVALIDARG;
            }
            w32(4, 0);
            w32(8, 1);
            w32(12, 1);
        }
        2 => {
            // FEATURE_LEVELS: NumFeatureLevels, pFeatureLevelsRequested, MaxSupported.
            let n = r32(0) as usize;
            let req = unsafe { (data.add(8) as *const *const u32).read_unaligned() };
            if n == 0 || req.is_null() || n > 64 {
                return E_INVALIDARG;
            }
            let max = caps.max_feature_level();
            let best = (0..n)
                .map(|i| unsafe { req.add(i).read_unaligned() })
                .filter(|&l| l <= max)
                .max()
                .unwrap_or(0);
            if best == 0 {
                return DXGI_ERROR_UNSUPPORTED;
            }
            w32(16, best);
        }
        3 => {
            // FORMAT_SUPPORT: Format (in), Support1, Support2.
            let (s1, s2) = format_support(r32(0), caps);
            w32(4, s1);
            w32(8, s2);
        }
        4 => {
            // MULTISAMPLE_QUALITY_LEVELS: Format, SampleCount, Flags, NumQualityLevels.
            // Strata renders single-sampled: only one sample is offered.
            w32(12, u32::from(r32(4) == 1 && dxgi_format(r32(0)).is_some()));
        }
        5 => {
            // FORMAT_INFO: Format (in), PlaneCount (u8).
            let fmt = r32(0);
            let Some(f) = dxgi_format(fmt) else {
                return E_INVALIDARG;
            };
            let planes = match fmt {
                19..=22 | 44..=47 | 103..=106 | 110 | 118..=120 | 130 => 2,
                _ => match f.depth {
                    Some(VK_D16_UNORM_S8_UINT | VK_D24_UNORM_S8_UINT | VK_D32_SFLOAT_S8_UINT) => 2,
                    _ => 1,
                },
            };
            unsafe { *data.add(4) = planes };
        }
        6 => {
            // GPU_VIRTUAL_ADDRESS_SUPPORT.
            w32(0, 40);
            w32(4, 47);
        }
        7 => {
            // SHADER_MODEL: HighestShaderModel (in/out), up to SM 6.7.
            let asked = r32(0);
            if asked < 0x51 {
                return E_INVALIDARG;
            }
            w32(0, asked.min(0x67));
        }
        8 => {
            // D3D12_OPTIONS1: WaveOps, WaveLaneCountMin, WaveLaneCountMax,
            // TotalLaneCount (52 CUs * 64), ExpandedComputeResourceStates, Int64ShaderOps.
            w32(0, 1);
            w32(4, caps.subgroup_size);
            w32(8, caps.subgroup_size.max(64));
            w32(12, 52 * 64);
            w32(16, 1);
            w32(20, 1);
        }
        12 => {
            // ROOT_SIGNATURE: HighestVersion (in/out); 1.0 = 1, 1.1 = 2.
            let v = r32(0);
            if v == 0 {
                return E_INVALIDARG;
            }
            w32(0, v.min(2));
        }
        16 => {
            // ARCHITECTURE1: NodeIndex (in), TileBasedRenderer, UMA,
            // CacheCoherentUMA, IsolatedMMU.
            if r32(0) != 0 {
                return E_INVALIDARG;
            }
            w32(4, 0);
            w32(8, 1);
            w32(12, 1);
            w32(16, 1);
        }
        18 => {
            // D3D12_OPTIONS2: DepthBoundsTestSupported, ProgrammableSamplePositionsTier.
            w32(0, u32::from(caps.depth_bounds));
            w32(4, 2);
        }
        19 => {
            // SHADER_CACHE: SupportFlags (SINGLE_PSO | LIBRARY).
            w32(0, 0x1 | 0x2);
        }
        20 => {
            // COMMAND_QUEUE_PRIORITY: CommandListType (in), Priority (in),
            // PriorityForTypeIsSupported (out). Normal (0) and High (100).
            w32(8, u32::from(matches!(r32(4), 0 | 100)));
        }
        21 => {
            // D3D12_OPTIONS3: CopyQueueTimestampQueriesSupported,
            // CastingFullyTypedFormatSupported, WriteBufferImmediateSupportFlags,
            // ViewInstancingTier, BarycentricsSupported.
            w32(0, 1);
            w32(4, 1);
            w32(8, 0x1 | 0x4 | 0x8);
            w32(12, 1);
            w32(16, 1);
        }
        22 => {
            // EXISTING_HEAPS: Supported (0 on console).
            w32(0, 0);
        }
        23 => {
            // D3D12_OPTIONS4: MSAA64KBAlignedTextureSupported,
            // SharedResourceCompatibilityTier, Native16BitShaderOpsSupported.
            w32(0, 1);
            w32(4, 0);
            w32(8, 1);
        }
        27 => {
            // D3D12_OPTIONS5: SRVOnlyTiledResourceTier3, RenderPassesTier,
            // RaytracingTier (11 = TIER_1_1 when VK_KHR_ray_query is available).
            w32(0, 1);
            w32(4, 0);
            w32(8, if caps.ray_query { 11 } else { 0 });
        }
        30 => {
            // D3D12_OPTIONS6: AdditionalShadingRatesSupported,
            // PerPrimitiveShadingRateSupportedWithViewportIndexing,
            // VariableShadingRateTier (2 when VK_KHR_fragment_shading_rate is available),
            // ShadingRateImageTileSize (8), BackgroundProcessingSupported (0).
            w32(0, 0);
            w32(4, u32::from(caps.fragment_shading_rate));
            w32(8, if caps.fragment_shading_rate { 2 } else { 0 });
            w32(12, 8);
            w32(16, 0);
        }
        32 => {
            // D3D12_OPTIONS7: MeshShaderTier (10 = TIER_1 when VK_EXT_mesh_shader is available),
            // SamplerFeedbackTier (100 = TIER_1_0).
            w32(0, if caps.mesh_shader { 10 } else { 0 });
            w32(4, 100);
        }
        _ => return E_INVALIDARG,
    }
    S_OK
}

/// Maximum shader-visible sampler descriptors per heap (`D3D12` / Vulkan spec
/// limit).
pub const MAX_SHADER_VISIBLE_SAMPLERS: u32 = 2048;

/// Returns `true` for opaque sampler-feedback DXGI formats (`189`
/// `SAMPLER_FEEDBACK_MIN_MIP_OPAQUE`, `190` `SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE`)
/// which must be rejected cleanly rather than creating malformed textures.
#[inline]
pub fn is_opaque_sampler_feedback_format(dxgi_format: u32) -> bool {
    matches!(dxgi_format, 189 | 190)
}

unsafe extern "win64" fn dev_create_descriptor_heap(
    this: *mut c_void,
    desc: *const DescriptorHeapDesc,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let mut d = unsafe { *desc };
    if d.heap_type == 1 && d.num_descriptors > MAX_SHADER_VISIBLE_SAMPLERS {
        d.num_descriptors = MAX_SHADER_VISIBLE_SAMPLERS;
    }
    let size = u64::from(d.num_descriptors.max(1)) * u64::from(descriptor_increment(d.heap_type));
    let Some(mem) = alloc_block(this, size) else {
        return E_OUTOFMEMORY;
    };
    if d.heap_type == 0 {
        strata_gpu::texture::note_heap(mem.gpu_va, d.num_descriptors);
    }
    let inner = DescriptorHeapInner {
        desc: d,
        mem,
        _owned: Some(Owned::block(this, mem)),
    };
    unsafe { hand_out(Com::boxed(&DESCRIPTOR_HEAP_VTABLE, this, inner), out) }
}

unsafe extern "win64" fn dev_get_descriptor_handle_inc(_this: *mut c_void, heap_type: u32) -> u32 {
    descriptor_increment(heap_type)
}

unsafe extern "win64" fn dev_create_root_signature(
    this: *mut c_void,
    _node: u32,
    blob: *const u8,
    len: usize,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if blob.is_null() || len == 0 {
        return E_INVALIDARG;
    }
    let bytes = unsafe { std::slice::from_raw_parts(blob, len) };
    if bytes.len() >= 24 {
        let raw_flags = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let (_stripped, force_mem_abi) =
            strata_shader::container::strip_xbox_root_sig_flags(raw_flags);
        if force_mem_abi {
            log_once("root signature sets FORCE_MEMORY_BASED_ABI (0x0200_0000)");
        }
    }
    let Some(layout) = RootLayout::parse(bytes) else {
        crate::crash::log_line("CreateRootSignature: blob is not a serialized root signature");
        return E_INVALIDARG;
    };
    if layout.spilled {
        log_once("root signature exceeds 32 user SGPRs: root arguments spill to memory");
    }
    let samplers = if layout.static_samplers.is_empty() {
        None
    } else {
        let b = alloc_block(this, 16 * layout.static_samplers.len() as u64);
        if let Some(b) = &b {
            for (i, s) in layout.static_samplers.iter().enumerate() {
                unsafe { ((b.host + 16 * i as u64) as *mut [u32; 4]).write_unaligned(*s) };
            }
        }
        b
    };
    unsafe {
        hand_out(
            Com::boxed(
                &ROOT_SIGNATURE_VTABLE,
                this,
                RootSignatureInner {
                    layout: Arc::new(layout),
                    samplers,
                    _owned: samplers.map(|mem| Owned::block(this, mem)),
                },
            ),
            out,
        )
    }
}

/// Writes 8 descriptor dwords at a CPU handle.
fn write_descriptor(handle: u64, w: [u32; 8]) {
    if handle != 0 {
        unsafe { (handle as *mut [u32; 8]).write_unaligned(w) };
    }
}

/// A buffer view as heap dwords: the V#, and Strata's `'SB'` marker with the
/// view's byte length (for UAV clears).
fn buffer_view(base: u64, stride: u32, records: u32, format: u16, bytes: u64) -> [u32; 8] {
    let v = buffer_descriptor(base, stride, records, format);
    [
        v[0],
        v[1],
        v[2],
        v[3],
        0,
        BUFFER_VIEW_MAGIC,
        bytes as u32,
        (bytes >> 32) as u32,
    ]
}

fn device_translate_gpu_va(device: *mut c_void, va: u64) -> u64 {
    if va == 0 || device.is_null() {
        return va;
    }
    let uma = device_inner(device)
        .backend
        .as_ref()
        .map(|b| b.uma.as_ref());
    crate::d3d12x::translate_gpu_va(uma, va)
}

/// Like [`device_translate_gpu_va`], for a buffer of `len` bytes: all of its
/// memory is imported before the next submission, not only where it starts.
fn device_translate_gpu_range(device: *mut c_void, va: u64, len: u64) -> u64 {
    let gpu = device_translate_gpu_va(device, va);
    if va != 0 && !device.is_null() {
        let uma = device_inner(device)
            .backend
            .as_ref()
            .map(|b| b.uma.as_ref());
        crate::d3d12x::want_buffer(uma, va, len);
    }
    gpu
}

/// Constant buffer `V#`: 16-byte (`float4` row) stride, record count in rows,
/// and GFX10 format `77` (`32_32_32_32_FLOAT`) so dynamic `buffer_load_* idxen`
/// indexes `base + 16 * row`.
fn cbv_view(base: u64, size: u32) -> [u32; 8] {
    buffer_view(base, 16, size.div_ceil(16), 77, u64::from(size))
}

unsafe extern "win64" fn dev_create_cbv(
    this: *mut c_void,
    desc: *const ConstantBufferViewDesc,
    handle: u64,
) {
    if desc.is_null() {
        // A null view reads zeros: a console device keeps a zeroed buffer
        // for it at `+0x10`, where titles' inlined writes find it too.
        let null_cb = if console::is_console_device(this) {
            unsafe { Com::<DeviceInner>::from(this) }
                .base
                .packet_head
                .load(Ordering::Acquire)
        } else {
            0
        };
        if null_cb != 0 && handle != 0 {
            let size = console::NULL_CONSTANT_BUFFER_BYTES as u32;
            let gpu_va = device_translate_gpu_va(this, null_cb);
            write_descriptor(handle, cbv_view(gpu_va, size));
        }
        return;
    }
    let d = unsafe { *desc };
    let gpu_va = device_translate_gpu_va(this, d.location);
    write_descriptor(handle, cbv_view(gpu_va, d.size));
}

/// The image kind of an SRV/UAV/RTV dimension and its mip/slice selection.
fn view_kind(dim: u32, srv: bool) -> ImageKind {
    match (dim, srv) {
        (2, _) => ImageKind::Tex1D,
        (3, _) => ImageKind::Tex1DArray,
        (4, _) => ImageKind::Tex2D,
        (5, _) => ImageKind::Tex2DArray,
        (6, true) => ImageKind::Tex2DMsaa,
        (7, true) => ImageKind::Tex2DMsaaArray,
        (8, _) => ImageKind::Tex3D,
        (9, true) => ImageKind::Cube,
        (10, true) => ImageKind::Cube,
        _ => ImageKind::Tex2D,
    }
}

/// The default view of a whole resource (a null view desc).
fn default_kind(r: &ResourceInner) -> ImageKind {
    match r.desc.dimension {
        DIMENSION_TEXTURE1D if r.desc.depth_or_array_size > 1 => ImageKind::Tex1DArray,
        DIMENSION_TEXTURE1D => ImageKind::Tex1D,
        DIMENSION_TEXTURE3D => ImageKind::Tex3D,
        _ if r.desc.depth_or_array_size > 1 => ImageKind::Tex2DArray,
        _ => ImageKind::Tex2D,
    }
}

/// Whether shaders reach a buffer view by element: structured views and typed
/// ones, whose stride is the format's size. Typed views had a stride of 0 here,
/// so every indexed access met element 0: the light clusters and the material
/// tile lists held one entry (run G245).
fn view_is_indexed(structure_stride: u32, raw: bool) -> bool {
    structure_stride != 0 || !raw
}

/// Computes checked `(base_va, records, byte_len)` for a buffer SRV/UAV view,
/// preventing `u64` offset overflow and `u32` `num_elements * stride` wraparound.
/// Returns `None` when the view is empty, out of resource bounds, or overflows.
fn compute_buffer_view_bounds(
    gpu_va: u64,
    resource_width: u64,
    first_element: u64,
    num_elements: u32,
    stride: u32,
    structured: bool,
) -> Option<(u64, u32, u64)> {
    if stride == 0 || num_elements == 0 {
        return None;
    }
    let stride_u64 = u64::from(stride);
    let offset_bytes = first_element.checked_mul(stride_u64)?;
    if resource_width > 0 && offset_bytes >= resource_width {
        return None;
    }
    let base_va = gpu_va.checked_add(offset_bytes)?;
    let requested_bytes = u64::from(num_elements).saturating_mul(stride_u64);
    let byte_len = if resource_width > 0 {
        requested_bytes.min(resource_width - offset_bytes)
    } else {
        requested_bytes
    };
    let records = if structured {
        (byte_len / stride_u64).min(u64::from(u32::MAX)) as u32
    } else {
        byte_len.min(u64::from(u32::MAX)) as u32
    };
    if records == 0 {
        return None;
    }
    Some((base_va, records, byte_len))
}

unsafe extern "win64" fn dev_create_srv(
    this: *mut c_void,
    res: *mut c_void,
    desc: *const ShaderResourceViewDesc,
    handle: u64,
) {
    let r = unsafe { resource(res) };
    let d = (!desc.is_null()).then(|| unsafe { *desc });
    match (r, d) {
        // Null resource: a null descriptor (reads return zero).
        (None, _) => write_descriptor(handle, [0; 8]),
        (Some(r), Some(d)) if d.dimension == 1 => {
            // BUFFER: FirstElement, NumElements, StructureByteStride, Flags (bit 0 RAW).
            // A view the title made with NumElements == 0 reads zeros; leave it null without warning.
            if d.u[2] == 0 {
                write_descriptor(handle, [0; 8]);
                return;
            }
            let raw = d.u[4] & 1 != 0;
            let (stride, fmt) = if d.u[3] != 0 {
                (d.u[3], 0)
            } else if raw {
                (4, 0)
            } else {
                let f = dxgi_format(d.format);
                (f.map_or(4, |f| f.bytes), f.map_or(0, |f| f.gfx10))
            };
            let indexed = view_is_indexed(d.u[3], raw);
            let Some((base, records, byte_len)) = compute_buffer_view_bounds(
                r.mem.gpu_va,
                r.desc.width,
                d.first_element(),
                d.u[2],
                stride,
                indexed,
            ) else {
                write_descriptor(handle, [0; 8]);
                return;
            };
            let gpu_base = device_translate_gpu_range(this, base, u64::from(byte_len));
            write_descriptor(
                handle,
                buffer_view(
                    gpu_base,
                    if indexed { stride } else { 0 },
                    records,
                    fmt,
                    byte_len,
                ),
            );
        }
        (Some(r), Some(d)) if d.dimension == 11 => {
            // RAYTRACING_ACCELERATION_STRUCTURE: its address as a raw buffer.
            let va = device_translate_gpu_va(this, d.first_element());
            write_descriptor(handle, buffer_view(va, 0, u32::MAX, 0, 0));
            let _ = r;
        }
        (Some(r), d) => {
            let (kind, mip, levels, first, slices, mapping) = match d {
                None => (default_kind(r), 0, u32::MAX, 0, 0, 0x1688),
                Some(d) => {
                    let u = d.u;
                    let (mip, levels, first, slices) = match d.dimension {
                        2 | 4 | 8 | 9 => (u[0], u[1], 0, 0),
                        3 | 5 => (u[0], u[1], u[2], u[3]),
                        6 => (0, 1, 0, 0),
                        7 => (0, 1, u[0], u[1]),
                        10 => (u[0], u[1], u[2], u[3] * 6),
                        _ => (0, u32::MAX, 0, 0),
                    };
                    (
                        view_kind(d.dimension, true),
                        mip,
                        levels,
                        first,
                        slices,
                        d.component_mapping,
                    )
                }
            };
            let fmt = d.map_or(0, |d| d.format);
            let levels = if levels == u32::MAX { 0 } else { levels };
            match image_descriptor(
                &r.view(),
                fmt,
                kind,
                mip,
                if levels == 0 { u32::MAX } else { levels },
                first,
                slices,
                mapping,
            ) {
                Some(w) => {
                    let norm = strata_gpu::descriptors::RawDescriptor { words: w }
                        .normalized(8)
                        .words;
                    write_descriptor(handle, norm);
                    crate::d3d12x::queue_srv_prefetch(norm);
                }
                None => log_once("CreateShaderResourceView: unsupported format"),
            }
        }
    }
}

unsafe extern "win64" fn dev_create_uav(
    this: *mut c_void,
    res: *mut c_void,
    _counter: *mut c_void,
    desc: *const UnorderedAccessViewDesc,
    handle: u64,
) {
    let Some(r) = (unsafe { resource(res) }) else {
        write_descriptor(handle, [0; 8]);
        return;
    };
    let d = (!desc.is_null()).then(|| unsafe { *desc });
    if r.desc.dimension == DIMENSION_BUFFER || d.is_some_and(|d| d.dimension == 1) {
        // Explicit UnorderedAccessViewDesc with NumElements == 0 reads zeros and
        // drops writes; leave it null without turning it into a full-buffer view.
        if let Some(explicit) = d {
            if explicit.u[2] == 0 {
                write_descriptor(handle, [0; 8]);
                return;
            }
        }
        let d = d.unwrap_or_default();
        // BUFFER: FirstElement (u64), NumElements, StructureByteStride,
        // CounterOffsetInBytes (u64), Flags (bit 0 RAW).
        let raw = d.u[6] & 1 != 0;
        let (stride, fmt) = if d.u[3] != 0 {
            (d.u[3], 0)
        } else if raw {
            (4, 0)
        } else {
            let f = dxgi_format(d.format);
            (f.map_or(4, |f| f.bytes), f.map_or(0, |f| f.gfx10))
        };
        let indexed = view_is_indexed(d.u[3], raw);
        let n = if d.u[2] == 0 {
            (r.desc.width / u64::from(stride)) as u32
        } else {
            d.u[2]
        };
        let Some((base, records, byte_len)) = compute_buffer_view_bounds(
            r.mem.gpu_va,
            r.desc.width,
            d.first_element(),
            n,
            stride,
            indexed,
        ) else {
            write_descriptor(handle, [0; 8]);
            return;
        };
        let gpu_base = device_translate_gpu_range(this, base, u64::from(byte_len));
        write_descriptor(
            handle,
            buffer_view(
                gpu_base,
                if indexed { stride } else { 0 },
                records,
                fmt,
                byte_len,
            ),
        );
        return;
    }
    let (kind, mip, first, slices, fmt) = match d {
        None => (default_kind(r), 0, 0, 0, 0),
        Some(d) => {
            let u = d.u;
            let (mip, first, slices) = match d.dimension {
                2 | 4 => (u[0], 0, 0),
                3 | 5 => (u[0], u[1], u[2]),
                8 => (u[0], 0, 0),
                _ => (0, 0, 0),
            };
            (view_kind(d.dimension, false), mip, first, slices, d.format)
        }
    };
    match image_descriptor(&r.view(), fmt, kind, mip, 1, first, slices, 0x1688) {
        Some(w) => {
            let norm = strata_gpu::descriptors::RawDescriptor { words: w }
                .normalized(8)
                .words;
            write_descriptor(handle, norm);
        }
        None => log_once("CreateUnorderedAccessView: unsupported format"),
    }
}

unsafe extern "win64" fn dev_create_rtv(
    _this: *mut c_void,
    res: *mut c_void,
    desc: *const RenderTargetViewDesc,
    handle: u64,
) {
    let Some(r) = (unsafe { resource(res) }) else {
        write_descriptor(handle, [0; 8]);
        return;
    };
    let d = (!desc.is_null()).then(|| unsafe { *desc });
    let (mip, first, slices, fmt) = match d {
        None => (0, 0, 1, 0),
        Some(d) => {
            let u = d.u;
            match d.dimension {
                2 | 4 => (u[0], 0, 1, d.format),
                3 | 5 => (u[0], u[1], u[2].max(1), d.format),
                7 => (0, u[0], u[1].max(1), d.format),
                8 => (u[0], u[1], u[2].max(1), d.format),
                _ => (0, 0, 1, d.format),
            }
        }
    };
    // A render target is one subresource (or a slice range) at one level:
    // described as a standalone 2D surface / 2D array there.
    let kind = if slices > 1 {
        ImageKind::Tex2DArray
    } else {
        ImageKind::Tex2D
    };
    match image_descriptor(&r.view(), fmt, kind, mip, 1, first, slices, 0x1688) {
        Some(w) => write_descriptor(handle, w),
        None => log_once("CreateRenderTargetView: unsupported format"),
    }
}

unsafe extern "win64" fn dev_create_dsv(
    _this: *mut c_void,
    res: *mut c_void,
    desc: *const DepthStencilViewDesc,
    handle: u64,
) {
    let Some(r) = (unsafe { resource(res) }) else {
        write_descriptor(handle, [0; 8]);
        return;
    };
    let d = (!desc.is_null()).then(|| unsafe { *desc });
    let (mip, first, slices, fmt) = match d {
        None => (0, 0, 1, r.desc.format),
        Some(d) => {
            let u = d.u;
            let f = if d.format == 0 {
                r.desc.format
            } else {
                d.format
            };
            match d.dimension {
                1 | 3 => (u[0], 0, 1, f),
                2 | 4 => (u[0], u[1], u[2].max(1), f),
                6 => (0, u[0], u[1].max(1), f),
                _ => (0, 0, 1, f),
            }
        }
    };
    let kind = if slices > 1 {
        ImageKind::Tex2DArray
    } else {
        ImageKind::Tex2D
    };
    match image_descriptor(&r.view(), fmt, kind, mip, 1, first, slices, 0x1688) {
        Some(w) => write_descriptor(handle, w),
        None => log_once("CreateDepthStencilView: unsupported format"),
    }
}

unsafe extern "win64" fn dev_create_sampler(
    _this: *mut c_void,
    desc: *const SamplerDesc,
    handle: u64,
) {
    if desc.is_null() || handle == 0 {
        return;
    }
    let s = sampler_descriptor(unsafe { &*desc });
    unsafe { (handle as *mut [u32; 4]).write_unaligned(s) };
}

unsafe extern "win64" fn dev_copy_descriptors(
    _this: *mut c_void,
    n_dst: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    n_src: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    heap_type: u32,
) {
    let inc = u64::from(descriptor_increment(heap_type));
    let range = |starts: *const u64, sizes: *const u32, n: u32| -> Vec<u64> {
        let mut v = Vec::new();
        for i in 0..n as usize {
            let start = unsafe { *starts.add(i) };
            let len = if sizes.is_null() {
                1
            } else {
                unsafe { *sizes.add(i) }
            };
            for k in 0..u64::from(len) {
                v.push(start + k * inc);
            }
        }
        v
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let dst = range(dst_starts, dst_sizes, n_dst);
    let src = range(src_starts, src_sizes, n_src);
    for (d, s) in dst.iter().zip(&src) {
        unsafe { std::ptr::copy(*s as *const u8, *d as *mut u8, inc as usize) };
    }
}

unsafe extern "win64" fn dev_copy_descriptors_simple(
    _this: *mut c_void,
    n: u32,
    dst: u64,
    src: u64,
    heap_type: u32,
) {
    if dst == 0 || src == 0 {
        return;
    }
    let bytes = u64::from(n) * u64::from(descriptor_increment(heap_type));
    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes as usize) };
}

/// Disambiguates `(this, out)` for struct-returning D3D12.X device methods where
/// MSVC vs Clang/console ABI may pass either `(this, out, ...)` or `(out, this, ...)`.
/// If both pointers appear to be valid device objects (e.g., the caller's stack return
/// buffer contains a stale device vtable pointer), the pointer closer to the current
/// stack frame is treated as the return buffer `out`.
pub fn disambiguate_this_and_out(
    arg0: *mut c_void,
    arg1: *mut c_void,
    is_device: impl Fn(*const c_void) -> bool,
) -> (*mut c_void, *mut c_void) {
    let d0 = !arg0.is_null() && is_device(arg0);
    let d1 = !arg1.is_null() && is_device(arg1);
    match (d0, d1) {
        (true, false) => (arg0, arg1),
        (false, true) => (arg1, arg0),
        (true, true) => {
            let stack_anchor = 0usize;
            let sp = (&stack_anchor as *const usize) as usize;
            let dist0 = (arg0 as usize).abs_diff(sp);
            let dist1 = (arg1 as usize).abs_diff(sp);
            if dist0 < dist1 {
                (arg1, arg0)
            } else {
                (arg0, arg1)
            }
        }
        (false, false) => (arg0, arg1),
    }
}

/// Whether `p` starts with one of `tables`, i.e. is a Strata object of
/// that kind rather than a caller's result buffer.
fn starts_with_table(p: *const c_void, tables: &[*const VTableSlot]) -> bool {
    // SAFETY: callers pass an argument of a struct-returning method: the
    // object itself or the caller's result buffer, at least 16 bytes for
    // every method that asks.
    !p.is_null() && tables.contains(&unsafe { p.cast::<*const VTableSlot>().read_unaligned() })
}

/// `(this, out)` of a method returning a struct of more than 8 bytes. PC callers
/// pass `(this, out)`; console titles pass `(out, this)`, and a PC method reached
/// from the console then wrote its result over the object:
/// `GetCustomHeapProperties` replaced the device's table with `0x1_0000_0004`, and
/// the title's next call faulted reading `0x1_0000_00d4`. The argument that starts
/// with the object's table is `this`.
fn this_and_out<T>(
    arg0: *mut c_void,
    arg1: *mut c_void,
    tables: &[*const VTableSlot],
) -> (*mut c_void, *mut T) {
    let (this, out) = disambiguate_this_and_out(arg0, arg1, |p| starts_with_table(p, tables));
    (this, out.cast())
}

/// The tables a Strata device can have.
fn device_tables() -> [*const VTableSlot; 2] {
    [DEVICE_VTABLE.as_ptr(), CONSOLE_DEVICE_VTABLE.as_ptr()]
}

/// CPU-side queue for `Write64BitValueBottomOfPipeX` writes targeting host memory
/// outside GPU-visible UMA; flushed atomically when the command queue finishes.
#[derive(Debug, Default)]
pub struct BottomOfPipeCpuWrites {
    pending: std::sync::Mutex<Vec<(usize, u64)>>,
}

impl BottomOfPipeCpuWrites {
    pub const fn new() -> Self {
        Self {
            pending: std::sync::Mutex::new(Vec::new()),
        }
    }

    pub fn enqueue(&self, addr: usize, value: u64) {
        if addr == 0 {
            return;
        }
        if let Ok(mut q) = self.pending.lock() {
            q.push((addr, value));
        }
    }

    /// Flushes all pending 64-bit bottom-of-pipe writes to their target addresses.
    ///
    /// # Safety
    /// Every enqueued address must point to valid, writable 8-byte aligned memory.
    pub unsafe fn flush(&self) -> usize {
        let writes: Vec<(usize, u64)> = match self.pending.lock() {
            Ok(mut q) => std::mem::take(&mut *q),
            Err(_) => return 0,
        };
        let count = writes.len();
        for (addr, value) in writes {
            unsafe {
                std::ptr::write_volatile(addr as *mut u64, value);
            }
        }
        count
    }

    pub fn pending_len(&self) -> usize {
        self.pending.lock().map(|q| q.len()).unwrap_or(0)
    }
}

unsafe extern "win64" fn dev_get_resource_allocation_info(
    arg0: *mut c_void,
    arg1: *mut c_void,
    _mask: u32,
    n: u32,
    descs: *const ResourceDesc,
) -> *mut ResourceAllocationInfo {
    let (_this, out) = this_and_out::<ResourceAllocationInfo>(arg0, arg1, &device_tables());
    let mut size = 0u64;
    let mut max_align = 65_536u64;
    if !descs.is_null() {
        for i in 0..n as usize {
            let (s, a) = aligned_resource_size(unsafe { &*descs.add(i) });
            size = size.checked_next_multiple_of(a).unwrap_or(u64::MAX);
            size = size.saturating_add(s);
            max_align = max_align.max(a);
        }
    }
    if !out.is_null() {
        unsafe {
            *out = ResourceAllocationInfo {
                size,
                alignment: max_align,
            }
        };
    }
    out
}

unsafe extern "win64" fn dev_get_resource_allocation_info1(
    this: *mut c_void,
    out: *mut c_void,
    mask: u32,
    n: u32,
    descs: *const ResourceDesc,
    info1: *mut [u64; 3],
) -> *mut ResourceAllocationInfo {
    if !info1.is_null() && !descs.is_null() {
        let mut off = 0u64;
        for i in 0..n as usize {
            let (s, a) = aligned_resource_size(unsafe { &*descs.add(i) });
            off = off.checked_next_multiple_of(a).unwrap_or(u64::MAX);
            unsafe { *info1.add(i) = [off, a, s] };
            off = off.saturating_add(s);
        }
    }
    unsafe { dev_get_resource_allocation_info(this, out, mask, n, descs) }
}

/// `GetCustomHeapProperties(node mask, heap type)`: what a standard heap type is as a custom heap.
/// Memory is unified and coherent, so default heaps are not CPU-visible, upload and readback heaps
/// are write-back, and both are in pool L0; any other type has no answer (unknown page property and
/// pool).
unsafe extern "win64" fn dev_get_custom_heap_properties(
    arg0: *mut c_void,
    arg1: *mut c_void,
    node_mask: u32,
    heap_type: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let (_this, out) = this_and_out::<HeapProperties>(arg0, arg1, &device_tables());
    let cpu_page_property = match heap_type {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let nodes = node_mask.max(1);
    if !out.is_null() {
        // SAFETY: the caller's result buffer.
        unsafe {
            out.write_unaligned(HeapProperties {
                heap_type: CUSTOM,
                cpu_page_property,
                memory_pool_preference: if cpu_page_property == 0 { 0 } else { L0 },
                creation_node_mask: nodes,
                visible_node_mask: nodes,
            })
        };
    }
    out
}

unsafe extern "win64" fn dev_create_committed_resource(
    this: *mut c_void,
    heap_props: *const HeapProperties,
    _heap_flags: u32,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let rdesc = unsafe { *desc };
    if is_opaque_sampler_feedback_format(rdesc.format) {
        return E_INVALIDARG;
    }
    let hp = if heap_props.is_null() {
        HeapProperties::default()
    } else {
        unsafe { *heap_props }
    };
    let r = Com::<ResourceInner>::new_boxed(rdesc, hp, this);
    if r.is_null() {
        return E_OUTOFMEMORY;
    }
    unsafe { hand_out(r, out) }
}

unsafe extern "win64" fn dev_create_committed_resource1(
    this: *mut c_void,
    heap_props: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    _session: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe {
        dev_create_committed_resource(this, heap_props, heap_flags, desc, state, clear, riid, out)
    }
}

unsafe extern "win64" fn dev_create_heap(
    this: *mut c_void,
    desc: *const HeapDesc,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let d = unsafe { *desc };
    let Some(mem) = alloc_block(this, d.size) else {
        return E_OUTOFMEMORY;
    };
    let inner = HeapInner {
        desc: d,
        mem,
        _owned: Owned::block(this, mem),
    };
    unsafe { hand_out(Com::boxed(&HEAP_VTABLE, this, inner), out) }
}

unsafe extern "win64" fn dev_create_heap1(
    this: *mut c_void,
    desc: *const HeapDesc,
    _session: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { dev_create_heap(this, desc, riid, out) }
}

unsafe extern "win64" fn dev_create_placed_resource(
    this: *mut c_void,
    heap: *mut c_void,
    offset: u64,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let (Some(h), false) = (unsafe { inner::<HeapInner>(heap) }, desc.is_null()) else {
        return E_INVALIDARG;
    };
    let d = unsafe { *desc };
    let size = resource_size(&d);
    if offset
        .checked_add(size)
        .is_none_or(|end| end > h.mem.size || end > h.desc.size)
    {
        return E_INVALIDARG;
    }
    let mem = Block {
        console_va: h.mem.console_va + offset,
        host: h.mem.host + offset,
        gpu_va: h.mem.gpu_va + offset,
        size,
        owned: false,
        uma: h.mem.uma,
    };
    unsafe { add_ref(heap) };
    let r = Com::<ResourceInner>::with_memory(d, h.desc.properties, this, mem, heap);
    unsafe { hand_out(r, out) }
}

unsafe extern "win64" fn dev_create_reserved_resource(
    this: *mut c_void,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // Whole host backing is the fallback for layouts unavailable as sparse Vulkan images.
    let r = Com::<ResourceInner>::new_boxed(unsafe { *desc }, HeapProperties::default(), this);
    if r.is_null() {
        return E_OUTOFMEMORY;
    }
    unsafe { hand_out(r, out) }
}

unsafe extern "win64" fn dev_create_reserved_resource1(
    this: *mut c_void,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    _session: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { dev_create_reserved_resource(this, desc, state, clear, riid, out) }
}

unsafe extern "win64" fn dev_create_fence(
    this: *mut c_void,
    initial: u64,
    flags: u32,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let _sanitized_flags = crate::indirect_guard::sanitize_fence_flags(flags);
    unsafe { hand_out(Com::<FenceInner>::new_boxed_with_device(initial, this), out) }
}

unsafe extern "win64" fn dev_set_residency_priority(
    _this: *mut c_void,
    num_objects: u32,
    _objects: *const *mut c_void,
    priorities: *const u32,
) -> i32 {
    if !priorities.is_null() {
        for i in 0..num_objects as usize {
            let raw = unsafe { *priorities.add(i) };
            let _sanitized = crate::indirect_guard::sanitize_residency_priority(raw);
        }
    }
    S_OK
}

unsafe extern "win64" fn dev_get_copyable_footprints(
    _this: *mut c_void,
    desc: *const ResourceDesc,
    first: u32,
    n: u32,
    base: u64,
    layouts: *mut PlacedSubresourceFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    if desc.is_null() {
        return;
    }
    let mk = |p: *mut PlacedSubresourceFootprint| {
        (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts_mut(p, n as usize) })
    };
    let rows =
        (!rows.is_null()).then(|| unsafe { std::slice::from_raw_parts_mut(rows, n as usize) });
    let row_sizes = (!row_sizes.is_null())
        .then(|| unsafe { std::slice::from_raw_parts_mut(row_sizes, n as usize) });
    let t = copyable_footprints(
        unsafe { &*desc },
        first,
        n,
        base,
        mk(layouts),
        rows,
        row_sizes,
    );
    if !total.is_null() {
        unsafe { *total = t };
    }
}

unsafe extern "win64" fn dev_create_query_heap(
    this: *mut c_void,
    desc: *const QueryHeapDesc,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let d = unsafe { *desc };
    if d.count == 0 {
        return E_INVALIDARG;
    }
    let Some(stride) = query_heap_stride(d.query_type) else {
        return E_NOTIMPL;
    };
    let Some(mem) = alloc_block(this, stride * u64::from(d.count)) else {
        return E_OUTOFMEMORY;
    };
    let inner = QueryHeapInner {
        desc: d,
        mem,
        stride,
        _owned: Owned::block(this, mem),
    };
    unsafe { hand_out(Com::boxed(&QUERY_HEAP_VTABLE, this, inner), out) }
}

/// The console's indirect argument type past the PC's that dispatches: titles
/// make it with the 12-byte stride of `D3D12_DISPATCH_ARGUMENTS` and execute it
/// with a compute pipeline bound, so it runs as a plain dispatch. The title's
/// graphics init creates one; rejecting it made init fail and the title stop at
/// an `int3` (+0x19f4f58).
const CONSOLE_INDIRECT_DISPATCH: u32 = 105;

unsafe extern "win64" fn dev_create_command_signature(
    this: *mut c_void,
    desc: *const CommandSignatureDesc,
    root: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let d = unsafe { *desc };
    if d.num_argument_descs > 0 && d.argument_descs.is_null() {
        return E_INVALIDARG;
    }
    let _sanitized_node_mask =
        crate::indirect_guard::sanitize_command_signature_node_mask(d.node_mask);
    let layout = root_of(root);
    let sgpr_of = |idx: u32| -> u16 {
        layout
            .as_ref()
            .and_then(|l| l.params.get(idx as usize))
            .map_or(0, |p| u16::from(p.sgpr()))
    };
    let mut args = Vec::new();
    for i in 0..d.num_argument_descs as usize {
        let a = unsafe { *d.argument_descs.add(i) };
        args.push(match a.arg_type {
            0 => IndirectArg::Draw,
            1 => IndirectArg::DrawIndexed,
            2 => IndirectArg::Dispatch,
            3 => IndirectArg::VertexBuffer { slot: a.u[0] },
            4 => IndirectArg::IndexBuffer,
            5 => IndirectArg::Constants {
                sgpr: sgpr_of(a.u[0]) + a.u[1] as u16,
                count: a.u[2] as u16,
            },
            6..=8 => IndirectArg::RootAddress {
                sgpr: sgpr_of(a.u[0]),
            },
            9 => IndirectArg::DispatchRays,
            10 => IndirectArg::DispatchMesh,
            CONSOLE_INDIRECT_DISPATCH => IndirectArg::Dispatch,
            other => {
                crate::crash::log_line(&format!(
                    "CreateCommandSignature: argument {i} of {} has unknown type {other} (0x{other:x}), stride {}",
                    d.num_argument_descs, d.byte_stride
                ));
                return E_INVALIDARG;
            }
        });
    }
    unsafe {
        hand_out(
            Com::boxed(
                &COMMAND_SIGNATURE_VTABLE,
                this,
                CommandSignatureInner {
                    layout: Arc::new(IndirectLayout {
                        stride: d.byte_stride,
                        args,
                    }),
                },
            ),
            out,
        )
    }
}

#[repr(C)]
#[derive(Default)]
struct PackedMipInfo {
    standard_mips: u8,
    packed_mips: u8,
    packed_tiles: u32,
    first_tile: u32,
}

#[repr(C)]
struct SubresourceTiling {
    width: u32,
    height: u16,
    depth: u16,
    first_tile: u32,
}

unsafe extern "win64" fn dev_get_resource_tiling(
    this: *mut c_void,
    res: *mut c_void,
    num_tiles: *mut u32,
    packed: *mut PackedMipInfo,
    shape: *mut [u32; 3],
    num_sub: *mut u32,
    first: u32,
    tilings: *mut SubresourceTiling,
) {
    let info = (unsafe { resource(res) })
        .filter(|resource| straight_sparse_rgba8(&resource.desc))
        .and_then(|_| device_inner(this).backend.as_ref())
        .and_then(|backend| backend.runner.sparse_rgba8_tiling().ok().flatten());
    let (granularity, tiles, tail) = info.unwrap_or(([0; 3], 0, false));
    unsafe {
        if let Some(out) = num_tiles.as_mut() {
            *out = tiles;
        }
        if let Some(out) = packed.as_mut() {
            *out = PackedMipInfo {
                standard_mips: u8::from(info.is_some() && !tail),
                packed_mips: u8::from(tail),
                packed_tiles: if tail { tiles } else { 0 },
                first_tile: 0,
            };
        }
        if let Some(out) = shape.as_mut() {
            *out = if tail { [0; 3] } else { granularity };
        }
        if let Some(count) = num_sub.as_mut() {
            let write = *count != 0 && first == 0 && !tilings.is_null() && info.is_some();
            *count = u32::from(write);
            if write {
                tilings.write(if tail {
                    SubresourceTiling {
                        width: 0,
                        height: 0,
                        depth: 0,
                        first_tile: u32::MAX,
                    }
                } else {
                    SubresourceTiling {
                        width: 256u32.div_ceil(granularity[0]),
                        height: 256u32.div_ceil(granularity[1]) as u16,
                        depth: 1,
                        first_tile: 0,
                    }
                });
            }
        }
    }
}

unsafe extern "win64" fn dev_get_adapter_luid(
    _this: *mut c_void,
    out: *mut [u32; 2],
) -> *mut [u32; 2] {
    if !out.is_null() {
        unsafe { *out = [0x5354_5241, 0] }; // 'STRA'
    }
    out
}

// ============================================================================
// ID3D12PipelineLibrary (backed by strata_gpu::indirect_upload::PipelineLibrary)
// ============================================================================

struct PipelineLibraryInner {
    lib: Mutex<strata_gpu::indirect_upload::PipelineLibrary>,
}

/// `D3D12_ERROR_DRIVER_VERSION_MISMATCH`: a serialized library from another
/// Strata pipeline-library format; titles then start an empty library.
pub const D3D12_ERROR_DRIVER_VERSION_MISMATCH: i32 = 0x887E_0002u32 as i32;

/// The library's format tag, stored under a name no guest can use (guest
/// names are NUL-terminated wide strings, so cannot contain NUL).
const PLIB_VERSION_KEY: &str = "\0strata-pipeline-library";
const PLIB_FORMAT: &[u8; 4] = b"SPL1";
const PLIB_KIND_GRAPHICS: u8 = 0;
const PLIB_KIND_COMPUTE: u8 = 1;
/// Longest pipeline name accepted, in UTF-16 units.
const PLIB_MAX_NAME: usize = 4096;

fn plib_new() -> strata_gpu::indirect_upload::PipelineLibrary {
    let mut lib = strata_gpu::indirect_upload::PipelineLibrary::default();
    lib.store(PLIB_VERSION_KEY, PLIB_FORMAT.to_vec());
    lib
}

/// An entry: the format tag, the PSO kind and its descriptor identity.
fn plib_entry(kind: u8, identity: u64) -> Vec<u8> {
    let mut v = PLIB_FORMAT.to_vec();
    v.push(kind);
    v.extend_from_slice(&identity.to_le_bytes());
    v
}

fn plib_parse_entry(b: &[u8]) -> Option<(u8, u64)> {
    if b.len() != 13 || &b[..4] != PLIB_FORMAT {
        return None;
    }
    Some((b[4], u64::from_le_bytes(b[5..13].try_into().ok()?)))
}

/// A guest pipeline name: `None` when null, empty, unterminated within
/// `PLIB_MAX_NAME` units or not valid UTF-16 (names are compared exactly,
/// so a lossy conversion could alias two names).
unsafe fn plib_name(p: *const u16) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let mut len = 0usize;
    while unsafe { *p.add(len) } != 0 {
        len += 1;
        if len > PLIB_MAX_NAME {
            return None;
        }
    }
    if len == 0 {
        return None;
    }
    String::from_utf16(unsafe { std::slice::from_raw_parts(p, len) }).ok()
}

fn plib_of<'a>(this: *mut c_void) -> &'a Mutex<strata_gpu::indirect_upload::PipelineLibrary> {
    &unsafe { &Com::<PipelineLibraryInner>::from(this).inner }.lib
}

/// `StorePipeline`: records the PSO's kind and descriptor identity under
/// `name`. An existing name is `E_INVALIDARG`, as in D3D12.
unsafe extern "win64" fn plib_store_pipeline(
    this: *mut c_void,
    name: *const u16,
    pso: *mut c_void,
) -> i32 {
    let Some(key) = (unsafe { plib_name(name) }) else {
        return E_INVALIDARG;
    };
    if pso.is_null()
        || !console::is_pipeline_state_vtable(unsafe { *(pso as *const *const VTableSlot) })
    {
        return E_INVALIDARG;
    }
    let p = unsafe { &Com::<PipelineStateInner>::from(pso).inner };
    let kind = if p.compute {
        PLIB_KIND_COMPUTE
    } else {
        PLIB_KIND_GRAPHICS
    };
    let mut lib = plib_of(this).lock().unwrap_or_else(|e| e.into_inner());
    if lib.load(&key).is_some() {
        return E_INVALIDARG;
    }
    lib.store(key, plib_entry(kind, p.identity));
    S_OK
}

/// Checks `name` holds a `kind` pipeline whose identity is `identity`:
/// D3D12 fails a load whose descriptor does not match the stored one.
unsafe fn plib_check(this: *mut c_void, name: *const u16, kind: u8, identity: u64) -> i32 {
    let Some(key) = (unsafe { plib_name(name) }) else {
        return E_INVALIDARG;
    };
    let lib = plib_of(this).lock().unwrap_or_else(|e| e.into_inner());
    match lib.load(&key).and_then(plib_parse_entry) {
        Some((k, id)) if k == kind && id == identity => S_OK,
        _ => E_INVALIDARG,
    }
}

/// Clears `out` and returns `hr` (a failed load hands out no object).
unsafe fn plib_fail(out: *mut *mut c_void, hr: i32) -> i32 {
    unsafe { *out = std::ptr::null_mut() };
    hr
}

unsafe extern "win64" fn plib_load_graphics(
    this: *mut c_void,
    name: *const u16,
    desc: *const GraphicsPipelineStateDesc,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if desc.is_null() {
        return unsafe { plib_fail(out, E_INVALIDARG) };
    }
    let identity = unsafe { graphics_pso_identity(&*desc, None, None, &PsoExtras::default()) };
    let hr = unsafe { plib_check(this, name, PLIB_KIND_GRAPHICS, identity) };
    if hr != S_OK {
        return unsafe { plib_fail(out, hr) };
    }
    let dev = unsafe { Com::<PipelineLibraryInner>::from(this).base.device };
    unsafe { dev_create_graphics_pso(dev, desc, riid, out) }
}

unsafe extern "win64" fn plib_load_compute(
    this: *mut c_void,
    name: *const u16,
    desc: *const ComputePipelineStateDesc,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if desc.is_null() {
        return unsafe { plib_fail(out, E_INVALIDARG) };
    }
    let d = unsafe { &*desc };
    let identity = compute_pso_identity(
        unsafe { d.cs.bytes() },
        root_of(d.root_signature).as_deref(),
    );
    let hr = unsafe { plib_check(this, name, PLIB_KIND_COMPUTE, identity) };
    if hr != S_OK {
        return unsafe { plib_fail(out, hr) };
    }
    let dev = unsafe { Com::<PipelineLibraryInner>::from(this).base.device };
    unsafe { dev_create_compute_pso(dev, desc, riid, out) }
}

/// `ID3D12PipelineLibrary1::LoadPipeline`: a `D3D12_PIPELINE_STATE_STREAM_DESC`
/// parsed like `CreatePipelineState`, then checked like the typed loads.
unsafe extern "win64" fn plib_load_stream(
    this: *mut c_void,
    name: *const u16,
    desc: *const [u64; 2],
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let Some(bytes) = (unsafe { pso_stream_bytes(desc) }) else {
        return unsafe { plib_fail(out, E_INVALIDARG) };
    };
    let (kind, identity) = match parse_pso_stream(bytes) {
        Some(PsoStream::Compute { cs, root }) => (
            PLIB_KIND_COMPUTE,
            compute_pso_identity(&cs, root_of(root as *mut c_void).as_deref()),
        ),
        Some(PsoStream::Graphics(d, as_b, ms, x)) => (PLIB_KIND_GRAPHICS, unsafe {
            graphics_pso_identity(&d, as_b.as_deref(), ms.as_deref(), &x)
        }),
        None => return unsafe { plib_fail(out, E_INVALIDARG) },
    };
    let hr = unsafe { plib_check(this, name, kind, identity) };
    if hr != S_OK {
        return unsafe { plib_fail(out, hr) };
    }
    let dev = unsafe { Com::<PipelineLibraryInner>::from(this).base.device };
    unsafe { dev_create_pipeline_state(dev, desc, riid, out) }
}

unsafe extern "win64" fn plib_get_serialized_size(this: *mut c_void) -> usize {
    plib_of(this)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .serialize()
        .len()
}

unsafe extern "win64" fn plib_serialize(
    this: *mut c_void,
    data: *mut c_void,
    size_in_bytes: usize,
) -> i32 {
    if data.is_null() {
        return E_INVALIDARG;
    }
    let bytes = plib_of(this)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .serialize();
    if size_in_bytes < bytes.len() {
        return E_INVALIDARG;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
    }
    S_OK
}

static PIPELINE_LIBRARY_VTABLE: [VTableSlot; 14] = {
    let mut vt = base_slots::<14>();
    vt[8] = slot!(plib_store_pipeline);
    vt[9] = slot!(plib_load_graphics);
    vt[10] = slot!(plib_load_compute);
    vt[11] = slot!(plib_get_serialized_size);
    vt[12] = slot!(plib_serialize);
    vt[13] = slot!(plib_load_stream); // LoadPipeline (ID3D12PipelineLibrary1)
    vt
};

unsafe extern "win64" fn dev_create_pipeline_library(
    this: *mut c_void,
    blob: *const c_void,
    blob_len: usize,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = std::ptr::null_mut() };
    if (blob.is_null() && blob_len != 0) || blob_len > isize::MAX as usize {
        return E_INVALIDARG;
    }
    let lib = if !blob.is_null() && blob_len > 0 {
        let slice = unsafe { std::slice::from_raw_parts(blob.cast::<u8>(), blob_len) };
        match strata_gpu::indirect_upload::PipelineLibrary::deserialize(slice) {
            Some(lib) if lib.load(PLIB_VERSION_KEY) == Some(&PLIB_FORMAT[..]) => lib,
            // Well-formed but from another format (e.g. one that stored
            // process addresses): the documented "recreate" result.
            Some(_) => return D3D12_ERROR_DRIVER_VERSION_MISMATCH,
            None => return E_INVALIDARG,
        }
    } else {
        plib_new()
    };
    let obj = Com::boxed(
        &PIPELINE_LIBRARY_VTABLE,
        this,
        PipelineLibraryInner {
            lib: Mutex::new(lib),
        },
    );
    unsafe { *out = obj.cast() };
    S_OK
}

unsafe extern "win64" fn dev_open_existing_heap_from_address(
    this: *mut c_void,
    address: *const c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if address.is_null() {
        return E_INVALIDARG;
    }
    let addr = address as u64;
    let mem = Block {
        console_va: addr,
        host: addr,
        gpu_va: addr,
        size: 0,
        owned: false,
        uma: false,
    };
    let desc = HeapDesc {
        size: 0,
        properties: HeapProperties {
            heap_type: 4,              // D3D12_HEAP_TYPE_CUSTOM
            cpu_page_property: 3,      // D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
            memory_pool_preference: 1, // D3D12_MEMORY_POOL_L0
            creation_node_mask: 1,
            visible_node_mask: 1,
        },
        alignment: 65_536,
        flags: 0,
    };
    let inner = HeapInner {
        desc,
        mem,
        _owned: Owned::block(this, mem),
    };
    unsafe { hand_out(Com::boxed(&HEAP_VTABLE, this, inner), out) }
}

unsafe extern "win64" fn dev_unsupported(_this: *mut c_void) -> i32 {
    DXGI_ERROR_UNSUPPORTED
}

unsafe extern "win64" fn dev_set_event_on_multiple_fence_completion(
    this: *mut c_void,
    fences: *const *mut c_void,
    values: *const u64,
    n: u32,
    flags: u32,
    event: *mut c_void,
) -> i32 {
    if fences.is_null() || values.is_null() || n == 0 || flags > 1 {
        return E_INVALIDARG;
    }
    if device_removed(this) {
        return DXGI_ERROR_DEVICE_REMOVED;
    }
    let mut pairs = Vec::new();
    if pairs.try_reserve_exact(n as usize).is_err() {
        return E_OUTOFMEMORY;
    }
    for i in 0..n as usize {
        let Some(fence) = (unsafe { inner::<FenceInner>(*fences.add(i)) }) else {
            return E_INVALIDARG;
        };
        pairs.push((Arc::clone(&fence.progress), unsafe { *values.add(i) }));
    }
    let runner = device_inner(this)
        .backend
        .as_ref()
        .map(|backend| Arc::downgrade(&backend.runner));
    let hub = multi_fence_hub();
    if event.is_null() {
        struct ActiveGuard;
        impl Drop for ActiveGuard {
            fn drop(&mut self) {
                MULTI_FENCE_ACTIVE.fetch_sub(1, Ordering::SeqCst);
            }
        }
        MULTI_FENCE_ACTIVE.fetch_add(1, Ordering::SeqCst);
        let _active = ActiveGuard;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut guard = hub.waiters.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match eval_multi_fence(&pairs, flags, runner.as_ref()) {
                Ok(true) => return S_OK,
                Err(error) => return error,
                Ok(false) => {
                    let now = std::time::Instant::now();
                    if now >= deadline {
                        return HRESULT_WAIT_TIMEOUT;
                    }
                    let step = (deadline - now).min(std::time::Duration::from_millis(50));
                    guard = hub
                        .cv
                        .wait_timeout(guard, step)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
            }
        }
    }
    let event = match FenceEvent::duplicate(event) {
        Ok(event) => event,
        Err(error) => return error,
    };
    let mut guard = hub.waiters.lock().unwrap_or_else(|e| e.into_inner());
    // Publish active count with SeqCst before inspecting fence progress so
    // `FenceInner::signal` / `notify_device_lost` cannot miss a newly parked waiter.
    MULTI_FENCE_ACTIVE.fetch_add(1, Ordering::SeqCst);
    match eval_multi_fence(&pairs, flags, runner.as_ref()) {
        Ok(true) => {
            MULTI_FENCE_ACTIVE.fetch_sub(1, Ordering::SeqCst);
            drop(guard);
            event.signal();
        }
        Err(error) => {
            MULTI_FENCE_ACTIVE.fetch_sub(1, Ordering::SeqCst);
            return error;
        }
        Ok(false) => {
            guard.push(MultiFenceWaiter {
                pairs,
                flags,
                runner,
                event,
            });
        }
    }
    S_OK
}

unsafe extern "win64" fn dev_create_pipeline_state(
    this: *mut c_void,
    desc: *const [u64; 2],
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let Some(bytes) = (unsafe { pso_stream_bytes(desc) }) else {
        return E_INVALIDARG;
    };
    match parse_pso_stream(bytes) {
        Some(PsoStream::Compute { cs, root }) => unsafe {
            create_compute_pso(this, &cs, root as *mut c_void, out)
        },
        Some(PsoStream::Graphics(d, as_b, ms, x)) => unsafe {
            hand_out(
                make_graphics_pso(this, &d, as_b.as_deref(), ms.as_deref(), &x),
                out,
            )
        },
        None => E_INVALIDARG,
    }
}

/// The subobject bytes of a `D3D12_PIPELINE_STATE_STREAM_DESC`
/// (`SizeInBytes`, `pPipelineStateSubobjectStream`); `None` when null,
/// empty or larger than an address space allows.
///
/// # Safety
/// `desc` is null or readable, and its stream readable for its size.
unsafe fn pso_stream_bytes<'a>(desc: *const [u64; 2]) -> Option<&'a [u8]> {
    if desc.is_null() {
        return None;
    }
    let [size, stream] = unsafe { desc.read_unaligned() };
    if stream == 0 || size == 0 || size > isize::MAX as u64 {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(stream as *const u8, size as usize) })
}

enum PsoStream {
    Compute {
        cs: Vec<u8>,
        root: usize,
    },
    Graphics(
        Box<GraphicsPipelineStateDesc>,
        Option<Vec<u8>>,
        Option<Vec<u8>>,
        PsoExtras,
    ),
}

/// Console state a pipeline-state stream can carry beyond
/// `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PsoExtras {
    /// The back face's stencil read and write masks, where they are its
    /// own (`DEPTH_STENCIL2`, the console's depth-stencil options).
    pub back_masks: Option<(u8, u8)>,
    /// `DepthBoundsTestEnable` of `DEPTH_STENCIL1`/`2`, less the console
    /// options' `DepthBoundsDisable`. The plain description has none: the
    /// test is off whatever `OMSetDepthBounds` set.
    pub depth_bounds: bool,
    /// The console depth-stencil options' stencil reference bytes
    /// (test and operation, front and back), when any is non-zero.
    pub stencil_refs: Option<[u8; 4]>,
    /// `RASTERIZER1`/`2`'s float depth bias, unrounded.
    pub depth_bias: Option<f32>,
}

/// `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` with the console's numbers:
/// amplification and mesh are 23 and 24 (PC: 24 and 25), the console's own
/// types follow, and the PC's later depth-stencil and rasterizer descriptions
/// sit at 0x64..0x66.
mod pso_sub {
    pub const ROOT_SIGNATURE: u32 = 0;
    pub const VS: u32 = 1;
    pub const PS: u32 = 2;
    pub const DS: u32 = 3;
    pub const HS: u32 = 4;
    pub const GS: u32 = 5;
    pub const CS: u32 = 6;
    pub const STREAM_OUTPUT: u32 = 7;
    pub const BLEND: u32 = 8;
    pub const SAMPLE_MASK: u32 = 9;
    pub const RASTERIZER: u32 = 10;
    pub const DEPTH_STENCIL: u32 = 11;
    pub const INPUT_LAYOUT: u32 = 12;
    pub const IB_STRIP_CUT_VALUE: u32 = 13;
    pub const PRIMITIVE_TOPOLOGY: u32 = 14;
    pub const RENDER_TARGET_FORMATS: u32 = 15;
    pub const DEPTH_STENCIL_FORMAT: u32 = 16;
    pub const SAMPLE_DESC: u32 = 17;
    pub const NODE_MASK: u32 = 18;
    pub const CACHED_PSO: u32 = 19;
    pub const FLAGS: u32 = 20;
    pub const DEPTH_STENCIL1: u32 = 21;
    pub const VIEW_INSTANCING: u32 = 22;
    pub const AS: u32 = 0x17;
    pub const MS: u32 = 0x18;
    pub const PIXEL_SHADER_OPTIONS: u32 = 0x19;
    pub const DEPTH_STENCIL_OPTIONS: u32 = 0x1a;
    pub const GRAPHICS_SHADER_LIMITS: u32 = 0x1b;
    pub const TESSELLATION_PARAMETERS: u32 = 0x1c;
    pub const COMPUTE_SHADER_LIMITS: u32 = 0x1d;
    pub const DEPTH_STENCIL2: u32 = 0x64;
    pub const RASTERIZER1: u32 = 0x65;
    pub const RASTERIZER2: u32 = 0x66;

    /// A subobject's value: its size and alignment in the stream.
    pub fn shape(kind: u32) -> Option<(usize, usize)> {
        Some(match kind {
            ROOT_SIGNATURE => (8, 8),
            VS | PS | DS | HS | GS | CS | AS | MS => (16, 8),
            STREAM_OUTPUT => (32, 8),
            BLEND => (328, 4),
            SAMPLE_MASK | IB_STRIP_CUT_VALUE | PRIMITIVE_TOPOLOGY | DEPTH_STENCIL_FORMAT
            | NODE_MASK | FLAGS => (4, 4),
            RASTERIZER | RASTERIZER1 => (44, 4),
            RASTERIZER2 => (40, 4),
            DEPTH_STENCIL => (52, 4),
            DEPTH_STENCIL1 => (56, 4),
            DEPTH_STENCIL2 => (60, 4),
            INPUT_LAYOUT | CACHED_PSO => (16, 8),
            RENDER_TARGET_FORMATS => (36, 4),
            SAMPLE_DESC => (8, 4),
            VIEW_INSTANCING => (24, 8),
            PIXEL_SHADER_OPTIONS => (32, 4),
            DEPTH_STENCIL_OPTIONS => (24, 4),
            GRAPHICS_SHADER_LIMITS => (60, 4),
            TESSELLATION_PARAMETERS => (12, 4),
            COMPUTE_SHADER_LIMITS => (24, 4),
            _ => return None,
        })
    }
}

/// The PC's last stencil operation, `DECR`; the console's `ONE` to `XNOR`
/// follow it and Vulkan has none of them.
const LAST_PC_STENCIL_OP: u32 = 8;

/// Logs `why` once per distinct text (pipeline streams refused or read
/// with a value the host can't draw).
fn log_pso_once(why: String) {
    static SEEN: std::sync::OnceLock<Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if seen
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(why.clone())
    {
        crate::crash::log_line(&format!("pipeline stream: {why}"));
    }
}

/// The default graphics description a stream starts from, as the PC's stream
/// defaults: no blending, every channel written, every sample, solid
/// back-face culling with depth clip, depth testing with `LESS`, stencil off
/// with KEEP/ALWAYS faces and 0xFF masks, triangles, one sample.
fn stream_default_desc() -> GraphicsPipelineStateDesc {
    let mut d: GraphicsPipelineStateDesc = unsafe { std::mem::zeroed() };
    d.sample_mask = u32::MAX;
    d.sample_count = 1;
    d.rasterizer.depth_clip_enable = 1;
    d.rasterizer.fill_mode = 3;
    d.rasterizer.cull_mode = 3;
    d.depth_stencil.depth_enable = 1;
    d.depth_stencil.depth_write_mask = 1;
    d.depth_stencil.depth_func = 2;
    d.depth_stencil.stencil_read_mask = 0xff;
    d.depth_stencil.stencil_write_mask = 0xff;
    let keep = DepthStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
    };
    d.depth_stencil.front = keep;
    d.depth_stencil.back = keep;
    d.primitive_topology_type = 3;
    for rt in &mut d.blend.render_target {
        rt.write_mask = 0xf;
        rt.src_blend = 2;
        rt.dest_blend = 1;
        rt.blend_op = 1;
        rt.src_blend_alpha = 2;
        rt.dest_blend_alpha = 1;
        rt.blend_op_alpha = 1;
        rt.logic_op = 4;
    }
    d
}

fn u32_le(v: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(v[at..at + 4].try_into().unwrap())
}

/// A stencil face of 16 bytes at `at`: fail, depth-fail, pass, func.
fn stencil_face(v: &[u8], at: usize) -> DepthStencilOpDesc {
    DepthStencilOpDesc {
        fail_op: u32_le(v, at),
        depth_fail_op: u32_le(v, at + 4),
        pass_op: u32_le(v, at + 8),
        func: u32_le(v, at + 12),
    }
}

/// `D3D12_RASTERIZER_DESC1` (`line_mode` false) or `2` as the plain
/// description, its float depth bias rounded.
fn rasterizer_float(v: &[u8], line_mode: bool) -> (RasterizerDesc, f32) {
    let w = |k: usize| u32_le(v, 4 * k);
    let f = |k: usize| f32::from_bits(w(k));
    let (multisample, antialiased, rest) = if line_mode {
        match w(7) {
            1 => (0, 1, 8),
            2 | 3 => (1, 0, 8),
            _ => (0, 0, 8),
        }
    } else {
        (w(7), w(8), 9)
    };
    let r = RasterizerDesc {
        fill_mode: w(0),
        cull_mode: w(1),
        front_counter_clockwise: w(2) as i32,
        depth_bias: f(3).round() as i32,
        depth_bias_clamp: f(4),
        slope_scaled_depth_bias: f(5),
        depth_clip_enable: w(6) as i32,
        multisample_enable: multisample as i32,
        antialiased_line_enable: antialiased as i32,
        forced_sample_count: w(rest),
        conservative_raster: w(rest + 1),
    };
    (r, f(3))
}

/// A `D3D12_PIPELINE_STATE_STREAM_DESC` stream with the console's subobject
/// numbers: each subobject is its type, then its value at the value's
/// alignment, the whole padded to 8 bytes. `Err` names why the stream was
/// refused (an unknown type, a cut-off stream, a compute shader beside
/// graphics stages).
fn parse_pso_stream_checked(b: &[u8]) -> Result<PsoStream, String> {
    use pso_sub::*;
    let mut d = stream_default_desc();
    let mut x = PsoExtras::default();
    let mut cs: Option<Vec<u8>> = None;
    let mut as_b: Option<Vec<u8>> = None;
    let mut ms: Option<Vec<u8>> = None;
    let mut ds_options: Option<[u8; 22]> = None;
    let mut ps_options: Option<[u32; 8]> = None;
    let mut graphics_stage = false;
    let copy_into = |dst: *mut u8, src: &[u8]| unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len())
    };
    let bytecode = |v: &[u8]| -> Vec<u8> {
        let p = u64::from_le_bytes(v[0..8].try_into().unwrap()) as *const u8;
        let n = u64::from_le_bytes(v[8..16].try_into().unwrap()) as usize;
        if p.is_null() || n == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
        }
    };
    let mut o = 0usize;
    while o < b.len() {
        let Some(kind) = b
            .get(o..o + 4)
            .map(|k| u32::from_le_bytes(k.try_into().unwrap()))
        else {
            return Err("the stream ends inside a subobject".into());
        };
        let Some((size, align)) = shape(kind) else {
            return Err(format!("unknown stream subobject {kind:#x}"));
        };
        let at = (o + 4).next_multiple_of(align);
        let Some(v) = at.checked_add(size).and_then(|end| b.get(at..end)) else {
            return Err(format!("the stream ends inside subobject {kind:#x}"));
        };
        match kind {
            ROOT_SIGNATURE => {
                d.root_signature = u64::from_le_bytes(v.try_into().unwrap()) as *mut c_void
            }
            VS => copy_into(&mut d.vs as *mut ShaderBytecode as *mut u8, v),
            PS => copy_into(&mut d.ps as *mut ShaderBytecode as *mut u8, v),
            DS => copy_into(&mut d.ds as *mut ShaderBytecode as *mut u8, v),
            HS => copy_into(&mut d.hs as *mut ShaderBytecode as *mut u8, v),
            GS => copy_into(&mut d.gs as *mut ShaderBytecode as *mut u8, v),
            CS => cs = Some(bytecode(v)),
            AS => as_b = Some(bytecode(v)),
            MS => ms = Some(bytecode(v)),
            BLEND => copy_into(&mut d.blend as *mut BlendDesc as *mut u8, v),
            SAMPLE_MASK => d.sample_mask = u32_le(v, 0),
            RASTERIZER => copy_into(&mut d.rasterizer as *mut RasterizerDesc as *mut u8, v),
            RASTERIZER1 | RASTERIZER2 => {
                let (r, bias) = rasterizer_float(v, kind == RASTERIZER2);
                d.rasterizer = r;
                x.depth_bias = Some(bias);
            }
            DEPTH_STENCIL | DEPTH_STENCIL1 => {
                copy_into(
                    &mut d.depth_stencil as *mut DepthStencilDesc as *mut u8,
                    &v[..52],
                );
                x.back_masks = None;
                x.depth_bounds = kind == DEPTH_STENCIL1 && u32_le(v, 52) != 0;
            }
            DEPTH_STENCIL2 => {
                // Four dwords, then two faces of 20 bytes (ops, func, read
                // and write masks), then DepthBoundsTestEnable.
                let ds = &mut d.depth_stencil;
                ds.depth_enable = u32_le(v, 0) as i32;
                ds.depth_write_mask = u32_le(v, 4);
                ds.depth_func = u32_le(v, 8);
                ds.stencil_enable = u32_le(v, 12) as i32;
                ds.front = stencil_face(v, 16);
                (ds.stencil_read_mask, ds.stencil_write_mask) = (v[32], v[33]);
                ds.back = stencil_face(v, 36);
                x.back_masks = Some((v[52], v[53]));
                x.depth_bounds = u32_le(v, 56) != 0;
            }
            INPUT_LAYOUT => copy_into(&mut d.input_layout as *mut InputLayoutDesc as *mut u8, v),
            IB_STRIP_CUT_VALUE => d.ib_strip_cut_value = u32_le(v, 0),
            PRIMITIVE_TOPOLOGY => d.primitive_topology_type = u32_le(v, 0),
            RENDER_TARGET_FORMATS => {
                for i in 0..8 {
                    d.rtv_formats[i] = u32_le(v, 4 * i);
                }
                d.num_render_targets = u32_le(v, 32);
            }
            DEPTH_STENCIL_FORMAT => d.dsv_format = u32_le(v, 0),
            SAMPLE_DESC => (d.sample_count, d.sample_quality) = (u32_le(v, 0), u32_le(v, 4)),
            NODE_MASK => d.node_mask = u32_le(v, 0),
            FLAGS => d.flags = u32_le(v, 0),
            DEPTH_STENCIL_OPTIONS => ds_options = Some(v[..22].try_into().unwrap()),
            PIXEL_SHADER_OPTIONS => ps_options = Some(std::array::from_fn(|k| u32_le(v, 4 * k))),
            // Stream output, cached blobs, view instancing, the console's
            // shader limits and tessellation parameters schedule or cache
            // work: read past.
            _ => {}
        }
        if matches!(kind, VS | PS | DS | HS | GS | AS | MS) {
            graphics_stage = true;
        }
        o = (at + size).next_multiple_of(8);
    }
    if let Some(cs) = cs {
        if graphics_stage {
            return Err("a compute shader beside graphics stages".into());
        }
        return Ok(PsoStream::Compute {
            cs,
            root: d.root_signature as usize,
        });
    }
    if let Some(opt) = ds_options {
        // Four BOOLs (back face disable, depth bounds disable, colour
        // writes on depth fail, none on depth pass), the back face's read
        // and write masks, then the stencil reference bytes.
        let flag = |k: usize| opt[4 * k..4 * k + 4] != [0; 4];
        if flag(2) || flag(3) {
            log_pso_once(
                "depth-stencil options with colour writes on a failed depth test or none on a passed one (drawn as the PC does)".into(),
            );
        }
        if flag(0) {
            d.depth_stencil.back = d.depth_stencil.front;
            x.back_masks = None;
        } else {
            x.back_masks = Some((opt[16], opt[17]));
        }
        if flag(1) {
            x.depth_bounds = false;
        }
        let refs: [u8; 4] = opt[18..22].try_into().unwrap();
        if refs != [0; 4] {
            x.stencil_refs = Some(refs);
            if d.depth_stencil.stencil_enable != 0 {
                log_pso_once(format!(
                    "depth-stencil options with stencil reference bytes {refs:?}"
                ));
            }
        }
    }
    if let Some([per_sample, _, _, hier_fail, noop, depth_before, _, _]) = ps_options {
        if per_sample != 0 && d.sample_count > 1 {
            log_pso_once(format!(
                "pixel shader options force shading per sample or per pixel ({per_sample})"
            ));
        }
        if depth_before == 1 {
            log_pso_once("pixel shader options test depth before the pixel program".into());
        }
        if hier_fail == 2 || noop == 2 {
            log_pso_once(
                "pixel shader options skip the pixel program on a failed or no-op test".into(),
            );
        }
    }
    let ds = &d.depth_stencil;
    if ds.stencil_enable != 0 {
        for (side, f) in [("front", &ds.front), ("back", &ds.back)] {
            for op in [f.fail_op, f.depth_fail_op, f.pass_op] {
                if op > LAST_PC_STENCIL_OP {
                    log_pso_once(format!(
                        "the console's stencil operation {op:#x} on the {side} face (drawn as KEEP)"
                    ));
                }
            }
        }
    }
    Ok(PsoStream::Graphics(Box::new(d), as_b, ms, x))
}

/// [`parse_pso_stream_checked`], logging a refusal once per reason.
fn parse_pso_stream(b: &[u8]) -> Option<PsoStream> {
    parse_pso_stream_checked(b)
        .map_err(|why| log_pso_once(format!("refused: {why}")))
        .ok()
}

/// The VRAM budget residency is tracked against (the device heap budget,
/// else 4 GiB).
fn runner_budget(runner: &ComputeRunner) -> u64 {
    runner
        .texture_heap_budget()
        .map(|(_, b)| b)
        .filter(|&b| b > 0)
        .unwrap_or(4 << 30)
}

/// A pageable object's memory (`ID3D12Resource` / `ID3D12Heap`).
unsafe fn pageable_block(p: *mut c_void) -> Option<Block> {
    if p.is_null() || !crate::d3d12x::readable(p as u64, size_of::<*const VTableSlot>()) {
        return None;
    }
    let vt = unsafe { p.cast::<*const VTableSlot>().read_unaligned() };
    if console::is_resource_vtable(vt) {
        return unsafe { resource(p) }.map(|r| r.mem);
    }
    if console::is_heap_vtable(vt) {
        return unsafe { inner::<HeapInner>(p) }.map(|h| h.mem);
    }
    None
}

/// `ID3D12Device::MakeResident` / `Evict`: reference-counted residency per
/// object (created resident). An object whose count reaches zero has its
/// sampled images dropped (they are re-read from title memory on the next
/// bind); `MakeResident` only restores the count.
unsafe fn residency_change(
    this: *mut c_void,
    n: u32,
    objs: *const *mut c_void,
    resident: bool,
) -> i32 {
    if n == 0 {
        return S_OK;
    }
    if objs.is_null() {
        return E_INVALIDARG;
    }
    let Some(b) = device_inner(this).backend.as_ref() else {
        return S_OK;
    };
    let objs = unsafe { std::slice::from_raw_parts(objs, n as usize) };
    let mut evicted = Vec::new();
    {
        let mut r = b.residency.lock().unwrap_or_else(|e| e.into_inner());
        for &o in objs {
            let Some(block) = (unsafe { pageable_block(o) }) else {
                continue;
            };
            let id = o as u64;
            if !r.is_known(id) {
                r.register(id, block.size, 0);
            }
            if resident {
                r.make_resident(id, 0);
            } else if r.evict(id) && !r.is_resident(id) {
                evicted.push(block);
            }
        }
    }
    if !evicted.is_empty() {
        let mut t = b.textures.lock().unwrap_or_else(|e| e.into_inner());
        for block in evicted {
            t.evict_range(&b.runner, block.gpu_va, block.size);
            if block.console_va != block.gpu_va {
                t.evict_range(&b.runner, block.console_va, block.size);
            }
        }
    }
    S_OK
}

unsafe extern "win64" fn dev_make_resident(
    this: *mut c_void,
    n: u32,
    objs: *const *mut c_void,
) -> i32 {
    unsafe { residency_change(this, n, objs, true) }
}

unsafe extern "win64" fn dev_evict(this: *mut c_void, n: u32, objs: *const *mut c_void) -> i32 {
    unsafe { residency_change(this, n, objs, false) }
}

unsafe extern "win64" fn dev_enqueue_make_resident(
    _this: *mut c_void,
    _flags: u32,
    _n: u32,
    _objs: *const *mut c_void,
    fence: *mut c_void,
    value: u64,
) -> i32 {
    // Everything is always resident.
    if let Some(f) = unsafe { inner::<FenceInner>(fence) } {
        f.signal(value);
    }
    S_OK
}

unsafe extern "win64" fn dev_enumerate_meta_commands(
    _this: *mut c_void,
    n: *mut u32,
    _descs: *mut c_void,
) -> i32 {
    if !n.is_null() {
        unsafe { *n = 0 };
    }
    S_OK
}

/// `ID3D12StateObject` / `ID3D12StateObjectProperties` for DXR ray tracing pipelines.
///
/// Under Strata's No-API approach, DXR libraries (RDNA2 or DXIL) are compiled
/// into a pipeline entry keyed by `key`, and `GetShaderIdentifier` hands out
/// stable 32-byte shader identifiers (containing the pipeline key + export hash)
/// that titles write into their SBT buffers in title memory.
pub struct StateObjectInner {
    pub key: PipelineKey,
    pub stack_size: std::sync::atomic::AtomicU64,
    pub shader_ids: Mutex<std::collections::HashMap<String, Box<[u8; 32]>>>,
}

unsafe extern "win64" fn so_get_shader_identifier(
    this: *mut c_void,
    export_name: *const u16,
) -> *mut c_void {
    let Some(so) = (unsafe { inner::<StateObjectInner>(this) }) else {
        return std::ptr::null_mut();
    };
    let name = if export_name.is_null() {
        String::new()
    } else {
        let mut len = 0usize;
        unsafe {
            while *export_name.add(len) != 0 && len < 256 {
                len += 1;
            }
            String::from_utf16_lossy(std::slice::from_raw_parts(export_name, len))
        }
    };
    let mut map = so.shader_ids.lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(name.clone()).or_insert_with(|| {
        let mut id = [0u8; 32];
        id[0..8].copy_from_slice(&so.key.0.to_le_bytes());
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in name.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        id[8..16].copy_from_slice(&h.to_le_bytes());
        Box::new(id)
    });
    entry.as_mut_ptr() as *mut c_void
}

unsafe extern "win64" fn so_get_shader_stack_size(
    _this: *mut c_void,
    _export_name: *const u16,
) -> u64 {
    256
}

unsafe extern "win64" fn so_get_pipeline_stack_size(this: *mut c_void) -> u64 {
    unsafe { inner::<StateObjectInner>(this) }
        .map_or(4096, |s| s.stack_size.load(Ordering::Relaxed))
}

unsafe extern "win64" fn so_set_pipeline_stack_size(this: *mut c_void, size: u64) {
    if let Some(s) = unsafe { inner::<StateObjectInner>(this) } {
        s.stack_size.store(size, Ordering::Relaxed);
    }
}

static STATE_OBJECT_VTABLE: [VTableSlot; 12] = {
    let mut vt = base_slots::<12>();
    // ID3D12StateObjectProperties methods sit at slots 3..7 on QI, and we also
    // expose them at slots 8..12 so both ID3D12StateObject and
    // ID3D12StateObjectProperties work without a separate wrapper allocation.
    vt[8] = slot!(so_get_shader_identifier);
    vt[9] = slot!(so_get_shader_stack_size);
    vt[10] = slot!(so_get_pipeline_stack_size);
    vt[11] = slot!(so_set_pipeline_stack_size);
    vt
};

/// `D3D12_STATE_OBJECT_DESC` -> `ID3D12StateObject`.
unsafe extern "win64" fn dev_create_state_object(
    this: *mut c_void,
    desc: *const c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // D3D12_STATE_OBJECT_DESC: Type (u32), NumSubobjects (u32), pSubobjects (*const [u64; 2])
    let hdr = unsafe { *(desc as *const [u64; 2]) };
    let num_subobjects = (hdr[0] >> 32) as usize;
    let subobjects_ptr = hdr[1] as *const [u64; 2];
    let key = next_pso_key();
    if let Some(b) = &device_inner(this).backend {
        let mut compiled = false;
        if !subobjects_ptr.is_null() {
            for i in 0..num_subobjects {
                let sub = unsafe { *subobjects_ptr.add(i) };
                let sub_ty = (sub[0] & 0xffff_ffff) as u32;
                let sub_desc = sub[1] as *const u8;
                // D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY = 5: first 16 bytes are ShaderBytecode
                if sub_ty == 5 && !sub_desc.is_null() {
                    let bc = unsafe { *(sub_desc as *const ShaderBytecode) };
                    let bytes = unsafe { bc.bytes() };
                    if let Some(words) = program_of(bytes) {
                        if let Ok(entry) = crate::d3d12x::translate_compute(&words, [8, 8, 1]) {
                            b.pipelines
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(key, entry);
                            crate::d3d12x::bump_pipelines_gen();
                            compiled = true;
                            break;
                        }
                    }
                }
            }
        }
        if !compiled {
            log_once("ray tracing state object has no translated RDNA2 program");
        }
        record_shader_translation(b, key);
    }
    let obj = Com::boxed(
        &STATE_OBJECT_VTABLE,
        this,
        StateObjectInner {
            key,
            stack_size: std::sync::atomic::AtomicU64::new(4096),
            shader_ids: Mutex::new(std::collections::HashMap::new()),
        },
    );
    unsafe { hand_out(obj, out) }
}

// ============================================================================
// Shared handles (in-process registry for CreateSharedHandle / OpenSharedHandle*)
// ============================================================================

static SHARED_HANDLES: Mutex<Option<std::collections::HashMap<usize, (usize, Option<String>)>>> =
    Mutex::new(None);
static NEXT_SHARED_HANDLE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0x57A0_0001);

unsafe extern "win64" fn dev_create_shared_handle(
    _this: *mut c_void,
    object: *mut c_void,
    _attributes: *const c_void,
    _access: u32,
    name: *const u16,
    out_handle: *mut *mut c_void,
) -> i32 {
    if object.is_null() || out_handle.is_null() {
        return E_INVALIDARG;
    }
    let name_str = if name.is_null() {
        None
    } else {
        let mut len = 0usize;
        unsafe {
            while *name.add(len) != 0 && len < 260 {
                len += 1;
            }
            Some(String::from_utf16_lossy(std::slice::from_raw_parts(
                name, len,
            )))
        }
    };
    // AddRef the shared object so it stays alive while referenced by the handle.
    unsafe {
        let vt = *(object as *const *const VTableSlot);
        let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute((*vt.add(1)).0);
        add_ref(object);
    }
    let h = NEXT_SHARED_HANDLE.fetch_add(1, Ordering::Relaxed);
    let mut g = SHARED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(std::collections::HashMap::new)
        .insert(h, (object as usize, name_str));
    unsafe { *out_handle = h as *mut c_void };
    S_OK
}

unsafe extern "win64" fn dev_open_shared_handle(
    _this: *mut c_void,
    handle: *mut c_void,
    _riid: *const c_void,
    out_obj: *mut *mut c_void,
) -> i32 {
    if out_obj.is_null() {
        return E_INVALIDARG;
    }
    let g = SHARED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&(obj_addr, _)) = g.as_ref().and_then(|m| m.get(&(handle as usize))) else {
        return E_INVALIDARG;
    };
    let obj = obj_addr as *mut c_void;
    unsafe {
        let vt = *(obj as *const *const VTableSlot);
        let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute((*vt.add(1)).0);
        add_ref(obj);
        *out_obj = obj;
    }
    S_OK
}

unsafe extern "win64" fn dev_open_shared_handle_by_name(
    _this: *mut c_void,
    name: *const u16,
    _access: u32,
    out_handle: *mut *mut c_void,
) -> i32 {
    if name.is_null() || out_handle.is_null() {
        return E_INVALIDARG;
    }
    let mut len = 0usize;
    let needle = unsafe {
        while *name.add(len) != 0 && len < 260 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(name, len))
    };
    let g = SHARED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((&h, _)) = g.as_ref().and_then(|m| {
        m.iter()
            .find(|(_, (_, n))| n.as_deref() == Some(needle.as_str()))
    }) {
        unsafe { *out_handle = h as *mut c_void };
        S_OK
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn dev_get_raytracing_prebuild_info(
    _this: *mut c_void,
    inputs: *const BuildRaytracingInputs,
    info: *mut RaytracingPrebuildInfo,
) {
    if inputs.is_null() || info.is_null() {
        return;
    }
    let i = unsafe { *inputs };
    let (prims, leaf) = if i.as_type == 0 {
        (u64::from(i.num_descs), crate::d3d12_rt::INSTANCE_BYTES)
    } else {
        let (geoms, _) = unsafe { build_inputs(&i) };
        let p = geoms
            .iter()
            .map(|g| match g {
                AccelGeometry::Triangles {
                    index_count,
                    vertex_count,
                    index_format,
                    ..
                } => u64::from(
                    if *index_format == 0 {
                        *vertex_count
                    } else {
                        *index_count
                    } / 3,
                ),
                AccelGeometry::Aabbs { count, .. } => *count,
            })
            .sum();
        (p, crate::d3d12_rt::TRIANGLE_BYTES)
    };
    let size = crate::d3d12_rt::max_size(prims, leaf).next_multiple_of(256);
    unsafe {
        *info = RaytracingPrebuildInfo {
            result_max_size: size,
            // Strata builds on the CPU: no scratch is read.
            scratch_size: 256,
            update_scratch_size: 256,
        }
    };
}

unsafe extern "win64" fn dev_check_driver_matching_identifier(
    _this: *mut c_void,
    _kind: u32,
    _id: *const c_void,
) -> u32 {
    0 // D3D12_DRIVER_MATCHING_IDENTIFIER_COMPATIBLE_WITH_DEVICE
}

/// The PC device table (also the source of the console one).
const DEVICE_TABLE: [VTableSlot; DEVICE_VTABLE_LEN] = {
    let mut vt = base_slots::<DEVICE_VTABLE_LEN>();
    vt[DEVICE_SLOT_GET_NODE_COUNT] = slot!(dev_get_node_count);
    vt[DEVICE_SLOT_CREATE_COMMAND_QUEUE] = slot!(dev_create_command_queue);
    vt[DEVICE_SLOT_CREATE_COMMAND_ALLOCATOR] = slot!(dev_create_command_allocator);
    vt[DEVICE_SLOT_CREATE_GRAPHICS_PSO] = slot!(dev_create_graphics_pso);
    vt[DEVICE_SLOT_CREATE_COMPUTE_PSO] = slot!(dev_create_compute_pso);
    vt[DEVICE_SLOT_CREATE_COMMAND_LIST] = slot!(dev_create_command_list);
    vt[DEVICE_SLOT_CHECK_FEATURE_SUPPORT] = slot!(dev_check_feature_support);
    vt[DEVICE_SLOT_CREATE_DESCRIPTOR_HEAP] = slot!(dev_create_descriptor_heap);
    vt[DEVICE_SLOT_GET_DESCRIPTOR_HANDLE_INC] = slot!(dev_get_descriptor_handle_inc);
    vt[DEVICE_SLOT_CREATE_ROOT_SIGNATURE] = slot!(dev_create_root_signature);
    vt[DEVICE_SLOT_CREATE_CBV] = slot!(dev_create_cbv);
    vt[DEVICE_SLOT_CREATE_SRV] = slot!(dev_create_srv);
    vt[DEVICE_SLOT_CREATE_UAV] = slot!(dev_create_uav);
    vt[DEVICE_SLOT_CREATE_RTV] = slot!(dev_create_rtv);
    vt[DEVICE_SLOT_CREATE_DSV] = slot!(dev_create_dsv);
    vt[DEVICE_SLOT_CREATE_SAMPLER] = slot!(dev_create_sampler);
    vt[DEVICE_SLOT_COPY_DESCRIPTORS] = slot!(dev_copy_descriptors);
    vt[DEVICE_SLOT_COPY_DESCRIPTORS_SIMPLE] = slot!(dev_copy_descriptors_simple);
    vt[DEVICE_SLOT_GET_RESOURCE_ALLOCATION_INFO] = slot!(dev_get_resource_allocation_info);
    vt[DEVICE_SLOT_GET_CUSTOM_HEAP_PROPERTIES] = slot!(dev_get_custom_heap_properties);
    vt[DEVICE_SLOT_CREATE_COMMITTED_RESOURCE] = slot!(dev_create_committed_resource);
    vt[DEVICE_SLOT_CREATE_HEAP] = slot!(dev_create_heap);
    vt[DEVICE_SLOT_CREATE_PLACED_RESOURCE] = slot!(dev_create_placed_resource);
    vt[DEVICE_SLOT_CREATE_RESERVED_RESOURCE] = slot!(dev_create_reserved_resource);
    vt[DEVICE_SLOT_CREATE_SHARED_HANDLE] = slot!(dev_create_shared_handle);
    vt[DEVICE_SLOT_OPEN_SHARED_HANDLE] = slot!(dev_open_shared_handle);
    vt[DEVICE_SLOT_OPEN_SHARED_HANDLE_BY_NAME] = slot!(dev_open_shared_handle_by_name);
    vt[DEVICE_SLOT_MAKE_RESIDENT] = slot!(dev_make_resident);
    vt[DEVICE_SLOT_EVICT] = slot!(dev_evict);
    vt[DEVICE_SLOT_CREATE_FENCE] = slot!(dev_create_fence);
    vt[DEVICE_SLOT_GET_DEVICE_REMOVED_REASON] = slot!(dev_get_removed_reason);
    vt[DEVICE_SLOT_GET_COPYABLE_FOOTPRINTS] = slot!(dev_get_copyable_footprints);
    vt[DEVICE_SLOT_CREATE_QUERY_HEAP] = slot!(dev_create_query_heap);
    vt[DEVICE_SLOT_SET_STABLE_POWER_STATE] = slot!(stub_ok);
    vt[DEVICE_SLOT_CREATE_COMMAND_SIGNATURE] = slot!(dev_create_command_signature);
    vt[DEVICE_SLOT_GET_RESOURCE_TILING] = slot!(dev_get_resource_tiling);
    vt[DEVICE_SLOT_GET_ADAPTER_LUID] = slot!(dev_get_adapter_luid);
    vt[DEVICE_SLOT_CREATE_PIPELINE_LIBRARY] = slot!(dev_create_pipeline_library);
    vt[DEVICE_SLOT_SET_EVENT_ON_MULTIPLE_FENCE_COMPLETION] =
        slot!(dev_set_event_on_multiple_fence_completion);
    vt[DEVICE_SLOT_SET_RESIDENCY_PRIORITY] = slot!(dev_set_residency_priority);
    vt[DEVICE_SLOT_CREATE_PIPELINE_STATE] = slot!(dev_create_pipeline_state);
    vt[DEVICE_SLOT_OPEN_EXISTING_HEAP_FROM_ADDRESS] = slot!(dev_open_existing_heap_from_address);
    vt[DEVICE_SLOT_OPEN_EXISTING_HEAP_FROM_FILE_MAPPING] = slot!(dev_unsupported);
    vt[DEVICE_SLOT_ENQUEUE_MAKE_RESIDENT] = slot!(dev_enqueue_make_resident);
    vt[DEVICE_SLOT_CREATE_COMMAND_LIST1] = slot!(dev_create_command_list1);
    vt[DEVICE_SLOT_CREATE_PROTECTED_RESOURCE_SESSION] = slot!(dev_unsupported);
    vt[DEVICE_SLOT_CREATE_COMMITTED_RESOURCE1] = slot!(dev_create_committed_resource1);
    vt[DEVICE_SLOT_CREATE_HEAP1] = slot!(dev_create_heap1);
    vt[DEVICE_SLOT_CREATE_RESERVED_RESOURCE1] = slot!(dev_create_reserved_resource1);
    vt[DEVICE_SLOT_GET_RESOURCE_ALLOCATION_INFO1] = slot!(dev_get_resource_allocation_info1);
    vt[DEVICE_SLOT_CREATE_LIFETIME_TRACKER] = slot!(dev_unsupported);
    vt[DEVICE_SLOT_REMOVE_DEVICE] = slot!(stub_void);
    vt[DEVICE_SLOT_ENUMERATE_META_COMMANDS] = slot!(dev_enumerate_meta_commands);
    vt[DEVICE_SLOT_ENUMERATE_META_COMMAND_PARAMETERS] = slot!(dev_unsupported);
    vt[DEVICE_SLOT_CREATE_META_COMMAND] = slot!(dev_unsupported);
    vt[DEVICE_SLOT_CREATE_STATE_OBJECT] = slot!(dev_create_state_object);
    vt[DEVICE_SLOT_GET_RAYTRACING_AS_PREBUILD_INFO] = slot!(dev_get_raytracing_prebuild_info);
    vt[DEVICE_SLOT_CHECK_DRIVER_MATCHING_IDENTIFIER] = slot!(dev_check_driver_matching_identifier);
    vt
};
static DEVICE_VTABLE: [VTableSlot; DEVICE_VTABLE_LEN] = DEVICE_TABLE;

impl Com<DeviceInner> {
    /// A device on the first Vulkan 1.3 GPU (or GPU-less, when none).
    // UMA allocations are host pages any thread may use; the manager is only
    // reached through its mutex (Backend is Send + Sync for that reason).
    pub fn new_boxed() -> *mut Self {
        Self::with_backend(Self::default_backend())
    }

    /// The process's console device: the console table, on the first
    /// Vulkan 1.3 GPU (or GPU-less, when none).
    pub fn new_console() -> *mut Self {
        Self::console_with_backend(Self::default_backend())
    }

    /// The GPU backend a new device runs on (`None`: no usable GPU).
    #[allow(clippy::arc_with_non_send_sync)]
    fn default_backend() -> Option<Arc<Backend>> {
        crate::crash::install_gpu_fault_callback();
        let config = crate::config::runtime();
        crate::thunks::shared_gpu_and_uma().map(|(runner, uma)| {
            // Untranslatable game addresses go here, not to the GPU raw.
            if runner.ensure_null_buffer().is_none() {
                crate::crash::log_line(
                    "null buffer could not be made: bad addresses reach the GPU raw",
                );
            }
            let budget = runner_budget(&runner);
            let mut textures = TextureCache::new();
            let residency_budget = if let Some(preset) = config.vram_budget_gib {
                let total = (u64::from(preset) << 30).min(budget);
                let texture_budget = total / 4 * 3;
                textures.configure_eviction(30, texture_budget, texture_budget / 4 * 3);
                total
            } else {
                budget
            };
            let precompiler = crate::pipeline_cache::background_warmup_enabled()
                .then(|| crate::pipeline_warm::Precompiler::spawn(&runner))
                .flatten();
            let late_wb = textures.late_wb_counter();
            let backend = Arc::new(Backend {
                runner,
                uma,
                late_wb,
                pipelines: Arc::new(Mutex::new(crate::d3d12x::PipelineMap::default())),
                textures: Arc::new(Mutex::new(textures)),
                replay_guard: Arc::new(Mutex::new(())),
                residency: Arc::new(Mutex::new(strata_gpu::residency::ResidencyManager::new(
                    residency_budget,
                ))),
                precompiler,
                pipeline_keys: Mutex::new(HashMap::new()),
                shader_bytes: Mutex::new(HashMap::new()),
            });
            crate::pipeline_cache::register(&backend);
            backend
        })
    }

    /// A device without a GPU: objects work, lists record, nothing executes.
    pub fn new_headless() -> *mut Self {
        Self::with_backend(None)
    }

    pub fn with_backend(backend: Option<Arc<Backend>>) -> *mut Self {
        Com::boxed(
            &DEVICE_VTABLE,
            std::ptr::null_mut(),
            DeviceInner { backend },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The compute queue's list, submitted first, waits for a value the
    /// graphics queue's list writes after its own work: it must see that
    /// work, and its signal must come after it (the title's depth copy).
    #[test]
    fn a_list_waits_for_the_value_another_queue_writes_later() {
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
        // Title memory as the game has it: the card and the CPU share it.
        let va = uma
            .lock()
            .unwrap()
            .xmem_alloc_identity(&runner, 0, 65_536)
            .unwrap()
            .console_va;
        let textures = TextureCache::new();
        let backend = Arc::new(Backend {
            late_wb: textures.late_wb_counter(),
            runner: Arc::clone(&runner),
            uma: Arc::clone(&uma),
            pipelines: Arc::new(Mutex::new(crate::d3d12x::PipelineMap::default())),
            textures: Arc::new(Mutex::new(textures)),
            replay_guard: Arc::new(Mutex::new(())),
            residency: Arc::new(Mutex::new(strata_gpu::residency::ResidencyManager::new(
                1 << 30,
            ))),
            precompiler: None,
            pipeline_keys: Mutex::new(HashMap::new()),
            shader_bytes: Mutex::new(HashMap::new()),
        });
        let dev = Com::<DeviceInner>::with_backend(Some(backend)).cast::<c_void>();
        let queue = |list_type| {
            let desc = D3D12CommandQueueDesc {
                list_type,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            Com::<QueueInner>::new_boxed(desc, dev).cast::<c_void>()
        };
        let list = |cmds: Vec<ThinCommand>| {
            let l = Com::<CommandListInner>::new_boxed(0, dev).cast::<c_void>();
            let thin = unsafe { inner::<CommandListInner>(l) }.unwrap();
            for c in cmds {
                thin.thin.lock().unwrap().push(c);
            }
            l
        };
        let fill = |va, value| ThinCommand::FillMemory {
            va,
            len: 64,
            pattern: [value; 4],
            dwords: 1,
        };
        let label = |va, value| ThinCommand::FillMemory {
            va,
            len: 4,
            pattern: [value; 4],
            dwords: 1,
        };
        let (graphics, compute) = (queue(0), queue(2));
        let fence = Com::<FenceInner>::new_boxed_with_device(0, dev).cast::<c_void>();
        for frame in 1..=3u32 {
            let copy = list(vec![
                ThinCommand::WaitValue {
                    va: va + 0x1000,
                    cmp: 2,
                    reference: u64::from(frame),
                    mask: 0xffff_ffff,
                    wide: false,
                },
                ThinCommand::CopyMemory {
                    dst: va + 0x2000,
                    src: va,
                    len: 64,
                },
            ]);
            let draw = list(vec![fill(va, frame * 7), label(va + 0x1000, frame)]);
            let done = || {
                unsafe { inner::<FenceInner>(fence) }
                    .unwrap()
                    .progress
                    .value
                    .load(Ordering::Acquire)
            };
            unsafe {
                q_execute_command_lists(compute, 1, &copy);
                assert_eq!(q_signal(compute, fence, u64::from(frame)), S_OK);
                std::thread::sleep(std::time::Duration::from_millis(5));
                assert_eq!(
                    done(),
                    u64::from(frame - 1),
                    "signalled before the wait was met"
                );
                q_execute_command_lists(graphics, 1, &draw);
            }
            let started = std::time::Instant::now();
            while done() < u64::from(frame) {
                assert!(started.elapsed().as_secs() < 10, "never signalled");
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            let engine = unsafe {
                &*inner::<QueueInner>(compute)
                    .unwrap()
                    .engine
                    .as_ref()
                    .unwrap()
                    .0
            };
            assert_eq!(
                engine.read_label(va + 0x2000, false),
                Some(u64::from(frame * 7))
            );
        }
    }

    #[test]
    fn query_heap_types_strides_and_bounds_are_checked() {
        assert_eq!(
            (
                query_heap_stride(0),
                query_heap_stride(1),
                query_heap_stride(2),
                query_heap_stride(3)
            ),
            (Some(8), Some(8), Some(88), Some(16))
        );
        assert_eq!(query_heap_stride(4), None);
        let mem = Block {
            console_va: 0,
            host: 0,
            gpu_va: 0x1000,
            size: 176,
            owned: false,
            uma: false,
        };
        let h = QueryHeapInner {
            desc: QueryHeapDesc {
                query_type: 2,
                count: 2,
                node_mask: 0,
            },
            mem,
            stride: 88,
            _owned: Owned::block(std::ptr::null_mut(), mem),
        };
        assert_eq!(query_range_address(&h, 3, 1, 1), Some((0x1058, 88)));
        assert_eq!(query_range_address(&h, 3, 1, 2), None);
        assert_eq!(query_range_address(&h, 3, u32::MAX, 2), None);
        assert_eq!(query_range_address(&h, 2, 0, 1), None);
        assert_eq!(query_range_address(&h, 3, 0, 0), None);
    }

    #[test]
    fn pipeline_library_rejects_invalid_blob_and_unsupported_stream() {
        let mut out = std::ptr::dangling_mut::<c_void>();
        let invalid = b"not a library";
        assert_eq!(
            unsafe {
                dev_create_pipeline_library(
                    std::ptr::null_mut(),
                    invalid.as_ptr().cast(),
                    invalid.len(),
                    std::ptr::null(),
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());
        out = std::ptr::dangling_mut::<c_void>();
        assert_eq!(
            unsafe {
                dev_create_pipeline_library(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    1,
                    std::ptr::null(),
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());
        out = std::ptr::dangling_mut::<c_void>();
        assert_eq!(
            unsafe {
                dev_create_pipeline_library(
                    std::ptr::null_mut(),
                    std::ptr::dangling::<c_void>(),
                    (isize::MAX as usize) + 1,
                    std::ptr::null(),
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());
        out = std::ptr::dangling_mut::<c_void>();
        assert_eq!(
            unsafe {
                plib_load_stream(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());
        assert_eq!(
            unsafe {
                plib_load_stream(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            E_INVALIDARG
        );
    }

    #[cfg(windows)]
    static TEST_MULTI_FENCE_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(windows)]
    #[test]
    fn multiple_fence_events_wait_for_the_selected_targets() {
        let _serial = TEST_MULTI_FENCE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe extern "system" {
            fn CreateEventW(
                attributes: *const c_void,
                manual: i32,
                initial: i32,
                name: *const u16,
            ) -> *mut c_void;
            fn WaitForSingleObject(event: *mut c_void, milliseconds: u32) -> u32;
        }
        unsafe {
            let device = StandardDevice::new_headless().cast::<c_void>();
            let first = StandardFence::new_boxed_with_device(0, device).cast::<c_void>();
            let second = StandardFence::new_boxed_with_device(0, device).cast::<c_void>();
            let event = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            assert!(!event.is_null());
            let register: unsafe extern "win64" fn(
                *mut c_void,
                *const *mut c_void,
                *const u64,
                u32,
                u32,
                *mut c_void,
            ) -> i32 = f(device, DEVICE_SLOT_SET_EVENT_ON_MULTIPLE_FENCE_COMPLETION);
            let fences = [first, second];
            assert_eq!(
                register(device, fences.as_ptr(), [1, 1].as_ptr(), 2, 0, event),
                S_OK
            );
            assert_eq!(fence_signal(first, 1), S_OK);
            assert_eq!(WaitForSingleObject(event, 20), 0x102);
            assert_eq!(fence_signal(second, 1), S_OK);
            assert_eq!(WaitForSingleObject(event, 1000), 0);

            assert_eq!(
                register(device, fences.as_ptr(), [2, 2].as_ptr(), 2, 1, event),
                S_OK
            );
            release(first);
            assert_eq!(fence_signal(second, 2), S_OK);
            release(second);
            assert_eq!(WaitForSingleObject(event, 1000), 0);
            CloseHandle(event);
            release(device);
        }
    }

    #[cfg(windows)]
    #[test]
    fn multi_fence_hub_never_loses_concurrent_signal_wakeup() {
        let _serial = TEST_MULTI_FENCE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe extern "system" {
            fn CreateEventW(
                attributes: *const c_void,
                manual: i32,
                initial: i32,
                name: *const u16,
            ) -> *mut c_void;
            fn WaitForSingleObject(event: *mut c_void, milliseconds: u32) -> u32;
        }
        let device = StandardDevice::new_headless().cast::<c_void>();
        for iter in 1..=200u64 {
            unsafe {
                let fence = StandardFence::new_boxed_with_device(0, device).cast::<c_void>();
                let event = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
                assert!(!event.is_null());
                let fence_addr = fence as usize;
                let barrier = Arc::new(std::sync::Barrier::new(2));
                let b2 = Arc::clone(&barrier);
                let signaler = std::thread::spawn(move || {
                    b2.wait();
                    assert_eq!(fence_signal(fence_addr as *mut c_void, iter), S_OK);
                });
                let fences = [fence];
                let values = [iter];
                barrier.wait();
                assert_eq!(
                    dev_set_event_on_multiple_fence_completion(
                        device,
                        fences.as_ptr(),
                        values.as_ptr(),
                        1,
                        0,
                        event,
                    ),
                    S_OK
                );
                assert_eq!(
                    WaitForSingleObject(event, 2000),
                    0,
                    "lost wakeup on iteration {iter}"
                );
                signaler.join().unwrap();
                CloseHandle(event);
                release(fence);
            }
        }
        unsafe { release(device) };
    }

    #[cfg(windows)]
    #[test]
    fn multi_fence_hub_wakes_parked_waiter_on_device_lost() {
        let _serial = TEST_MULTI_FENCE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct ResetLost;
        impl Drop for ResetLost {
            fn drop(&mut self) {
                TEST_MULTI_FENCE_DEVICE_LOST.store(false, Ordering::SeqCst);
            }
        }
        let _reset = ResetLost;
        unsafe extern "system" {
            fn CreateEventW(
                attributes: *const c_void,
                manual: i32,
                initial: i32,
                name: *const u16,
            ) -> *mut c_void;
            fn WaitForSingleObject(event: *mut c_void, milliseconds: u32) -> u32;
        }
        unsafe {
            let device = StandardDevice::new_headless().cast::<c_void>();
            let fence = StandardFence::new_boxed_with_device(0, device).cast::<c_void>();
            let event = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            assert!(!event.is_null());
            let fences = [fence];
            let values = [99u64];
            assert_eq!(
                dev_set_event_on_multiple_fence_completion(
                    device,
                    fences.as_ptr(),
                    values.as_ptr(),
                    1,
                    0,
                    event,
                ),
                S_OK
            );
            assert_eq!(WaitForSingleObject(event, 20), 0x102);
            TEST_MULTI_FENCE_DEVICE_LOST.store(true, Ordering::SeqCst);
            notify_device_lost();
            assert_eq!(
                WaitForSingleObject(event, 2000),
                0,
                "parked waiter was not woken on device lost"
            );
            CloseHandle(event);
            release(fence);
            release(device);
        }
    }

    unsafe fn f<T: Copy>(p: *mut c_void, slot: usize) -> T {
        unsafe {
            let vt = *(p as *const *const VTableSlot);
            std::mem::transmute_copy(&(*vt.add(slot)).0)
        }
    }

    #[test]
    fn resource_tiling_unavailable_writes_only_the_packed_mip_abi_size() {
        #[repr(C)]
        struct Output {
            packed: PackedMipInfo,
            sentinel: [u32; 2],
        }
        let mut output = Output {
            packed: PackedMipInfo {
                standard_mips: 3,
                packed_mips: 2,
                packed_tiles: 1,
                first_tile: 4,
            },
            sentinel: [0xdead_beef, 0xfeed_face],
        };
        assert_eq!(std::mem::size_of::<PackedMipInfo>(), 12);
        assert_eq!(std::mem::size_of::<SubresourceTiling>(), 12);
        let null = std::ptr::null_mut();
        unsafe {
            dev_get_resource_tiling(
                null,
                null,
                std::ptr::null_mut(),
                &mut output.packed,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            );
        }
        assert_eq!(output.sentinel, [0xdead_beef, 0xfeed_face]);
        assert_eq!(output.packed.standard_mips, 0);
        assert_eq!(output.packed.packed_tiles, 0);
    }

    #[test]
    fn a_headless_device_makes_every_object_and_records_lists() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            let get_nodes: unsafe extern "win64" fn(*mut c_void) -> u32 =
                f(dev, DEVICE_SLOT_GET_NODE_COUNT);
            assert_eq!(get_nodes(dev), 1);
            let inc: unsafe extern "win64" fn(*mut c_void, u32) -> u32 =
                f(dev, DEVICE_SLOT_GET_DESCRIPTOR_HANDLE_INC);
            assert_eq!((inc(dev, 0), inc(dev, 1)), (32, 16));

            // Fence: events, signal, private data.
            let create_fence: unsafe extern "win64" fn(
                *mut c_void,
                u64,
                u32,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(dev, DEVICE_SLOT_CREATE_FENCE);
            let mut fence = std::ptr::null_mut();
            assert_eq!(create_fence(dev, 10, 0, std::ptr::null(), &mut fence), S_OK);
            let completed: unsafe extern "win64" fn(*mut c_void) -> u64 =
                f(fence, FENCE_SLOT_GET_COMPLETED_VALUE);
            assert_eq!(completed(fence), 10);
            let guid = [0x11u8; 16];
            let set_pd: unsafe extern "win64" fn(
                *mut c_void,
                *const [u8; 16],
                u32,
                *const c_void,
            ) -> i32 = f(fence, SLOT_SET_PRIVATE_DATA);
            let get_pd: unsafe extern "win64" fn(
                *mut c_void,
                *const [u8; 16],
                *mut u32,
                *mut c_void,
            ) -> i32 = f(fence, SLOT_GET_PRIVATE_DATA);
            assert_eq!(
                set_pd(fence, &guid, 4, [1u8, 2, 3, 4].as_ptr().cast()),
                S_OK
            );
            let (mut buf, mut sz) = ([0u8; 4], 4u32);
            assert_eq!(get_pd(fence, &guid, &mut sz, buf.as_mut_ptr().cast()), S_OK);
            assert_eq!(buf, [1, 2, 3, 4]);

            // Queue signal.
            let create_q: unsafe extern "win64" fn(
                *mut c_void,
                *const D3D12CommandQueueDesc,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMAND_QUEUE);
            let mut q = std::ptr::null_mut();
            assert_eq!(
                create_q(
                    dev,
                    &D3D12CommandQueueDesc::default(),
                    std::ptr::null(),
                    &mut q
                ),
                S_OK
            );
            let signal: unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> i32 =
                f(q, QUEUE_SLOT_SIGNAL);
            assert_eq!(signal(q, fence, 42), S_OK);
            assert_eq!(completed(fence), 42);

            // A 2D texture: SRV written into a descriptor heap as a T#.
            let create_heap: unsafe extern "win64" fn(
                *mut c_void,
                *const DescriptorHeapDesc,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(dev, DEVICE_SLOT_CREATE_DESCRIPTOR_HEAP);
            let mut heap = std::ptr::null_mut();
            let hd = DescriptorHeapDesc {
                heap_type: 0,
                num_descriptors: 4,
                flags: 1,
                node_mask: 0,
            };
            assert_eq!(create_heap(dev, &hd, std::ptr::null(), &mut heap), S_OK);
            let cpu_start: unsafe extern "win64" fn(*mut c_void, *mut u64) -> *mut u64 = f(heap, 9);
            let mut cpu = 0u64;
            cpu_start(heap, &mut cpu);
            assert_ne!(cpu, 0);

            let create_res: unsafe extern "win64" fn(
                *mut c_void,
                *const HeapProperties,
                u32,
                *const ResourceDesc,
                u32,
                *const c_void,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMITTED_RESOURCE);
            let tex_desc = ResourceDesc {
                dimension: DIMENSION_TEXTURE2D,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_count: 1,
                ..Default::default()
            };
            let mut tex = std::ptr::null_mut();
            assert_eq!(
                create_res(
                    dev,
                    &HeapProperties::default(),
                    0,
                    &tex_desc,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut tex
                ),
                S_OK
            );
            let create_srv: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                *const ShaderResourceViewDesc,
                u64,
            ) = f(dev, DEVICE_SLOT_CREATE_SRV);
            create_srv(dev, tex, std::ptr::null(), cpu);
            let t = std::ptr::read_unaligned(cpu as *const [u32; 8]);
            let d = strata_shader::descriptor::ImageDescriptor::decode(t);
            assert_eq!((d.width, d.height, d.format), (64, 64, 56));
            let va: unsafe extern "win64" fn(*mut c_void) -> u64 = f(tex, RESOURCE_SLOT_GET_GPU_VA);
            assert_eq!(d.base_address, va(tex));

            // A list records state, clears and draws; ExecuteCommandLists counts it.
            let create_cl: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                u32,
                *mut c_void,
                *mut c_void,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMAND_LIST);
            let mut list = std::ptr::null_mut();
            assert_eq!(
                create_cl(
                    dev,
                    0,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut list
                ),
                S_OK
            );
            let vp = Viewport {
                width: 64.0,
                height: 64.0,
                max_depth: 1.0,
                ..Default::default()
            };
            let set_vp: unsafe extern "win64" fn(*mut c_void, u32, *const Viewport) =
                f(list, CMDLIST_SLOT_RS_SET_VIEWPORTS);
            set_vp(list, 1, &vp);
            let clear_rtv: unsafe extern "win64" fn(
                *mut c_void,
                u64,
                *const f32,
                u32,
                *const Rect,
            ) = f(list, CMDLIST_SLOT_CLEAR_RENDER_TARGET_VIEW);
            clear_rtv(
                list,
                cpu,
                [1.0f32, 0.0, 0.0, 1.0].as_ptr(),
                0,
                std::ptr::null(),
            );
            let draw: unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32) =
                f(list, CMDLIST_SLOT_DRAW_INSTANCED);
            draw(list, 3, 1, 0, 0);
            let close: unsafe extern "win64" fn(*mut c_void) -> i32 = f(list, CMDLIST_SLOT_CLOSE);
            assert_eq!(close(list), S_OK);
            let cmds = (*(list as *const StandardCommandList))
                .inner
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .commands()
                .to_vec();
            assert!(matches!(cmds[0], ThinCommand::SetViewport(_)));
            assert!(matches!(cmds[1], ThinCommand::ClearImage { .. }));
            assert!(cmds.iter().any(|c| matches!(
                c,
                ThinCommand::DrawInstanced {
                    vertex_count: 3,
                    ..
                }
            )));
            let exec: unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void) =
                f(q, QUEUE_SLOT_EXECUTE_COMMAND_LISTS);
            exec(q, 1, &list);
            assert_eq!(
                (*(q as *const StandardCommandQueue))
                    .inner
                    .executed_lists
                    .load(Ordering::Relaxed),
                1
            );

            // Feature support answers the feature-level query.
            let check: unsafe extern "win64" fn(*mut c_void, u32, *mut u8, u32) -> i32 =
                f(dev, DEVICE_SLOT_CHECK_FEATURE_SUPPORT);
            let levels = [0xb000u32, 0xc000, 0xc100];
            let mut fl = [0u8; 24];
            (fl.as_mut_ptr() as *mut u32).write_unaligned(3);
            (fl.as_mut_ptr().add(8) as *mut *const u32).write_unaligned(levels.as_ptr());
            assert_eq!(check(dev, 2, fl.as_mut_ptr(), 24), S_OK);
            assert_eq!((fl.as_ptr().add(16) as *const u32).read_unaligned(), 0xc100);

            for o in [list, tex, heap, q, fence] {
                release(o);
            }
            let rel: unsafe extern "win64" fn(*mut c_void) -> u32 = f(dev, SLOT_RELEASE);
            assert_eq!(rel(dev), 0);
        }
    }

    #[test]
    fn root_parameters_land_in_the_user_sgprs_the_layout_assigns() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            // Constants(2 dwords) + table: SGPRs 0-1 and 2-3.
            #[repr(C)]
            struct Param {
                ty: u32,
                pad: u32,
                a: u64,
                b: u64,
                vis: u32,
                pad2: u32,
            }
            let range = [0u32, 4, 0, 0, 0];
            let params = [
                Param {
                    ty: 1,
                    pad: 0,
                    a: 0,
                    b: 2,
                    vis: 0,
                    pad2: 0,
                },
                Param {
                    ty: 0,
                    pad: 0,
                    a: 1,
                    b: range.as_ptr() as u64,
                    vis: 0,
                    pad2: 0,
                },
            ];
            let desc: [u64; 5] = [2, params.as_ptr() as u64, 0, 0, 0];
            let blob = serialize_root_signature(desc.as_ptr() as *const u8, 1);
            let create_rs: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                *const u8,
                usize,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(dev, DEVICE_SLOT_CREATE_ROOT_SIGNATURE);
            let mut rs = std::ptr::null_mut();
            assert_eq!(
                create_rs(dev, 0, blob.as_ptr(), blob.len(), std::ptr::null(), &mut rs),
                S_OK
            );

            let list = StandardCommandList::new_boxed(0, dev) as *mut c_void;
            let set_rs: unsafe extern "win64" fn(*mut c_void, *mut c_void) =
                f(list, CMDLIST_SLOT_SET_GRAPHICS_ROOT_SIGNATURE);
            let set_c: unsafe extern "win64" fn(*mut c_void, u32, u32, *const u32, u32) =
                f(list, CMDLIST_SLOT_SET_GRAPHICS_ROOT_32BIT_CONSTANTS);
            let set_t: unsafe extern "win64" fn(*mut c_void, u32, u64) =
                f(list, CMDLIST_SLOT_SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE);
            let draw: unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32) =
                f(list, CMDLIST_SLOT_DRAW_INSTANCED);
            set_rs(list, rs);
            set_c(list, 0, 2, [7u32, 8].as_ptr(), 0);
            set_t(list, 1, 0x1234_5678_9abc);
            draw(list, 3, 1, 0, 0);
            let cmds = (*(list as *const StandardCommandList))
                .inner
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .commands()
                .to_vec();
            let pushed = cmds
                .iter()
                .find_map(|c| match c {
                    ThinCommand::PushUserSgprs {
                        offset_dw: 0,
                        values,
                    } => Some(values.clone()),
                    _ => None,
                })
                .unwrap();
            assert_eq!(&pushed[..4], &[7, 8, 0x5678_9abc, 0x1234]);
            release(list);
            release(rs);
            release(dev);
        }
    }

    #[test]
    fn a_pso_stream_parses_into_graphics_state() {
        // Topology (type 14) = LINE (2), DSV format (16) = D32_FLOAT (40).
        let mut s = Vec::new();
        for (ty, v) in [(14u32, 2u32), (16, 40)] {
            s.extend_from_slice(&ty.to_le_bytes());
            s.extend_from_slice(&v.to_le_bytes());
        }
        match parse_pso_stream(&s) {
            Some(PsoStream::Graphics(d, None, None, x)) => {
                assert_eq!(d.primitive_topology_type, 2);
                assert_eq!(d.dsv_format, 40);
                let st = pso_state(&d, &x);
                assert_eq!(st.topology, ash::vk::PrimitiveTopology::LINE_LIST);
                assert_eq!(st.depth_format, Some(ash::vk::Format::D32_SFLOAT));
            }
            _ => panic!("expected a graphics stream"),
        }
    }

    /// Appends one subobject as the console lays it out: type, then the
    /// value at its alignment, the whole padded to 8 bytes.
    fn push_sub(s: &mut Vec<u8>, kind: u32, value: &[u8]) {
        let (size, align) = pso_sub::shape(kind).expect("known subobject");
        assert_eq!(value.len(), size);
        s.extend_from_slice(&kind.to_le_bytes());
        while s.len() % align != 0 {
            s.push(0);
        }
        s.extend_from_slice(value);
        while s.len() % 8 != 0 {
            s.push(0);
        }
    }

    fn dwords(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn graphics(s: &[u8]) -> (Box<GraphicsPipelineStateDesc>, PsoExtras) {
        match parse_pso_stream_checked(s) {
            Ok(PsoStream::Graphics(d, _, _, x)) => (d, x),
            Ok(PsoStream::Compute { .. }) => panic!("expected a graphics stream"),
            Err(why) => panic!("refused: {why}"),
        }
    }

    #[test]
    fn a_stream_without_depth_stencil_keeps_the_pc_stencil_defaults() {
        let mut s = Vec::new();
        push_sub(&mut s, pso_sub::DEPTH_STENCIL_FORMAT, &dwords(&[20]));
        let (d, x) = graphics(&s);
        let st = pso_state(&d, &x);
        assert!(!st.stencil_test_enable);
        for f in [st.stencil_front, st.stencil_back] {
            assert_eq!(f.compare_op, ash::vk::CompareOp::ALWAYS);
            assert_eq!(f.pass_op, ash::vk::StencilOp::KEEP);
            assert_eq!(f.fail_op, ash::vk::StencilOp::KEEP);
            assert_eq!((f.compare_mask, f.write_mask), (0xff, 0xff));
        }
        assert_eq!(st.pso_depth_bounds, Some(false));
    }

    #[test]
    fn depth_stencil2_gives_each_face_its_masks_and_the_bounds_test() {
        // Depth on, write all, GREATER_EQUAL; stencil on; front REPLACE on
        // pass with EQUAL, masks 0x0f/0xf0; back INVERT with ALWAYS, masks
        // 0x33/0x44; depth bounds on.
        let mut v = dwords(&[1, 1, 7, 1, 1, 1, 3, 3]);
        v.extend_from_slice(&[0x0f, 0xf0, 0, 0]);
        v.extend(dwords(&[6, 6, 6, 8]));
        v.extend_from_slice(&[0x33, 0x44, 0, 0]);
        v.extend(dwords(&[1]));
        let mut s = Vec::new();
        push_sub(&mut s, pso_sub::DEPTH_STENCIL2, &v);
        let (d, x) = graphics(&s);
        assert_eq!(x.back_masks, Some((0x33, 0x44)));
        assert!(x.depth_bounds);
        let st = pso_state(&d, &x);
        assert!(st.stencil_test_enable);
        assert_eq!(st.depth_compare_op, ash::vk::CompareOp::GREATER_OR_EQUAL);
        assert_eq!(st.stencil_front.pass_op, ash::vk::StencilOp::REPLACE);
        assert_eq!(st.stencil_front.compare_op, ash::vk::CompareOp::EQUAL);
        assert_eq!(
            (st.stencil_front.compare_mask, st.stencil_front.write_mask),
            (0x0f, 0xf0)
        );
        assert_eq!(st.stencil_back.pass_op, ash::vk::StencilOp::INVERT);
        assert_eq!(
            (st.stencil_back.compare_mask, st.stencil_back.write_mask),
            (0x33, 0x44)
        );
        assert_eq!(st.pso_depth_bounds, Some(true));
    }

    #[test]
    fn a_mesh_stream_with_console_options_and_limits_parses() {
        let mut ds = dwords(&[1, 1, 7, 1, 1, 1, 3, 3, 6, 6, 6, 8]);
        ds.splice(16..16, [0xffu8, 0xff, 0, 0]);
        ds.truncate(52);
        ds.extend(dwords(&[1]));
        let mut opts = vec![0u8; 24];
        opts[0] = 1; // BackFaceDisable
        opts[4] = 1; // DepthBoundsDisable
        opts[18] = 0x80; // a stencil test reference byte
        let mut s = Vec::new();
        push_sub(&mut s, pso_sub::MS, &[0; 16]);
        push_sub(&mut s, pso_sub::DEPTH_STENCIL1, &ds);
        push_sub(&mut s, pso_sub::DEPTH_STENCIL_OPTIONS, &opts);
        push_sub(&mut s, pso_sub::GRAPHICS_SHADER_LIMITS, &[0; 60]);
        push_sub(&mut s, pso_sub::PIXEL_SHADER_OPTIONS, &[0; 32]);
        push_sub(&mut s, pso_sub::DEPTH_STENCIL_FORMAT, &dwords(&[20]));
        let (d, x) = graphics(&s);
        assert!(
            !x.depth_bounds,
            "DepthBoundsDisable wins over DEPTH_STENCIL1"
        );
        assert_eq!(x.back_masks, None);
        assert_eq!(x.stencil_refs, Some([0x80, 0, 0, 0]));
        assert_eq!(d.depth_stencil.back.pass_op, d.depth_stencil.front.pass_op);
        assert_eq!(d.dsv_format, 20);
    }

    #[test]
    fn rasterizer1_keeps_its_float_depth_bias() {
        let mut v = dwords(&[3, 1, 1]);
        v.extend(dwords(&[
            (-1.5f32).to_bits(),
            0,
            2.0f32.to_bits(),
            1,
            0,
            0,
            0,
            0,
        ]));
        let mut s = Vec::new();
        push_sub(&mut s, pso_sub::RASTERIZER1, &v);
        let (d, x) = graphics(&s);
        assert_eq!(x.depth_bias, Some(-1.5));
        let st = pso_state(&d, &x);
        assert!(st.depth_bias_enable);
        assert_eq!(st.depth_bias_constant, -1.5);
        assert_eq!(st.cull_mode, ash::vk::CullModeFlags::NONE);
    }

    #[test]
    fn unknown_or_cut_streams_are_refused_with_a_reason() {
        let mut s = Vec::new();
        s.extend(dwords(&[0x30, 0]));
        assert!(
            parse_pso_stream_checked(&s)
                .err()
                .unwrap_or_default()
                .contains("0x30")
        );
        let mut s = Vec::new();
        s.extend(dwords(&[pso_sub::BLEND, 0]));
        assert!(
            parse_pso_stream_checked(&s)
                .err()
                .unwrap_or_default()
                .contains("ends inside")
        );
    }

    #[test]
    fn console_stencil_ops_become_keep() {
        assert_eq!(vk_stencil_op(3), ash::vk::StencilOp::REPLACE.as_raw());
        assert_eq!(
            vk_stencil_op(8),
            ash::vk::StencilOp::DECREMENT_AND_WRAP.as_raw()
        );
        assert_eq!(vk_stencil_op(9), ash::vk::StencilOp::KEEP.as_raw());
    }

    #[test]
    fn upload_arena_reuses_blocks_only_after_three_recordings() {
        let mut buf = vec![0u8; 2 * UPLOAD_BLOCK + 64];
        let base = buf.as_mut_ptr() as usize;
        let mut a = UploadArena::default();
        a.free.push((base, UPLOAD_BLOCK + 32));
        let p = a.take(100, 256).expect("from the free block");
        assert_eq!(p % 256, 0);
        let q = a.take(8, 16).unwrap();
        assert!(q >= p + 100);
        for _ in 0..UPLOAD_KEEP_RECORDINGS {
            a.next_recording();
            assert!(a.free.is_empty(), "still possibly in use by the GPU");
        }
        a.next_recording();
        assert_eq!(a.free.len(), 1);
        // Not freed through XMem: the test owns the memory.
        a.free.clear();
        drop(buf);
    }

    /// A title's inlined fast path writes through `+0x18` (bounded by
    /// `+0x28..+0x30`) without corrupting the object, and its commands
    /// land in order with the vtable calls around them.
    #[test]
    fn inline_writes_at_0x18_interleave_with_vtable_calls() {
        use crate::console_list::{
            PKT3_DISPATCH_DIRECT, PKT3_DRAW_INDEX_AUTO, PKT3_DRAW_INDEX_INDIRECT, PKT3_INDEX_BASE,
            PKT3_INDEX_BUFFER_SIZE, PKT3_INDEX_TYPE, PKT3_SET_BASE, pkt3,
        };
        unsafe {
            let list_ptr = StandardCommandList::new_boxed(0, std::ptr::null_mut());
            StandardCommandList::attach_inline_for_test(list_ptr);
            let list = list_ptr as *mut c_void;
            let obj = list as *mut u8;
            let slot = |off: usize| obj.add(off) as *mut *mut u32;
            let (start, end) = (*slot(0x28), *slot(0x30));
            assert!(!start.is_null() && end > start);
            assert_eq!(*slot(0x18), start, "an empty stream");
            let title_write = |words: &[u32]| {
                let cur = *slot(0x18);
                assert!(cur.add(words.len()) <= *slot(0x30));
                cur.copy_from_nonoverlapping(words.as_ptr(), words.len());
                *slot(0x18) = cur.add(words.len());
            };
            let dispatch: unsafe extern "win64" fn(*mut c_void, u32, u32, u32) =
                f(list, CMDLIST_SLOT_DISPATCH);
            let close: unsafe extern "win64" fn(*mut c_void) -> i32 = f(list, CMDLIST_SLOT_CLOSE);
            let reset: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> i32 =
                f(list, CMDLIST_SLOT_RESET);

            title_write(&[pkt3(PKT3_DRAW_INDEX_AUTO, 2), 3, 2]);
            dispatch(list, 7, 1, 1);
            title_write(&[pkt3(PKT3_DISPATCH_DIRECT, 4), 2, 1, 1, 1]);
            title_write(&[
                pkt3(PKT3_INDEX_TYPE, 1),
                2,
                pkt3(PKT3_INDEX_BASE, 2),
                0x1000,
                1,
                pkt3(PKT3_INDEX_BUFFER_SIZE, 1),
                300,
                pkt3(PKT3_SET_BASE, 3),
                1,
                0x8000,
                0,
                pkt3(PKT3_DRAW_INDEX_INDIRECT, 4),
                0x40,
                0,
                0,
                0,
            ]);
            assert_eq!(close(list), S_OK);

            // The object's own state survived the inline writes.
            let l = &(*(list as *const StandardCommandList)).inner;
            assert!(l.closed.load(Ordering::Acquire));
            let shape: Vec<_> = l
                .thin
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .commands()
                .iter()
                .filter_map(|c| match c {
                    ThinCommand::DrawInstanced { vertex_count, .. } => {
                        Some(("draw", *vertex_count))
                    }
                    ThinCommand::Dispatch { x, .. } => Some(("dispatch", *x)),
                    ThinCommand::SetIndexBuffer8 { va, size } => {
                        assert_eq!(*va, 0x1_0000_1000);
                        Some(("index", *size))
                    }
                    ThinCommand::ExecuteIndirect {
                        layout,
                        max_count,
                        args_va,
                        count_va,
                    } => {
                        assert_eq!(layout.args, [IndirectArg::DrawIndexed]);
                        assert_eq!(layout.stride, 20);
                        assert_eq!((*max_count, *count_va), (1, 0));
                        Some(("indexed indirect", *args_va as u32))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                shape,
                [
                    ("draw", 3),
                    ("dispatch", 7),
                    ("dispatch", 2),
                    ("index", 300),
                    ("indexed indirect", 0x8040)
                ]
            );

            assert_eq!(
                reset(list, std::ptr::null_mut(), std::ptr::null_mut()),
                S_OK
            );
            assert_eq!(*slot(0x18), start, "Reset rewinds the inline cursor");
            assert!(
                l.thin
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .commands()
                    .is_empty()
            );
            com_release(list);
        }
    }

    #[test]
    fn command_list_console_layout_routes_to_vtable_and_protects_com_base() {
        unsafe {
            let dev = StandardDevice::new_headless() as *mut c_void;
            let list_ptr = StandardCommandList::new_boxed(2, dev);
            let list = list_ptr as *mut c_void;
            let obj = list as *mut u8;

            assert_eq!(
                *(obj.add(0x10) as *const u32),
                2,
                "+0x10 must hold D3D12_COMMAND_LIST_TYPE"
            );
            for off in [0x18usize, 0x20, 0x28, 0x30] {
                assert_eq!(
                    *(obj.add(off) as *const u64),
                    0,
                    "inline put/limit slot +{off:#x} must stay zero so inlined code routes to vtable"
                );
            }

            let reset: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> i32 =
                f(list, CMDLIST_SLOT_RESET);
            assert_eq!(
                reset(list, std::ptr::null_mut(), std::ptr::null_mut()),
                S_OK
            );
            for off in [0x18usize, 0x20, 0x28, 0x30] {
                assert_eq!(
                    *(obj.add(off) as *const u64),
                    0,
                    "Reset must keep inline put/limit slot +{off:#x} zero"
                );
            }

            // Simulate the title's inlined SetPipelineState copying 32 bytes to +0x544..+0x564.
            let shadow = [0xDEAD_BEEFu32; 8];
            std::ptr::copy_nonoverlapping(
                shadow.as_ptr() as *const u8,
                obj.add(crate::console_list::CURRENT_PIPELINE),
                32,
            );
            assert_eq!(
                (*list_ptr).base.device,
                dev,
                "32-byte pipeline shadow at +0x544..+0x564 must not corrupt ComBase.device"
            );

            // ComBase.meta must remain uncorrupted and usable.
            let set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> i32 = f(list, 6);
            let wide: Vec<u16> = "compute_list\0".encode_utf16().collect();
            assert_eq!(set_name(list, wide.as_ptr()), S_OK);

            com_release(list);
            com_release(dev);
        }
    }

    #[test]
    fn queue_suspend_and_resume_x() {
        let q =
            Com::<QueueInner>::new_boxed(D3D12CommandQueueDesc::default(), std::ptr::null_mut());
        let raw = q as *mut c_void;
        unsafe {
            assert_eq!(QUEUE_SLOT_SUSPEND_X * 8, 0xb8);
            assert_eq!(QUEUE_SLOT_RESUME_X * 8, 0xc0);
            let vt = *(raw as *const *const *const c_void);
            let suspend: unsafe extern "win64" fn(*mut c_void, u32) -> i32 =
                std::mem::transmute(*vt.add(QUEUE_SLOT_SUSPEND_X));
            let resume: unsafe extern "win64" fn(*mut c_void) -> i32 =
                std::mem::transmute(*vt.add(QUEUE_SLOT_RESUME_X));
            assert!(!(*q).inner.suspended.load(Ordering::Acquire));
            assert_eq!(suspend(raw, 0), S_OK);
            assert!((*q).inner.suspended.load(Ordering::Acquire));
            assert_eq!(resume(raw), S_OK);
            assert!(!(*q).inner.suspended.load(Ordering::Acquire));
            com_release(raw);
        }
    }

    #[test]
    fn all_com_vtables_have_zero_stub_notimpl_and_open_existing_heap_works() {
        let notimpl = stub_notimpl as *const ();
        let tables: &[(&str, &[VTableSlot])] = &[
            ("DEVICE", &DEVICE_VTABLE),
            ("QUEUE", &QUEUE_VTABLE),
            ("CMDLIST", &CMDLIST_VTABLE),
            ("RESOURCE", &RESOURCE_VTABLE),
            ("FENCE", &FENCE_VTABLE),
            ("HEAP", &HEAP_VTABLE),
            ("DESCRIPTOR_HEAP", &DESCRIPTOR_HEAP_VTABLE),
            ("PIPELINE_STATE", &PIPELINE_STATE_VTABLE),
            ("ALLOCATOR", &ALLOCATOR_VTABLE),
            ("ROOT_SIGNATURE", &ROOT_SIGNATURE_VTABLE),
            ("QUERY_HEAP", &QUERY_HEAP_VTABLE),
            ("COMMAND_SIGNATURE", &COMMAND_SIGNATURE_VTABLE),
            ("PIPELINE_LIBRARY", &PIPELINE_LIBRARY_VTABLE),
            ("STATE_OBJECT", &STATE_OBJECT_VTABLE),
        ];
        for &(name, vt) in tables {
            for (idx, slot) in vt.iter().enumerate() {
                assert_ne!(
                    slot.0, notimpl,
                    "{name}_VTABLE slot {idx} is still stub_notimpl"
                );
            }
        }

        let dev = Com::<DeviceInner>::new_headless();
        let raw_dev = dev as *mut c_void;
        let mut backing = vec![0u8; 65_536];
        let mut heap = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                dev_open_existing_heap_from_address(
                    raw_dev,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut heap
                ),
                E_INVALIDARG
            );
            assert_eq!(
                dev_open_existing_heap_from_address(
                    raw_dev,
                    backing.as_mut_ptr().cast(),
                    std::ptr::null(),
                    &mut heap
                ),
                S_OK
            );
            assert!(!heap.is_null());
            let mut desc = HeapDesc::default();
            d3d_heap_get_desc(heap, &mut desc);
            assert_eq!(desc.alignment, 65_536);
            assert_eq!(desc.properties.heap_type, 4);
            com_release(heap);
            com_release(raw_dev);
        }
    }
}

#[cfg(test)]
mod abi_contract_tests {
    use super::*;

    unsafe fn f<T: Copy>(p: *mut c_void, slot: usize) -> T {
        unsafe {
            let vt = *(p as *const *const VTableSlot);
            std::mem::transmute_copy(&(*vt.add(slot)).0)
        }
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    unsafe fn committed(dev: *mut c_void, desc: &ResourceDesc) -> *mut c_void {
        let create: unsafe extern "win64" fn(
            *mut c_void,
            *const HeapProperties,
            u32,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = unsafe { f(dev, DEVICE_SLOT_CREATE_COMMITTED_RESOURCE) };
        let mut out = std::ptr::null_mut();
        let hr = unsafe {
            create(
                dev,
                &HeapProperties::default(),
                0,
                desc,
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut out,
            )
        };
        assert_eq!(hr, S_OK);
        out
    }

    fn texture(width: u64, height: u32, format: u32, samples: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: DIMENSION_TEXTURE2D,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: samples,
            ..Default::default()
        }
    }

    fn buffer(bytes: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: DIMENSION_BUFFER,
            width: bytes,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            ..Default::default()
        }
    }

    unsafe fn list(dev: *mut c_void) -> *mut c_void {
        let create: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = unsafe { f(dev, DEVICE_SLOT_CREATE_COMMAND_LIST) };
        let mut l = std::ptr::null_mut();
        let null = std::ptr::null_mut();
        assert_eq!(
            unsafe { create(dev, 0, 0, null, null, std::ptr::null(), &mut l) },
            S_OK
        );
        l
    }

    unsafe fn commands(l: *mut c_void) -> Vec<ThinCommand> {
        unsafe { &*(l as *const StandardCommandList) }
            .inner
            .thin
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands()
            .to_vec()
    }

    #[test]
    fn dispatch_x_keeps_thread_counts_for_the_executor() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            let l = list(dev);
            cl_dispatch_x(l, 1920, 1080, 1, 0x20);
            cl_dispatch_x(l, 4, 2, 1, 0);
            let dispatches: Vec<_> = commands(l)
                .into_iter()
                .filter_map(|c| match c {
                    ThinCommand::Dispatch {
                        x,
                        y,
                        z,
                        is_thread_count,
                    } => Some(([x, y, z], is_thread_count)),
                    _ => None,
                })
                .collect();
            assert_eq!(dispatches, [([1920, 1080, 1], true), ([4, 2, 1], false)]);
            com_release(l);
            com_release(dev);
        }
    }

    #[test]
    fn execute_indirect_recording_does_not_modify_draw_arguments() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            let buf = committed(dev, &buffer(32));
            let l = list(dev);
            let arg = IndirectArgumentDesc {
                arg_type: 0,
                u: [0; 3],
            };
            let desc = CommandSignatureDesc {
                byte_stride: 16,
                num_argument_descs: 1,
                argument_descs: &arg,
                node_mask: 0,
            };
            let mut sig = std::ptr::null_mut();
            assert_eq!(
                dev_create_command_signature(
                    dev,
                    &desc,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut sig,
                ),
                S_OK
            );
            let mem = &resource(buf).unwrap().mem;
            let ptr = (mem.host + 16) as *mut u32;
            let original = [u32::MAX, 1, 2, 3];
            std::ptr::copy_nonoverlapping(original.as_ptr(), ptr, original.len());
            cl_execute_indirect(l, sig, 1, buf, 16, std::ptr::null_mut(), 0);
            assert_eq!(std::slice::from_raw_parts(ptr, 4), original);
            assert!(commands(l).iter().any(|cmd| matches!(
                cmd,
                ThinCommand::ExecuteIndirect { args_va, max_count: 1, .. }
                    if *args_va == mem.gpu_va + 16
            )));
            for o in [sig, l, buf, dev] {
                com_release(o);
            }
        }
    }

    #[test]
    fn placed_footprints_and_source_boxes_are_bounded() {
        // 4 rows of 64 bytes, pitch 256, 2 slices: the last row needs only its bytes.
        assert_eq!(
            placed_footprint_span(64, 256, 4, 2),
            Some(256 * 4 + 256 * 3 + 64)
        );
        assert_eq!(
            placed_footprint_span(300, 256, 1, 1),
            None,
            "pitch below row bytes"
        );
        assert_eq!(placed_footprint_span(64, 256, 0, 1), None);
        assert_eq!(
            placed_footprint_span(64, u64::MAX, 2, u32::MAX),
            None,
            "overflow"
        );

        let b = |l, t, r, bo| Box3 {
            left: l,
            top: t,
            front: 0,
            right: r,
            bottom: bo,
            back: 1,
        };
        // BC (4x4 blocks) on a 10x10 texture = 3x3 blocks: an edge-ending box is fine.
        assert_eq!(
            copy_source_box(b(4, 0, 10, 8), 4, [3, 3, 1]),
            Some(([1, 0, 0], [2, 2, 1]))
        );
        assert_eq!(
            copy_source_box(b(2, 0, 8, 8), 4, [3, 3, 1]),
            None,
            "unaligned start"
        );
        assert_eq!(
            copy_source_box(b(0, 0, 6, 8), 4, [3, 3, 1]),
            None,
            "unaligned interior end"
        );
        assert_eq!(copy_source_box(b(5, 0, 5, 1), 1, [8, 8, 1]), None, "empty");
    }

    #[test]
    fn tile_shapes_and_regions_follow_the_d3d12_contract() {
        assert_eq!(standard_tile_shape(4, false), Some([128, 128, 1]));
        assert_eq!(standard_tile_shape(2, false), Some([256, 128, 1]));
        assert_eq!(standard_tile_shape(8, true), Some([32, 16, 16]));
        assert_eq!(standard_tile_shape(12, false), None);
        let grid = [4, 2, 1];
        // Linear regions wrap rows from a nonzero start.
        assert_eq!(
            copy_tile_coords([3, 0, 0], false, [0; 3], 3, grid),
            Ok(vec![[3, 0, 0], [0, 1, 0], [1, 1, 0]])
        );
        assert!(
            copy_tile_coords([3, 1, 0], false, [0; 3], 2, grid).is_err(),
            "runs past the subresource"
        );
        // Boxes must hold exactly NumTiles and stay inside.
        assert_eq!(
            copy_tile_coords([1, 0, 0], true, [2, 2, 1], 4, grid),
            Ok(vec![[1, 0, 0], [2, 0, 0], [1, 1, 0], [2, 1, 0]])
        );
        assert!(copy_tile_coords([1, 0, 0], true, [2, 2, 1], 3, grid).is_err());
        assert!(copy_tile_coords([3, 0, 0], true, [2, 1, 1], 2, grid).is_err());
        assert!(copy_tile_coords([4, 0, 0], false, [0; 3], 1, grid).is_err());
    }

    #[test]
    fn resolve_contract_checks_modes_samples_and_subresources() {
        let ms = texture(64, 64, 28, 4);
        let ss = texture(64, 64, 28, 1);
        assert_eq!(
            resolve_contract(&ss, 0, &ms, 0, RESOLVE_MODE_AVERAGE),
            Ok(())
        );
        assert!(resolve_contract(&ms, 0, &ms, 0, RESOLVE_MODE_AVERAGE).is_err());
        assert_eq!(
            resolve_contract(&ms, 0, &ms, 0, RESOLVE_MODE_DECOMPRESS),
            Ok(())
        );
        assert!(resolve_contract(&ss, 0, &ms, 0, RESOLVE_MODE_DECOMPRESS).is_err());
        assert!(
            resolve_contract(&ss, 1, &ms, 0, RESOLVE_MODE_AVERAGE).is_err(),
            "one subresource only"
        );
        assert!(
            resolve_contract(&ss, 0, &ms, 0, 4).is_err(),
            "sampler feedback"
        );
        assert!(resolve_contract(&buffer(256), 0, &ms, 0, 3).is_err());
    }

    #[test]
    fn viewport_lists_record_multi_viewport_entries() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        let a = Viewport {
            width: 8.0,
            height: 8.0,
            max_depth: 1.0,
            ..Default::default()
        };
        let b = Viewport { x: 8.0, ..a };
        unsafe {
            let list = Com::<CommandListInner>::new_boxed(0, dev) as *mut c_void;
            cl_rs_set_viewports(list, 2, [a, b].as_ptr());
            let cmds = Com::<CommandListInner>::from(list)
                .inner
                .thin
                .lock()
                .unwrap();
            assert!(
                matches!(cmds.commands().last(), Some(ThinCommand::SetViewports(vs)) if vs.len() == 2)
            );
            drop(cmds);
            com_release(list);
            com_release(dev);
        }
    }

    /// `AtomicCopyBufferUINT` is one dword: copying two wrote over the
    /// dword after its destination.
    #[test]
    fn atomic_copy_buffer_copies_the_width_its_name_says() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            let buf = committed(dev, &buffer(256));
            let l = list(dev);
            for (slot, want) in [
                (CMDLIST_SLOT_ATOMIC_COPY_BUFFER_UINT, 4),
                (CMDLIST_SLOT_ATOMIC_COPY_BUFFER_UINT64, 8),
            ] {
                let copy: unsafe extern "win64" fn(
                    *mut c_void,
                    *mut c_void,
                    u64,
                    *mut c_void,
                    u64,
                    u32,
                    *const *mut c_void,
                    *const c_void,
                ) = f(l, slot);
                copy(l, buf, 0, buf, 64, 0, std::ptr::null(), std::ptr::null());
                let cmds = Com::<CommandListInner>::from(l).inner.thin.lock().unwrap();
                assert!(
                    matches!(cmds.commands().last(), Some(ThinCommand::CopyMemory { len, .. }) if *len == want)
                );
            }
            com_release(l);
            com_release(buf);
            com_release(dev);
        }
    }

    #[test]
    fn copy_tiles_resolve_and_viewports_record_validated_commands() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            let tex = committed(dev, &texture(512, 256, 28, 1)); // 4 x 2 tiles of 128x128
            let buf = committed(dev, &buffer(8 * 65_536));
            let l = list(dev);
            let copy_tiles: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                *const u32,
                *mut c_void,
                u64,
                u32,
            ) = f(l, CMDLIST_SLOT_COPY_TILES);
            let start = TiledResourceCoordinate {
                x: 3,
                y: 0,
                z: 0,
                subresource: 0,
            };
            let size = TileRegionSize {
                num_tiles: 2,
                use_box: 0,
                width: 0,
                height: 0,
                depth: 0,
            };
            copy_tiles(
                l,
                tex,
                (&raw const start).cast(),
                (&raw const size).cast(),
                buf,
                65_536,
                4,
            );
            // Out-of-range region and both-direction flags record nothing.
            let bad = TileRegionSize {
                num_tiles: 9,
                ..size
            };
            copy_tiles(
                l,
                tex,
                (&raw const start).cast(),
                (&raw const bad).cast(),
                buf,
                0,
                4,
            );
            copy_tiles(
                l,
                tex,
                (&raw const start).cast(),
                (&raw const size).cast(),
                buf,
                0,
                6,
            );
            let cmds = commands(l);
            assert_eq!(cmds.len(), 2);
            let (tex_va, buf_va) = (
                resource(tex).unwrap().mem.gpu_va,
                resource(buf).unwrap().mem.gpu_va,
            );
            match (&cmds[0], &cmds[1]) {
                (ThinCommand::CopyTexture(a), ThinCommand::CopyTexture(b)) => {
                    assert_eq!(
                        (a.src.va, a.src_origin, a.extent),
                        (tex_va, [384, 0, 0], [128, 128, 1])
                    );
                    assert_eq!((a.dst.va, a.dst.row_pitch), (buf_va + 65_536, 512));
                    assert_eq!((b.src_origin, b.dst.va), ([0, 128, 0], buf_va + 2 * 65_536));
                }
                other => panic!("unexpected commands {other:?}"),
            }

            // ResolveSubresource: the whole subresource, averaged, format kept.
            let ms = committed(dev, &texture(64, 32, 28, 4));
            let ss = committed(dev, &texture(64, 32, 28, 1));
            let l2 = list(dev);
            let resolve: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                u32,
                *mut c_void,
                u32,
                u32,
            ) = f(l2, CMDLIST_SLOT_RESOLVE_SUBRESOURCE);
            resolve(l2, ss, 0, ms, 0, 28);
            resolve(l2, ms, 0, ms, 0, 28); // MSAA destination: rejected
            let set_vp: unsafe extern "win64" fn(*mut c_void, u32, *const Viewport) =
                f(l2, CMDLIST_SLOT_RS_SET_VIEWPORTS);
            let vps = [Viewport::default(); 17];
            set_vp(l2, 17, vps.as_ptr());
            let cmds = commands(l2);
            assert_eq!(cmds.len(), 1);
            assert!(matches!(
                cmds[0],
                ThinCommand::ResolveSubresourceRegion {
                    src_rect: [0, 0, 64, 32],
                    sample_count: 4,
                    format: 28,
                    resolve_mode: RESOLVE_MODE_AVERAGE,
                    ..
                }
            ));
            for o in [l, l2, tex, buf, ms, ss] {
                release(o);
            }
            release(dev);
        }
    }

    #[test]
    fn feature_support_rejects_short_structures_and_reports_implemented_caps() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            let check: unsafe extern "win64" fn(*mut c_void, u32, *mut u8, u32) -> i32 =
                f(dev, DEVICE_SLOT_CHECK_FEATURE_SUPPORT);
            let mut opts = [0xffu8; 64];
            assert_eq!(check(dev, 0, opts.as_mut_ptr(), 56), E_INVALIDARG);
            assert_eq!(check(dev, 0, opts.as_mut_ptr(), 60), S_OK);
            let at = |o: usize| u32::from_le_bytes(opts[o..o + 4].try_into().unwrap());
            assert_eq!((at(8), at(12), at(16), at(20), at(56)), (0, 0, 3, 0, 2));
            assert_eq!(
                &opts[60..],
                &[0xff; 4],
                "nothing written past the structure"
            );

            // FORMAT_SUPPORT: integer formats are not blendable; no video bits.
            let mut fmt = [0u8; 12];
            fmt[..4].copy_from_slice(&42u32.to_le_bytes()); // R32_UINT
            assert_eq!(check(dev, 3, fmt.as_mut_ptr(), 12), S_OK);
            let s1 = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
            let s2 = u32::from_le_bytes(fmt[8..12].try_into().unwrap());
            assert_eq!(s1 & 0x8000, 0);
            assert_ne!(s1 & 0x4, 0, "index buffer");
            assert_eq!(s1 & 0x7800_0000, 0);
            assert_eq!(s2 & 0x3f, 0x3f, "R32_UINT atomics");
            fmt[..4].copy_from_slice(&28u32.to_le_bytes());
            assert_eq!(check(dev, 3, fmt.as_mut_ptr(), 12), S_OK);
            let s1 = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
            assert_ne!(s1 & 0x8000, 0);
            assert_ne!(s1 & 0x40000, 0, "RGBA8 UNORM resolves");
            assert_eq!(check(dev, 3, fmt.as_mut_ptr(), 8), E_INVALIDARG);

            let mut info = [0u8; 8];
            info[..4].copy_from_slice(&0xdeadu32.to_le_bytes());
            assert_eq!(
                check(dev, 5, info.as_mut_ptr(), 8),
                E_INVALIDARG,
                "unknown format"
            );

            let levels = [0xd000u32];
            let mut fl = [0u8; 24];
            (fl.as_mut_ptr() as *mut u32).write_unaligned(1);
            (fl.as_mut_ptr().add(8) as *mut *const u32).write_unaligned(levels.as_ptr());
            assert_eq!(check(dev, 2, fl.as_mut_ptr(), 24), DXGI_ERROR_UNSUPPORTED);

            // Console extended feature queries (OPTIONS1..OPTIONS7, ARCHITECTURE1,
            // SHADER_CACHE, COMMAND_QUEUE_PRIORITY, EXISTING_HEAPS, SM 6.7, console formats).
            let mut opt1 = [0u32; 6];
            assert_eq!(check(dev, 8, opt1.as_mut_ptr().cast(), 24), S_OK);
            assert_eq!(opt1, [1, 32, 64, 52 * 64, 1, 1]);

            let mut arch1 = [0u32; 5];
            assert_eq!(check(dev, 16, arch1.as_mut_ptr().cast(), 20), S_OK);
            assert_eq!(arch1[1..], [0, 1, 1, 1]);
            arch1[0] = 1;
            assert_eq!(check(dev, 16, arch1.as_mut_ptr().cast(), 20), E_INVALIDARG);

            let mut opt5 = [0u32; 3];
            assert_eq!(check(dev, 27, opt5.as_mut_ptr().cast(), 12), S_OK);
            assert_eq!(opt5, [1, 0, 11]); // RaytracingTier 1.1

            let mut opt6 = [0u32; 5];
            assert_eq!(check(dev, 30, opt6.as_mut_ptr().cast(), 20), S_OK);
            assert_eq!(opt6, [0, 1, 2, 8, 0]); // VRS tier 2, 8x8

            let mut opt7 = [0u32; 2];
            assert_eq!(check(dev, 32, opt7.as_mut_ptr().cast(), 8), S_OK);
            assert_eq!(opt7, [10, 100]); // Mesh shaders tier 1, sampler feedback 1.0

            let mut sm = 0x67u32;
            assert_eq!(check(dev, 7, (&mut sm as *mut u32).cast(), 4), S_OK);
            assert_eq!(sm, 0x67);
            let mut bad_sm = 0x50u32;
            assert_eq!(
                check(dev, 7, (&mut bad_sm as *mut u32).cast(), 4),
                E_INVALIDARG
            );

            // Console-only formats and 2-plane FORMAT_INFO (NV12=103, D16_UNORM_S8_UINT=118).
            for fmt_id in [103u32, 118u32] {
                let mut fi = [0u8; 8];
                fi[..4].copy_from_slice(&fmt_id.to_le_bytes());
                assert_eq!(check(dev, 5, fi.as_mut_ptr(), 8), S_OK);
                assert_eq!(fi[4], 2);
            }
            for console_fmt in [116u32, 117, 189, 190, 191] {
                let mut fi = [0u8; 8];
                fi[..4].copy_from_slice(&console_fmt.to_le_bytes());
                assert_eq!(check(dev, 5, fi.as_mut_ptr(), 8), S_OK);
                assert_eq!(fi[4], 1);
            }

            // CreateCommandSignature rejects null argument_descs when count > 0.
            let create_sig: unsafe extern "win64" fn(
                *mut c_void,
                *const CommandSignatureDesc,
                *mut c_void,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = f(dev, DEVICE_SLOT_CREATE_COMMAND_SIGNATURE);
            let bad_sig = CommandSignatureDesc {
                byte_stride: 16,
                num_argument_descs: 1,
                argument_descs: std::ptr::null(),
                node_mask: 0,
            };
            let mut sig_out = std::ptr::null_mut();
            assert_eq!(
                create_sig(
                    dev,
                    &bad_sig,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut sig_out,
                ),
                E_INVALIDARG
            );
            assert!(sig_out.is_null());

            release(dev);
        }
    }

    #[test]
    fn pipeline_library_stores_identities_not_addresses() {
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            let cs_a = [1u8, 2, 3, 4];
            let cs_b = [9u8, 9, 9, 9];
            let desc = |cs: &[u8]| ComputePipelineStateDesc {
                root_signature: std::ptr::null_mut(),
                cs: ShaderBytecode {
                    ptr: cs.as_ptr(),
                    len: cs.len(),
                },
                node_mask: 0,
                cached_pso: CachedPipelineState {
                    blob: std::ptr::null(),
                    size: 0,
                },
                flags: 0,
            };
            let (da, db) = (desc(&cs_a), desc(&cs_b));
            let mut pso = std::ptr::null_mut();
            assert_eq!(
                dev_create_compute_pso(dev, &da, std::ptr::null(), &mut pso),
                S_OK
            );

            let mut lib = std::ptr::null_mut();
            assert_eq!(
                dev_create_pipeline_library(dev, std::ptr::null(), 0, std::ptr::null(), &mut lib),
                S_OK
            );
            let name = wide("blur");
            assert_eq!(plib_store_pipeline(lib, name.as_ptr(), pso), S_OK);
            assert_eq!(
                plib_store_pipeline(lib, name.as_ptr(), pso),
                E_INVALIDARG,
                "duplicate name"
            );
            assert_eq!(
                plib_store_pipeline(lib, wide("").as_ptr(), pso),
                E_INVALIDARG
            );
            assert_eq!(
                plib_store_pipeline(lib, wide("x").as_ptr(), lib),
                E_INVALIDARG,
                "not a PSO"
            );

            // Serialize: no process address, and it reloads in a new library.
            let n = plib_get_serialized_size(lib);
            let mut blob = vec![0u8; n];
            assert_eq!(plib_serialize(lib, blob.as_mut_ptr().cast(), n), S_OK);
            let addr = (pso as usize).to_le_bytes();
            assert!(!blob.windows(addr.len()).any(|w| w == addr));
            let mut lib2 = std::ptr::null_mut();
            assert_eq!(
                dev_create_pipeline_library(
                    dev,
                    blob.as_ptr().cast(),
                    n,
                    std::ptr::null(),
                    &mut lib2
                ),
                S_OK
            );

            let mut out = std::ptr::null_mut();
            assert_eq!(
                plib_load_compute(lib2, name.as_ptr(), &da, std::ptr::null(), &mut out),
                S_OK
            );
            assert!(!out.is_null());
            release(out);
            out = std::ptr::dangling_mut();
            assert_eq!(
                plib_load_compute(lib2, name.as_ptr(), &db, std::ptr::null(), &mut out),
                E_INVALIDARG,
                "mismatched descriptor"
            );
            assert!(out.is_null());
            assert_eq!(
                plib_load_compute(
                    lib2,
                    wide("missing").as_ptr(),
                    &da,
                    std::ptr::null(),
                    &mut out
                ),
                E_INVALIDARG
            );

            // A well-formed library of another format must be recreated.
            let mut old = strata_gpu::indirect_upload::PipelineLibrary::default();
            old.store("blur", (pso as usize).to_le_bytes().to_vec());
            let old = old.serialize();
            let mut lib3 = std::ptr::null_mut();
            assert_eq!(
                dev_create_pipeline_library(
                    dev,
                    old.as_ptr().cast(),
                    old.len(),
                    std::ptr::null(),
                    &mut lib3
                ),
                D3D12_ERROR_DRIVER_VERSION_MISMATCH
            );
            assert!(lib3.is_null());
            for o in [pso, lib, lib2] {
                release(o);
            }
            release(dev);
        }
    }
}

#[cfg(test)]
mod command_signature_tests {
    use super::*;

    /// The five signatures the title's graphics init creates (0x142479546..),
    /// in order. Any failure makes init return false and the title stop at an
    /// `int3`; the third, console type 105, used to be rejected.
    #[test]
    fn title_init_signatures_are_all_created() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let cases: [(u32, u32, IndirectArg); 5] = [
            (16, 0, IndirectArg::Draw),
            (20, 1, IndirectArg::DrawIndexed),
            (12, CONSOLE_INDIRECT_DISPATCH, IndirectArg::Dispatch),
            (12, 2, IndirectArg::Dispatch),
            (12, 10, IndirectArg::DispatchMesh),
        ];
        for (stride, arg_type, want) in cases {
            let arg = IndirectArgumentDesc {
                arg_type,
                u: [0; 3],
            };
            let desc = CommandSignatureDesc {
                byte_stride: stride,
                num_argument_descs: 1,
                argument_descs: &arg,
                node_mask: 0,
            };
            let mut sig = std::ptr::null_mut();
            let hr = unsafe {
                dev_create_command_signature(
                    dev,
                    &desc,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut sig,
                )
            };
            assert_eq!(hr, S_OK, "type {arg_type}");
            let layout = unsafe { &Com::<CommandSignatureInner>::from(sig).inner.layout };
            assert_eq!(
                (layout.stride, layout.args.as_slice()),
                (stride, [want].as_slice())
            );
            unsafe { com_release(sig) };
        }
        let bad = IndirectArgumentDesc {
            arg_type: 99,
            u: [0; 3],
        };
        let desc = CommandSignatureDesc {
            byte_stride: 12,
            num_argument_descs: 1,
            argument_descs: &bad,
            node_mask: 0,
        };
        let mut sig = std::ptr::null_mut();
        let hr = unsafe {
            dev_create_command_signature(
                dev,
                &desc,
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut sig,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        unsafe { com_release(dev) };
    }

    #[test]
    fn console_resource_xmem_attributes_encodes_page_size_alignment_and_heap() {
        let small = console_resource_xmem_attributes(65536, 65536, 1);
        assert_eq!((small >> 16) & 0xff, 0x80);
        assert_eq!((small >> 14) & 3, 1); // 64 KiB pages
        assert_eq!((small >> 24) & 0x1f, 16); // log2(65536)
        assert_eq!((small >> 29) & 0xf, 1); // DEFAULT heap

        let back_buffer = console_resource_xmem_attributes(33_226_752, 65536, 1);
        assert_eq!((back_buffer >> 16) & 0xff, 0x80);
        assert_eq!((back_buffer >> 14) & 3, 2); // 2 MiB pages
        assert_eq!((back_buffer >> 24) & 0x1f, 16);
        assert_eq!((back_buffer >> 29) & 0xf, 1);

        let upload = console_resource_xmem_attributes(4 * 1024 * 1024, 65536, 2);
        assert_eq!((upload >> 29) & 0xf, 3); // CPU-visible heap
    }

    #[test]
    fn console_committed_resource_routes_through_xmem_hooks_for_scanout_pool() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        const POOL_LEN: usize = 0x400_0000;
        let _hook_lock = crate::thunks::XMEM_HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        static LAST_ALLOC_SIZE: AtomicUsize = AtomicUsize::new(0);
        static LAST_ALLOC_ATTRS: AtomicU64 = AtomicU64::new(0);
        static LAST_FREE_PTR: AtomicUsize = AtomicUsize::new(0);
        static LAST_FREE_ATTRS: AtomicU64 = AtomicU64::new(0);
        static POOL_USED: AtomicUsize = AtomicUsize::new(0);
        static POOL_BASE: AtomicUsize = AtomicUsize::new(0);

        thread_local! {
            static OWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        OWN.set(true);
        unsafe extern "win64" fn hook_alloc(size: usize, attrs: u64) -> *mut c_void {
            // The hooks are the process's: what other tests take meanwhile
            // is not counted (and never given back).
            if !OWN.get() {
                return Vec::leak(vec![0u128; size.div_ceil(16)])
                    .as_mut_ptr()
                    .cast();
            }
            LAST_ALLOC_SIZE.store(size, Ordering::SeqCst);
            LAST_ALLOC_ATTRS.store(attrs, Ordering::SeqCst);
            let off = POOL_USED.fetch_add(size, Ordering::SeqCst);
            if off.checked_add(size).is_none_or(|end| end > POOL_LEN) {
                return std::ptr::null_mut();
            }
            (POOL_BASE.load(Ordering::SeqCst) + off) as *mut c_void
        }
        unsafe extern "win64" fn hook_free(ptr: *mut c_void, attrs: u64) {
            if !OWN.get() {
                return;
            }
            LAST_FREE_PTR.store(ptr as usize, Ordering::SeqCst);
            LAST_FREE_ATTRS.store(attrs, Ordering::SeqCst);
        }

        // 64 MiB Series X scanout pool (matches 0x4000000 at +0x247AD4A).
        let mut pool = vec![0u8; POOL_LEN];
        POOL_BASE.store(pool.as_mut_ptr() as usize, Ordering::SeqCst);
        POOL_USED.store(0, Ordering::SeqCst);
        LAST_ALLOC_SIZE.store(0, Ordering::SeqCst);
        LAST_FREE_PTR.store(0, Ordering::SeqCst);

        let set_hooks = crate::thunks::resolve_hle("xmem.dll", "XMemSetAllocationHooks")
            .expect("XMemSetAllocationHooks");
        type SetHooks = unsafe extern "win64" fn(usize, usize);
        let set_hooks: SetHooks = unsafe { std::mem::transmute(set_hooks) };
        struct ResetHooks(SetHooks);
        impl Drop for ResetHooks {
            fn drop(&mut self) {
                unsafe { (self.0)(0, 0) };
            }
        }
        unsafe {
            set_hooks(
                hook_alloc as *const () as usize,
                hook_free as *const () as usize,
            );
        }
        let _reset = ResetHooks(set_hooks);

        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let desc = ResourceDesc {
            dimension: DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 3840,
            height: 2160,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 1, // ALLOW_RENDER_TARGET
        };
        let hp = HeapProperties {
            heap_type: 1, // DEFAULT
            ..Default::default()
        };
        let mut r0 = std::ptr::null_mut();
        let mut r1 = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                dev_create_committed_resource(
                    dev,
                    &hp,
                    0,
                    &desc,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut r0,
                ),
                S_OK
            );
            assert_eq!(
                dev_create_committed_resource(
                    dev,
                    &hp,
                    0,
                    &desc,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut r1,
                ),
                S_OK
            );
        }

        let used = POOL_USED.load(Ordering::SeqCst);
        // 3840x2160 RGBA8 ALLOW_RENDER_TARGET (SW_64KB_R_X, 128x128 tiles -> 30x17 tiles = 33,423,360 bytes).
        assert_eq!(LAST_ALLOC_SIZE.load(Ordering::SeqCst), 33_423_360);
        assert_eq!((LAST_ALLOC_ATTRS.load(Ordering::SeqCst) >> 14) & 3, 2);
        // Two 3840x2160 RGBA8 back buffers fit in 64 MiB with <= 2 MiB remaining.
        assert!(
            0x400_0000 - used <= 0x1F_FFFF,
            "leftover={:#x}",
            0x400_0000 - used
        );

        let r0_va = unsafe { Com::<ResourceInner>::from(r0).inner.mem.gpu_va };
        assert_eq!(r0_va, pool.as_ptr() as u64);

        unsafe {
            com_release(r1);
            com_release(r0);
            com_release(dev);
            set_hooks(0, 0);
        }
        assert_eq!(LAST_FREE_PTR.load(Ordering::SeqCst), pool.as_ptr() as usize);
        assert_eq!(
            LAST_FREE_ATTRS.load(Ordering::SeqCst),
            LAST_ALLOC_ATTRS.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn zero_element_buffer_srv_and_uav_leave_null_descriptor_while_null_uav_desc_uses_full_width() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let desc = ResourceDesc {
            dimension: DIMENSION_BUFFER,
            alignment: 0,
            width: 4096,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0x4, // ALLOW_UNORDERED_ACCESS
        };
        let hp = HeapProperties {
            heap_type: 1,
            ..Default::default()
        };
        let mut res = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                dev_create_committed_resource(
                    dev,
                    &hp,
                    0,
                    &desc,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut res,
                ),
                S_OK
            );
        }

        // 1. Explicit buffer SRV with NumElements == 0 writes a null descriptor [0; 8].
        let mut srv_slot = [0xDEAD_BEEFu32; 8];
        let srv_desc = ShaderResourceViewDesc {
            format: 39, // DXGI_FORMAT_R32_TYPELESS
            dimension: 1,
            component_mapping: 0x1688,
            _pad: 0,
            u: [16, 0, 0, 0, 1, 0], // FirstElement=16, NumElements=0, RAW
        };
        unsafe {
            dev_create_srv(dev, res, &srv_desc, srv_slot.as_mut_ptr() as u64);
        }
        assert_eq!(srv_slot, [0; 8]);

        // 2. Explicit buffer UAV with NumElements == 0 writes a null descriptor [0; 8].
        let mut uav_slot = [0xDEAD_BEEFu32; 8];
        let uav_desc = UnorderedAccessViewDesc {
            format: 39, // DXGI_FORMAT_R32_TYPELESS
            dimension: 1,
            u: [64, 0, 0, 0, 0, 0, 1, 0], // FirstElement=64, NumElements=0, RAW
        };
        unsafe {
            dev_create_uav(
                dev,
                res,
                std::ptr::null_mut(),
                &uav_desc,
                uav_slot.as_mut_ptr() as u64,
            );
        }
        assert_eq!(uav_slot, [0; 8]);

        // Element views: (format, StructureByteStride, raw) to the V#'s stride,
        // records and OOB_SELECT. 42 = R32_UINT, 57 = R16_UINT.
        for (format, structure, raw, want) in [
            (42, 0, 0, (4, 16, 1)),
            (57, 0, 0, (2, 16, 1)),
            (0, 32, 0, (32, 16, 1)),
            (39, 0, 1, (0, 64, 3)),
        ] {
            let mut srv = [0u32; 8];
            let mut uav = [0u32; 8];
            unsafe {
                let d = ShaderResourceViewDesc {
                    format,
                    dimension: 1,
                    component_mapping: 0x1688,
                    _pad: 0,
                    u: [0, 0, 16, structure, raw, 0],
                };
                dev_create_srv(dev, res, &d, srv.as_mut_ptr() as u64);
                let d = UnorderedAccessViewDesc {
                    format,
                    dimension: 1,
                    u: [0, 0, 16, structure, 0, 0, raw, 0],
                };
                let none = std::ptr::null_mut();
                dev_create_uav(dev, res, none, &d, uav.as_mut_ptr() as u64);
            }
            for w in [srv, uav] {
                let got = ((w[1] >> 16) & 0x3fff, w[2], (w[3] >> 28) & 3);
                assert_eq!(got, want, "format {format} stride {structure} raw {raw}");
            }
        }

        // 3. Null-desc buffer UAV still defaults to the full buffer width.
        let mut default_uav_slot = [0u32; 8];
        unsafe {
            dev_create_uav(
                dev,
                res,
                std::ptr::null_mut(),
                std::ptr::null(),
                default_uav_slot.as_mut_ptr() as u64,
            );
        }
        assert_ne!(default_uav_slot, [0; 8]);

        unsafe {
            com_release(res);
            com_release(dev);
        }
    }

    #[test]
    fn buffer_view_bounds_checked_and_saturated() {
        // Normal raw buffer view within resource width.
        assert_eq!(
            compute_buffer_view_bounds(0x1000_0000, 4096, 4, 16, 4, false),
            Some((0x1000_0010, 64, 64))
        );
        // Structured buffer view returns element count for `records`.
        assert_eq!(
            compute_buffer_view_bounds(0x2000_0000, 1024, 2, 10, 32, true),
            Some((0x2000_0040, 10, 320))
        );
        // u32 `num_elements * stride` overflow saturates cleanly instead of wrapping.
        assert_eq!(
            compute_buffer_view_bounds(0x3000_0000, 0, 0, u32::MAX, 16, false),
            Some((0x3000_0000, u32::MAX, u64::from(u32::MAX) * 16))
        );
        // `first_element * stride` overflow returns None (null descriptor).
        assert_eq!(
            compute_buffer_view_bounds(0x3000_0000, 0, u64::MAX, 4, 16, false),
            None
        );
        // `first_element` past resource width returns None (null descriptor).
        assert_eq!(
            compute_buffer_view_bounds(0x3000_0000, 256, 64, 4, 4, false),
            None
        );
    }

    #[test]
    fn sampler_heap_clamps_to_2048_and_rejects_opaque_sampler_feedback_formats() {
        assert_eq!(MAX_SHADER_VISIBLE_SAMPLERS, 2048);
        assert!(is_opaque_sampler_feedback_format(189));
        assert!(is_opaque_sampler_feedback_format(190));
        assert!(!is_opaque_sampler_feedback_format(28));
    }

    #[test]
    fn cbv_view_encodes_float4_row_stride_and_record_count() {
        let w = cbv_view(0x3_0e85_dc00, 0x600);
        assert_eq!(w[0], 0x0e85_dc00);
        assert_eq!(w[1] & 0xFFFF, 3);
        assert_eq!((w[1] >> 16) & 0x3FFF, 16);
        assert_eq!(w[2], 0x60);
        assert_eq!((w[3] >> 12) & 0x7F, 77);
        assert_eq!(w[5], BUFFER_VIEW_MAGIC);
        assert_eq!(w[6], 0x600);
        assert_eq!(cbv_view(0x1000, 0x608)[2], 0x61);
    }

    #[test]
    fn should_register_gpu_only_filters_by_heap_type_and_size() {
        let mut desc = ResourceDesc::default();
        desc.dimension = DIMENSION_BUFFER;
        let hp = |heap_type, cpu_page_property| HeapProperties {
            heap_type,
            cpu_page_property,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let block = strata_gpu::card_home::BLOCK;
        // DEFAULT >= 64 KiB -> true; smaller -> false.
        assert!(should_register_gpu_only(&desc, &hp(1, 0), block));
        assert!(!should_register_gpu_only(&desc, &hp(1, 0), block - 1));
        // UPLOAD / READBACK -> false.
        assert!(!should_register_gpu_only(&desc, &hp(2, 2), 4 << 20));
        assert!(!should_register_gpu_only(&desc, &hp(3, 3), 4 << 20));
        // CUSTOM + NOT_AVAILABLE -> true; WRITE_BACK -> false.
        assert!(should_register_gpu_only(&desc, &hp(4, 1), block));
        assert!(!should_register_gpu_only(&desc, &hp(4, 3), 4 << 20));
        // CUSTOM + WRITE_COMBINE -> true only >= 1 MiB.
        assert!(!should_register_gpu_only(&desc, &hp(4, 2), 512 << 10));
        assert!(should_register_gpu_only(&desc, &hp(4, 2), 1 << 20));
        // Non-buffer resources -> false.
        desc.dimension = 3; // Texture2D
        assert!(!should_register_gpu_only(&desc, &hp(1, 0), 4 << 20));
    }
}

/// [`crate::d3d12x::separate_geometry_stage_words`], logging the PSOs it
/// moved words for and the ones it could not.
fn separate_stage_words(e: &mut crate::d3d12x::PipelineEntry) {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let said = || SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16;
    match crate::d3d12x::separate_geometry_stage_words(e, strata_gpu::layout::wide_push()) {
        Ok(0) => {}
        Ok(_) if said() => crate::crash::log_line(&format!(
            "PSO {:016x}: geometry program reads its own user SGPRs at moved push words {:?} / from a per-draw buffer {:?}",
            e.spirv_hash, e.geo_push_moves, e.geo_buffer
        )),
        Ok(_) => {}
        Err(why) if said() => crate::crash::log_line(&format!(
            "PSO {:016x}: geometry program shares the pixel shader's user SGPRs ({why})",
            e.spirv_hash
        )),
        Err(_) => {}
    }
}
