//! The console's DXGI view of the device: what a title reaches by asking the
//! D3D12 device for `IDXGIDevice`, then walking device → adapter → output.
//!
//! The title (GXDK 250402) does exactly that at display setup:
//! `QueryInterface(IDXGIDevice)`, `GetAdapter` (slot 7), `EnumOutputs(0)`
//! (slot 7), then `GetDisplayModeListX` (slot 21) with 32-byte modes,
//! looking for a 120 Hz mode to pick its frame interval. Before this module
//! the device answered every IID with itself, so slot 7 was the device's
//! `GetNodeCount`: it returned 1 (a success code) and left the adapter null,
//! and the title faulted reading address 0.
//!
//! The layouts are the ones XSEmu names: `IDXGIDevice2` (17 slots),
//! `IDXGIAdapter2` (12) and the console `IDXGIOutput`, which is the PC's 19
//! slots then `GetRefreshRate`, `GetAspectRatio` and `GetDisplayModeListX`.
//! Each object holds a reference to the D3D12 device (its `ComBase::device`),
//! so they live no longer than it needs to and never keep each other alive.

use std::sync::OnceLock;
use std::sync::atomic::AtomicI32;
use std::time::{Duration, Instant};

use super::*;

/// Active `(width, height, refresh_hz)` from the configured console profile
/// (honoring `output_override` when set). Matching the console profile's native
/// output (e.g. 3840x2160 on Series X) avoids UI render-target pool asserts
/// (`+0x247af2d`) caused by a Series X profile paired with a 1080p DXGI mode.
fn active_display_mode() -> (u32, u32, u32) {
    let cfg = crate::config::runtime();
    let (w, h) = cfg
        .output_override
        .unwrap_or((cfg.console.output_width, cfg.console.output_height));
    (w.max(1), h.max(1), cfg.console.target_fps.max(30))
}

/// Active title shared memory budget from the configured console profile.
fn active_shared_memory() -> u64 {
    crate::config::runtime().console.title_memory_bytes
}

const DXGI_ERROR_INVALID_CALL: i32 = 0x887A_0001u32 as i32;
const DXGI_ERROR_MORE_DATA: i32 = 0x887A_0003u32 as i32;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE: u32 = 1;
const VENDOR_AMD: u32 = 0x1002;

const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> [u8; 16] {
    let a = a.to_le_bytes();
    let b = b.to_le_bytes();
    let c = c.to_le_bytes();
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

pub(super) const IID_IUNKNOWN: [u8; 16] =
    guid(0x0000_0000, 0x0000, 0x0000, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
const IID_DXGI_OBJECT: [u8; 16] = guid(
    0xaec22fb8,
    0x76f3,
    0x4639,
    [0x9b, 0xe0, 0x28, 0xeb, 0x43, 0xa6, 0x7a, 0x2e],
);
const IID_DXGI_DEVICE: [u8; 16] = guid(
    0x54ec77fa,
    0x1377,
    0x44e6,
    [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
);
const IID_DXGI_DEVICE1: [u8; 16] = guid(
    0x77db970f,
    0x6276,
    0x48ba,
    [0xba, 0x28, 0x07, 0x01, 0x43, 0xb4, 0x39, 0x2c],
);
const IID_DXGI_DEVICE2: [u8; 16] = guid(
    0x05008617,
    0xfbfd,
    0x4051,
    [0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9],
);
const IID_DXGI_ADAPTER: [u8; 16] = guid(
    0x2411e7e1,
    0x12ac,
    0x4ccf,
    [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0],
);
const IID_DXGI_ADAPTER1: [u8; 16] = guid(
    0x29038f61,
    0x3839,
    0x4626,
    [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05],
);
const IID_DXGI_ADAPTER2: [u8; 16] = guid(
    0x0aa1ae0a,
    0xfa0e,
    0x4b84,
    [0x86, 0x44, 0xe0, 0x5f, 0xf8, 0xe5, 0xac, 0xb5],
);
const IID_DXGI_OUTPUT: [u8; 16] = guid(
    0xae02eedb,
    0xc735,
    0x4690,
    [0x8d, 0x52, 0x5a, 0x8d, 0xc2, 0x02, 0x13, 0xaa],
);
const IID_DXGI_FACTORY: [u8; 16] = guid(
    0x7b7166ec,
    0x21c7,
    0x44ae,
    [0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69],
);
const IID_DXGI_FACTORY1: [u8; 16] = guid(
    0x770aae78,
    0xf26f,
    0x4dba,
    [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
);
const IID_DXGI_FACTORY2: [u8; 16] = guid(
    0x50c83a1c,
    0xe072,
    0x4c48,
    [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
);

const DEVICE_IIDS: [[u8; 16]; 4] = [
    IID_DXGI_DEVICE2,
    IID_DXGI_DEVICE1,
    IID_DXGI_DEVICE,
    IID_DXGI_OBJECT,
];
const ADAPTER_IIDS: [[u8; 16]; 4] = [
    IID_DXGI_ADAPTER2,
    IID_DXGI_ADAPTER1,
    IID_DXGI_ADAPTER,
    IID_DXGI_OBJECT,
];
const OUTPUT_IIDS: [[u8; 16]; 2] = [IID_DXGI_OUTPUT, IID_DXGI_OBJECT];
const FACTORY_IIDS: [[u8; 16]; 4] = [
    IID_DXGI_FACTORY2,
    IID_DXGI_FACTORY1,
    IID_DXGI_FACTORY,
    IID_DXGI_OBJECT,
];

/// `IDXGIObject` slots (3..7): the private data methods in DXGI's order,
/// which is not `ID3D12Object`'s.
const SLOT_DXGI_SET_PRIVATE_DATA: usize = 3;
const SLOT_DXGI_SET_PRIVATE_DATA_INTERFACE: usize = 4;
const SLOT_DXGI_GET_PRIVATE_DATA: usize = 5;
const SLOT_DXGI_GET_PARENT: usize = 6;

/// Table sizes: sized with room past the last method of `IDXGIDevice2`,
/// `IDXGIAdapter2`, `IDXGIOutput`, and `IDXGIFactory2`..`IDXGIFactory6` so
/// calls to unimplemented higher-version slots hit `E_NOTIMPL` instead of
/// reading past the vtable.
pub const DXGI_DEVICE_VTABLE_LEN: usize = 32;
pub const DXGI_ADAPTER_VTABLE_LEN: usize = 24;
pub const DXGI_OUTPUT_VTABLE_LEN: usize = 32;
pub const DXGI_FACTORY_VTABLE_LEN: usize = 40;

/// Whether `iid` names the device's DXGI view (`IDXGIDevice`..`IDXGIDevice2`).
pub fn is_dxgi_device_iid(iid: &[u8; 16]) -> bool {
    [IID_DXGI_DEVICE2, IID_DXGI_DEVICE1, IID_DXGI_DEVICE].contains(iid)
}

/// The DXGI view of `device`, handed out through `out` with one reference.
///
/// # Safety
/// `device` is a live Strata device; `out` is writable.
pub unsafe fn hand_out_dxgi_device(device: *mut c_void, out: *mut *mut c_void) -> i32 {
    let view = Com::boxed(&DXGI_DEVICE_VTABLE, device, DxgiDeviceInner);
    // SAFETY: the caller's out pointer.
    unsafe { *out = view.cast() };
    S_OK
}

pub struct DxgiDeviceInner;
pub struct DxgiAdapterInner;
pub struct DxgiOutputInner;
pub struct DxgiFactoryInner;

/// The D3D12 device a DXGI object belongs to.
///
/// # Safety
/// `this` is one of this module's objects.
unsafe fn device_of(this: *mut c_void) -> *mut c_void {
    // SAFETY: every Strata object starts with `ComBase`.
    unsafe { (*this.cast::<ComBase>()).device }
}

/// Reads the title's IID, or `None` for null.
///
/// # Safety
/// `riid` is null or points at 16 bytes.
unsafe fn read_iid(riid: *const c_void) -> Option<[u8; 16]> {
    // SAFETY: the caller's contract.
    (!riid.is_null()).then(|| unsafe { riid.cast::<[u8; 16]>().read_unaligned() })
}

/// `QueryInterface` of a DXGI object answering `own`: itself for those and
/// `IUnknown`, nothing else.
///
/// # Safety
/// `this` is one of this module's objects; `riid` null or an IID.
unsafe fn qi_own(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
    own: &[[u8; 16]],
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's IID.
    match unsafe { read_iid(riid) } {
        Some(iid) if iid == IID_IUNKNOWN || own.contains(&iid) => {
            // SAFETY: a live object of ours; the title's out pointer.
            unsafe {
                com_add_ref(this);
                *out = this;
            }
            S_OK
        }
        _ => {
            // SAFETY: the title's out pointer.
            unsafe { *out = std::ptr::null_mut() };
            E_NOINTERFACE
        }
    }
}

/// A new adapter of `device`, written to `out`.
///
/// # Safety
/// `device` is a live Strata device; `out` is null or writable.
unsafe fn new_adapter(device: *mut c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let adapter = Com::boxed(&DXGI_ADAPTER_VTABLE, device, DxgiAdapterInner);
    // SAFETY: the caller's out pointer.
    unsafe { *out = adapter.cast() };
    S_OK
}

/// `GetParent(iid, out)` of a device or output: the adapter.
unsafe extern "system" fn parent_adapter(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's IID.
    match unsafe { read_iid(riid) } {
        // SAFETY: one of our objects; the title's out pointer.
        Some(iid) if ADAPTER_IIDS[..3].contains(&iid) => unsafe {
            new_adapter(device_of(this), out)
        },
        _ => {
            // SAFETY: the title's out pointer.
            unsafe { *out = std::ptr::null_mut() };
            E_NOINTERFACE
        }
    }
}

/// Slots 0..7 every DXGI object shares, the rest failing with `E_NOTIMPL`.
const fn dxgi_base<const N: usize>(qi: VTableSlot) -> [VTableSlot; N] {
    let mut vt = [VTableSlot(stub_notimpl as *const ()); N];
    vt[SLOT_QUERY_INTERFACE] = qi;
    vt[SLOT_ADD_REF] = slot!(com_add_ref);
    vt[SLOT_RELEASE] = slot!(com_release);
    vt[SLOT_DXGI_SET_PRIVATE_DATA] = slot!(com_set_private_data);
    vt[SLOT_DXGI_SET_PRIVATE_DATA_INTERFACE] = slot!(com_set_private_data_interface);
    vt[SLOT_DXGI_GET_PRIVATE_DATA] = slot!(com_get_private_data);
    vt
}

// ---------------------------------------------------------------------------
// IDXGIDevice2
// ---------------------------------------------------------------------------

/// The process's GPU thread priority and frame latency (one console device).
static GPU_PRIORITY: AtomicI32 = AtomicI32::new(0);
static FRAME_LATENCY: AtomicU32 = AtomicU32::new(3);

pub static DXGI_DEVICE_VTABLE: [VTableSlot; DXGI_DEVICE_VTABLE_LEN] = {
    let mut vt = dxgi_base::<DXGI_DEVICE_VTABLE_LEN>(slot!(dxgi_device_qi));
    vt[SLOT_DXGI_GET_PARENT] = slot!(parent_adapter);
    vt[7] = slot!(dxgi_device_get_adapter);
    // 8: CreateSurface stays E_NOTIMPL.
    vt[9] = slot!(dxgi_device_residency);
    vt[10] = slot!(dxgi_device_set_priority);
    vt[11] = slot!(dxgi_device_get_priority);
    vt[12] = slot!(dxgi_device_set_latency);
    vt[13] = slot!(dxgi_device_get_latency);
    vt[14] = slot!(dxgi_device_offer);
    vt[15] = slot!(dxgi_device_reclaim);
    // 16: EnqueueSetEvent stays E_NOTIMPL.
    vt
};

/// The DXGI view's own interfaces, and the D3D12 device's through the
/// device (the view is the device, so asking it for them gives the device).
unsafe extern "system" fn dxgi_device_qi(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: the title's IID.
    let iid = unsafe { read_iid(riid) };
    if iid.is_some_and(|i| i == IID_IUNKNOWN || console::is_device_iid(&i)) {
        if out.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: our view's device, alive while the view holds it.
        return unsafe { com_qi(device_of(this), riid, out) };
    }
    // SAFETY: as the method's.
    unsafe { qi_own(this, riid, out, &DEVICE_IIDS) }
}

/// `GetAdapter(out)`: the console's one GPU.
unsafe extern "system" fn dxgi_device_get_adapter(this: *mut c_void, out: *mut *mut c_void) -> i32 {
    // SAFETY: our view; the title's out pointer.
    unsafe { new_adapter(device_of(this), out) }
}

/// `QueryResourceResidency(resources, status, count)`: title memory is
/// always resident.
unsafe extern "system" fn dxgi_device_residency(
    _this: *mut c_void,
    resources: *const *mut c_void,
    status: *mut u32,
    count: u32,
) -> i32 {
    if count > 0 && (resources.is_null() || status.is_null()) {
        return E_INVALIDARG;
    }
    for i in 0..count as usize {
        // SAFETY: the title's array of `count` entries.
        unsafe { status.add(i).write_unaligned(1) }; // DXGI_RESIDENCY_FULLY_RESIDENT
    }
    S_OK
}

unsafe extern "system" fn dxgi_device_set_priority(_this: *mut c_void, priority: i32) -> i32 {
    if !(-7..=7).contains(&priority) {
        return E_INVALIDARG;
    }
    GPU_PRIORITY.store(priority, Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn dxgi_device_get_priority(_this: *mut c_void, out: *mut i32) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's out pointer.
    unsafe { out.write_unaligned(GPU_PRIORITY.load(Ordering::Relaxed)) };
    S_OK
}

/// `SetMaximumFrameLatency(frames)`: 0 means the default, 3; at most 16.
unsafe extern "system" fn dxgi_device_set_latency(_this: *mut c_void, frames: u32) -> i32 {
    if frames > 16 {
        return DXGI_ERROR_INVALID_CALL;
    }
    FRAME_LATENCY.store(if frames == 0 { 3 } else { frames }, Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn dxgi_device_get_latency(_this: *mut c_void, out: *mut u32) -> i32 {
    if out.is_null() {
        return DXGI_ERROR_INVALID_CALL;
    }
    // SAFETY: the title's out pointer.
    unsafe { out.write_unaligned(FRAME_LATENCY.load(Ordering::Relaxed)) };
    S_OK
}

/// `OfferResources(count, resources, priority)`: nothing is taken back.
unsafe extern "system" fn dxgi_device_offer(
    _this: *mut c_void,
    _count: u32,
    _resources: *const *mut c_void,
    _priority: u32,
) -> i32 {
    S_OK
}

/// `ReclaimResources(count, resources, discarded)`: nothing was discarded.
unsafe extern "system" fn dxgi_device_reclaim(
    _this: *mut c_void,
    count: u32,
    _resources: *const *mut c_void,
    discarded: *mut i32,
) -> i32 {
    if !discarded.is_null() {
        for i in 0..count as usize {
            // SAFETY: the title's array of `count` entries.
            unsafe { discarded.add(i).write_unaligned(0) };
        }
    }
    S_OK
}

// ---------------------------------------------------------------------------
// IDXGIAdapter2
// ---------------------------------------------------------------------------

pub static DXGI_ADAPTER_VTABLE: [VTableSlot; DXGI_ADAPTER_VTABLE_LEN] = {
    let mut vt = dxgi_base::<DXGI_ADAPTER_VTABLE_LEN>(slot!(dxgi_adapter_qi));
    vt[SLOT_DXGI_GET_PARENT] = slot!(dxgi_adapter_get_parent);
    vt[7] = slot!(dxgi_adapter_enum_outputs);
    vt[8] = slot!(dxgi_adapter_get_desc);
    vt[9] = slot!(dxgi_adapter_check_interface_support);
    vt[10] = slot!(dxgi_adapter_get_desc1);
    vt[11] = slot!(dxgi_adapter_get_desc2);
    vt
};

/// `GetParent(iid, out)` of an adapter: the DXGI factory.
unsafe extern "system" fn dxgi_adapter_get_parent(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's IID.
    match unsafe { read_iid(riid) } {
        Some(iid) if FACTORY_IIDS[..3].contains(&iid) => {
            // SAFETY: our adapter's device.
            let factory = Com::boxed(
                &DXGI_FACTORY_VTABLE,
                unsafe { device_of(this) },
                DxgiFactoryInner,
            );
            // SAFETY: the title's out pointer.
            unsafe { *out = factory.cast() };
            S_OK
        }
        _ => {
            // SAFETY: the title's out pointer.
            unsafe { *out = std::ptr::null_mut() };
            E_NOINTERFACE
        }
    }
}

// ---------------------------------------------------------------------------
// IDXGIFactory2
// ---------------------------------------------------------------------------

pub static DXGI_FACTORY_VTABLE: [VTableSlot; DXGI_FACTORY_VTABLE_LEN] = {
    let mut vt = dxgi_base::<DXGI_FACTORY_VTABLE_LEN>(slot!(dxgi_factory_qi));
    vt[7] = slot!(dxgi_factory_enum_adapters); // EnumAdapters
    vt[12] = slot!(dxgi_factory_enum_adapters); // EnumAdapters1
    vt
};

unsafe extern "system" fn dxgi_factory_qi(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: as the method's.
    unsafe { qi_own(this, riid, out, &FACTORY_IIDS) }
}

/// `EnumAdapters(index, out)` / `EnumAdapters1(index, out)`: adapter 0 is the
/// console GPU; any other index clears `out` and returns `DXGI_ERROR_NOT_FOUND`.
unsafe extern "system" fn dxgi_factory_enum_adapters(
    this: *mut c_void,
    index: u32,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if index != 0 {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null_mut() };
        return DXGI_ERROR_NOT_FOUND;
    }
    // SAFETY: our factory's device; the title's out pointer.
    unsafe { new_adapter(device_of(this), out) }
}

unsafe extern "system" fn dxgi_adapter_qi(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: as the method's.
    unsafe { qi_own(this, riid, out, &ADAPTER_IIDS) }
}

/// `EnumOutputs(index, out)`: output 0 is the display; there is no other.
unsafe extern "system" fn dxgi_adapter_enum_outputs(
    this: *mut c_void,
    index: u32,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if index != 0 {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null_mut() };
        return DXGI_ERROR_NOT_FOUND;
    }
    // SAFETY: our adapter's device.
    let output = Com::boxed(
        &DXGI_OUTPUT_VTABLE,
        unsafe { device_of(this) },
        DxgiOutputInner,
    );
    // SAFETY: the title's out pointer.
    unsafe { *out = output.cast() };
    S_OK
}

/// `DXGI_ADAPTER_DESC2`; `DXGI_ADAPTER_DESC` and `…DESC1` are its prefixes.
#[repr(C)]
#[derive(Clone, Copy)]
struct AdapterDesc2 {
    description: [u16; 128],
    vendor_id: u32,
    device_id: u32,
    sub_sys_id: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    luid: [u32; 2],
    flags: u32,
    graphics_preemption: u32,
    compute_preemption: u32,
}

/// Bytes of `DXGI_ADAPTER_DESC` (through the LUID) and `…DESC1` (through
/// `Flags`, without its tail padding).
const ADAPTER_DESC_BYTES: usize = std::mem::offset_of!(AdapterDesc2, flags);
const ADAPTER_DESC1_BYTES: usize = std::mem::offset_of!(AdapterDesc2, graphics_preemption);
const _: () = {
    assert!(ADAPTER_DESC_BYTES == 304);
    assert!(ADAPTER_DESC1_BYTES == 308);
    assert!(std::mem::offset_of!(AdapterDesc2, compute_preemption) == 312);
};

fn adapter_desc(device: *mut c_void) -> AdapterDesc2 {
    let mut description = [0u16; 128];
    for (d, s) in description
        .iter_mut()
        .zip("Strata console GPU".encode_utf16())
    {
        *d = s;
    }
    let mut luid = [0u32; 2];
    // SAFETY: a result buffer of ours; the method ignores the device.
    unsafe { dev_get_adapter_luid(device, &raw mut luid) };
    AdapterDesc2 {
        description,
        vendor_id: VENDOR_AMD,
        device_id: 0,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: 0,
        dedicated_system_memory: 0,
        shared_system_memory: active_shared_memory() as usize,
        luid,
        flags: 0,
        graphics_preemption: 0, // DXGI_GRAPHICS_PREEMPTION_DMA_BUFFER_BOUNDARY
        compute_preemption: 0,  // DXGI_COMPUTE_PREEMPTION_DMA_BUFFER_BOUNDARY
    }
}

/// Writes the first `bytes` of the adapter's description to `out`.
///
/// # Safety
/// `this` is our adapter; `out` is null or holds `bytes` bytes.
unsafe fn write_adapter_desc(this: *mut c_void, out: *mut u8, bytes: usize) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: our adapter.
    let desc = adapter_desc(unsafe { device_of(this) });
    // SAFETY: `desc` is at least `bytes` long; the caller's out pointer.
    unsafe { std::ptr::copy_nonoverlapping((&raw const desc).cast::<u8>(), out, bytes) };
    S_OK
}

unsafe extern "system" fn dxgi_adapter_get_desc(this: *mut c_void, out: *mut u8) -> i32 {
    // SAFETY: as the method's.
    unsafe { write_adapter_desc(this, out, ADAPTER_DESC_BYTES) }
}

unsafe extern "system" fn dxgi_adapter_get_desc1(this: *mut c_void, out: *mut u8) -> i32 {
    // SAFETY: as the method's.
    unsafe { write_adapter_desc(this, out, ADAPTER_DESC1_BYTES) }
}

unsafe extern "system" fn dxgi_adapter_get_desc2(this: *mut c_void, out: *mut u8) -> i32 {
    // SAFETY: as the method's.
    unsafe { write_adapter_desc(this, out, std::mem::size_of::<AdapterDesc2>()) }
}

/// `CheckInterfaceSupport(iid, version)`: no D3D10 interfaces, as for a
/// D3D12 adapter on PC.
unsafe extern "system" fn dxgi_adapter_check_interface_support(
    _this: *mut c_void,
    _iid: *const c_void,
    _version: *mut i64,
) -> i32 {
    DXGI_ERROR_UNSUPPORTED
}

// ---------------------------------------------------------------------------
// IDXGIOutput (console)
// ---------------------------------------------------------------------------

pub static DXGI_OUTPUT_VTABLE: [VTableSlot; DXGI_OUTPUT_VTABLE_LEN] = {
    let mut vt = dxgi_base::<DXGI_OUTPUT_VTABLE_LEN>(slot!(dxgi_output_qi));
    vt[SLOT_DXGI_GET_PARENT] = slot!(parent_adapter);
    vt[7] = slot!(dxgi_output_get_desc);
    vt[8] = slot!(dxgi_output_mode_list);
    vt[9] = slot!(dxgi_output_closest_mode);
    vt[10] = slot!(dxgi_output_wait_for_vblank);
    // 11..18 (ownership, gamma, display surface, frame statistics) stay
    // E_NOTIMPL.
    vt[19] = slot!(dxgi_output_refresh_rate);
    vt[20] = slot!(dxgi_output_aspect_ratio);
    vt[21] = slot!(dxgi_output_mode_list_x);
    vt
};

unsafe extern "system" fn dxgi_output_qi(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: as the method's.
    unsafe { qi_own(this, riid, out, &OUTPUT_IIDS) }
}

/// `DXGI_OUTPUT_DESC`.
#[repr(C)]
struct OutputDesc {
    device_name: [u16; 32],
    desktop: [i32; 4],
    attached_to_desktop: i32,
    rotation: u32,
    monitor: usize,
}
const _: () = assert!(std::mem::size_of::<OutputDesc>() == 96);

unsafe extern "system" fn dxgi_output_get_desc(_this: *mut c_void, out: *mut OutputDesc) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let mut device_name = [0u16; 32];
    for (d, s) in device_name.iter_mut().zip(r"\\.\DISPLAY1".encode_utf16()) {
        *d = s;
    }
    let (w, h, _) = active_display_mode();
    let desc = OutputDesc {
        device_name,
        desktop: [0, 0, w as i32, h as i32],
        attached_to_desktop: 1,
        rotation: 1, // DXGI_MODE_ROTATION_IDENTITY
        monitor: 0,
    };
    // SAFETY: the title's out pointer.
    unsafe { out.write_unaligned(desc) };
    S_OK
}

/// `DXGI_MODE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModeDesc {
    pub width: u32,
    pub height: u32,
    pub refresh: [u32; 2],
    pub format: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
}

/// The console's mode (`GetDisplayModeListX`): the PC's, then flags
/// (0x1: variable refresh rate, which this display does not have).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsoleMode {
    pub mode: ModeDesc,
    pub flags: u32,
}
const _: () = {
    assert!(std::mem::size_of::<ModeDesc>() == 28);
    assert!(std::mem::size_of::<ConsoleMode>() == 32);
};

/// The display's mode in `format`.
fn mode(format: u32) -> ModeDesc {
    let (width, height, refresh_hz) = active_display_mode();
    ModeDesc {
        width,
        height,
        refresh: [refresh_hz, 1],
        format,
        scanline_ordering: DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE,
        scaling: 0,
    }
}

/// A mode list as both list methods write it: the count alone when `modes`
/// is null, else as many modes as fit, with `DXGI_ERROR_MORE_DATA` when not
/// all do.
///
/// # Safety
/// `count` is null or writable; `modes` is null or holds `*count` entries.
unsafe fn write_list<T: Copy>(count: *mut u32, modes: *mut T, all: &[T]) -> i32 {
    if count.is_null() {
        return DXGI_ERROR_INVALID_CALL;
    }
    let n = all.len() as u32;
    if modes.is_null() {
        // SAFETY: the caller's contract.
        unsafe { count.write_unaligned(n) };
        return S_OK;
    }
    // SAFETY: as above.
    let room = unsafe { count.read_unaligned() }.min(n);
    for (i, m) in all.iter().take(room as usize).enumerate() {
        // SAFETY: `room` entries fit.
        unsafe { modes.add(i).write_unaligned(*m) };
    }
    // SAFETY: as above.
    unsafe { count.write_unaligned(room) };
    if room < n { DXGI_ERROR_MORE_DATA } else { S_OK }
}

/// `GetDisplayModeList(format, flags, count, modes)`: the one mode, in the
/// format asked for.
unsafe extern "system" fn dxgi_output_mode_list(
    _this: *mut c_void,
    format: u32,
    _flags: u32,
    count: *mut u32,
    modes: *mut ModeDesc,
) -> i32 {
    // SAFETY: the title's count and array.
    unsafe { write_list(count, modes, &[mode(format)]) }
}

/// `GetDisplayModeListX(format, flags, count, modes)`: the console's form,
/// 32-byte modes with flags. The title asks with format 0 and looks for a
/// 120 Hz mode; there is none, so it paces at 60.
unsafe extern "system" fn dxgi_output_mode_list_x(
    _this: *mut c_void,
    format: u32,
    _flags: u32,
    count: *mut u32,
    modes: *mut ConsoleMode,
) -> i32 {
    let m = ConsoleMode {
        mode: mode(format),
        flags: 0,
    };
    // SAFETY: the title's count and array.
    unsafe { write_list(count, modes, &[m]) }
}

/// `FindClosestMatchingMode(wanted, closest, device)`: the one mode, in the
/// format asked for (RGBA8 for none).
unsafe extern "system" fn dxgi_output_closest_mode(
    _this: *mut c_void,
    wanted: *const ModeDesc,
    closest: *mut ModeDesc,
    _device: *mut c_void,
) -> i32 {
    if wanted.is_null() || closest.is_null() {
        return DXGI_ERROR_INVALID_CALL;
    }
    // SAFETY: the title's description.
    let format = match unsafe { wanted.read_unaligned() }.format {
        0 => DXGI_FORMAT_R8G8B8A8_UNORM,
        f => f,
    };
    // SAFETY: the title's out pointer.
    unsafe { closest.write_unaligned(mode(format)) };
    S_OK
}

/// `WaitForVBlank()`: until the next tick of a 60 Hz clock started at the
/// first wait.
unsafe extern "system" fn dxgi_output_wait_for_vblank(_this: *mut c_void) -> i32 {
    static START: OnceLock<Instant> = OnceLock::new();
    let start = *START.get_or_init(Instant::now);
    let (_, _, refresh_hz) = active_display_mode();
    let period = Duration::from_nanos(1_000_000_000 / u64::from(refresh_hz));
    let elapsed = start.elapsed().as_nanos();
    let next = (elapsed / period.as_nanos() + 1) * period.as_nanos();
    std::thread::sleep(Duration::from_nanos((next - elapsed) as u64));
    S_OK
}

/// `GetRefreshRate(out)`: the display's current rate.
unsafe extern "system" fn dxgi_output_refresh_rate(_this: *mut c_void, out: *mut [u32; 2]) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's out pointer.
    let (_, _, refresh_hz) = active_display_mode();
    unsafe { out.write_unaligned([refresh_hz, 1]) };
    S_OK
}

/// `GetAspectRatio(out)`: the mode's own, 16:9.
unsafe extern "system" fn dxgi_output_aspect_ratio(_this: *mut c_void, out: *mut [u32; 2]) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's out pointer.
    unsafe { out.write_unaligned([16, 9]) };
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    type Qi = unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32;
    type GetObj = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
    type EnumOutputs = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type ModeListX =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut u32, *mut ConsoleMode) -> i32;

    /// Slot `i` of `obj`'s table as `F`.
    unsafe fn method<F: Copy>(obj: *mut c_void, i: usize) -> F {
        let vt = unsafe { obj.cast::<*const VTableSlot>().read() };
        let f = unsafe { (*vt.add(i)).0 };
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// The title's display setup, by slot: device → `IDXGIDevice` →
    /// `GetAdapter` (7) → `EnumOutputs(0)` (7) → `GetDisplayModeListX` (21).
    /// Before, the device answered the IID with itself, slot 7 was
    /// `GetNodeCount`, and the adapter stayed null.
    #[test]
    fn title_walks_device_adapter_output_and_reads_modes() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let refs = || unsafe { (*dev.cast::<ComBase>()).refs.load(Ordering::Relaxed) };
        assert_eq!(refs(), 1);
        unsafe {
            let mut dxgi = std::ptr::null_mut();
            let qi: Qi = method(dev, 0);
            assert_eq!(qi(dev, IID_DXGI_DEVICE.as_ptr().cast(), &mut dxgi), S_OK);
            assert!(!dxgi.is_null() && dxgi != dev);

            let mut adapter = std::ptr::null_mut();
            let get_adapter: GetObj = method(dxgi, 7);
            assert_eq!(get_adapter(dxgi, &mut adapter), S_OK);
            assert!(!adapter.is_null());

            let mut output = std::ptr::null_mut();
            let enum_outputs: EnumOutputs = method(adapter, 7);
            assert_eq!(enum_outputs(adapter, 1, &mut output), DXGI_ERROR_NOT_FOUND);
            assert_eq!(enum_outputs(adapter, 0, &mut output), S_OK);
            assert!(!output.is_null());

            let list: ModeListX = method(output, 21);
            let mut count = 0u32;
            assert_eq!(list(output, 0, 0, &mut count, std::ptr::null_mut()), S_OK);
            assert_eq!(count, 1);
            let mut modes = [ConsoleMode {
                mode: mode(0),
                flags: 9,
            }; 2];
            count = 2;
            assert_eq!(list(output, 0, 0, &mut count, modes.as_mut_ptr()), S_OK);
            assert_eq!(count, 1);
            let (exp_w, exp_h, exp_hz) = active_display_mode();
            assert_eq!(modes[0].mode.refresh, [exp_hz, 1]);
            assert_eq!(
                (modes[0].mode.width, modes[0].mode.height, modes[0].flags),
                (exp_w, exp_h, 0)
            );

            // The DXGI view gives the D3D12 device back.
            let mut back = std::ptr::null_mut();
            let view_qi: Qi = method(dxgi, 0);
            assert_eq!(
                view_qi(dxgi, console::DEVICE_IIDS[11].as_ptr().cast(), &mut back),
                S_OK
            );
            assert_eq!(back, dev);
            com_release(back);

            // Each object holds the device until released.
            assert_eq!(refs(), 4);
            for o in [output, adapter, dxgi] {
                assert_eq!(com_release(o), 0);
            }
        }
        assert_eq!(refs(), 1);
        unsafe { com_release(dev) };
    }

    #[test]
    fn adapter_descriptions_are_prefixes_of_desc2() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let mut adapter = std::ptr::null_mut();
        unsafe {
            assert_eq!(new_adapter(dev, &mut adapter), S_OK);
            let mut buf = [0xAAu8; 320];
            assert_eq!(dxgi_adapter_get_desc(adapter, buf.as_mut_ptr()), S_OK);
            assert_eq!(&buf[304..], &[0xAA; 16]);
            assert_eq!(
                u32::from_le_bytes(buf[256..260].try_into().unwrap()),
                VENDOR_AMD
            );
            assert_eq!(
                u32::from_le_bytes(buf[296..300].try_into().unwrap()),
                0x5354_5241
            );
            com_release(adapter);
            com_release(dev);
        }
    }

    #[test]
    fn console_device_qi_rejects_unsupported_dxgi_device3_and_adapter_returns_factory() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        // IDXGIDevice3: must return E_NOINTERFACE (not the D3D12 device).
        let iid_dxgi_device3 = guid(
            0x6007896c,
            0x3244,
            0x4afd,
            [0xbf, 0x18, 0xa6, 0xd3, 0xbe, 0xda, 0x50, 0x23],
        );
        unsafe {
            let qi: Qi = method(dev, 0);
            let mut out = dev;
            assert_eq!(
                qi(dev, iid_dxgi_device3.as_ptr().cast(), &mut out),
                E_NOINTERFACE
            );
            assert!(out.is_null());

            let mut unk = std::ptr::null_mut();
            assert_eq!(qi(dev, IID_IUNKNOWN.as_ptr().cast(), &mut unk), S_OK);
            assert_eq!(unk, dev);
            com_release(unk);

            let mut dxgi = std::ptr::null_mut();
            assert_eq!(qi(dev, IID_DXGI_DEVICE2.as_ptr().cast(), &mut dxgi), S_OK);
            assert!(!dxgi.is_null() && dxgi != dev);

            let mut adapter = std::ptr::null_mut();
            let get_adapter: GetObj = method(dxgi, 7);
            assert_eq!(get_adapter(dxgi, &mut adapter), S_OK);

            let mut factory = std::ptr::null_mut();
            let get_parent: Qi = method(adapter, SLOT_DXGI_GET_PARENT);
            assert_eq!(
                get_parent(adapter, IID_DXGI_FACTORY2.as_ptr().cast(), &mut factory),
                S_OK
            );
            assert!(!factory.is_null());

            let enum_adapters: EnumOutputs = method(factory, 7);
            let enum_adapters1: EnumOutputs = method(factory, 12);
            let mut adapter0 = std::ptr::null_mut();
            assert_eq!(enum_adapters(factory, 0, &mut adapter0), S_OK);
            assert!(!adapter0.is_null());
            let mut stale = adapter0;
            assert_eq!(enum_adapters1(factory, 1, &mut stale), DXGI_ERROR_NOT_FOUND);
            assert!(stale.is_null());

            for o in [adapter0, factory, adapter, dxgi] {
                assert_eq!(com_release(o), 0);
            }
            com_release(dev);
        }
    }

    #[test]
    fn dxgi_factory_vtable_has_room_for_higher_factory_interfaces() {
        assert!(DXGI_FACTORY_VTABLE.len() >= 40);
        assert!(DXGI_DEVICE_VTABLE.len() >= 32);
        assert!(DXGI_ADAPTER_VTABLE.len() >= 24);
        assert!(DXGI_OUTPUT_VTABLE.len() >= 32);
        let dev = StandardDevice::new_headless() as *mut c_void;
        unsafe {
            let mut dxgi = std::ptr::null_mut();
            assert_eq!(hand_out_dxgi_device(dev, &mut dxgi), S_OK);
            let mut adapter = std::ptr::null_mut();
            let get_adapter: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                method(dxgi, 7);
            assert_eq!(get_adapter(dxgi, &mut adapter), S_OK);
            let mut factory = std::ptr::null_mut();
            let get_parent: unsafe extern "system" fn(
                *mut c_void,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = method(adapter, SLOT_DXGI_GET_PARENT);
            assert_eq!(
                get_parent(adapter, IID_DXGI_FACTORY2.as_ptr().cast(), &mut factory),
                S_OK
            );
            // Calling an unimplemented IDXGIFactory2 slot (e.g. slot 24) hits E_NOTIMPL safely.
            let unimpl: unsafe extern "system" fn(*mut c_void) -> i32 = method(factory, 24);
            assert_eq!(unimpl(factory), E_NOTIMPL);
            for o in [factory, adapter, dxgi] {
                assert_eq!(com_release(o), 0);
            }
            com_release(dev);
        }
    }
}
