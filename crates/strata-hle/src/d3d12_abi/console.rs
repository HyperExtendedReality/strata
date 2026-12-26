//! The console (`D3D12.X`) table layouts of the device, command queue and
//! graphics command list, for titles that create their device with
//! `d3d12_xs!D3D12XboxCreateDevice`.
//!
//! The PC tables in the parent module follow `d3d12.h`. The console's
//! differ, and a console title calls by slot:
//!
//! * device: PC order through `GetAdapterLuid` (43), then 39 console
//!   methods (`CreatePlacedResourceX` .. `CreateCounterSetX`, 44..82), then
//!   the PC `ID3D12Device1`.. methods 39 slots later than on PC (83..), with
//!   more console methods among the later levels;
//! * command list: `BeginQuery` .. `SetPredication` sit before
//!   `SetDescriptorHeaps` (28..31), the console methods follow
//!   `ExecuteIndirect`, and the PC `ID3D12GraphicsCommandList1`.. methods
//!   come after them (107..);
//! * queue and list both gained `InsertGpuMarker` and `InsertTimingMarker`
//!   in GXDK edition 250400 (April 2025): titles built with it or later
//!   ("marked") have every later method two slots further on.
//!
//! The layouts are the console ones. Method names below are the marked layout's.
//!
//! The objects behind the console tables are the parent module's: a console
//! slot points at the PC implementation of the same method, or at a small
//! adapter for a console-only method. Every other slot is a trap that logs
//! the interface, slot, method and first arguments once and fails with
//! `E_NOTIMPL`, so a run names the next method to write instead of calling
//! whatever a PC table has at that slot.
//!
//! The device object also carries what titles' inlined code reads from it:
//! `+0x8` zero (device index and flag bits; the reference count lives at
//! `+0xC`), `+0x10` the GPU address of a zeroed constant buffer for null
//! views, and `+0x18` a non-zero out-of-line flag, which sends constant
//! buffer view writes and descriptor copies through the table.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::*;

/// Slots in every console table (longer than any interface we know, so a
/// method a newer title adds traps instead of running off the table).
pub const CONSOLE_VTABLE_LEN: usize = 160;
/// Slots of the console queue table.
pub const CONSOLE_QUEUE_VTABLE_LEN: usize = 46;

/// PC `ID3D12Device1`.. methods sit this many slots later on the console.
pub const DEVICE1_SHIFT: usize = 39;
/// Size of the zeroed constant buffer behind null constant buffer views
/// (the largest a view can address: 4096 constants of 16 bytes).
pub const NULL_CONSTANT_BUFFER_BYTES: u64 = 64 * 1024;
/// The device interface version the console layouts follow (2.4).
pub const CHECKED_VERSION: u32 = 0x0002_0004;
/// The first GXDK edition whose queues and lists have the two marker
/// methods (April 2025).
pub const FIRST_MARKED_EDITION: u32 = 250_400;

const S_FALSE: i32 = 1;
const IFACE_DEVICE: usize = 0;
const IFACE_QUEUE: usize = 1;
const IFACE_LIST: usize = 2;
const IFACE_FENCE: usize = 3;
const IFACE_RESOURCE: usize = 4;
const IFACE_HEAP: usize = 5;
const IFACE_DESCRIPTOR_HEAP: usize = 6;
const IFACE_ROOT_SIGNATURE: usize = 7;
const IFACE_PIPELINE_STATE: usize = 8;
const IFACE_ALLOCATOR: usize = 9;
const IFACE_DMA_LIST: usize = 10;
const IFACE_COUNT: usize = 11;
const IFACE_NAMES: [&str; IFACE_COUNT] = [
    "ID3D12Device (console)",
    "ID3D12CommandQueue (console)",
    "ID3D12GraphicsCommandList (console)",
    "ID3D12Fence (console)",
    "ID3D12Resource (console)",
    "ID3D12Heap (console)",
    "ID3D12DescriptorHeap (console)",
    "ID3D12RootSignature (console)",
    "ID3D12PipelineState (console)",
    "ID3D12CommandAllocator (console)",
    "ID3D12XboxDmaCommandList",
];

// ============================================================================
// Table generation
// ============================================================================

/// The generation of the console queue and list tables a title was built
/// against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Edition {
    /// Before GXDK 250400: no `InsertGpuMarker` / `InsertTimingMarker`.
    Unmarked,
    /// GXDK 250400 and later (the default when a title records none).
    #[default]
    Marked,
}

impl Edition {
    /// The tables of a title built with GXDK `edition` (`250400` and later
    /// are marked).
    pub fn of_gxdk(edition: u32) -> Self {
        if edition >= FIRST_MARKED_EDITION {
            Edition::Marked
        } else {
            Edition::Unmarked
        }
    }
}

/// The title's GXDK edition (0 until the loader finds one).
static TITLE_GXDK_EDITION: AtomicU32 = AtomicU32::new(0);

/// Records the GXDK edition the title was built with (the first one counts).
pub fn set_title_gxdk_edition(edition: u32) {
    let _ = TITLE_GXDK_EDITION.compare_exchange(0, edition, Ordering::AcqRel, Ordering::Acquire);
}

/// Set when the title made its device as `ID3D12Device11`, which only titles
/// built with the marked layouts ask for.
static ASKED_FOR_DEVICE11: AtomicBool = AtomicBool::new(false);

/// `ID3D12Device11`, the newest device interface.
const IID_DEVICE11: [u8; 16] = DEVICE_IIDS[11];

/// The table generation for the title's queues and lists.
pub fn title_edition() -> Edition {
    if ASKED_FOR_DEVICE11.load(Ordering::Acquire) {
        return Edition::Marked;
    }
    match TITLE_GXDK_EDITION.load(Ordering::Acquire) {
        0 => Edition::Marked,
        e => Edition::of_gxdk(e),
    }
}

/// The GXDK edition an `.xbld` section records, as the build tools write it:
/// `_xbld_edition_sdktype=GXDK,<edition>`.
pub fn gxdk_edition_of_xbld(section: &[u8]) -> Option<u32> {
    const KEY: &[u8] = b"_xbld_edition_sdktype=GXDK,";
    let at = section.windows(KEY.len()).position(|w| w == KEY)? + KEY.len();
    let digits: Vec<u8> = section[at..]
        .iter()
        .copied()
        .take_while(u8::is_ascii_digit)
        .collect();
    std::str::from_utf8(&digits).ok()?.parse().ok()
}

/// The GXDK edition recorded in the first `.xbld` section of a mapped image
/// that has one.
///
/// # Safety
/// `base` is a mapped PE image of at least `size` readable bytes.
pub unsafe fn gxdk_edition_in_image(base: *const u8, size: usize) -> Option<u32> {
    if base.is_null() || size < 0x40 {
        return None;
    }
    // SAFETY: the caller's mapped image, `size` bytes.
    let image = unsafe { std::slice::from_raw_parts(base, size) };
    let u16_at = |o: usize| {
        image
            .get(o..o + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |o: usize| {
        image
            .get(o..o + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let pe = u32_at(0x3c)? as usize;
    if image.get(pe..pe + 4)? != b"PE\0\0" {
        return None;
    }
    let sections = usize::from(u16_at(pe + 6)?);
    let table = pe + 24 + usize::from(u16_at(pe + 20)?);
    (0..sections).find_map(|i| {
        let header = table + 40 * i;
        if image.get(header..header + 8)? != b".xbld\0\0\0" {
            return None;
        }
        let len = u32_at(header + 8)? as usize;
        let va = u32_at(header + 12)? as usize;
        gxdk_edition_of_xbld(image.get(va..va.checked_add(len)?.min(size))?)
    })
}

// ============================================================================
// Traps
// ============================================================================

static REPORTED: [[AtomicBool; CONSOLE_VTABLE_LEN]; IFACE_COUNT] =
    [const { [const { AtomicBool::new(false) }; CONSOLE_VTABLE_LEN] }; IFACE_COUNT];

/// The marked layout's method at `slot` of interface `iface`.
pub fn method_name(iface: usize, slot: usize) -> &'static str {
    let names: &[&str] = match iface {
        IFACE_DEVICE => &DEVICE_METHODS,
        IFACE_QUEUE => &QUEUE_METHODS,
        IFACE_LIST => &LIST_METHODS,
        IFACE_FENCE => &FENCE_METHODS,
        IFACE_RESOURCE => &RESOURCE_METHODS,
        IFACE_HEAP => &HEAP_METHODS,
        IFACE_DESCRIPTOR_HEAP => &DESCRIPTOR_HEAP_METHODS,
        IFACE_ROOT_SIGNATURE => &ROOT_SIGNATURE_METHODS,
        IFACE_PIPELINE_STATE => &PIPELINE_STATE_METHODS,
        IFACE_ALLOCATOR => &ALLOCATOR_METHODS,
        IFACE_DMA_LIST => &DMA_LIST_METHODS,
        _ => &[],
    };
    names
        .get(slot)
        .copied()
        .unwrap_or("(past the known interface)")
}

/// A console slot without an implementation: logs once, fails.
unsafe extern "system" fn missing<const IFACE: usize, const SLOT: usize>(
    this: *mut c_void,
    second: usize,
    third: usize,
    fourth: usize,
) -> i32 {
    if !REPORTED[IFACE][SLOT].swap(true, Ordering::Relaxed) {
        crate::crash::log_line(&format!(
            "{}: method {} (slot {SLOT}, +{:#x}) is not implemented; args {this:p}, {second:#x}, {third:#x}, {fourth:#x}",
            IFACE_NAMES[IFACE],
            method_name(IFACE, SLOT),
            SLOT * 8,
        ));
    }
    E_NOTIMPL
}

macro_rules! missing_slots {
    ($iface:ident; $($slot:literal)*) => {
        [$(VTableSlot(missing::<$iface, $slot> as *const ())),*]
    };
}

/// A table whose every slot is a [`missing`] trap.
const fn missing_table<const IFACE: usize>() -> [VTableSlot; CONSOLE_VTABLE_LEN] {
    missing_slots!(IFACE;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    )
}

/// Copies `pc[from..=to]` to `vt[at..]`.
const fn copy_run(
    vt: &mut [VTableSlot; CONSOLE_VTABLE_LEN],
    at: usize,
    pc: &[VTableSlot],
    from: usize,
    to: usize,
) {
    let mut i = from;
    while i <= to {
        vt[at + i - from] = pc[i];
        i += 1;
    }
}

/// The unmarked form of a marked table: the two marker slots at `markers`
/// and `markers + 1` removed, every later method two slots earlier.
const fn unmarked<const IFACE: usize, const N: usize>(
    marked: &[VTableSlot; N],
    markers: usize,
) -> [VTableSlot; N] {
    let traps = missing_table::<IFACE>();
    let mut vt = [traps[0]; N];
    let mut i = 0;
    while i < N {
        vt[i] = if i < markers {
            marked[i]
        } else if i + 2 < N {
            marked[i + 2]
        } else {
            traps[i]
        };
        i += 1;
    }
    vt
}

// ============================================================================
// Device
// ============================================================================

/// The console device table.
pub static CONSOLE_DEVICE_VTABLE: [VTableSlot; CONSOLE_VTABLE_LEN] = {
    let mut vt = missing_table::<IFACE_DEVICE>();
    copy_run(&mut vt, 0, &DEVICE_TABLE, 0, DEVICE_SLOT_GET_ADAPTER_LUID);
    copy_run(
        &mut vt,
        DEVICE_SLOT_GET_ADAPTER_LUID + 1 + DEVICE1_SHIFT,
        &DEVICE_TABLE,
        DEVICE_SLOT_GET_ADAPTER_LUID + 1,
        DEVICE_VTABLE_LEN - 1,
    );
    vt[DEVICE_SLOT_CREATE_DESCRIPTOR_HEAP] = slot!(dev_create_descriptor_heap_x);
    vt[DEVICE_SLOT_GET_ADAPTER_LUID] = slot!(dev_get_adapter_luid_x);
    vt[48] = slot!(dev_create_command_queue_x);
    vt[49] = slot!(dev_accept_x); // SetDriverHintX
    vt[50] = slot!(dev_accept_x); // SetHangCallbacksX
    vt[52] = slot!(dev_accept_x); // SetDebugFlagsX
    vt[53] = slot!(dev_get_debug_flags_x);
    vt[54] = slot!(dev_accept_x); // SetDebugCallbackX
    vt[57] = slot!(dev_deserialize_pipeline_x);
    vt[58] = slot!(dev_accept_x); // EnableManualGraphicsTLBInvalidationX
    vt[61] = slot!(dev_create_sampler_x);
    vt[67] = slot!(dev_deserialize_pipeline_x);
    vt[68] = slot!(dev_get_gpu_hardware_configuration_x);
    vt[70] = slot!(dev_create_placed_raw_srv_x);
    vt[71] = slot!(dev_create_placed_raw_uav_x);
    vt[72] = slot!(dev_accept_x); // SetGpuMemoryPriorityX
    vt[69] = slot!(dev_set_debug_error_filter_x);
    vt[62] = slot!(dev_create_compute_pipeline_state_x);
    vt[73] = slot!(dev_create_command_list_x);
    vt[74] = slot!(dev_register_page_pool_x);
    vt[75] = slot!(dev_unregister_page_pool_x);
    // CreateCommittedResourceX: PC's arguments; its description adds
    // compression options Strata has no use for.
    vt[76] = slot!(dev_create_committed_resource);
    vt[78] = slot!(dev_set_frame_interval_x);
    vt[79] = slot!(dev_schedule_frame_event_x);
    vt[80] = slot!(dev_wait_frame_event_x);
    vt[81] = slot!(dev_get_frame_statistics_x);
    vt[108] = slot!(dev_get_resource_allocation_info2);
    vt[127] = slot!(dev_create_committed_resource3);
    vt[133] = slot!(dev_create_placed_resource_x1);
    // Filled to match the console device (GDK 261000 names, same marked slots).
    // CreatePlacedResourceX(address, desc, state, clear, riid, out): X1's arguments, a state where
    // X1 has a layout; neither is used.
    vt[44] = slot!(dev_create_placed_resource_x1);
    vt[60] = slot!(dev_create_graphics_pipeline_state_x);
    vt[82] = slot!(dev_create_counter_set_x);
    vt[105] = slot!(dev_accept_x); // SetBackgroundProcessingMode
    // CreateCommittedResource2: CreateCommittedResource1's arguments, with
    // the description's longer form (it starts as PC's).
    vt[109] = slot!(dev_create_committed_resource1);
    // CreatePlacedResource1 and GetCopyableFootprints1: PC's arguments, the
    // longer description.
    vt[110] = slot!(dev_create_placed_resource);
    vt[112] = slot!(dev_get_copyable_footprints);
    vt[119] = slot!(dev_accept_x); // AddBlobToGpuHangDumpX
    vt[120] = slot!(dev_register_page_pool2_x);
    vt[121] = slot!(dev_accept_x); // SetShaderRecompileCallbackX
    vt[122] = slot!(dev_accept_x); // SetCompileTimeShaderPdbPathX
    vt[124] = slot!(dev_create_command_queue1);
    vt[128] = slot!(dev_create_placed_resource2);
    vt[130] = slot!(dev_create_sampler2);
    vt[131] = slot!(dev_accept_x); // EnableLiveDebuggingX
    vt[135] = slot!(dev_accept_x); // IsLiveDebugServerActiveX: FALSE
    vt
};

/// Whether the entire `[address, address + size)` span is committed, writable
/// memory across one or more contiguous `VirtualQuery` regions.
#[cfg(windows)]
fn writable_range(address: u64, size: u64) -> bool {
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
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_WRITECOPY: u32 = 0x08;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;

    if address == 0 || size == 0 {
        return false;
    }
    let Ok(mut cur) = usize::try_from(address) else {
        return false;
    };
    let Ok(mut remaining) = usize::try_from(size) else {
        return false;
    };
    if cur.checked_add(remaining).is_none() {
        return false;
    }
    while remaining > 0 {
        let mut info = std::mem::MaybeUninit::<Mbi>::zeroed();
        // SAFETY: `VirtualQuery` only inspects the address space and writes `Mbi`.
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
        // SAFETY: initialized by `VirtualQuery`.
        let info = unsafe { info.assume_init() };
        if info.state != MEM_COMMIT || (info.protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0 {
            return false;
        }
        let low_prot = info.protect & 0xff;
        if !matches!(
            low_prot,
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        ) {
            return false;
        }
        let region_end = info.base.saturating_add(info.region_size);
        let avail = region_end.saturating_sub(cur);
        if avail == 0 {
            return false;
        }
        if avail >= remaining {
            return true;
        }
        remaining -= avail;
        cur = match cur.checked_add(avail) {
            Some(next) => next,
            None => return false,
        };
    }
    true
}

/// Checks whether a console `CreateDescriptorHeap` descriptor carries the
/// Xbox 32-byte extended tail (`address: u64` at `+0x10`, `size: u64` at `+0x18`)
/// pointing to a valid writable backing range of `num_descriptors * stride` bytes.
#[cfg(windows)]
fn try_console_descriptor_heap_range(
    desc: *const DescriptorHeapDesc,
    d: &DescriptorHeapDesc,
) -> Option<(u64, u64)> {
    const SHADER_VISIBLE: u32 = 1;
    if d.heap_type > HEAP_TYPE_DSV || (d.flags & !SHADER_VISIBLE) != 0 || d.num_descriptors == 0 {
        return None;
    }
    let stride = u64::from(descriptor_increment(d.heap_type));
    let expected_size = u64::from(d.num_descriptors).checked_mul(stride)?;
    if expected_size == 0 || expected_size > isize::MAX as u64 {
        return None;
    }
    let tail_addr = (desc as usize).checked_add(std::mem::size_of::<DescriptorHeapDesc>())?;
    let tail = crate::crash::read_process_bytes(tail_addr, 16)?;
    let address = u64::from_le_bytes(tail[0..8].try_into().ok()?);
    let size = u64::from_le_bytes(tail[8..16].try_into().ok()?);
    let aligned_size = expected_size.checked_next_multiple_of(65_536);
    let size_ok = size == expected_size || aligned_size.is_some_and(|a| size == a);
    if address == 0 || !size_ok || address.checked_add(size).is_none() {
        return None;
    }
    if crate::xmem_reserve::range_tracked(address, size) {
        let _ = crate::thunks::ensure_xmem_reserved_committed(address, size);
    }
    if strata_gpu::guard_blocks::enabled() {
        strata_gpu::guard_blocks::open_for_kernel(address as usize, size as usize, false);
    }
    crate::tex_watch::open(address, size, false);
    if !writable_range(address, size) {
        return None;
    }
    Some((address, size))
}

#[cfg(not(windows))]
fn try_console_descriptor_heap_range(
    _desc: *const DescriptorHeapDesc,
    _d: &DescriptorHeapDesc,
) -> Option<(u64, u64)> {
    None
}

/// Console `ID3D12Device::CreateDescriptorHeap` (slot 14): honors the Xbox
/// 32-byte extended descriptor (`DescriptorHeapDesc` + `address: u64` +
/// `size: u64`) when the tail matches `num_descriptors * stride` and points to
/// committed writable title memory, so `GetCPUDescriptorHandleForHeapStart()`
/// returns the title's backing address. Plain 16-byte PC descriptors fall back
/// to `dev_create_descriptor_heap`.
unsafe extern "system" fn dev_create_descriptor_heap_x(
    this: *mut c_void,
    desc: *const DescriptorHeapDesc,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return unsafe { dev_create_descriptor_heap(this, desc, riid, out) };
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    if let Some((address, size)) = try_console_descriptor_heap_range(desc, &d) {
        if d.heap_type == 0 {
            strata_gpu::texture::note_heap(address, d.num_descriptors);
            crate::crash::log_line(&format!(
                "descriptor heap: {} resources at {address:#x}, flags {:#x}",
                d.num_descriptors, d.flags
            ));
        }
        let mem = Block {
            console_va: address,
            host: address,
            gpu_va: address,
            size,
            owned: false,
            uma: false,
        };
        let inner = DescriptorHeapInner {
            desc: d,
            mem,
            _owned: None,
        };
        return unsafe { hand_out(Com::boxed(&DESCRIPTOR_HEAP_VTABLE, this, inner), out) };
    }
    unsafe { dev_create_descriptor_heap(this, desc, riid, out) }
}

/// `CreateGraphicsPipelineStateX(desc, extension count, extensions, riid,
/// out)`: PC's description; the extensions tune the console's compiler and
/// scheduler, which the host does its own way.
unsafe extern "system" fn dev_create_graphics_pipeline_state_x(
    this: *mut c_void,
    desc: *const GraphicsPipelineStateDesc,
    _extensions: u32,
    _extended: *const u8,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: the title's arguments, passed on.
    unsafe { dev_create_graphics_pso(this, desc, riid, out) }
}

/// `CreateCounterSetX(desc, riid, out)`: the console GPU's performance
/// counters, which the host does not have. Titles go on without them.
unsafe extern "system" fn dev_create_counter_set_x(
    _this: *mut c_void,
    _desc: *const c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { out.write_unaligned(std::ptr::null_mut()) };
    }
    E_NOTIMPL
}

/// `RegisterPagePool2X(address, pages, flags, out)`: the flags change
/// nothing a remap here does.
unsafe extern "system" fn dev_register_page_pool2_x(
    this: *mut c_void,
    address: u64,
    pages: u32,
    _flags: u32,
    out: *mut usize,
) -> i32 {
    // SAFETY: RegisterPagePoolX's arguments, passed on.
    unsafe { dev_register_page_pool_x(this, address, pages, out) }
}

/// `CreateCommandQueue1(desc, creator id, riid, out)`: the creator only
/// groups work in PC scheduling.
unsafe extern "system" fn dev_create_command_queue1(
    this: *mut c_void,
    desc: *const D3D12CommandQueueDesc,
    _creator: *const c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: the title's arguments, passed on.
    unsafe { dev_create_command_queue(this, desc, riid, out) }
}

/// `CreatePlacedResource2(heap, offset, desc1, layout, clear, castable
/// count, castable formats, riid, out)`.
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn dev_create_placed_resource2(
    this: *mut c_void,
    heap: *mut c_void,
    offset: u64,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _castable_count: u32,
    _castable: *const u32,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: the description starts as PC's; the rest passed on.
    unsafe { dev_create_placed_resource(this, heap, offset, desc, 0, clear, riid, out) }
}

/// `D3D12_SAMPLER_DESC2` as the console has it: PC's description, then
/// flags.
#[repr(C)]
#[derive(Clone, Copy)]
struct SamplerDesc2 {
    desc: SamplerDesc,
    flags: u32,
}

/// `D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES`.
const SAMPLER_FLAG_NON_NORMALIZED: u32 = 2;
/// `FORCE_UNNORMALIZED`, bit 15 of the sampler's first dword.
const SAMPLER_FORCE_UNNORMALIZED: u32 = 1 << 15;

/// `CreateSampler2(desc2, handle)`: `CreateSampler`, with unnormalized
/// coordinates when asked. A UINT border colour is not encoded here (nor is
/// any border colour by `CreateSampler`).
unsafe extern "system" fn dev_create_sampler2(
    _this: *mut c_void,
    desc: *const SamplerDesc2,
    handle: u64,
) {
    if desc.is_null() || handle == 0 {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let mut s = sampler_descriptor(&d.desc);
    if d.flags & SAMPLER_FLAG_NON_NORMALIZED != 0 {
        s[0] |= SAMPLER_FORCE_UNNORMALIZED;
    }
    // SAFETY: the title's descriptor handle.
    unsafe { (handle as *mut [u32; 4]).write_unaligned(s) };
}

/// `D3D12XBOX_COMMAND_QUEUE_DESC`: engine and queue in place of PC's
/// priority and node mask.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// `CreateCommandQueueX(desc, riid, out)`: one engine runs every queue, so
/// the queue is made as on PC.
unsafe extern "system" fn dev_create_command_queue_x(
    this: *mut c_void,
    desc: *const QueueDescX,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: the title's description (null tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let pc = D3D12CommandQueueDesc {
        list_type: x.kind,
        priority: 0,
        flags: x.flags,
        node_mask: 1,
    };
    unsafe { dev_create_command_queue(this, &pc, riid, out) }
}

/// `D3D12XBOX_COMMAND_LIST_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ListDescX {
    kind: u32,
    flags: u32,
    node_mask: u32,
    barrier_batch: u32,
}

/// `CreateCommandListX(desc, allocator, pipeline, riid, out)`.
unsafe extern "system" fn dev_create_command_list_x(
    this: *mut c_void,
    desc: *const ListDescX,
    allocator: *mut c_void,
    pipeline: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: the title's description (null tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    unsafe { dev_create_command_list(this, x.node_mask, x.kind, allocator, pipeline, riid, out) }
}

/// `SetDebugErrorFilterX`: there is no debug layer to filter.
unsafe extern "system" fn dev_set_debug_error_filter_x(_this: *mut c_void) -> i32 {
    S_OK
}

/// `CreateComputePipelineStateX(desc, extension count, extensions, riid,
/// out)`: the description starts as PC's (root signature, then the shader).
unsafe extern "system" fn dev_create_compute_pipeline_state_x(
    this: *mut c_void,
    desc: *const ComputePipelineStateDesc,
    _extensions: u32,
    _extended: *const u8,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; only the root signature and the shader,
    // the part the console description shares with PC's, are read.
    let (root, cs) = unsafe {
        (
            std::ptr::addr_of!((*desc).root_signature).read_unaligned(),
            std::ptr::addr_of!((*desc).cs).read_unaligned(),
        )
    };
    unsafe { create_compute_pso(this, cs.bytes(), root, out) }
}

/// Registered page pools (`RegisterPagePoolX`): handle → (address, pages).
fn page_pools() -> &'static Mutex<HashMap<usize, (u64, u32)>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, (u64, u32)>>> = OnceLock::new();
    POOLS.get_or_init(Default::default)
}

/// `RegisterPagePoolX(address, pages, out handle)`: physical pages a title
/// maps through later page-mapping calls. Kept by handle.
unsafe extern "system" fn dev_register_page_pool_x(
    _this: *mut c_void,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> i32 {
    if out.is_null() || pages == 0 || address % 0x1_0000 != 0 {
        return E_INVALIDARG;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let handle = NEXT.fetch_add(1, Ordering::Relaxed);
    page_pools()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle, (address, pages));
    // SAFETY: checked non-null.
    unsafe { out.write(handle) };
    S_OK
}

/// `UnregisterPagePoolX(handle)`.
unsafe extern "system" fn dev_unregister_page_pool_x(_this: *mut c_void, handle: usize) -> i32 {
    let removed = page_pools()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle);
    if removed.is_some() {
        S_OK
    } else {
        E_INVALIDARG
    }
}

/// `D3D12_RESOURCE_DESC1`: `D3D12_RESOURCE_DESC` has 52 bytes of fields + 4 bytes
/// trailing padding; `D3D12_RESOURCE_DESC1` places `mip_region: [u32; 3]` at
/// offset 52..64, total 64 bytes.
const RESOURCE_DESC1_BYTES: usize = 64;
const _: () = assert!(std::mem::size_of::<ResourceDesc>() == 56);

/// `GetResourceAllocationInfo2(visible mask, count, descs1, each1)`, a
/// struct-returning method: the result pointer and `this` arrive in either
/// order, as for [`dev_get_resource_allocation_info`].
unsafe extern "system" fn dev_get_resource_allocation_info2(
    arg0: *mut c_void,
    arg1: *mut c_void,
    _visible: u32,
    count: u32,
    descs: *const u8,
    each: *mut [u64; 3],
) -> *mut ResourceAllocationInfo {
    let (_this, out) = this_and_out::<ResourceAllocationInfo>(arg0, arg1, &device_tables());
    let mut offset = 0u64;
    let mut max_align = 65_536u64;
    if !descs.is_null() {
        for i in 0..count as usize {
            // SAFETY: the title's `count` descriptions, `RESOURCE_DESC1_BYTES`
            // apart; each starts with a PC description.
            let desc = unsafe {
                descs
                    .add(i * RESOURCE_DESC1_BYTES)
                    .cast::<ResourceDesc>()
                    .read_unaligned()
            };
            let (size, align) = aligned_resource_size(&desc);
            offset = offset.checked_next_multiple_of(align).unwrap_or(u64::MAX);
            if !each.is_null() {
                // SAFETY: the title's `count` D3D12_RESOURCE_ALLOCATION_INFO1s.
                unsafe { each.add(i).write_unaligned([offset, align, size]) };
            }
            offset = offset.saturating_add(size);
            max_align = max_align.max(align);
        }
    }
    if !out.is_null() {
        // SAFETY: the title's result buffer.
        unsafe {
            out.write_unaligned(ResourceAllocationInfo {
                size: offset,
                alignment: max_align,
            })
        };
    }
    out
}

/// `CreateCommittedResource3(heap, flags, desc1, layout, clear, protected
/// session, castable count, castable formats, riid, out)`.
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn dev_create_committed_resource3(
    this: *mut c_void,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: *mut c_void,
    _castable_count: u32,
    _castable: *const u32,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { dev_create_committed_resource(this, heap, heap_flags, desc, 0, clear, riid, out) }
}

/// `CreatePlacedResourceX1(address, desc, layout, clear, riid, out)`: a
/// resource at a title address (GPU addresses are CPU addresses).
unsafe extern "system" fn dev_create_placed_resource_x1(
    this: *mut c_void,
    address: u64,
    desc: *const ResourceDesc,
    _layout: u32,
    _clear: *const c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if address == 0 || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let size = if console_swizzle(&d).is_some() {
        aligned_resource_size(&d).0
    } else {
        resource_size(&d).max(aligned_resource_size(&d).0)
    };
    if size > 0
        && size <= isize::MAX as u64
        && crate::xmem_reserve::range_tracked(address, size)
        && !crate::pin_demand::import_filled(address, size)
    {
        let _ = crate::thunks::ensure_xmem_reserved_committed(address, size);
    }
    let in_uma = !this.is_null()
        && device_inner(this).backend.as_ref().is_some_and(|b| {
            b.uma
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .translate_va(address)
                .is_some()
        });
    let mem = Block {
        console_va: address,
        host: address,
        gpu_va: address,
        size,
        owned: false,
        uma: in_uma,
    };
    let r = Com::<ResourceInner>::with_memory(
        d,
        HeapProperties::default(),
        this,
        mem,
        std::ptr::null_mut(),
    );
    unsafe { hand_out(r, out) }
}

// ---------------------------------------------------------------------------
// Samplers, placed raw views, precompiled pipelines, hardware
// ---------------------------------------------------------------------------

/// `D3D12XBOX_SAMPLER_DESC`: the hardware sampler's fields one by one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplerDescX {
    pub flags: u32,
    /// 0 point, 1 linear, 2 anisotropic point, 3 anisotropic linear.
    pub filter_mag: u32,
    pub filter_min: u32,
    /// 0 no mipmapping, 1 point, 2 linear.
    pub filter_mip: u32,
    pub filter_z: u32,
    pub filter_mode: u32,
    /// `D3D12_TEXTURE_ADDRESS_MODE`s.
    pub address: [u32; 3],
    pub min_lod: f32,
    pub max_lod: f32,
    pub mip_lod_bias: f32,
    pub mip_lod_bias_secondary: f32,
    pub max_anisotropy: u32,
    pub anisotropy_bias: f32,
    pub anisotropy_threshold: u32,
    /// `D3D12_COMPARISON_FUNC` (1 never .. 8 always; 0 none).
    pub comparison: u32,
    pub border: [f32; 4],
    pub performance_mip: u32,
    pub performance_z: u32,
    pub min_mip_slope: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<SamplerDescX>() == 0x6c);
const _: () = assert!(std::mem::offset_of!(SamplerDescX, comparison) == 64);

/// The four sampler dwords for a console sampler description.
pub fn sampler_descriptor_x(s: &SamplerDescX) -> [u32; 4] {
    use strata_shader::descriptor::{Clamp, Filter, SamplerDescriptor};
    let clamp = |a: u32| match a {
        2 => Clamp::Mirror,
        3 => Clamp::ClampToEdge,
        4 => Clamp::ClampToBorder,
        5 => Clamp::MirrorOnceToEdge,
        _ => Clamp::Wrap,
    };
    let xy = |f: u32| {
        if f & 1 != 0 {
            Filter::Linear
        } else {
            Filter::Point
        }
    };
    let aniso = s.filter_mag >= 2 || s.filter_min >= 2;
    SamplerDescriptor {
        clamp: s.address.map(clamp),
        max_aniso: if aniso {
            s.max_anisotropy.clamp(1, 16).next_power_of_two().min(16) as u8
        } else {
            1
        },
        mag: xy(s.filter_mag),
        min: xy(s.filter_min),
        mip: match s.filter_mip {
            0 => None,
            1 => Some(Filter::Point),
            _ => Some(Filter::Linear),
        },
        min_lod: s.min_lod.max(0.0),
        max_lod: s.max_lod.clamp(0.0, 15.99),
        lod_bias: s.mip_lod_bias,
        depth_compare_func: s.comparison.max(1).saturating_sub(1).min(7) as u8,
        compare: None,
    }
    .encode()
}

/// `CreateSamplerX(desc, handle)`.
unsafe extern "system" fn dev_create_sampler_x(
    _this: *mut c_void,
    desc: *const SamplerDescX,
    handle: u64,
) {
    if desc.is_null() || handle == 0 {
        return;
    }
    // SAFETY: checked non-null; the title's description.
    let d = unsafe { desc.read_unaligned() };
    let s = sampler_descriptor_x(&d);
    // SAFETY: the title's descriptor slot.
    unsafe { (handle as *mut [u32; 4]).write_unaligned(s) };
}

/// A view description followed by the address of the memory it views.
#[repr(C)]
#[derive(Clone, Copy)]
struct PlacedRaw<V> {
    view: V,
    address: u64,
}
const _: () = assert!(std::mem::offset_of!(PlacedRaw<ShaderResourceViewDesc>, address) == 40);
const _: () = assert!(std::mem::offset_of!(PlacedRaw<UnorderedAccessViewDesc>, address) == 40);

/// A resource of description `desc` over the title's memory at `address`,
/// alive while `f` runs: placed raw views name memory, not an object.
unsafe fn with_placed<R>(
    device: *mut c_void,
    desc: *const ResourceDesc,
    address: u64,
    f: impl FnOnce(*mut c_void) -> R,
) -> Option<R> {
    if desc.is_null() || address == 0 {
        return None;
    }
    // SAFETY: checked non-null; the title's description.
    let d = unsafe { desc.read_unaligned() };
    let mem = Block {
        console_va: address,
        host: address,
        gpu_va: address,
        size: resource_size(&d),
        owned: false,
        uma: false,
    };
    let r = Com::<ResourceInner>::with_memory(
        d,
        HeapProperties::default(),
        device,
        mem,
        std::ptr::null_mut(),
    );
    let out = f(r.cast());
    // SAFETY: the one reference `with_memory` made; the memory is the title's.
    unsafe { com_release(r.cast()) };
    Some(out)
}

/// `CreatePlacedRawShaderResourceViewX(resource desc, view desc + address,
/// handle)`.
unsafe extern "system" fn dev_create_placed_raw_srv_x(
    this: *mut c_void,
    resource: *const ResourceDesc,
    desc: *const PlacedRaw<ShaderResourceViewDesc>,
    handle: u64,
) {
    if desc.is_null() || handle == 0 {
        return;
    }
    // SAFETY: checked non-null.
    let placed = unsafe { desc.read_unaligned() };
    let done = unsafe {
        with_placed(this, resource, placed.address, |r| {
            dev_create_srv(this, r, &placed.view, handle)
        })
    };
    if done.is_none() {
        write_descriptor(handle, [0; 8]);
    }
}

/// `CreatePlacedRawUnorderedAccessViewX(resource desc, view desc + address,
/// handle)`.
unsafe extern "system" fn dev_create_placed_raw_uav_x(
    this: *mut c_void,
    resource: *const ResourceDesc,
    desc: *const PlacedRaw<UnorderedAccessViewDesc>,
    handle: u64,
) {
    if desc.is_null() || handle == 0 {
        return;
    }
    // SAFETY: checked non-null.
    let placed = unsafe { desc.read_unaligned() };
    let done = unsafe {
        with_placed(this, resource, placed.address, |r| {
            dev_create_uav(this, r, std::ptr::null_mut(), &placed.view, handle)
        })
    };
    if done.is_none() {
        write_descriptor(handle, [0; 8]);
    }
}

/// `DeserializeGraphicsPipelineStateX` / `DeserializeComputePipelineStateX
/// (desc, riid, out)`: the description names the console driver's packet and
/// each stage's native code, which Strata does not translate. Fails with `out`
/// null: titles then go without that cached pipeline, or build it from its
/// description.
unsafe extern "system" fn dev_deserialize_pipeline_x(
    _this: *mut c_void,
    _desc: *const u8,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::crash::log_line(
            "ID3D12Device: Deserialize*PipelineStateX declined (E_NOTIMPL); the title builds pipelines from descriptions",
        );
    });
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { out.write_unaligned(std::ptr::null_mut()) };
    }
    E_NOTIMPL
}

/// `D3D12XBOX_GPU_HARDWARE_CONFIGURATION`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareConfiguration {
    pub gpu_frequency: u64,
    pub hardware_version: u32,
    pub _pad: u32,
}

/// What `GetGpuHardwareConfigurationX` reports for Xbox Series S (Lockhart).
pub const HARDWARE_CONFIGURATION: HardwareConfiguration = HardwareConfiguration {
    gpu_frequency: 1_565_000_000,
    hardware_version: 4,
    _pad: 0,
};

/// Returns the `D3D12XBOX_GPU_HARDWARE_CONFIGURATION` for the active console model.
pub fn hardware_configuration_for(model: crate::profile::ConsoleModel) -> HardwareConfiguration {
    match model {
        crate::profile::ConsoleModel::SeriesS => HARDWARE_CONFIGURATION,
        crate::profile::ConsoleModel::SeriesX => HardwareConfiguration {
            gpu_frequency: 1_825_000_000,
            hardware_version: 5,
            _pad: 0,
        },
    }
}

/// `GetGpuHardwareConfigurationX(out)`.
unsafe extern "system" fn dev_get_gpu_hardware_configuration_x(
    _this: *mut c_void,
    out: *mut HardwareConfiguration,
) {
    if !out.is_null() {
        let cfg = hardware_configuration_for(crate::config::runtime().console.model);
        // SAFETY: the title's out structure.
        unsafe { out.write_unaligned(cfg) };
    }
}

/// Debug and hang-reporting setters with no host form (`SetDriverHintX`,
/// `SetHangCallbacksX`, `SetDebugFlagsX`, `SetDebugCallbackX`,
/// `EnableManualGraphicsTLBInvalidationX`, `SetGpuMemoryPriorityX`): accepted.
unsafe extern "system" fn dev_accept_x(_this: *mut c_void) -> i32 {
    S_OK
}

/// `GetDebugFlagsX()`: none set.
unsafe extern "system" fn dev_get_debug_flags_x(_this: *mut c_void) -> u32 {
    0
}

// ---------------------------------------------------------------------------
// Frame events (device methods 78..81)
// ---------------------------------------------------------------------------

/// `D3D12XBOX_FRAME_EVENT_ORIGIN`.
const FRAME_EVENT_ORIGIN: u32 = 0;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct FrameClock {
    start: Instant,
    interval: Duration,
    /// Ticks handed out before `start`.
    first: u64,
}

fn frame_clock() -> std::sync::MutexGuard<'static, Option<FrameClock>> {
    static CLOCK: Mutex<Option<FrameClock>> = Mutex::new(None);
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Per event kind (origin, vblank, later kinds): the tick the last wait for
/// it ended on.
static LAST_TICK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last_tick(kind: u32) -> &'static AtomicU64 {
    &LAST_TICK[(kind as usize).min(LAST_TICK.len() - 1)]
}

/// The interval the runtime configuration asks for (uncapped: none).
fn configured_interval(asked: Duration) -> Duration {
    if crate::config::runtime().uncapped_present {
        Duration::ZERO
    } else {
        asked
    }
}

/// `SetFrameIntervalX(output, interval µs, period, flags)`: frame events
/// tick every interval from now on (0: a sixtieth of a second).
unsafe extern "system" fn dev_set_frame_interval_x(
    _this: *mut c_void,
    _output: *mut c_void,
    length_us: u32,
    _period: u32,
    _flags: u32,
) -> i32 {
    let asked = match length_us {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    let first = LAST_TICK
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *frame_clock() = Some(FrameClock {
        start: Instant::now(),
        interval: configured_interval(asked),
        first,
    });
    S_OK
}

/// `ScheduleFrameEventX(kind, offset, list, flags)`: every event kind
/// happens once a tick.
unsafe extern "system" fn dev_schedule_frame_event_x(_this: *mut c_void) -> i32 {
    S_OK
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on, and how long until it.
fn next_tick(kind: u32) -> (u64, Duration) {
    let mut clock = frame_clock();
    let c = clock.get_or_insert_with(|| FrameClock {
        start: Instant::now(),
        interval: configured_interval(SIXTIETH),
        first: 0,
    });
    let last = last_tick(kind).load(Ordering::Relaxed);
    if c.interval.is_zero() {
        return (last + 1, Duration::ZERO);
    }
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval.as_nanos().max(1);
    let tick = (c.first + (elapsed / interval + 1) as u64).max(last + 1);
    let at = u128::from(tick - c.first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
    )
}

/// High-resolution wait using `CreateWaitableTimerExW(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)`
/// on Windows plus a ~0.5 ms spin tail to avoid 1–15.6 ms OS sleep overshoot.
fn precise_sleep(duration: Duration) {
    if duration.is_zero() {
        return;
    }
    const SPIN_TAIL: Duration = Duration::from_micros(500);
    let deadline = Instant::now() + duration;

    #[cfg(windows)]
    {
        struct HighResTimer(*mut c_void);
        impl Drop for HighResTimer {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { CloseHandle(self.0) };
                }
            }
        }
        unsafe extern "system" {
            fn CreateWaitableTimerExW(
                attrs: *const c_void,
                name: *const u16,
                flags: u32,
                desired_access: u32,
            ) -> *mut c_void;
            fn SetWaitableTimer(
                timer: *mut c_void,
                due_time: *const i64,
                period: i32,
                completion: *const c_void,
                arg: *const c_void,
                resume: i32,
            ) -> i32;
            fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }
        const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
        const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
        const INFINITE: u32 = 0xFFFF_FFFF;

        thread_local! {
            static TIMER: HighResTimer = {
                // SAFETY: anonymous waitable timer owned by this thread.
                let mut h = unsafe {
                    CreateWaitableTimerExW(
                        std::ptr::null(),
                        std::ptr::null(),
                        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                        TIMER_ALL_ACCESS,
                    )
                };
                if h.is_null() {
                    h = unsafe {
                        CreateWaitableTimerExW(
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            TIMER_ALL_ACCESS,
                        )
                    };
                }
                HighResTimer(h)
            };
        }

        while let Some(rem) = deadline.checked_duration_since(Instant::now()) {
            if rem <= SPIN_TAIL {
                break;
            }
            let sleep_for = rem - SPIN_TAIL;
            let waited = TIMER.with(|t| {
                if t.0.is_null() {
                    return false;
                }
                let due = -((sleep_for.as_nanos() / 100).max(1) as i64);
                // SAFETY: valid thread-local waitable timer handle and due_time pointer.
                unsafe {
                    if SetWaitableTimer(t.0, &due, 0, std::ptr::null(), std::ptr::null(), 0) != 0 {
                        WaitForSingleObject(t.0, INFINITE);
                        true
                    } else {
                        false
                    }
                }
            });
            if !waited {
                std::thread::sleep(sleep_for);
            }
        }
    }

    #[cfg(not(windows))]
    {
        if let Some(rem) = deadline.checked_duration_since(Instant::now())
            && rem > SPIN_TAIL
        {
            std::thread::sleep(rem - SPIN_TAIL);
        }
    }

    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// `WaitFrameEventX(kind, time-out ms, list, flags, token)`: blocks until
/// the next tick or the time-out (`S_FALSE`). Ticks are absolute, so
/// lateness does not accumulate; a wait for an event that already happened
/// since the last one ends at once. An origin wait hands out the new
/// frame's token.
unsafe extern "system" fn dev_wait_frame_event_x(
    _this: *mut c_void,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    _flags: u32,
    token: *mut u64,
) -> i32 {
    let (mut tick, mut wait) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    if limit >= wait && tick > last_tick(kind).load(Ordering::Relaxed) + 1 {
        tick -= 1;
        wait = Duration::ZERO;
    }
    if wait > limit {
        precise_sleep(limit);
        return S_FALSE;
    }
    if !wait.is_zero() {
        precise_sleep(wait);
    }
    last_tick(kind).fetch_max(tick, Ordering::Relaxed);
    if kind == FRAME_EVENT_ORIGIN && !token.is_null() {
        // SAFETY: the title's token, checked non-null.
        unsafe { token.write_unaligned(tick) };
    }
    S_OK
}

/// `GetFrameStatisticsX(token, kinds, count, out)`: none recorded.
unsafe extern "system" fn dev_get_frame_statistics_x(
    _this: *mut c_void,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> i32 {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write_unaligned(0) };
    }
    S_OK
}

// ---------------------------------------------------------------------------
// Device creation
// ---------------------------------------------------------------------------

/// `ID3D12Device` and `ID3D12Device1`..`ID3D12Device11`, as `d3d12.h` has
/// them; titles create their device as one of these.
pub(super) const DEVICE_IIDS: [[u8; 16]; 12] = [
    guid(
        0x189819f1,
        0x1db6,
        0x4b57,
        [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
    ),
    guid(
        0x77acce80,
        0x638e,
        0x4e65,
        [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e],
    ),
    guid(
        0x30baa41e,
        0xb15b,
        0x475c,
        [0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28],
    ),
    guid(
        0x81dadc15,
        0x2bad,
        0x4392,
        [0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98],
    ),
    guid(
        0xe865df17,
        0xa9ee,
        0x46f9,
        [0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5],
    ),
    guid(
        0x8b4f173b,
        0x2fea,
        0x4b80,
        [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d],
    ),
    guid(
        0xc70b221b,
        0x40e4,
        0x4a17,
        [0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6, 0xdc],
    ),
    guid(
        0x5c014b53,
        0x68a1,
        0x4b9b,
        [0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35, 0x8b],
    ),
    guid(
        0x728f1fa2,
        0xea11,
        0x4a9f,
        [0x9b, 0x52, 0x9b, 0x42, 0xa4, 0x84, 0xd5, 0xc9],
    ),
    guid(
        0x4c80e962,
        0xf032,
        0x4f60,
        [0xbc, 0x9e, 0xeb, 0xc2, 0xcf, 0xa1, 0xd8, 0x3c],
    ),
    guid(
        0x517f8718,
        0xaa66,
        0x49f9,
        [0xb0, 0x2b, 0xa7, 0xab, 0x89, 0xc0, 0x60, 0x31],
    ),
    guid(
        0x5405c344,
        0xd457,
        0x444e,
        [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
    ),
];

const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> [u8; 16] {
    let a = a.to_le_bytes();
    let b = b.to_le_bytes();
    let c = c.to_le_bytes();
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

fn guid_text(g: &[u8; 16]) -> String {
    let a = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let b = u16::from_le_bytes([g[4], g[5]]);
    let c = u16::from_le_bytes([g[6], g[7]]);
    let d: String = g[8..].iter().map(|x| format!("{x:02x}")).collect();
    format!("{a:08x}-{b:04x}-{c:04x}-{}-{}", &d[..4], &d[4..])
}

/// Whether `iid` names the device at one of its levels.
pub fn is_device_iid(iid: &[u8; 16]) -> bool {
    DEVICE_IIDS.contains(iid)
}

/// The process's console device, made by the first successful
/// `D3D12XboxCreateDevice` (one per process, as on the console).
static CONSOLE_DEVICE: OnceLock<usize> = OnceLock::new();

impl Com<DeviceInner> {
    /// A device with the console table and the fields titles' inlined code
    /// reads (see the module documentation), on `backend`.
    pub fn console_with_backend(backend: Option<Arc<Backend>>) -> *mut Self {
        let device = Com::boxed(
            &CONSOLE_DEVICE_VTABLE,
            std::ptr::null_mut(),
            DeviceInner { backend },
        );
        // The zeroed buffer behind null constant buffer views lives as long
        // as the process's one device.
        let null_cb =
            alloc_block(device.cast(), NULL_CONSTANT_BUFFER_BYTES).map_or(0, |b| b.gpu_va);
        // SAFETY: just made; nothing else holds it yet.
        let base = unsafe { &(*device).base };
        base.packet_head.store(null_cb, Ordering::Release);
        base.inline
            .write_ptr
            .store(std::ptr::without_provenance_mut(1), Ordering::Release);
        device
    }
}

/// `GetAdapterLuid()`: console code passes only `this` and takes the 8-byte LUID in RAX.
unsafe extern "system" fn dev_get_adapter_luid_x(this: *mut c_void) -> u64 {
    let mut luid = [0u32; 2];
    // SAFETY: the PC method, with a result buffer of ours.
    unsafe { dev_get_adapter_luid(this, &raw mut luid) };
    u64::from(luid[0]) | (u64::from(luid[1]) << 32)
}

/// Whether the title's device exists yet.
pub fn console_device_made() -> bool {
    CONSOLE_DEVICE.get().is_some_and(|&d| d != 0)
}

/// Whether `device` is a console device (its children get console tables).
pub fn is_console_device(device: *mut c_void) -> bool {
    // SAFETY: Strata objects start with their table.
    !device.is_null()
        && unsafe { device.cast::<*const VTableSlot>().read() } == CONSOLE_DEVICE_VTABLE.as_ptr()
}

/// The table for a queue made by `device`.
pub fn queue_vtable(device: *mut c_void) -> &'static [VTableSlot] {
    match (is_console_device(device), title_edition()) {
        (false, _) => &QUEUE_VTABLE,
        (true, Edition::Marked) => &CONSOLE_QUEUE_VTABLE,
        (true, Edition::Unmarked) => &CONSOLE_QUEUE_VTABLE_UNMARKED,
    }
}

/// The console's DMA (copy engine) list type.
pub const LIST_TYPE_DMA: u32 = 16;

/// The table for a command list of `list_type` made by `device`.
pub fn list_vtable(device: *mut c_void, list_type: u32) -> &'static [VTableSlot] {
    match (is_console_device(device), title_edition()) {
        (false, _) => &CMDLIST_VTABLE,
        (true, Edition::Marked) if list_type == LIST_TYPE_DMA => &CONSOLE_DMA_LIST_VTABLE,
        (true, Edition::Unmarked) if list_type == LIST_TYPE_DMA => {
            &CONSOLE_DMA_LIST_VTABLE_UNMARKED
        }
        (true, Edition::Marked) => &CONSOLE_LIST_VTABLE,
        (true, Edition::Unmarked) => &CONSOLE_LIST_VTABLE_UNMARKED,
    }
}

/// `D3D12XboxCreateDevice(adapter, params, riid, out)` once the arguments
/// are known good: hands out the process's console device (made on the
/// first call by `make`), with a reference for the caller.
///
/// A null `out` only checks the arguments (`S_FALSE`).
pub fn xbox_create_device(
    params: *const u32,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
    make: impl FnOnce() -> *mut c_void,
) -> i32 {
    if params.is_null() || riid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the parameters start with the version and
    // the IID is 16 bytes.
    let (version, iid) = unsafe { (params.read_unaligned(), riid.read_unaligned()) };
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        crate::crash::log_line(&format!(
            "D3D12XboxCreateDevice: interface version {version:#x}, as {}; GXDK tables {:?}",
            guid_text(&iid),
            title_edition(),
        ));
        if version != CHECKED_VERSION {
            crate::crash::log_line(&format!(
                "D3D12XboxCreateDevice: console layouts were checked against version {CHECKED_VERSION:#x} only"
            ));
        }
    }
    if !is_device_iid(&iid) {
        crate::crash::log_line(&format!(
            "D3D12XboxCreateDevice: {} is not a device interface",
            guid_text(&iid)
        ));
        return E_NOINTERFACE;
    }
    if out.is_null() {
        return S_FALSE;
    }
    if iid == IID_DEVICE11 && CONSOLE_DEVICE.get().is_none() {
        ASKED_FOR_DEVICE11.store(true, Ordering::Release);
    }
    let device = *CONSOLE_DEVICE.get_or_init(|| make() as usize) as *mut c_void;
    if device.is_null() {
        crate::crash::log_line("D3D12XboxCreateDevice: the device could not be made");
        return E_FAIL;
    }
    // SAFETY: the live process device; the caller gets its own reference.
    unsafe {
        com_add_ref(device);
        out.write(device);
    }
    S_OK
}

// ============================================================================
// Command queue
// ============================================================================

unsafe extern "system" fn queue_marker(_this: *mut c_void) {}

unsafe extern "system" fn queue_ok(_this: *mut c_void) -> i32 {
    S_OK
}

/// `SignalX(fence, value, flush flags)`.
unsafe extern "system" fn q_signal_x(
    this: *mut c_void,
    fence: *mut c_void,
    value: u64,
    _flush: u32,
) -> i32 {
    unsafe { q_signal(this, fence, value) }
}

/// One `D3D12XBOX_PAGE_MAPPING_RANGE`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PageRange {
    /// 0: pool pages from `start` on; 1: pool page `start`, repeated;
    /// 2: unmapped; 3: left as it is.
    kind: u32,
    start: u32,
    count: u32,
}

/// One `D3D12XBOX_PAGE_MAPPING_BATCH`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PageBatch {
    destination: u64,
    range_count: u32,
    ranges: *const PageRange,
}

/// `ranges[..count]` as remap requests, or `None` for a null array.
unsafe fn read_ranges(
    ranges: *const PageRange,
    count: u32,
) -> Option<Vec<crate::thunks::PageRemap>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if ranges.is_null() {
        return None;
    }
    // SAFETY: the title's `count` ranges.
    let ranges = unsafe { std::slice::from_raw_parts(ranges, count as usize) };
    Some(
        ranges
            .iter()
            .map(|r| match r.kind {
                0 => crate::thunks::PageRemap::Pool {
                    start: r.start,
                    count: r.count,
                },
                1 => crate::thunks::PageRemap::Repeat {
                    page: r.start,
                    count: r.count,
                },
                2 => crate::thunks::PageRemap::Unmap { count: r.count },
                _ => crate::thunks::PageRemap::Keep { count: r.count },
            })
            .collect(),
    )
}

/// `CopyPageMappingsX(destination, range count, ranges, pool, pool pages,
/// flags)`: maps the pool's physical pages at the destination, a range at a
/// time.
unsafe extern "system" fn q_copy_page_mappings_x(
    _this: *mut c_void,
    destination: u64,
    count: u32,
    ranges: *const PageRange,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> i32 {
    // SAFETY: the title's ranges.
    let Some(r) = (unsafe { read_ranges(ranges, count) }) else {
        return E_INVALIDARG;
    };
    crate::thunks::remap_pages(&[(destination, r)], pool, pool_pages)
}

/// `ClearPageMappingsX(destination, pages, flags)`.
unsafe extern "system" fn q_clear_page_mappings_x(
    _this: *mut c_void,
    destination: u64,
    pages: u32,
    _flags: u32,
) -> i32 {
    crate::thunks::remap_pages(
        &[(
            destination,
            vec![crate::thunks::PageRemap::Unmap { count: pages }],
        )],
        0,
        0,
    )
}

/// `CopyPageMappingsBatchX(batch count, batches, pool, pool pages, flags)`.
unsafe extern "system" fn q_copy_page_mappings_batch_x(
    _this: *mut c_void,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> i32 {
    if count != 0 && batches.is_null() {
        return E_INVALIDARG;
    }
    let mut work = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        // SAFETY: the title's `count` batches.
        let b = unsafe { batches.add(i).read_unaligned() };
        // SAFETY: the batch's ranges.
        let Some(r) = (unsafe { read_ranges(b.ranges, b.range_count) }) else {
            return E_INVALIDARG;
        };
        work.push((b.destination, r));
    }
    crate::thunks::remap_pages(&work, pool, pool_pages)
}

/// `Signal2X(fence, value, bottom-of-pipe, top-of-pipe)`.
unsafe extern "system" fn q_signal2_x(
    this: *mut c_void,
    fence: *mut c_void,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> i32 {
    unsafe { q_signal(this, fence, value) }
}

/// `ExecuteCommandLists2X(count, lists, token, flags)`.
unsafe extern "system" fn q_execute_command_lists2_x(
    this: *mut c_void,
    count: u32,
    lists: *const *mut c_void,
    _token: u64,
    _flags: u32,
) {
    unsafe { q_execute_command_lists(this, count, lists) }
}

/// `WaitX(fence, value, top-of-pipe)`.
unsafe extern "system" fn q_wait_x(
    this: *mut c_void,
    fence: *mut c_void,
    value: u64,
    _top_of_pipe: *const u8,
) -> i32 {
    unsafe { q_wait(this, fence, value) }
}

/// The marked console queue table.
pub static CONSOLE_QUEUE_VTABLE: [VTableSlot; CONSOLE_QUEUE_VTABLE_LEN] = {
    let traps = missing_table::<IFACE_QUEUE>();
    let mut vt = [traps[0]; CONSOLE_QUEUE_VTABLE_LEN];
    let mut i = 0;
    while i < CONSOLE_QUEUE_VTABLE_LEN {
        vt[i] = traps[i];
        i += 1;
    }
    let pc = &QUEUE_TABLE;
    // QueryInterface .. EndEvent, as on PC.
    let mut i = 0;
    while i <= QUEUE_SLOT_END_EVENT {
        vt[i] = pc[i];
        i += 1;
    }
    vt[14] = slot!(queue_marker); // InsertGpuMarker
    vt[15] = slot!(queue_marker); // InsertTimingMarker
    vt[16] = pc[QUEUE_SLOT_SIGNAL];
    vt[17] = pc[QUEUE_SLOT_WAIT];
    vt[18] = pc[QUEUE_SLOT_GET_TIMESTAMP_FREQUENCY];
    vt[19] = pc[QUEUE_SLOT_GET_CLOCK_CALIBRATION];
    vt[20] = slot!(queue_ok); // PIXGpuCaptureNextFrame
    vt[21] = slot!(queue_ok); // PIXGpuBeginCapture
    vt[22] = slot!(queue_ok); // PIXGpuEndCapture
    vt[23] = pc[QUEUE_SLOT_SUSPEND_X];
    vt[24] = pc[QUEUE_SLOT_RESUME_X];
    vt[25] = slot!(q_signal_x);
    vt[26] = slot!(queue_ok); // InvalidateGraphicsTLBX: no GPU TLB to flush
    vt[27] = slot!(queue_marker); // KickoffX: work is submitted when executed
    vt[28] = pc[QUEUE_SLOT_GET_DESC];
    vt[29] = slot!(q_copy_page_mappings_x);
    vt[30] = slot!(q_clear_page_mappings_x);
    vt[31] = slot!(q_copy_page_mappings_batch_x);
    vt[32] = pc[QUEUE_SLOT_PRESENT_X];
    vt[33] = slot!(queue_ok); // SetHDRToneMapperX
    vt[34] = slot!(q_signal2_x);
    vt[35] = slot!(q_execute_command_lists2_x);
    vt[37] = slot!(q_wait_x);
    vt
};

/// The console queue table of titles built before GXDK 250400.
pub static CONSOLE_QUEUE_VTABLE_UNMARKED: [VTableSlot; CONSOLE_QUEUE_VTABLE_LEN] =
    unmarked::<IFACE_QUEUE, CONSOLE_QUEUE_VTABLE_LEN>(&CONSOLE_QUEUE_VTABLE, 14);

// ============================================================================
// Graphics command list
// ============================================================================

unsafe extern "system" fn list_noop(_this: *mut c_void) {}

/// `CopyMemoryToMemoryX(dst, src, size, flags)`.
unsafe extern "system" fn cl_copy_memory_to_memory_x(
    this: *mut c_void,
    dst: u64,
    src: u64,
    len: u64,
    _flags: u32,
) {
    if len != 0 {
        record(this, ThinCommand::CopyMemory { dst, src, len });
    }
}

/// `Write32BitValueBottomOfPipeX(address, value, flush, flags)`: written in
/// order once the work before it has run.
unsafe extern "system" fn cl_write32_bottom_of_pipe_x(
    this: *mut c_void,
    va: u64,
    value: u32,
    _flush: u32,
    _flags: u32,
) {
    record(
        this,
        ThinCommand::FillMemory {
            va,
            len: 4,
            pattern: [value; 4],
            dwords: 1,
        },
    );
}

/// `Write64BitValueBottomOfPipeX(address, value, flush, flags)`.
unsafe extern "system" fn cl_write64_bottom_of_pipe_x(
    this: *mut c_void,
    va: u64,
    value: u64,
    _flush: u32,
    _flags: u32,
) {
    record(this, ThinCommand::WriteU64 { va, value });
}

/// `Write32BitValueBottomOfPipe2X(address, value, sync, control, flags)`: the
/// first form, with the caches to flush named by `sync` (in-order replay
/// leaves memory coherent).
unsafe extern "system" fn cl_write32_bottom_of_pipe2_x(
    this: *mut c_void,
    va: u64,
    value: u32,
    _sync: u32,
    _control: u32,
    flags: u32,
) {
    // SAFETY: the first form's arguments.
    unsafe { cl_write32_bottom_of_pipe_x(this, va, value, 0, flags) }
}

/// `Write64BitValueBottomOfPipe2X(address, value, sync, control, flags)`.
unsafe extern "system" fn cl_write64_bottom_of_pipe2_x(
    this: *mut c_void,
    va: u64,
    value: u64,
    _sync: u32,
    _control: u32,
    flags: u32,
) {
    // SAFETY: the first form's arguments.
    unsafe { cl_write64_bottom_of_pipe_x(this, va, value, 0, flags) }
}

/// A wait's `D3D12_COMPARISON_FUNC` (from 1, never) as `WaitValue` counts
/// them (from 0). Passed on as it was until run G302, "equal" let every value
/// up to the reference through and "greater or equal" any at all.
fn wait_comparison(func: u32) -> u32 {
    func.wrapping_sub(1)
}

/// `Wait32BitValueX(address, comparison, reference, mask, flags)`.
unsafe extern "system" fn cl_wait32_value_x(
    this: *mut c_void,
    va: u64,
    cmp: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    record(
        this,
        ThinCommand::WaitValue {
            va,
            cmp: wait_comparison(cmp),
            reference: u64::from(reference),
            mask: u64::from(mask),
            wide: false,
        },
    );
}

/// `Wait64BitValueX(address, comparison, reference, flags)`.
unsafe extern "system" fn cl_wait64_value_x(
    this: *mut c_void,
    va: u64,
    cmp: u32,
    reference: u64,
    _flags: u32,
) {
    record(
        this,
        ThinCommand::WaitValue {
            va,
            cmp: wait_comparison(cmp),
            reference,
            mask: u64::MAX,
            wide: true,
        },
    );
}

/// `FillMemoryWith32BitValueX(address, bytes, value, flags)`.
unsafe extern "system" fn cl_fill32_x(
    this: *mut c_void,
    va: u64,
    len: u64,
    value: u32,
    _flags: u32,
) {
    fill(this, va, len, [value; 4], 1);
}

/// `FillMemoryWith64BitValueX(address, bytes, value, flags)`.
unsafe extern "system" fn cl_fill64_x(
    this: *mut c_void,
    va: u64,
    len: u64,
    value: u64,
    _flags: u32,
) {
    let (lo, hi) = (value as u32, (value >> 32) as u32);
    fill(this, va, len, [lo, hi, lo, hi], 2);
}

/// `FillMemoryWith128BitValueX(address, bytes, value pointer, flags)`.
unsafe extern "system" fn cl_fill128_x(
    this: *mut c_void,
    va: u64,
    len: u64,
    value: *const [u32; 4],
    _flags: u32,
) {
    if value.is_null() {
        return;
    }
    // SAFETY: checked non-null; the title's four dwords.
    fill(this, va, len, unsafe { value.read_unaligned() }, 4);
}

fn fill(this: *mut c_void, va: u64, len: u64, pattern: [u32; 4], dwords: u8) {
    if va != 0 && len != 0 {
        record(
            this,
            ThinCommand::FillMemory {
                va,
                len,
                pattern,
                dwords,
            },
        );
    }
}

/// `Write32BitValueBottomOfShaderX(address, value, stage)` and
/// `Write32BitValueTopOfPipeX(address, value, flags)`: the replay runs in
/// order, so every write point is the same point.
unsafe extern "system" fn cl_write32_x(this: *mut c_void, va: u64, value: u32) {
    fill(this, va, 4, [value; 4], 1);
}

/// `Write64BitValueTopOfPipeX(address, value, flags)`.
unsafe extern "system" fn cl_write64_x(this: *mut c_void, va: u64, value: u64) {
    record(this, ThinCommand::WriteU64 { va, value });
}

/// `OMSetFrontAndBackStencilRef(front, back)`: a reference per face.
unsafe extern "system" fn cl_om_set_front_and_back_stencil_ref(
    this: *mut c_void,
    front: u32,
    back: u32,
) {
    record(this, ThinCommand::SetFrontAndBackStencilRef(front, back));
}

/// `DriverHintX(feature, value)`: no hints are taken.
unsafe extern "system" fn cl_driver_hint_x(_this: *mut c_void, _feature: u64, _value: u64) -> u64 {
    0
}

/// `ResetX(allocator, pipeline, flags)`.
unsafe extern "system" fn cl_reset_x(
    this: *mut c_void,
    allocator: *mut c_void,
    pipeline: *mut c_void,
    _flags: u32,
) -> i32 {
    unsafe { cl_reset(this, allocator, pipeline) }
}

/// `DispatchMeshX(x, flags, indirect_arguments, payload)` (Xbox Series X D3D12X).
/// Unlike PC `DispatchMesh(x, y, z)`, slot 100 takes `(x, flags, indirect_va, payload_va)`.
unsafe extern "system" fn cl_dispatch_mesh_x(
    this: *mut c_void,
    x: u32,
    _flags: u64,
    indirect: u64,
    _payload: u64,
) {
    flush_root(this, true);
    if indirect != 0 {
        record(
            this,
            ThinCommand::ExecuteIndirect {
                layout: Arc::new(IndirectLayout {
                    stride: IndirectArg::DispatchMesh.bytes(),
                    args: vec![IndirectArg::DispatchMesh],
                }),
                max_count: 1,
                args_va: indirect,
                count_va: 0,
            },
        );
    } else {
        record(this, ThinCommand::DispatchMesh { x, y: 1, z: 1 });
    }
}

/// `Barrier(group count, groups)` (enhanced barriers): the replay runs in
/// order with its own synchronisation, as for `ResourceBarrier`.
unsafe extern "system" fn cl_barrier_groups(this: *mut c_void, count: u32, _groups: *const u8) {
    if count != 0 {
        unsafe { cl_sync_full(this) };
    }
}

/// The title's wait for earlier work or cache action (`SyncBottomOfPipeX`
/// vt+0x420, `SyncTopOfPipeX` vt+0x418, `FlushPipelineX`, an enhanced
/// `Barrier`): one full barrier in the replay, ALL to ALL, which also makes the
/// next compute dispatch wait for the ones before it. The batched replay leaves
/// barriers out between compute dispatches otherwise: dispatches writing
/// indirect arguments ran alongside the clamp that read them, and every
/// emulated mesh draw read zero groups (run G74).
pub(super) unsafe extern "system" fn cl_sync_full(this: *mut c_void) {
    const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
    let mut thin = cl(this).thin.lock().unwrap_or_else(|e| e.into_inner());
    thin.resource_barrier(0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 0);
}

/// The marked console graphics command list table.
pub static CONSOLE_LIST_VTABLE: [VTableSlot; CONSOLE_VTABLE_LEN] = {
    let mut vt = missing_table::<IFACE_LIST>();
    let pc = &CMDLIST_TABLE;
    // QueryInterface .. ExecuteBundle, as on PC.
    copy_run(&mut vt, 0, pc, 0, CMDLIST_SLOT_EXECUTE_BUNDLE);
    // BeginQuery .. SetPredication come before SetDescriptorHeaps.
    copy_run(
        &mut vt,
        28,
        pc,
        CMDLIST_SLOT_BEGIN_QUERY,
        CMDLIST_SLOT_SET_PREDICATION,
    );
    copy_run(
        &mut vt,
        32,
        pc,
        CMDLIST_SLOT_SET_DESCRIPTOR_HEAPS,
        CMDLIST_SLOT_DISCARD_RESOURCE,
    );
    copy_run(
        &mut vt,
        56,
        pc,
        CMDLIST_SLOT_SET_MARKER,
        CMDLIST_SLOT_END_EVENT,
    );
    vt[59] = slot!(list_noop); // InsertGpuMarker
    vt[60] = slot!(list_noop); // InsertTimingMarker
    vt[61] = pc[CMDLIST_SLOT_EXECUTE_INDIRECT];
    vt[62] = slot!(cl_copy_memory_to_memory_x);
    vt[63] = slot!(cl_fill32_x);
    vt[64] = slot!(cl_fill64_x);
    vt[65] = slot!(cl_fill128_x);
    vt[66] = slot!(list_noop); // SetOcclusionQueryControlX
    vt[67] = slot!(list_noop); // SetPerfectOcclusionQueriesX
    vt[68] = slot!(list_noop); // SetHiStencilControlX
    vt[69] = slot!(cl_sync_full); // FlushPipelineX
    vt[70] = pc[CMDLIST_SLOT_OM_SET_DEPTH_BOUNDS]; // OMSetDepthBoundsX
    vt[71] = slot!(cl_write32_bottom_of_pipe_x);
    vt[72] = slot!(cl_write64_bottom_of_pipe_x);
    vt[73] = slot!(cl_wait32_value_x);
    vt[74] = slot!(cl_wait64_value_x);
    vt[75] = slot!(list_noop); // SetPixelShaderDepthForceZOrderX
    vt[80] = slot!(cl_dispatch_x); // DispatchX(x, y, z, flags)
    vt[81] = slot!(list_noop); // SetHiStencilStateX
    vt[84] = slot!(list_noop); // NopX
    vt[90] = slot!(cl_write32_x); // Write32BitValueTopOfPipeX
    vt[91] = slot!(cl_write64_x); // Write64BitValueTopOfPipeX
    vt[92] = slot!(cl_write32_x); // Write32BitValueBottomOfShaderX
    vt[95] = slot!(list_noop); // KickoffX: lists run when executed
    vt[97] = slot!(list_noop); // SetGraphicsShaderLimitsX
    vt[98] = slot!(list_noop); // SetComputeShaderLimitsX
    vt[99] = slot!(list_noop); // SetResourceCompressionStateX
    vt[102] = slot!(list_noop); // StartCountersX
    vt[103] = slot!(list_noop); // SampleCountersX
    vt[104] = slot!(list_noop); // StopCountersX
    vt[85] = pc[CMDLIST_SLOT_COPY_TEXTURE_REGION]; // CopyTextureRegionX(.., flags)
    vt[86] = pc[CMDLIST_SLOT_COPY_RESOURCE]; // CopyResourceX(dst, src, flags)
    vt[100] = slot!(cl_dispatch_mesh_x); // DispatchMeshX(x, flags, indirect, payload)
    vt[101] = slot!(cl_driver_hint_x);
    vt[105] = slot!(list_noop); // SetDeferredPrimitiveBatchBinningX
    vt[106] = slot!(list_noop); // DeferredPrimitiveBreakBatchX
    // AtomicCopyBufferUINT .. DispatchRays: the PC List1..List4 methods.
    copy_run(
        &mut vt,
        107,
        pc,
        CMDLIST_SLOT_ATOMIC_COPY_BUFFER_UINT,
        CMDLIST_SLOT_DISPATCH_RAYS,
    );
    vt[126] = pc[CMDLIST_SLOT_RS_SET_SHADING_RATE];
    vt[127] = pc[CMDLIST_SLOT_RS_SET_SHADING_RATE_IMAGE];
    vt[129] = pc[CMDLIST_SLOT_DISPATCH_MESH];
    vt[128] = slot!(list_noop); // RSSetShadingRateX: every pixel shaded
    vt[131] = slot!(cl_sync_full); // SyncTopOfPipeX (vt+0x418)
    vt[132] = slot!(cl_sync_full); // SyncBottomOfPipeX (vt+0x420)
    vt[137] = slot!(cl_write32_bottom_of_pipe2_x);
    vt[138] = slot!(cl_write64_bottom_of_pipe2_x);
    vt[139] = slot!(cl_reset_x);
    vt[141] = slot!(list_noop); // SetShaderScratchSpaceX
    vt[142] = slot!(list_noop); // OMSetSampleMaskX
    vt[145] = slot!(list_noop); // SetComputeShaderLaunchParametersX
    vt[147] = slot!(cl_om_set_front_and_back_stencil_ref);
    vt[146] = slot!(cl_barrier_groups);
    vt[CMDLIST_SLOT_ALLOCATE_UPLOAD_MEMORY] = pc[CMDLIST_SLOT_ALLOCATE_UPLOAD_MEMORY];
    vt
};

/// The console list table of titles built before GXDK 250400.
pub static CONSOLE_LIST_VTABLE_UNMARKED: [VTableSlot; CONSOLE_VTABLE_LEN] =
    unmarked::<IFACE_LIST, CONSOLE_VTABLE_LEN>(&CONSOLE_LIST_VTABLE, 59);

// ============================================================================
// DMA command list (`ID3D12XboxDmaCommandList`, list type 16)
// ============================================================================

/// `FillMemoryWith32BitValueX(address, bytes, value)` on the DMA engine.
unsafe extern "system" fn dma_fill32_x(this: *mut c_void, va: u64, len: u64, value: u32) {
    fill(this, va, len, [value; 4], 1);
}

/// The marked DMA list table: the copy methods of a graphics list in an
/// order of its own, then the DMA engine's.
pub static CONSOLE_DMA_LIST_VTABLE: [VTableSlot; DMA_LIST_VTABLE_LEN] = {
    let traps = missing_table::<IFACE_DMA_LIST>();
    let mut vt = [traps[0]; DMA_LIST_VTABLE_LEN];
    let mut i = 0;
    while i < DMA_LIST_VTABLE_LEN {
        vt[i] = traps[i];
        i += 1;
    }
    let pc = &CMDLIST_TABLE;
    let mut i = 0;
    while i <= CMDLIST_SLOT_RESET {
        vt[i] = pc[i]; // IUnknown .. GetType, Close, Reset
        i += 1;
    }
    vt[11] = pc[CMDLIST_SLOT_COPY_BUFFER_REGION];
    vt[12] = pc[CMDLIST_SLOT_COPY_TEXTURE_REGION];
    vt[13] = pc[CMDLIST_SLOT_COPY_RESOURCE];
    vt[14] = pc[CMDLIST_SLOT_COPY_TILES];
    vt[15] = pc[CMDLIST_SLOT_RESOURCE_BARRIER];
    vt[16] = pc[CMDLIST_SLOT_BEGIN_QUERY];
    vt[17] = pc[CMDLIST_SLOT_END_QUERY];
    vt[18] = pc[CMDLIST_SLOT_RESOLVE_QUERY_DATA];
    vt[19] = pc[CMDLIST_SLOT_SET_MARKER];
    vt[20] = pc[CMDLIST_SLOT_BEGIN_EVENT];
    vt[21] = pc[CMDLIST_SLOT_END_EVENT];
    vt[22] = slot!(list_noop); // InsertGpuMarker
    vt[23] = slot!(list_noop); // InsertTimingMarker
    vt[24] = slot!(cl_copy_memory_to_memory_x);
    vt[25] = slot!(dma_fill32_x);
    vt[26] = slot!(cl_write64_bottom_of_pipe_x);
    vt[27] = slot!(cl_wait64_value_x);
    vt[33] = slot!(list_noop); // KickoffX
    vt
};

/// The DMA list table of titles built before GXDK 250400.
pub static CONSOLE_DMA_LIST_VTABLE_UNMARKED: [VTableSlot; DMA_LIST_VTABLE_LEN] =
    unmarked::<IFACE_DMA_LIST, DMA_LIST_VTABLE_LEN>(&CONSOLE_DMA_LIST_VTABLE, 22);

/// Slots in the DMA list tables (the 34 methods, then traps).
pub const DMA_LIST_VTABLE_LEN: usize = 40;

// ============================================================================
// Other interfaces a console device's objects carry
// ============================================================================

/// `pc` followed by traps, `N` slots in all.
const fn child_table<const IFACE: usize, const N: usize>(pc: &[VTableSlot]) -> [VTableSlot; N] {
    let traps = missing_table::<IFACE>();
    let mut vt = [traps[0]; N];
    let mut i = 0;
    while i < N {
        vt[i] = if i < pc.len() { pc[i] } else { traps[i] };
        i += 1;
    }
    vt
}

/// `GetProtectedResourceSession(riid, out)`: no protected content.
unsafe extern "system" fn no_protected_session(
    _this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { out.write_unaligned(std::ptr::null_mut()) };
    }
    E_NOINTERFACE
}

/// `ID3D12Fence1::GetCreationFlags()`: `D3D12_FENCE_FLAG_NONE`.
unsafe extern "system" fn fence_get_creation_flags(_this: *mut c_void) -> u32 {
    0
}

/// `GetGpuAddressX()`: where the fence's value lives. Reading it is
/// `GetCompletedValue`; GPU writes to it (`Write64BitValueBottomOfPipeX`)
/// reach the value the queues and `GetCompletedValue` read.
unsafe extern "system" fn fence_get_gpu_address_x(this: *mut c_void) -> u64 {
    // SAFETY: a fence of Strata's.
    let fence = unsafe { Com::<FenceInner>::from(this) };
    std::ptr::addr_of!(fence.inner.progress.value) as u64
}

/// The console fence table.
pub static CONSOLE_FENCE_VTABLE: [VTableSlot; 13] = {
    let mut vt = child_table::<IFACE_FENCE, 13>(&FENCE_TABLE);
    vt[11] = slot!(fence_get_creation_flags);
    vt[12] = slot!(fence_get_gpu_address_x);
    vt
};

/// `GetValidationFlagsX()`: no validation.
unsafe extern "system" fn res_get_validation_flags_x(_this: *mut c_void) -> u32 {
    0
}

/// `SetValidationFlagsX(flags)`: there is no validation to configure.
unsafe extern "system" fn res_set_validation_flags_x(_this: *mut c_void, _flags: u32) {}

/// `GetDesc1()` (struct-returning, as `GetDesc`): the description, then a
/// zero sampler feedback mip region. `GetDesc1()`, a struct return (either
/// order is taken).
unsafe extern "system" fn res_get_desc1(arg0: *mut c_void, arg1: *mut c_void) -> *mut u8 {
    let (this, out) = this_and_out::<u8>(
        arg0,
        arg1,
        &[CONSOLE_RESOURCE_VTABLE.as_ptr(), RESOURCE_VTABLE.as_ptr()],
    );
    if !out.is_null() {
        // SAFETY: a resource of Strata's.
        let desc = unsafe { Com::<ResourceInner>::from(this) }.inner.desc;
        let mut bytes = [0u8; RESOURCE_DESC1_BYTES];
        // SAFETY: a plain `repr(C)` description, 56 bytes.
        let pc = unsafe {
            std::slice::from_raw_parts(
                std::ptr::addr_of!(desc).cast::<u8>(),
                std::mem::size_of::<ResourceDesc>(),
            )
        };
        bytes[..52].copy_from_slice(&pc[..52]);
        // SAFETY: the title's `D3D12_RESOURCE_DESC1`.
        unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    }
    out
}

/// The console resource table.
pub static CONSOLE_RESOURCE_VTABLE: [VTableSlot; 20] = {
    let mut vt = child_table::<IFACE_RESOURCE, 20>(&RESOURCE_TABLE);
    vt[16] = slot!(res_get_validation_flags_x);
    vt[17] = slot!(res_set_validation_flags_x);
    vt[18] = slot!(no_protected_session);
    vt[19] = slot!(res_get_desc1);
    vt
};

/// `ID3D12Heap::GetGpuAddressX()`: GPU addresses are the title's.
unsafe extern "system" fn heap_get_gpu_address_x(this: *mut c_void) -> u64 {
    // SAFETY: a heap of Strata's.
    unsafe { Com::<HeapInner>::from(this) }.inner.mem.gpu_va
}

/// The console heap table.
pub static CONSOLE_HEAP_VTABLE: [VTableSlot; 11] = {
    let mut vt = child_table::<IFACE_HEAP, 11>(&HEAP_TABLE);
    vt[9] = slot!(no_protected_session);
    vt[10] = slot!(heap_get_gpu_address_x);
    vt
};

/// `GetSamplerBorderColorTableX()`: no custom border colour table.
unsafe extern "system" fn heap_get_sampler_border_color_table_x(_this: *mut c_void) -> u32 {
    0
}

/// `GetCPUDescriptorHandleForHeapStart()`: console code passes only `this` and
/// takes the handle in RAX (an 8-byte struct under the C rule). The PC
/// method's hidden result pointer would be whatever RDX held.
unsafe extern "system" fn heap_cpu_start_x(this: *mut c_void) -> u64 {
    // SAFETY: a descriptor heap of Strata's.
    unsafe { Com::<DescriptorHeapInner>::from(this) }
        .inner
        .mem
        .host
}

/// `GetGPUDescriptorHandleForHeapStart()`, in RAX like the CPU start.
unsafe extern "system" fn heap_gpu_start_x(this: *mut c_void) -> u64 {
    // SAFETY: a descriptor heap of Strata's.
    unsafe { Com::<DescriptorHeapInner>::from(this) }
        .inner
        .mem
        .gpu_va
}

/// The console descriptor heap table.
pub static CONSOLE_DESCRIPTOR_HEAP_VTABLE: [VTableSlot; 12] = {
    let mut vt = child_table::<IFACE_DESCRIPTOR_HEAP, 12>(&DESCRIPTOR_HEAP_TABLE);
    vt[9] = slot!(heap_cpu_start_x);
    vt[10] = slot!(heap_gpu_start_x);
    vt[11] = slot!(heap_get_sampler_border_color_table_x);
    vt
};

/// The console root signature table (`GetComputeDescriptorX` traps).
pub static CONSOLE_ROOT_SIGNATURE_VTABLE: [VTableSlot; 9] =
    child_table::<IFACE_ROOT_SIGNATURE, 9>(&ROOT_SIGNATURE_TABLE);

/// `GetInformationX(kind, options, out)`: the console driver's compiled
/// form, which Strata does not have. `out` null.
unsafe extern "system" fn pso_get_information_x(
    _this: *mut c_void,
    _kind: u32,
    _options: u64,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { out.write_unaligned(std::ptr::null_mut()) };
    }
    E_NOTIMPL
}

/// The console pipeline state table.
pub static CONSOLE_PIPELINE_STATE_VTABLE: [VTableSlot; 14] = {
    let mut vt = child_table::<IFACE_PIPELINE_STATE, 14>(&PIPELINE_STATE_TABLE);
    vt[11] = slot!(pso_get_information_x);
    vt
};

/// `SetAllocatorCallbackX(callback, context)`: Strata's allocators grow on
/// their own and never call back.
unsafe extern "system" fn allocator_set_callback_x(_this: *mut c_void) -> i32 {
    S_OK
}

/// The console command allocator table.
pub static CONSOLE_ALLOCATOR_VTABLE: [VTableSlot; 10] = {
    let mut vt = child_table::<IFACE_ALLOCATOR, 10>(&ALLOCATOR_TABLE);
    vt[9] = slot!(allocator_set_callback_x);
    vt
};

/// The console form of a PC child table (the same table for interfaces the
/// console does not extend).
pub fn child_vtable(pc: &'static [VTableSlot]) -> &'static [VTableSlot] {
    let p = pc.as_ptr();
    if p == FENCE_VTABLE.as_ptr() {
        &CONSOLE_FENCE_VTABLE
    } else if p == RESOURCE_VTABLE.as_ptr() {
        &CONSOLE_RESOURCE_VTABLE
    } else if p == HEAP_VTABLE.as_ptr() {
        &CONSOLE_HEAP_VTABLE
    } else if p == DESCRIPTOR_HEAP_VTABLE.as_ptr() {
        &CONSOLE_DESCRIPTOR_HEAP_VTABLE
    } else if p == ROOT_SIGNATURE_VTABLE.as_ptr() {
        &CONSOLE_ROOT_SIGNATURE_VTABLE
    } else if p == PIPELINE_STATE_VTABLE.as_ptr() {
        &CONSOLE_PIPELINE_STATE_VTABLE
    } else if p == ALLOCATOR_VTABLE.as_ptr() {
        &CONSOLE_ALLOCATOR_VTABLE
    } else {
        pc
    }
}

/// Whether `vt` is a resource's table (PC or console).
pub fn is_resource_vtable(vt: *const VTableSlot) -> bool {
    vt == RESOURCE_VTABLE.as_ptr() || vt == CONSOLE_RESOURCE_VTABLE.as_ptr()
}

/// Whether `vt` is a heap's table (PC or console).
pub fn is_heap_vtable(vt: *const VTableSlot) -> bool {
    vt == HEAP_VTABLE.as_ptr() || vt == CONSOLE_HEAP_VTABLE.as_ptr()
}

/// Whether `vt` is a pipeline state's table (PC or console).
pub fn is_pipeline_state_vtable(vt: *const VTableSlot) -> bool {
    vt == PIPELINE_STATE_VTABLE.as_ptr() || vt == CONSOLE_PIPELINE_STATE_VTABLE.as_ptr()
}

// ============================================================================
// Method names (marked layouts)
// ============================================================================

/// `ID3D12Device` on the console, by slot.
pub const DEVICE_METHODS: [&str; 139] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetNodeCount",
    "CreateCommandQueue",
    "CreateCommandAllocator",
    "CreateGraphicsPipelineState",
    "CreateComputePipelineState",
    "CreateCommandList",
    "CheckFeatureSupport",
    "CreateDescriptorHeap",
    "GetDescriptorHandleIncrementSize",
    "CreateRootSignature",
    "CreateConstantBufferView",
    "CreateShaderResourceView",
    "CreateUnorderedAccessView",
    "CreateRenderTargetView",
    "CreateDepthStencilView",
    "CreateSampler",
    "CopyDescriptors",
    "CopyDescriptorsSimple",
    "GetResourceAllocationInfo",
    "GetCustomHeapProperties",
    "CreateCommittedResource",
    "CreateHeap",
    "CreatePlacedResource",
    "CreateReservedResource",
    "CreateSharedHandle",
    "OpenSharedHandle",
    "OpenSharedHandleByName",
    "MakeResident",
    "Evict",
    "CreateFence",
    "GetDeviceRemovedReason",
    "GetCopyableFootprints",
    "CreateQueryHeap",
    "SetStablePowerState",
    "CreateCommandSignature",
    "GetResourceTiling",
    "GetAdapterLuid",
    "CreatePlacedResourceX",
    "CreateComponentPlacedResourceX",
    "CreatePlacedShaderResourceViewX",
    "CreatePlacedUnorderedAccessViewX",
    "CreateCommandQueueX",
    "SetDriverHintX",
    "SetHangCallbacksX",
    "ReportGpuHangX",
    "SetDebugFlagsX",
    "GetDebugFlagsX",
    "SetDebugCallbackX",
    "CreateDerivedGraphicsPipelineStateX",
    "SerializeGraphicsPipelineStateX",
    "DeserializeGraphicsPipelineStateX",
    "EnableManualGraphicsTLBInvalidationX",
    "GetDefaultMSAAParametersX",
    "CreateGraphicsPipelineStateX",
    "CreateSamplerX",
    "CreateComputePipelineStateX",
    "CreateDerivedComputePipelineStateX",
    "RegisterCustomFenceLocationX",
    "UnregisterCustomFenceLocationX",
    "SerializeComputePipelineStateX",
    "DeserializeComputePipelineStateX",
    "GetGpuHardwareConfigurationX",
    "SetDebugErrorFilterX",
    "CreatePlacedRawShaderResourceViewX",
    "CreatePlacedRawUnorderedAccessViewX",
    "SetGpuMemoryPriorityX",
    "CreateCommandListX",
    "RegisterPagePoolX",
    "UnregisterPagePoolX",
    "CreateCommittedResourceX",
    "CreateComponentPlacedResourceX1",
    "SetFrameIntervalX",
    "ScheduleFrameEventX",
    "WaitFrameEventX",
    "GetFrameStatisticsX",
    "CreateCounterSetX",
    "CreatePipelineLibrary",
    "SetEventOnMultipleFenceCompletion",
    "SetResidencyPriority",
    "CreatePipelineState",
    "OpenExistingHeapFromAddress",
    "OpenExistingHeapFromFileMapping",
    "EnqueueMakeResident",
    "CreateCommandList1",
    "CreateProtectedResourceSession",
    "CreateCommittedResource1",
    "CreateHeap1",
    "CreateReservedResource1",
    "GetResourceAllocationInfo1",
    "CreateLifetimeTracker",
    "RemoveDevice",
    "EnumerateMetaCommands",
    "EnumerateMetaCommandParameters",
    "CreateMetaCommand",
    "CreateStateObject",
    "GetRaytracingAccelerationStructurePrebuildInfo",
    "CheckDriverMatchingIdentifier",
    "StoreDXRStateObjectDescX_DeprecatedUnused",
    "SetBackgroundProcessingMode",
    "AddToStateObject",
    "CreateProtectedResourceSession1",
    "GetResourceAllocationInfo2",
    "CreateCommittedResource2",
    "CreatePlacedResource1",
    "CreateSamplerFeedbackUnorderedAccessViewX",
    "GetCopyableFootprints1",
    "CreateMinMipShaderResourceViewX",
    "SerializeStateObjectX",
    "DeserializeStateObjectX",
    "GetRaytracingAccelerationStructurePrebuildInfoX",
    "GetShaderResourceViewPRTLODIndexX",
    "SetShaderResourceViewPRTLODIndexX",
    "AddBlobToGpuHangDumpX",
    "RegisterPagePool2X",
    "SetShaderRecompileCallbackX",
    "SetCompileTimeShaderPdbPathX",
    "XboxReserved1",
    "CreateCommandQueue1",
    "CreateShaderCacheSession",
    "ShaderCacheControl",
    "CreateCommittedResource3",
    "CreatePlacedResource2",
    "CreateReservedResource2",
    "CreateSampler2",
    "EnableLiveDebuggingX",
    "ReportGpuHaltX",
    "CreatePlacedResourceX1",
    "CreateComponentPlacedResourceX2",
    "IsLiveDebugServerActiveX",
    "RehydrateRaytracingAccelerationStructureX",
    "ValidateAccelerationStructureBuildDescCrc32X",
    "QueryBVHStatsCPUX",
];

/// `ID3D12CommandQueue` on the console (marked), by slot.
pub const QUEUE_METHODS: [&str; 38] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "UpdateTileMappings",
    "CopyTileMappings",
    "ExecuteCommandLists",
    "SetMarker",
    "BeginEvent",
    "EndEvent",
    "InsertGpuMarker",
    "InsertTimingMarker",
    "Signal",
    "Wait",
    "GetTimestampFrequency",
    "GetClockCalibration",
    "PIXGpuCaptureNextFrame",
    "PIXGpuBeginCapture",
    "PIXGpuEndCapture",
    "SuspendX",
    "ResumeX",
    "SignalX",
    "InvalidateGraphicsTLBX",
    "KickoffX",
    "GetDesc",
    "CopyPageMappingsX",
    "ClearPageMappingsX",
    "CopyPageMappingsBatchX",
    "PresentX",
    "SetHDRToneMapperX",
    "Signal2X",
    "ExecuteCommandLists2X",
    "EnableLiveDebuggingX",
    "WaitX",
];

/// `ID3D12GraphicsCommandList` on the console (marked), by slot.
pub const LIST_METHODS: [&str; 150] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "GetType",
    "Close",
    "Reset",
    "ClearState",
    "DrawInstanced",
    "DrawIndexedInstanced",
    "Dispatch",
    "CopyBufferRegion",
    "CopyTextureRegion",
    "CopyResource",
    "CopyTiles",
    "ResolveSubresource",
    "IASetPrimitiveTopology",
    "RSSetViewports",
    "RSSetScissorRects",
    "OMSetBlendFactor",
    "OMSetStencilRef",
    "SetPipelineState",
    "ResourceBarrier",
    "ExecuteBundle",
    "BeginQuery",
    "EndQuery",
    "ResolveQueryData",
    "SetPredication",
    "SetDescriptorHeaps",
    "SetComputeRootSignature",
    "SetGraphicsRootSignature",
    "SetComputeRootDescriptorTable",
    "SetGraphicsRootDescriptorTable",
    "SetComputeRoot32BitConstant",
    "SetGraphicsRoot32BitConstant",
    "SetComputeRoot32BitConstants",
    "SetGraphicsRoot32BitConstants",
    "SetComputeRootConstantBufferView",
    "SetGraphicsRootConstantBufferView",
    "SetComputeRootShaderResourceView",
    "SetGraphicsRootShaderResourceView",
    "SetComputeRootUnorderedAccessView",
    "SetGraphicsRootUnorderedAccessView",
    "IASetIndexBuffer",
    "IASetVertexBuffers",
    "SOSetTargets",
    "OMSetRenderTargets",
    "ClearDepthStencilView",
    "ClearRenderTargetView",
    "ClearUnorderedAccessViewUint",
    "ClearUnorderedAccessViewFloat",
    "DiscardResource",
    "SetMarker",
    "BeginEvent",
    "EndEvent",
    "InsertGpuMarker",
    "InsertTimingMarker",
    "ExecuteIndirect",
    "CopyMemoryToMemoryX",
    "FillMemoryWith32BitValueX",
    "FillMemoryWith64BitValueX",
    "FillMemoryWith128BitValueX",
    "SetOcclusionQueryControlX",
    "SetPerfectOcclusionQueriesX",
    "SetHiStencilControlX",
    "FlushPipelineX",
    "OMSetDepthBoundsX",
    "Write32BitValueBottomOfPipeX",
    "Write64BitValueBottomOfPipeX",
    "Wait32BitValueX",
    "Wait64BitValueX",
    "SetPixelShaderDepthForceZOrderX",
    "ExecuteIndirectBundleX",
    "SetupOrderedAppendCounterX",
    "WriteGDSX",
    "ReadGDSX",
    "DispatchX",
    "SetHiStencilStateX",
    "RSSetMSAAParametersX",
    "DrawIndexedX",
    "NopX",
    "CopyTextureRegionX",
    "CopyResourceX",
    "Deprecated_SetPredicationBufferX",
    "Deprecated_AdvancePredicationX",
    "ExecuteCommandListsX",
    "Write32BitValueTopOfPipeX",
    "Write64BitValueTopOfPipeX",
    "Write32BitValueBottomOfShaderX",
    "GetExecutionCommandSizeX",
    "CloseBundleX",
    "KickoffX",
    "RSSetDepthBiasX",
    "SetGraphicsShaderLimitsX",
    "SetComputeShaderLimitsX",
    "SetResourceCompressionStateX",
    "DispatchMeshX",
    "DriverHintX",
    "StartCountersX",
    "SampleCountersX",
    "StopCountersX",
    "SetDeferredPrimitiveBatchBinningX",
    "DeferredPrimitiveBreakBatchX",
    "AtomicCopyBufferUINT",
    "AtomicCopyBufferUINT64",
    "OMSetDepthBounds",
    "SetSamplePositions",
    "ResolveSubresourceRegion",
    "SetViewInstanceMask",
    "WriteBufferImmediate",
    "SetProtectedResourceSession",
    "BeginRenderPass",
    "EndRenderPass",
    "InitializeMetaCommand",
    "ExecuteMetaCommand",
    "BuildRaytracingAccelerationStructure",
    "EmitRaytracingAccelerationStructurePostbuildInfo",
    "CopyRaytracingAccelerationStructure",
    "SetPipelineState1",
    "DispatchRays",
    "CpuValidateResultX",
    "BuildRaytracingAccelerationStructureFromCanonicalBVH",
    "RSSetShadingRate",
    "RSSetShadingRateImage",
    "RSSetShadingRateX",
    "DispatchMesh",
    "BuildRaytracingAccelerationStructureBatchedX",
    "SyncTopOfPipeX",
    "SyncBottomOfPipeX",
    "BuildRaytracingAccelerationStructureBatched2X",
    "DispatchRaysX",
    "PrefetchMemoryX",
    "PrefetchPipelineStateX",
    "Write32BitValueBottomOfPipe2X",
    "Write64BitValueBottomOfPipe2X",
    "ResetX",
    "ResourceBarrierX",
    "SetShaderScratchSpaceX",
    "OMSetSampleMaskX",
    "WritePRTLODStatisticsX",
    "EnableLiveDebuggingX",
    "SetComputeShaderLaunchParametersX",
    "Barrier",
    "OMSetFrontAndBackStencilRef",
    "AllocateFromCommandAllocatorX",
    "RehydrateRaytracingAccelerationStructureBatchedX",
];

/// `ID3D12XboxDmaCommandList`, by slot.
pub const DMA_LIST_METHODS: [&str; 34] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "GetType",
    "Close",
    "Reset",
    "CopyBufferRegion",
    "CopyTextureRegion",
    "CopyResource",
    "CopyTiles",
    "ResourceBarrier",
    "BeginQuery",
    "EndQuery",
    "ResolveQueryData",
    "SetMarker",
    "BeginEvent",
    "EndEvent",
    "InsertGpuMarker",
    "InsertTimingMarker",
    "CopyMemoryToMemoryX",
    "FillMemoryWith32BitValueX",
    "Write64BitValueBottomOfPipeX",
    "Wait64BitValueX",
    "CopyLastErrorCodeToMemoryX",
    "LZDecompressMemoryX",
    "LZCompressMemoryX",
    "JPEGDecodeMemoryX",
    "EnqueueDwordsX",
    "KickoffX",
];

/// The console child interfaces' methods, by slot.
pub const FENCE_METHODS: [&str; 13] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "GetCompletedValue",
    "SetEventOnCompletion",
    "Signal",
    "GetCreationFlags",
    "GetGpuAddressX",
];
pub const RESOURCE_METHODS: [&str; 20] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "Map",
    "Unmap",
    "GetDesc",
    "GetGPUVirtualAddress",
    "WriteToSubresource",
    "ReadFromSubresource",
    "GetHeapProperties",
    "GetPlacementDescX",
    "GetValidationFlagsX",
    "SetValidationFlagsX",
    "GetProtectedResourceSession",
    "GetDesc1",
];
pub const HEAP_METHODS: [&str; 11] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "GetDesc",
    "GetProtectedResourceSession",
    "GetGpuAddressX",
];
pub const DESCRIPTOR_HEAP_METHODS: [&str; 12] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "GetDesc",
    "GetCPUDescriptorHandleForHeapStart",
    "GetGPUDescriptorHandleForHeapStart",
    "GetSamplerBorderColorTableX",
];
pub const ROOT_SIGNATURE_METHODS: [&str; 9] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "GetComputeDescriptorX",
];
pub const PIPELINE_STATE_METHODS: [&str; 14] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "GetCachedBlob",
    "GetGraphicsDesc",
    "GetComputeDesc",
    "GetInformationX",
    "SetOptionX",
    "PatchShadersX",
];
pub const ALLOCATOR_METHODS: [&str; 10] = [
    "QueryInterface",
    "AddRef",
    "Release",
    "GetPrivateData",
    "SetPrivateData",
    "SetPrivateDataInterface",
    "SetName",
    "GetDevice",
    "Reset",
    "SetAllocatorCallbackX",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn at(vt: &[VTableSlot], slot: usize) -> *const () {
        vt[slot].0
    }

    #[test]
    fn device_methods_sit_where_the_console_puts_them() {
        let vt = &CONSOLE_DEVICE_VTABLE;
        assert_eq!(DEVICE_METHODS[48], "CreateCommandQueueX");
        assert_eq!(at(vt, 48), dev_create_command_queue_x as *const ());
        assert_eq!(at(vt, 73), dev_create_command_list_x as *const ());
        // PC methods through GetAdapterLuid keep their slots.
        assert_eq!(
            at(vt, DEVICE_SLOT_CREATE_FENCE),
            DEVICE_TABLE[DEVICE_SLOT_CREATE_FENCE].0
        );
        // ID3D12Device1.. move 39 slots on.
        assert_eq!(
            DEVICE_METHODS[DEVICE_SLOT_CREATE_PIPELINE_STATE + DEVICE1_SHIFT],
            "CreatePipelineState"
        );
        assert_eq!(
            at(vt, 86),
            DEVICE_TABLE[DEVICE_SLOT_CREATE_PIPELINE_STATE].0,
        );
        assert_eq!(DEVICE_METHODS[103], "CheckDriverMatchingIdentifier");
        assert_eq!(
            at(vt, 103),
            DEVICE_TABLE[DEVICE_SLOT_CHECK_DRIVER_MATCHING_IDENTIFIER].0
        );
        // A PC Device1 method must not answer at its PC slot.
        assert_ne!(
            at(vt, DEVICE_SLOT_CREATE_COMMAND_LIST1),
            DEVICE_TABLE[DEVICE_SLOT_CREATE_COMMAND_LIST1].0
        );
    }

    #[test]
    fn marked_queue_signal_is_two_slots_after_the_pc_one() {
        let vt = &CONSOLE_QUEUE_VTABLE;
        assert_eq!(QUEUE_METHODS[16], "Signal");
        assert_eq!(at(vt, 16), QUEUE_TABLE[QUEUE_SLOT_SIGNAL].0);
        assert_eq!(at(vt, 17), QUEUE_TABLE[QUEUE_SLOT_WAIT].0);
        assert_eq!(
            at(vt, 18),
            QUEUE_TABLE[QUEUE_SLOT_GET_TIMESTAMP_FREQUENCY].0
        );
        assert_eq!(QUEUE_METHODS[28], "GetDesc");
        assert_eq!(at(vt, 28), QUEUE_TABLE[QUEUE_SLOT_GET_DESC].0);
        assert_eq!(QUEUE_METHODS[32], "PresentX");
        assert_eq!(at(vt, 32), QUEUE_TABLE[QUEUE_SLOT_PRESENT_X].0);
        let old = &CONSOLE_QUEUE_VTABLE_UNMARKED;
        assert_eq!(at(old, 14), QUEUE_TABLE[QUEUE_SLOT_SIGNAL].0);
        assert_eq!(at(old, 21), QUEUE_TABLE[QUEUE_SLOT_SUSPEND_X].0);
        assert_eq!(at(old, 30), QUEUE_TABLE[QUEUE_SLOT_PRESENT_X].0);
    }

    #[test]
    fn list_methods_follow_the_console_order() {
        let vt = &CONSOLE_LIST_VTABLE;
        let pc = &CMDLIST_TABLE;
        assert_eq!(LIST_METHODS[28], "BeginQuery");
        assert_eq!(at(vt, 28), pc[CMDLIST_SLOT_BEGIN_QUERY].0);
        assert_eq!(LIST_METHODS[32], "SetDescriptorHeaps");
        assert_eq!(at(vt, 32), pc[CMDLIST_SLOT_SET_DESCRIPTOR_HEAPS].0);
        assert_eq!(LIST_METHODS[55], "DiscardResource");
        assert_eq!(at(vt, 55), pc[CMDLIST_SLOT_DISCARD_RESOURCE].0);
        assert_eq!(LIST_METHODS[61], "ExecuteIndirect");
        assert_eq!(at(vt, 61), pc[CMDLIST_SLOT_EXECUTE_INDIRECT].0);
        assert_eq!(LIST_METHODS[123], "DispatchRays");
        assert_eq!(at(vt, 123), pc[CMDLIST_SLOT_DISPATCH_RAYS].0);
        assert_eq!(LIST_METHODS[129], "DispatchMesh");
        assert_eq!(at(vt, 129), pc[CMDLIST_SLOT_DISPATCH_MESH].0);
        assert_eq!(LIST_METHODS[148], "AllocateFromCommandAllocatorX");
        let old = &CONSOLE_LIST_VTABLE_UNMARKED;
        assert_eq!(at(old, 59), pc[CMDLIST_SLOT_EXECUTE_INDIRECT].0);
        assert_eq!(at(old, 127), pc[CMDLIST_SLOT_DISPATCH_MESH].0);
    }

    #[test]
    fn unfilled_console_slots_trap_instead_of_running_pc_methods() {
        // CreatePlacedResourceX has no implementation: its trap answers.
        assert_eq!(
            unsafe { missing::<IFACE_DEVICE, 44>(std::ptr::null_mut(), 0, 0, 0) },
            E_NOTIMPL
        );
        let notimpl = stub_notimpl as *const ();
        for vt in [
            &CONSOLE_DEVICE_VTABLE[..],
            &CONSOLE_QUEUE_VTABLE[..],
            &CONSOLE_LIST_VTABLE[..],
        ] {
            assert!(vt.iter().all(|s| s.0 != notimpl));
        }
    }

    #[test]
    fn gxdk_edition_is_read_from_xbld() {
        let section = b"\0_xbld_edition_name=GXDK,April 2025\0_xbld_edition_sdktype=GXDK,250402\0";
        assert_eq!(gxdk_edition_of_xbld(section), Some(250_402));
        assert_eq!(Edition::of_gxdk(250_402), Edition::Marked);
        assert_eq!(Edition::of_gxdk(241_000), Edition::Unmarked);
        assert_eq!(
            gxdk_edition_of_xbld(b"_xbld_edition_sdktype=GRDK,250402"),
            None
        );
    }

    #[test]
    fn device_creation_checks_parameters_and_interface() {
        let params = [CHECKED_VERSION, 0, 0, 0];
        let title_iid = DEVICE_IIDS[11];
        let unknown = [7u8; 16];
        let mut out = std::ptr::null_mut();
        let never = || -> *mut c_void { panic!("no device is made for a bad call") };
        assert_eq!(
            xbox_create_device(std::ptr::null(), &title_iid, &mut out, never),
            E_INVALIDARG
        );
        assert_eq!(
            xbox_create_device(params.as_ptr(), &unknown, &mut out, never),
            E_NOINTERFACE
        );
        assert_eq!(
            xbox_create_device(params.as_ptr(), &title_iid, std::ptr::null_mut(), never),
            S_FALSE
        );
        assert!(out.is_null());
        assert_eq!(
            guid_text(&title_iid),
            "5405c344-d457-444e-b4dd-2366e45aee39"
        );
    }

    #[test]
    fn console_textures_without_a_layout_are_made_tiled() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let desc = ResourceDesc {
            dimension: 3,
            width: 128,
            height: 128,
            depth_or_array_size: 1,
            mip_levels: 8,
            format: 98,
            sample_count: 1,
            ..Default::default()
        };
        let memory = vec![0u8; 0x6000];
        // SAFETY: a description and memory that outlive the resource.
        let made = unsafe {
            with_placed(dev, &desc, memory.as_ptr() as u64, |r| {
                Com::<ResourceInner>::from(r).inner.desc.layout
            })
        };
        assert_eq!(made, Some(0x105));
    }

    #[test]
    fn console_device_carries_the_fields_inlined_code_reads() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let word = |off: usize| unsafe { dev.cast::<u8>().add(off).cast::<u64>().read() };
        let dword = |off: usize| unsafe { dev.cast::<u8>().add(off).cast::<u32>().read() };
        assert_eq!(dword(0x8), 0, "device index and flag bits");
        assert_eq!(dword(0xC), 1, "the reference count");
        assert_ne!(word(0x10), 0, "a null constant buffer");
        assert_eq!(word(0x18) & 0xff, 1, "out-of-line flag");
        assert!(is_console_device(dev));
        // Children of a console device get console tables.
        assert_eq!(queue_vtable(dev).as_ptr(), CONSOLE_QUEUE_VTABLE.as_ptr());
        assert_eq!(list_vtable(dev, 0).as_ptr(), CONSOLE_LIST_VTABLE.as_ptr());
        assert_eq!(
            list_vtable(dev, LIST_TYPE_DMA).as_ptr(),
            CONSOLE_DMA_LIST_VTABLE.as_ptr()
        );
        assert_eq!(
            list_vtable(pc_device_for_lists(), LIST_TYPE_DMA).as_ptr(),
            CMDLIST_VTABLE.as_ptr()
        );
        // Objects a console device makes carry the console's interfaces.
        let fence = Com::<FenceInner>::new_boxed_with_device(5, dev).cast::<c_void>();
        assert_eq!(
            unsafe { fence.cast::<*const VTableSlot>().read() },
            CONSOLE_FENCE_VTABLE.as_ptr()
        );
        let address = unsafe { fence_get_gpu_address_x(fence) };
        assert_eq!(unsafe { (address as *const u64).read() }, 5);
        assert_eq!(unsafe { fence_get_creation_flags(fence) }, 0);
        unsafe { com_release(fence) };
        let pc = StandardDevice::new_headless().cast::<c_void>();
        assert!(!is_console_device(pc));
        assert_eq!(queue_vtable(pc).as_ptr(), QUEUE_VTABLE.as_ptr());
        unsafe {
            com_release(pc);
            com_release(dev);
        }
    }

    /// The title calls `GetCustomHeapProperties` as `(out, device, node,
    /// type)`; writing the result to the second argument replaced the
    /// device's table with `0x1_0000_0004` and the next call faulted at
    /// `0x1_0000_00d4`.
    #[test]
    fn struct_results_go_to_the_buffer_in_either_argument_order() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let table = unsafe { dev.cast::<*const VTableSlot>().read() };
        // A 20-byte result 4 past a multiple of 8, as a title's can be.
        let mut store = [!0u64; 4];
        let buf = unsafe { store.as_mut_ptr().cast::<u32>().add(1) }.cast::<c_void>();
        for (a, b) in [(buf, dev), (dev, buf)] {
            let ret = unsafe { dev_get_custom_heap_properties(a, b, 0, 1) };
            assert_eq!(ret.cast::<c_void>(), buf);
            let props = unsafe { ret.read_unaligned() };
            assert_eq!(
                props,
                HeapProperties {
                    heap_type: 4,
                    cpu_page_property: 1,
                    memory_pool_preference: 1,
                    creation_node_mask: 1,
                    visible_node_mask: 1,
                }
            );
            assert_eq!(unsafe { dev.cast::<*const VTableSlot>().read() }, table);
        }
        let upload = unsafe { dev_get_custom_heap_properties(buf, dev, 0, 2).read_unaligned() };
        assert_eq!(
            (upload.cpu_page_property, upload.memory_pool_preference),
            (3, 1)
        );
        let unknown = unsafe { dev_get_custom_heap_properties(buf, dev, 0, 9).read_unaligned() };
        assert_eq!(
            (unknown.cpu_page_property, unknown.memory_pool_preference),
            (0, 0)
        );
        // 8-byte results come back in RAX with only `this` passed.
        assert_eq!(
            unsafe { dev_get_adapter_luid_x(dev) } & 0xffff_ffff,
            0x5354_5241
        );
        assert_eq!(
            CONSOLE_DEVICE_VTABLE[DEVICE_SLOT_GET_ADAPTER_LUID].0,
            dev_get_adapter_luid_x as *const ()
        );
        assert_eq!(
            CONSOLE_DESCRIPTOR_HEAP_VTABLE[9].0,
            heap_cpu_start_x as *const ()
        );
        assert_eq!(
            CONSOLE_DESCRIPTOR_HEAP_VTABLE[10].0,
            heap_gpu_start_x as *const ()
        );
        unsafe { com_release(dev) };
    }

    /// A pointer that is not a console device.
    fn pc_device_for_lists() -> *mut c_void {
        std::ptr::null_mut()
    }

    #[test]
    fn every_console_table_traps_instead_of_failing_silently() {
        let notimpl = stub_notimpl as *const ();
        let tables: [(&str, &[VTableSlot]); 9] = [
            ("fence", &CONSOLE_FENCE_VTABLE),
            ("resource", &CONSOLE_RESOURCE_VTABLE),
            ("heap", &CONSOLE_HEAP_VTABLE),
            ("descriptor heap", &CONSOLE_DESCRIPTOR_HEAP_VTABLE),
            ("root signature", &CONSOLE_ROOT_SIGNATURE_VTABLE),
            ("pipeline state", &CONSOLE_PIPELINE_STATE_VTABLE),
            ("allocator", &CONSOLE_ALLOCATOR_VTABLE),
            ("dma list", &CONSOLE_DMA_LIST_VTABLE),
            ("dma list (unmarked)", &CONSOLE_DMA_LIST_VTABLE_UNMARKED),
        ];
        for (name, vt) in tables {
            assert!(vt.iter().all(|s| s.0 != notimpl), "{name}");
        }
        assert_eq!(FENCE_METHODS.len(), CONSOLE_FENCE_VTABLE.len());
        assert_eq!(RESOURCE_METHODS.len(), CONSOLE_RESOURCE_VTABLE.len());
        assert_eq!(HEAP_METHODS.len(), CONSOLE_HEAP_VTABLE.len());
        assert_eq!(
            DESCRIPTOR_HEAP_METHODS.len(),
            CONSOLE_DESCRIPTOR_HEAP_VTABLE.len()
        );
        assert_eq!(
            ROOT_SIGNATURE_METHODS.len(),
            CONSOLE_ROOT_SIGNATURE_VTABLE.len()
        );
        assert_eq!(
            PIPELINE_STATE_METHODS.len(),
            CONSOLE_PIPELINE_STATE_VTABLE.len()
        );
        assert_eq!(ALLOCATOR_METHODS.len(), CONSOLE_ALLOCATOR_VTABLE.len());
        // PC methods keep their slots in the console forms.
        assert_eq!(
            at(&CONSOLE_RESOURCE_VTABLE, RESOURCE_SLOT_MAP),
            RESOURCE_TABLE[RESOURCE_SLOT_MAP].0
        );
        assert_eq!(
            at(&CONSOLE_FENCE_VTABLE, FENCE_SLOT_SIGNAL),
            FENCE_TABLE[FENCE_SLOT_SIGNAL].0
        );
        assert!(is_resource_vtable(CONSOLE_RESOURCE_VTABLE.as_ptr()));
        assert!(is_heap_vtable(HEAP_VTABLE.as_ptr()));
        assert!(is_pipeline_state_vtable(
            CONSOLE_PIPELINE_STATE_VTABLE.as_ptr()
        ));
        assert_eq!(
            child_vtable(&QUERY_HEAP_VTABLE).as_ptr(),
            QUERY_HEAP_VTABLE.as_ptr()
        );
    }

    #[test]
    fn dma_list_methods_sit_in_the_dma_order() {
        let vt = &CONSOLE_DMA_LIST_VTABLE;
        let pc = &CMDLIST_TABLE;
        assert_eq!(DMA_LIST_METHODS[11], "CopyBufferRegion");
        assert_eq!(at(vt, 11), pc[CMDLIST_SLOT_COPY_BUFFER_REGION].0);
        assert_eq!(at(vt, 15), pc[CMDLIST_SLOT_RESOURCE_BARRIER].0);
        assert_eq!(DMA_LIST_METHODS[24], "CopyMemoryToMemoryX");
        assert_eq!(at(vt, 24), cl_copy_memory_to_memory_x as *const ());
        let old = &CONSOLE_DMA_LIST_VTABLE_UNMARKED;
        assert_eq!(at(old, 11), pc[CMDLIST_SLOT_COPY_BUFFER_REGION].0);
        assert_eq!(at(old, 22), cl_copy_memory_to_memory_x as *const ());
    }

    #[test]
    fn device_console_methods_fill_their_outputs() {
        let vt = &CONSOLE_DEVICE_VTABLE;
        assert_eq!(DEVICE_METHODS[61], "CreateSamplerX");
        assert_eq!(at(vt, 61), dev_create_sampler_x as *const ());
        assert_eq!(DEVICE_METHODS[70], "CreatePlacedRawShaderResourceViewX");
        assert_eq!(at(vt, 70), dev_create_placed_raw_srv_x as *const ());
        assert_eq!(DEVICE_METHODS[57], "DeserializeGraphicsPipelineStateX");
        assert_eq!(DEVICE_METHODS[67], "DeserializeComputePipelineStateX");

        let mut out = std::ptr::without_provenance_mut::<c_void>(0x1234);
        let hr = unsafe {
            dev_deserialize_pipeline_x(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                &mut out,
            )
        };
        assert_eq!(hr, E_NOTIMPL);
        assert!(out.is_null(), "a failed load hands out no object");

        let mut config = HardwareConfiguration {
            gpu_frequency: 0,
            hardware_version: 0,
            _pad: 0,
        };
        unsafe { dev_get_gpu_hardware_configuration_x(std::ptr::null_mut(), &mut config) };
        assert_eq!(
            config,
            hardware_configuration_for(crate::config::runtime().console.model)
        );
        assert_eq!(
            hardware_configuration_for(crate::profile::ConsoleModel::SeriesS),
            HardwareConfiguration {
                gpu_frequency: 1_565_000_000,
                hardware_version: 4,
                _pad: 0,
            }
        );
        assert_eq!(
            hardware_configuration_for(crate::profile::ConsoleModel::SeriesX),
            HardwareConfiguration {
                gpu_frequency: 1_825_000_000,
                hardware_version: 5,
                _pad: 0,
            }
        );

        let mut pipeline_info = std::ptr::without_provenance_mut::<c_void>(1);
        assert_eq!(
            unsafe { pso_get_information_x(std::ptr::null_mut(), 0, 0, &mut pipeline_info) },
            E_NOTIMPL
        );
        assert!(pipeline_info.is_null());
    }

    #[test]
    fn console_samplers_encode_their_filters() {
        use strata_shader::descriptor::{Clamp, Filter, SamplerDescriptor};
        let desc = SamplerDescX {
            filter_mag: 3,
            filter_min: 3,
            filter_mip: 2,
            address: [3, 1, 4],
            max_lod: 1000.0,
            max_anisotropy: 8,
            comparison: 4, // LESS_EQUAL
            ..Default::default()
        };
        let mut slot = [0u32; 4];
        unsafe { dev_create_sampler_x(std::ptr::null_mut(), &desc, slot.as_mut_ptr() as u64) };
        let s = SamplerDescriptor::decode(slot);
        assert_eq!(
            s.clamp,
            [Clamp::ClampToEdge, Clamp::Wrap, Clamp::ClampToBorder]
        );
        assert_eq!(
            (s.mag, s.min, s.mip),
            (Filter::Linear, Filter::Linear, Some(Filter::Linear))
        );
        assert_eq!(s.max_aniso, 8);
        assert_eq!(s.depth_compare_func, 3);
        let point = SamplerDescriptor::decode(sampler_descriptor_x(&SamplerDescX::default()));
        assert_eq!(
            (point.mag, point.mip, point.max_aniso),
            (Filter::Point, None, 1)
        );
    }
}

#[cfg(test)]
mod console_parity_tests {
    use super::*;

    /// The slots of `vt` that still trap.
    fn traps<const IFACE: usize>(vt: &[VTableSlot], names: &[&'static str]) -> Vec<&'static str> {
        let t = missing_table::<IFACE>();
        (0..names.len())
            .filter(|&i| vt[i].0 == t[i].0)
            .map(|i| names[i])
            .collect()
    }

    /// Every method a title may call (GDK 261000, marked layouts) has an implementation here,
    /// except the derived pipelines: the compute one is refused, and the graphics one needs
    /// pipelines to keep their shaders and state (not done yet).
    #[test]
    fn console_tables_are_complete() {
        let console_device = [
            "CreatePlacedResourceX",
            "CreateGraphicsPipelineStateX",
            "CreateCounterSetX",
            "SetBackgroundProcessingMode",
            "CreateCommittedResource2",
            "CreatePlacedResource1",
            "GetCopyableFootprints1",
            "AddBlobToGpuHangDumpX",
            "RegisterPagePool2X",
            "SetShaderRecompileCallbackX",
            "SetCompileTimeShaderPdbPathX",
            "CreateCommandQueue1",
            "CreatePlacedResource2",
            "CreateSampler2",
            "EnableLiveDebuggingX",
            "IsLiveDebugServerActiveX",
            "CreateComputePipelineStateX",
            "CreateCommittedResourceX",
            "CreatePlacedResourceX1",
            "CreateCommittedResource3",
            "SetFrameIntervalX",
            "WaitFrameEventX",
        ];
        let device = traps::<IFACE_DEVICE>(&CONSOLE_DEVICE_VTABLE, &DEVICE_METHODS);
        for m in console_device {
            assert!(!device.contains(&m), "device {m} traps");
        }
        assert!(device.contains(&"CreateDerivedGraphicsPipelineStateX"));
        let list = traps::<IFACE_LIST>(&CONSOLE_LIST_VTABLE, &LIST_METHODS);
        for m in [
            "Write32BitValueBottomOfPipe2X",
            "Write64BitValueBottomOfPipe2X",
            "Write64BitValueBottomOfPipeX",
        ] {
            assert!(!list.contains(&m), "list {m} traps");
        }
        for (name, t) in [
            (
                "queue",
                traps::<IFACE_QUEUE>(&CONSOLE_QUEUE_VTABLE, &QUEUE_METHODS),
            ),
            (
                "fence",
                traps::<IFACE_FENCE>(&CONSOLE_FENCE_VTABLE, &FENCE_METHODS),
            ),
            (
                "heap",
                traps::<IFACE_HEAP>(&CONSOLE_HEAP_VTABLE, &HEAP_METHODS),
            ),
            (
                "descriptor heap",
                traps::<IFACE_DESCRIPTOR_HEAP>(
                    &CONSOLE_DESCRIPTOR_HEAP_VTABLE,
                    &DESCRIPTOR_HEAP_METHODS,
                ),
            ),
            (
                "allocator",
                traps::<IFACE_ALLOCATOR>(&CONSOLE_ALLOCATOR_VTABLE, &ALLOCATOR_METHODS),
            ),
        ] {
            assert!(
                t.iter()
                    .all(|m| m.ends_with('X') || *m == "EnableLiveDebuggingX"),
                "{name}: {t:?}"
            );
        }
    }

    /// `CreateSampler2` sets the unnormalized bit only when asked.
    #[test]
    fn sampler2_forces_unnormalized_coordinates_when_asked() {
        let mut d = SamplerDesc2 {
            desc: SamplerDesc::default(),
            flags: 0,
        };
        let mut out = [0u32; 4];
        unsafe { dev_create_sampler2(std::ptr::null_mut(), &d, out.as_mut_ptr() as u64) };
        assert_eq!(out, sampler_descriptor(&d.desc));
        d.flags = SAMPLER_FLAG_NON_NORMALIZED;
        unsafe { dev_create_sampler2(std::ptr::null_mut(), &d, out.as_mut_ptr() as u64) };
        assert_eq!(
            out[0],
            sampler_descriptor(&d.desc)[0] | SAMPLER_FORCE_UNNORMALIZED
        );
    }

    #[test]
    fn console_device_slot_14_uses_console_descriptor_heap_handler() {
        assert_eq!(
            CONSOLE_DEVICE_VTABLE[DEVICE_SLOT_CREATE_DESCRIPTOR_HEAP].0,
            dev_create_descriptor_heap_x as *const ()
        );
    }

    #[cfg(windows)]
    #[test]
    fn console_create_descriptor_heap_honors_title_backing_memory_and_falls_back_for_pc_desc() {
        #[repr(C)]
        struct ConsoleHeapDesc {
            base: DescriptorHeapDesc,
            address: u64,
            size: u64,
        }
        type CreateHeap = unsafe extern "system" fn(
            *mut c_void,
            *const DescriptorHeapDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;

        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        unsafe {
            let create: CreateHeap =
                std::mem::transmute(CONSOLE_DEVICE_VTABLE[DEVICE_SLOT_CREATE_DESCRIPTOR_HEAP].0);

            // 1. CBV_SRV_UAV console-extended heap at caller-owned writable memory.
            let cbv_count = 16u32;
            let cbv_size =
                u64::from(cbv_count) * u64::from(descriptor_increment(HEAP_TYPE_CBV_SRV_UAV));
            let mut cbv_buf = vec![0x5Au8; cbv_size as usize];
            let cbv_addr = cbv_buf.as_mut_ptr() as u64;
            let cbv_desc = ConsoleHeapDesc {
                base: DescriptorHeapDesc {
                    heap_type: HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: cbv_count,
                    flags: 1, // SHADER_VISIBLE
                    node_mask: 0,
                },
                address: cbv_addr,
                size: cbv_size,
            };
            let mut heap = std::ptr::null_mut();
            assert_eq!(
                create(
                    dev,
                    std::ptr::from_ref(&cbv_desc).cast(),
                    std::ptr::null(),
                    &mut heap
                ),
                S_OK
            );
            assert!(!heap.is_null());
            assert_eq!(heap_cpu_start_x(heap), cbv_addr);
            assert_eq!(heap_gpu_start_x(heap), cbv_addr);
            assert_eq!(com_release(heap), 0);
            // Releasing the heap must not free or clobber caller-owned memory.
            assert!(cbv_buf.iter().all(|&b| b == 0x5A));

            // 2. Sampler console-extended heap (16-byte increment).
            let smp_count = 8u32;
            let smp_size =
                u64::from(smp_count) * u64::from(descriptor_increment(HEAP_TYPE_SAMPLER));
            let mut smp_buf = vec![0xA5u8; smp_size as usize];
            let smp_addr = smp_buf.as_mut_ptr() as u64;
            let smp_desc = ConsoleHeapDesc {
                base: DescriptorHeapDesc {
                    heap_type: HEAP_TYPE_SAMPLER,
                    num_descriptors: smp_count,
                    flags: 1,
                    node_mask: 0,
                },
                address: smp_addr,
                size: smp_size,
            };
            let mut smp_heap = std::ptr::null_mut();
            assert_eq!(
                create(
                    dev,
                    std::ptr::from_ref(&smp_desc).cast(),
                    std::ptr::null(),
                    &mut smp_heap
                ),
                S_OK
            );
            assert_eq!(heap_cpu_start_x(smp_heap), smp_addr);
            assert_eq!(heap_gpu_start_x(smp_heap), smp_addr);
            assert_eq!(com_release(smp_heap), 0);
            assert!(smp_buf.iter().all(|&b| b == 0xA5));

            // 3. Mismatched tail size falls back to Strata-allocated PC heap.
            let bad_size_desc = ConsoleHeapDesc {
                base: cbv_desc.base,
                address: cbv_addr,
                size: cbv_size + 32,
            };
            let mut pc_heap = std::ptr::null_mut();
            assert_eq!(
                create(
                    dev,
                    std::ptr::from_ref(&bad_size_desc).cast(),
                    std::ptr::null(),
                    &mut pc_heap
                ),
                S_OK
            );
            let pc_cpu = heap_cpu_start_x(pc_heap);
            assert!(pc_cpu != 0 && pc_cpu != cbv_addr);
            assert_eq!(com_release(pc_heap), 0);

            // 4. Unmapped tail address falls back to Strata-allocated PC heap.
            let bad_addr_desc = ConsoleHeapDesc {
                base: cbv_desc.base,
                address: 0x1000,
                size: cbv_size,
            };
            let mut pc_heap2 = std::ptr::null_mut();
            assert_eq!(
                create(
                    dev,
                    std::ptr::from_ref(&bad_addr_desc).cast(),
                    std::ptr::null(),
                    &mut pc_heap2
                ),
                S_OK
            );
            let pc_cpu2 = heap_cpu_start_x(pc_heap2);
            assert!(pc_cpu2 != 0 && pc_cpu2 != 0x1000);
            assert_eq!(com_release(pc_heap2), 0);

            // 5. Null out pointer returns S_FALSE (1).
            assert_eq!(
                create(
                    dev,
                    std::ptr::from_ref(&cbv_desc).cast(),
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                1
            );

            assert_eq!(com_release(dev), 0);
        }
    }

    #[test]
    fn dispatch_mesh_x_handles_direct_and_indirect() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let list = Com::<CommandListInner>::new_boxed(0, dev).cast::<c_void>();
        // SAFETY: `list` is a valid Com<CommandListInner>.
        unsafe {
            cl_set_graphics_root_constant(list, 0, 0xdead_beef, 0);
            cl_dispatch_mesh_x(list, 64, 0x1234, 0, 0);
            cl_set_graphics_root_constant(list, 0, 0xcafe_babe, 0);
            cl_dispatch_mesh_x(list, 0, 0, 0x8000_1000, 0);
        }
        let cmds = unsafe {
            Com::<CommandListInner>::from(list)
                .inner
                .thin
                .lock()
                .unwrap()
                .commands()
                .to_vec()
        };
        assert!(matches!(
            cmds.first(),
            Some(ThinCommand::SetRootLayout { .. })
        ));
        let direct_pos = cmds
            .iter()
            .position(|c| matches!(c, ThinCommand::DispatchMesh { x: 64, y: 1, z: 1 }))
            .expect("direct DispatchMesh recorded");
        assert!(cmds[..direct_pos].iter().any(|c| matches!(
            c,
            ThinCommand::PushUserSgprs { values, .. } if values.first() == Some(&0xdead_beef)
        )));
        let indirect_pos = cmds
            .iter()
            .position(|c| {
                matches!(
                    c,
                    ThinCommand::ExecuteIndirect {
                        layout,
                        max_count: 1,
                        args_va: 0x8000_1000,
                        count_va: 0,
                    } if layout.args == [IndirectArg::DispatchMesh]
                )
            })
            .expect("indirect DispatchMesh recorded");
        assert!(cmds[direct_pos + 1..indirect_pos].iter().any(|c| matches!(
            c,
            ThinCommand::PushUserSgprs { values, .. } if values.first() == Some(&0xcafe_babe)
        )));
        unsafe {
            com_release(list);
            com_release(dev);
        }
    }

    #[test]
    fn om_set_render_targets_filters_zeroed_dsv() {
        let dev = Com::<DeviceInner>::console_with_backend(None).cast::<c_void>();
        let list = Com::<CommandListInner>::new_boxed(0, dev).cast::<c_void>();
        let zero_desc = [0u32; 8];
        let zero_handle = std::ptr::from_ref(&zero_desc) as u64;
        // SAFETY: `list` is a valid Com<CommandListInner>; `zero_handle` points to 8 u32s.
        unsafe {
            cl_om_set_render_targets(list, 0, std::ptr::null(), 0, &zero_handle);
        }
        let cmds = unsafe {
            Com::<CommandListInner>::from(list)
                .inner
                .thin
                .lock()
                .unwrap()
                .commands()
                .to_vec()
        };
        assert_eq!(cmds.len(), 1);
        assert!(matches!(
            &cmds[0],
            ThinCommand::BindTargets { colors, depth: None } if colors.is_empty()
        ));
        unsafe {
            com_release(list);
            com_release(dev);
        }
    }
}
