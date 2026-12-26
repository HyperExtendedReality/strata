//! Console DLL `extern "system"` thunk table for `xmem.dll`, `d3d12_xs.dll`,
//! `xg_xs.dll`, `XCRDAPI.dll`, `xapu.dll`, `AcpHal.dll`, and offline `libHttpClient.GDK.dll`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use strata_gpu::runner::ComputeRunner;

use crate::audio::{XAudio2Engine, XapuHal};
use crate::gameinput::GameInputManager;
use crate::runtime::HleRuntime;
use crate::xasync::{TaskQueueDispatchMode, TaskQueuePort, XAsyncRuntime};
use crate::xgameruntime::{XGameSaveService, XUserService};
use crate::xmem_phys::XMEM_PAGE_BYTES;

/// Global HLE runtime state accessed by `extern "system"` console thunks.
struct GlobalHle {
    runner: std::sync::Arc<ComputeRunner>,
    runtime: HleRuntime,
}

/// Global Audio HLE state (`XAudio2Engine` + `XapuHal`) independent of Vulkan initialization.
struct GlobalAudio {
    xaudio2: XAudio2Engine,
    xapu: XapuHal,
    /// `IXAudio2EngineCallback`s (`RegisterForCallbacks`).
    engine_callbacks: Vec<usize>,
    /// Voice events raised outside a render pass (flushes), delivered by
    /// the audio thread.
    pending: Vec<crate::audio::CallbackEvent>,
}

/// Global GDK runtime state (`XAsync`, `XUser`, `XGameSave`, `GameInput`).
struct GlobalGdk {
    xasync: XAsyncRuntime,
    users: XUserService,
    saves: XGameSaveService,
    gameinput: GameInputManager,
}

// SAFETY: GlobalHle is exclusively accessed behind a Mutex.
unsafe impl Send for GlobalHle {}

static GLOBAL_HLE: OnceLock<Option<Mutex<GlobalHle>>> = OnceLock::new();
static GLOBAL_AUDIO: OnceLock<Mutex<GlobalAudio>> = OnceLock::new();
static GLOBAL_GDK: OnceLock<Mutex<GlobalGdk>> = OnceLock::new();
static AUDIO_STUB_CALLS: AtomicU64 = AtomicU64::new(0);
static UNIMPLEMENTED_STUB_CALLS: AtomicU64 = AtomicU64::new(0);

fn with_gdk<R>(f: impl FnOnce(&mut GlobalGdk) -> R) -> R {
    let lock = GLOBAL_GDK.get_or_init(|| {
        Mutex::new(GlobalGdk {
            xasync: XAsyncRuntime::new(),
            users: XUserService::new(),
            saves: XGameSaveService::new(std::env::temp_dir().join("strata_saves")),
            gameinput: GameInputManager::new(),
        })
    });
    f(&mut lock.lock().unwrap())
}

fn with_audio<R>(f: impl FnOnce(&mut GlobalAudio) -> R) -> R {
    let lock = GLOBAL_AUDIO.get_or_init(|| {
        Mutex::new(GlobalAudio {
            xaudio2: XAudio2Engine::new(48_000),
            xapu: XapuHal::new(),
            engine_callbacks: Vec::new(),
            pending: Vec::new(),
        })
    });
    f(&mut lock.lock().unwrap())
}

thread_local! {
    static IN_HLE_LOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn global_hle() -> Option<&'static Mutex<GlobalHle>> {
    GLOBAL_HLE
        .get_or_init(|| {
            let adapter = crate::config::runtime().gpu_adapter.clone();
            // A device the driver refuses for a moment (others are being made
            // or are full) is asked for again: without one nothing is drawn.
            let mut asked = 0;
            let runner = loop {
                asked += 1;
                match ComputeRunner::new_on(adapter.as_deref()).or_else(|_| ComputeRunner::new()) {
                    Ok(runner) => break runner,
                    Err(e) => {
                        let done =
                            asked == 5 || matches!(e, strata_gpu::context::GpuError::NoDevice);
                        crate::crash::log_line(&format!(
                            "no graphics device (ask {asked}): {e}{}",
                            if done { "" } else { "; asking again" }
                        ));
                        if done {
                            return None;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                }
            };
            Some(Mutex::new(GlobalHle {
                runner: std::sync::Arc::new(runner),
                runtime: HleRuntime::new(),
            }))
        })
        .as_ref()
}

fn with_hle<R>(f: impl FnOnce(&mut GlobalHle) -> R) -> Option<R> {
    let lock = global_hle()?;
    struct HleLockDepthGuard(bool);
    impl Drop for HleLockDepthGuard {
        fn drop(&mut self) {
            IN_HLE_LOCK.with(|c| c.set(self.0));
        }
    }
    let mut guard = lock.lock().unwrap();
    let prev = IN_HLE_LOCK.with(|c| c.replace(true));
    let _depth = HleLockDepthGuard(prev);
    Some(f(&mut guard))
}

/// Returns the shared Vulkan runner and UMA manager used by HLE XMem thunks so
/// the D3D12 device runs on the exact same `VkDevice` and GPUVM mappings.
pub(crate) fn shared_gpu_and_uma() -> Option<(
    std::sync::Arc<ComputeRunner>,
    std::sync::Arc<std::sync::Mutex<strata_gpu::uma::UmaManager>>,
)> {
    with_hle(|g| {
        (
            std::sync::Arc::clone(&g.runner),
            std::sync::Arc::clone(&g.runtime.uma),
        )
    })
}

pub fn audio_stub_call_count() -> u64 {
    AUDIO_STUB_CALLS.load(Ordering::Relaxed)
}

pub fn unimplemented_stub_call_count() -> u64 {
    UNIMPLEMENTED_STUB_CALLS.load(Ordering::Relaxed)
}

pub(crate) fn note_unimplemented_call() {
    UNIMPLEMENTED_STUB_CALLS.fetch_add(1, Ordering::Relaxed);
}

// ============================================================================
// ID3DBlob COM Object (for D3D12SerializeVersionedRootSignature)
// ============================================================================

#[repr(C)]
pub struct BlobVTable {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub get_buffer_pointer: unsafe extern "system" fn(*mut c_void) -> *mut c_void,
    pub get_buffer_size: unsafe extern "system" fn(*mut c_void) -> usize,
}

#[repr(C)]
pub struct ComBlob {
    pub vtable: &'static BlobVTable,
    pub ref_count: AtomicU32,
    pub data: Vec<u8>,
}

static BLOB_VTABLE: BlobVTable = BlobVTable {
    query_interface: blob_qi,
    add_ref: blob_add_ref,
    release: blob_release,
    get_buffer_pointer: blob_get_ptr,
    get_buffer_size: blob_get_size,
};

impl ComBlob {
    pub fn new_boxed(data: Vec<u8>) -> *mut Self {
        Box::into_raw(Box::new(Self {
            vtable: &BLOB_VTABLE,
            ref_count: AtomicU32::new(1),
            data,
        }))
    }
}

unsafe extern "system" fn blob_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8000_4002u32 as i32;
    }
    unsafe {
        blob_add_ref(this);
        *out = this;
    }
    0
}

unsafe extern "system" fn blob_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComBlob) };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn blob_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComBlob) };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut ComBlob)) };
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn blob_get_ptr(this: *mut c_void) -> *mut c_void {
    let obj = unsafe { &mut *(this as *mut ComBlob) };
    obj.data.as_mut_ptr() as *mut c_void
}

unsafe extern "system" fn blob_get_size(this: *mut c_void) -> usize {
    let obj = unsafe { &*(this as *const ComBlob) };
    obj.data.len()
}

// ============================================================================
// xmem.dll
// ============================================================================

/// Whether a Win32/XMem page protection includes any execute permission
/// (`PAGE_EXECUTE`, `PAGE_EXECUTE_READ`, `PAGE_EXECUTE_READWRITE`, `PAGE_EXECUTE_WRITECOPY`).
fn has_execute_protect(protect: u32) -> bool {
    (protect & 0xF0) != 0
}

/// Promotes committed host pages to `PAGE_EXECUTE_READWRITE` so CPU execution
/// succeeds (avoiding DEP `0xC0000005` faults) while keeping host pages
/// read/write for GPU sync and write-watch.
pub(crate) unsafe fn promote_host_execute_readwrite(addr: u64, len: usize) {
    #[cfg(windows)]
    {
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;
        if addr == 0 || len == 0 {
            return;
        }
        // Slots of a placeholder reservation are separate allocations.
        if crate::phys_section::enabled() && crate::phys_section::managed(addr) {
            crate::phys_section::protect(addr, len as u64, PAGE_EXECUTE_READWRITE);
            return;
        }
        let real = crate::loader::host_export("kernel32.dll", "VirtualProtect");
        if real == 0 {
            return;
        }
        let mut old = 0u32;
        // SAFETY: kernel32's `VirtualProtect` on committed host pages.
        let _ = unsafe {
            std::mem::transmute::<
                usize,
                unsafe extern "system" fn(*mut c_void, usize, u32, *mut u32) -> i32,
            >(real)(addr as *mut c_void, len, PAGE_EXECUTE_READWRITE, &mut old)
        };
    }
    #[cfg(not(windows))]
    {
        let _ = (addr, len);
    }
}

const MEM_LARGE_PAGES: u32 = 0x2000_0000;
const MEM_RELEASE: u32 = 0x8000;
/// Most 64 KiB physical pages one call can name: the 21-bit PFN space.
const XMEM_MAX_PHYSICAL_PAGES: usize = crate::xmem_phys::MAX_PFN_21BIT as usize + 1;

/// The byte size `XMemVirtualAlloc` reserves for `size`, or `None` when it
/// overflows. Large-page requests round up to whole 64 KiB pages.
fn xmem_alloc_size(size: usize, alloc_type: u32) -> Option<usize> {
    if (alloc_type & MEM_LARGE_PAGES) != 0 {
        size.max(XMEM_PAGE_BYTES)
            .checked_next_multiple_of(XMEM_PAGE_BYTES)
    } else {
        Some(size.max(64))
    }
}

/// Validates a run of `num_pages` 64 KiB pages starting at `base`: the page
/// count must fit the PFN space and the run must not wrap the address space.
/// Rejecting these before touching the pool keeps slice construction and
/// address arithmetic in the page map well-defined.
fn xmem_page_run_valid(base: u64, num_pages: usize) -> bool {
    num_pages <= XMEM_MAX_PHYSICAL_PAGES
        && (num_pages as u64)
            .checked_mul(XMEM_PAGE_BYTES as u64)
            .and_then(|len| base.checked_add(len))
            .is_some()
}

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RESET: u32 = 0x8_0000;
const MEM_RESET_UNDO: u32 = 0x100_0000;
/// `XMemVirtualAlloc` 64 KiB physical-page reservation flags (`MEM_LARGE_PAGES | MEM_PHYSICAL`).
const XMEM_PAGES_64K: u32 = MEM_LARGE_PAGES | crate::xmem_reserve::MEM_PHYSICAL;
/// `XMemVirtualAlloc` attribute bit of 32-bit graphics memory.
const XMEM_VA_ATTR_32BIT: u64 = 4;
/// `XMEM_2MB_ALIGN`: a 2 MiB-aligned address, whatever the page size.
const XMEM_VA_ATTR_ALIGN_2M: u64 = 0x40;

fn xmem_va_alignment(alloc_type: u32, attributes: u64) -> usize {
    const TWO_MIB: usize = 2 << 20;
    let pages_2m =
        alloc_type & (MEM_LARGE_PAGES | crate::xmem_reserve::MEM_PHYSICAL) == MEM_LARGE_PAGES;
    if pages_2m || attributes & XMEM_VA_ATTR_ALIGN_2M != 0 {
        TWO_MIB
    } else {
        0
    }
}

/// VA range `(lowest, highest)` from Xbox `XMemVirtualAlloc` attributes: bit 2 =
/// 32-bit (`[0, 4 GiB)`), otherwise `[4 GiB, 2^bits)` where `bits = 40` when bits
/// 12..15 are 0, or `47 - field` otherwise.
fn xmem_va_range(req_va: u64, attributes: u64) -> Option<(u64, u64)> {
    if req_va != 0 {
        return None;
    }
    if attributes & XMEM_VA_ATTR_32BIT != 0 {
        return Some((0, XMEM_LOW_CEILING));
    }
    let field = (attributes >> 12) & 7;
    let bits = if field == 0 { 40 } else { 47 - field };
    Some((1u64 << 32, (1u64 << bits) - 1))
}
/// Where 64-bit title memory of `len` bytes is placed first inside an
/// [`xmem_va_range`]: above the numbers the driver gives its device addresses.
///
/// Strata passes title and device addresses through the same lookups, and the
/// driver hands device addresses out from about 12 GiB up (0x3_0000_0000 to
/// 0x9_e3a0_0000 seen on an RX 580). The title's two 16 GiB
/// windows went to the first free range from 4 GiB and so covered all of
/// them: a device address no allocation held any more was taken for title
/// memory, committed there, and from then on hid the live buffer with that
/// device address (run G249, `address clash`).
fn clear_of_device_addresses(lowest: u64, highest: u64, len: u64) -> u64 {
    const DEVICE_TOP: u64 = strata_gpu::uma::TITLE_FROM;
    /// Windows this big go further up, so the title's main heap stays at
    /// `DEVICE_TOP`, where the diagnostics and older logs have it.
    const WINDOW: u64 = 4 << 30;
    const WINDOWS_FROM: u64 = 0x40_0000_0000;
    let floor = if len >= WINDOW {
        WINDOWS_FROM
    } else {
        DEVICE_TOP
    };
    let fits = floor.checked_add(len).is_some_and(|end| end - 1 <= highest);
    if lowest >= 1 << 32 && fits {
        lowest.max(floor)
    } else {
        lowest
    }
}

/// `XMemAlloc` / `XMemAllocDefault` attribute bit 33: a 32-bit address.
const XMEM_ALLOC_ATTR_32BIT: u64 = 1 << 33;
/// Highest address of 32-bit memory.
const XMEM_LOW_CEILING: u64 = u32::MAX as u64;

/// Whether `base` is a whole number of 64 KiB physical pages' address.
fn xmem_page_aligned(base: u64) -> bool {
    base % XMEM_PAGE_BYTES as u64 == 0
}

/// Makes `[va, va + len)` Tier 1 zero-copy UMA memory when it lies inside a
/// VA-only `XMemVirtualAlloc` reservation: each untouched chunk is committed
/// in place and imported into a BDA, so the console address stays the host
/// pointer. `None` when the range is not inside a reservation.
/// Backs a physical-page mapping at `[va, va + len)`: committed for the CPU
/// only, imported for the GPU when a GPU path asks for it
/// ([`crate::pin_demand`]). The title maps its whole console budget this
/// way, its own heaps included, and pinning all of it at map time pinned
/// some 9 GB a GPU never read.
#[track_caller]
fn map_commit(g: &mut GlobalHle, va: u64, len: u64) -> Option<bool> {
    if crate::pin_demand::eager() {
        return materialize_reserved_at(g, va, len, std::panic::Location::caller());
    }
    // Chunks already imported stay as they are; the rest is committed.
    let ok = crate::xmem_reserve::commit_for_cpu(va, len)?;
    if ok {
        crate::pin_demand::note_cpu_only(len);
    }
    Some(ok)
}

/// Bytes imported per call site of [`materialize_reserved`] (diagnostics).
static PIN_SITES: Mutex<std::collections::BTreeMap<String, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

fn note_pin_site(site: &std::panic::Location<'static>, bytes: u64) {
    let mut m = PIN_SITES.lock().unwrap_or_else(|e| e.into_inner());
    let before: u64 = m.values().sum();
    *m.entry(format!(
        "{}:{}",
        site.file().rsplit(['/', '\\']).next().unwrap_or(""),
        site.line()
    ))
    .or_default() += bytes;
    if (before + bytes) >> 30 != before >> 30 {
        let list: Vec<String> = m
            .iter()
            .map(|(l, b)| format!("{l}={:.2}G", *b as f64 / (1u64 << 30) as f64))
            .collect();
        crate::crash::log_line(&format!("UMA pinned by site: {}", list.join(" ")));
    }
}

#[track_caller]
fn materialize_reserved(g: &mut GlobalHle, va: u64, len: u64) -> Option<bool> {
    materialize_reserved_at(g, va, len, std::panic::Location::caller())
}

fn materialize_reserved_at(
    g: &mut GlobalHle,
    va: u64,
    len: u64,
    site: &'static std::panic::Location<'static>,
) -> Option<bool> {
    // Another thread may be materializing an overlapping chunk: wait (bounded)
    // for it instead of reporting success before the pages are backed.
    for _ in 0..5000 {
        let claim = crate::xmem_reserve::with_table(|t| t.claim_chunks(va, len))?;
        let (base, generation) = (claim.base, claim.generation);
        let mut failed = false;
        for &(chunk_base, chunk_len) in &claim.chunks {
            if failed {
                crate::xmem_reserve::with_table(|t| t.abort_chunk(base, generation, chunk_base));
                continue;
            }
            let committed = crate::xmem_reserve::commit_chunk(chunk_base, chunk_len);
            if let Some(len) = crate::xmem_reserve::with_table(|t| t.len_of(base)) {
                strata_gpu::span::set_reserved_hook(|| {
                    crate::xmem_reserve::with_table(|t| t.ranges())
                });
                g.runtime
                    .uma
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .open_span(&g.runner, base, len);
            }
            if !committed {
                crate::crash::log_line(&format!(
                    "materialize_reserved: commit_chunk({chunk_base:#x}, {chunk_len:#x}) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let ok = if !committed {
                Some(false)
            } else {
                crate::phys_section::import_comes(chunk_base, chunk_len);
                let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: committed read/write just above; it stays committed
                // until the reservation is released, after this import is freed.
                let guarded = strata_gpu::guard_blocks::enabled()
                    && unsafe {
                        uma.xmem_import_committed_guarded(
                            &g.runner,
                            chunk_base as *mut u8,
                            chunk_len,
                        )
                    }
                    .is_ok();
                if guarded {
                    Some(true)
                } else {
                    match unsafe {
                        uma.xmem_import_committed_identity(
                            &g.runner,
                            chunk_base as *mut u8,
                            chunk_len,
                        )
                    } {
                        Ok(_) => Some(true),
                        Err(e) => {
                            // The driver pins no more host memory (some 15 GB
                            // on a 32 GB PC with an RX 580): leave the chunk
                            // unmaterialized (abort_chunk) so future GPU VA
                            // lookups can retry after reclamation, while
                            // keeping the CPU pages committed.
                            static LOGGED: std::sync::atomic::AtomicU32 =
                                std::sync::atomic::AtomicU32::new(0);
                            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                                let detail = describe_import_regions(chunk_base, chunk_len);
                                crate::crash::log_line(&format!(
                                    "materialize_reserved: xmem_import_committed_identity({chunk_base:#x}, {chunk_len:#x}) failed: {e:?}; kept for the CPU only ({detail})"
                                ));
                            }
                            crate::xmem_reserve::with_table(|t| {
                                t.abort_chunk(base, generation, chunk_base)
                            });
                            None
                        }
                    }
                }
            };
            let Some(ok) = ok else {
                continue;
            };
            if !ok {
                failed = true;
                crate::xmem_reserve::with_table(|t| t.abort_chunk(base, generation, chunk_base));
                continue;
            }
            note_pin_site(site, chunk_len);
            let live =
                crate::xmem_reserve::with_table(|t| t.complete_chunk(base, generation, chunk_base));
            if !live {
                // The reservation vanished mid-import: drop the stale import.
                g.runtime.xmem_free(&g.runner, chunk_base);
            }
        }
        if failed {
            return Some(false);
        }
        if !claim.busy {
            return Some(true);
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    Some(false)
}

/// The import chunk of a VA-only reservation of `len` bytes: 16 MiB, or 4 MiB for the title's
/// streaming windows (16 GiB each). A streamed block brings its whole chunk into the card's budget
/// of system memory, filler and all: with 16 MiB run G253 had 10 GiB imported for 1.4 GiB streamed,
/// and from 480 s on every allocation was refused.
///
/// Small chunks need spans, which keep neighbours unbroken for the GPU.
fn reserve_only_chunk(len: u64) -> u64 {
    const WINDOW: u64 = 4 << 30;
    let section = crate::xmem_phys::section_split_bytes_from_env() as u64;
    let spans = len >= WINDOW && with_hle(|g| g.runner.spans()).unwrap_or(false);
    section.min(if spans { 4 << 20 } else { 16 << 20 })
}

/// Reserves VA-only address space in `[lowest, highest]` with `align`,
/// releasing the targeted `< 4 GiB` startup cushion or `>= 4 GiB` `spare_va`
/// and retrying once if the initial reservation fails.
fn reserve_in_range_with_spare(lowest: u64, highest: u64, len: usize, align: usize) -> Option<u64> {
    let mut chunk = crate::xmem_phys::section_split_bytes_from_env() as u64;
    let explicit_section = crate::envx::var("STRATA_SECTION_MB").is_ok();
    if !explicit_section && len > 64 * 1024 * 1024 {
        chunk = chunk.min(16 * 1024 * 1024);
    }
    reserve_in_range_with_spare_chunk(lowest, highest, len, align, chunk)
}

fn reserve_in_range_with_spare_chunk(
    lowest: u64,
    highest: u64,
    len: usize,
    align: usize,
    chunk: u64,
) -> Option<u64> {
    let clear = clear_of_device_addresses(lowest, highest, len as u64);
    if clear > lowest
        && let Some(base) =
            crate::xmem_reserve::reserve_in_range_aligned_chunk(clear, highest, len, align, chunk)
    {
        return Some(base);
    }
    if let Some(base) =
        crate::xmem_reserve::reserve_in_range_aligned_chunk(lowest, highest, len, align, chunk)
    {
        return Some(base);
    }
    if highest <= u64::from(u32::MAX) && crate::xmem_phys::release_low_4gib_reservation() {
        return crate::xmem_reserve::reserve_in_range_aligned_chunk(
            lowest, highest, len, align, chunk,
        );
    }
    if lowest >= (1u64 << 32) && with_hle(|g| g.runtime.spare_va.release()).unwrap_or(false) {
        return crate::xmem_reserve::reserve_in_range_aligned_chunk(
            lowest, highest, len, align, chunk,
        );
    }
    None
}

/// Commits and imports the covering chunk when an access violation hits an
/// uncommitted demand-commit XMem reservation.
pub(crate) fn on_demand_commit_fault(fault_va: u64) -> bool {
    let Some((chunk_base, chunk_len)) = crate::xmem_reserve::demand_chunk_at(fault_va) else {
        return false;
    };
    if IN_HLE_LOCK.with(|c| c.get()) || !crate::pin_demand::eager() {
        // The CPU touched it first: committed for the CPU only, pinned for
        // the GPU when a GPU path asks for it (`crate::pin_demand`).
        let ok = crate::xmem_reserve::commit_chunk(chunk_base, chunk_len);
        if ok {
            crate::pin_demand::note_cpu_only(chunk_len);
        }
        return ok;
    }
    with_hle(|g| materialize_reserved(g, fault_va, 1)).flatten() == Some(true)
}

fn describe_import_regions(base: u64, len: u64) -> String {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Mbi {
            base: usize,
            alloc_base: usize,
            alloc_protect: u32,
            _pad1: u32,
            region_size: usize,
            state: u32,
            protect: u32,
            ty: u32,
            _pad2: u32,
        }
        let vq = crate::loader::host_export("kernel32.dll", "VirtualQuery");
        if vq == 0 {
            return "no VirtualQuery".into();
        }
        // SAFETY: kernel32's `VirtualQuery`.
        let f: unsafe extern "system" fn(*const c_void, *mut Mbi, usize) -> usize =
            unsafe { std::mem::transmute(vq) };
        let end = base.saturating_add(len);
        let mut cur = base;
        let mut parts = Vec::new();
        while cur < end && parts.len() < 4 {
            let mut mbi = std::mem::MaybeUninit::<Mbi>::zeroed();
            // SAFETY: `mbi` is valid for writes of `size_of::<Mbi>()`.
            if unsafe {
                f(
                    cur as *const c_void,
                    mbi.as_mut_ptr(),
                    std::mem::size_of::<Mbi>(),
                )
            } == 0
            {
                parts.push(format!("+{:#x}:vq=0", cur - base));
                break;
            }
            // SAFETY: initialized by `VirtualQuery`.
            let m = unsafe { mbi.assume_init() };
            let r_end = (m.base as u64).saturating_add(m.region_size as u64);
            // Flag non-COMMIT, non-RW, or first/distinct MEM_* type transitions.
            if m.state != MEM_COMMIT || m.protect != 0x04 || m.ty != 0x20000 {
                parts.push(format!(
                    "+{:#x}+{:#x}:state={:#x},prot={:#x},ty={:#x}",
                    cur - base,
                    r_end.min(end).saturating_sub(cur),
                    m.state,
                    m.protect,
                    m.ty
                ));
            }
            if r_end <= cur {
                break;
            }
            cur = r_end;
        }
        if parts.is_empty() {
            "all COMMIT RW PRIVATE".into()
        } else {
            parts.join(" ")
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (base, len);
        "non-windows".into()
    }
}

/// Ensures any lazy VA-only `xmem_reserve` chunks overlapping `[va, va + len)`
/// are committed and imported before a D3D12 console placement checks writability.
#[track_caller]
pub(crate) fn ensure_xmem_reserved_committed(va: u64, len: u64) -> bool {
    let site = std::panic::Location::caller();
    with_hle(|g| materialize_reserved_at(g, va, len, site))
        .flatten()
        .unwrap_or(false)
}

/// Commits and imports the chunks of `[va, va + len)` before the title gets
/// them. False, with nothing done, on a thread that holds the layer's lock.
#[track_caller]
pub(crate) fn import_before_use(va: u64, len: u64) -> bool {
    const CHUNK_STEP: usize = 4 << 20;
    if IN_HLE_LOCK.with(|c| c.get()) {
        return false;
    }
    // Mostly done already: the layer's lock is not asked for then.
    let end = va.saturating_add(len.max(1));
    let wanted = crate::xmem_reserve::with_table(|t| {
        (va..end)
            .step_by(CHUNK_STEP)
            .chain([end - 1])
            .any(|at| t.needs_materialize_at(at).is_some())
    });
    !wanted || ensure_xmem_reserved_committed(va, len)
}

/// `PVOID XMemVirtualAlloc(PVOID address, SIZE_T size, ULONG allocation_type,
/// XALLOC_ATTRIBUTES attributes, ULONG protect)`
pub(crate) unsafe extern "system" fn xmem_virtual_alloc(
    address: *mut c_void,
    size: usize,
    alloc_type: u32,
    attributes: u64,
    protect: u32,
) -> *mut c_void {
    let got = unsafe { xmem_virtual_alloc_inner(address, size, alloc_type, attributes, protect) };
    if !got.is_null() && alloc_type & MEM_RESERVE != 0 {
        strata_gpu::card_only::reserved(
            got as u64,
            (size as u64).next_multiple_of(0x1_0000),
            (alloc_type, attributes, protect),
            !address.is_null(),
        );
    }
    // A new range (one Strata placed, or a reservation at an asked
    // address) is claimed; a commit inside one already handed out is not.
    if crate::owner_check::enabled()
        && !got.is_null()
        && (address.is_null() || alloc_type & MEM_RESERVE != 0)
        && alloc_type & crate::xmem_phys::MEM_REPLACE_PLACEHOLDER == 0
    {
        crate::owner_check::claim(
            "XMemVirtualAlloc",
            got as u64,
            (size as u64).next_multiple_of(0x1_0000),
        );
    }
    got
}

unsafe fn xmem_virtual_alloc_inner(
    address: *mut c_void,
    size: usize,
    alloc_type: u32,
    attributes: u64,
    protect: u32,
) -> *mut c_void {
    // `VirtualAlloc` fails an empty request; so does this.
    if size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    if alloc_type & crate::xmem_phys::MEM_REPLACE_PLACEHOLDER != 0 {
        return xmem_replace_placeholder(address, size, alloc_type, protect);
    }
    let commit = alloc_type & MEM_COMMIT != 0;
    let is_placeholder = (alloc_type & crate::xmem_phys::MEM_RESERVE_PLACEHOLDER != 0)
        || (alloc_type & XMEM_PAGES_64K == XMEM_PAGES_64K
            && alloc_type & MEM_RESERVE != 0
            && !commit);
    if is_placeholder {
        return xmem_reserve_placeholder(address as u64, size, alloc_type, attributes, protect);
    }
    // An unrepresentable rounded size fails like any other exhausted
    // allocation instead of panicking across the guest ABI boundary.
    let Some(aligned_size) = xmem_alloc_size(size, alloc_type) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let req_va = address as u64;
    if alloc_type & (MEM_COMMIT | MEM_RESERVE) == 0 {
        // MEM_RESET / MEM_RESET_UNDO only hint at contents of memory already
        // there; anything else without a commit or reserve is invalid.
        return if alloc_type & (MEM_RESET | MEM_RESET_UNDO) != 0
            && req_va != 0
            && xmem_range_owned(req_va, aligned_size as u64)
        {
            address
        } else {
            set_last_error(ERROR_INVALID_PARAMETER);
            std::ptr::null_mut()
        };
    }
    // Committing again inside memory this call already handed out (always
    // committed here) succeeds at the same address, as `VirtualAlloc` does.
    if commit && req_va != 0 && crate::xmem_reserve::alloc_contains(req_va, aligned_size as u64) {
        if has_execute_protect(protect) {
            unsafe { promote_host_execute_readwrite(req_va, aligned_size) };
            crate::xmem_reserve::set_protection(
                req_va,
                req_va.saturating_add(aligned_size as u64),
                protect,
            );
        }
        return address;
    }
    // 32-bit graphics memory is placed below 4 GiB. Never return an
    // unrestricted address when the low address space is exhausted.
    let low = req_va == 0 && attributes & XMEM_VA_ATTR_32BIT != 0;
    // Committing inside an existing VA-only reservation makes it Tier 1 in place.
    // In a reserve-only one the asked range is committed first, exactly: the
    // rest of its chunks may be the filler page (`xmem_reserve::commit_chunk`).
    if commit && req_va != 0 && crate::xmem_reserve::with_table(|t| t.is_reserve_only(req_va)) {
        if !crate::xmem_reserve::commit_exact(req_va, aligned_size as u64) {
            crate::crash::log_line(&format!(
                "XMemVirtualAlloc commit in a reservation ({req_va:#x} + {aligned_size:#x}) failed: {}",
                std::io::Error::last_os_error()
            ));
            return std::ptr::null_mut();
        }
        if !crate::pin_demand::eager() {
            if has_execute_protect(protect) {
                unsafe { promote_host_execute_readwrite(req_va, aligned_size) };
                crate::xmem_reserve::set_protection(
                    req_va,
                    req_va.saturating_add(aligned_size as u64),
                    protect,
                );
            }
            return address;
        }
    }
    if commit
        && req_va != 0
        && let Some(ok) =
            with_hle(|g| materialize_reserved(g, req_va, aligned_size as u64)).flatten()
    {
        if !ok {
            crate::crash::log_line(&format!(
                "XMemVirtualAlloc commit ({req_va:#x} + {aligned_size:#x}, type {alloc_type:#x}) failed: {}",
                std::io::Error::last_os_error()
            ));
        } else if has_execute_protect(protect) {
            unsafe { promote_host_execute_readwrite(req_va, aligned_size) };
            crate::xmem_reserve::set_protection(
                req_va,
                req_va.saturating_add(aligned_size as u64),
                protect,
            );
        }
        return if ok { address } else { std::ptr::null_mut() };
    }
    let reserve_only = !commit && alloc_type & MEM_RESERVE != 0;
    if !reserve_only {
        if req_va == 0 {
            let (lowest, highest) =
                xmem_va_range(0, attributes).unwrap_or((1u64 << 32, (1u64 << 40) - 1));
            let align = xmem_va_alignment(alloc_type, attributes);
            let chunk_bytes = crate::xmem_phys::section_split_bytes_from_env();
            if aligned_size > chunk_bytes {
                // Large committed heaps (e.g. 2.2 GiB WC heap, 6.2 GiB streaming heap)
                // are reserved in the console VA window. Non-executable heaps are
                // demand-committed in 16 MiB chunks on first fault / GPU placement so
                // multi-GiB address space does not exhaust host commit or GTT upfront.
                let Some(len) = aligned_size.checked_next_multiple_of(XMEM_PAGE_BYTES) else {
                    return std::ptr::null_mut();
                };
                if !has_execute_protect(protect) {
                    let demand_chunk = (chunk_bytes.min(16 * 1024 * 1024)) as u64;
                    let Some(base) = reserve_in_range_with_spare_chunk(
                        lowest,
                        highest,
                        len,
                        align,
                        demand_chunk,
                    ) else {
                        crate::crash::log_line(&format!(
                            "XMemVirtualAlloc demand-reserve ({len:#x} bytes, type {alloc_type:#x}, attr {attributes:#x}, low={low}) failed: {}",
                            std::io::Error::last_os_error()
                        ));
                        return std::ptr::null_mut();
                    };
                    crate::xmem_reserve::mark_demand_commit(base);
                    return base as *mut c_void;
                }
                let Some(base) = reserve_in_range_with_spare(lowest, highest, len, align) else {
                    crate::crash::log_line(&format!(
                        "XMemVirtualAlloc commit-reserve ({len:#x} bytes, type {alloc_type:#x}, attr {attributes:#x}, low={low}) failed: {}",
                        std::io::Error::last_os_error()
                    ));
                    return std::ptr::null_mut();
                };
                let ok = with_hle(|g| materialize_reserved(g, base, len as u64)).flatten();
                if ok == Some(true) {
                    unsafe { promote_host_execute_readwrite(base, len) };
                    crate::xmem_reserve::set_protection(
                        base,
                        base.saturating_add(len as u64),
                        protect,
                    );
                    return base as *mut c_void;
                }
                // SAFETY: `base` was just reserved above.
                unsafe { xmem_virtual_free(base as *mut c_void, 0, MEM_RELEASE) };
                crate::crash::log_line(&format!(
                    "XMemVirtualAlloc commit-materialize ({base:#x} + {len:#x}, type {alloc_type:#x}, attr {attributes:#x}, low={low}) failed: {}",
                    std::io::Error::last_os_error()
                ));
                return std::ptr::null_mut();
            }
            let clear = clear_of_device_addresses(lowest, highest, aligned_size as u64);
            if let Some(va) = with_hle(|g| {
                let mut from = |lowest| {
                    g.runtime
                        .xmem_virtual_alloc_in_range(
                            &g.runner,
                            lowest,
                            highest,
                            aligned_size as u64,
                            align,
                        )
                        .ok()
                        .map(|(va, _bda)| va)
                };
                from(clear).or_else(|| (clear > lowest).then(|| from(lowest)).flatten())
            })
            .flatten()
            {
                crate::xmem_reserve::track_alloc(va, aligned_size as u64);
                if has_execute_protect(protect) {
                    unsafe { promote_host_execute_readwrite(va, aligned_size) };
                    crate::xmem_reserve::set_protection(
                        va,
                        va.saturating_add(aligned_size as u64),
                        protect,
                    );
                }
                return va as *mut c_void;
            }
        } else if let Some(va) = with_hle(|g| {
            g.runtime
                .xmem_virtual_alloc(&g.runner, req_va, aligned_size as u64)
                .ok()
                .map(|(va, _bda)| va)
        })
        .flatten()
        {
            crate::xmem_reserve::track_alloc(va, aligned_size as u64);
            if has_execute_protect(protect) {
                unsafe { promote_host_execute_readwrite(va, aligned_size) };
                crate::xmem_reserve::set_protection(
                    va,
                    va.saturating_add(aligned_size as u64),
                    protect,
                );
            }
            return va as *mut c_void;
        }
        crate::crash::log_line(&format!(
            "XMemVirtualAlloc commit ({req_va:#x} + {aligned_size:#x}, type {alloc_type:#x}, attr {attributes:#x}, low={low}) failed: {}",
            std::io::Error::last_os_error()
        ));
        return std::ptr::null_mut();
    }
    // VA-only reservation: reserve address space only and materialize Tier 1
    // chunks on map/commit.
    let Some(len) = aligned_size.checked_next_multiple_of(XMEM_PAGE_BYTES) else {
        return std::ptr::null_mut();
    };
    let align = xmem_va_alignment(alloc_type, attributes);
    let reserve_chunk = reserve_only_chunk(len as u64);
    let base = if let Some((lowest, highest)) = xmem_va_range(req_va, attributes) {
        reserve_in_range_with_spare_chunk(lowest, highest, len, align, reserve_chunk)
    } else {
        crate::xmem_reserve::reserve(req_va, len)
    };
    if let Some(b) = base {
        crate::xmem_reserve::mark_reserve_only(b);
    }
    if base.is_none() {
        crate::crash::log_line(&format!(
            "XMemVirtualAlloc reserve ({len:#x} bytes, type {alloc_type:#x}, attr {attributes:#x}, low={low}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    base.map_or(std::ptr::null_mut(), |b| b as *mut c_void)
}

const MEM_DECOMMIT: u32 = 0x4000;

/// Placeholder reservations `XMemVirtualAlloc` handed out
/// (`MEM_RESERVE_PLACEHOLDER`), as the title splits (`VirtualFree` with
/// `MEM_PRESERVE_PLACEHOLDER`) and replaces (`MEM_REPLACE_PLACEHOLDER`)
/// them. The address space under them is one VA-only reservation; pieces
/// are backed when physical pages are mapped into them, as any reservation's.
///
/// The title's graphics memory setup (0x141e86440) reserves one placeholder,
/// splits it in five, replaces each piece with `MEM_PHYSICAL` and maps
/// physical pages into it. Without this the placeholder was ordinary memory,
/// Windows refused the split, and graphics init failed (int3 at +0x19f4f58).
fn placeholders() -> std::sync::MutexGuard<'static, crate::xmem_phys::PlaceholderTable> {
    static TABLE: OnceLock<Mutex<crate::xmem_phys::PlaceholderTable>> = OnceLock::new();
    TABLE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

const ERROR_INVALID_PARAMETER: u32 = 87;

fn set_last_error(code: u32) {
    let f = crate::loader::host_export("kernel32.dll", "SetLastError");
    if f != 0 {
        // SAFETY: kernel32's `SetLastError(DWORD)`.
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u32)>(f)(code) };
    }
}

/// `XMemVirtualAlloc(address, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
/// attributes, PAGE_NOACCESS)`: address space only, tracked as a
/// placeholder.
fn xmem_reserve_placeholder(
    req_va: u64,
    size: usize,
    alloc_type: u32,
    attributes: u64,
    protect: u32,
) -> *mut c_void {
    const PAGE_NOACCESS: u32 = 1;
    const HOST_PROTECTION: u32 = 0x1ff;
    let host_protect = protect & HOST_PROTECTION;
    let explicit_placeholder = alloc_type & crate::xmem_phys::MEM_RESERVE_PLACEHOLDER != 0;
    if alloc_type & MEM_RESERVE == 0
        || alloc_type & (MEM_COMMIT | crate::xmem_phys::MEM_REPLACE_PLACEHOLDER) != 0
        || (explicit_placeholder && host_protect != 0 && host_protect != PAGE_NOACCESS)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    let Some(len) = size.checked_next_multiple_of(XMEM_PAGE_BYTES) else {
        return std::ptr::null_mut();
    };
    let low = req_va == 0 && attributes & XMEM_VA_ATTR_32BIT != 0;
    let align = xmem_va_alignment(alloc_type, attributes);
    let reserve_chunk = reserve_only_chunk(len as u64);
    let base = if let Some((lowest, highest)) = xmem_va_range(req_va, attributes) {
        reserve_in_range_with_spare_chunk(lowest, highest, len, align, reserve_chunk)
    } else {
        crate::xmem_reserve::reserve(req_va, len)
    };
    let Some(base) = base else {
        crate::crash::log_line(&format!(
            "XMemVirtualAlloc placeholder ({len:#x} bytes, attr {attributes:#x}, low={low}) failed: {}",
            std::io::Error::last_os_error()
        ));
        return std::ptr::null_mut();
    };
    crate::xmem_reserve::mark_reserve_only(base);
    let placeholder_flags = alloc_type | crate::xmem_phys::MEM_RESERVE_PLACEHOLDER;
    match placeholders().reserve_placeholder(base as usize, len, placeholder_flags, PAGE_NOACCESS) {
        Ok(_) => base as *mut c_void,
        Err(why) => {
            // SAFETY: `base` was just reserved above.
            unsafe { xmem_virtual_free(base as *mut c_void, 0, MEM_RELEASE) };
            crate::crash::log_line(&format!("XMemVirtualAlloc placeholder at {base:#x}: {why}"));
            std::ptr::null_mut()
        }
    }
}

/// `XMemVirtualAlloc(piece, size, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER..)`: the piece must be a
/// whole placeholder; it then takes mapped physical pages like any reservation. With `MEM_COMMIT`
/// the piece is committed now, as the host's replace commits it.
fn xmem_replace_placeholder(
    address: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    let replaced = placeholders().replace_placeholder(address as usize, size, alloc_type);
    match replaced {
        Ok(_) if alloc_type & MEM_COMMIT != 0 => {
            let len = size.next_multiple_of(XMEM_PAGE_BYTES) as u64;
            let ok = with_hle(|g| materialize_reserved(g, address as u64, len)).flatten();
            if ok == Some(true) {
                if has_execute_protect(protect) {
                    unsafe { promote_host_execute_readwrite(address as u64, len as usize) };
                }
                address
            } else {
                crate::crash::log_line(&format!(
                    "XMemVirtualAlloc committing replaced placeholder {address:p} + {size:#x} failed"
                ));
                // The piece stays a placeholder, as a failed replace leaves it.
                let _ = placeholders().free_placeholder(
                    address as usize,
                    0,
                    MEM_RELEASE | crate::xmem_phys::MEM_PRESERVE_PLACEHOLDER,
                );
                std::ptr::null_mut()
            }
        }
        Ok(_) => address,
        Err(why) => {
            crate::crash::log_line(&format!(
                "XMemVirtualAlloc replacing placeholder {address:p} + {size:#x} (type {alloc_type:#x}): {why}"
            ));
            set_last_error(ERROR_INVALID_PARAMETER);
            std::ptr::null_mut()
        }
    }
}

/// The title's `VirtualFree` (kernel32 and `api-ms-win-core-memory`):
/// placeholder splits, coalescing and releases of placeholders
/// `XMemVirtualAlloc` handed out are done here; anything else goes to
/// Windows.
/// The extent `VirtualFree(address, size, free_type)` gives up: `size` bytes,
/// or for a whole-allocation `MEM_RELEASE` (size 0) every region of the
/// allocation `address` starts.
fn freed_extent(address: u64, size: usize, free_type: u32) -> u64 {
    if size != 0 || free_type & MEM_RELEASE == 0 {
        return size as u64;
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
    let mut cur = address as usize;
    loop {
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
            break;
        }
        // SAFETY: filled by VirtualQuery.
        let info = unsafe { info.assume_init() };
        if info.alloc_base != address as usize || info.region_size == 0 {
            break;
        }
        cur = info.base + info.region_size;
    }
    (cur as u64).saturating_sub(address)
}

/// Forgets the physical-page views inside a range being released or
/// decommitted: the pages a DirectStorage request names by number must
/// never land in whatever is allocated there next.
pub(crate) fn forget_views_in(address: u64, len: u64) {
    if address == 0 || len == 0 {
        return;
    }
    // Owed render-target bytes must not land here any more.
    strata_gpu::dirty_log::note_freed(address, len);
    if crate::envx::var("STRATA_KEEP_VIEWS").is_ok_and(|v| v == "1") {
        return;
    }
    strata_gpu::watch::note("views forgotten", address, len);
    let gone = with_hle(|g| {
        let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
        let page = XMEM_PAGE_BYTES as u64;
        let mut va = address & !(page - 1);
        while va < address.saturating_add(len) {
            crate::phys_home::before_unmap(&uma.address_space, va);
            va += page;
        }
        crate::xmem_phys::with_page_map_lock(|| uma.address_space.unmap_views_in(address, len))
    })
    .unwrap_or(0);
    if gone > 0 {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            crate::crash::log_line(&format!(
                "released {address:#x}+{len:#x}: forgot {gone} physical-page views"
            ));
        }
    }
}

pub(crate) unsafe extern "system" fn kernel_virtual_free(
    address: *mut c_void,
    size: usize,
    free_type: u32,
) -> i32 {
    // Readability answers cached across submissions no longer hold (a release
    // names no size: of any page).
    let _change = crate::d3d12x::MappedChange::of(address as u64, size as u64);
    let (outcome, released) = {
        let mut table = placeholders();
        let outcome = table.free_placeholder(address as usize, size, free_type);
        (outcome, table.take_released())
    };
    // The last piece of a reservation went: its address space goes back.
    for base in released {
        // SAFETY: a reservation `xmem_reserve_placeholder` made.
        unsafe { xmem_virtual_free(base as *mut c_void, 0, MEM_RELEASE) };
    }
    match outcome {
        Ok(true) => return 1,
        // Decommitting a piece backed by mapped physical pages leaves it as
        // it was (pages are unmapped by XMemMapPhysicalPages(.., null)).
        Err(_) if free_type == MEM_DECOMMIT => return 1,
        Err(why) => {
            crate::crash::log_line(&format!(
                "VirtualFree({address:p}, {size:#x}, {free_type:#x}) on a placeholder: {why}"
            ));
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        Ok(false) => {}
    }
    if !address.is_null() && xmem_range_owned(address as u64, size.max(1) as u64) {
        // Placeholder split/coalesce flags on a non-placeholder XMem range must
        // never fall through to `xmem_virtual_free` (which would MEM_RELEASE it).
        if free_type
            & (crate::xmem_phys::MEM_PRESERVE_PLACEHOLDER
                | crate::xmem_phys::MEM_COALESCE_PLACEHOLDERS)
            != 0
        {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `address` belongs to an XMem allocation or VA-only reservation.
        return unsafe { xmem_virtual_free(address, size, free_type) };
    }
    let real = crate::loader::host_export("kernel32.dll", "VirtualFree");
    if real == 0 {
        return 0;
    }
    // Windows takes this memory back: views recorded in it are gone.
    forget_views_in(
        address as u64,
        freed_extent(address as u64, size, free_type),
    );
    // SAFETY: kernel32's `VirtualFree`, with the title's arguments.
    unsafe {
        std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, usize, u32) -> i32>(
            real,
        )(address, size, free_type)
    }
}

/// Strips console-only page-size bits (`MEM_LARGE_PAGES`, `MEM_PHYSICAL`) and GPU
/// protection/cache-modifier bits before forwarding to host `VirtualAlloc*`.
/// Promotes GPU-accessible pages with no CPU protection bits to `PAGE_READWRITE` so
/// host/DirectStorage writes do not fault.
fn sanitize_host_virtual_alloc(alloc_type: u32, protect: u32) -> (u32, u32) {
    const HOST_PROTECTION: u32 = 0x1ff;
    const CONSOLE_GPU_PROTECTION: u32 = 0x0007_F800;
    const PAGE_READWRITE: u32 = 0x04;
    let host_type = alloc_type & !(MEM_LARGE_PAGES | crate::xmem_reserve::MEM_PHYSICAL);
    let cpu_prot = protect & HOST_PROTECTION;
    let host_prot = if cpu_prot == 0 && (protect & CONSOLE_GPU_PROTECTION) != 0 {
        PAGE_READWRITE
    } else if protect & !HOST_PROTECTION != 0 {
        cpu_prot
    } else {
        protect
    };
    (host_type, host_prot)
}

#[cfg(test)]
mod virtual_alloc_sanitize_tests {
    use super::*;

    #[test]
    fn strips_console_page_and_gpu_protect_bits() {
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_GUARD: u32 = 0x100;
        const PAGE_WRITECOMBINE: u32 = 0x400;
        const PAGE_GPU_COHERENT: u32 = 0x2_0000;

        let (ty, prot) = sanitize_host_virtual_alloc(
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES | crate::xmem_reserve::MEM_PHYSICAL,
            PAGE_READWRITE | PAGE_WRITECOMBINE | PAGE_GPU_COHERENT,
        );
        assert_eq!(ty, MEM_RESERVE | MEM_COMMIT);
        assert_eq!(prot, PAGE_READWRITE);

        let (_, promoted) = sanitize_host_virtual_alloc(MEM_COMMIT, PAGE_GPU_COHERENT);
        assert_eq!(promoted, PAGE_READWRITE);

        let (_, guarded) = sanitize_host_virtual_alloc(MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD);
        assert_eq!(guarded, PAGE_READWRITE | PAGE_GUARD);
    }
}

/// The title's `VirtualAlloc` (kernel32 and `api-ms-win-core-memory`):
/// placeholder reservations/replacements and commits inside XMem VA-only
/// reservations are handled here so host `VirtualAlloc` never rejects a
/// tracked placeholder with `ERROR_INVALID_ADDRESS`; anything else goes to
/// Windows.
pub(crate) unsafe extern "system" fn kernel_virtual_alloc(
    address: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    if alloc_type & crate::xmem_phys::MEM_RESERVE_PLACEHOLDER != 0 {
        return xmem_reserve_placeholder(address as u64, size, alloc_type, 0, protect);
    }
    if alloc_type & crate::xmem_phys::MEM_REPLACE_PLACEHOLDER != 0 {
        return xmem_replace_placeholder(address, size, alloc_type, protect);
    }
    let req_va = address as u64;
    if alloc_type & (MEM_RESET | MEM_RESET_UNDO) != 0
        && req_va != 0
        && xmem_range_owned(req_va, size.max(1) as u64)
    {
        return address;
    }
    if alloc_type & MEM_COMMIT != 0 && req_va != 0 && size != 0 {
        if crate::xmem_reserve::alloc_contains(req_va, size as u64) {
            if has_execute_protect(protect) {
                unsafe { promote_host_execute_readwrite(address as u64, size) };
            }
            return address;
        }
        if let Some(ok) = with_hle(|g| materialize_reserved(g, req_va, size as u64)).flatten() {
            if !ok {
                crate::crash::log_line(&format!(
                    "VirtualAlloc commit ({req_va:#x} + {size:#x}, type {alloc_type:#x}) on XMem reservation failed: {}",
                    std::io::Error::last_os_error()
                ));
            } else if has_execute_protect(protect) {
                unsafe { promote_host_execute_readwrite(address as u64, size) };
            }
            return if ok { address } else { std::ptr::null_mut() };
        }
    }
    let real = crate::loader::host_export("kernel32.dll", "VirtualAlloc");
    if real == 0 {
        return std::ptr::null_mut();
    }
    let (host_type, host_protect) = sanitize_host_virtual_alloc(alloc_type, protect);
    // SAFETY: kernel32's `VirtualAlloc`, with console-only bits stripped.
    unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(*mut c_void, usize, u32, u32) -> *mut c_void,
        >(real)(address, size, host_type, host_protect)
    }
}

/// `MEM_ADDRESS_REQUIREMENTS` for `VirtualAlloc2` extended parameters.
#[repr(C)]
struct MemAddressRequirements {
    lowest_starting_address: *mut c_void,
    highest_ending_address: *mut c_void,
    alignment: usize,
}

/// `MEM_EXTENDED_PARAMETER` for `VirtualAlloc2`.
#[repr(C)]
struct MemExtendedParameter {
    type_and_reserved: u64,
    pointer: *mut c_void,
}

/// The title's `VirtualAlloc2` (kernelbase and `api-ms-win-core-memory`):
/// routes current-process placeholder reservations/replacements and commits
/// inside XMem reservations to the placeholder/reservation tables.
pub(crate) unsafe extern "system" fn kernel_virtual_alloc2(
    process: *mut c_void,
    base_address: *mut c_void,
    size: usize,
    alloc_type: u32,
    page_protection: u32,
    extended_params: *mut c_void,
    param_count: u32,
) -> *mut c_void {
    const CURRENT_PROCESS: isize = -1;
    const MEM_EXTENDED_PARAM_ADDRESS_REQUIREMENTS: u64 = 1;
    let is_self = process.is_null() || process as isize == CURRENT_PROCESS;
    if is_self {
        if alloc_type & crate::xmem_phys::MEM_RESERVE_PLACEHOLDER != 0 {
            let mut attributes = 0u64;
            if !extended_params.is_null() && param_count > 0 {
                // SAFETY: caller passed `param_count` `MEM_EXTENDED_PARAMETER` entries.
                let params = unsafe {
                    std::slice::from_raw_parts(
                        extended_params.cast::<MemExtendedParameter>(),
                        param_count as usize,
                    )
                };
                for p in params {
                    if (p.type_and_reserved & 0xFF) == MEM_EXTENDED_PARAM_ADDRESS_REQUIREMENTS
                        && !p.pointer.is_null()
                    {
                        // SAFETY: `MemExtendedParameterAddressRequirements` points to `MemAddressRequirements`.
                        let req = unsafe { &*p.pointer.cast::<MemAddressRequirements>() };
                        let hi = req.highest_ending_address as u64;
                        if hi != 0 && hi <= XMEM_LOW_CEILING {
                            attributes |= XMEM_VA_ATTR_32BIT;
                        }
                        if req.alignment >= (2 << 20) {
                            attributes |= XMEM_VA_ATTR_ALIGN_2M;
                        }
                    }
                }
            }
            return xmem_reserve_placeholder(
                base_address as u64,
                size,
                alloc_type,
                attributes,
                page_protection,
            );
        }
        if alloc_type & crate::xmem_phys::MEM_REPLACE_PLACEHOLDER != 0 {
            return xmem_replace_placeholder(base_address, size, alloc_type, page_protection);
        }
        let req_va = base_address as u64;
        if alloc_type & (MEM_RESET | MEM_RESET_UNDO) != 0
            && req_va != 0
            && xmem_range_owned(req_va, size.max(1) as u64)
        {
            return base_address;
        }
        if alloc_type & MEM_COMMIT != 0 && req_va != 0 && size != 0 {
            if crate::xmem_reserve::alloc_contains(req_va, size as u64) {
                if has_execute_protect(page_protection) {
                    unsafe { promote_host_execute_readwrite(base_address as u64, size) };
                }
                return base_address;
            }
            if let Some(ok) = with_hle(|g| materialize_reserved(g, req_va, size as u64)).flatten() {
                if !ok {
                    crate::crash::log_line(&format!(
                        "VirtualAlloc2 commit ({req_va:#x} + {size:#x}, type {alloc_type:#x}) on XMem reservation failed: {}",
                        std::io::Error::last_os_error()
                    ));
                } else if has_execute_protect(page_protection) {
                    unsafe { promote_host_execute_readwrite(base_address as u64, size) };
                }
                return if ok {
                    base_address
                } else {
                    std::ptr::null_mut()
                };
            }
        }
    }
    let real = crate::loader::host_export("kernelbase.dll", "VirtualAlloc2");
    if real == 0 {
        return std::ptr::null_mut();
    }
    let (host_type, host_protect) = sanitize_host_virtual_alloc(alloc_type, page_protection);
    // SAFETY: kernelbase's `VirtualAlloc2`, with console-only bits stripped.
    unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                usize,
                u32,
                u32,
                *mut c_void,
                u32,
            ) -> *mut c_void,
        >(real)(
            process,
            base_address,
            size,
            host_type,
            host_protect,
            extended_params,
            param_count,
        )
    }
}

/// The title's `VirtualAllocEx`: delegates current-process calls to
/// [`kernel_virtual_alloc`] and forwards other process handles to kernel32.
pub(crate) unsafe extern "system" fn kernel_virtual_alloc_ex(
    process: *mut c_void,
    address: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    const CURRENT_PROCESS: isize = -1;
    if process.is_null() || process as isize == CURRENT_PROCESS {
        // SAFETY: current-process allocation, handled by `kernel_virtual_alloc`.
        return unsafe { kernel_virtual_alloc(address, size, alloc_type, protect) };
    }
    let real = crate::loader::host_export("kernel32.dll", "VirtualAllocEx");
    if real == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: kernel32's `VirtualAllocEx`, with the title's arguments.
    unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(*mut c_void, *mut c_void, usize, u32, u32) -> *mut c_void,
        >(real)(process, address, size, alloc_type, protect)
    }
}

/// The title's `VirtualFreeEx`: delegates current-process calls to
/// [`kernel_virtual_free`] and forwards other process handles to kernel32.
pub(crate) unsafe extern "system" fn kernel_virtual_free_ex(
    process: *mut c_void,
    address: *mut c_void,
    size: usize,
    free_type: u32,
) -> i32 {
    const CURRENT_PROCESS: isize = -1;
    if process.is_null() || process as isize == CURRENT_PROCESS {
        // SAFETY: current-process free, handled by `kernel_virtual_free`.
        return unsafe { kernel_virtual_free(address, size, free_type) };
    }
    let real = crate::loader::host_export("kernel32.dll", "VirtualFreeEx");
    if real == 0 {
        return 0;
    }
    // SAFETY: kernel32's `VirtualFreeEx`, with the title's arguments.
    unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(*mut c_void, *mut c_void, usize, u32) -> i32,
        >(real)(process, address, size, free_type)
    }
}

/// The title's `VirtualProtect` / `VirtualProtectFromApp`: delegates ranges
/// owned by XMem to [`xmem_virtual_protect`] and forwards everything else to
/// kernel32.
pub(crate) unsafe extern "system" fn kernel_virtual_protect(
    address: *mut c_void,
    size: usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> i32 {
    // Readability answers cached across submissions no longer hold.
    let _change = crate::d3d12x::MappedChange::of(address as u64, size as u64);
    if !address.is_null() && size != 0 && xmem_range_owned(address as u64, size as u64) {
        // SAFETY: range is owned by XMem, handled by `xmem_virtual_protect`.
        return unsafe { xmem_virtual_protect(address, size, new_protect, old_protect) };
    }
    const HOST_PROTECTION: u32 = 0x1ff;
    let cpu = new_protect & HOST_PROTECTION;
    if cpu == 0 && new_protect != 0 {
        // GPU-only protection change on a non-XMem range: query current CPU
        // protection into `old_protect` and succeed.
        if !old_protect.is_null() {
            #[repr(C)]
            struct MemoryBasicInformation {
                base_address: *mut c_void,
                allocation_base: *mut c_void,
                allocation_protect: u32,
                partition_id: u16,
                _pad: u16,
                region_size: usize,
                state: u32,
                protect: u32,
                ty: u32,
                _pad2: u32,
            }
            let vq = crate::loader::host_export("kernel32.dll", "VirtualQuery");
            if vq != 0 {
                let mut mbi = std::mem::MaybeUninit::<MemoryBasicInformation>::zeroed();
                // SAFETY: kernel32's `VirtualQuery`.
                let n = unsafe {
                    std::mem::transmute::<
                        usize,
                        unsafe extern "system" fn(
                            *const c_void,
                            *mut MemoryBasicInformation,
                            usize,
                        ) -> usize,
                    >(vq)(
                        address,
                        mbi.as_mut_ptr(),
                        std::mem::size_of::<MemoryBasicInformation>(),
                    )
                };
                if n != 0 {
                    // SAFETY: `VirtualQuery` initialized `mbi`; `old_protect` is non-null.
                    unsafe { old_protect.write_unaligned(mbi.assume_init().protect) };
                }
            }
        }
        return 1;
    }
    let real = crate::loader::host_export("kernel32.dll", "VirtualProtect");
    if real == 0 {
        return 0;
    }
    // SAFETY: kernel32's `VirtualProtect`, with console GPU bits masked off.
    unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(*mut c_void, usize, u32, *mut u32) -> i32,
        >(real)(address, size, cpu, old_protect)
    }
}

/// Whether `[address, address + size)` is memory `XMemVirtualAlloc` handed out:
/// a tracked allocation, a VA-only reservation, or live Tier 1 UMA memory.
fn xmem_range_owned(address: u64, size: u64) -> bool {
    if crate::xmem_reserve::range_tracked(address, size) {
        return true;
    }
    let Some(last) = address.checked_add(size.max(1) - 1) else {
        return false;
    };
    with_hle(|g| {
        let uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
        uma.host_ptr(address).is_some() && uma.host_ptr(last).is_some()
    })
    .unwrap_or(false)
}

/// Zeroes the writable committed pages of `[at, at + len)` (rounded out to
/// pages), as a decommit followed by a commit would leave them.
fn zero_decommitted(at: usize, len: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    #[repr(C)]
    struct Mbi {
        base: usize,
        alloc_base: usize,
        alloc_protect: u32,
        partition: u16,
        region: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(addr: *const c_void, info: *mut Mbi, len: usize) -> usize;
    }
    const COMMIT: u32 = 0x1000;
    const WRITABLE: u32 = 0x04 | 0x08 | 0x40 | 0x80; // RW, WC, XRW, XWC
    let start = at & !0xfff;
    let end = (at + len + 0xfff) & !0xfff;
    let mut cur = start;
    let mut zeroed = 0u64;
    while cur < end {
        let mut m = std::mem::MaybeUninit::<Mbi>::zeroed();
        // SAFETY: plain query of this process's address space.
        if unsafe {
            VirtualQuery(
                cur as *const c_void,
                m.as_mut_ptr(),
                std::mem::size_of::<Mbi>(),
            )
        } == 0
        {
            break;
        }
        // SAFETY: filled by VirtualQuery.
        let m = unsafe { m.assume_init() };
        let r_end = (m.base + m.region).min(end);
        if r_end <= cur {
            break;
        }
        if m.state == COMMIT && m.protect & WRITABLE != 0 && m.protect & 0x100 == 0 {
            // SAFETY: committed writable pages of a range the title owns
            // and has just given up.
            unsafe { std::ptr::write_bytes(cur as *mut u8, 0, r_end - cur) };
            crate::tex_watch::gpu_wrote(cur as u64, (r_end - cur) as u64);
            zeroed += (r_end - cur) as u64;
        }
        cur = r_end;
    }
    let n = CALLS.fetch_add(1, Relaxed) + 1;
    let total = BYTES.fetch_add(zeroed, Relaxed) + zeroed;
    if n <= 8 || n.is_power_of_two() {
        crate::crash::log_line(&format!(
            "XMem decommit #{n}: {at:#x}+{len:#x}, {zeroed:#x} bytes zeroed ({} MiB so far)",
            total >> 20
        ));
    }
}

pub(crate) unsafe extern "system" fn xmem_virtual_free(
    address: *mut c_void,
    size: usize,
    free_type: u32,
) -> i32 {
    if address.is_null() {
        return 0;
    }
    // Exactly one of MEM_RELEASE / MEM_DECOMMIT, as VirtualFree requires.
    let release = free_type & MEM_RELEASE != 0;
    let decommit = free_type & MEM_DECOMMIT != 0;
    if release == decommit {
        return 0;
    }
    if release {
        crate::owner_check::release("XMemVirtualFree", address as u64);
    }
    strata_gpu::watch::note(
        if release { "xm free" } else { "xm decommit" },
        address as u64,
        size as u64,
    );
    if decommit {
        // MEM_DECOMMIT keeps the virtual reservation alive (and a
        // reservation's Tier 1 chunks stay committed while their GPU import
        // exists); only memory this layer handed out can be decommitted.
        let owned = xmem_range_owned(address as u64, size.max(1) as u64);
        if owned && size != 0 {
            // The pages stay committed here, so the next commit (`kernel_virtual_alloc`, which
            // returns at once for a tracked range) must find what Windows and the console give a
            // fresh commit: zeros. Left as they were, the title's allocator handed out blocks
            // holding the last owner's data (world-load crashes on repeated 16-byte records, runs
            // G2/G10/G36).
            zero_decommitted(address as usize, size);
        }
        return i32::from(owned);
    }
    crate::d3d12x::invalidate_mapped_ranges();
    let mut outcome = crate::xmem_reserve::RemoveOutcome::Unknown;
    for _ in 0..2000 {
        outcome = crate::xmem_reserve::with_table(|t| t.try_remove(address as u64));
        if !matches!(outcome, crate::xmem_reserve::RemoveOutcome::Busy { .. }) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    if matches!(outcome, crate::xmem_reserve::RemoveOutcome::Busy { .. }) {
        return 0;
    }
    if let crate::xmem_reserve::RemoveOutcome::Removed {
        len,
        materialized: chunks,
    } = outcome
    {
        forget_views_in(address as u64, len);
        strata_gpu::watch::event("xm free released", address as u64, len);
        // Free the Tier 1 imports before their pages go away. Wait for any
        // in-flight async GPU work first so host-imported pages are not
        // unmapped while the GPU is still reading or writing them.
        if !chunks.is_empty()
            && let Some(runner) = with_hle(|g| {
                if g.runner.has_in_flight() {
                    Some(std::sync::Arc::clone(&g.runner))
                } else {
                    None
                }
            })
            .flatten()
        {
            let _ = runner.wait_in_flight();
        }
        let _ = with_hle(|g| {
            for chunk in chunks {
                g.runtime.xmem_free(&g.runner, chunk);
            }
            g.runtime
                .uma
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .close_span(&g.runner, address as u64);
        });
        crate::xmem_reserve::release_os(address as u64);
        crate::xmem_reserve::clear_protection(address as u64, len);
        return 1;
    }
    let freed =
        with_hle(|g| i32::from(g.runtime.xmem_free(&g.runner, address as u64))).unwrap_or(0);
    if freed != 0 {
        crate::xmem_reserve::untrack_alloc(address as u64);
    }
    freed
}

/// Shared entry points for the `*TitlePhysicalPages` aliases.
pub(crate) unsafe fn xmem_allocate_physical_pages_abi(
    attrs: u64,
    count: *mut usize,
    pages: *mut u64,
) -> i32 {
    unsafe { xmem_allocate_physical_pages(attrs, count, pages) }
}
pub(crate) unsafe fn xmem_free_physical_pages_abi(count: usize, pages: *const u64) -> i32 {
    unsafe { xmem_free_physical_pages(count, pages) }
}
/// One range of a GPU page-mapping copy (`CopyPageMappings*X`), in 64 KiB
/// pages, laid out one after another from the batch's destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageRemap {
    /// The pool's pages `start..start + count`.
    Pool { start: u32, count: u32 },
    /// The pool's page `page`, `count` times.
    Repeat { page: u32, count: u32 },
    /// No page (reads zero).
    Unmap { count: u32 },
    /// Left as it is.
    Keep { count: u32 },
}

impl PageRemap {
    fn count(self) -> u32 {
        match self {
            Self::Pool { count, .. }
            | Self::Repeat { count, .. }
            | Self::Unmap { count }
            | Self::Keep { count } => count,
        }
    }
}

/// What a page-mapping copy does to one destination page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageAction {
    /// Show the pool page at this address.
    Show(u64),
    Unmap,
}

/// The page-by-page plan of `batches`: (destination page, action). A range
/// past the pool's end is skipped (and reported by the `bool`).
fn plan_remap(
    batches: &[(u64, Vec<PageRemap>)],
    pool: u64,
    pool_pages: u32,
) -> (Vec<(u64, PageAction)>, bool) {
    let page = XMEM_PAGE_BYTES as u64;
    let mut plan = Vec::new();
    let mut ok = true;
    for (destination, ranges) in batches {
        let mut at = *destination;
        for &r in ranges {
            let inside = |start: u32, n: u32| start.checked_add(n).is_some_and(|e| e <= pool_pages);
            match r {
                PageRemap::Pool { start, count } if inside(start, count) => {
                    for k in 0..u64::from(count) {
                        plan.push((
                            at + k * page,
                            PageAction::Show(pool + (u64::from(start) + k) * page),
                        ));
                    }
                }
                PageRemap::Repeat { page: p, count } if inside(p, 1) => {
                    for k in 0..u64::from(count) {
                        plan.push((at + k * page, PageAction::Show(pool + u64::from(p) * page)));
                    }
                }
                PageRemap::Unmap { count } => {
                    for k in 0..u64::from(count) {
                        plan.push((at + k * page, PageAction::Unmap));
                    }
                }
                PageRemap::Keep { .. } => {}
                _ => ok = false,
            }
            at = at.saturating_add(u64::from(r.count()) * page);
        }
    }
    (plan, ok)
}

/// A GPU page-mapping copy (`CopyPageMappingsX`, `ClearPageMappingsX`,
/// `CopyPageMappingsBatchX`): maps pages of a pool (memory the title mapped
/// physical pages into) at each batch's destination.
///
/// Strata keeps physical mappings in its books only (one host page per
/// virtual page, no aliasing), so the views are recorded and each pool
/// page's contents are copied to its destination; an unmapped page reads
/// zero. Writes through one view after the copy do not reach the other.
/// Always `S_OK`, as on the console: a page that cannot be mapped is logged
/// once.
pub(crate) fn remap_pages(batches: &[(u64, Vec<PageRemap>)], pool: u64, pool_pages: u32) -> i32 {
    let page = XMEM_PAGE_BYTES;
    let started = std::time::Instant::now();
    let (plan, mut ok) = plan_remap(batches, pool, pool_pages);
    if plan.is_empty() {
        return crate::d3d12_abi::S_OK;
    }
    crate::d3d12x::invalidate_mapped_ranges();
    if std::env::var_os("STRATA_TRACE_REMAP").is_some() {
        let mut ranges = String::new();
        for (dst, rs) in batches.iter().take(8) {
            ranges.push_str(&format!(" dst={dst:#x}:{:?}", &rs[..rs.len().min(4)]));
        }
        crate::crash::log_line(&format!(
            "TRACE_REMAP pool={pool:#x}+{pool_pages}p pages={} batches={}{ranges}",
            plan.len(),
            batches.len()
        ));
    }
    // Read the sources first: a fault in title memory may wait for a
    // mapping call that holds the runtime's lock. Each distinct pool page is
    // read once: a `Repeat` range shows one page at many destinations, and
    // snapshotting it per destination cost 64 KiB per page (gigabytes for a
    // tiled heap filled with one constant page).
    let mut snapshots: std::collections::HashMap<u64, Option<std::sync::Arc<[u8]>>> =
        std::collections::HashMap::new();
    let mut regions = crate::d3d12x::RegionCache::default();
    let sources: Vec<Option<std::sync::Arc<[u8]>>> = plan
        .iter()
        .map(|&(_, action)| match action {
            // A section view's page is read where it is if it must be copied.
            PageAction::Show(src) if crate::phys_section::is_view(src) => None,
            PageAction::Show(src) => snapshots
                .entry(src)
                .or_insert_with(|| {
                    regions.readable(src, page).then(|| {
                        // SAFETY: checked readable.
                        std::sync::Arc::from(unsafe {
                            std::slice::from_raw_parts(src as *const u8, page)
                        })
                    })
                })
                .clone(),
            PageAction::Unmap => None,
        })
        .collect();
    drop(snapshots);
    // An unmapped page reads zero. A destination that was never committed
    // already reads zero once it is materialized on demand, so it is neither
    // committed (a 64 MiB chunk each, imported into the GPU) nor cleared now.
    let committed: Vec<bool> = plan
        .iter()
        .map(|&(to, action)| match action {
            PageAction::Unmap => regions.writable(to, page),
            PageAction::Show(_) => true,
        })
        .collect();
    // Destinations shown as section views (nothing to copy).
    let mut viewed = vec![false; plan.len()];
    let books = with_hle(|g| {
        let mut all = true;
        for (i, (&(to, action), &live)) in plan.iter().zip(&committed).enumerate() {
            if let PageAction::Show(src) = action {
                let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
                let space = &mut uma.address_space;
                if let Some(pfn) = space.physical_page_at(src)
                    && section_can_show(to, &[pfn])
                {
                    if space.physical_page_at(to) != Some(pfn) {
                        crate::phys_home::before_unmap(space, to);
                    }
                    if section_show(to, pfn) {
                        g.runtime.phys_pool.map_scatter(space, to, &[pfn]);
                        viewed[i] = true;
                        continue;
                    }
                }
            }
            if live && map_commit(g, to, page as u64) == Some(false) {
                all = false;
                continue;
            }
            let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
            let space = &mut uma.address_space;
            // The page shown at `to` until now keeps its bytes if this was
            // its last view (the new bytes are copied in below).
            let incoming = match action {
                PageAction::Show(src) => space.physical_page_at(src),
                PageAction::Unmap => None,
            };
            if space.physical_page_at(to) != incoming || incoming.is_none() {
                crate::phys_home::before_unmap(space, to);
            }
            match action {
                PageAction::Show(src) => match space.physical_page_at(src) {
                    Some(pfn) => {
                        g.runtime.phys_pool.map_scatter(space, to, &[pfn]);
                    }
                    None => {
                        space.unmap_physical_view(to);
                    }
                },
                PageAction::Unmap => {
                    g.runtime.phys_pool.unmap_range(space, to, 1);
                }
            }
            // A view no more: a private page, which the copy below fills.
            if live && crate::phys_section::is_view(to) {
                section_unshow(to);
            }
        }
        renew_imports(g);
        all
    });
    ok &= books != Some(false);
    // Materializing changed the regions: query them afresh.
    let mut regions = crate::d3d12x::RegionCache::default();
    for (((&(to, action), bytes), &live), &as_view) in
        plan.iter().zip(&sources).zip(&committed).zip(&viewed)
    {
        if as_view {
            continue;
        }
        if !live {
            // Never committed: reads zero when materialized.
            continue;
        }
        if !regions.writable(to, page) {
            ok = false;
            continue;
        }
        strata_gpu::watch::note(
            if matches!(action, PageAction::Unmap) {
                "remap clear"
            } else {
                "remap copy"
            },
            to,
            page as u64,
        );
        // SAFETY: checked writable; `page` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, page) };
        match (action, bytes) {
            (PageAction::Show(_), Some(b)) => dst.copy_from_slice(b),
            (PageAction::Show(src), None) if crate::phys_section::is_view(src) => {
                // SAFETY: a section view stays committed; distinct pages.
                dst.copy_from_slice(unsafe { std::slice::from_raw_parts(src as *const u8, page) })
            }
            (PageAction::Show(_), None) => ok = false,
            (PageAction::Unmap, _) => dst.fill(0),
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            crate::crash::log_line(&format!(
                "CopyPageMappings*X: some pages were not mapped (pool {pool:#x}, {pool_pages} pages)"
            ));
        });
    }
    let took = started.elapsed();
    if took.as_millis() >= 100 {
        static SLOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SLOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            crate::crash::log_line(&format!(
                "CopyPageMappings*X: slow remap: {} pages in {} ms",
                plan.len(),
                took.as_millis()
            ));
        }
    }
    crate::d3d12_abi::S_OK
}

pub(crate) unsafe fn xmem_map_physical_pages_abi(
    base: *mut c_void,
    count: usize,
    pages: *const u64,
) -> *mut c_void {
    unsafe { xmem_map_physical_pages(base, count, pages) }
}

/// The title's two pre-exposure records, `[1 / factor, factor, ..]`: the
/// tables of the composite, sky and lighting passes name both, one as this
/// frame's and the other as the frame before's, and swap them every frame
/// (run G295's captures). The scene's HDR values times the first number are
/// radiance: a record unlike the exposure, or one that jumps in a still shot,
/// says a blown-out or black picture is the scale, not the light.
const PRE_EXPOSURE: [u64; 2] = [0x3_82e5_fff0, 0x3_89f7_fc70];

/// The records as the exposure lines say them; a record that is not one
/// (the two numbers are not inverses) says `?`.
fn pre_exposure_note(records: [Option<[f32; 2]>; 2]) -> String {
    let [a, b] = records.map(|r| match r {
        Some([inverse, factor]) if (inverse * factor - 1.0).abs() < 1e-3 => format!("{inverse:.2}"),
        _ => "?".to_owned(),
    });
    format!("1/pre-exposure {a} {b}")
}

fn pre_exposure() -> String {
    // The records are title addresses, which the UMA may hold elsewhere: read
    // as the passes' descriptors are, not through the pointer.
    let uma = shared_gpu_and_uma().map(|(_, uma)| uma);
    pre_exposure_from(|at| crate::d3d12x::title_record(uma.as_deref(), at))
}

fn pre_exposure_from(read: impl FnMut(u64) -> Option<[f32; 2]>) -> String {
    pre_exposure_note(PRE_EXPOSURE.map(read))
}

/// The title's own time of day and weather, to tell a dark picture from a night scene. The places
/// are those of this executable; numbers that are no time say nothing.
#[cfg(windows)]
fn title_clock() -> Option<String> {
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    }
    const CLOCK: u64 = 0xAB5_CDC0;
    const WEATHER: u64 = 0xAB4_6190;
    // SAFETY: a query; with no name, the image the process shows as its own.
    let base = unsafe { GetModuleHandleW(std::ptr::null()) } as u64;
    if !crate::d3d12x::readable(base + CLOCK, 28) || !crate::d3d12x::readable(base + WEATHER, 12) {
        return None;
    }
    // SAFETY: readable, just asked.
    let [_, day, month, year, hour, minute, second] =
        unsafe { ((base + CLOCK) as *const [i32; 7]).read_unaligned() };
    // SAFETY: as above.
    let [from, to, part] = unsafe { ((base + WEATHER) as *const [i32; 3]).read_unaligned() };
    let part = f32::from_bits(part as u32);
    ((0..24).contains(&hour) && (0..60).contains(&minute) && (0..=31).contains(&day)).then(|| {
        format!(
            "title clock {hour:02}:{minute:02}:{second:02}, day {day} month {month} {year}; weather {from} to {to} at {part:.2}"
        )
    })
}

#[cfg(not(windows))]
fn title_clock() -> Option<String> {
    None
}

/// `BOOL XMemVirtualProtect(PVOID address, SIZE_T size, ULONG new_protect,
/// PULONG old_protect)`. Protections are tracked logically per 4 KiB page
/// (the host mapping stays read/write: GPU sync and write-watch access it
/// directly); `old_protect` reports the page's real previous protection.
unsafe extern "system" fn xmem_virtual_protect(
    address: *mut c_void,
    size: usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> i32 {
    const HOST_PROTECTION: u32 = 0x1ff;
    const CONSOLE_GPU_PROTECTION: u32 = 0x0007_F800;
    let host_bits = new_protect & HOST_PROTECTION;
    let protect_ok = crate::xmem_reserve::valid_protection(new_protect)
        || (new_protect & CONSOLE_GPU_PROTECTION != 0
            && (host_bits == 0 || crate::xmem_reserve::valid_protection(host_bits)));
    if address.is_null() || size == 0 || !protect_ok {
        return 0;
    }
    // Whole pages touched by the range, without wrapping the address space.
    let page = crate::xmem_reserve::PROTECT_PAGE;
    let start = address as u64 & !(page - 1);
    let Some(end) = (address as u64)
        .checked_add(size as u64)
        .and_then(|e| e.checked_next_multiple_of(page))
    else {
        return 0;
    };
    if !xmem_range_owned(address as u64, size as u64) {
        return 0;
    }
    let span = end.saturating_sub(start);
    if crate::xmem_reserve::range_tracked(start, span) {
        let _ = ensure_xmem_reserved_committed(start, span);
    }
    if has_execute_protect(new_protect) {
        // SAFETY: `start..end` is committed XMem-owned memory.
        unsafe { promote_host_execute_readwrite(start, span as usize) };
    }
    let _change = crate::d3d12x::MappedChange::of(start, span);
    let old = crate::xmem_reserve::protection_at(start);
    crate::xmem_reserve::set_protection(start, end, new_protect);
    if !old_protect.is_null() {
        // SAFETY: the caller's out-pointer, checked non-null.
        unsafe { old_protect.write_unaligned(old) };
    }
    1
}

unsafe extern "system" fn xmem_unmap_physical_pages(
    base_address: *mut c_void,
    num_pages: usize,
) -> i32 {
    if base_address.is_null()
        || num_pages == 0
        || !xmem_page_aligned(base_address as u64)
        || !xmem_page_run_valid(base_address as u64, num_pages)
    {
        return 0;
    }
    let _change = crate::d3d12x::MappedChange::of(
        base_address as u64,
        num_pages as u64 * XMEM_PAGE_BYTES as u64,
    );
    with_hle(|g| {
        let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
        let mut unmapped = 0;
        for i in 0..num_pages as u64 {
            uma = crate::d3d12x::turns::give_way(&g.runtime.uma, uma);
            let va = base_address as u64 + i * XMEM_PAGE_BYTES as u64;
            crate::phys_home::before_unmap(&uma.address_space, va);
            section_unshow(va);
            unmapped += g
                .runtime
                .phys_pool
                .unmap_range(&mut uma.address_space, va, 1);
        }
        drop(uma);
        renew_imports(g);
        i32::from(unmapped > 0)
    })
    .unwrap_or(0)
}

unsafe extern "system" fn xmem_get_physical_page_count() -> usize {
    with_hle(|g| g.runtime.phys_pool.active_pages()).unwrap_or(0)
}

static XMEM_ALLOC_HOOK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static XMEM_FREE_HOOK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) static XMEM_HOOK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe extern "system" fn xmem_alloc_default(size: usize, attrs: u64) -> *mut c_void {
    // Everything is cacheable host memory the GPU reads in place, so memory
    // types change nothing; a 32-bit request (attribute bit 33) is the one
    // thing that constrains the address. Alignments past the host's 64 KiB
    // allocation granularity are not honoured (open item).
    let low = if attrs & XMEM_ALLOC_ATTR_32BIT != 0 {
        XMEM_VA_ATTR_32BIT
    } else {
        0
    };
    unsafe { xmem_virtual_alloc(std::ptr::null_mut(), size.max(64), 0x3000, low, 0x04) }
}

unsafe extern "system" fn xmem_free_default(ptr: *mut c_void, _attrs: u64) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` came from `xmem_alloc_default` -> `xmem_virtual_alloc`.
    unsafe { xmem_virtual_free(ptr, 0, MEM_RELEASE) };
}

/// The title's own allocator from its `__XMemAllocationHooks__` data export (two routine pointers,
/// alloc then free). `XMemAlloc` / `XMemFree` call them; the `...Default` entries do not.
static TITLE_ALLOC_HOOK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TITLE_FREE_HOOK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Reads `__XMemAllocationHooks__` from the executable `image` and adopts it.
/// Both pointers must lie inside the image. Call once the title is mapped, before
/// it runs. Returns whether hooks were adopted.
///
/// # Safety
/// `image` must be a live mapped image.
pub unsafe fn xmem_adopt_title_hooks(image: &crate::loader::MappedImage) -> bool {
    let Some(at) = image.export("__XMemAllocationHooks__") else {
        return false;
    };
    // SAFETY: the export is two routine pointers inside the mapped image.
    let [alloc, free] = unsafe { (at as *const [usize; 2]).read_unaligned() };
    let (lo, hi) = (image.base as usize, image.base as usize + image.size);
    let inside = |f: usize| f > lo && f < hi;
    if !inside(alloc) || !inside(free) {
        return false;
    }
    TITLE_FREE_HOOK.store(free, std::sync::atomic::Ordering::Release);
    TITLE_ALLOC_HOOK.store(alloc, std::sync::atomic::Ordering::Release);
    true
}

/// The routine `XMemAlloc` calls: one set with `XMemSetAllocationHooks`, else
/// the title's exported one, else none (the default allocator).
fn xmem_alloc_routine() -> usize {
    match XMEM_ALLOC_HOOK.load(std::sync::atomic::Ordering::Acquire) {
        0 => TITLE_ALLOC_HOOK.load(std::sync::atomic::Ordering::Acquire),
        hook => hook,
    }
}

fn xmem_free_routine() -> usize {
    match XMEM_FREE_HOOK.load(std::sync::atomic::Ordering::Acquire) {
        0 => TITLE_FREE_HOOK.load(std::sync::atomic::Ordering::Acquire),
        hook => hook,
    }
}

/// Allocates `size` bytes through the title's `__XMemAllocationHooks__`
/// (or `XMemSetAllocationHooks`) if installed; returns `None` when no hook
/// is registered.
pub(crate) unsafe fn xmem_title_hook_alloc(size: usize, attrs: u64) -> Option<*mut c_void> {
    let hook = xmem_alloc_routine();
    if hook == 0 {
        return None;
    }
    let f: unsafe extern "system" fn(usize, u64) -> *mut c_void =
        unsafe { std::mem::transmute(hook) };
    Some(unsafe { f(size, attrs) })
}

/// Frees `ptr` through the title's `__XMemAllocationHooks__` (or
/// `XMemSetAllocationHooks`) if installed.
pub(crate) unsafe fn xmem_title_hook_free(ptr: *mut c_void, attrs: u64) -> bool {
    let hook = xmem_free_routine();
    if hook == 0 {
        return false;
    }
    let f: unsafe extern "system" fn(*mut c_void, u64) = unsafe { std::mem::transmute(hook) };
    unsafe { f(ptr, attrs) };
    true
}

unsafe extern "system" fn xmem_alloc(size: usize, attrs: u64) -> *mut c_void {
    let hook = xmem_alloc_routine();
    if hook != 0 {
        let f: unsafe extern "system" fn(usize, u64) -> *mut c_void =
            unsafe { std::mem::transmute(hook) };
        return unsafe { f(size, attrs) };
    }
    unsafe { xmem_alloc_default(size, attrs) }
}

unsafe extern "system" fn xmem_free(ptr: *mut c_void, attrs: u64) {
    let hook = xmem_free_routine();
    if hook != 0 {
        let f: unsafe extern "system" fn(*mut c_void, u64) = unsafe { std::mem::transmute(hook) };
        unsafe { f(ptr, attrs) };
        return;
    }
    unsafe { xmem_free_default(ptr, attrs) }
}

/// `XMEM_OPTION`: an option and its value passed to `XMemSetOption`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XMemOption {
    pub option: u32,
    pub value: u64,
}

static XMEM_WIN32_HEAP_NAMES: std::sync::Mutex<std::collections::BTreeMap<usize, String>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// `HANDLE XMemCreateWin32Heap(UINT64 flags, PVOID base)`.
pub(crate) unsafe extern "system" fn xmem_create_win32_heap(
    flags: u64,
    _base: *mut c_void,
) -> *mut c_void {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn HeapCreate(
                fl_options: u32,
                dw_initial_size: usize,
                dw_maximum_size: usize,
            ) -> *mut c_void;
        }
        // HEAP_NO_SERIALIZE (0x1) | HEAP_GENERATE_EXCEPTIONS (0x4) | HEAP_CREATE_ENABLE_EXECUTE (0x40000)
        const KNOWN: u32 = 0x0000_0001 | 0x0000_0004 | 0x0004_0000;
        unsafe { HeapCreate((flags as u32) & KNOWN, 0, 0) }
    }
    #[cfg(not(windows))]
    {
        let _ = flags;
        std::ptr::null_mut()
    }
}

/// `HANDLE XMemGetTitleHeap()`.
pub(crate) unsafe extern "system" fn xmem_get_title_heap() -> *mut c_void {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetProcessHeap() -> *mut c_void;
        }
        unsafe { GetProcessHeap() }
    }
    #[cfg(not(windows))]
    {
        std::ptr::null_mut()
    }
}

/// `BOOL XMemSetWin32HeapName(HANDLE heap, PCSTR name, SIZE_T size)`.
pub(crate) unsafe extern "system" fn xmem_set_win32_heap_name(
    heap: *mut c_void,
    name: *const u8,
    size: usize,
) -> i32 {
    if heap.is_null() || name.is_null() {
        return 0;
    }
    let bytes = unsafe { std::slice::from_raw_parts(name, size) };
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let text = String::from_utf8_lossy(&bytes[..end]).into_owned();
    XMEM_WIN32_HEAP_NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(heap as usize, text);
    1
}

/// `BOOL XMemGetWin32HeapName(HANDLE heap, PSTR buffer, SIZE_T size, SIZE_T* length)`.
pub(crate) unsafe extern "system" fn xmem_get_win32_heap_name(
    heap: *mut c_void,
    buffer: *mut u8,
    size: usize,
    length: *mut usize,
) -> i32 {
    let names = XMEM_WIN32_HEAP_NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(name) = names.get(&(heap as usize)) else {
        return 0;
    };
    let needed = name.len() + 1;
    if !length.is_null() {
        unsafe { length.write(needed) };
    }
    if buffer.is_null() || size < needed {
        return 0;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(name.as_ptr(), buffer, name.len());
        buffer.add(name.len()).write(0);
    }
    1
}

/// `void XMemSetOption(XMEM_OPTION option)`: ignored (host allocator used).
pub(crate) unsafe extern "system" fn xmem_set_option(option: XMemOption) {
    let _ = (option.option, option.value);
}

/// `UINT XMemGetWriteWatch(...)`: forwards to host `GetWriteWatch`.
pub(crate) unsafe extern "system" fn xmem_get_write_watch(
    flags: u32,
    base: *mut c_void,
    size: usize,
    addresses: *mut *mut c_void,
    count: *mut usize,
    granularity: *mut u32,
) -> u32 {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetWriteWatch(
                dw_flags: u32,
                lp_base_address: *mut c_void,
                dw_region_size: usize,
                lp_addresses: *mut *mut c_void,
                lpdw_count: *mut usize,
                lpdw_granularity: *mut u32,
            ) -> u32;
        }
        unsafe { GetWriteWatch(flags, base, size, addresses, count, granularity) }
    }
    #[cfg(not(windows))]
    {
        let _ = (flags, base, size, addresses, count, granularity);
        u32::MAX
    }
}

/// `UINT XMemResetWriteWatch(PVOID base, SIZE_T size)`: forwards to host `ResetWriteWatch`.
pub(crate) unsafe extern "system" fn xmem_reset_write_watch(base: *mut c_void, size: usize) -> u32 {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn ResetWriteWatch(lp_base_address: *mut c_void, dw_region_size: usize) -> u32;
        }
        unsafe { ResetWriteWatch(base, size) }
    }
    #[cfg(not(windows))]
    {
        let _ = (base, size);
        u32::MAX
    }
}

/// `void XMemSetAllocationHooks(alloc, free)`. It is kept: harmless for a title that never imports
/// it. A null `alloc` clears both; a null `free` alone leaves frees to the default.
unsafe extern "system" fn xmem_set_allocation_hooks(alloc: usize, free: usize) {
    if alloc == 0 {
        XMEM_ALLOC_HOOK.store(0, std::sync::atomic::Ordering::Release);
        XMEM_FREE_HOOK.store(0, std::sync::atomic::Ordering::Release);
    } else {
        XMEM_ALLOC_HOOK.store(alloc, std::sync::atomic::Ordering::Release);
        XMEM_FREE_HOOK.store(free, std::sync::atomic::Ordering::Release);
    }
}

unsafe extern "system" fn xmem_is_tools_mem_available() -> i32 {
    0 // Retail console profile (no devkit tools memory)
}

/// `BOOL XMemAllocatePhysicalPages(XALLOC_ATTRIBUTES attrs, SIZE_T* num_pages, ULONG64* page_array)`
unsafe extern "system" fn xmem_allocate_physical_pages(
    _attrs: u64,
    num_pages_ptr: *mut usize,
    page_array: *mut u64,
) -> i32 {
    if num_pages_ptr.is_null() || page_array.is_null() {
        return 0;
    }
    let count = unsafe { *num_pages_ptr };
    if count == 0 {
        return 1;
    }
    // More pages than the PFN space holds can never be satisfied; fail
    // before reserving a result vector of that size.
    if count > XMEM_MAX_PHYSICAL_PAGES {
        return 0;
    }
    with_hle(|g| {
        let pfns = g.runtime.phys_pool.alloc_pages(count);
        if pfns.len() != count {
            // PFN space exhausted: hand back the partial grant rather than
            // leaking it behind a failure the title cannot free.
            g.runtime.phys_pool.free_pages(&pfns);
            unsafe { *num_pages_ptr = 0 };
            eprintln!(
                "[hle] XMemAllocatePhysicalPages: requested {count} pages, only {} available",
                pfns.len()
            );
            return 0;
        }
        // One section for the batch: its pages are the same memory wherever
        // they are shown. Refused, they are copied between views as before.
        if crate::phys_section::enabled() && !crate::phys_section::alloc(&pfns) {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::crash::log_line("physical pages: falling back to copied views for a batch");
            }
        }
        unsafe {
            std::ptr::copy_nonoverlapping(pfns.as_ptr(), page_array, pfns.len());
            *num_pages_ptr = pfns.len();
        }
        i32::from(pfns.len() == count)
    })
    .unwrap_or(0)
}

unsafe extern "system" fn xmem_free_physical_pages(
    num_pages: usize,
    page_array: *const u64,
) -> i32 {
    if page_array.is_null() || num_pages == 0 {
        return 1;
    }
    if num_pages > XMEM_MAX_PHYSICAL_PAGES {
        return 0;
    }
    let pfns = unsafe { std::slice::from_raw_parts(page_array, num_pages) };
    crate::d3d12x::invalidate_mapped_ranges();
    for &pfn in pfns {
        if crate::owner_check::enabled() {
            crate::owner_check::page_freed_while_shown(pfn, &crate::phys_section::shown_at(pfn));
        }
        crate::phys_home::free(pfn);
        crate::phys_section::free(pfn);
    }
    with_hle(|g| {
        let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
        g.runtime
            .phys_pool
            .release_local_physical_pages(&mut uma.address_space, pfns);
        1
    })
    .unwrap_or(0)
}

/// The address one virtual view of 64 KiB physical page `pfn` is mapped at
/// (`XMemMapPhysicalPages`), for writes that name physical pages.
pub(crate) fn xmem_pfn_view(pfn: u64) -> Option<u64> {
    // A section's page: its home is every view of it.
    if let Some(home) = crate::phys_section::home(pfn) {
        return Some(home);
    }
    with_hle(|g| {
        let uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
        match uma.address_space.views_of_physical_page(pfn).first() {
            Some(&va) => Some(va),
            // Shown nowhere: the page's bytes go to its home.
            None => g
                .runtime
                .phys_pool
                .is_allocated(pfn)
                .then(|| crate::phys_home::home_of(pfn)),
        }
    })
    .flatten()
}

/// Every virtual view of 64 KiB physical page `pfn` (each is a copy of the
/// page: a write naming the page lands in all of them).
pub(crate) fn xmem_pfn_views(pfn: u64) -> Vec<u64> {
    with_hle(|g| {
        g.runtime
            .uma
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .address_space
            .views_of_physical_page(pfn)
            .to_vec()
    })
    .unwrap_or_default()
}

/// Shows page `pfn` at `va` as a view of its section (`crate::phys_section`):
/// the same memory as every other view of it. False when it cannot be (the
/// copy path runs then).
fn section_show(va: u64, pfn: u64) -> bool {
    crate::phys_section::enabled() && pfn != 0 && crate::phys_section::show(va, pfn)
}

/// The slot at `va` shows no page: a private page of its own (zero when it
/// was a view). False when `va` is not in a placeholder reservation.
fn section_unshow(va: u64) -> bool {
    crate::phys_section::enabled()
        && crate::phys_section::managed(va)
        && crate::phys_section::private(va)
}

/// The title unmapped the page at `va`: no memory is held for it.
fn section_unmap(va: u64) -> bool {
    crate::phys_section::enabled()
        && crate::phys_section::managed(va)
        && crate::phys_section::unshow(va)
}

/// Whether every page of `pfns` can be shown as a section view at `va`
/// (no slot needs committing first).
fn section_can_show(va: u64, pfns: &[u64]) -> bool {
    static COMMIT_FIRST: OnceLock<bool> = OnceLock::new();
    if *COMMIT_FIRST
        .get_or_init(|| crate::envx::var("STRATA_SECTIONS_COMMIT_FIRST").is_ok_and(|v| v == "1"))
    {
        return false;
    }
    crate::phys_section::enabled()
        && crate::phys_section::managed(va)
        && pfns
            .iter()
            .all(|&p| p == 0 || crate::phys_section::backs(p))
}

/// Coalesced renewal of GPU imports over physical-section slots that changed.
/// Called before GPU command submission instead of synchronously inside every
/// `XMemMapPhysicalPages` call, coalescing bursts of remaps in the same 16 MiB
/// chunk into a single re-import.
pub(crate) fn flush_phys_section_imports() {
    if !crate::phys_section::enabled() {
        return;
    }
    let pending = with_hle(|g| {
        let mut changed = crate::phys_section::take_changed();
        changed.extend(crate::phys_section::take_emptied());
        if changed.is_empty() {
            return None;
        }
        let uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
        let bases: std::collections::BTreeSet<u64> = changed
            .iter()
            .filter_map(|&at| uma.identity_import_at(at).map(|(b, _)| b))
            .collect();
        (!bases.is_empty()).then(|| (std::sync::Arc::clone(&g.runner), bases))
    })
    .flatten();
    let Some((runner, bases)) = pending else {
        return;
    };
    if runner.is_device_lost() {
        return;
    }
    // Wait for pending and in-flight GPU work before freeing and re-importing
    // 16 MiB chunks: avoids cross-submission UAF and overlapping host imports.
    let _ = runner.flush_batch();
    if runner.is_device_lost() {
        return;
    }
    let _ = with_hle(|g| renew_imports_now(g, bases));
}

/// Deferred to [`flush_phys_section_imports`] at command-list replay start so
/// bursts of physical-page remaps coalesce into a single 16 MiB re-import.
fn renew_imports(_g: &mut GlobalHle) {}

/// A GPU import pins the memory it found: imports over slots that changed
/// are made again.
fn renew_imports_now(g: &mut GlobalHle, bases: std::collections::BTreeSet<u64>) {
    if g.runner.is_device_lost() {
        return;
    }
    let started = std::time::Instant::now();
    let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
    for base in bases {
        let Some((_, size)) = uma.identity_import_at(base) else {
            continue;
        };
        // Nothing of the title's is left in it: the import goes, and is made
        // again when the title puts memory there. A span reads zeros there.
        if g.runner.spans()
            && !crate::phys_section::has_real_slot(base, size)
            && crate::xmem_reserve::with_table(|t| {
                t.is_reserve_only(base) && t.unmaterialize_chunk(base)
            })
        {
            let _ = g.runner.wait_in_flight();
            uma.free_allocation(&g.runner, base);
            crate::pin_demand::wait_for_memory(base, size);
            if crate::phys_section::has_real_slot(base, size) {
                crate::pin_demand::slot_filled(base);
            }
            continue;
        }
        // An import undoes title writes that race its write probe
        // (`pager::Strata::ready`): say where that can still happen.
        static RENEWED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = RENEWED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            crate::crash::log_line(&format!(
                "physical pages: {n} GPU imports renewed over live title memory so far, last {base:#x}+{size:#x}"
            ));
        }
        // SAFETY: an import of committed title memory; the slots stay
        // committed (views or private pages) until the reservation goes.
        if !unsafe { uma.reimport_identity(&g.runner, base) } {
            if g.runner.is_device_lost() {
                break;
            }
            // `reimport_identity` freed the old import before retrying; mark
            // the chunk unmaterialized so future GPU lookups can retry
            // instead of permanently pointing at the null buffer.
            crate::xmem_reserve::with_table(|t| {
                let _ = t.unmaterialize_chunk(base);
            });
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                let detail = describe_import_regions(base, 16 * 1024 * 1024);
                crate::crash::log_line(&format!(
                    "physical pages: the GPU import at {base:#x} could not be made again (marked unmaterialized for retry; {detail})"
                ));
            }
        }
    }
    let took = started.elapsed();
    if took.as_millis() >= 20 {
        static SLOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SLOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            crate::crash::log_line(&format!(
                "physical pages: GPU imports renewed after a remap in {} ms",
                took.as_millis()
            ));
        }
    }
}

/// `PVOID XMemMapPhysicalPages(PVOID base_address, SIZE_T num_pages, const ULONG64* page_array)`
/// Passing a null `page_array` unmaps `num_pages` at `base_address`.
unsafe extern "system" fn xmem_map_physical_pages(
    base_address: *mut c_void,
    num_pages: usize,
    page_array: *const u64,
) -> *mut c_void {
    // Whole 64 KiB pages only, and at least one: an unaligned base or an empty run fails with null.
    if base_address.is_null()
        || num_pages == 0
        || !xmem_page_aligned(base_address as u64)
        || !xmem_page_run_valid(base_address as u64, num_pages)
    {
        crate::crash::log_line(&format!(
            "XMemMapPhysicalPages({base_address:p}, {num_pages}) rejected invalid args"
        ));
        return std::ptr::null_mut();
    }
    // Read the caller's page numbers before any lock is taken: a fault in
    // title memory may wait for a mapping call that holds it.
    let pfns: Option<Vec<u64>> = (!page_array.is_null())
        // SAFETY: the title passes `num_pages` page numbers, or null.
        .then(|| unsafe { std::slice::from_raw_parts(page_array, num_pages) }.to_vec());
    let _change = crate::d3d12x::MappedChange::of(
        base_address as u64,
        num_pages as u64 * XMEM_PAGE_BYTES as u64,
    );
    let Some(pfns) = pfns else {
        return with_hle(|g| {
            {
                let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
                for i in 0..num_pages as u64 {
                    uma = crate::d3d12x::turns::give_way(&g.runtime.uma, uma);
                    let va = base_address as u64 + i * XMEM_PAGE_BYTES as u64;
                    crate::phys_home::before_unmap(&uma.address_space, va);
                    section_unmap(va);
                    let _ = g
                        .runtime
                        .phys_pool
                        .unmap_range(&mut uma.address_space, va, 1);
                }
            }
            renew_imports(g);
            base_address
        })
        .unwrap_or(std::ptr::null_mut());
    };
    with_hle(|g| {
        if pfns
            .iter()
            .any(|&pfn| pfn != 0 && !g.runtime.phys_pool.is_allocated(pfn))
        {
            crate::crash::log_line(&format!(
                "XMemMapPhysicalPages({base_address:p}, {num_pages}) failed: unallocated PFN"
            ));
            #[cfg(windows)]
            set_last_error(87); // ERROR_INVALID_PARAMETER
            return std::ptr::null_mut();
        }
        let len = (num_pages as u64) * (XMEM_PAGE_BYTES as u64);
        strata_gpu::watch::note("xm map", base_address as u64, len);
        let as_views = section_can_show(base_address as u64, &pfns);
        if !as_views && map_commit(g, base_address as u64, len) == Some(false) {
            crate::crash::log_line(&format!(
                "XMemMapPhysicalPages({base_address:p}, {num_pages}) failed: materialize_reserved returned false"
            ));
            return std::ptr::null_mut();
        }
        strata_gpu::watch::note("xmem map view", base_address as u64, len);
        let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
        let mut ok_pages = 0usize;
        for (i, &pfn) in pfns.iter().enumerate() {
            uma = crate::d3d12x::turns::give_way(&g.runtime.uma, uma);
            let page_va = (base_address as u64).wrapping_add((i as u64) * (XMEM_PAGE_BYTES as u64));
            let shown = uma.address_space.physical_page_at(page_va);
            if shown != Some(pfn) {
                crate::phys_home::before_unmap(&uma.address_space, page_va);
            }
            if pfn == 0 {
                section_unmap(page_va);
                let _ = g
                    .runtime
                    .phys_pool
                    .unmap_range(&mut uma.address_space, page_va, 1);
                ok_pages += 1;
            } else if section_show(page_va, pfn) {
                ok_pages += g
                    .runtime
                    .phys_pool
                    .map_scatter(&mut uma.address_space, page_va, &[pfn]);
            } else {
                if as_views && !section_unshow(page_va) {
                    continue;
                }
                ok_pages += g
                    .runtime
                    .phys_pool
                    .map_scatter(&mut uma.address_space, page_va, &[pfn]);
                if shown != Some(pfn) {
                    crate::phys_home::after_map(&uma.address_space, pfn, page_va);
                }
            }
        }
        drop(uma);
        renew_imports(g);
        if ok_pages == num_pages {
            base_address
        } else {
            crate::crash::log_line(&format!(
                "XMemMapPhysicalPages({base_address:p}, {num_pages}) failed: map_scatter mapped {ok_pages}/{num_pages}"
            ));
            std::ptr::null_mut()
        }
    })
    .unwrap_or(std::ptr::null_mut())
}

/// `BOOL XMemMapPhysicalPagesScatter(PVOID* addresses, SIZE_T num_pages, const ULONG64* page_array)`
/// Maps one 64 KiB physical page at each virtual address in `addresses`.
/// A null `page_array` or a zero entry in `page_array[i]` unmaps `addresses[i]`.
unsafe extern "system" fn xmem_map_physical_pages_scatter(
    addresses: *const *mut c_void,
    num_pages: usize,
    page_array: *const u64,
) -> i32 {
    if addresses.is_null() {
        return 0;
    }
    if num_pages == 0 {
        return 1;
    }
    if num_pages > XMEM_MAX_PHYSICAL_PAGES {
        return 0;
    }
    // The caller's arrays are read before any lock is taken (a fault in title
    // memory may wait for a mapping call that holds it) and every entry is
    // checked before any is applied, so a bad entry changes nothing. An absent
    // `page_array`, or a page number 0, unmaps that address.
    let mut wanted: Vec<(u64, u64)> = Vec::with_capacity(num_pages);
    for i in 0..num_pages {
        // SAFETY: the title passes `num_pages` addresses and, unless null,
        // `num_pages` page numbers.
        let (va, pfn) = unsafe {
            (
                *addresses.add(i) as u64,
                if page_array.is_null() {
                    0
                } else {
                    *page_array.add(i)
                },
            )
        };
        if va == 0 || !xmem_page_aligned(va) || !xmem_page_run_valid(va, 1) {
            return 0;
        }
        wanted.push((va, pfn));
    }
    let _changes: Vec<_> = {
        let page = XMEM_PAGE_BYTES as u64;
        let runs = || wanted.chunk_by(|a, b| a.0 + page == b.0);
        if runs().count() <= 32 {
            runs()
                .map(|r| crate::d3d12x::MappedChange::of(r[0].0, r.len() as u64 * page))
                .collect()
        } else {
            vec![crate::d3d12x::MappedChange::of(0, 0)]
        }
    };
    with_hle(|g| {
        if wanted
            .iter()
            .any(|&(_, pfn)| pfn != 0 && !g.runtime.phys_pool.is_allocated(pfn))
        {
            return 0;
        }
        let page_bytes = XMEM_PAGE_BYTES as u64;
        for run in wanted.chunk_by(|a, b| a.1 != 0 && b.1 != 0 && a.0 + page_bytes == b.0) {
            let (base, pfn) = run[0];
            if pfn == 0 {
                continue;
            }
            if run.iter().all(|&(va, p)| section_can_show(va, &[p])) {
                continue;
            }
            match map_commit(g, base, run.len() as u64 * page_bytes) {
                Some(false) => return 0,
                // A run can cross between reservations. Resolve those pages
                // individually while leaving the existing views intact.
                None if run.len() > 1 => {
                    if run
                        .iter()
                        .any(|&(va, _)| map_commit(g, va, page_bytes) == Some(false))
                    {
                        return 0;
                    }
                }
                _ => {}
            }
        }
        strata_gpu::watch::note("xm scatter", wanted[0].0, wanted.len() as u64);
        let mut uma = g.runtime.uma.lock().unwrap_or_else(|e| e.into_inner());
        let changed: Vec<(u64, u64)> = wanted
            .iter()
            .copied()
            .filter(|&(va, pfn)| uma.address_space.physical_page_at(va) != Some(pfn))
            .collect();
        for &(va, _) in &changed {
            uma = crate::d3d12x::turns::give_way(&g.runtime.uma, uma);
            crate::phys_home::before_unmap(&uma.address_space, va);
        }
        for &(va, pfn) in &changed {
            uma = crate::d3d12x::turns::give_way(&g.runtime.uma, uma);
            if pfn == 0 {
                section_unmap(va);
            } else if !section_show(va, pfn) && section_can_show(va, &[pfn]) {
                // Not shown as a view after all: a committed slot for the copy.
                section_unshow(va);
            }
            // Noted before anyone else is let in: they find the page's bytes
            // by its views.
            g.runtime
                .phys_pool
                .apply_guest_scatter(&mut uma.address_space, &[(va, pfn)]);
        }
        g.runtime
            .phys_pool
            .apply_guest_scatter(&mut uma.address_space, &wanted);
        for &(va, pfn) in &changed {
            if pfn != 0 && uma.address_space.physical_page_at(va) == Some(pfn) {
                crate::phys_home::after_map(&uma.address_space, pfn, va);
            }
        }
        drop(uma);
        renew_imports(g);
        1
    })
    .unwrap_or(0)
}

/// `BOOL XMemGetWorkingSetStatistics(DWORD flags, XMEM_WORKING_SET_STATISTICS* stats)`
/// Writes only the first two `u64` fields (`+0` memory limit, `+8` active bytes)
/// because GDK versions vary in struct size (0x50..0x78 bytes).
unsafe extern "system" fn xmem_get_working_set_statistics(_flags: u32, out_stats: *mut u8) -> i32 {
    if out_stats.is_null() {
        return 0;
    }
    with_hle(|g| {
        // Memory handed to the system with XMemTransferMemory is no longer the title's.
        let limit = xmem_title_memory_limit_bytes()
            .saturating_sub(XMEM_TRANSFERRED.load(std::sync::atomic::Ordering::Acquire));
        let phys_bytes =
            (g.runtime.phys_pool.active_pages() as u64).saturating_mul(XMEM_PAGE_BYTES as u64);
        let active_bytes = crate::kernelx_compat::title_memory_used_bytes(limit, phys_bytes);
        // SAFETY: the caller's statistics block, checked non-null; only the
        // first two fields are written (the structure's size varies by GDK).
        unsafe {
            (out_stats as *mut u64).write_unaligned(limit);
            (out_stats.add(8) as *mut u64).write_unaligned(active_bytes);
        }
        1
    })
    .unwrap_or(0)
}

/// Returns the number of bytes currently allocated in the physical page pool,
/// or `0` if HLE is uninitialized or the lock is currently held (deadlock-free).
pub(crate) fn active_physical_memory_bytes() -> u64 {
    GLOBAL_HLE
        .get()
        .and_then(|o| o.as_ref())
        .and_then(|m| m.try_lock().ok())
        .map(|g| (g.runtime.phys_pool.active_pages() as u64).saturating_mul(XMEM_PAGE_BYTES as u64))
        .unwrap_or(0)
}

/// Active console profile's title memory budget (13.5 GiB Series X / 8 GiB Series S).
fn xmem_title_memory_limit_bytes() -> u64 {
    crate::title_fixes::title_memory_bytes()
}
/// `XMemTransferMemory` moves whole 2 MiB pages.
const XMEM_TRANSFER_UNIT: u64 = 2 * 1024 * 1024;
/// Title memory currently handed to the system by `XMemTransferMemory`.
static XMEM_TRANSFERRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The transferred total after moving `size` bytes in `direction` (0 hands
/// title memory to the system, 1 takes it back), or `None` when refused: the
/// retail console has no tools memory (other directions), the title cannot
/// give away more than its budget nor memory it is using, and cannot take
/// back more than it gave.
fn xmem_transfer_apply(transferred: u64, active: u64, direction: u32, size: usize) -> Option<u64> {
    let size = (size as u64).checked_next_multiple_of(XMEM_TRANSFER_UNIT)?;
    let budget = xmem_title_memory_limit_bytes();
    match direction {
        0 => transferred
            .checked_add(size)
            .filter(|&t| budget.saturating_sub(t) >= active),
        1 => transferred.checked_sub(size),
        _ => None,
    }
}

/// `BOOL XMemTransferMemory(DWORD direction, SIZE_T size_bytes)` Moves title
/// memory to or from the system pool within the title budget; there is no tools
/// pool on a retail profile, so those transfers fail.
unsafe extern "system" fn xmem_transfer_memory(direction: u32, size_bytes: usize) -> i32 {
    if size_bytes == 0 {
        return i32::from(direction <= 1);
    }
    let active = with_hle(|g| {
        (g.runtime.phys_pool.active_pages() as u64).saturating_mul(XMEM_PAGE_BYTES as u64)
    })
    .unwrap_or(0);
    let ok = XMEM_TRANSFERRED
        .try_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |t| xmem_transfer_apply(t, active, direction, size_bytes),
        )
        .is_ok();
    i32::from(ok)
}

// ============================================================================
// d3d12_xs.dll
// ============================================================================

/// `D3D12XBOX_VIRTUAL_MEMORY_CONFIGURATION`: sizes of console structures
/// Strata does not have, then the range graphics addresses fall in (out).
#[repr(C)]
struct VirtualMemoryConfig {
    flags: u32,
    /// 4 MiB page-table pages.
    page_table_pages: u32,
    preserved_bytes: u32,
    lowest: u64,
    highest: u64,
}
const _: () = assert!(std::mem::size_of::<VirtualMemoryConfig>() == 0x20);

/// `D3D12ConfigureVirtualMemoryX(config)`, called before any graphics
/// allocation: GPU addresses are CPU addresses, so the range is all of user
/// space.
unsafe extern "system" fn d3d12_configure_virtual_memory_x(cfg: *mut VirtualMemoryConfig) -> i32 {
    // SAFETY: the title's configuration (null tolerated).
    let Some(cfg) = (unsafe { cfg.as_mut() }) else {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    };
    let (lowest, highest) = user_address_range();
    cfg.lowest = lowest;
    cfg.highest = highest;
    // The console takes the configuration only before the device exists, and has at most
    // 33 4 MiB page-table pages.
    if crate::d3d12_abi::console_device_made() {
        crate::crash::log_line("D3D12ConfigureVirtualMemoryX after the device was made: refused");
        return 0x8000_4005u32 as i32; // E_FAIL
    }
    if cfg.page_table_pages > MAX_PAGE_TABLE_4MB_PAGES {
        crate::crash::log_line(&format!(
            "D3D12ConfigureVirtualMemoryX: {} page-table pages, the console has {MAX_PAGE_TABLE_4MB_PAGES}",
            cfg.page_table_pages
        ));
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    0 // S_OK
}

/// The console's most 4 MiB page-table pages.
const MAX_PAGE_TABLE_4MB_PAGES: u32 = 33;

/// `D3D12CreateDevice(adapter, minimum feature level, riid, device)` of
/// `d3d12_xs`: the console device, without creation parameters. A level above
/// the console's 12_2 fails as on PC.
unsafe extern "system" fn d3d12_create_device(
    adapter: *mut c_void,
    minimum_level: u32,
    riid: *const c_void,
    out_device: *mut *mut c_void,
) -> i32 {
    const HIGHEST_FEATURE_LEVEL: u32 = 0xc200;
    const DXGI_ERROR_UNSUPPORTED: i32 = 0x887A_0004u32 as i32;
    if minimum_level > HIGHEST_FEATURE_LEVEL {
        crate::crash::log_line(&format!(
            "D3D12CreateDevice: feature level {minimum_level:#x} is above the console's"
        ));
        return DXGI_ERROR_UNSUPPORTED;
    }
    let version = crate::d3d12_abi::CHECKED_VERSION;
    // SAFETY: the title's arguments, with parameters naming only the version.
    unsafe { d3d12_xbox_create_device(adapter, (&raw const version).cast(), riid, out_device) }
}

/// What `D3D12XboxSetProcessDebugFlags` was last given.
static D3D12_DEBUG_FLAGS: AtomicU32 = AtomicU32::new(0);

/// `D3D12XboxSetProcessDebugFlags(flags)`: kept for the getter; there is no
/// debug layer to act on them.
unsafe extern "system" fn d3d12_set_process_debug_flags(flags: u32) -> i32 {
    D3D12_DEBUG_FLAGS.store(flags, Ordering::Relaxed);
    0
}

/// `D3D12XboxGetProcessDebugFlags()`.
unsafe extern "system" fn d3d12_get_process_debug_flags() -> u32 {
    D3D12_DEBUG_FLAGS.load(Ordering::Relaxed)
}

/// `D3D12GetDebugInterface(riid, out)`: there is no debug layer.
unsafe extern "system" fn d3d12_get_debug_interface(
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    0x8000_4002u32 as i32 // E_NOINTERFACE
}

/// `D3D12XboxUnloadDriverModule()`: there is no driver module to unload.
unsafe extern "system" fn d3d12_unload_driver_module() {}

/// The lowest and highest addresses of user space on x64 Windows (what
/// `GetSystemInfo` reports for a 64-bit process).
fn user_address_range() -> (u64, u64) {
    (0x1_0000, 0x7fff_fffe_ffff)
}

static PRESENT_HOOK: OnceLock<Mutex<Option<Box<dyn FnMut(u64) + Send + 'static>>>> =
    OnceLock::new();
static FRAME_CLOCK: OnceLock<Mutex<strata_gpu::present::FramePacingClock>> = OnceLock::new();

/// Register a desktop presentation callback invoked whenever a title calls `PresentX`.
pub fn set_present_hook(cb: impl FnMut(u64) + Send + 'static) {
    let lock = PRESENT_HOOK.get_or_init(|| Mutex::new(None));
    *lock.lock().unwrap() = Some(Box::new(cb));
}

fn with_frame_clock<R>(f: impl FnOnce(&mut strata_gpu::present::FramePacingClock) -> R) -> R {
    let lock = FRAME_CLOCK.get_or_init(|| {
        Mutex::new(strata_gpu::present::FramePacingClock::new(
            crate::config::runtime().console.target_fps,
        ))
    });
    f(&mut lock.lock().unwrap())
}

/// `HRESULT D3D12XboxCreateDevice(IGraphicsUnknown* adapter,
/// const D3D12XBOX_CREATE_DEVICE_PARAMETERS* params, REFIID riid, void** device)`
///
/// The device pointer goes to the fourth argument: `riid` usually points at a
/// constant in the title's read-only data, so writing there faults. The
/// device is the process's one console device (console table layouts, see
/// [`crate::d3d12_abi::CONSOLE_DEVICE_VTABLE`]); a null `device` only
/// validates the call (`S_FALSE`).
unsafe extern "system" fn d3d12_xbox_create_device(
    _adapter: *mut c_void,
    params: *const c_void,
    riid: *const c_void,
    out_device: *mut *mut c_void,
) -> i32 {
    crate::d3d12_abi::xbox_create_device(params.cast(), riid.cast(), out_device, || {
        crate::d3d12_abi::StandardDevice::new_console().cast()
    })
}

/// Whether `PresentX` shows frames in a desktop window (`strata-cli run --window`).
static WINDOW_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Shows presented frames in a window (created on the first `PresentX`,
/// on the presenting thread, sized to the first back buffer).
pub fn enable_window(on: bool) {
    WINDOW_ENABLED.store(on, Ordering::Release);
}

/// Whether `PresentX` shows frames in Strata's own window.
pub fn window_enabled() -> bool {
    WINDOW_ENABLED.load(Ordering::Acquire)
}

/// The window, its swapchain and the GPU they belong to.
struct Presenter {
    window: strata_gpu::window::Win32Window,
    display: Option<strata_gpu::display::Display>,
    sources: [PresentSource; 2],
    runner: std::sync::Arc<strata_gpu::runner::ComputeRunner>,
    frame_gen: strata_gpu::frame_interpolation::FrameGenController,
    overlay: strata_gpu::overlay::HudOverlayController,
    last_size: (u32, u32),
    last_native_present: Option<std::time::Instant>,
    last_title_update: Option<std::time::Instant>,
    /// Work submitted up to the last Present is below this
    /// ([`present_ahead`]).
    submitted: u64,
    /// Formats and plane counts frames were composed in, whose pipelines are
    /// there.
    composed_in: Vec<(ash::vk::Format, usize)>,
    /// Looks for single black frames.
    black: strata_gpu::black_watch::BlackWatch,
}

/// Whether the title goes on with its next frame while the card draws the
/// last one (`STRATA_PRESENT_AHEAD=0`: each Present waits for the card). Its
/// fences still wait for the work they follow. Waiting left the card idle
/// while the next frame was recorded, 12% of the time (run G289).
fn present_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_PRESENT_AHEAD").is_ok_and(|v| v.trim() == "0"))
}

/// Submits this thread's work and waits for that of the frames before the
/// last Present, which gave `submitted`: the card is a frame behind at most.
/// Gives the next `submitted`.
fn pace_present(runner: &strata_gpu::runner::ComputeRunner, submitted: u64) -> u64 {
    if !present_ahead()
        || runner.flush_batch_async().is_err()
        || runner.wait_submissions_before(submitted).is_err()
    {
        let _ = runner.flush_batch();
        crate::d3d12x::batch_raw_writes::clear();
    }
    runner.submission_mark()
}

#[derive(Default)]
struct PresentSource {
    composed: Option<strata_gpu::images::GpuImage>,
    upscaled: Option<strata_gpu::images::GpuImage>,
}

// SAFETY: used only by the presenting thread, behind a mutex.
unsafe impl Send for Presenter {}

impl Drop for Presenter {
    fn drop(&mut self) {
        if let Some(display) = self.display.take() {
            display.destroy(&self.runner);
        }
        for source in &mut self.sources {
            for image in [source.composed.take(), source.upscaled.take()]
                .into_iter()
                .flatten()
            {
                self.runner.destroy_image(image);
            }
        }
    }
}

#[derive(Default)]
struct NativeQueueEvents {
    count: u64,
    first: Option<std::time::Instant>,
    last_ns: Option<u64>,
}

static NATIVE_QUEUE_EVENTS: Mutex<NativeQueueEvents> = Mutex::new(NativeQueueEvents {
    count: 0,
    first: None,
    last_ns: None,
});
static NO_NATIVE_PRESENT: AtomicU64 = AtomicU64::new(0);
static PRESENT_ERRORS: AtomicU64 = AtomicU64::new(0);

fn hud_enabled() -> bool {
    static HUD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HUD.get_or_init(|| crate::envx::var("STRATA_HUD").is_ok_and(|v| v.trim() == "1"))
}

/// The compile screen over the picture while pipelines are made
/// (`STRATA_COMPILE_SCREEN=0` hides it).
fn compile_screen_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_COMPILE_SCREEN").is_ok_and(|v| v.trim() == "0"))
}

/// The frame's post passes: the HUD with `STRATA_HUD=1`, the ambient clamp
/// with `STRATA_AMBIENT_CLAMP=<floor>,<max>`.
fn post_passes(
    runner: &strata_gpu::runner::ComputeRunner,
    overlay: &strata_gpu::overlay::HudOverlayController,
) -> strata_gpu::display::PostPasses {
    static AMBIENT: std::sync::OnceLock<Option<strata_gpu::display::AmbientClamp>> =
        std::sync::OnceLock::new();
    let hud = overlay.menu.stats_visible.then(|| {
        let vram_ratio = runner
            .texture_heap_budget()
            .filter(|&(_, budget)| budget > 0)
            .map_or(0.0, |(usage, budget)| usage as f32 / budget as f32);
        strata_gpu::display::HudOverlay {
            frametimes_ms: overlay.history.recent_ms(),
            vram_ratio,
            ram_ratio: 0.0,
        }
    });
    strata_gpu::display::PostPasses {
        hud,
        ambient: *AMBIENT.get_or_init(strata_gpu::display::AmbientClamp::from_env),
        banner: compile_screen_on()
            .then(crate::phase_hold::banner)
            .flatten()
            .map(|(headline, made, of)| strata_gpu::banner::CompileBanner {
                headline: headline.into(),
                made,
                of,
            }),
    }
}
static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

/// Whether the display can show HDR (for `XDisplayTryEnableHdrMode`).
pub fn display_supports_hdr() -> bool {
    PRESENTER
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|p| p.runner.hdr_colorspaces)
}

/// Present one primary resource per plane. The retail plane is 72 bytes:
/// a token, resource count and resource vector, followed by placement options.
/// Older single-plane callers may use the compact 16-byte prefix.
unsafe fn presented_resources(count: u32, planes: *const c_void) -> Vec<*mut c_void> {
    use crate::d3d12_abi::is_present_resource;
    use crate::d3d12x::readable;

    let find = |base: *const u8, count_offset: usize, list_offset: usize| {
        if !readable(base as u64, list_offset + size_of::<*const c_void>()) {
            return None;
        }
        let count = unsafe { base.add(count_offset).cast::<u32>().read_unaligned() };
        let list = unsafe {
            base.add(list_offset)
                .cast::<*const *mut c_void>()
                .read_unaligned()
        };
        if count == 0 || !readable(list as u64, size_of::<*mut c_void>()) {
            return None;
        }
        let resource = unsafe { list.read_unaligned() };
        unsafe { is_present_resource(resource) }.then_some(resource)
    };

    let mut resources = Vec::new();
    let mut spaces = Vec::new();
    for index in 0..count.min(16) {
        let base = planes.cast::<u8>().wrapping_add(index as usize * 72);
        let resource =
            find(base, 8, 16).or_else(|| (index == 0).then(|| find(base, 4, 8)).flatten());
        if let Some(resource) = resource {
            resources.push(resource);
            // The plane's colour space, +40.
            spaces.push(if readable(base as u64 + 40, 4) {
                unsafe { base.add(40).cast::<u32>().read_unaligned() }
            } else {
                u32::MAX
            });
        } else if index == 0 {
            break;
        }
    }
    let at = scene_plane(&resources, &spaces);
    if at != 0 {
        resources.swap(0, at);
        spaces.swap(0, at);
        // The interface goes over the scene in the order the title gave.
        let rest = resources.remove(at);
        resources.insert(1, rest);
        let rest = spaces.remove(at);
        spaces.insert(1, rest);
    }
    log_planes(&resources, &spaces);
    SCENE_COLOUR_SPACE.store(
        spaces.first().copied().unwrap_or(u32::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
    resources
}

/// The DXGI colour space of the last present's scene plane (`u32::MAX`:
/// not read), which decides SDR or HDR output (`Display::mode_for_space`).
static SCENE_COLOUR_SPACE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// The plane that is the scene, laid first (opaque) with the others over it. On a Series S the
/// title presents two planes, its interface first: the plane in the HDR10 colour space (12) is the
/// base. In SDR the scene is the plane at the output size, under the interface plane, which is
/// always 3840x2160. Strata showed the interface plane as the opaque base, black where no menu was
/// drawn (run 222).
fn scene_plane(resources: &[*mut c_void], spaces: &[u32]) -> usize {
    const HDR10_COLOUR_SPACE: u32 = 12;
    if resources.len() < 2 {
        return 0;
    }
    if let Some(i) = spaces.iter().position(|&c| c == HDR10_COLOUR_SPACE) {
        return i;
    }
    let size = |r: *mut c_void| {
        // SAFETY: presented_resources checked each is a Strata resource.
        let r = unsafe { &*r.cast::<crate::d3d12_abi::Com<crate::d3d12_abi::ResourceInner>>() };
        (r.inner.desc.width as u32, r.inner.desc.height)
    };
    let output = crate::title_fixes::title_output();
    if size(resources[0]) != output
        && let Some(i) = resources.iter().position(|&r| size(r) == output)
    {
        return i;
    }
    0
}

/// Diagnostics: what the planes and the composed frame hold, read back from
/// the card (32-bit formats only): the share of pixels with any colour, with
/// any alpha, and the brightest channel. Tells a plane the title never drew
/// from one the composition lost.
// A frame-count trigger alone misses the expensive first scene frames.
fn scene_probe_dir() -> Option<&'static std::path::Path> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        crate::envx::var("STRATA_SCENE_PROBE")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|path| path.is_dir())
    })
    .as_deref()
}

fn sample_scene() -> bool {
    if scene_probe_dir().is_none() {
        return false;
    }
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed().as_secs() < 12) {
        return false;
    }
    *last = Some(std::time::Instant::now());
    true
}

fn log_plane_pixels(
    runner: &strata_gpu::runner::ComputeRunner,
    planes: &[&strata_gpu::images::GpuImage],
    frame: &strata_gpu::images::GpuImage,
    frame_index: u64,
) {
    let mut text = Vec::new();
    for (i, img) in planes
        .iter()
        .copied()
        .chain(std::iter::once(frame))
        .enumerate()
    {
        let name = if i == planes.len() {
            "frame".to_owned()
        } else {
            format!("plane {i}")
        };
        let bytes = img.width as usize * img.height as usize * 4;
        let four = matches!(
            img.format,
            ash::vk::Format::R8G8B8A8_UNORM
                | ash::vk::Format::R8G8B8A8_SRGB
                | ash::vk::Format::B8G8R8A8_UNORM
                | ash::vk::Format::B8G8R8A8_SRGB
                | ash::vk::Format::A2B10G10R10_UNORM_PACK32
        );
        if !four {
            text.push(format!(
                "{name} {}x{} {:?} not read",
                img.width, img.height, img.format
            ));
            continue;
        }
        match runner.read_image(img, bytes) {
            Ok(px) => {
                if let Some(dir) = scene_probe_dir() {
                    let step = img.width.div_ceil(480).max(1);
                    let mut rgb = format!(
                        "P6\n{} {}\n255\n",
                        img.width.div_ceil(step),
                        img.height.div_ceil(step)
                    )
                    .into_bytes();
                    for row in px
                        .chunks_exact(img.width as usize * 4)
                        .step_by(step as usize)
                    {
                        for p in row.chunks_exact(4).step_by(step as usize) {
                            match img.format {
                                ash::vk::Format::B8G8R8A8_UNORM
                                | ash::vk::Format::B8G8R8A8_SRGB => {
                                    rgb.extend_from_slice(&[p[2], p[1], p[0]])
                                }
                                ash::vk::Format::A2B10G10R10_UNORM_PACK32 => {
                                    let v = u32::from_le_bytes(p.try_into().unwrap());
                                    rgb.extend_from_slice(&[
                                        (v >> 2) as u8,
                                        (v >> 12) as u8,
                                        (v >> 22) as u8,
                                    ]);
                                }
                                _ => rgb.extend_from_slice(&p[..3]),
                            }
                        }
                    }
                    if let Err(e) =
                        std::fs::write(dir.join(format!("{frame_index:08}-{i}.ppm")), rgb)
                    {
                        crate::crash::log_line(&format!("scene probe: {e}"));
                    }
                }
                let n = (px.len() / 4).max(1);
                let (mut colour, mut alpha, mut top) = (0usize, 0usize, 0u8);
                for t in px.chunks_exact(4) {
                    colour += usize::from(t[0] | t[1] | t[2] != 0);
                    alpha += usize::from(t[3] != 0);
                    top = top.max(t[0]).max(t[1]).max(t[2]);
                }
                text.push(format!(
                    "{name} {}x{} {:?}: colour {:.1}%, alpha {:.1}%, brightest {top}",
                    img.width,
                    img.height,
                    img.format,
                    colour as f64 * 100.0 / n as f64,
                    alpha as f64 * 100.0 / n as f64
                ));
            }
            Err(e) => text.push(format!("{name}: not read ({e})")),
        }
    }
    crate::crash::log_line(&format!(
        "plane pixels at present #{frame_index}: {}",
        text.join("; ")
    ));
}

/// Logs the planes (address, size, format, colour space) when they change.
fn log_planes(resources: &[*mut c_void], spaces: &[u32]) {
    static LAST: Mutex<Vec<(u64, u64, u32, u32, u32)>> = Mutex::new(Vec::new());
    let now: Vec<_> = resources
        .iter()
        .zip(spaces)
        .map(|(&r, &c)| {
            // SAFETY: presented_resources checked each is a Strata resource.
            let r = unsafe { &*r.cast::<crate::d3d12_abi::Com<crate::d3d12_abi::ResourceInner>>() };
            (
                r.inner.mem.console_va,
                r.inner.desc.width,
                r.inner.desc.height,
                r.inner.desc.format,
                c,
            )
        })
        .collect();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    // Bases alternate between buffers: compare sizes, formats and spaces.
    let shape = |v: &[(u64, u64, u32, u32, u32)]| {
        v.iter().map(|p| (p.1, p.2, p.3, p.4)).collect::<Vec<_>>()
    };
    if shape(&last) != shape(&now) {
        let text: Vec<String> = now
            .iter()
            .map(|(va, w, h, f, c)| format!("{va:#x} {w}x{h} format {f} colour space {c}"))
            .collect();
        crate::crash::log_line(&format!(
            "present planes (scene first): {}",
            text.join("; ")
        ));
        *last = now;
    }
}

/// Resolve presented colour surfaces through the device's existing texture cache.
fn show(resources: &[*mut c_void], frame_index: u64) -> Result<bool, String> {
    use crate::d3d12_abi::{Com, DeviceInner, ResourceInner};
    use strata_gpu::display::{Display, compose_planes};

    // SAFETY: presented_resources checked each resource's Strata COM vtable.
    let r = unsafe { &*resources[0].cast::<Com<ResourceInner>>() };
    if r.base.device.is_null() {
        return Ok(false);
    }
    let dev = unsafe { &*r.base.device.cast::<Com<DeviceInner>>() };
    let Some(backend) = &dev.inner.backend else {
        return Ok(false);
    };
    let mut guard = PRESENTER.lock().unwrap();
    if guard
        .as_ref()
        .is_some_and(|p| !std::sync::Arc::ptr_eq(&p.runner, &backend.runner))
    {
        drop(guard.take());
    }
    if guard.is_none() {
        let requested = crate::upscaler::UpscalerContract::probe_default().active_provider;
        let selected =
            crate::upscaler::UpscalerContract::select_provider_with_fallback(requested, false);
        if selected != requested {
            crate::crash::log_line(&format!(
                "{requested:?} requested for presentation; native provider unavailable. Using the spatial upscaler."
            ));
        }
        let config = crate::config::runtime();
        // The window is sized for the title's output (not its first frame,
        // a 1280x720 legal screen), fitted to the desktop by the window.
        let (w, h) = config.output_override.unwrap_or_else(|| {
            let (ow, oh) = crate::title_fixes::title_output();
            if ow >= 64 && oh >= 64 {
                (ow, oh)
            } else {
                (r.inner.desc.width as u32, r.inner.desc.height)
            }
        });
        let (mon_w, mon_h) = strata_gpu::window::primary_monitor_size();
        let window = strata_gpu::window::Win32Window::create("Strata", w.max(64), h.max(64))
            .ok_or("cannot create a window")?;
        let (win_w, win_h) = window.client_size();
        crate::crash::log_line(&format!(
            "present window: backbuffer={}x{} monitor={}x{} window={}x{}",
            w, h, mon_w, mon_h, win_w, win_h
        ));
        let mut overlay = strata_gpu::overlay::HudOverlayController::default();
        overlay.menu.stats_visible = hud_enabled();
        *guard = Some(Presenter {
            window,
            display: None,
            sources: std::array::from_fn(|_| PresentSource::default()),
            runner: std::sync::Arc::clone(&backend.runner),
            frame_gen: strata_gpu::frame_interpolation::FrameGenController::from_env(),
            overlay,
            last_size: (win_w.max(64), win_h.max(64)),
            last_native_present: None,
            last_title_update: None,
            submitted: 0,
            composed_in: Vec::new(),
            black: Default::default(),
        });
    }
    let p = guard.as_mut().expect("presenter initialised");
    if !p.window.pump_messages() {
        drop(guard.take());
        drop(guard);
        crate::pipeline_cache::flush();
        crate::crash::flush_log(std::time::Duration::from_secs(2));
        std::process::exit(0);
    }
    let hotkeys_changed = p.overlay.poll_hotkeys();
    let (w, h) = p.window.client_size();
    if (w, h) != p.last_size {
        p.frame_gen.on_resize(w, h);
        p.last_native_present = None;
        p.overlay.history = Default::default();
        p.last_size = (w, h);
    }
    crate::bink::notify_3d_gameplay_started();
    p.frame_gen.set_movie_active(crate::bink::is_movie_active());
    // Presentation has no motion-vector input yet. Eligibility is not a
    // generated frame and must not inflate the displayed frame rate.
    p.frame_gen.mark_hudless_captured(false);
    if p.frame_gen.enabled {
        static FRAME_GEN_FALLBACK: std::sync::Once = std::sync::Once::new();
        FRAME_GEN_FALLBACK.call_once(|| {
            crate::crash::log_line("Frame generation requested; presenting native frames because no motion-vector input is available");
        });
    }
    if p.display.is_none() {
        let handle = strata_gpu::swapchain::SurfaceHandle::Win32 {
            hinstance: p.window.hinstance,
            hwnd: p.window.hwnd,
        };
        p.display = Some(
            Display::with_vsync(
                &p.runner,
                handle,
                w,
                h,
                !crate::config::runtime().uncapped_present,
            )
            .map_err(|e| e.to_string())?,
        );
    }
    let trace_show = crate::d3d12x::trace_draws_enabled()
        .then(|| {
            static SHOW_TRACE_COUNT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            static LAST_SHOW_END: std::sync::Mutex<Option<std::time::Instant>> =
                std::sync::Mutex::new(None);
            let n = SHOW_TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 15 {
                let now = std::time::Instant::now();
                let gap_ms = LAST_SHOW_END
                    .lock()
                    .unwrap()
                    .replace(now)
                    .map_or(0.0, |prev| now.duration_since(prev).as_secs_f64() * 1000.0);
                Some((n, now, gap_ms, &LAST_SHOW_END))
            } else {
                None
            }
        })
        .flatten();
    let display = p.display.as_mut().unwrap();
    let t_acq = std::time::Instant::now();
    let slot = display
        .acquire_source_slot(&p.runner)
        .map_err(|e| e.to_string())?;
    let acq_ms = t_acq.elapsed().as_secs_f64() * 1000.0;
    let source = &mut p.sources[slot];
    let t_flush = std::time::Instant::now();
    p.submitted = pace_present(&p.runner, p.submitted);
    let flush_ms = t_flush.elapsed().as_secs_f64() * 1000.0;
    let read = |a: u64, n: usize| -> Option<Vec<u8>> {
        // The card may still be writing it.
        let _ = backend.runner.flush_batch();
        let host = {
            let uma = backend.uma.lock().unwrap();
            uma.host_ptr_any(a)
                .map_or(a as *const u8, |p| p as *const u8)
        };
        crate::d3d12x::ensure_readable(host as u64, n)
            .then(|| unsafe { std::slice::from_raw_parts(host, n) }.to_vec())
    };
    let t_res = std::time::Instant::now();
    let mut textures = backend.textures.lock().unwrap();
    let mut descriptors = Vec::with_capacity(resources.len());
    for (plane, &resource) in resources.iter().enumerate() {
        let resource = unsafe { &*resource.cast::<Com<ResourceInner>>() };
        if resource.base.device != r.base.device {
            return Err("present planes span multiple devices".into());
        }
        let words = crate::d3d12_types::image_descriptor(
            &resource.inner.view(),
            0,
            strata_shader::descriptor::ImageKind::Tex2D,
            0,
            1,
            0,
            1,
            0x1688,
        )
        .ok_or("invalid present plane descriptor")?;
        // The diagnostics follow the scene (the base plane), not the
        // interface laid over it.
        if plane == 0 {
            crate::d3d12x::present_target::set_base(&words);
        }
        let resolved = textures
            .resolve_present_words(&p.runner, words, &read)
            .map_err(|e| e.to_string())?;
        // Read the plane's bytes in the format it was presented in, not the
        // writer's (sRGB) encoding.
        let view = textures.prepare_present_view(&p.runner, &resolved, &words);
        descriptors.push((resolved, view));
    }
    let resolve_ms = t_res.elapsed().as_secs_f64() * 1000.0;
    let planes: Vec<_> = descriptors
        .iter()
        .map(|(words, view)| {
            textures
                .present_plane_image(words, *view)
                .expect("present plane was uploaded")
        })
        .collect();
    let base = planes[0];
    let t_post = std::time::Instant::now();
    let post = post_passes(&p.runner, &p.overlay);
    // Post passes write the frame: never into a borrowed title surface. A
    // plane read in its other encoding is drawn (through the view) too: a
    // blit reads the image in the format it was made in.
    let composed = planes.len() > 1 || post.applies_to(base.format) || descriptors[0].1.is_some();
    let frame = if !composed {
        base
    } else {
        // Scale the scene and overlay planes independently into the final
        // output. A scaled scene never includes the HUD or subtitles.
        let (width, height) = (w.max(1), h.max(1));
        if source
            .composed
            .as_ref()
            .is_none_or(|i| (i.width, i.height, i.format) != (width, height, base.format))
        {
            let new = p
                .runner
                .create_image_2d(base.format, width, height, false, Default::default())
                .map_err(|e| e.to_string())?;
            if let Some(old) = source.composed.replace(new) {
                p.runner.destroy_image(old);
            }
        }
        let target = source.composed.as_ref().unwrap();
        // With the title's work, in order behind it. The first of its kind
        // is waited for: put off, it is left out until its pipeline is built.
        let kind = (base.format, planes.len());
        let compose = || compose_planes(&p.runner, &planes, target).map_err(|e| e.to_string());
        if present_ahead() && p.composed_in.contains(&kind) {
            p.runner.open_persistent_batch();
            p.runner.deferrable(compose)?;
        } else {
            compose()?;
            p.composed_in.push(kind);
        }
        target
    };
    crate::frame_capture::finish(&p.runner, &planes, frame, frame_index);
    // Every 30 s as well: the world runs at about a frame a second, so the
    // frame-count samples never came after it loaded (runs G42-G45).
    let timed = {
        static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let due = last.is_none_or(|t| t.elapsed().as_secs() >= 30);
        if due {
            *last = Some(std::time::Instant::now());
        }
        due
    };
    let sample = sample_scene() || timed;
    if sample {
        let counts = strata_gpu::batch::counts();
        let draws = crate::d3d12x::present_target::take();
        crate::crash::log_line(&format!(
            "scene #{frame_index} submissions/deferred {counts:?} draws {draws:?} {}",
            crate::d3d12x::present_target::summary()
        ));
        if let Some(dir) = scene_probe_dir() {
            crate::d3d12x::present_target::request_probe(dir, frame_index);
        }
    }
    if sample || frame_index.is_multiple_of(1200) {
        log_plane_pixels(&p.runner, &planes, frame, frame_index);
    }
    if composed && post.applies_to(frame.format) {
        strata_gpu::display::apply_post_passes(&p.runner, frame, &post)
            .map_err(|e| e.to_string())?;
    }
    // Pending screenshot requests read back the final frame at its own
    // size, before it is scaled to the window.
    crate::frame_capture::service_screenshot(&p.runner, frame);
    {
        let mut images = vec![frame];
        images.extend_from_slice(&planes);
        // The title's exposure history and the value its composite reads.
        let exposure: Vec<_> = [0x10_6118_0000_u64, 0x10_6121_0000, 0x10_6122_0000]
            .into_iter()
            .filter_map(|at| {
                textures
                    .images_by_base(at)
                    .into_iter()
                    .find(|i| {
                        (i.width, i.height, i.format)
                            == (1, 1, ash::vk::Format::R32G32B32A32_SFLOAT)
                    })
                    .map(|i| (at, i))
            })
            .collect();
        let watch = strata_gpu::graphics::draw_watch_snapshot();
        let bases: Vec<String> = descriptors
            .iter()
            .map(|(words, _)| {
                let d = strata_shader::descriptor::ImageDescriptor::decode(*words);
                format!("{:#x}", d.base_address)
            })
            .collect();
        p.black.record(
            &p.runner,
            &images,
            &exposure,
            frame_index,
            [
                watch.recorded,
                watch.left_out_building,
                watch.failed_pso,
                watch.dropped_mesh,
                watch.dropped_dispatch_gfx,
            ],
            format!(
                "{}; planes {bases:?}, plane refreshes so far {}",
                pre_exposure(),
                strata_gpu::texture::PRESENT_REFRESHES.load(std::sync::atomic::Ordering::Relaxed)
            ),
        );
    }
    // A frame smaller than the window goes through Strata's edge-adaptive
    // upscaler (`upscale.slang`) instead of the blit's bilinear stretch.
    let upscaled = upscale_to_window(&mut source.upscaled, &p.runner, frame, w, h);
    let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;
    let frame = if upscaled {
        source.upscaled.as_ref().expect("upscaled")
    } else {
        frame
    };
    let present_started = p.overlay.menu.advisor_visible.then(std::time::Instant::now);
    let t_pres = std::time::Instant::now();
    display.set_source_colour_space(
        Some(SCENE_COLOUR_SPACE.load(std::sync::atomic::Ordering::Relaxed))
            .filter(|&c| c != u32::MAX),
    );
    // What the blit reads goes to the card before it.
    p.runner.flush_batch_async().map_err(|e| e.to_string())?;
    p.black.sent(&p.runner);
    let shown = display.present(&p.runner, frame, w, h);
    let pres_ms = t_pres.elapsed().as_secs_f64() * 1000.0;
    if let Some((n, t0, gap_ms, last_end)) = trace_show {
        let now = std::time::Instant::now();
        *last_end.lock().unwrap() = Some(now);
        crate::crash::log_line(&format!(
            "TRACE_SHOW[{n}] gap_ms={gap_ms:.2} show_ms={:.2} acq_ms={acq_ms:.2} flush_ms={flush_ms:.2} resolve_ms={resolve_ms:.2} post_ms={post_ms:.2} pres_ms={pres_ms:.2}",
            now.duration_since(t0).as_secs_f64() * 1000.0
        ));
    }
    // Capture queue acceptance before any host wait for the source slot.
    let accepted_at = matches!(shown, Ok(true)).then(std::time::Instant::now);
    if let Some(now) = accepted_at {
        {
            let mut events = NATIVE_QUEUE_EVENTS.lock().unwrap();
            let first = *events.first.get_or_insert(now);
            let ns = now.saturating_duration_since(first).as_nanos();
            events.last_ns = Some(u64::try_from(ns).unwrap_or(u64::MAX));
            events.count += 1;
        }
        let elapsed = p
            .last_native_present
            .replace(now)
            .map(|last| now.duration_since(last).as_secs_f64())
            .filter(|&seconds| seconds > 0.0);
        if let Some(seconds) = elapsed {
            p.overlay.history.push((seconds * 1000.0) as f32);
        }
        let native_fps = elapsed.map_or(0.0, |seconds| 1.0 / seconds);
        p.frame_gen.record_present(native_fps, 0);
        let telemetry_visible = p.overlay.menu.stats_visible || p.overlay.menu.advisor_visible;
        if hotkeys_changed
            || (telemetry_visible
                && p.last_title_update.is_none_or(|then| {
                    now.duration_since(then) >= std::time::Duration::from_millis(250)
                }))
        {
            let mut title = String::from("Strata");
            if p.overlay.menu.stats_visible && native_fps > 0.0 {
                let low = p.overlay.history.one_percent_low_fps();
                title.push_str(&format!(
                    " | Native queue {:.0} FPS | 1% low {:.0} FPS",
                    native_fps, low
                ));
            }
            if let (Some(start), Some(seconds)) = (present_started, elapsed) {
                let present_ms = now.saturating_duration_since(start).as_secs_f64() * 1000.0;
                let interval_ms = seconds * 1000.0;
                title.push_str(&format!(
                    " | Present path {present_ms:.1} of {interval_ms:.1} ms"
                ));
            }
            strata_gpu::window::set_window_title(p.window.hwnd, &title);
            p.last_title_update = Some(now);
        }
    }
    if !composed && !upscaled {
        // A single plane is borrowed from the evictable texture cache.
        // Keep the cache locked until the blit has stopped reading it.
        display
            .wait_for_source_slot(&p.runner, slot)
            .map_err(|e| e.to_string())?;
    }
    crate::stacks::bump_frame_heartbeat();
    shown.map_err(|e| e.to_string())
}

/// `frame` scaled to `w`×`h` in `p.upscaled`, when the upscaler applies:
/// an 8-bit frame smaller than the window, and `STRATA_UPSCALE` not set to
/// `bilinear` / `off`. Sharpening comes from `STRATA_SHARPEN` (0..1, default 0.3).
fn upscale_to_window(
    upscaled: &mut Option<strata_gpu::images::GpuImage>,
    runner: &strata_gpu::runner::ComputeRunner,
    frame: &strata_gpu::images::GpuImage,
    w: u32,
    h: u32,
) -> bool {
    static MODE: std::sync::OnceLock<(bool, f32)> = std::sync::OnceLock::new();
    let (on, sharp) = *MODE.get_or_init(|| {
        let mode = crate::envx::var("STRATA_UPSCALE")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let sharp = crate::envx::var("STRATA_SHARPEN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.3)
            .clamp(0.0, 1.0);
        (
            !matches!(mode.as_str(), "bilinear" | "stretch" | "off"),
            sharp,
        )
    });
    if !on
        || !strata_gpu::display::upscale_format(frame.format)
        || (frame.width >= w && frame.height >= h)
        || w == 0
        || h == 0
    {
        return false;
    }
    if upscaled
        .as_ref()
        .is_none_or(|i| (i.width, i.height, i.format) != (w, h, frame.format))
    {
        let Ok(new) = runner.create_image_2d(frame.format, w, h, false, Default::default()) else {
            return false;
        };
        if let Some(old) = upscaled.replace(new) {
            runner.destroy_image(old);
        }
    }
    let Some(target) = upscaled.as_ref() else {
        return false;
    };
    match strata_gpu::display::upscale_image(runner, frame, target, sharp) {
        Ok(()) => true,
        Err(e) => {
            crate::crash::log_line(&format!("upscale: {e}; using the bilinear blit"));
            false
        }
    }
}

/// True frame-rate unlock controller: patches the title's internal 30 FPS
/// limiter (`1/30` s = `0x3d08_8889` f32) and maintains a synchronized
/// simulation step clock clamped to avoid spiral-of-death.
#[derive(Debug, Clone)]
pub struct FrameRateUnlock {
    pub target_fps: u32,
    pub unlocked: bool,
    pub sim_clock_secs: f64,
    pub max_step_secs: f64,
}

impl FrameRateUnlock {
    pub fn new(target_fps: u32) -> Self {
        let unlocked = target_fps == 0 || target_fps > 30;
        Self {
            target_fps,
            unlocked,
            sim_clock_secs: 0.0,
            max_step_secs: 1.0 / 15.0,
        }
    }

    pub fn from_env() -> Self {
        let target = crate::envx::var("STRATA_FPS_UNLOCK")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(30);
        Self::new(target)
    }

    /// Patches IEEE-754 `1.0f32 / 30.0f32` (`0x3d08_8889`) frame-interval
    /// limiter constants in `image` to `1.0f32 / target_fps` (or `1/240` when
    /// `target_fps == 0`). Returns the number of patched sites.
    pub fn patch_title_30fps_limiter(image: &mut [u8], target_fps: u32) -> usize {
        if target_fps > 0 && target_fps <= 30 {
            return 0;
        }
        let old_bits = (1.0f32 / 30.0f32).to_le_bytes();
        let effective_fps = if target_fps == 0 {
            240.0f32
        } else {
            target_fps as f32
        };
        let new_bits = (1.0f32 / effective_fps).to_le_bytes();
        let mut patched = 0usize;
        let mut i = 0;
        while i + 4 <= image.len() {
            if image[i..i + 4] == old_bits {
                image[i..i + 4].copy_from_slice(&new_bits);
                patched += 1;
                i += 4;
            } else {
                i += 1;
            }
        }
        patched
    }

    /// Advances the synchronized simulation step clock by `real_dt_secs`
    /// (clamped to `max_step_secs`), returning the applied simulation delta.
    pub fn advance_sim_clock(&mut self, real_dt_secs: f64) -> f64 {
        let dt = if real_dt_secs.is_finite() && real_dt_secs > 0.0 {
            real_dt_secs.min(self.max_step_secs)
        } else {
            0.0
        };
        self.sim_clock_secs += dt;
        dt
    }
}

/// Frames with next to no draws, told as they start and end: whether a black
/// picture is one the title drew nothing for or one whose draws went wrong.
#[derive(Default)]
struct EmptyFrames {
    drawn: u64,
    since: Option<u64>,
    said: u32,
}

impl EmptyFrames {
    /// A frame's draws at most, to count as empty.
    const FEW: u64 = 8;

    /// Frame `frame` is shown, `recorded` draws after the first.
    fn shown(&mut self, frame: u64, recorded: u64) -> Option<String> {
        let draws = recorded.saturating_sub(std::mem::replace(&mut self.drawn, recorded));
        let line = match (draws <= Self::FEW, self.since) {
            (true, None) => {
                self.since = Some(frame);
                format!("empty frames from #{frame} on: {draws} draws")
            }
            (false, Some(first)) => {
                self.since = None;
                format!(
                    "empty frames #{first} to #{} are over: {draws} draws in #{frame}",
                    frame - 1
                )
            }
            _ => return None,
        };
        self.said += 1;
        (self.said <= 200).then_some(line)
    }
}

fn note_empty_frames(frame: u64, recorded: u64) {
    static STATE: Mutex<Option<EmptyFrames>> = Mutex::new(None);
    let line = STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(EmptyFrames::default)
        .shown(frame, recorded);
    if let Some(line) = line {
        crate::crash::log_line(&line);
    }
}

pub(crate) unsafe fn present_frame(plane_count: u32, planes: *const c_void) -> i32 {
    static LAST_PRESENT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static FPS_CAP_INTERVAL: std::sync::OnceLock<Option<std::time::Duration>> =
        std::sync::OnceLock::new();
    let config = crate::config::runtime();
    let fps_unlock = FrameRateUnlock::from_env();
    let interval = if fps_unlock.unlocked && fps_unlock.target_fps == 0 {
        None
    } else if fps_unlock.unlocked {
        Some(std::time::Duration::from_secs_f64(
            1.0 / f64::from(fps_unlock.target_fps),
        ))
    } else {
        config
            .frame_interval_ms
            .and_then(|ms| std::time::Duration::try_from_secs_f64(ms / 1000.0).ok())
            .or_else(|| {
                *FPS_CAP_INTERVAL.get_or_init(|| {
                    let fps = crate::envx::var("STRATA_FPS_CAP")
                        .ok()?
                        .trim()
                        .parse::<u32>()
                        .ok()?;
                    (fps > 0).then(|| std::time::Duration::from_secs_f64(1.0 / f64::from(fps)))
                })
            })
    };
    if !config.uncapped_present
        && let Some(interval) = interval
    {
        let mut last = LAST_PRESENT.lock().unwrap();
        if let Some(previous) = *last {
            let delay = interval.saturating_sub(previous.elapsed());
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        }
        *last = Some(std::time::Instant::now());
    }
    crate::stacks::note_present_thread();
    let frame_idx = with_frame_clock(|c| {
        c.presented_frames += 1;
        c.current_tick += 1;
        c.presented_frames
    });
    if WINDOW_ENABLED.load(Ordering::Acquire) {
        let mut resources = unsafe { presented_resources(plane_count, planes) };
        if !crate::title_hooks::global().ui_plane.ui_plane_enabled && resources.len() > 1 {
            resources.truncate(1);
        }
        let shown = if resources.is_empty() {
            Ok(false)
        } else {
            show(&resources, frame_idx)
        };
        match shown {
            Ok(true) => {}
            Ok(false) => {
                NO_NATIVE_PRESENT.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                PRESENT_ERRORS.fetch_add(1, Ordering::Relaxed);
                strata_gpu::perf::present_errors(1);
                crate::crash::log_line(&format!("present: {e}"));
            }
        }
    }
    note_empty_frames(
        frame_idx,
        strata_gpu::graphics::draw_watch_snapshot().recorded,
    );
    crate::pipeline_cache::end_frame();
    if let Some(lock) = PRESENT_HOOK.get()
        && let Ok(mut guard) = lock.lock()
        && let Some(ref mut cb) = *guard
    {
        cb(frame_idx);
    }
    // The pipeline cache is saved by its own writer thread, not here
    // (`pipeline_cache::start_writer`).
    if frame_idx == 1 {
        crate::pipeline_cache::start_writer();
    }
    crate::pager::follow_memory(|| strata_gpu::compilemem::heap_figures(None));
    // Every 600 frames, and every minute of a slow run.
    static STREAMED: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let minute = {
        let mut last = STREAMED.lock().unwrap_or_else(|e| e.into_inner());
        let due = last.is_none_or(|t| t.elapsed().as_secs() >= 60);
        if due {
            *last = Some(std::time::Instant::now());
        }
        due
    };
    if (minute || frame_idx.is_multiple_of(600))
        && let Some(line) = crate::pager::report()
    {
        crate::crash::log_line(&line);
    }
    {
        // The frame rate every 15 s: "present #" lines come every 600
        // frames, which hides a game that slowed to a few frames a second.
        static RATE: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
        let mut rate = RATE.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        match *rate {
            None => *rate = Some((now, frame_idx)),
            Some((since, first)) if now.duration_since(since).as_secs() >= 15 => {
                let secs = now.duration_since(since).as_secs_f64();
                crate::crash::log_line(&format!(
                    "frames: {} in {secs:.0} s ({:.1}/s), now #{frame_idx}; {}; {}; {}",
                    frame_idx - first,
                    (frame_idx - first) as f64 / secs,
                    crate::d3d12x::list_timing::take(),
                    strata_gpu::texture::bind_stats::take(),
                    crate::d3d12_abi::standing::take_summary()
                ));
                if let Some(line) = strata_gpu::gpu_times::report() {
                    crate::crash::log_line(&line);
                }
                if let Some(line) = strata_gpu::record_thread::report() {
                    crate::crash::log_line(&line);
                }
                if let Some(line) = title_clock() {
                    crate::crash::log_line(&line);
                }
                *rate = Some((now, frame_idx));
            }
            Some(_) => {}
        }
    }
    if frame_idx.is_power_of_two() || frame_idx.is_multiple_of(600) {
        let (run, failed, no_pso, other) = crate::d3d12x::present_target::take();
        crate::crash::log_line(&format!(
            "present #{frame_idx}: {plane_count} plane(s), {} not shown, {} errors; draws to it since last: {run} run, {failed} failed, {no_pso} no pipeline; {other} elsewhere; {}",
            NO_NATIVE_PRESENT.load(Ordering::Relaxed),
            PRESENT_ERRORS.load(Ordering::Relaxed),
            crate::d3d12x::present_target::summary(),
        ));
    }
    0
}

pub fn frame_counts() -> (u64, u64) {
    let calls = with_frame_clock(|clock| clock.presented_frames);
    (calls, NATIVE_QUEUE_EVENTS.lock().unwrap().count)
}

#[derive(Debug, Clone, Copy)]
pub struct PresentEventCounts {
    pub native_queued: u64,
    pub generated_queued: u64,
    pub windowed_skips: u64,
    pub errors: u64,
    /// Host timestamp of the last native queue acceptance, measured from
    /// the first accepted native frame, when one has occurred.
    pub last_native_queued_ns: Option<u64>,
}

/// Counts outcomes observed at the swapchain queue boundary. A compositor
/// may display, delay or replace a frame after accepting its submission.
pub fn present_event_counts() -> PresentEventCounts {
    let native = NATIVE_QUEUE_EVENTS.lock().unwrap();
    PresentEventCounts {
        native_queued: native.count,
        generated_queued: 0,
        windowed_skips: NO_NATIVE_PRESENT.load(Ordering::Relaxed),
        errors: PRESENT_ERRORS.load(Ordering::Relaxed),
        last_native_queued_ns: native.last_ns,
    }
}

static BOTTOM_OF_PIPE_CPU_WRITES: crate::d3d12_abi::BottomOfPipeCpuWrites =
    crate::d3d12_abi::BottomOfPipeCpuWrites::new();

/// Console `ID3D12CommandQueue::ExecuteCommandListsX(count, lists, value, flags)`:
/// executes the submitted lists and flushes any queued CPU-side bottom-of-pipe writes.
unsafe extern "system" fn d3d12_execute_command_lists_x(
    _queue: *mut c_void,
    _count: u32,
    _lists: *const *mut c_void,
    _value: u64,
    _flags: u32,
) -> i32 {
    unsafe {
        let _ = BOTTOM_OF_PIPE_CPU_WRITES.flush();
    }
    0
}

/// Console `Write64BitValueBottomOfPipeX(gpu_va, value, flags)`: queues 64-bit writes
/// targeting non-UMA CPU memory so they become visible after queue completion.
unsafe extern "system" fn d3d12_write_64bit_value_bottom_of_pipe_x(
    _list_or_queue: *mut c_void,
    dst_va: u64,
    value: u64,
    _flags: u32,
) {
    BOTTOM_OF_PIPE_CPU_WRITES.enqueue(dst_va as usize, value);
}

unsafe extern "system" fn d3d12_present_x(
    plane_count: u32,
    planes: *const c_void,
    _params: *const c_void,
    _reserved: *const c_void,
) -> i32 {
    unsafe { present_frame(plane_count, planes) }
}

unsafe extern "system" fn d3d12_register_frame_event_x(
    event_type: u32,
    _period_us: u64,
    _offset_us: i64,
    _event_handle: *mut c_void,
    out_token: *mut u64,
) -> i32 {
    let tick = with_frame_clock(|c| {
        let kind = match event_type {
            0 => strata_gpu::present::FrameEventKind::Origin,
            1 => strata_gpu::present::FrameEventKind::Present,
            _ => strata_gpu::present::FrameEventKind::CustomType2,
        };
        let due = c.current_tick + 1;
        c.schedule(kind, due);
        due
    });
    if !out_token.is_null() {
        unsafe { *out_token = tick };
    }
    0 // S_OK
}

unsafe extern "system" fn d3d12_wait_frame_event_x(
    _event_type: u32,
    _timeout_ms: u32,
    _reserved: *const c_void,
    out_token: *mut u64,
) -> i32 {
    let tick = with_frame_clock(|c| {
        c.current_tick += 1;
        c.current_tick
    });
    if !out_token.is_null() {
        unsafe { *out_token = tick };
    }
    0 // S_OK
}

/// `D3D12SerializeVersionedRootSignature(desc, blob, error)`: a
/// `D3D12_VERSIONED_ROOT_SIGNATURE_DESC` (version dword, then the 1.0 or
/// 1.1 desc at offset 8) serialized as D3D12 does (a DXBC container with an
/// `RTS0` part), which `CreateRootSignature` parses back.
unsafe extern "system" fn d3d12_serialize_versioned_root_signature(
    desc: *const c_void,
    out_blob: *mut *mut c_void,
    out_err: *mut *mut c_void,
) -> i32 {
    if !out_err.is_null() {
        unsafe { *out_err = std::ptr::null_mut() };
    }
    if out_blob.is_null() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    let payload = if desc.is_null() {
        // No description: an empty root signature.
        let empty = [0u64; 5];
        unsafe { crate::d3d12_types::serialize_root_signature(empty.as_ptr() as *const u8, 1) }
    } else {
        let version = unsafe { *(desc as *const u32) };
        unsafe { crate::d3d12_types::serialize_root_signature((desc as *const u8).add(8), version) }
    };
    unsafe {
        *out_blob = ComBlob::new_boxed(payload) as *mut c_void;
    }
    0 // S_OK
}

/// `D3D12SerializeRootSignature(desc, version, blob, error)`.
unsafe extern "system" fn d3d12_serialize_root_signature(
    desc: *const c_void,
    version: u32,
    out_blob: *mut *mut c_void,
    out_err: *mut *mut c_void,
) -> i32 {
    if !out_err.is_null() {
        unsafe { *out_err = std::ptr::null_mut() };
    }
    if out_blob.is_null() || desc.is_null() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    let payload =
        unsafe { crate::d3d12_types::serialize_root_signature(desc as *const u8, version.max(1)) };
    unsafe {
        *out_blob = ComBlob::new_boxed(payload) as *mut c_void;
    }
    0 // S_OK
}

// ============================================================================
// Offline / Audio / Fallback Logging Stubs
// ============================================================================

/// Offline-by-design network refusal (`E_ACCESSDENIED`) for `libHttpClient.GDK.dll`.
unsafe extern "system" fn offline_net_denied() -> i32 {
    0x8007_0005u32 as i32
}

unsafe extern "system" fn dstorage_get_factory(
    _riid: *const c_void,
    out_factory: *mut *mut c_void,
) -> i32 {
    if !out_factory.is_null() {
        let vfs = crate::vfs::global().read().unwrap().clone();
        unsafe { *out_factory = crate::dstorage::DStorageFactory::new_boxed(vfs) };
    }
    0 // S_OK
}

/// Audio subsystem (`xapu.dll` / `AcpHal.dll`) offline/silent fallback with call tracking.
unsafe extern "system" fn audio_stub_silent() -> i32 {
    AUDIO_STUB_CALLS.fetch_add(1, Ordering::Relaxed);
    0 // S_OK
}

/// `CreateAudioReverb(IUnknown**)` — real built-in `IXAPO` + `IXAPOParameters` reverb.
unsafe extern "system" fn xaudio2_create_reverb(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    unsafe { *out = crate::xapo::create_builtin_xapo(crate::xapo::BuiltinKind::Reverb) };
    0
}

/// `CreateAudioVolumeMeter(IUnknown**)` — real built-in `IXAPO` + `IXAPOParameters` volume meter.
unsafe extern "system" fn xaudio2_create_volume_meter(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    unsafe { *out = crate::xapo::create_builtin_xapo(crate::xapo::BuiltinKind::VolumeMeter) };
    0
}

/// `CreateFX(REFCLSID, IUnknown**, const void* pInitData, UINT32 InitDataByteSize)`.
unsafe extern "system" fn xaudio2_create_fx(clsid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    unsafe { *out = crate::xapo::create_builtin_fx(clsid.cast()) };
    0
}

/// `X3DAudioInitialize(UINT32 SpeakerChannelMask, FLOAT32 SpeedOfSound, X3DAUDIO_HANDLE Instance)`.
unsafe extern "system" fn x3daudio_initialize(
    speaker_channel_mask: u32,
    speed_of_sound: f32,
    instance: *mut u8,
) -> i32 {
    if instance.is_null() || !speed_of_sound.is_finite() || speed_of_sound <= 0.0 {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    let handle = unsafe { std::slice::from_raw_parts_mut(instance, 20) };
    handle.fill(0);
    handle[0..4].copy_from_slice(&speaker_channel_mask.to_le_bytes());
    handle[4..8].copy_from_slice(&speed_of_sound.to_le_bytes());
    0
}

/// `X3DAudioCalculate(Instance, pListener, pEmitter, Flags, pDSPSettings)`.
/// Computes 3D distance, inverse-distance attenuation, and stereo/multi-channel
/// matrix coefficients when `pDSPSettings` is provided.
unsafe extern "system" fn x3daudio_calculate(
    _instance: *const u8,
    listener: *const f32,
    emitter: *const f32,
    _flags: u32,
    dsp_settings: *mut c_void,
) {
    if dsp_settings.is_null() {
        return;
    }
    // X3DAUDIO_DSP_SETTINGS (x64):
    //   +0x00: pMatrixCoefficients (*mut f32)
    //   +0x08: pDelayTimes (*mut f32)
    //   +0x10: SrcChannelCount (u32)
    //   +0x14: DstChannelCount (u32)
    //   +0x28: EmitterToListenerDistance (f32)
    //   +0x34: DopplerFactor (f32)
    let base = dsp_settings as *mut u8;
    let matrix_ptr = unsafe { *(base as *const *mut f32) };
    let src_ch = unsafe { *(base.add(0x10) as *const u32) } as usize;
    let dst_ch = unsafe { *(base.add(0x14) as *const u32) } as usize;

    let mut dist = 1.0f32;
    if !listener.is_null() && !emitter.is_null() {
        // Position is at offset 24 bytes (6 f32s) in both X3DAUDIO_LISTENER
        // (OrientFront[3], OrientTop[3], Position[3]) and X3DAUDIO_EMITTER
        // (pCone ptr=8B + OrientFront[3]=12B + OrientTop[3]=12B -> offset 32B).
        let lpos = unsafe { std::slice::from_raw_parts(listener.add(6), 3) };
        let epos = unsafe { std::slice::from_raw_parts(emitter.add(8), 3) };
        let dx = epos[0] - lpos[0];
        let dy = epos[1] - lpos[1];
        let dz = epos[2] - lpos[2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if d.is_finite() {
            dist = d;
        }
    }
    unsafe {
        *(base.add(0x28) as *mut f32) = dist;
        *(base.add(0x34) as *mut f32) = 1.0;
    }
    if !matrix_ptr.is_null() && src_ch > 0 && dst_ch > 0 && src_ch <= 64 && dst_ch <= 64 {
        let gain = 1.0 / (1.0 + dist * 0.1);
        let count = src_ch * dst_ch;
        let matrix = unsafe { std::slice::from_raw_parts_mut(matrix_ptr, count) };
        for v in matrix.iter_mut() {
            *v = gain;
        }
    }
}

// ============================================================================
// IXAudio2 / IXAudio2Voice COM Objects (exact xaudio2.h vtable slot order)
// ============================================================================

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct ComSlot(pub *const ());
unsafe impl Sync for ComSlot {}

/// An `IXAudio2Voice` (voices are not COM objects: no `IUnknown`).
#[repr(C)]
pub struct ComXAudio2Voice {
    pub vtable: *const ComSlot,
    pub voice_id: u32,
    /// 0 source, 1 submix, 2 mastering.
    pub kind: u32,
    pub input_channels: u32,
    pub input_rate: u32,
}

fn xa2v<'a>(this: *mut c_void) -> &'a ComXAudio2Voice {
    // SAFETY: called from a voice's own vtable.
    unsafe { &*(this as *const ComXAudio2Voice) }
}

unsafe extern "system" fn xa2_voice_stub_void(_this: *mut c_void) {}
unsafe extern "system" fn xa2_voice_stub_ok(_this: *mut c_void) -> i32 {
    0
}

unsafe extern "system" fn xa2_voice_get_details(this: *mut c_void, out: *mut [u32; 4]) {
    let v = xa2v(this);
    if !out.is_null() {
        unsafe { *out = [0, 0, v.input_channels, v.input_rate] };
    }
}

const XAUDIO2_E_INVALID_CALL: i32 = 0x8896_0001u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
/// `XAUDIO2_MAX_VOLUME_LEVEL`.
const XAUDIO2_MAX_VOLUME_LEVEL: f32 = 16_777_216.0;
/// Most sends one `XAUDIO2_VOICE_SENDS` may list here (bounds the guest read).
const XAUDIO2_MAX_SENDS: u64 = 256;

fn valid_volume(v: f32) -> bool {
    v.is_finite() && v.abs() <= XAUDIO2_MAX_VOLUME_LEVEL
}

/// Reads `XAUDIO2_VOICE_SENDS {SendCount, pSends}` (each send `{Flags,
/// pOutputVoice}`) into destination voice ids. `Ok(None)`: a null list, the
/// default route to the mastering voice. `Ok(Some(empty))`: zero sends, no
/// output. Null destinations are invalid.
unsafe fn read_voice_sends(sends: *const [u64; 2]) -> Result<Option<Vec<u32>>, i32> {
    if sends.is_null() {
        return Ok(None);
    }
    let [count, list] = unsafe { sends.read_unaligned() };
    let count = count & 0xffff_ffff;
    if count == 0 {
        return Ok(Some(Vec::new()));
    }
    if list == 0 || count > XAUDIO2_MAX_SENDS {
        return Err(E_INVALIDARG);
    }
    (0..count as usize)
        .map(|i| {
            let send = unsafe { (list as *const [u64; 2]).add(i).read_unaligned() };
            if send[1] == 0 {
                Err(E_INVALIDARG)
            } else {
                Ok(xa2v(send[1] as *mut c_void).voice_id)
            }
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// `SetOutputVoices(const XAUDIO2_VOICE_SENDS*)`: routes the voice to every
/// listed destination (submix chains are mixed deepest first). Send flags
/// (`XAUDIO2_SEND_USEFILTER`) are not applied: per-send filters are
/// unsupported, see `SetOutputFilterParameters`.
unsafe extern "system" fn xa2_voice_set_output_voices(
    this: *mut c_void,
    sends: *const [u64; 2],
) -> i32 {
    let v = xa2v(this);
    if v.kind == 2 {
        return XAUDIO2_E_INVALID_CALL; // The mastering voice has no outputs.
    }
    let targets = match unsafe { read_voice_sends(sends) } {
        Ok(targets) => targets,
        Err(hr) => return hr,
    };
    if targets.as_ref().is_some_and(|t| t.contains(&v.voice_id)) {
        return E_INVALIDARG; // A voice cannot send to itself.
    }
    let id = v.voice_id;
    with_audio(|a| a.xaudio2.set_output_voices(id, targets));
    0
}

unsafe extern "system" fn xa2_voice_set_volume(this: *mut c_void, volume: f32, op: u32) -> i32 {
    if !valid_volume(volume) {
        return E_INVALIDARG;
    }
    let voice_id = xa2v(this).voice_id;
    with_audio(|a| {
        a.xaudio2.apply_or_queue_op(
            op,
            crate::audio::PendingVoiceOp::SetVolume { voice_id, volume },
        )
    });
    0
}

unsafe extern "system" fn xa2_voice_get_volume(this: *mut c_void, out: *mut f32) {
    let id = xa2v(this).voice_id;
    let v = with_audio(|a| {
        a.xaudio2
            .sources
            .get(&id)
            .map(|v| v.volume)
            .or_else(|| a.xaudio2.submixes.get(&id).map(|s| s.volume))
            .unwrap_or(1.0)
    });
    if !out.is_null() {
        unsafe { *out = v };
    }
}

/// `SetChannelVolumes(Channels, pVolumes, OperationSet)`: one gain per input
/// channel; `Channels` must match the voice. The mixer carries up to 8
/// source channels; submix and mastering voices mix on a stereo bus, where
/// channels 0 and 1 scale left and right.
unsafe extern "system" fn xa2_voice_set_channel_volumes(
    this: *mut c_void,
    n: u32,
    volumes: *const f32,
    op: u32,
) -> i32 {
    let v = xa2v(this);
    if volumes.is_null() || n == 0 || n != v.input_channels {
        return E_INVALIDARG;
    }
    let volumes = unsafe { std::slice::from_raw_parts(volumes, n as usize) }.to_vec();
    if !volumes.iter().all(|&g| valid_volume(g)) {
        return E_INVALIDARG;
    }
    let voice_id = v.voice_id;
    with_audio(|a| {
        a.xaudio2.apply_or_queue_op(
            op,
            crate::audio::PendingVoiceOp::SetChannelVolumes { voice_id, volumes },
        )
    });
    0
}

unsafe extern "system" fn xa2_voice_get_channel_volumes(this: *mut c_void, n: u32, out: *mut f32) {
    if out.is_null() {
        return;
    }
    let id = xa2v(this).voice_id;
    let gains = with_audio(|a| {
        a.xaudio2
            .sources
            .get(&id)
            .map(|v| v.channel_volumes)
            .or_else(|| a.xaudio2.submixes.get(&id).map(|s| s.channel_volumes))
            .unwrap_or([1.0; 8])
    });
    for i in 0..n as usize {
        // Channels past the mixer's eight are fixed at unity.
        unsafe { *out.add(i) = gains.get(i).copied().unwrap_or(1.0) };
    }
}

/// `SetOutputMatrix(pDestinationVoice, SourceChannels, DestinationChannels,
/// pLevelMatrix, OperationSet)`. The mixer has one matrix per voice, applied
/// to all of its sends, and stereo buses: destination rows past the first two
/// are dropped (see `stereo_rows_from_level_matrix`).
unsafe extern "system" fn xa2_voice_set_output_matrix(
    this: *mut c_void,
    _destination: *mut c_void,
    src_channels: u32,
    dst_channels: u32,
    matrix: *const f32,
    op: u32,
) -> i32 {
    let v = xa2v(this);
    if v.kind == 2 {
        return XAUDIO2_E_INVALID_CALL;
    }
    // XAUDIO2_MAX_AUDIO_CHANNELS is 64.
    if matrix.is_null() || src_channels != v.input_channels || !(1..=64).contains(&dst_channels) {
        return E_INVALIDARG;
    }
    let level =
        unsafe { std::slice::from_raw_parts(matrix, (src_channels * dst_channels) as usize) };
    let Some(rows) = crate::audio::stereo_rows_from_level_matrix(
        level,
        src_channels as usize,
        dst_channels as usize,
    ) else {
        return E_INVALIDARG;
    };
    let voice_id = v.voice_id;
    with_audio(|a| {
        a.xaudio2.apply_or_queue_op(
            op,
            crate::audio::PendingVoiceOp::SetOutputMatrix {
                voice_id,
                matrix: rows,
            },
        )
    });
    0
}

/// `GetOutputMatrix(pDestinationVoice, SourceChannels, DestinationChannels,
/// pLevelMatrix)`: the gains the mixer applies (rows past the stereo buses
/// read as zero).
unsafe extern "system" fn xa2_voice_get_output_matrix(
    this: *mut c_void,
    _destination: *mut c_void,
    src_channels: u32,
    dst_channels: u32,
    out: *mut f32,
) {
    if out.is_null()
        || src_channels == 0
        || dst_channels == 0
        || dst_channels > 64
        || src_channels > 64
    {
        return;
    }
    let (s, d) = (src_channels as usize, dst_channels as usize);
    let id = xa2v(this).voice_id;
    let stored = with_audio(|a| {
        a.xaudio2
            .sources
            .get(&id)
            .and_then(|v| v.output_matrix.clone())
            .or_else(|| {
                a.xaudio2
                    .submixes
                    .get(&id)
                    .and_then(|sm| sm.output_matrix)
                    .map(|[ll, rl, lr, rr]| vec![ll, rl, lr, rr])
            })
    });
    let out = unsafe { std::slice::from_raw_parts_mut(out, s * d) };
    for (k, slot) in out.iter_mut().enumerate() {
        let (row, col) = (k / s, k % s);
        *slot = if row >= 2 {
            0.0
        } else if let Some(m) = &stored {
            let half = m.len() / 2;
            if col < half { m[row * half + col] } else { 0.0 }
        } else if s == 1 {
            1.0 // mono is carried on both buses
        } else if row == col {
            1.0
        } else {
            0.0
        };
    }
}

/// Most effects XAudio2 chains on one voice.
const MAX_EFFECTS: usize = 16;

/// Builds a title's `XAUDIO2_EFFECT_CHAIN` (`{ u32 count; descriptors* }`, each
/// descriptor `{ IUnknown*, BOOL initial_state, u32 out_channels }`) into a
/// locked [`crate::xapo::XapoChain`]. Buses (submix, mastering) mix in stereo,
/// so their chains must start and end in two channels.
unsafe fn build_effect_chain(
    chain: *const c_void,
    in_channels: usize,
    rate: u32,
    bus: bool,
) -> Result<crate::xapo::XapoChain, i32> {
    if chain.is_null() {
        return Ok(crate::xapo::XapoChain::default());
    }
    let count = unsafe { (chain as *const u32).read_unaligned() } as usize;
    if count == 0 {
        return Ok(crate::xapo::XapoChain::default());
    }
    let descs = unsafe {
        (chain as *const *const [u64; 2])
            .byte_add(8)
            .read_unaligned()
    };
    if count > MAX_EFFECTS || descs.is_null() {
        return Err(XAUDIO2_E_INVALID_CALL);
    }
    let list: Vec<(*mut c_void, bool, usize)> = (0..count)
        .map(|i| {
            let [ptr, rest] = unsafe { descs.add(i).read_unaligned() };
            (ptr as *mut c_void, rest as u32 != 0, (rest >> 32) as usize)
        })
        .collect();
    let in_ch = if bus { 2 } else { in_channels };
    let built =
        unsafe { crate::xapo::XapoChain::build(&list, in_ch, rate) }.inspect_err(|&hr| {
            crate::crash::log_line(&format!(
                "XAudio2: effect chain rejected (HRESULT {hr:#010x})"
            ));
        })?;
    if bus && built.out_channels(2) != 2 {
        return Err(XAUDIO2_E_INVALID_CALL);
    }
    Ok(built)
}

/// The channel count and rate a voice's effect chain is locked for.
fn voice_fx_format(v: &ComXAudio2Voice) -> (usize, u32, bool) {
    if v.kind == 0 {
        (v.input_channels as usize, v.input_rate, false)
    } else {
        (2, with_audio(|a| a.xaudio2.master_sample_rate), true)
    }
}

/// `SetEffectChain(const XAUDIO2_EFFECT_CHAIN*)`: hosts the title's XAPOs
/// (a null or empty chain removes them). On failure the old chain stays.
unsafe extern "system" fn xa2_voice_set_effect_chain(
    this: *mut c_void,
    chain: *const c_void,
) -> i32 {
    let v = xa2v(this);
    let (channels, rate, bus) = voice_fx_format(v);
    let built = match unsafe { build_effect_chain(chain, channels, rate, bus) } {
        Ok(c) => c,
        Err(hr) => return hr,
    };
    let id = v.voice_id;
    if with_audio(|a| a.xaudio2.set_effects(id, built)) {
        0
    } else {
        XAUDIO2_E_INVALID_CALL
    }
}

/// `EnableEffect(EffectIndex, OperationSet)` / `DisableEffect`.
unsafe fn set_effect_enabled(this: *mut c_void, index: u32, op: u32, enabled: bool) -> i32 {
    let id = xa2v(this).voice_id;
    with_audio(|a| {
        if a.xaudio2.effect_mut(id, index as usize).is_none() {
            return E_INVALIDARG;
        }
        a.xaudio2.apply_or_queue_op(
            op,
            crate::audio::PendingVoiceOp::SetEffectEnabled {
                voice_id: id,
                index: index as usize,
                enabled,
            },
        );
        0
    })
}

unsafe extern "system" fn xa2_voice_enable_effect(this: *mut c_void, index: u32, op: u32) -> i32 {
    unsafe { set_effect_enabled(this, index, op, true) }
}

unsafe extern "system" fn xa2_voice_disable_effect(this: *mut c_void, index: u32, op: u32) -> i32 {
    unsafe { set_effect_enabled(this, index, op, false) }
}

/// `GetEffectState(EffectIndex, BOOL* pEnabled)`.
unsafe extern "system" fn xa2_voice_get_effect_state(this: *mut c_void, index: u32, out: *mut i32) {
    if out.is_null() {
        return;
    }
    let id = xa2v(this).voice_id;
    let enabled = with_audio(|a| {
        a.xaudio2
            .effect_mut(id, index as usize)
            .is_some_and(|fx| fx.enabled)
    });
    unsafe { *out = i32::from(enabled) };
}

/// `SetEffectParameters(EffectIndex, const void*, UINT32 size, OperationSet)`:
/// forwarded to the effect's `IXAPOParameters::SetParameters`.
unsafe extern "system" fn xa2_voice_set_effect_parameters(
    this: *mut c_void,
    index: u32,
    data: *const u8,
    size: u32,
    op: u32,
) -> i32 {
    if data.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    let bytes = unsafe { std::slice::from_raw_parts(data, size as usize) }.to_vec();
    let id = xa2v(this).voice_id;
    with_audio(|a| {
        if a.xaudio2.effect_mut(id, index as usize).is_none() {
            return E_INVALIDARG;
        }
        a.xaudio2.apply_or_queue_op(
            op,
            crate::audio::PendingVoiceOp::SetEffectParameters {
                voice_id: id,
                index: index as usize,
                data: bytes,
            },
        );
        0
    })
}

/// `GetEffectParameters(EffectIndex, void*, UINT32 size)`.
unsafe extern "system" fn xa2_voice_get_effect_parameters(
    this: *mut c_void,
    index: u32,
    data: *mut u8,
    size: u32,
) -> i32 {
    if data.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(data, size as usize) };
    let id = xa2v(this).voice_id;
    with_audio(|a| match a.xaudio2.effect_mut(id, index as usize) {
        Some(fx) => {
            if fx.get_parameters(out) {
                0
            } else {
                E_INVALIDARG
            }
        }
        None => E_INVALIDARG,
    })
}

/// Reads and validates an `XAUDIO2_FILTER_PARAMETERS*`.
unsafe fn read_filter(params: *const [u32; 3]) -> Option<crate::audio::VoiceFilter> {
    if params.is_null() {
        return None;
    }
    let [kind, freq, inv_q] = unsafe { params.read_unaligned() };
    crate::audio::VoiceFilter::new(kind, f32::from_bits(freq), f32::from_bits(inv_q))
}

/// `SetFilterParameters(const XAUDIO2_FILTER_PARAMETERS*, OperationSet)`:
/// a state-variable or one-pole filter on a source voice (at the source
/// rate) or a submix voice (on its bus). The mastering voice has none.
unsafe extern "system" fn xa2_voice_set_filter(
    this: *mut c_void,
    params: *const [u32; 3],
    op: u32,
) -> i32 {
    let Some(filter) = (unsafe { read_filter(params) }) else {
        return E_INVALIDARG;
    };
    let voice_id = xa2v(this).voice_id;
    with_audio(|a| {
        let known = a.xaudio2.sources.contains_key(&voice_id)
            || (a.xaudio2.submixes.contains_key(&voice_id) && a.xaudio2.mastering != voice_id);
        if known {
            a.xaudio2.apply_or_queue_op(
                op,
                crate::audio::PendingVoiceOp::SetFilter { voice_id, filter },
            );
            0
        } else {
            E_NOTIMPL
        }
    })
}

/// `SetOutputFilterParameters(pDestinationVoice, const XAUDIO2_FILTER_PARAMETERS*,
/// OperationSet)`: a filter on the send from this voice to `pDestinationVoice`.
unsafe extern "system" fn xa2_voice_set_output_filter(
    this: *mut c_void,
    destination: *mut c_void,
    params: *const [u32; 3],
    op: u32,
) -> i32 {
    let Some(filter) = (unsafe { read_filter(params) }) else {
        return E_INVALIDARG;
    };
    if destination.is_null() {
        return E_INVALIDARG;
    }
    let voice_id = xa2v(this).voice_id;
    let destination = xa2v(destination).voice_id;
    with_audio(|a| {
        if !a.xaudio2.sources.contains_key(&voice_id) && !a.xaudio2.submixes.contains_key(&voice_id)
        {
            return E_INVALIDARG;
        }
        a.xaudio2.apply_or_queue_op(
            op,
            crate::audio::PendingVoiceOp::SetOutputFilter {
                voice_id,
                destination,
                filter,
            },
        );
        0
    })
}

fn filter_words(f: crate::audio::VoiceFilter) -> [u32; 3] {
    [f.kind, f.frequency.to_bits(), f.one_over_q.to_bits()]
}

/// `XAUDIO2_FILTER_PARAMETERS` for an all-pass filter, which is what the
/// mixer applies: `LowPassFilter`, frequency 1.0, 1/Q 1.0.
const XAUDIO2_PASS_THROUGH_FILTER: [u32; 3] = [0, 0x3F80_0000, 0x3F80_0000];

/// `GetFilterParameters(XAUDIO2_FILTER_PARAMETERS*)`.
unsafe extern "system" fn xa2_voice_get_filter(this: *mut c_void, out: *mut [u32; 3]) {
    if out.is_null() {
        return;
    }
    let reported = if this.is_null() {
        XAUDIO2_PASS_THROUGH_FILTER
    } else {
        let id = xa2v(this).voice_id;
        with_audio(|a| {
            a.xaudio2
                .sources
                .get(&id)
                .map(|v| v.filter)
                .or_else(|| a.xaudio2.submixes.get(&id).map(|s| s.filter.params))
        })
        .map_or(XAUDIO2_PASS_THROUGH_FILTER, filter_words)
    };
    unsafe { out.write_unaligned(reported) };
}

/// `GetOutputFilterParameters(pDestinationVoice, XAUDIO2_FILTER_PARAMETERS*)`.
unsafe extern "system" fn xa2_voice_get_output_filter(
    this: *mut c_void,
    destination: *mut c_void,
    out: *mut [u32; 3],
) {
    if out.is_null() {
        return;
    }
    let reported = if this.is_null() || destination.is_null() {
        XAUDIO2_PASS_THROUGH_FILTER
    } else {
        let (id, dest) = (xa2v(this).voice_id, xa2v(destination).voice_id);
        with_audio(|a| {
            let sends = a
                .xaudio2
                .sources
                .get(&id)
                .map(|v| &v.send_filters)
                .or_else(|| a.xaudio2.submixes.get(&id).map(|s| &s.send_filters))?;
            sends.get(&dest).map(|f| f.params)
        })
        .map_or(XAUDIO2_PASS_THROUGH_FILTER, filter_words)
    };
    unsafe { out.write_unaligned(reported) };
}

unsafe extern "system" fn xa2_voice_destroy(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    let id = xa2v(this).voice_id;
    with_audio(|a| {
        a.xaudio2.destroy_voice(id);
        if a.xaudio2.mastering == id {
            a.xaudio2.mastering = 0;
        }
    });
    unsafe { drop(Box::from_raw(this as *mut ComXAudio2Voice)) };
}

unsafe extern "system" fn xa2_voice_start(this: *mut c_void, _flags: u32, op: u32) -> i32 {
    let voice_id = xa2v(this).voice_id;
    with_audio(|a| {
        a.xaudio2
            .apply_or_queue_op(op, crate::audio::PendingVoiceOp::Start { voice_id });
    });
    0
}

unsafe extern "system" fn xa2_voice_stop(this: *mut c_void, _flags: u32, op: u32) -> i32 {
    let voice_id = xa2v(this).voice_id;
    with_audio(|a| {
        a.xaudio2
            .apply_or_queue_op(op, crate::audio::PendingVoiceOp::Stop { voice_id });
    });
    0
}

/// `XAUDIO2_BUFFER`: Flags, AudioBytes, pAudioData, PlayBegin, PlayLength,
/// LoopBegin, LoopLength, LoopCount, pContext (48 bytes).
#[repr(C)]
struct XAudio2Buffer {
    flags: u32,
    audio_bytes: u32,
    data: *const u8,
    play_begin: u32,
    play_length: u32,
    loop_begin: u32,
    loop_length: u32,
    loop_count: u32,
    context: *mut c_void,
}

unsafe extern "system" fn xa2_voice_submit_buffer(
    this: *mut c_void,
    buf: *const XAudio2Buffer,
    _wma: *const c_void,
) -> i32 {
    if buf.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let b = unsafe { &*buf };
    if b.data.is_null() || b.audio_bytes == 0 {
        return 0x8007_0057u32 as i32;
    }
    // XAudio2 reads the data while it plays; Strata decodes it now.
    let data = unsafe { std::slice::from_raw_parts(b.data, b.audio_bytes as usize) }.to_vec();
    let id = xa2v(this).voice_id;
    with_audio(|a| {
        if let Some(v) = a.xaudio2.sources.get_mut(&id) {
            v.submit_buffer(crate::audio::AudioBuffer {
                data,
                loop_count: b.loop_count,
                end_of_stream: b.flags & 0x40 != 0, // XAUDIO2_END_OF_STREAM
                play_begin: b.play_begin,
                play_length: b.play_length,
                loop_begin: b.loop_begin,
                loop_length: b.loop_length,
                context: b.context as u64,
            });
        }
    });
    0
}

unsafe extern "system" fn xa2_voice_flush(this: *mut c_void) -> i32 {
    let id = xa2v(this).voice_id;
    with_audio(|a| {
        let mut ev = Vec::new();
        if let Some(v) = a.xaudio2.sources.get_mut(&id) {
            v.flush(&mut ev);
        }
        // Delivered by the audio thread, as XAudio2 does.
        a.pending.extend(ev);
    });
    0
}

unsafe extern "system" fn xa2_voice_discontinuity(this: *mut c_void) -> i32 {
    let id = xa2v(this).voice_id;
    with_audio(|a| {
        if let Some(v) = a.xaudio2.sources.get_mut(&id) {
            v.discontinuity();
        }
    });
    0
}

unsafe extern "system" fn xa2_voice_exit_loop(this: *mut c_void, op: u32) -> i32 {
    let voice_id = xa2v(this).voice_id;
    with_audio(|a| {
        a.xaudio2
            .apply_or_queue_op(op, crate::audio::PendingVoiceOp::ExitLoop { voice_id });
    });
    0
}

/// `GetState(XAUDIO2_VOICE_STATE*, Flags)`: current buffer context, buffers
/// queued, samples played.
unsafe extern "system" fn xa2_voice_get_state(
    this: *mut c_void,
    out_state: *mut [u64; 3],
    _flags: u32,
) {
    if out_state.is_null() {
        return;
    }
    let id = xa2v(this).voice_id;
    let st = with_audio(|a| {
        a.xaudio2.sources.get(&id).map_or([0, 0, 0], |v| {
            [
                v.current_context(),
                u64::from(v.buffers_queued()),
                v.samples_played,
            ]
        })
    });
    unsafe { *out_state = st };
}

unsafe extern "system" fn xa2_voice_set_frequency_ratio(
    this: *mut c_void,
    ratio: f32,
    op: u32,
) -> i32 {
    let voice_id = xa2v(this).voice_id;
    with_audio(|a| {
        a.xaudio2.apply_or_queue_op(
            op,
            crate::audio::PendingVoiceOp::SetFrequencyRatio { voice_id, ratio },
        );
    });
    0
}

unsafe extern "system" fn xa2_voice_get_frequency_ratio(this: *mut c_void, out: *mut f32) {
    let id = xa2v(this).voice_id;
    let r = with_audio(|a| a.xaudio2.sources.get(&id).map_or(1.0, |v| v.pitch_ratio));
    if !out.is_null() {
        unsafe { *out = r };
    }
}

unsafe extern "system" fn xa2_voice_set_source_sample_rate(this: *mut c_void, rate: u32) -> i32 {
    let id = xa2v(this).voice_id;
    with_audio(|a| {
        if let Some(v) = a.xaudio2.sources.get_mut(&id) {
            v.format = match v.format {
                crate::audio::WaveFormat::Pcm16 { channels, .. } => {
                    crate::audio::WaveFormat::Pcm16 {
                        channels,
                        sample_rate: rate,
                    }
                }
                crate::audio::WaveFormat::PcmF32 { channels, .. } => {
                    crate::audio::WaveFormat::PcmF32 {
                        channels,
                        sample_rate: rate,
                    }
                }
                crate::audio::WaveFormat::Xma2 { channels, .. } => crate::audio::WaveFormat::Xma2 {
                    channels,
                    sample_rate: rate,
                },
                crate::audio::WaveFormat::Xma1 {
                    channels,
                    streams,
                    stereo_mask,
                    ..
                } => crate::audio::WaveFormat::Xma1 {
                    channels,
                    sample_rate: rate,
                    streams,
                    stereo_mask,
                },
                crate::audio::WaveFormat::Opus { channels, .. } => crate::audio::WaveFormat::Opus {
                    channels,
                    sample_rate: rate,
                },
            };
        }
    });
    0
}

unsafe extern "system" fn xa2_master_get_channel_mask(_this: *mut c_void, out: *mut u32) -> i32 {
    if !out.is_null() {
        unsafe { *out = 3 }; // SPEAKER_STEREO
    }
    0
}

/// `IXAudio2Voice` slots 0..19, shared by every voice kind.
const fn voice_base<const N: usize>() -> [ComSlot; N] {
    let mut vt = [ComSlot(logged_unimplemented_stub as *const ()); N];
    vt[0] = ComSlot(xa2_voice_get_details as *const ());
    vt[1] = ComSlot(xa2_voice_set_output_voices as *const ());
    vt[2] = ComSlot(xa2_voice_set_effect_chain as *const ());
    vt[3] = ComSlot(xa2_voice_enable_effect as *const ());
    vt[4] = ComSlot(xa2_voice_disable_effect as *const ());
    vt[5] = ComSlot(xa2_voice_get_effect_state as *const ());
    vt[6] = ComSlot(xa2_voice_set_effect_parameters as *const ());
    vt[7] = ComSlot(xa2_voice_get_effect_parameters as *const ());
    vt[8] = ComSlot(xa2_voice_set_filter as *const ()); // SetFilterParameters
    vt[9] = ComSlot(xa2_voice_get_filter as *const ());
    vt[10] = ComSlot(xa2_voice_set_output_filter as *const ()); // SetOutputFilterParameters
    vt[11] = ComSlot(xa2_voice_get_output_filter as *const ());
    vt[12] = ComSlot(xa2_voice_set_volume as *const ());
    vt[13] = ComSlot(xa2_voice_get_volume as *const ());
    vt[14] = ComSlot(xa2_voice_set_channel_volumes as *const ());
    vt[15] = ComSlot(xa2_voice_get_channel_volumes as *const ());
    vt[16] = ComSlot(xa2_voice_set_output_matrix as *const ());
    vt[17] = ComSlot(xa2_voice_get_output_matrix as *const ());
    vt[18] = ComSlot(xa2_voice_destroy as *const ());
    vt
}

static XA2_SOURCE_VTABLE: [ComSlot; 29] = {
    let mut vt = voice_base::<29>();
    vt[19] = ComSlot(xa2_voice_start as *const ());
    vt[20] = ComSlot(xa2_voice_stop as *const ());
    vt[21] = ComSlot(xa2_voice_submit_buffer as *const ());
    vt[22] = ComSlot(xa2_voice_flush as *const ());
    vt[23] = ComSlot(xa2_voice_discontinuity as *const ());
    vt[24] = ComSlot(xa2_voice_exit_loop as *const ());
    vt[25] = ComSlot(xa2_voice_get_state as *const ());
    vt[26] = ComSlot(xa2_voice_set_frequency_ratio as *const ());
    vt[27] = ComSlot(xa2_voice_get_frequency_ratio as *const ());
    vt[28] = ComSlot(xa2_voice_set_source_sample_rate as *const ());
    vt
};

static XA2_SUBMIX_VTABLE: [ComSlot; 19] = voice_base::<19>();

static XA2_MASTER_VTABLE: [ComSlot; 20] = {
    let mut vt = voice_base::<20>();
    vt[19] = ComSlot(xa2_master_get_channel_mask as *const ());
    vt
};

impl ComXAudio2Voice {
    fn new_boxed(voice_id: u32, kind: u32, input_channels: u32, input_rate: u32) -> *mut Self {
        let vtable = match kind {
            0 => XA2_SOURCE_VTABLE.as_ptr(),
            1 => XA2_SUBMIX_VTABLE.as_ptr(),
            _ => XA2_MASTER_VTABLE.as_ptr(),
        };
        Box::into_raw(Box::new(Self {
            vtable,
            voice_id,
            kind,
            input_channels,
            input_rate,
        }))
    }
}

#[repr(C)]
pub struct ComXAudio2 {
    pub vtable: *const [ComSlot; 13],
    pub ref_count: AtomicU32,
}

unsafe extern "system" fn xa2_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8000_4002u32 as i32;
    }
    unsafe {
        xa2_add_ref(this);
        *out = this;
    }
    0
}

unsafe extern "system" fn xa2_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComXAudio2) };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn xa2_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComXAudio2) };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut ComXAudio2)) };
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn xa2_register_for_callbacks(_this: *mut c_void, cb: *mut c_void) -> i32 {
    if cb.is_null() {
        return 0x8007_0057u32 as i32;
    }
    with_audio(|a| a.engine_callbacks.push(cb as usize));
    0
}

unsafe extern "system" fn xa2_unregister_for_callbacks(_this: *mut c_void, cb: *mut c_void) {
    with_audio(|a| a.engine_callbacks.retain(|&c| c != cb as usize));
}

unsafe extern "system" fn xa2_create_source_voice(
    _this: *mut c_void,
    out_voice: *mut *mut c_void,
    source_format: *const u8,
    _flags: u32,
    _max_freq_ratio: f32,
    callback: *mut c_void,
    send_list: *const [u64; 2],
    effect_chain: *const c_void,
) -> i32 {
    if out_voice.is_null() || source_format.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_voice = std::ptr::null_mut() };
    // WAVEFORMATEX(TENSIBLE): 18 bytes + cbSize. XMA1's `XMAWAVEFORMAT` has no
    // cbSize: its length follows from `NumStreams` (12 + 20 per stream, at most
    // 8 streams are playable).
    let tag = unsafe { (source_format as *const u16).read_unaligned() };
    let fmt_len = if tag == strata_formats::xma::WAVE_FORMAT_XMA1 {
        let streams = unsafe { (source_format.add(8) as *const u16).read_unaligned() } as usize;
        strata_formats::xma::XMA1_HEADER_BYTES
            + streams.min(8) * strata_formats::xma::XMA1_STREAM_BYTES
    } else {
        let cb_size = unsafe { (source_format.add(16) as *const u16).read_unaligned() } as usize;
        18 + cb_size.min(64)
    };
    let fmt_bytes = unsafe { std::slice::from_raw_parts(source_format, fmt_len) };
    let Some(format) = crate::audio::WaveFormat::from_waveformatex(fmt_bytes) else {
        crate::crash::log_line(&format!(
            "CreateSourceVoice: {}",
            crate::audio::unsupported_format_reason(fmt_bytes)
        ));
        return XAUDIO2_E_INVALID_CALL;
    };
    let targets = match unsafe { read_voice_sends(send_list) } {
        Ok(targets) => targets,
        Err(hr) => return hr,
    };
    let effects = match unsafe {
        build_effect_chain(effect_chain, format.channels(), format.sample_rate(), false)
    } {
        Ok(c) => c,
        Err(hr) => return hr,
    };
    let id = with_audio(|a| {
        let id = a.xaudio2.create_source_voice(format);
        if let Some(v) = a.xaudio2.sources.get_mut(&id) {
            v.callback = callback as usize;
            v.set_effects(effects);
        }
        a.xaudio2.set_output_voices(id, targets);
        id
    });
    let voice = ComXAudio2Voice::new_boxed(id, 0, format.channels() as u32, format.sample_rate());
    unsafe { *out_voice = voice as *mut c_void };
    0
}

unsafe extern "system" fn xa2_create_submix_voice(
    _this: *mut c_void,
    out_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    _flags: u32,
    _processing_stage: u32,
    send_list: *const [u64; 2],
    effect_chain: *const c_void,
) -> i32 {
    if out_voice.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_voice = std::ptr::null_mut() };
    let rate = with_audio(|a| a.xaudio2.master_sample_rate);
    let effects = match unsafe { build_effect_chain(effect_chain, 2, rate, true) } {
        Ok(c) => c,
        Err(hr) => return hr,
    };
    // Mixing order follows the send graph, so the processing stage is not needed.
    let targets = match unsafe { read_voice_sends(send_list) } {
        Ok(targets) => targets,
        Err(hr) => return hr,
    };
    let id = with_audio(|a| {
        let id = a.xaudio2.create_submix_voice();
        a.xaudio2.set_effects(id, effects);
        a.xaudio2.set_output_voices(id, targets);
        id
    });
    unsafe {
        *out_voice =
            ComXAudio2Voice::new_boxed(id, 1, input_channels, input_sample_rate) as *mut c_void
    };
    0
}

unsafe extern "system" fn xa2_create_mastering_voice(
    _this: *mut c_void,
    out_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    _flags: u32,
    device_id: *const c_void,
    effect_chain: *const c_void,
    stream_category: u32,
) -> i32 {
    if out_voice.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_voice = std::ptr::null_mut() };
    let rate_for_fx = with_audio(|a| a.xaudio2.master_sample_rate);
    let effects = match unsafe { build_effect_chain(effect_chain, 2, rate_for_fx, true) } {
        Ok(c) => c,
        Err(hr) => return hr,
    };
    // Fallback to default device (null) + AudioCategory_GameEffects (6) when
    // an explicit device/category is unsupported on host WASAPI.
    let _effective_category = if !device_id.is_null() || stream_category == 0 {
        6u32
    } else {
        stream_category
    };
    let id = with_audio(|a| {
        let id = a.xaudio2.create_submix_voice();
        a.xaudio2.set_effects(id, effects);
        a.xaudio2.mastering = id;
        id
    });
    start_audio_thread();
    let ch = if input_channels == 0 {
        2
    } else {
        input_channels
    };
    let rate = if input_sample_rate == 0 {
        48_000
    } else {
        input_sample_rate
    };
    unsafe { *out_voice = ComXAudio2Voice::new_boxed(id, 2, ch, rate) as *mut c_void };
    0
}

unsafe extern "system" fn xa2_start_engine(_this: *mut c_void) -> i32 {
    with_audio(|a| a.xaudio2.running = true);
    0
}

unsafe extern "system" fn xa2_stop_engine(_this: *mut c_void) {
    with_audio(|a| a.xaudio2.running = false);
}

/// `CommitChanges(OperationSet)`: applies the deferred volume, channel
/// volume and matrix changes queued under that set (`XAUDIO2_COMMIT_ALL`,
/// 0, applies every set).
unsafe extern "system" fn xa2_commit_changes(_this: *mut c_void, op_set: u32) -> i32 {
    with_audio(|a| a.xaudio2.commit_changes(op_set));
    0
}

/// `GetPerformanceData(XAUDIO2_PERFORMANCE_DATA*)`: zeroed but for the
/// active voice count (field 8 of 15 dword/qword fields).
unsafe extern "system" fn xa2_get_performance_data(_this: *mut c_void, out: *mut [u32; 20]) {
    if out.is_null() {
        return;
    }
    let voices = with_audio(|a| a.xaudio2.sources.values().filter(|v| v.playing).count() as u32);
    let mut d = [0u32; 20];
    d[9] = voices; // ActiveSourceVoiceCount
    unsafe { *out = d };
}

static XA2_VTABLE: [ComSlot; 13] = [
    ComSlot(xa2_qi as *const ()),                       // 0 QueryInterface
    ComSlot(xa2_add_ref as *const ()),                  // 1 AddRef
    ComSlot(xa2_release as *const ()),                  // 2 Release
    ComSlot(xa2_register_for_callbacks as *const ()),   // 3 RegisterForCallbacks
    ComSlot(xa2_unregister_for_callbacks as *const ()), // 4 UnregisterForCallbacks
    ComSlot(xa2_create_source_voice as *const ()),      // 5 CreateSourceVoice
    ComSlot(xa2_create_submix_voice as *const ()),      // 6 CreateSubmixVoice
    ComSlot(xa2_create_mastering_voice as *const ()),   // 7 CreateMasteringVoice
    ComSlot(xa2_start_engine as *const ()),             // 8 StartEngine
    ComSlot(xa2_stop_engine as *const ()),              // 9 StopEngine
    ComSlot(xa2_commit_changes as *const ()),           // 10 CommitChanges
    ComSlot(xa2_get_performance_data as *const ()),     // 11 GetPerformanceData
    ComSlot(xa2_voice_stub_void as *const ()),          // 12 SetDebugConfiguration
];

impl ComXAudio2 {
    pub fn new_boxed() -> *mut Self {
        Box::into_raw(Box::new(Self {
            vtable: &XA2_VTABLE,
            ref_count: AtomicU32::new(1),
        }))
    }
}

/// Delivers voice callback events (`IXAudio2VoiceCallback` slots: 0 pass
/// start, 1 pass end, 2 stream end, 3 buffer start, 4 buffer end, 5 loop
/// end). Called with the audio state unlocked: callbacks submit buffers.
fn deliver(events: &[crate::audio::CallbackEvent]) {
    use crate::audio::VoiceEvent;
    for e in events {
        let cb = e.callback as *mut c_void;
        if cb.is_null() {
            continue;
        }
        unsafe {
            let vt = *(cb as *const *const ComSlot);
            let slot = |n: usize| (*vt.add(n)).0;
            match e.event {
                VoiceEvent::PassStart { bytes_required } => {
                    let f: unsafe extern "system" fn(*mut c_void, u32) =
                        std::mem::transmute(slot(0));
                    f(cb, bytes_required);
                }
                VoiceEvent::PassEnd => {
                    let f: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(slot(1));
                    f(cb);
                }
                VoiceEvent::StreamEnd => {
                    let f: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(slot(2));
                    f(cb);
                }
                VoiceEvent::BufferStart(c) | VoiceEvent::BufferEnd(c) | VoiceEvent::LoopEnd(c) => {
                    let n = match e.event {
                        VoiceEvent::BufferStart(_) => 3,
                        VoiceEvent::BufferEnd(_) => 4,
                        _ => 5,
                    };
                    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
                        std::mem::transmute(slot(n));
                    f(cb, c as *mut c_void);
                }
            }
        }
    }
}

/// Calls each registered `IXAudio2EngineCallback` slot `n` (0 pass start, 1 pass end).
fn engine_callbacks(cbs: &[usize], n: usize) {
    for &cb in cbs {
        unsafe {
            let vt = *(cb as *const *const ComSlot);
            let f: unsafe extern "system" fn(*mut c_void) = std::mem::transmute((*vt.add(n)).0);
            f(cb as *mut c_void);
        }
    }
}

/// The audio thread: renders the voice graph in 10 ms passes into WASAPI
/// (paced by the device), or by the clock when no device opens, and
/// delivers callbacks between passes.
fn start_audio_thread() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("strata-audio".into())
            .spawn(|| {
                let _ = crate::audio::set_pro_audio_thread_priority();
                let rate = with_audio(|a| a.xaudio2.master_sample_rate);
                let mut sink = match crate::audio::WasapiSink::open(rate) {
                    Ok(s) => Some(s),
                    Err(hr) => {
                        crate::crash::log_line(&format!(
                            "audio: no WASAPI output (0x{hr:08x}): rendering silently"
                        ));
                        None
                    }
                };
                let pass = (rate / 100).max(1) as usize; // 10 ms
                let mut start = std::time::Instant::now();
                let mut retry_at = start + std::time::Duration::from_secs(1);
                let mut rendered: u64 = 0;
                loop {
                    if cfg!(windows) && sink.is_none() && std::time::Instant::now() >= retry_at {
                        sink = crate::audio::WasapiSink::open(rate).ok();
                        retry_at = std::time::Instant::now() + std::time::Duration::from_secs(1);
                    }
                    let frames = match &sink {
                        Some(s) => {
                            let device_pass = pass.min(s.buffer_frames as usize);
                            let free = match s.writable_frames() {
                                Ok(free) => free as usize,
                                Err(hr) => {
                                    crate::crash::log_line(&format!(
                                        "audio: device lost (0x{hr:08x}); retrying"
                                    ));
                                    sink = None;
                                    start = std::time::Instant::now();
                                    rendered = 0;
                                    continue;
                                }
                            };
                            // Keep a steady 30 ms lead-ahead in WASAPI instead of burst-draining
                            // the full 100 ms ring buffer (which starves Bink2's XAudio2 queue and
                            // causes intro audio crackling / A/V stutter).
                            let max_queued = (pass * 3).min(s.buffer_frames as usize);
                            let queued = (s.buffer_frames as usize).saturating_sub(free);
                            if queued >= max_queued || free < device_pass {
                                std::thread::sleep(std::time::Duration::from_millis(2));
                                continue;
                            }
                            device_pass
                        }
                        None => {
                            // Keep real time without a device.
                            let due = start.elapsed().as_secs_f64() * f64::from(rate);
                            if (rendered as f64) + pass as f64 > due {
                                std::thread::sleep(std::time::Duration::from_millis(2));
                                continue;
                            }
                            pass
                        }
                    };
                    let (cbs, pending) = with_audio(|a| {
                        (a.engine_callbacks.clone(), std::mem::take(&mut a.pending))
                    });
                    deliver(&pending);
                    engine_callbacks(&cbs, 0);
                    let (pcm, events) = with_audio(|a| a.xaudio2.render(frames));
                    deliver(&events);
                    engine_callbacks(&cbs, 1);
                    if let Some(s) = &mut sink {
                        if let Err(hr) = s.write_f32(&pcm) {
                            crate::crash::log_line(&format!(
                                "audio: output failed (0x{hr:08x}); retrying"
                            ));
                            sink = None;
                            start = std::time::Instant::now();
                            rendered = 0;
                        }
                    }
                    rendered += frames as u64;
                }
            });
    });
}

/// Returns whether opt-in host `xaudio2_9.dll` passthrough is enabled (`STRATA_XAUDIO2_HOST=1`).
pub fn host_xaudio2_passthrough_enabled() -> bool {
    crate::envx::var("STRATA_XAUDIO2_HOST")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(cfg!(windows) && !cfg!(test))
}

#[cfg(windows)]
unsafe fn try_host_xaudio2_create(
    out_engine: *mut *mut c_void,
    flags: u32,
    processor: u32,
) -> Option<i32> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    type Xa2CreateFn = unsafe extern "system" fn(*mut *mut c_void, u32, u32) -> i32;
    type CoInitExFn = unsafe extern "system" fn(*mut c_void, u32) -> i32;
    unsafe extern "system" {
        fn LoadLibraryA(name: *const i8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *const c_void;
    }
    static CO_INIT: OnceLock<Option<usize>> = OnceLock::new();
    if let Some(ptr) = *CO_INIT.get_or_init(|| {
        let dll = CString::new("ole32.dll").ok()?;
        let h = unsafe { LoadLibraryA(dll.as_ptr()) };
        if h.is_null() {
            return None;
        }
        let sym = CString::new("CoInitializeEx").ok()?;
        let f = unsafe { GetProcAddress(h, sym.as_ptr()) };
        (!f.is_null()).then_some(f as usize)
    }) {
        let co_init: CoInitExFn = unsafe { std::mem::transmute(ptr) };
        // Ensure COM is initialized on Bink / title worker threads before host XAudio2Create.
        let _ = unsafe { co_init(std::ptr::null_mut(), 0) };
    }
    static HOST_FN: OnceLock<Option<usize>> = OnceLock::new();
    let ptr = (*HOST_FN.get_or_init(|| {
        let h = crate::loader::load_system32_dll("xaudio2_9.dll")? as *mut c_void;
        let sym = CString::new("XAudio2Create").ok()?;
        let mut f = unsafe { GetProcAddress(h, sym.as_ptr()) };
        if f.is_null() {
            f = unsafe { GetProcAddress(h, std::ptr::dangling::<i8>()) };
        }
        (!f.is_null()).then_some(f as usize)
    }))?;
    let f: Xa2CreateFn = unsafe { std::mem::transmute(ptr) };
    let hr = unsafe { f(out_engine, flags, processor) };
    if hr < 0 {
        // Retry with default PC flags and XAUDIO2_DEFAULT_PROCESSOR if Xbox-only flags failed.
        return Some(unsafe { f(out_engine, 0, 0xFFFF_FFFF) });
    }
    Some(hr)
}

/// Real HLE `XAudio2Create` / `XAPUCreate` returning a valid COM `IXAudio2*`.
/// When `STRATA_XAUDIO2_HOST=1` is set on Windows, forwards directly to host `xaudio2_9.dll`.
unsafe extern "system" fn xaudio2_create(
    out_engine: *mut *mut c_void,
    flags: u32,
    processor: u32,
) -> i32 {
    if out_engine.is_null() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    #[cfg(windows)]
    if host_xaudio2_passthrough_enabled() {
        if let Some(hr) = unsafe { try_host_xaudio2_create(out_engine, flags, processor) } {
            static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            LOGGED.get_or_init(|| {
                crate::crash::log_line(&format!(
                    "audio: host xaudio2_9.dll XAudio2Create(flags={flags:#x}, proc={processor:#x}) -> hr={hr:#x}"
                ));
            });
            if hr >= 0 {
                return hr;
            }
        }
    }
    static LOGGED_HLE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    LOGGED_HLE.get_or_init(|| {
        crate::crash::log_line("audio: using HLE ComXAudio2 fallback");
    });
    let _ = (flags, processor);
    with_audio(|a| {
        let _ = &a.xaudio2;
    });
    unsafe { *out_engine = ComXAudio2::new_boxed() as *mut c_void };
    0 // S_OK
}

// ============================================================================
// Legacy XAPUCreate object
// ============================================================================

#[derive(Default)]
struct ComAcpState {
    connected: bool,
    fence_value: u64,
    messages: std::collections::VecDeque<[u64; 3]>,
    next_frame_at: Option<std::time::Instant>,
}

#[repr(C)]
pub struct ComAcpHal {
    pub vtable: *const [ComSlot; 10],
    pub ref_count: AtomicU32,
    state: Mutex<ComAcpState>,
}

unsafe extern "system" fn acp_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8000_4002u32 as i32;
    }
    unsafe {
        acp_add_ref(this);
        *out = this;
    }
    0
}

unsafe extern "system" fn acp_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComAcpHal) };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn acp_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComAcpHal) };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut ComAcpHal)) };
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn acp_connect(this: *mut c_void, _cmd_cap: u32, _msg_cap: u32) -> i32 {
    if this.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let obj = unsafe { &*(this as *const ComAcpHal) };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    st.connected = true;
    st.messages.clear();
    st.next_frame_at = Some(std::time::Instant::now() + std::time::Duration::from_nanos(2_666_667));
    0
}

unsafe extern "system" fn acp_disconnect(this: *mut c_void) -> i32 {
    if this.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let obj = unsafe { &*(this as *const ComAcpHal) };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.connected {
        st.connected = false;
        st.next_frame_at = None;
        st.messages.push_back([0x80, 0, 0]); // DISCONNECTED
    }
    0
}

unsafe extern "system" fn acp_submit_command(
    this: *mut c_void,
    cmd_type: u32,
    cmd_id: u64,
    _flags: u32,
    _payload: *const c_void,
    _payload_bytes: u32,
) -> i32 {
    if this.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let obj = unsafe { &*(this as *const ComAcpHal) };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    if !st.connected {
        return 0x8000_FFFFu32 as i32; // E_UNEXPECTED
    }
    st.fence_value += 1;
    st.messages.push_back([0x10, u64::from(cmd_type), cmd_id]); // COMMAND_DONE
    0
}

unsafe extern "system" fn acp_get_message(this: *mut c_void, out_msg: *mut u64) -> i32 {
    if this.is_null() || out_msg.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let obj = unsafe { &*(this as *const ComAcpHal) };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(due) = st.next_frame_at
        && std::time::Instant::now() >= due
    {
        st.next_frame_at =
            Some(std::time::Instant::now() + std::time::Duration::from_nanos(2_666_667));
        st.messages.push_back([2, 0, 0]); // AUDIO_FRAME (128 samples @ 48 kHz)
    }
    if let Some(msg) = st.messages.pop_front() {
        unsafe {
            out_msg.write(msg[0]);
            out_msg.add(1).write(msg[1]);
            out_msg.add(2).write(msg[2]);
        }
        0 // S_OK
    } else {
        1 // S_FALSE (no message pending)
    }
}

unsafe extern "system" fn acp_submit_with_fence(
    this: *mut c_void,
    cmd_type: u32,
    cmd_id: u64,
    out_fence: *mut u64,
) -> i32 {
    let hr = unsafe { acp_submit_command(this, cmd_type, cmd_id, 0, std::ptr::null(), 0) };
    if hr == 0 && !out_fence.is_null() {
        let obj = unsafe { &*(this as *const ComAcpHal) };
        let val = obj
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fence_value;
        unsafe { out_fence.write(val) };
    }
    hr
}

unsafe extern "system" fn acp_wait_on_fence(this: *mut c_void, fence: u64) -> i32 {
    if this.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let obj = unsafe { &*(this as *const ComAcpHal) };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.fence_value < fence {
        st.fence_value = fence;
    }
    0
}

static ACPHAL_VTABLE: [ComSlot; 10] = [
    ComSlot(acp_qi as *const ()),                // 0 QueryInterface
    ComSlot(acp_add_ref as *const ()),           // 1 AddRef
    ComSlot(acp_release as *const ()),           // 2 Release
    ComSlot(acp_connect as *const ()),           // 3 Connect
    ComSlot(acp_disconnect as *const ()),        // 4 Disconnect
    ComSlot(acp_submit_command as *const ()),    // 5 SubmitCommand
    ComSlot(acp_get_message as *const ()),       // 6 GetMessage
    ComSlot(acp_submit_with_fence as *const ()), // 7 SubmitCommandWithFence
    ComSlot(acp_wait_on_fence as *const ()),     // 8 WaitOnFence
    ComSlot(xa2_voice_stub_ok as *const ()),     // 9 Reserved
];

impl ComAcpHal {
    pub fn new_boxed() -> *mut Self {
        Box::into_raw(Box::new(Self {
            vtable: &ACPHAL_VTABLE,
            ref_count: AtomicU32::new(1),
            state: Mutex::new(ComAcpState::default()),
        }))
    }
}

unsafe extern "system" fn legacy_xapu_create(out_hal: *mut *mut c_void) -> i32 {
    if out_hal.is_null() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    with_audio(|a| {
        let _ = &a.xapu;
    });
    unsafe { *out_hal = ComAcpHal::new_boxed() as *mut c_void };
    0 // S_OK
}

// ============================================================================
// xgameruntime.dll Real GDK Thunks
// ============================================================================

unsafe extern "system" fn xgame_runtime_initialize() -> i32 {
    with_gdk(|_| 0)
}

/// `XGameRuntimeInitializeWithOptions(const void* options)`: Strata has no
/// runtime options to apply, so it initialises as the plain entry does.
unsafe extern "system" fn xgame_runtime_initialize_with_options(_options: *const c_void) -> i32 {
    unsafe { xgame_runtime_initialize() }
}

unsafe extern "system" fn xgame_runtime_uninitialize() {}

unsafe extern "system" fn gdk_initialize_impl(version: u64, build: u64) -> i32 {
    unsafe { gdk_initialize_impl_ex2(version, build, 0, std::ptr::null()) }
}

unsafe extern "system" fn gdk_initialize_impl_ex(version: u64, build: u64, flags: u64) -> i32 {
    unsafe { gdk_initialize_impl_ex2(version, build, flags, std::ptr::null()) }
}

/// Initialises Strata's runtime and, for the classes it forwards, the PC's.
unsafe extern "system" fn gdk_initialize_impl_ex2(
    version: u64,
    build: u64,
    flags: u64,
    options: *const c_void,
) -> i32 {
    crate::gdk_api::pc_initialize(version, build, flags, options);
    unsafe { xgame_runtime_initialize() }
}

unsafe extern "system" fn xsystem_get_device_type() -> u32 {
    crate::config::runtime().console.model.xsystem_device_type()
}

unsafe extern "system" fn xnetworking_query_connectivity_hint(out_hint: *mut [u32; 4]) -> i32 {
    if !out_hint.is_null() {
        unsafe { *out_hint = [0, 0, 0, 0] }; // Offline / None
    }
    0
}

unsafe extern "system" fn xtask_queue_create(
    work_mode: u32,
    completion_mode: u32,
    out_queue: *mut *mut c_void,
) -> i32 {
    if out_queue.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let to_mode = |m: u32| match m {
        0 => TaskQueueDispatchMode::ThreadPool,
        1 => TaskQueueDispatchMode::SerializedThreadPool,
        2 => TaskQueueDispatchMode::Manual,
        _ => TaskQueueDispatchMode::Immediate,
    };
    let id = with_gdk(|g| {
        g.xasync
            .create_queue(to_mode(work_mode), to_mode(completion_mode))
    });
    unsafe { *out_queue = id as usize as *mut c_void };
    0
}

unsafe extern "system" fn xtask_queue_dispatch(
    queue: *mut c_void,
    port: u32,
    _timeout_ms: u32,
) -> u8 {
    let qid = queue as usize as u64;
    let p = if port == 0 {
        TaskQueuePort::Work
    } else {
        TaskQueuePort::Completion
    };
    let ran = with_gdk(|g| g.xasync.queue_mut(qid).is_some_and(|q| q.dispatch_one(p)));
    u8::from(ran)
}

/// Completes an `XAsyncBlock`: a manual queue gets the callback on its
/// completion port (run by `XTaskQueueDispatch`); other queues run it on a
/// worker thread.
pub(crate) fn complete_async(block: *mut c_void, status: i32, result: Vec<u8>) {
    crate::gdk_services::complete(block, status, result, |q, cb| {
        crate::gdk_async::submit_completion(q as usize, cb)
    });
}

/// Runs `work` off the calling thread, then completes `block` with its result.
fn complete_async_later(
    block: *mut c_void,
    work: impl FnOnce() -> (i32, Vec<u8>) + Send + 'static,
) {
    crate::gdk_services::begin(block);
    let addr = block as usize;
    let _ = std::thread::Builder::new()
        .name("strata-gameui".into())
        .spawn(move || {
            let (status, result) = work();
            complete_async(addr as *mut c_void, status, result);
        });
}

unsafe extern "system" fn xasync_get_status(async_block: *mut c_void, wait: u8) -> i32 {
    crate::gdk_services::status(async_block, wait != 0)
}

/// The status of a completed block (its `…Result` call's HRESULT).
fn async_status(block: *mut c_void) -> i32 {
    crate::gdk_services::result(block).map_or(crate::gdk_services::S_OK, |r| r.0)
}

unsafe extern "system" fn xgameui_show_message_dialog_async(
    async_block: *mut c_void,
    title: *const u8,
    content: *const u8,
    first: *const u8,
    second: *const u8,
    third: *const u8,
    _default_button: u32,
    cancel_button: u32,
) -> i32 {
    use crate::gdk_services::c_string;
    let title = c_string(title);
    let content = c_string(content);
    let buttons: Vec<String> = [first, second, third]
        .into_iter()
        .filter(|p| !p.is_null())
        .map(c_string)
        .collect();
    complete_async_later(async_block, move || {
        let b = crate::gdk_services::message_dialog(&title, &content, &buttons, cancel_button);
        (0, b.to_le_bytes().to_vec())
    });
    0
}

unsafe extern "system" fn xgameui_show_message_dialog_result(
    async_block: *mut c_void,
    out: *mut u32,
) -> i32 {
    let Some((status, r)) = crate::gdk_services::result(async_block) else {
        return crate::gdk_services::E_PENDING;
    };
    if !out.is_null() && r.len() >= 4 {
        unsafe { *out = u32::from_le_bytes(r[..4].try_into().unwrap()) };
    }
    crate::gdk_services::finish(async_block);
    status
}

unsafe extern "system" fn xgameui_show_error_dialog_async(
    async_block: *mut c_void,
    hr: i32,
    context: *const u8,
) -> i32 {
    let ctx = crate::gdk_services::c_string(context);
    complete_async_later(async_block, move || {
        let text = format!("Error 0x{:08X}\n{ctx}", hr as u32);
        crate::gdk_services::message_dialog("Error", &text, &["OK".into()], 0);
        (0, Vec::new())
    });
    0
}

/// `…Result(async)` of UIs that report only a status.
unsafe extern "system" fn xgameui_status_result(async_block: *mut c_void) -> i32 {
    let s = async_status(async_block);
    crate::gdk_services::finish(async_block);
    s
}

unsafe extern "system" fn xgameui_show_text_entry_async(
    async_block: *mut c_void,
    _title: *const u8,
    _description: *const u8,
    default_text: *const u8,
    _scope: u32,
    max_len: u32,
) -> i32 {
    // No on-screen keyboard offline: the entry is the default text.
    let mut text = crate::gdk_services::c_string(default_text).into_bytes();
    text.truncate(max_len as usize);
    crate::gdk_services::begin(async_block);
    complete_async(async_block, 0, text);
    0
}

unsafe extern "system" fn xgameui_show_text_entry_result_size(
    async_block: *mut c_void,
    out: *mut u32,
) -> i32 {
    let Some((status, r)) = crate::gdk_services::result(async_block) else {
        return crate::gdk_services::E_PENDING;
    };
    if !out.is_null() {
        unsafe { *out = r.len() as u32 + 1 };
    }
    status
}

unsafe extern "system" fn xgameui_show_text_entry_result(
    async_block: *mut c_void,
    size: u32,
    buf: *mut u8,
    used: *mut u32,
) -> i32 {
    let Some((status, r)) = crate::gdk_services::result(async_block) else {
        return crate::gdk_services::E_PENDING;
    };
    let mut u = 0usize;
    let hr = crate::gdk_services::write_c_string(
        &String::from_utf8_lossy(&r),
        size as usize,
        buf,
        &mut u,
    );
    if !used.is_null() {
        unsafe { *used = u as u32 };
    }
    crate::gdk_services::finish(async_block);
    if hr != 0 { hr } else { status }
}

/// Overlay UIs with nothing to show offline (achievements, profile cards):
/// they open and close at once.
unsafe extern "system" fn xgameui_show_overlay_async(async_block: *mut c_void) -> i32 {
    crate::gdk_services::begin(async_block);
    complete_async(async_block, 0, Vec::new());
    0
}

/// Online-only UIs (invites, web sign-in): cancelled, as a user would.
unsafe extern "system" fn xgameui_show_online_async(async_block: *mut c_void) -> i32 {
    crate::gdk_services::begin(async_block);
    complete_async(async_block, crate::gdk_services::E_ABORT, Vec::new());
    0
}

unsafe extern "system" fn xlaunch_uri(_user: *mut c_void, uri: *const u8) -> i32 {
    // Offline by design: logged, not opened.
    crate::crash::log_line(&format!(
        "XLaunchUri: {}",
        crate::gdk_services::c_string(uri)
    ));
    0
}

unsafe extern "system" fn xlaunch_new_game(exe: *const u8, args: *const u8, _user: *mut c_void) {
    crate::crash::log_line(&format!(
        "XLaunchNewGame: {} {} (the running title ends)",
        crate::gdk_services::c_string(exe),
        crate::gdk_services::c_string(args)
    ));
    crate::crash::flush_log(std::time::Duration::from_secs(2));
    std::process::exit(0);
}

unsafe extern "system" fn xlaunch_restart_on_crash(_args: *const u8, _reserved: u32) -> i32 {
    0
}

unsafe extern "system" fn xuser_add_async(_options: u32, async_block: *mut c_void) -> i32 {
    with_gdk(|g| {
        let _ = g.users.get(1);
    });
    // The offline user signs in at once.
    crate::gdk_services::begin(async_block);
    complete_async(async_block, 0, Vec::new());
    0
}

unsafe extern "system" fn xuser_add_result(
    _async_block: *mut c_void,
    out_user: *mut *mut c_void,
) -> i32 {
    if !out_user.is_null() {
        let h = with_gdk(|g| g.users.get(1).map_or(1, |u| u.handle));
        unsafe { *out_user = std::ptr::without_provenance_mut::<c_void>(h as usize) };
    }
    0
}

unsafe extern "system" fn xuser_get_id(user: *mut c_void, out_xuid: *mut u64) -> i32 {
    if !out_xuid.is_null() {
        let h = user as usize as u64;
        let xuid = with_gdk(|g| {
            g.users
                .get(h)
                .or_else(|| g.users.get(1))
                .map_or(0x0009_0000_0000_0001, |u| u.xuid)
        });
        unsafe { *out_xuid = xuid };
    }
    0
}

unsafe extern "system" fn xgame_save_initialize_provider_async(
    _user: *mut c_void,
    _scid: *const u8,
    _sync_on_demand: u8,
    async_block: *mut c_void,
) -> i32 {
    with_gdk(|g| {
        let _ = &g.saves;
    });
    crate::gdk_services::begin(async_block);
    complete_async(async_block, 0, Vec::new());
    0
}

unsafe extern "system" fn xgame_save_initialize_provider_result(
    _async_block: *mut c_void,
    out_provider: *mut *mut c_void,
) -> i32 {
    if !out_provider.is_null() {
        unsafe { *out_provider = std::ptr::dangling_mut::<c_void>() };
    }
    0
}

unsafe extern "system" fn xpackage_get_current_process_package_identifier(
    buf_size: usize,
    buf: *mut u8,
) -> i32 {
    let id = b"StrataTitle_1.0.0.0_x64__strata\0";
    if !buf.is_null() && buf_size >= id.len() {
        unsafe { std::ptr::copy_nonoverlapping(id.as_ptr(), buf, id.len()) };
    }
    0
}

unsafe extern "system" fn xstore_create_context(
    _user: *mut c_void,
    out_ctx: *mut *mut c_void,
) -> i32 {
    if !out_ctx.is_null() {
        unsafe { *out_ctx = std::ptr::null_mut() };
    }
    crate::os_thunks::STORE_OFFLINE
}

// ============================================================================
// IGameInput / IGameInputReading / IGameInputDevice COM Objects (GameInput.dll)
// ============================================================================
//
// Slot orders follow the public `GameInput.h` (v0) interfaces.

const GAMEINPUT_E_READING_NOT_FOUND: i32 = 0x838A_0003u32 as i32;

#[repr(C)]
pub struct ComGameInputReading {
    pub vtable: *const [ComSlot; 25],
    pub ref_count: AtomicU32,
    pub reading: crate::gameinput::InputReading,
}

unsafe extern "system" fn gir_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8000_4002u32 as i32;
    }
    unsafe {
        gir_add_ref(this);
        *out = this;
    }
    0
}

unsafe extern "system" fn gir_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComGameInputReading) };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn gir_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComGameInputReading) };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut ComGameInputReading)) };
        0
    } else {
        prev - 1
    }
}

fn gir<'a>(this: *mut c_void) -> &'a crate::gameinput::InputReading {
    // SAFETY: called from this reading's own vtable.
    unsafe { &(*(this as *const ComGameInputReading)).reading }
}

unsafe extern "system" fn gir_get_input_kind(this: *mut c_void) -> u32 {
    gir(this).kind
}

unsafe extern "system" fn gir_get_sequence_number(this: *mut c_void, _kind: u32) -> u64 {
    gir(this).id
}

unsafe extern "system" fn gir_get_timestamp(this: *mut c_void) -> u64 {
    gir(this).timestamp_us
}

/// The device that produced the reading (the gamepad or the host keyboard
/// and mouse); null for a reading from no device Strata exposes.
unsafe extern "system" fn gir_get_device(this: *mut c_void, out: *mut *mut c_void) {
    if !out.is_null() {
        let device = game_input_device_for(gir(this).device_id).unwrap_or(std::ptr::null_mut());
        unsafe { *out = device };
    }
}

unsafe extern "system" fn gir_zero_u32(_this: *mut c_void) -> u32 {
    0
}

unsafe extern "system" fn gir_false(_this: *mut c_void) -> u8 {
    0
}

unsafe extern "system" fn gir_get_raw_report(_this: *mut c_void, out: *mut *mut c_void) -> u8 {
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    0
}

unsafe extern "system" fn gir_get_key_count(this: *mut c_void) -> u32 {
    gir(this).keys_down.len() as u32
}

/// `GetKeyState(count, GameInputKeyState*)`: scan code, code point, virtual
/// key, dead-key flag (12 bytes each).
unsafe extern "system" fn gir_get_key_state(
    this: *mut c_void,
    count: u32,
    out: *mut [u32; 3],
) -> u32 {
    if out.is_null() {
        return 0;
    }
    let keys = &gir(this).keys_down;
    let n = keys.len().min(count as usize);
    for (i, &vk) in keys.iter().take(n).enumerate() {
        let scan = unsafe { MapVirtualKeyW(u32::from(vk), 0) };
        unsafe { *out.add(i) = [scan, 0, u32::from(vk)] };
    }
    n as u32
}

unsafe extern "system" fn gir_get_mouse_state(
    this: *mut c_void,
    out: *mut crate::gameinput::MouseState,
) -> u8 {
    let r = gir(this);
    if out.is_null() || r.kind & crate::gameinput::GAME_INPUT_KIND_MOUSE == 0 {
        return 0;
    }
    unsafe { *out = r.mouse };
    1
}

unsafe extern "system" fn gir_get_gamepad_state(
    this: *mut c_void,
    out_state: *mut crate::gameinput::GamepadState,
) -> u8 {
    let r = gir(this);
    if out_state.is_null() || r.kind & crate::gameinput::GAME_INPUT_KIND_GAMEPAD == 0 {
        return 0;
    }
    unsafe { *out_state = r.gamepad };
    1
}

/// Maps `GameInputGamepadButtons` onto `GameInputUiNavigationButtons`. Only
/// the unambiguous controls are mapped: menu, view, A (accept), B (cancel)
/// and the d-pad. The two enums do not share bit positions past B.
fn ui_navigation_from_gamepad(buttons: u32) -> u32 {
    use crate::gameinput::*;
    const MAP: [(u32, u32); 8] = [
        (BTN_MENU, 0x01),       // Menu
        (BTN_VIEW, 0x02),       // View
        (BTN_A, 0x04),          // Accept
        (BTN_B, 0x08),          // Cancel
        (BTN_DPAD_UP, 0x10),    // Up
        (BTN_DPAD_DOWN, 0x20),  // Down
        (BTN_DPAD_LEFT, 0x40),  // Left
        (BTN_DPAD_RIGHT, 0x80), // Right
    ];
    MAP.iter()
        .filter(|&&(pad, _)| buttons & pad != 0)
        .fold(0, |acc, &(_, nav)| acc | nav)
}

/// `GetUiNavigationState(GameInputUiNavigationState*)`, derived from the
/// gamepad state of a gamepad reading.
unsafe extern "system" fn gir_get_ui_navigation_state(this: *mut c_void, out: *mut u32) -> u8 {
    let r = gir(this);
    if out.is_null() || r.kind & crate::gameinput::GAME_INPUT_KIND_GAMEPAD == 0 {
        return 0;
    }
    unsafe { *out = ui_navigation_from_gamepad(r.gamepad.buttons) };
    1
}

static GAME_INPUT_READING_VTABLE: [ComSlot; 25] = [
    ComSlot(gir_qi as *const ()),                      // 0 QueryInterface
    ComSlot(gir_add_ref as *const ()),                 // 1 AddRef
    ComSlot(gir_release as *const ()),                 // 2 Release
    ComSlot(gir_get_input_kind as *const ()),          // 3 GetInputKind
    ComSlot(gir_get_sequence_number as *const ()),     // 4 GetSequenceNumber
    ComSlot(gir_get_timestamp as *const ()),           // 5 GetTimestamp
    ComSlot(gir_get_device as *const ()),              // 6 GetDevice
    ComSlot(gir_get_raw_report as *const ()),          // 7 GetRawReport
    ComSlot(gir_zero_u32 as *const ()),                // 8 GetControllerAxisCount
    ComSlot(gir_zero_u32 as *const ()),                // 9 GetControllerAxisState
    ComSlot(gir_zero_u32 as *const ()),                // 10 GetControllerButtonCount
    ComSlot(gir_zero_u32 as *const ()),                // 11 GetControllerButtonState
    ComSlot(gir_zero_u32 as *const ()),                // 12 GetControllerSwitchCount
    ComSlot(gir_zero_u32 as *const ()),                // 13 GetControllerSwitchState
    ComSlot(gir_get_key_count as *const ()),           // 14 GetKeyCount
    ComSlot(gir_get_key_state as *const ()),           // 15 GetKeyState
    ComSlot(gir_get_mouse_state as *const ()),         // 16 GetMouseState
    ComSlot(gir_zero_u32 as *const ()),                // 17 GetTouchCount
    ComSlot(gir_zero_u32 as *const ()),                // 18 GetTouchState
    ComSlot(gir_false as *const ()),                   // 19 GetMotionState
    ComSlot(gir_false as *const ()),                   // 20 GetArcadeStickState
    ComSlot(gir_false as *const ()),                   // 21 GetFlightStickState
    ComSlot(gir_get_gamepad_state as *const ()),       // 22 GetGamepadState
    ComSlot(gir_false as *const ()),                   // 23 GetRacingWheelState
    ComSlot(gir_get_ui_navigation_state as *const ()), // 24 GetUiNavigationState
];

fn new_reading(r: crate::gameinput::InputReading) -> *mut c_void {
    Box::into_raw(Box::new(ComGameInputReading {
        vtable: &GAME_INPUT_READING_VTABLE,
        ref_count: AtomicU32::new(1),
        reading: r,
    })) as *mut c_void
}

/// A device Strata exposes (process-lifetime objects: the gamepad, device
/// id 1, and the host keyboard and mouse, device id 2).
#[repr(C)]
pub struct ComGameInputDevice {
    pub vtable: *const [ComSlot; 22],
    /// `GameInputDeviceInfo` (zero beyond the fields set: no optional tables).
    pub info: [u8; 512],
    /// The `GameInputManager` device id whose readings this device owns.
    pub device_id: u32,
}

// SAFETY: immutable after creation.
unsafe impl Sync for ComGameInputDevice {}
unsafe impl Send for ComGameInputDevice {}

unsafe extern "system" fn gid_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8000_4002u32 as i32;
    }
    unsafe { *out = this };
    0
}

unsafe extern "system" fn gid_ref(_this: *mut c_void) -> u32 {
    1
}

unsafe extern "system" fn gid_get_device_info(this: *mut c_void) -> *const u8 {
    unsafe { (*(this as *const ComGameInputDevice)).info.as_ptr() }
}

/// Strata's devices never disconnect: connected with input enabled.
const GAME_INPUT_DEVICE_STATUS: u32 =
    crate::gameinput::DEVICE_STATUS_CONNECTED | crate::gameinput::DEVICE_STATUS_INPUT_ENABLED;

unsafe extern "system" fn gid_get_device_status(_this: *mut c_void) -> u32 {
    GAME_INPUT_DEVICE_STATUS
}

/// `GetBatteryState(GameInputBatteryState*)`: four floats and a status,
/// 20 bytes. Status 0 is `GameInputBatteryNotPresent` (wired).
unsafe extern "system" fn gid_get_battery_state(_this: *mut c_void, out: *mut [u32; 5]) {
    if !out.is_null() {
        unsafe { *out = [0; 5] };
    }
}

unsafe extern "system" fn gid_set_rumble_state(this: *mut c_void, params: *const [f32; 4]) {
    // Only the gamepad has rumble motors.
    if unsafe { (*(this as *const ComGameInputDevice)).device_id } != GAMEPAD_DEVICE_ID {
        return;
    }
    let p = if params.is_null() {
        [0.0; 4]
    } else {
        unsafe { *params }
    };
    with_gdk(|g| g.gameinput.set_rumble(p[0], p[1], p[2], p[3]));
}

unsafe extern "system" fn gid_unsupported(_this: *mut c_void) -> i32 {
    0x8000_4001u32 as i32 // E_NOTIMPL
}

unsafe extern "system" fn gid_void(_this: *mut c_void) {}

static GAME_INPUT_DEVICE_VTABLE: [ComSlot; 22] = [
    ComSlot(gid_qi as *const ()),                // 0 QueryInterface
    ComSlot(gid_ref as *const ()),               // 1 AddRef
    ComSlot(gid_ref as *const ()),               // 2 Release
    ComSlot(gid_get_device_info as *const ()),   // 3 GetDeviceInfo
    ComSlot(gid_get_device_status as *const ()), // 4 GetDeviceStatus
    ComSlot(gid_get_battery_state as *const ()), // 5 GetBatteryState
    ComSlot(gid_unsupported as *const ()),       // 6 CreateForceFeedbackEffect
    ComSlot(gir_false as *const ()),             // 7 IsForceFeedbackMotorPoweredOn
    ComSlot(gid_void as *const ()),              // 8 SetForceFeedbackMotorGain
    ComSlot(gid_unsupported as *const ()),       // 9 SetHapticMotorState
    ComSlot(gid_set_rumble_state as *const ()),  // 10 SetRumbleState
    ComSlot(gid_void as *const ()),              // 11 SetInputSynchronizationState
    ComSlot(gid_void as *const ()),              // 12 SendInputSynchronizationHint
    ComSlot(gid_void as *const ()),              // 13 PowerOff
    ComSlot(gid_unsupported as *const ()),       // 14 CreateRawDeviceReport
    ComSlot(gid_unsupported as *const ()),       // 15 GetRawDeviceFeature
    ComSlot(gid_unsupported as *const ()),       // 16 SetRawDeviceFeature
    ComSlot(gid_unsupported as *const ()),       // 17 SendRawDeviceOutput
    ComSlot(gid_unsupported as *const ()),       // 18 SendRawDeviceOutputWithResponse
    ComSlot(gid_unsupported as *const ()),       // 19 ExecuteRawDeviceIoControl
    ComSlot(gir_false as *const ()),             // 20 AcquireExclusiveRawDeviceAccess
    ComSlot(gid_void as *const ()),              // 21 ReleaseExclusiveRawDeviceAccess
];

const GAMEPAD_DEVICE_ID: u32 = 1;
const KEYBOARD_MOUSE_DEVICE_ID: u32 = 2;
/// `sizeof(GameInputDeviceInfo)` in the public v0 header.
const GAME_INPUT_DEVICE_INFO_SIZE: u32 = 320;
/// `APP_LOCAL_DEVICE_ID` values (32 bytes) of the exposed devices.
const GAMEPAD_APP_LOCAL_ID: [u8; 32] = *b"Strata GameInput gamepad 0      ";
const KEYBOARD_MOUSE_APP_LOCAL_ID: [u8; 32] = *b"Strata GameInput keyboard+mouse ";

/// Field offsets of the v0 `GameInputDeviceInfo` header (agreeing with the
/// public `GameInput.h` layout: deviceId at 32, deviceFamily at 96).
mod device_info_offsets {
    pub const INFO_SIZE: usize = 0;
    pub const VENDOR_ID: usize = 4;
    pub const PRODUCT_ID: usize = 6;
    pub const USAGE_PAGE: usize = 12;
    pub const USAGE_ID: usize = 14;
    pub const DEVICE_ID: usize = 32;
    pub const DEVICE_ROOT_ID: usize = 64;
    pub const DEVICE_FAMILY: usize = 96;
    pub const CAPABILITIES: usize = 100;
    pub const SUPPORTED_INPUT: usize = 104;
    pub const SUPPORTED_RUMBLE_MOTORS: usize = 108;
}

fn device_info(
    vendor: u16,
    product: u16,
    usage: (u16, u16),
    id: &[u8; 32],
    family: i32,
    supported_input: u32,
    rumble_motors: u32,
) -> [u8; 512] {
    use device_info_offsets::*;
    let mut info = [0u8; 512];
    info[INFO_SIZE..INFO_SIZE + 4].copy_from_slice(&GAME_INPUT_DEVICE_INFO_SIZE.to_le_bytes());
    info[VENDOR_ID..VENDOR_ID + 2].copy_from_slice(&vendor.to_le_bytes());
    info[PRODUCT_ID..PRODUCT_ID + 2].copy_from_slice(&product.to_le_bytes());
    info[USAGE_PAGE..USAGE_PAGE + 2].copy_from_slice(&usage.0.to_le_bytes());
    info[USAGE_ID..USAGE_ID + 2].copy_from_slice(&usage.1.to_le_bytes());
    info[DEVICE_ID..DEVICE_ID + 32].copy_from_slice(id);
    info[DEVICE_ROOT_ID..DEVICE_ROOT_ID + 32].copy_from_slice(id);
    info[DEVICE_FAMILY..DEVICE_FAMILY + 4].copy_from_slice(&family.to_le_bytes());
    info[CAPABILITIES..CAPABILITIES + 4].copy_from_slice(&0u32.to_le_bytes());
    info[SUPPORTED_INPUT..SUPPORTED_INPUT + 4].copy_from_slice(&supported_input.to_le_bytes());
    info[SUPPORTED_RUMBLE_MOTORS..SUPPORTED_RUMBLE_MOTORS + 4]
        .copy_from_slice(&rumble_motors.to_le_bytes());
    info
}

/// The exposed device objects, indexed by `GameInputManager` device id - 1.
fn game_input_devices() -> &'static [ComGameInputDevice; 2] {
    use crate::gameinput::{
        GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD, GAME_INPUT_KIND_MOUSE,
        GAME_INPUT_KIND_UI_NAVIGATION,
    };
    static DEVS: std::sync::OnceLock<[ComGameInputDevice; 2]> = std::sync::OnceLock::new();
    DEVS.get_or_init(|| {
        [
            // Xbox controller VID/PID, HID gamepad usage, GameInputFamilyXboxOne,
            // gamepad + UI navigation input, all four rumble motors.
            ComGameInputDevice {
                vtable: &GAME_INPUT_DEVICE_VTABLE,
                info: device_info(
                    0x045E,
                    0x0B12,
                    (0x01, 0x05),
                    &GAMEPAD_APP_LOCAL_ID,
                    1,
                    GAME_INPUT_KIND_GAMEPAD | GAME_INPUT_KIND_UI_NAVIGATION,
                    0xF,
                ),
                device_id: GAMEPAD_DEVICE_ID,
            },
            // Host keyboard and mouse: GameInputFamilyHid, keyboard usage, no rumble.
            ComGameInputDevice {
                vtable: &GAME_INPUT_DEVICE_VTABLE,
                info: device_info(
                    0,
                    0,
                    (0x01, 0x06),
                    &KEYBOARD_MOUSE_APP_LOCAL_ID,
                    3,
                    GAME_INPUT_KIND_KEYBOARD | GAME_INPUT_KIND_MOUSE,
                    0,
                ),
                device_id: KEYBOARD_MOUSE_DEVICE_ID,
            },
        ]
    })
}

fn device_ptr(d: &'static ComGameInputDevice) -> *mut c_void {
    d as *const ComGameInputDevice as *mut c_void
}

/// The gamepad device object.
#[cfg(test)]
fn game_input_device() -> *mut c_void {
    device_ptr(&game_input_devices()[0])
}

/// The device object for a `GameInputManager` device id.
fn game_input_device_for(device_id: u32) -> Option<*mut c_void> {
    game_input_devices()
        .iter()
        .find(|d| d.device_id == device_id)
        .map(device_ptr)
}

/// The device id of one of Strata's device objects. Compares addresses only:
/// a caller-supplied pointer is never dereferenced.
fn game_input_device_id(device: *mut c_void) -> Option<u32> {
    game_input_devices()
        .iter()
        .find(|d| device_ptr(d) == device)
        .map(|d| d.device_id)
}

/// Supported input kinds of a device object (from its info block).
fn game_input_device_kinds(d: &ComGameInputDevice) -> u32 {
    use device_info_offsets::SUPPORTED_INPUT;
    u32::from_le_bytes(
        d.info[SUPPORTED_INPUT..SUPPORTED_INPUT + 4]
            .try_into()
            .unwrap(),
    )
}

#[repr(C)]
pub struct ComGameInput {
    pub vtable: *const [ComSlot; 22],
    pub ref_count: AtomicU32,
}

unsafe extern "system" fn gi_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8000_4002u32 as i32;
    }
    unsafe {
        gi_add_ref(this);
        *out = this;
    }
    0
}

unsafe extern "system" fn gi_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComGameInput) };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn gi_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const ComGameInput) };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this as *mut ComGameInput)) };
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn gi_get_current_timestamp(_this: *mut c_void) -> u64 {
    with_gdk(|g| g.gameinput.current_timestamp_us())
}

fn hand_out_reading(r: Option<crate::gameinput::InputReading>, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    match r {
        Some(r) => {
            unsafe { *out = new_reading(r) };
            0
        }
        None => {
            unsafe { *out = std::ptr::null_mut() };
            GAMEINPUT_E_READING_NOT_FOUND
        }
    }
}

// Readings can be filtered by one of Strata's device objects (null: any
// device). Other pointers name no device Strata created; reject them rather
// than returning readings for an unrelated device. A caller-supplied device
// pointer is compared, never dereferenced.
unsafe fn validate_reading_filter(
    device: *mut c_void,
    out: *mut *mut c_void,
) -> Result<Option<u32>, i32> {
    if out.is_null() {
        return Err(0x8007_0057u32 as i32);
    }
    unsafe { *out = std::ptr::null_mut() };
    if device.is_null() {
        return Ok(None);
    }
    game_input_device_id(device)
        .map(Some)
        .ok_or(0x8000_4001u32 as i32)
}

fn trace_gi() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::envx::var_os("STRATA_TRACE_GDK").is_some_and(|v| v != "0"))
}

fn trace_gi_reading(
    api: &str,
    input_kind: u32,
    filter: Option<u32>,
    reading: Option<&crate::gameinput::InputReading>,
) {
    if !trace_gi() {
        return;
    }
    static INITIAL_LOGS: AtomicU32 = AtomicU32::new(0);
    static ACTIVE_LOGS: AtomicU32 = AtomicU32::new(0);
    let active = reading.is_some_and(|r| r.gamepad.buttons != 0 || !r.keys_down.is_empty());
    // A gamepad's button mask changing is always worth a line (the keyboard
    // readings would otherwise use up the active budget first).
    static CALLS_PAD: AtomicU32 = AtomicU32::new(0);
    static CALLS_OTHER: AtomicU32 = AtomicU32::new(0);
    let n = if input_kind & 0x4_0000 != 0 {
        &CALLS_PAD
    } else {
        &CALLS_OTHER
    }
    .fetch_add(1, Ordering::Relaxed)
        + 1;
    if n % 600 == 0 {
        eprintln!(
            "[strata] TRACE_GI counts {api} kind=0x{input_kind:x}: {n} calls (pad {} / other {})",
            CALLS_PAD.load(Ordering::Relaxed),
            CALLS_OTHER.load(Ordering::Relaxed)
        );
    }
    static LAST_PAD_BUTTONS: AtomicU32 = AtomicU32::new(0);
    let pad_change = input_kind & 0x4_0000 != 0
        && reading.is_some_and(|r| {
            LAST_PAD_BUTTONS.swap(r.gamepad.buttons, Ordering::Relaxed) != r.gamepad.buttons
        });
    let should_log = if pad_change {
        true
    } else if active {
        ACTIVE_LOGS.fetch_add(1, Ordering::Relaxed) < 20
    } else {
        INITIAL_LOGS.fetch_add(1, Ordering::Relaxed) < 5
    };
    if should_log {
        let frame = frame_counts().0;
        match reading {
            Some(r) => eprintln!(
                "[strata] TRACE_GI {api} frame={frame} kind=0x{input_kind:x} filter={filter:?} id={} dev={} btns=0x{:x} keys={:?}",
                r.id, r.device_id, r.gamepad.buttons, r.keys_down
            ),
            None => eprintln!(
                "[strata] TRACE_GI {api} frame={frame} kind=0x{input_kind:x} filter={filter:?} -> READING_NOT_FOUND"
            ),
        }
    }
}

unsafe extern "system" fn gi_get_current_reading(
    _this: *mut c_void,
    input_kind: u32,
    device: *mut c_void,
    out_reading: *mut *mut c_void,
) -> i32 {
    let filter = match unsafe { validate_reading_filter(device, out_reading) } {
        Ok(filter) => filter,
        Err(hr) => return hr,
    };
    let (reading, pending_cbs) = with_gdk(|g| {
        let cbs = g.gameinput.poll_host_deferred();
        let r = g
            .gameinput
            .get_current_reading_for_device(input_kind, filter)
            .cloned();
        (r, cbs)
    });
    for (cb, r) in pending_cbs {
        cb(&r);
    }
    trace_gi_reading("GetCurrentReading", input_kind, filter, reading.as_ref());
    hand_out_reading(reading, out_reading)
}

unsafe extern "system" fn gi_get_next_reading(
    _this: *mut c_void,
    reference: *mut c_void,
    input_kind: u32,
    device: *mut c_void,
    out_reading: *mut *mut c_void,
) -> i32 {
    let filter = match unsafe { validate_reading_filter(device, out_reading) } {
        Ok(filter) => filter,
        Err(hr) => return hr,
    };
    if reference.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let after = gir(reference).id;
    let (reading, pending_cbs) = with_gdk(|g| {
        let cbs = g.gameinput.poll_host_deferred();
        let r = g
            .gameinput
            .get_next_reading_for_device(after, input_kind, filter)
            .cloned();
        (r, cbs)
    });
    for (cb, r) in pending_cbs {
        cb(&r);
    }
    trace_gi_reading("GetNextReading", input_kind, filter, reading.as_ref());
    hand_out_reading(reading, out_reading)
}

unsafe extern "system" fn gi_get_previous_reading(
    _this: *mut c_void,
    reference: *mut c_void,
    input_kind: u32,
    device: *mut c_void,
    out_reading: *mut *mut c_void,
) -> i32 {
    let filter = match unsafe { validate_reading_filter(device, out_reading) } {
        Ok(filter) => filter,
        Err(hr) => return hr,
    };
    if reference.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let before = gir(reference).id;
    let reading = with_gdk(|g| {
        g.gameinput
            .get_previous_reading_for_device(before, input_kind, filter)
            .cloned()
    });
    hand_out_reading(reading, out_reading)
}

unsafe extern "system" fn gi_get_temporal_reading(
    _this: *mut c_void,
    timestamp: u64,
    device: *mut c_void,
    out_reading: *mut *mut c_void,
) -> i32 {
    let filter = match unsafe { validate_reading_filter(device, out_reading) } {
        Ok(filter) => filter,
        Err(hr) => return hr,
    };
    let reading = with_gdk(|g| {
        g.gameinput
            .get_temporal_reading_for_device(timestamp, filter)
            .cloned()
    });
    hand_out_reading(reading, out_reading)
}

/// `RegisterReadingCallback`: validates arguments and registers a reading
/// callback token with `GI_CALLBACKS` and `GameInputSubsystem`.
unsafe extern "system" fn gi_register_reading_callback(
    _this: *mut c_void,
    device: *mut c_void,
    kind: u32,
    threshold: f32,
    context: *mut c_void,
    callback: *const c_void,
    token: *mut u64,
) -> i32 {
    if !token.is_null() {
        unsafe { *token = 0 };
    }
    if callback.is_null() || !threshold.is_finite() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    let device_filter = if device.is_null() {
        None
    } else {
        match game_input_device_id(device) {
            Some(id) => Some(id),
            None => return 0x8000_4001u32 as i32,
        }
    };
    let t = gi_register_callback_token();
    let ctx_addr = context as usize;
    let cb_addr = callback as usize;
    let gi_tok = with_gdk(|g| {
        g.gameinput.register_reading_callback(
            device_filter,
            kind,
            std::sync::Arc::new(move |reading: &crate::gameinput::InputReading| {
                gi_invoke_callback(t, || {
                    let mut reading_ptr: *mut c_void = std::ptr::null_mut();
                    if hand_out_reading(Some(reading.clone()), &mut reading_ptr) == 0
                        && !reading_ptr.is_null()
                    {
                        type GameInputReadingCallback =
                            unsafe extern "system" fn(u64, *mut c_void, *mut c_void, u8);
                        // SAFETY: `cb_addr` is a non-null guest `GameInputReadingCallback`.
                        let cb: GameInputReadingCallback = unsafe { std::mem::transmute(cb_addr) };
                        unsafe {
                            cb(t, ctx_addr as *mut c_void, reading_ptr, 0);
                            gir_release(reading_ptr);
                        }
                    }
                });
            }),
        )
    });
    if let Some(e) = gi_callbacks().entries.iter_mut().find(|e| e.token == t) {
        e.reading_cb_token = Some(gi_tok);
    }
    if !token.is_null() {
        unsafe { *token = t };
    }
    0
}

/// `GameInputDeviceCallback(token, context, device, timestamp, currentStatus,
/// previousStatus)`.
type GameInputDeviceCallback =
    unsafe extern "system" fn(u64, *mut c_void, *mut c_void, u64, u32, u32);

/// `GAMEINPUT_CURRENT_CALLBACK_TOKEN_VALUE`: the callback running on this thread.
const GAMEINPUT_CURRENT_CALLBACK_TOKEN: u64 = u64::MAX;
const GAMEINPUT_E_DEVICE_NOT_FOUND: i32 = 0x838A_0002u32 as i32;
/// `GameInputEnumerationKind`: none, asynchronous, blocking.
const GAMEINPUT_MAX_ENUMERATION_KIND: u32 = 2;

struct GiCallbackEntry {
    token: u64,
    /// `StopCallback` / a pending `UnregisterCallback`: no further invocations.
    stopped: bool,
    /// Invocations currently running (on any thread).
    in_flight: u32,
    /// Associated `GameInput::reading_callbacks` token, if this is a reading callback.
    reading_cb_token: Option<u64>,
}

struct GiCallbackRegistry {
    entries: Vec<GiCallbackEntry>,
    next_token: u64,
}

/// Device callback registrations. Callbacks are only ever invoked by the
/// registration's enumeration (Strata's devices never connect or
/// disconnect later), but in-flight tracking keeps `UnregisterCallback`
/// from returning while another thread is still inside a callback.
static GI_CALLBACKS: Mutex<GiCallbackRegistry> = Mutex::new(GiCallbackRegistry {
    entries: Vec::new(),
    next_token: 1,
});
static GI_CALLBACKS_IDLE: std::sync::Condvar = std::sync::Condvar::new();

thread_local! {
    /// The callback token this thread is currently running (0: none).
    static GI_CURRENT_CALLBACK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn gi_callbacks() -> std::sync::MutexGuard<'static, GiCallbackRegistry> {
    GI_CALLBACKS.lock().unwrap_or_else(|e| e.into_inner())
}

fn gi_register_callback_token() -> u64 {
    let mut reg = gi_callbacks();
    let token = reg.next_token;
    // Never hand out 0 (invalid) or the "current callback" sentinel.
    reg.next_token = match token.wrapping_add(1) {
        0 | GAMEINPUT_CURRENT_CALLBACK_TOKEN => 1,
        next => next,
    };
    reg.entries.push(GiCallbackEntry {
        token,
        stopped: false,
        in_flight: 0,
        reading_cb_token: None,
    });
    token
}

fn gi_resolve_token(token: u64) -> Option<u64> {
    match token {
        0 => None,
        GAMEINPUT_CURRENT_CALLBACK_TOKEN => {
            Some(GI_CURRENT_CALLBACK.with(|c| c.get())).filter(|&t| t != 0)
        }
        t => Some(t),
    }
}

/// Runs `f` as one invocation of callback `token`, unless it was stopped or
/// unregistered. Returns whether `f` ran.
fn gi_invoke_callback(token: u64, f: impl FnOnce()) -> bool {
    {
        let mut reg = gi_callbacks();
        let Some(e) = reg.entries.iter_mut().find(|e| e.token == token) else {
            return false;
        };
        if e.stopped {
            return false;
        }
        e.in_flight += 1;
    }
    let outer = GI_CURRENT_CALLBACK.with(|c| c.replace(token));
    f();
    GI_CURRENT_CALLBACK.with(|c| c.set(outer));
    let mut reg = gi_callbacks();
    if let Some(e) = reg.entries.iter_mut().find(|e| e.token == token) {
        e.in_flight -= 1;
    }
    GI_CALLBACKS_IDLE.notify_all();
    true
}

/// Reports every device matching the filters as connected, as a
/// registration's initial enumeration does.
unsafe fn gi_enumerate_devices(
    token: u64,
    device_filter: Option<u32>,
    kind: u32,
    status_filter: u32,
    context: *mut c_void,
    callback: GameInputDeviceCallback,
) {
    let timestamp = with_gdk(|g| g.gameinput.current_timestamp_us());
    for d in game_input_devices() {
        if device_filter.is_some_and(|id| id != d.device_id)
            || kind & game_input_device_kinds(d) == 0
            || status_filter & GAME_INPUT_DEVICE_STATUS == 0
        {
            continue;
        }
        let device = device_ptr(d);
        let ran = gi_invoke_callback(token, || unsafe {
            callback(
                token,
                context,
                device,
                timestamp,
                GAME_INPUT_DEVICE_STATUS,
                0,
            )
        });
        if !ran {
            break; // stopped or unregistered from inside the callback
        }
    }
}

/// `RegisterDeviceCallback(device, kind, statusFilter, enumerationKind,
/// context, callback, token)`.
///
/// Strata's devices (the gamepad and the host keyboard and mouse) are always
/// connected, so a registration only ever delivers its initial enumeration:
/// each device matching the device, kind and status filters is reported once
/// as connected (previous status: none). Both blocking and asynchronous
/// enumeration deliver on the calling thread before this returns, after the
/// token has been written; no later connect/disconnect events exist.
unsafe extern "system" fn gi_register_device_callback(
    _this: *mut c_void,
    device: *mut c_void,
    kind: u32,
    status_filter: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: *const c_void,
    token: *mut u64,
) -> i32 {
    if !token.is_null() {
        unsafe { *token = 0 };
    }
    if callback.is_null() || enumeration > GAMEINPUT_MAX_ENUMERATION_KIND {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    let device_filter = if device.is_null() {
        None
    } else {
        match game_input_device_id(device) {
            Some(id) => Some(id),
            // Not a device Strata created (aggregate devices are unsupported).
            None => return 0x8000_4001u32 as i32,
        }
    };
    // SAFETY: the guest passed a `GameInputDeviceCallback`.
    let callback: GameInputDeviceCallback = unsafe { std::mem::transmute(callback) };
    if trace_gi() {
        eprintln!(
            "[strata] TRACE_GI RegisterDeviceCallback kind=0x{kind:x} status=0x{status_filter:x} enum={enumeration}"
        );
    }
    let t = gi_register_callback_token();
    if !token.is_null() {
        unsafe { *token = t };
    }
    if enumeration == 1 {
        // GameInputAsyncEnumeration: dispatch on a background thread so the
        // caller's locks cannot deadlock on re-entrant callback invocation.
        let ctx_addr = context as usize;
        let _ = std::thread::Builder::new()
            .name("strata-gi-enum".into())
            .spawn(move || unsafe {
                gi_enumerate_devices(
                    t,
                    device_filter,
                    kind,
                    status_filter,
                    ctx_addr as *mut c_void,
                    callback,
                );
            });
    } else if enumeration != 0 {
        unsafe { gi_enumerate_devices(t, device_filter, kind, status_filter, context, callback) };
    }
    0
}

/// Slot 10: `RegisterGuideButtonCallback(device, context, callback, token)`
/// in v0, `RegisterSystemButtonCallback(device, buttons, context, callback,
/// token)` in later GameInput versions. The token's argument position
/// depends on the version, so it is not written; unsupported either way.
unsafe extern "system" fn gi_register_system_button_callback(_this: *mut c_void) -> i32 {
    0x8000_4001u32 as i32 // E_NOTIMPL
}

/// `RegisterKeyboardLayoutCallback(device, context, callback, token)`:
/// keyboard layout changes are not reported.
unsafe extern "system" fn gi_register_keyboard_layout_callback(
    _this: *mut c_void,
    _device: *mut c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    token: *mut u64,
) -> i32 {
    if !token.is_null() {
        unsafe { *token = 0 };
    }
    0x8000_4001u32 as i32 // E_NOTIMPL
}

/// `StopCallback(token)`: no further invocations; the registration stays
/// until `UnregisterCallback`.
unsafe extern "system" fn gi_stop_callback(_this: *mut c_void, token: u64) {
    let Some(token) = gi_resolve_token(token) else {
        return;
    };
    let reading_tok = {
        let mut reg = gi_callbacks();
        reg.entries
            .iter_mut()
            .find(|e| e.token == token)
            .and_then(|e| {
                e.stopped = true;
                e.reading_cb_token.take()
            })
    };
    if let Some(gi_tok) = reading_tok {
        with_gdk(|g| {
            g.gameinput.unregister_reading_callback(gi_tok);
        });
    }
}

/// `UnregisterCallback(token, timeoutInMicroseconds)`: stops the callback,
/// waits up to the timeout for invocations running on other threads, then
/// removes it. Returns `false` for unknown tokens and when the wait times
/// out (the callback then stays stopped and registered).
unsafe extern "system" fn gi_unregister_callback(
    _this: *mut c_void,
    token: u64,
    timeout_us: u64,
) -> u8 {
    let Some(token) = gi_resolve_token(token) else {
        return 0;
    };
    // An invocation on this thread (unregistering from inside the callback)
    // cannot finish while we wait for it.
    let own = GI_CURRENT_CALLBACK.with(|c| c.get()) == token;
    let deadline =
        std::time::Instant::now().checked_add(std::time::Duration::from_micros(timeout_us));
    let mut reg = gi_callbacks();
    loop {
        let Some(i) = reg.entries.iter().position(|e| e.token == token) else {
            return 0;
        };
        reg.entries[i].stopped = true;
        if reg.entries[i].in_flight <= u32::from(own) {
            let reading_tok = reg.entries.remove(i).reading_cb_token;
            drop(reg);
            if let Some(gi_tok) = reading_tok {
                with_gdk(|g| {
                    g.gameinput.unregister_reading_callback(gi_tok);
                });
            }
            return 1;
        }
        let remaining = match deadline {
            None => std::time::Duration::MAX,
            Some(d) => match d.checked_duration_since(std::time::Instant::now()) {
                Some(r) if !r.is_zero() => r,
                _ => return 0,
            },
        };
        reg = GI_CALLBACKS_IDLE
            .wait_timeout(reg, remaining)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

unsafe extern "system" fn gi_find_device(
    _this: *mut c_void,
    _id: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    unsafe { *out = std::ptr::null_mut() };
    0x8000_4001u32 as i32 // Lookup by object, platform handle or string is not implemented.
}

/// `FindDeviceFromId(const APP_LOCAL_DEVICE_ID*, IGameInputDevice**)`:
/// matches the 32-byte ids Strata's devices report in their info blocks.
unsafe extern "system" fn gi_find_device_from_id(
    _this: *mut c_void,
    id: *const [u8; 32],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    unsafe { *out = std::ptr::null_mut() };
    if id.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let id = unsafe { id.read_unaligned() };
    use device_info_offsets::DEVICE_ID;
    match game_input_devices()
        .iter()
        .find(|d| d.info[DEVICE_ID..DEVICE_ID + 32] == id)
    {
        Some(d) => {
            unsafe { *out = device_ptr(d) };
            0
        }
        None => GAMEINPUT_E_DEVICE_NOT_FOUND,
    }
}

/// Minimal `IGameInputDispatcher` COM object (`QueryInterface`, `AddRef`,
/// `Release`, `Dispatch`, `OpenWaitHandle`).
#[repr(C)]
struct GameInputDispatcher {
    vtable: *const [ComSlot; 5],
    refs: AtomicU32,
}

unsafe extern "system" fn gi_disp_qi(
    this: *mut c_void,
    _riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8000_4003u32 as i32;
    }
    unsafe {
        *out = this;
        gi_disp_add_ref(this);
    }
    0
}

unsafe extern "system" fn gi_disp_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const GameInputDispatcher) };
    obj.refs.fetch_add(1, Ordering::AcqRel) + 1
}

unsafe extern "system" fn gi_disp_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const GameInputDispatcher) };
    let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unsafe { drop(Box::from_raw(this as *mut GameInputDispatcher)) };
        0
    } else {
        prev.saturating_sub(1)
    }
}

unsafe extern "system" fn gi_disp_dispatch(_this: *mut c_void, _quota_us: u64) -> bool {
    false
}

unsafe extern "system" fn gi_disp_open_wait_handle(
    _this: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    unsafe { *out = std::ptr::null_mut() };
    0x8000_4001u32 as i32
}

static GAME_INPUT_DISPATCHER_VTABLE: [ComSlot; 5] = [
    ComSlot(gi_disp_qi as *const ()),
    ComSlot(gi_disp_add_ref as *const ()),
    ComSlot(gi_disp_release as *const ()),
    ComSlot(gi_disp_dispatch as *const ()),
    ComSlot(gi_disp_open_wait_handle as *const ()),
];

/// `CreateDispatcher(IGameInputDispatcher**)`.
unsafe extern "system" fn gi_create_dispatcher(_this: *mut c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let disp = Box::new(GameInputDispatcher {
        vtable: &GAME_INPUT_DISPATCHER_VTABLE,
        refs: AtomicU32::new(1),
    });
    unsafe { *out = Box::into_raw(disp).cast() };
    0
}

/// `CreateAggregateDevice(GameInputKind, IGameInputDevice**)`: returns the
/// matching virtual device for `kind` (or `GAMEINPUT_E_DEVICE_NOT_FOUND` if
/// `kind == 0`).
unsafe extern "system" fn gi_create_aggregate_device(
    _this: *mut c_void,
    kind: u32,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    unsafe { *out = std::ptr::null_mut() };
    if kind == 0 {
        return GAMEINPUT_E_DEVICE_NOT_FOUND;
    }
    if let Some(d) = game_input_devices().first() {
        unsafe { *out = device_ptr(d) };
        0
    } else {
        GAMEINPUT_E_DEVICE_NOT_FOUND
    }
}

unsafe extern "system" fn gi_set_focus_policy(_this: *mut c_void, _policy: u32) {}

static GAME_INPUT_VTABLE: [ComSlot; 22] = [
    ComSlot(gi_qi as *const ()),                        // 0 QueryInterface
    ComSlot(gi_add_ref as *const ()),                   // 1 AddRef
    ComSlot(gi_release as *const ()),                   // 2 Release
    ComSlot(gi_get_current_timestamp as *const ()),     // 3 GetCurrentTimestamp
    ComSlot(gi_get_current_reading as *const ()),       // 4 GetCurrentReading
    ComSlot(gi_get_next_reading as *const ()),          // 5 GetNextReading
    ComSlot(gi_get_previous_reading as *const ()),      // 6 GetPreviousReading
    ComSlot(gi_get_temporal_reading as *const ()),      // 7 GetTemporalReading
    ComSlot(gi_register_reading_callback as *const ()), // 8 RegisterReadingCallback
    ComSlot(gi_register_device_callback as *const ()),  // 9 RegisterDeviceCallback
    ComSlot(gi_register_system_button_callback as *const ()), // 10 RegisterGuideButtonCallback
    ComSlot(gi_register_keyboard_layout_callback as *const ()), // 11 RegisterKeyboardLayoutCallback
    ComSlot(gi_stop_callback as *const ()),             // 12 StopCallback
    ComSlot(gi_unregister_callback as *const ()),       // 13 UnregisterCallback
    ComSlot(gi_create_dispatcher as *const ()),         // 14 CreateDispatcher
    ComSlot(gi_create_aggregate_device as *const ()),   // 15 CreateAggregateDevice
    ComSlot(gi_find_device_from_id as *const ()),       // 16 FindDeviceFromId
    ComSlot(gi_find_device as *const ()),               // 17 FindDeviceFromObject
    ComSlot(gi_find_device as *const ()),               // 18 FindDeviceFromPlatformHandle
    ComSlot(gi_find_device as *const ()),               // 19 FindDeviceFromPlatformString
    ComSlot(gid_unsupported as *const ()),              // 20 EnableOemDeviceSupport
    ComSlot(gi_set_focus_policy as *const ()),          // 21 SetFocusPolicy
];

#[cfg(windows)]
unsafe extern "system" {
    fn MapVirtualKeyW(code: u32, map_type: u32) -> u32;
}

#[cfg(not(windows))]
unsafe fn MapVirtualKeyW(_code: u32, _map_type: u32) -> u32 {
    0
}

impl ComGameInput {
    pub fn new_boxed() -> *mut Self {
        Box::into_raw(Box::new(Self {
            vtable: &GAME_INPUT_VTABLE,
            ref_count: AtomicU32::new(1),
        }))
    }
}

unsafe extern "system" fn game_input_create(out_game_input: *mut *mut c_void) -> i32 {
    if out_game_input.is_null() {
        return 0x8007_0057u32 as i32;
    }
    if trace_gi() {
        eprintln!("[strata] TRACE_GI GameInputCreate");
    }
    unsafe { *out_game_input = ComGameInput::new_boxed() as *mut c_void };
    0
}

/// Logged fallback stub for unimplemented console functions.
pub unsafe extern "system" fn logged_unimplemented_stub() -> i32 {
    UNIMPLEMENTED_STUB_CALLS.fetch_add(1, Ordering::Relaxed);
    0x8000_4001u32 as i32 // E_NOTIMPL
}

/// Resolve a console HLE import (`dll_name`, `func_name`) to a concrete function pointer.
pub fn resolve_hle(dll_name: &str, func_name: &str) -> Option<usize> {
    let dll = dll_name.to_ascii_lowercase();
    let func_name = if dll == "ws2_32.dll" {
        crate::netoff::winsock_ordinal_name(func_name).unwrap_or(func_name)
    } else {
        func_name
    };
    if let Some(addr) = crate::xdsp::resolve(&dll, func_name) {
        return Some(addr);
    }
    if let Some(addr) = crate::cpu_topology::resolve(&dll, func_name) {
        return Some(addr);
    }
    if let Some(addr) = crate::kernelx_compat::resolve(&dll, func_name) {
        return Some(addr);
    }
    if dll == "xgameruntime.dll"
        && let Some(addr) = crate::gdk_async::resolve(func_name)
            .or_else(|| crate::gdk_save::resolve(func_name))
            .or_else(|| crate::gdk_misc::resolve(func_name))
    {
        return Some(addr);
    }
    if dll == "xnetworking.dll"
        && func_name.starts_with("XNetworking")
        && let Some(addr) = crate::gdk_misc::resolve(func_name)
    {
        return Some(addr);
    }
    if let Some(addr) = crate::mfplat::resolve(&dll, func_name) {
        return Some(addr);
    }
    if crate::netoff::enabled() {
        if let Some(addr) = crate::netoff::resolve(&dll, func_name) {
            return Some(addr);
        }
        // Never fall back to fake Winsock handles when host socket operations
        // are unavailable: the guarded operations above use real host sockets.
        if dll == "ws2_32.dll" {
            return None;
        }
    }
    if let Some(addr) = crate::os_thunks::resolve_os_hle(&dll, func_name) {
        return Some(addr);
    }
    if let Some(addr) = crate::upscaler::resolve_upscaler_hle(&dll, func_name) {
        return Some(addr);
    }
    if let Some(addr) = crate::bvh_builder::resolve_bvh_builder_hle(&dll, func_name) {
        return Some(addr);
    }
    match dll.as_str() {
        "xmem.dll" => Some(match func_name {
            "XMemVirtualAlloc" => xmem_virtual_alloc as *const () as usize,
            "XMemVirtualFree" => xmem_virtual_free as *const () as usize,
            "XMemVirtualProtect" => xmem_virtual_protect as *const () as usize,
            "XMemAlloc" => xmem_alloc as *const () as usize,
            "XMemAllocDefault" => xmem_alloc_default as *const () as usize,
            "XMemFree" => xmem_free as *const () as usize,
            "XMemFreeDefault" => xmem_free_default as *const () as usize,
            "XMemSetAllocationHooks" => xmem_set_allocation_hooks as *const () as usize,
            "XMemIsToolsMemAvailable" => xmem_is_tools_mem_available as *const () as usize,
            "XMemAllocatePhysicalPages" => xmem_allocate_physical_pages as *const () as usize,
            "XMemFreePhysicalPages" => xmem_free_physical_pages as *const () as usize,
            "XMemGetPhysicalPageCount" => xmem_get_physical_page_count as *const () as usize,
            "XMemGetWorkingSetStatistics" => xmem_get_working_set_statistics as *const () as usize,
            "XMemMapPhysicalPages" => xmem_map_physical_pages as *const () as usize,
            "XMemMapPhysicalPagesScatter" => xmem_map_physical_pages_scatter as *const () as usize,
            "XMemUnmapPhysicalPages" => xmem_unmap_physical_pages as *const () as usize,
            "XMemTransferMemory" => xmem_transfer_memory as *const () as usize,
            "XMemCreateWin32Heap" => xmem_create_win32_heap as *const () as usize,
            "XMemGetTitleHeap" => xmem_get_title_heap as *const () as usize,
            "XMemSetWin32HeapName" => xmem_set_win32_heap_name as *const () as usize,
            "XMemGetWin32HeapName" => xmem_get_win32_heap_name as *const () as usize,
            "XMemSetOption" => xmem_set_option as *const () as usize,
            "XMemGetWriteWatch" => xmem_get_write_watch as *const () as usize,
            "XMemResetWriteWatch" => xmem_reset_write_watch as *const () as usize,
            _ => return crate::xmem_query::resolve(func_name),
        }),
        "d3d12_xs.dll" | "d3d12_x.dll" => Some(match func_name {
            "D3D12ConfigureVirtualMemoryX" => {
                d3d12_configure_virtual_memory_x as *const () as usize
            }
            "D3D12XboxCreateDevice" => d3d12_xbox_create_device as *const () as usize,
            "D3D12CreateDevice" => d3d12_create_device as *const () as usize,
            "D3D12XboxSetProcessDebugFlags" => d3d12_set_process_debug_flags as *const () as usize,
            "D3D12XboxGetProcessDebugFlags" => d3d12_get_process_debug_flags as *const () as usize,
            "D3D12GetDebugInterface" => d3d12_get_debug_interface as *const () as usize,
            "D3D12XboxUnloadDriverModule" => d3d12_unload_driver_module as *const () as usize,
            "D3D12SerializeVersionedRootSignature" => {
                d3d12_serialize_versioned_root_signature as *const () as usize
            }
            "D3D12SerializeRootSignature" => d3d12_serialize_root_signature as *const () as usize,
            "PresentX" | "ID3D12CommandQueue_PresentX" => d3d12_present_x as *const () as usize,
            "ExecuteCommandListsX" | "ID3D12CommandQueue_ExecuteCommandListsX" => {
                d3d12_execute_command_lists_x as *const () as usize
            }
            "Write64BitValueBottomOfPipeX" => {
                d3d12_write_64bit_value_bottom_of_pipe_x as *const () as usize
            }
            "RegisterFrameEventX" => d3d12_register_frame_event_x as *const () as usize,
            "WaitFrameEventX" => d3d12_wait_frame_event_x as *const () as usize,
            _ => return None,
        }),
        "xg_xs.dll" | "xg.dll" => Some(match func_name {
            "XGSuggestSwizzleMode" => crate::xg::xg_suggest_swizzle_mode as *const () as usize,
            "XGCreateTextureComputer" => {
                crate::xg::xg_create_texture_computer as *const () as usize
            }
            _ => return None,
        }),
        // The console API (`IDStorageFactoryX2` and friends) has its own slot
        // order and request layout; the PC redistributable keeps the PC ABI.
        "xcrdapi.dll" => Some(match func_name {
            "DStorageGetFactory" => crate::dstorage::xs::get_factory as *const () as usize,
            _ => logged_unimplemented_stub as *const () as usize,
        }),
        "dstorage.dll" => Some(match func_name {
            "DStorageGetFactory" => dstorage_get_factory as *const () as usize,
            _ => logged_unimplemented_stub as *const () as usize,
        }),
        "xgameruntime.dll" => Some(match func_name {
            "XGameRuntimeInitialize" => xgame_runtime_initialize as *const () as usize,
            "XGameRuntimeInitializeWithOptions" => {
                xgame_runtime_initialize_with_options as *const () as usize
            }
            "InitializeApiImpl" => gdk_initialize_impl as *const () as usize,
            "InitializeApiImplEx" => gdk_initialize_impl_ex as *const () as usize,
            "InitializeApiImplEx2" => gdk_initialize_impl_ex2 as *const () as usize,
            "XGameRuntimeUninitialize" | "UninitializeApiImpl" => {
                xgame_runtime_uninitialize as *const () as usize
            }
            "XSystemGetDeviceType" => xsystem_get_device_type as *const () as usize,
            "XNetworkingQueryConnectivityHint" => {
                xnetworking_query_connectivity_hint as *const () as usize
            }
            "XUserAddAsync" => xuser_add_async as *const () as usize,
            "XUserAddResult" => xuser_add_result as *const () as usize,
            "XUserGetId" => xuser_get_id as *const () as usize,
            "XGameSaveInitializeProviderAsync" => {
                xgame_save_initialize_provider_async as *const () as usize
            }
            "XGameSaveInitializeProviderResult" => {
                xgame_save_initialize_provider_result as *const () as usize
            }
            "XPackageGetCurrentProcessPackageIdentifier" => {
                xpackage_get_current_process_package_identifier as *const () as usize
            }
            "XStoreCreateContext" => xstore_create_context as *const () as usize,
            "XTaskQueueCreate" => xtask_queue_create as *const () as usize,
            "XTaskQueueDispatch" => xtask_queue_dispatch as *const () as usize,
            "XAsyncGetStatus" => xasync_get_status as *const () as usize,
            // XSystem
            "XSystemGetConsoleId" => {
                crate::gdk_services::xsystem_get_console_id as *const () as usize
            }
            "XSystemGetXboxLiveSandboxId" => {
                crate::gdk_services::xsystem_get_sandbox_id as *const () as usize
            }
            "XSystemGetAppSpecificDeviceId" => {
                crate::gdk_services::xsystem_get_app_specific_device_id as *const () as usize
            }
            "XSystemGetRuntimeInfo" => {
                crate::gdk_services::xsystem_get_runtime_info as *const () as usize
            }
            "XSystemGetAnalyticsInfo" => {
                crate::gdk_services::xsystem_get_analytics_info as *const () as usize
            }
            // XThread
            "XThreadIsTimeSensitive" => {
                crate::gdk_services::xthread_is_time_sensitive as *const () as usize
            }
            "XThreadSetTimeSensitive" => {
                crate::gdk_services::xthread_set_time_sensitive as *const () as usize
            }
            "XThreadAssertNotTimeSensitive" => {
                crate::gdk_services::xthread_assert_not_time_sensitive as *const () as usize
            }
            // XDisplay
            "XDisplayTryEnableHdrMode" => {
                crate::gdk_services::xdisplay_try_enable_hdr_mode as *const () as usize
            }
            "XDisplayAcquireTimeoutDeferral" => {
                crate::gdk_services::xdisplay_acquire_timeout_deferral as *const () as usize
            }
            "XDisplayCloseTimeoutDeferralHandle" => {
                crate::gdk_services::xdisplay_close_timeout_deferral_handle as *const () as usize
            }
            // XGameUi
            "XGameUiShowMessageDialogAsync" => {
                xgameui_show_message_dialog_async as *const () as usize
            }
            "XGameUiShowMessageDialogResult" => {
                xgameui_show_message_dialog_result as *const () as usize
            }
            "XGameUiShowErrorDialogAsync" => xgameui_show_error_dialog_async as *const () as usize,
            "XGameUiShowTextEntryAsync" => xgameui_show_text_entry_async as *const () as usize,
            "XGameUiShowTextEntryResultSize" => {
                xgameui_show_text_entry_result_size as *const () as usize
            }
            "XGameUiShowTextEntryResult" => xgameui_show_text_entry_result as *const () as usize,
            "XGameUiShowAchievementsAsync"
            | "XGameUiShowPlayerProfileCardAsync"
            | "XGameUiShowPlayerPickerAsync" => xgameui_show_overlay_async as *const () as usize,
            "XGameUiShowSendGameInviteAsync"
            | "XGameUiShowWebAuthenticationAsync"
            | "XGameUiShowMultiplayerActivityGameInviteAsync" => {
                xgameui_show_online_async as *const () as usize
            }
            "XGameUiShowErrorDialogResult"
            | "XGameUiShowAchievementsResult"
            | "XGameUiShowPlayerProfileCardResult"
            | "XGameUiShowSendGameInviteResult"
            | "XGameUiShowMultiplayerActivityGameInviteResult" => {
                xgameui_status_result as *const () as usize
            }
            // XLauncher
            "XLaunchUri" => xlaunch_uri as *const () as usize,
            "XLaunchNewGame" => xlaunch_new_game as *const () as usize,
            "XLaunchRestartOnCrash" => xlaunch_restart_on_crash as *const () as usize,
            _ => logged_unimplemented_stub as *const () as usize,
        }),
        "xaudio2_9.dll" | "xaudio2_9redist.dll" => Some(match func_name {
            "XAudio2Create"
            | "ordinal#1"
            | "#1"
            | "XAudio2CreateWithVersionInfo"
            | "XAudio2CreateWithSharedContexts" => xaudio2_create as *const () as usize,
            // Built-in XAPO factories.
            "CreateAudioReverb" => xaudio2_create_reverb as *const () as usize,
            "CreateAudioVolumeMeter" => xaudio2_create_volume_meter as *const () as usize,
            "CreateFX" => xaudio2_create_fx as *const () as usize,
            // X3DAudio 3D spatialization.
            "X3DAudioInitialize" => x3daudio_initialize as *const () as usize,
            "X3DAudioCalculate" => x3daudio_calculate as *const () as usize,
            _ => logged_unimplemented_stub as *const () as usize,
        }),
        "xapu.dll" | "acphal.dll" => Some(match func_name {
            "AcpHalCreate" => crate::acp_channel::create as *const () as usize,
            "AcpHalAllocateShapeContexts" => {
                crate::acp_channel::allocate_shape_contexts as *const () as usize
            }
            "AcpHalReleaseShapeContexts" => {
                crate::acp_channel::release_shape_contexts as *const () as usize
            }
            "ApuCreateHeap" => crate::acp_channel::apu_create_heap as *const () as usize,
            "ApuAlloc" => crate::acp_channel::apu_alloc as *const () as usize,
            "ApuFree" => crate::acp_channel::apu_free as *const () as usize,
            "ApuMapVirtualAddress" => {
                crate::acp_channel::apu_map_virtual_address as *const () as usize
            }
            "ApuMapApuAddress" => crate::acp_channel::apu_map_apu_address as *const () as usize,
            "ApuIsVirtualAddressValid" => {
                crate::acp_channel::apu_is_virtual_address_valid as *const () as usize
            }
            "XApuConnect" => crate::acp_channel::xapu_connect as *const () as usize,
            "XApuDisconnect" => crate::acp_channel::xapu_disconnect as *const () as usize,
            "XApuEnqueueCommand" => crate::acp_channel::xapu_enqueue_command as *const () as usize,
            "XApuDequeueResult" => crate::acp_channel::xapu_dequeue_result as *const () as usize,
            "XApuGetResultCount" => crate::acp_channel::xapu_get_result_count as *const () as usize,
            "XAPUCreate" => legacy_xapu_create as *const () as usize,
            _ => audio_stub_silent as *const () as usize,
        }),
        "gameinput.dll" => Some(match func_name {
            "GameInputCreate" | "ordinal#1" | "#1" => game_input_create as *const () as usize,
            _ => logged_unimplemented_stub as *const () as usize,
        }),
        "libhttpclient.gdk.dll" | "xnetworking.dll" => {
            Some(offline_net_denied as *const () as usize)
        }
        "bink2w64.dll" | "bink2w64_x64.dll" | "binkw64.dll" => {
            crate::bink::resolve(func_name).map(|p| p as usize)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_frames_are_told_as_they_start_and_end() {
        let mut e = super::EmptyFrames::default();
        assert_eq!(e.shown(1, 500), None);
        assert!(e.shown(2, 503).unwrap().contains("from #2 on: 3 draws"));
        assert_eq!(e.shown(3, 503), None);
        let over = e.shown(4, 1503).unwrap();
        assert!(over.contains("#2 to #3") && over.contains("1000 draws in #4"));
        assert_eq!(e.shown(5, 2503), None);
    }

    /// The title passes its IID from read-only data as the third argument;
    /// the device must land in the fourth and the IID must stay untouched.
    #[test]
    fn xbox_create_device_writes_the_fourth_argument_not_riid() {
        let params = [0x0002_0004u32, 0, 0, 0];
        // IID_ID3D12Device11, as the title passes it.
        let riid: [u8; 16] = [
            0x44, 0xc3, 0x05, 0x54, 0x57, 0xd4, 0x4e, 0x44, 0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a,
            0xee, 0x39,
        ];
        let before = riid;
        let null = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                d3d12_xbox_create_device(
                    null,
                    params.as_ptr().cast(),
                    riid.as_ptr().cast(),
                    null.cast(),
                )
            },
            1,
            "a null device pointer only validates",
        );
        assert_eq!(
            unsafe {
                d3d12_xbox_create_device(null, std::ptr::null(), riid.as_ptr().cast(), null.cast())
            },
            0x8007_0057u32 as i32,
        );
        assert_eq!(riid, before);
    }

    #[test]
    fn page_mapping_copies_plan_each_destination_page() {
        let page = XMEM_PAGE_BYTES as u64;
        let batches = vec![(
            0x10_0000,
            vec![
                PageRemap::Pool { start: 1, count: 2 },
                PageRemap::Keep { count: 1 },
                PageRemap::Repeat { page: 0, count: 2 },
                PageRemap::Unmap { count: 1 },
                PageRemap::Pool { start: 3, count: 1 }, // past the pool
            ],
        )];
        let (plan, ok) = plan_remap(&batches, 0x80_0000, 3);
        assert!(!ok);
        assert_eq!(
            plan,
            vec![
                (0x10_0000, PageAction::Show(0x80_0000 + page)),
                (0x10_0000 + page, PageAction::Show(0x80_0000 + 2 * page)),
                (0x10_0000 + 3 * page, PageAction::Show(0x80_0000)),
                (0x10_0000 + 4 * page, PageAction::Show(0x80_0000)),
                (0x10_0000 + 5 * page, PageAction::Unmap),
            ]
        );
    }

    #[test]
    fn page_mapping_copies_show_the_pool_pages_contents() {
        let page = XMEM_PAGE_BYTES;
        let pool: Vec<u8> = (0..2 * page).map(|i| (i / page) as u8 + 1).collect();
        let mut heap = vec![0xeeu8; 3 * page];
        let hr = remap_pages(
            &[(
                heap.as_mut_ptr() as u64,
                vec![
                    PageRemap::Pool { start: 1, count: 1 },
                    PageRemap::Repeat { page: 0, count: 1 },
                    PageRemap::Unmap { count: 1 },
                ],
            )],
            pool.as_ptr() as u64,
            2,
        );
        assert_eq!(hr, crate::d3d12_abi::S_OK);
        assert!(heap[..page].iter().all(|&b| b == 2));
        assert!(heap[page..2 * page].iter().all(|&b| b == 1));
        assert!(heap[2 * page..].iter().all(|&b| b == 0));
    }

    #[test]
    fn configure_virtual_memory_reports_the_user_address_range() {
        let mut cfg = VirtualMemoryConfig {
            flags: 0,
            page_table_pages: 0,
            preserved_bytes: 0,
            lowest: 0,
            highest: 0,
        };
        assert_eq!(unsafe { d3d12_configure_virtual_memory_x(&mut cfg) }, 0);
        assert!(cfg.lowest > 0 && cfg.highest > cfg.lowest);
        assert_eq!(
            unsafe { d3d12_configure_virtual_memory_x(std::ptr::null_mut()) },
            0x8007_0057u32 as i32
        );
    }

    #[test]
    fn reading_filters_reject_unknown_devices_without_returning_a_reading() {
        let unknown = std::ptr::dangling_mut::<c_void>();
        let mut out = unknown;
        let result = unsafe { gi_get_current_reading(std::ptr::null_mut(), 0, unknown, &mut out) };
        assert_eq!(result, 0x8000_4001u32 as i32);
        assert!(out.is_null());
        assert!(unsafe { validate_reading_filter(std::ptr::null_mut(), &mut out) }.is_ok());
        assert!(unsafe { validate_reading_filter(game_input_device(), &mut out) }.is_ok());
        assert_eq!(
            unsafe { validate_reading_filter(unknown, std::ptr::null_mut()) },
            Err(0x8007_0057u32 as i32)
        );
    }

    #[test]
    fn reading_callback_registration_validates_and_registers() {
        unsafe extern "system" fn dummy_reading_cb(
            _token: u64,
            _ctx: *mut c_void,
            _reading: *mut c_void,
        ) {
        }
        let mut token = 42;
        // Null callback is rejected with E_INVALIDARG.
        let result = unsafe {
            gi_register_reading_callback(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                0.0,
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token,
            )
        };
        assert_eq!(result, 0x8007_0057u32 as i32);
        assert_eq!(token, 0);

        // Valid callback succeeds and returns a non-zero token that unregisters cleanly.
        let ok = unsafe {
            gi_register_reading_callback(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                0.0,
                std::ptr::null_mut(),
                dummy_reading_cb as *const c_void,
                &mut token,
            )
        };
        assert_eq!(ok, 0);
        assert_ne!(token, 0);
        assert_eq!(
            unsafe { gi_unregister_callback(std::ptr::null_mut(), token, 0) },
            1
        );
    }

    /// Records device callback invocations per test context.
    #[derive(Default)]
    struct DeviceSeen {
        devices: Mutex<Vec<(u64, *mut c_void, u32, u32)>>,
        unregister_in_callback: bool,
    }

    unsafe extern "system" fn record_device(
        token: u64,
        ctx: *mut c_void,
        device: *mut c_void,
        _timestamp: u64,
        status: u32,
        previous: u32,
    ) {
        let seen = unsafe { &*(ctx as *const DeviceSeen) };
        seen.devices
            .lock()
            .unwrap()
            .push((token, device, status, previous));
        if seen.unregister_in_callback {
            assert_eq!(
                unsafe {
                    gi_unregister_callback(
                        std::ptr::null_mut(),
                        GAMEINPUT_CURRENT_CALLBACK_TOKEN,
                        0,
                    )
                },
                1,
                "unregistering the running callback from inside it does not wait for itself"
            );
        }
    }

    unsafe fn register(
        device: *mut c_void,
        kind: u32,
        status_filter: u32,
        enumeration: u32,
        seen: &DeviceSeen,
        token: &mut u64,
    ) -> i32 {
        unsafe {
            gi_register_device_callback(
                std::ptr::null_mut(),
                device,
                kind,
                status_filter,
                enumeration,
                seen as *const DeviceSeen as *mut c_void,
                record_device as *const c_void,
                token,
            )
        }
    }

    #[test]
    fn device_callbacks_enumerate_filtered_devices_and_unregister() {
        use crate::gameinput::{
            GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD, GAME_INPUT_KIND_MOUSE,
        };
        unsafe {
            // Blocking enumeration of every kind reports both devices, connected.
            let seen = DeviceSeen::default();
            let mut token = 0;
            assert_eq!(
                register(
                    std::ptr::null_mut(),
                    0x0FFF_FFFF,
                    u32::MAX,
                    2,
                    &seen,
                    &mut token
                ),
                0
            );
            assert_ne!(token, 0);
            {
                let got = seen.devices.lock().unwrap();
                assert_eq!(got.len(), 2);
                assert!(
                    got.iter()
                        .all(|&(t, _, s, p)| t == token && s == GAME_INPUT_DEVICE_STATUS && p == 0)
                );
                assert_eq!(got[0].1, game_input_device());
                assert_eq!(
                    Some(got[1].1),
                    game_input_device_for(KEYBOARD_MOUSE_DEVICE_ID)
                );
            }
            assert_eq!(gi_unregister_callback(std::ptr::null_mut(), token, 0), 1);
            assert_eq!(
                gi_unregister_callback(std::ptr::null_mut(), token, 0),
                0,
                "already gone"
            );

            // Kind filter: only the keyboard/mouse device (async enumeration = 1).
            let seen = DeviceSeen::default();
            assert_eq!(
                register(
                    std::ptr::null_mut(),
                    GAME_INPUT_KIND_KEYBOARD,
                    u32::MAX,
                    1,
                    &seen,
                    &mut token
                ),
                0
            );
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
            while seen.devices.lock().unwrap().is_empty() && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert_eq!(seen.devices.lock().unwrap().len(), 1);
            assert_eq!(gi_unregister_callback(std::ptr::null_mut(), token, 0), 1);

            // Device filter: the gamepad only, even for an all-kinds query.
            let seen = DeviceSeen::default();
            assert_eq!(
                register(
                    game_input_device(),
                    0x0FFF_FFFF,
                    u32::MAX,
                    2,
                    &seen,
                    &mut token
                ),
                0
            );
            assert_eq!(seen.devices.lock().unwrap().len(), 1);
            assert_eq!(seen.devices.lock().unwrap()[0].1, game_input_device());
            assert_eq!(gi_unregister_callback(std::ptr::null_mut(), token, 0), 1);

            // Status filter excluding "connected"/"input enabled", and no enumeration: no calls.
            let seen = DeviceSeen::default();
            assert_eq!(
                register(
                    std::ptr::null_mut(),
                    GAME_INPUT_KIND_GAMEPAD,
                    0x80,
                    2,
                    &seen,
                    &mut token
                ),
                0
            );
            let first = token;
            assert_eq!(
                register(
                    std::ptr::null_mut(),
                    GAME_INPUT_KIND_MOUSE,
                    u32::MAX,
                    0,
                    &seen,
                    &mut token
                ),
                0
            );
            assert_ne!(first, token, "tokens are distinct");
            assert!(seen.devices.lock().unwrap().is_empty());
            gi_stop_callback(std::ptr::null_mut(), first);
            assert_eq!(gi_unregister_callback(std::ptr::null_mut(), first, 0), 1);
            assert_eq!(gi_unregister_callback(std::ptr::null_mut(), token, 0), 1);

            // Unregistering from inside the callback ends the enumeration.
            let seen = DeviceSeen {
                unregister_in_callback: true,
                ..Default::default()
            };
            assert_eq!(
                register(
                    std::ptr::null_mut(),
                    0x0FFF_FFFF,
                    u32::MAX,
                    2,
                    &seen,
                    &mut token
                ),
                0
            );
            assert_eq!(seen.devices.lock().unwrap().len(), 1);
            assert_eq!(gi_unregister_callback(std::ptr::null_mut(), token, 0), 0);

            // Invalid arguments write no token and register nothing.
            let seen = DeviceSeen::default();
            token = 42;
            assert_eq!(
                register(
                    std::ptr::null_mut(),
                    0x0FFF_FFFF,
                    u32::MAX,
                    3,
                    &seen,
                    &mut token
                ),
                E_INVALIDARG
            );
            assert_eq!(token, 0);
            token = 42;
            assert_eq!(
                register(
                    std::ptr::dangling_mut(),
                    0x0FFF_FFFF,
                    u32::MAX,
                    2,
                    &seen,
                    &mut token
                ),
                E_NOTIMPL
            );
            assert_eq!(token, 0);
            assert_eq!(
                gi_register_device_callback(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0x0FFF_FFFF,
                    u32::MAX,
                    2,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut token,
                ),
                E_INVALIDARG
            );
            assert!(seen.devices.lock().unwrap().is_empty());
            assert_eq!(
                gi_unregister_callback(std::ptr::null_mut(), GAMEINPUT_CURRENT_CALLBACK_TOKEN, 0),
                0
            );
        }
    }

    #[test]
    fn unregister_waits_for_a_callback_running_on_another_thread() {
        let token = gi_register_callback_token();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            gi_invoke_callback(token, || {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
        });
        entered_rx.recv().unwrap();
        // Times out while the other thread is inside the callback.
        assert_eq!(
            unsafe { gi_unregister_callback(std::ptr::null_mut(), token, 1_000) },
            0
        );
        // Stopped: no new invocation starts.
        assert!(!gi_invoke_callback(token, || panic!(
            "stopped callback ran"
        )));
        release_tx.send(()).unwrap();
        assert!(worker.join().unwrap());
        assert_eq!(
            unsafe { gi_unregister_callback(std::ptr::null_mut(), token, u64::MAX) },
            1
        );
    }

    #[test]
    fn device_lookup_and_info_follow_the_v0_layout() {
        use device_info_offsets::*;
        unsafe {
            let mut device = std::ptr::dangling_mut::<c_void>();
            assert_eq!(
                gi_find_device(std::ptr::null_mut(), std::ptr::null(), &mut device),
                E_NOTIMPL
            );
            assert!(device.is_null());
            assert_eq!(
                gi_find_device(std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut()),
                E_INVALIDARG
            );

            assert_eq!(
                gi_find_device_from_id(std::ptr::null_mut(), &GAMEPAD_APP_LOCAL_ID, &mut device),
                0
            );
            assert_eq!(device, game_input_device());
            assert_eq!(
                gi_find_device_from_id(
                    std::ptr::null_mut(),
                    &KEYBOARD_MOUSE_APP_LOCAL_ID,
                    &mut device
                ),
                0
            );
            assert_eq!(
                Some(device),
                game_input_device_for(KEYBOARD_MOUSE_DEVICE_ID)
            );
            assert_eq!(
                gi_find_device_from_id(std::ptr::null_mut(), &[0u8; 32], &mut device),
                GAMEINPUT_E_DEVICE_NOT_FOUND
            );
            assert!(device.is_null());

            let info = gid_get_device_info(game_input_device());
            let u32_at = |o: usize| {
                u32::from_le_bytes(
                    std::slice::from_raw_parts(info.add(o), 4)
                        .try_into()
                        .unwrap(),
                )
            };
            assert_eq!(u32_at(INFO_SIZE), 320);
            assert_eq!(u32_at(DEVICE_FAMILY), 1);
            assert_eq!(u32_at(CAPABILITIES), 0);
            assert_eq!(
                u32_at(SUPPORTED_INPUT),
                crate::gameinput::GAME_INPUT_KIND_GAMEPAD
                    | crate::gameinput::GAME_INPUT_KIND_UI_NAVIGATION
            );
            assert_eq!(u32_at(SUPPORTED_RUMBLE_MOTORS), 0xF);
            assert_eq!(gid_get_device_status(game_input_device()), 0x3);

            // GameInputBatteryState is 20 bytes: nothing past it is written.
            let mut battery = [0xAAAA_AAAAu32; 6];
            gid_get_battery_state(game_input_device(), battery.as_mut_ptr().cast());
            assert_eq!(&battery[..5], &[0; 5]);
            assert_eq!(battery[5], 0xAAAA_AAAA);

            // Dispatcher and aggregate device factories return live COM objects.
            let mut out = std::ptr::null_mut::<c_void>();
            assert_eq!(gi_create_dispatcher(std::ptr::null_mut(), &mut out), 0);
            assert!(!out.is_null());
            assert_eq!(gi_disp_release(out), 0);
            out = std::ptr::null_mut();
            assert_eq!(
                gi_create_aggregate_device(std::ptr::null_mut(), 0x40000, &mut out),
                0
            );
            assert!(!out.is_null());
            out = std::ptr::dangling_mut();
            assert_eq!(
                gi_create_aggregate_device(std::ptr::null_mut(), 0, &mut out),
                GAMEINPUT_E_DEVICE_NOT_FOUND
            );
            assert!(out.is_null());
            let mut token = 42;
            assert_eq!(
                gi_register_keyboard_layout_callback(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut token
                ),
                E_NOTIMPL
            );
            assert_eq!(token, 0);
        }
    }

    #[test]
    fn readings_are_filtered_by_device_and_name_their_device() {
        use crate::gameinput::{GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD};
        unsafe {
            let mut out = std::ptr::null_mut();
            assert_eq!(
                validate_reading_filter(game_input_device(), &mut out),
                Ok(Some(GAMEPAD_DEVICE_ID))
            );
            // A keyboard query filtered to the gamepad finds nothing.
            let r = gi_get_current_reading(
                std::ptr::null_mut(),
                GAME_INPUT_KIND_KEYBOARD,
                game_input_device(),
                &mut out,
            );
            assert_eq!(r, GAMEINPUT_E_READING_NOT_FOUND);
            assert!(out.is_null());
            // A gamepad query on the gamepad returns a reading that names it.
            let r = gi_get_current_reading(
                std::ptr::null_mut(),
                GAME_INPUT_KIND_GAMEPAD,
                game_input_device(),
                &mut out,
            );
            assert_eq!(r, 0);
            let mut dev = std::ptr::null_mut();
            gir_get_device(out, &mut dev);
            assert_eq!(dev, game_input_device());
            assert_eq!(gir_get_key_state(out, 4, std::ptr::null_mut()), 0);
            gir_release(out);
            // Keyboard readings come from the keyboard/mouse device.
            let kbm = game_input_device_for(KEYBOARD_MOUSE_DEVICE_ID).unwrap();
            let r = gi_get_current_reading(
                std::ptr::null_mut(),
                GAME_INPUT_KIND_KEYBOARD,
                kbm,
                &mut out,
            );
            assert_eq!(r, 0);
            gir_get_device(out, &mut dev);
            assert_eq!(dev, kbm);
            gir_release(out);
        }
    }

    #[test]
    fn ui_navigation_maps_gamepad_buttons_to_navigation_bits() {
        use crate::gameinput::*;
        assert_eq!(ui_navigation_from_gamepad(BTN_A | BTN_B), 0x04 | 0x08);
        assert_eq!(
            ui_navigation_from_gamepad(BTN_DPAD_UP | BTN_DPAD_RIGHT),
            0x10 | 0x80
        );
        // X/Y/shoulders have no unambiguous navigation meaning.
        assert_eq!(
            ui_navigation_from_gamepad(BTN_X | BTN_Y | BTN_LEFT_SHOULDER),
            0
        );
    }

    #[test]
    fn xmem_rejects_overflowing_sizes_and_page_runs_before_touching_the_pool() {
        assert_eq!(xmem_alloc_size(usize::MAX, MEM_LARGE_PAGES), None);
        assert_eq!(xmem_alloc_size(1, MEM_LARGE_PAGES), Some(XMEM_PAGE_BYTES));
        assert_eq!(xmem_alloc_size(1, 0), Some(64));
        assert!(xmem_page_run_valid(0x1000_0000, 16));
        assert!(!xmem_page_run_valid(
            u64::MAX - XMEM_PAGE_BYTES as u64 + 2,
            1
        ));
        assert!(!xmem_page_run_valid(0, XMEM_MAX_PHYSICAL_PAGES + 1));
        unsafe {
            // All of these fail before the HLE runtime is needed.
            assert!(
                xmem_virtual_alloc(std::ptr::null_mut(), usize::MAX, MEM_LARGE_PAGES, 0, 4)
                    .is_null()
            );
            let mut huge = usize::MAX;
            let mut pfn = 0u64;
            assert_eq!(xmem_allocate_physical_pages(0, &mut huge, &mut pfn), 0);
            assert_eq!(huge, usize::MAX, "count untouched on failure");
            assert_eq!(xmem_free_physical_pages(usize::MAX, &pfn), 0);
            let top = (u64::MAX & !0xFFFF) as *mut c_void;
            assert!(xmem_map_physical_pages(top, 2, &pfn).is_null());
            assert_eq!(xmem_unmap_physical_pages(top, 2), 0);
            let addrs = [top];
            assert_eq!(
                xmem_map_physical_pages_scatter(addrs.as_ptr(), usize::MAX, std::ptr::null()),
                0
            );
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn xmem_low_reservation_does_not_fall_back_above_four_gib() {
        // This reservation cannot fit in a 32-bit address space. Physical
        // reservations avoid needing an initialized GPU or committing memory.
        let size = (u32::MAX as usize) + 1 + XMEM_PAGE_BYTES;
        let p = unsafe {
            xmem_virtual_alloc(
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | crate::xmem_reserve::MEM_PHYSICAL,
                XMEM_VA_ATTR_32BIT,
                4,
            )
        };
        if !p.is_null() {
            unsafe { xmem_virtual_free(p, 0, MEM_RELEASE) };
        }
        assert!(p.is_null(), "oversized 32-bit reservation must fail");
    }

    #[test]
    fn xmem_virtual_protect_tracks_real_protection_and_validates() {
        const BASE: u64 = 0x7A00_0000_0000;
        crate::xmem_reserve::track_alloc(BASE, 0x4000);
        unsafe {
            let p = BASE as *mut c_void;
            let mut old = 0xFFFF_FFFFu32;
            assert_eq!(xmem_virtual_protect(p, 0x2000, 0x02, &mut old), 1);
            assert_eq!(old, 0x04, "fresh memory is PAGE_READWRITE");
            assert_eq!(xmem_virtual_protect(p, 0x1000, 0x20, &mut old), 1);
            assert_eq!(old, 0x02, "reports the previous protection");
            assert_eq!(
                xmem_virtual_protect((BASE + 0x1000) as *mut c_void, 1, 0x04, &mut old),
                1
            );
            assert_eq!(old, 0x02);
            assert_eq!(crate::xmem_reserve::protection_at(BASE), 0x20);
            assert_eq!(crate::xmem_reserve::protection_at(BASE + 0x1000), 0x04);
            // Invalid protection, empty/overflowing/straddling ranges, unknown memory.
            assert_eq!(xmem_virtual_protect(p, 0x1000, 0x06, &mut old), 0);
            assert_eq!(xmem_virtual_protect(p, 0, 0x04, &mut old), 0);
            assert_eq!(xmem_virtual_protect(p, usize::MAX, 0x04, &mut old), 0);
            assert_eq!(
                xmem_virtual_protect((BASE + 0x3000) as *mut c_void, 0x2000, 0x04, &mut old),
                0
            );
            // Decommit needs exactly one of DECOMMIT/RELEASE and owned memory.
            assert_eq!(xmem_virtual_free(p, 0x1000, 0), 0);
            assert_eq!(xmem_virtual_free(p, 0x1000, MEM_RELEASE | MEM_DECOMMIT), 0);
            assert_eq!(
                xmem_virtual_free(0x1234_0000 as *mut c_void, 0x1000, MEM_DECOMMIT),
                0
            );
            assert_eq!(xmem_virtual_free(p, 0x1000, MEM_DECOMMIT), 1);
        }
        crate::xmem_reserve::untrack_alloc(BASE);
        assert_eq!(
            crate::xmem_reserve::protection_at(BASE),
            0x04,
            "free resets protections"
        );
    }

    #[test]
    fn xmem_transfer_memory_enforces_budget_direction_and_unit() {
        const MIB: u64 = 1 << 20;
        let limit = xmem_title_memory_limit_bytes();
        // Rounds up to 2 MiB pages.
        assert_eq!(xmem_transfer_apply(0, 0, 0, 1), Some(2 * MIB));
        // Cannot give away memory the title is using.
        assert_eq!(
            xmem_transfer_apply(0, limit - MIB, 0, 2 * MIB as usize),
            None
        );
        assert_eq!(
            xmem_transfer_apply(0, limit - 2 * MIB, 0, 2 * MIB as usize),
            Some(2 * MIB)
        );
        // Take-back is bounded by what was given; tools-memory directions fail.
        assert_eq!(
            xmem_transfer_apply(4 * MIB, 0, 1, 2 * MIB as usize),
            Some(2 * MIB)
        );
        assert_eq!(xmem_transfer_apply(2 * MIB, 0, 1, 4 * MIB as usize), None);
        assert_eq!(xmem_transfer_apply(0, 0, 2, MIB as usize), None);
        assert_eq!(xmem_transfer_apply(0, 0, 0, usize::MAX), None);
        unsafe {
            assert_eq!(xmem_transfer_memory(2, 0), 0);
            assert_eq!(xmem_transfer_memory(2, 4096), 0);
            assert_eq!(xmem_transfer_memory(0, usize::MAX), 0);
        }
    }

    #[test]
    fn xaudio2_factories_and_voice_parameters_do_not_fabricate_success() {
        assert!(resolve_hle("xaudio2_9.dll", "CreateAudioReverb").is_some());
        assert!(resolve_hle("xaudio2_9.dll", "CreateAudioVolumeMeter").is_some());
        assert!(resolve_hle("xaudio2_9.dll", "XAudio2CreateWithSharedContexts").is_some());
        assert!(resolve_hle("xaudio2_9.dll", "ordinal#1").is_some());
        unsafe {
            let release_com = |obj: *mut c_void| -> u32 {
                let vtbl = *(obj as *const *const usize);
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*vtbl.add(2));
                rel(obj)
            };
            let mut apo = std::ptr::null_mut::<c_void>();
            assert_eq!(xaudio2_create_reverb(&mut apo), 0);
            assert!(!apo.is_null());
            assert_eq!(release_com(apo), 0);
            apo = std::ptr::null_mut();
            assert_eq!(xaudio2_create_volume_meter(&mut apo), 0);
            assert!(!apo.is_null());
            assert_eq!(release_com(apo), 0);
            apo = std::ptr::null_mut();
            assert_eq!(xaudio2_create_fx(std::ptr::null(), &mut apo), 0);
            assert!(!apo.is_null());
            assert_eq!(release_com(apo), 0);

            let mut x3d_handle = [0u8; 20];
            assert_eq!(x3daudio_initialize(0x3, 343.5, x3d_handle.as_mut_ptr()), 0);
            assert_eq!(
                u32::from_le_bytes(x3d_handle[0..4].try_into().unwrap()),
                0x3
            );

            let mut filter = [0u32; 3];
            xa2_voice_get_filter(std::ptr::null_mut(), &mut filter);
            assert_eq!(filter, XAUDIO2_PASS_THROUGH_FILTER);

            // Send lists: null is the default route, zero sends mute, null destinations are invalid.
            assert_eq!(read_voice_sends(std::ptr::null()), Ok(None));
            assert_eq!(read_voice_sends(&[0u64, 0]), Ok(Some(Vec::new())));
            assert_eq!(read_voice_sends(&[1u64, 0]), Err(E_INVALIDARG));
            let bad = [[0u64, 0u64]];
            assert_eq!(
                read_voice_sends(&[1u64, bad.as_ptr() as u64]),
                Err(E_INVALIDARG)
            );
        }
    }

    #[test]
    fn xaudio2_voice_thunks_route_volumes_matrices_and_commit() {
        unsafe {
            let mut xa2 = std::ptr::null_mut();
            assert_eq!(xaudio2_create(&mut xa2, 0, 0), 0);
            let mut sub_a = std::ptr::null_mut();
            let mut sub_b = std::ptr::null_mut();
            for sub in [&mut sub_a, &mut sub_b] {
                assert_eq!(
                    xa2_create_submix_voice(
                        xa2,
                        sub,
                        2,
                        48_000,
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null()
                    ),
                    0
                );
            }
            // Stereo float source routed to both submixes.
            let mut wfx = [0u8; 18];
            wfx[0..2].copy_from_slice(&3u16.to_le_bytes());
            wfx[2..4].copy_from_slice(&2u16.to_le_bytes());
            wfx[4..8].copy_from_slice(&48_000u32.to_le_bytes());
            wfx[14..16].copy_from_slice(&32u16.to_le_bytes());
            let sends = [[0u64, sub_a as u64], [0u64, sub_b as u64]];
            let list = [2u64, sends.as_ptr() as u64];
            let mut src = std::ptr::null_mut();
            assert_eq!(
                xa2_create_source_voice(
                    xa2,
                    &mut src,
                    wfx.as_ptr(),
                    0,
                    2.0,
                    std::ptr::null_mut(),
                    &list,
                    std::ptr::null()
                ),
                0
            );
            let (src_id, a_id, b_id) = (
                xa2v(src).voice_id,
                xa2v(sub_a).voice_id,
                xa2v(sub_b).voice_id,
            );
            assert_eq!(
                with_audio(|a| a.xaudio2.sources[&src_id].send_targets.clone()),
                vec![a_id, b_id]
            );

            // Channel volumes must match the voice's channel count and be finite.
            assert_eq!(
                xa2_voice_set_channel_volumes(src, 1, [0.5f32].as_ptr(), 0),
                E_INVALIDARG
            );
            assert_eq!(
                xa2_voice_set_channel_volumes(src, 2, [f32::NAN, 1.0].as_ptr(), 0),
                E_INVALIDARG
            );
            assert_eq!(xa2_voice_set_volume(src, f32::INFINITY, 0), E_INVALIDARG);
            // Deferred under operation set 9 until committed.
            assert_eq!(
                xa2_voice_set_channel_volumes(src, 2, [1.0f32, 0.25].as_ptr(), 9),
                0
            );
            let matrix = [0.0f32, 1.0, 1.0, 0.0]; // swap L/R (dst-major)
            assert_eq!(
                xa2_voice_set_output_matrix(src, sub_a, 2, 2, matrix.as_ptr(), 9),
                0
            );
            let mut gains = [0f32; 2];
            xa2_voice_get_channel_volumes(src, 2, gains.as_mut_ptr());
            assert_eq!(gains, [1.0, 1.0]);
            assert_eq!(xa2_commit_changes(xa2, 9), 0);
            xa2_voice_get_channel_volumes(src, 2, gains.as_mut_ptr());
            assert_eq!(gains, [1.0, 0.25]);
            let mut readback = [9f32; 4];
            xa2_voice_get_output_matrix(src, sub_a, 2, 2, readback.as_mut_ptr());
            assert_eq!(readback, matrix);
            assert_eq!(
                xa2_voice_set_output_matrix(src, sub_a, 3, 2, matrix.as_ptr(), 0),
                E_INVALIDARG
            );

            // A voice cannot send to itself; zero sends silence it.
            let self_send = [[0u64, src as u64]];
            assert_eq!(
                xa2_voice_set_output_voices(src, &[1u64, self_send.as_ptr() as u64]),
                E_INVALIDARG
            );
            assert_eq!(xa2_voice_set_output_voices(src, &[0u64, 0]), 0);
            assert!(with_audio(|a| a.xaudio2.sources[&src_id].output_disabled));
            assert_eq!(xa2_voice_set_output_voices(src, std::ptr::null()), 0);
            assert!(with_audio(|a| !a.xaudio2.sources[&src_id].output_disabled));

            // An effect chain whose effect is null is invalid and leaves no voice.
            let descriptor = [[0u64, (2u64 << 32) | 1]];
            let chain = [1u64, descriptor.as_ptr() as u64];
            let mut fx_voice = std::ptr::dangling_mut::<c_void>();
            assert_eq!(
                xa2_create_submix_voice(
                    xa2,
                    &mut fx_voice,
                    2,
                    48_000,
                    0,
                    0,
                    std::ptr::null(),
                    chain.as_ptr().cast()
                ),
                E_INVALIDARG
            );
            assert!(fx_voice.is_null());
            // An empty chain is the same as none; clearing a chain succeeds.
            let empty = [0u64, 0];
            assert_eq!(xa2_voice_set_effect_chain(src, empty.as_ptr().cast()), 0);
            assert_eq!(
                xa2_voice_set_effect_chain(src, chain.as_ptr().cast()),
                E_INVALIDARG
            );
            assert_eq!(
                xa2_voice_enable_effect(src, 0, 0),
                E_INVALIDARG,
                "no such effect"
            );

            // XMA1 is rejected with a specific diagnostic.
            let mut xma1 = wfx;
            xma1[0..2].copy_from_slice(&0x165u16.to_le_bytes());
            let mut none = std::ptr::null_mut();
            assert_eq!(
                xa2_create_source_voice(
                    xa2,
                    &mut none,
                    xma1.as_ptr(),
                    0,
                    2.0,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null()
                ),
                XAUDIO2_E_INVALID_CALL
            );
            assert!(none.is_null());

            for v in [src, sub_a, sub_b] {
                xa2_voice_destroy(v);
            }
            xa2_release(xa2);
        }
    }

    /// A title's `IXAudio2VoiceCallback`: counts buffer ends and records the
    /// last context.
    #[repr(C)]
    struct TestCallback {
        vtable: *const ComSlot,
        ends: std::sync::atomic::AtomicU32,
        last_context: std::sync::atomic::AtomicU64,
    }

    unsafe extern "system" fn cb_u32(_this: *mut c_void, _n: u32) {}
    unsafe extern "system" fn cb_void(_this: *mut c_void) {}
    unsafe extern "system" fn cb_ctx(_this: *mut c_void, _c: *mut c_void) {}
    unsafe extern "system" fn cb_buffer_end(this: *mut c_void, c: *mut c_void) {
        let t = unsafe { &*(this as *const TestCallback) };
        t.last_context.store(c as u64, Ordering::SeqCst);
        t.ends.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "system" fn cb_error(_this: *mut c_void, _c: *mut c_void, _hr: i32) {}

    static TEST_CALLBACK_VTABLE: [ComSlot; 7] = [
        ComSlot(cb_u32 as *const ()),        // OnVoiceProcessingPassStart
        ComSlot(cb_void as *const ()),       // OnVoiceProcessingPassEnd
        ComSlot(cb_void as *const ()),       // OnStreamEnd
        ComSlot(cb_ctx as *const ()),        // OnBufferStart
        ComSlot(cb_buffer_end as *const ()), // OnBufferEnd
        ComSlot(cb_ctx as *const ()),        // OnLoopEnd
        ComSlot(cb_error as *const ()),      // OnVoiceError
    ];

    #[test]
    fn a_source_voice_plays_a_buffer_and_calls_back_from_the_audio_thread() {
        unsafe {
            let mut xa2 = std::ptr::null_mut();
            assert_eq!(xaudio2_create(&mut xa2, 0, 0), 0);
            let vt = (*(xa2 as *mut ComXAudio2)).vtable;
            let create_mv: unsafe extern "system" fn(
                *mut c_void,
                *mut *mut c_void,
                u32,
                u32,
                u32,
                *const c_void,
                *const c_void,
                u32,
            ) -> i32 = std::mem::transmute((*vt)[7].0);
            let mut master = std::ptr::null_mut();
            assert_eq!(
                create_mv(
                    xa2,
                    &mut master,
                    2,
                    48_000,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0
                ),
                0
            );

            // 48 kHz stereo PCM16, 10 ms of a quiet tone.
            let mut wfx = [0u8; 18];
            wfx[0..2].copy_from_slice(&1u16.to_le_bytes());
            wfx[2..4].copy_from_slice(&2u16.to_le_bytes());
            wfx[4..8].copy_from_slice(&48_000u32.to_le_bytes());
            wfx[8..12].copy_from_slice(&(48_000u32 * 4).to_le_bytes());
            wfx[12..14].copy_from_slice(&4u16.to_le_bytes());
            wfx[14..16].copy_from_slice(&16u16.to_le_bytes());
            let callback = Box::new(TestCallback {
                vtable: TEST_CALLBACK_VTABLE.as_ptr(),
                ends: std::sync::atomic::AtomicU32::new(0),
                last_context: std::sync::atomic::AtomicU64::new(0),
            });
            let cb_ptr = &*callback as *const TestCallback as *mut c_void;
            let create_sv: unsafe extern "system" fn(
                *mut c_void,
                *mut *mut c_void,
                *const u8,
                u32,
                f32,
                *mut c_void,
                *const [u64; 2],
                *const c_void,
            ) -> i32 = std::mem::transmute((*vt)[5].0);
            let mut source = std::ptr::null_mut();
            assert_eq!(
                create_sv(
                    xa2,
                    &mut source,
                    wfx.as_ptr(),
                    0,
                    2.0,
                    cb_ptr,
                    std::ptr::null(),
                    std::ptr::null()
                ),
                0
            );

            let pcm: Vec<u8> = (0..480 * 2)
                .flat_map(|i: i32| (((i % 64) - 32) as i16 * 64).to_le_bytes())
                .collect();
            let buf = XAudio2Buffer {
                flags: 0x40,
                audio_bytes: pcm.len() as u32,
                data: pcm.as_ptr(),
                play_begin: 0,
                play_length: 0,
                loop_begin: 0,
                loop_length: 0,
                loop_count: 0,
                context: 0x5151 as *mut c_void,
            };
            let svt = (*(source as *mut ComXAudio2Voice)).vtable;
            let submit: unsafe extern "system" fn(
                *mut c_void,
                *const XAudio2Buffer,
                *const c_void,
            ) -> i32 = std::mem::transmute((*svt.add(21)).0);
            let start: unsafe extern "system" fn(*mut c_void, u32, u32) -> i32 =
                std::mem::transmute((*svt.add(19)).0);
            let get_state: unsafe extern "system" fn(*mut c_void, *mut [u64; 3], u32) =
                std::mem::transmute((*svt.add(25)).0);
            assert_eq!(submit(source, &buf, std::ptr::null()), 0);
            let mut st = [0u64; 3];
            get_state(source, &mut st, 0);
            assert_eq!(st[1], 1, "one buffer queued");
            assert_eq!(start(source, 0, 0), 0);

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while callback.ends.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < deadline
            {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert_eq!(
                callback.ends.load(Ordering::SeqCst),
                1,
                "OnBufferEnd from the audio thread"
            );
            assert_eq!(callback.last_context.load(Ordering::SeqCst), 0x5151);
            get_state(source, &mut st, 0);
            assert_eq!((st[1], st[2]), (0, 480));

            let destroy: unsafe extern "system" fn(*mut c_void) =
                std::mem::transmute((*svt.add(18)).0);
            destroy(source);
            let mvt = (*(master as *mut ComXAudio2Voice)).vtable;
            let destroy_m: unsafe extern "system" fn(*mut c_void) =
                std::mem::transmute((*mvt.add(18)).0);
            destroy_m(master);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute((*vt)[2].0);
            release(xa2);
        }
    }

    #[test]
    fn xaudio2_acphal_gameinput_and_gdk_thunks_return_real_com_and_handles() {
        unsafe {
            // XAudio2Create -> IXAudio2 COM object -> CreateMasteringVoice (slot 7) -> DestroyVoice (slot 18)
            let mut xa2_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(xaudio2_create(&mut xa2_ptr, 0, 0), 0);
            assert!(!xa2_ptr.is_null());
            let xa2 = xa2_ptr as *mut ComXAudio2;
            let vt = *(*xa2).vtable;
            let create_mv: unsafe extern "system" fn(
                *mut c_void,
                *mut *mut c_void,
                u32,
                u32,
                u32,
                *const c_void,
                *const c_void,
                u32,
            ) -> i32 = std::mem::transmute(vt[7].0);
            let mut mv_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                create_mv(
                    xa2_ptr,
                    &mut mv_ptr,
                    2,
                    48_000,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0
                ),
                0
            );
            assert!(!mv_ptr.is_null());
            let mv = mv_ptr as *mut ComXAudio2Voice;
            let destroy: unsafe extern "system" fn(*mut c_void) =
                std::mem::transmute((*(*mv).vtable.add(18)).0);
            destroy(mv_ptr);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(vt[2].0);
            assert_eq!(release(xa2_ptr), 0);

            // Legacy XAPUCreate object lifetime.
            let mut acp_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(legacy_xapu_create(&mut acp_ptr), 0);
            assert!(!acp_ptr.is_null());
            let acp = acp_ptr as *mut ComAcpHal;
            let acp_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute((*(*acp).vtable)[2].0);
            assert_eq!(acp_rel(acp_ptr), 0);

            // GameInputCreate -> IGameInput COM object -> GetCurrentReading (slot 4)
            let mut gi_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(game_input_create(&mut gi_ptr), 0);
            assert!(!gi_ptr.is_null());
            let gi = gi_ptr as *mut ComGameInput;
            let gi_vt = *(*gi).vtable;
            let get_reading: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(gi_vt[4].0);
            let mut r_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                get_reading(
                    gi_ptr,
                    crate::gameinput::GAME_INPUT_KIND_GAMEPAD,
                    std::ptr::null_mut(),
                    &mut r_ptr
                ),
                0
            );
            assert!(!r_ptr.is_null());
            let r_obj = r_ptr as *mut ComGameInputReading;
            let r_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute((*(*r_obj).vtable)[2].0);
            assert_eq!(r_rel(r_ptr), 0);
            let gi_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(gi_vt[2].0);
            assert_eq!(gi_rel(gi_ptr), 0);

            // xgameruntime.dll: XTaskQueueCreate & XSystemGetDeviceType
            let mut q_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(xtask_queue_create(2, 2, &mut q_ptr), 0);
            assert!(!q_ptr.is_null());
            assert_eq!(
                xsystem_get_device_type(),
                crate::config::runtime().console.model.xsystem_device_type()
            );

            // DStorageGetFactory inherits global Vfs mounts
            crate::vfs::global()
                .write()
                .unwrap()
                .mount('G', std::env::temp_dir());
            let mut ds_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(dstorage_get_factory(std::ptr::null(), &mut ds_ptr), 0);
            assert!(!ds_ptr.is_null());
            let ds = ds_ptr as *mut crate::dstorage::DStorageFactory;
            assert!(!(*ds).inner.vfs.is_empty());
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute((*(*ds).vtable.add(2)).0);
            assert_eq!(release(ds_ptr), 0);

            // PresentX / RegisterFrameEventX / WaitFrameEventX resolve & run
            assert!(resolve_hle("d3d12_xs.dll", "PresentX").is_some());
            assert!(resolve_hle("d3d12_xs.dll", "RegisterFrameEventX").is_some());
            assert!(resolve_hle("d3d12_xs.dll", "WaitFrameEventX").is_some());
            let mut tok = 0u64;
            assert_eq!(
                d3d12_register_frame_event_x(0, 16_666, 0, std::ptr::null_mut(), &mut tok),
                0
            );
            assert!(tok > 0);
            assert_eq!(
                d3d12_present_x(0, std::ptr::null(), std::ptr::null(), std::ptr::null()),
                0
            );
        }
    }

    #[test]
    fn xuser_add_result_returns_handle_accepted_by_gdk_misc() {
        unsafe {
            let mut user = std::ptr::null_mut();
            assert_eq!(xuser_add_result(std::ptr::null_mut(), &mut user), 0);
            assert_eq!(user as usize, 1);

            let get_local_id: unsafe extern "system" fn(*mut c_void, *mut u64) -> i32 =
                std::mem::transmute(resolve_hle("xgameruntime.dll", "XUserGetLocalId").unwrap());
            let mut local_id = 0u64;
            assert_eq!(get_local_id(user, &mut local_id), 0);
            assert_eq!(local_id, 1);

            let dup: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(
                    resolve_hle("xgameruntime.dll", "XUserDuplicateHandle").unwrap(),
                );
            let mut dup_user = std::ptr::null_mut();
            assert_eq!(dup(user, &mut dup_user), 0);
            assert_eq!(dup_user as usize, 1);
        }
    }

    #[test]
    fn resolves_all_core_console_imports_and_populates_com_out_params() {
        for (dll, func) in [
            ("xmem.dll", "XMemVirtualAlloc"),
            ("xmem.dll", "XMemFree"),
            ("xmem.dll", "XMemMapPhysicalPagesScatter"),
            ("d3d12_xs.dll", "D3D12XboxCreateDevice"),
            ("d3d12_xs.dll", "D3D12SerializeVersionedRootSignature"),
            ("xg_xs.dll", "XGCreateTextureComputer"),
            ("libHttpClient.GDK.dll", "HCInitialize"),
        ] {
            assert!(
                resolve_hle(dll, func).is_some(),
                "missing HLE thunk for {dll}!{func}"
            );
        }
        assert_eq!(
            resolve_hle("gameinput.dll", "ordinal#1"),
            Some(game_input_create as *const () as usize)
        );

        // Verify D3D12SerializeVersionedRootSignature actually fills out a valid ID3DBlob
        unsafe {
            let mut blob_ptr: *mut c_void = std::ptr::null_mut();
            let mut err_ptr: *mut c_void = 0x1234 as *mut c_void;
            assert_eq!(
                d3d12_serialize_versioned_root_signature(
                    std::ptr::null(),
                    &mut blob_ptr,
                    &mut err_ptr
                ),
                0
            );
            assert!(err_ptr.is_null());
            assert!(!blob_ptr.is_null());
            let blob = blob_ptr as *mut ComBlob;
            let size = ((*blob).vtable.get_buffer_size)(blob_ptr);
            let data = ((*blob).vtable.get_buffer_pointer)(blob_ptr) as *const u8;
            assert!(!data.is_null());
            // A real serialized root signature: it parses back.
            let parsed =
                crate::d3d12_types::RootLayout::parse(std::slice::from_raw_parts(data, size));
            assert_eq!(parsed.map(|l| l.params.len()), Some(0));
            assert_eq!(((*blob).vtable.release)(blob_ptr), 0);

            // Verify XGSuggestSwizzleMode and XGCreateTextureComputer follow the real
            // 56-byte D3D12_RESOURCE_DESC + 13-slot XGTextureAddressComputer vtable ABI.
            let mut desc = crate::xg::XgResourceDesc {
                dimension: 3, // TEXTURE2D
                alignment: 0,
                width: 256,
                height: 256,
                depth_or_array: 1,
                mips: 1,
                format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
                samples: 1,
                quality: 0,
                layout: 0,
                flags: 1, // ALLOW_RENDER_TARGET
            };
            let mut suggested_layout = 0u32;
            assert_eq!(
                crate::xg::xg_suggest_swizzle_mode(&desc, 0, &mut suggested_layout),
                0
            );
            assert_eq!(suggested_layout, 0x100 | 27); // SW_64KB_R_X
            desc.layout = suggested_layout;

            let mut xg_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(crate::xg::xg_create_texture_computer(&desc, &mut xg_ptr), 0);
            assert!(!xg_ptr.is_null());
            let comp = xg_ptr as *mut crate::xg::XgTextureComputerCom;
            let vt = &(*comp).vtable.0;
            // Slot 0 = AddRef, Slot 1 = Release, Slot 2 = GetResourceLayout,
            // Slot 3 = GetResourceSizeBytes, Slot 4 = GetResourceBaseAlignmentBytes.
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vt[0]);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vt[1]);
            let get_layout: unsafe extern "system" fn(
                *mut c_void,
                *mut crate::xg::XgLayoutOut,
            ) -> i32 = std::mem::transmute(vt[2]);
            let get_size: unsafe extern "system" fn(*mut c_void) -> u64 =
                std::mem::transmute(vt[3]);
            let get_align: unsafe extern "system" fn(*mut c_void) -> u64 =
                std::mem::transmute(vt[4]);

            assert_eq!(add_ref(xg_ptr), 2);
            assert_eq!(release(xg_ptr), 1);

            let mut layout_out = std::mem::MaybeUninit::<crate::xg::XgLayoutOut>::zeroed();
            assert_eq!(get_layout(xg_ptr, layout_out.as_mut_ptr()), 0);
            let layout_out = layout_out.assume_init();
            assert_eq!(layout_out.size, 256 * 1024);
            assert_eq!(layout_out.alignment, 65_536);
            assert_eq!(layout_out.mips, 1);
            assert_eq!(layout_out.planes, 1);
            assert_eq!(get_size(xg_ptr), 256 * 1024);
            assert_eq!(get_align(xg_ptr), 65_536);
            assert_eq!(release(xg_ptr), 0);
        }
    }

    #[test]
    fn resolves_xmem_extended_and_real_audio_thunks() {
        let _guard = crate::acp_channel::TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (dll, func) in [
            ("xmem.dll", "XMemVirtualFree"),
            ("xmem.dll", "XMemVirtualProtect"),
            ("xmem.dll", "XMemUnmapPhysicalPages"),
            ("xmem.dll", "XMemGetPhysicalPageCount"),
            ("xaudio2_9.dll", "XAudio2Create"),
            ("acphal.dll", "AcpHalCreate"),
            ("acphal.dll", "AcpHalAllocateShapeContexts"),
            ("acphal.dll", "AcpHalReleaseShapeContexts"),
            ("acphal.dll", "ApuCreateHeap"),
            ("acphal.dll", "ApuAlloc"),
            ("acphal.dll", "ApuFree"),
            ("acphal.dll", "ApuMapVirtualAddress"),
            ("acphal.dll", "ApuMapApuAddress"),
            ("acphal.dll", "ApuIsVirtualAddressValid"),
            ("xapu.dll", "XApuConnect"),
            ("xapu.dll", "XApuDisconnect"),
            ("xapu.dll", "XApuEnqueueCommand"),
            ("xapu.dll", "XApuDequeueResult"),
            ("xapu.dll", "XApuGetResultCount"),
        ] {
            assert!(
                resolve_hle(dll, func).is_some(),
                "missing HLE thunk for {dll}!{func}"
            );
        }
        assert_eq!(
            resolve_hle("gameinput.dll", "ordinal#1"),
            Some(game_input_create as *const () as usize)
        );

        unsafe {
            let mut engine_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(xaudio2_create(&mut engine_ptr, 0, 0), 0);
            assert!(!engine_ptr.is_null());

            let mut shape_ctx = crate::acp_channel::ShapeContexts {
                counts: [2, 0, 0, 0, 2, 0],
                arrays: [std::ptr::null_mut(); 6],
                apu: [0; 6],
            };
            assert_eq!(
                crate::acp_channel::allocate_shape_contexts(&mut shape_ctx),
                0
            );
            let arrays = std::ptr::addr_of!(shape_ctx.arrays).read_unaligned();
            let apus = std::ptr::addr_of!(shape_ctx.apu).read_unaligned();
            assert!(!arrays[0].is_null() && apus[0] != 0);
            assert!(!arrays[4].is_null() && apus[4] != 0);
            assert_eq!(crate::acp_channel::release_shape_contexts(), 0);

            let mut old_prot = 0u32;
            // Memory this layer never handed out cannot be re-protected.
            assert_eq!(
                xmem_virtual_protect(0x1000 as *mut c_void, 4096, 0x04, &mut old_prot),
                0
            );
        }
    }

    #[test]
    fn xmem_abi_signatures_hooks_and_scatter_unmap() {
        let _hook_lock = XMEM_HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct ResetHooks;
        impl Drop for ResetHooks {
            fn drop(&mut self) {
                unsafe { xmem_set_allocation_hooks(0, 0) };
            }
        }
        let _reset = ResetHooks;

        assert!(resolve_hle("xmem.dll", "XMemSetAllocationHooks").is_some());
        assert!(resolve_hle("xmem.dll", "XMemAllocDefault").is_some());
        assert!(resolve_hle("xmem.dll", "XMemFreeDefault").is_some());

        // Allocation hooks: install, verify invocation, clear.
        static HOOK_ALLOC_SEEN: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static HOOK_FREE_SEEN: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        unsafe extern "system" fn test_alloc_hook(size: usize, _attrs: u64) -> *mut c_void {
            HOOK_ALLOC_SEEN.store(size, std::sync::atomic::Ordering::SeqCst);
            0xDEAD_BEEFusize as *mut c_void
        }
        unsafe extern "system" fn test_free_hook(ptr: *mut c_void, _attrs: u64) {
            HOOK_FREE_SEEN.store(ptr as usize, std::sync::atomic::Ordering::SeqCst);
        }
        unsafe {
            xmem_set_allocation_hooks(
                test_alloc_hook as *const () as usize,
                test_free_hook as *const () as usize,
            );
            let p = xmem_alloc(1234, 0);
            assert_eq!(p as usize, 0xDEAD_BEEF);
            assert_eq!(
                HOOK_ALLOC_SEEN.load(std::sync::atomic::Ordering::SeqCst),
                1234
            );
            xmem_free(p, 0);
            assert_eq!(
                HOOK_FREE_SEEN.load(std::sync::atomic::Ordering::SeqCst),
                0xDEAD_BEEF
            );
            xmem_set_allocation_hooks(0, 0);

            // XMemTransferMemory(direction, size)
            // Nothing was handed to the system, so nothing can be taken back.
            assert_eq!(xmem_transfer_memory(1, 64 * 1024), 0);

            // XMemGetWorkingSetStatistics(flags, stats) null check
            assert_eq!(
                xmem_get_working_set_statistics(0x1000_0001, std::ptr::null_mut()),
                0
            );
            // Canary guard: only first 16 bytes are written (compatible with 0x50-byte GDK structs).
            let mut stats_buf = [0xAAu8; 0x50];
            let _ = xmem_get_working_set_statistics(0x1000_0001, stats_buf.as_mut_ptr());
            assert!(
                stats_buf[16..].iter().all(|&b| b == 0xAA),
                "XMemGetWorkingSetStatistics must not overwrite bytes past +16"
            );

            // XMemAllocatePhysicalPages(attrs, count_ptr, page_array) null checks & 0-count
            let mut zero_count = 0usize;
            let mut dummy_pfn = 0u64;
            assert_eq!(
                xmem_allocate_physical_pages(0, std::ptr::null_mut(), &mut dummy_pfn),
                0
            );
            assert_eq!(
                xmem_allocate_physical_pages(0, &mut zero_count, &mut dummy_pfn),
                1
            );

            // XMemMapPhysicalPages null base returns null PVOID
            assert!(xmem_map_physical_pages(std::ptr::null_mut(), 1, &dummy_pfn).is_null());

            // XMemMapPhysicalPagesScatter null addresses rejected; 0 pages succeeds
            assert_eq!(
                xmem_map_physical_pages_scatter(std::ptr::null(), 1, std::ptr::null()),
                0
            );
            let addrs = [0x1000_0000usize as *mut c_void];
            assert_eq!(
                xmem_map_physical_pages_scatter(addrs.as_ptr(), 0, std::ptr::null()),
                1
            );
        }
    }

    #[test]
    fn xmem_scatter_rejects_invalid_pfns_before_rebinding_and_releases_aliases() {
        let base = 0x2100_8000_0000usize as *mut c_void;
        let other = base.wrapping_byte_add(XMEM_PAGE_BYTES);
        let slots = [base, other];
        let mut count = 2;
        let mut pages = [0; 2];
        unsafe {
            assert_eq!(
                xmem_allocate_physical_pages(0, &mut count, pages.as_mut_ptr()),
                1
            );
            assert_eq!(
                xmem_map_physical_pages_scatter(slots.as_ptr(), 2, [pages[0]; 2].as_ptr()),
                1
            );
            let invalid = [pages[1], u64::MAX];
            assert_eq!(
                xmem_map_physical_pages_scatter(slots.as_ptr(), 2, invalid.as_ptr()),
                0
            );
            assert!(xmem_map_physical_pages(base, 2, invalid.as_ptr()).is_null());
            assert_eq!(xmem_pfn_view(pages[0]), Some(base as u64));
            // Shown nowhere: an allocated page's bytes go to its home.
            assert_eq!(
                xmem_pfn_view(pages[1]),
                Some(crate::phys_home::home_of(pages[1]))
            );

            assert_eq!(
                xmem_map_physical_pages_scatter(slots.as_ptr(), 1, std::ptr::null()),
                1
            );
            assert_eq!(xmem_pfn_view(pages[0]), Some(other as u64));
            assert_eq!(xmem_free_physical_pages(2, pages.as_ptr()), 1);
            assert_eq!(xmem_pfn_view(pages[0]), None);
            assert_eq!(xmem_pfn_view(pages[1]), None);
        }
    }
}

#[cfg(all(test, windows))]
mod placeholder_tests {
    use super::*;

    /// The title's graphics memory setup (0x141e86440): one placeholder,
    /// split into five pieces with `VirtualFree(MEM_RELEASE |
    /// MEM_PRESERVE_PLACEHOLDER)`, each replaced with `MEM_PHYSICAL`.
    #[test]
    fn title_reserves_splits_and_replaces_a_placeholder() {
        const PAGE: usize = XMEM_PAGE_BYTES;
        let pieces = [2 * PAGE, 3 * PAGE, PAGE, 4 * PAGE, 2 * PAGE];
        let total: usize = pieces.iter().sum();
        let base = unsafe { xmem_virtual_alloc(std::ptr::null_mut(), total, 0x42000, 3, 1) };
        assert!(!base.is_null());
        // A placeholder must be PAGE_NOACCESS.
        assert!(unsafe { xmem_virtual_alloc(std::ptr::null_mut(), PAGE, 0x42000, 3, 4) }.is_null());
        let mut at = base as usize;
        for &len in &pieces[..4] {
            assert_eq!(
                unsafe { kernel_virtual_free(at as *mut c_void, len, 0x8002) },
                1
            );
            at += len;
        }
        let mut at = base as usize;
        for &len in &pieces {
            let got = unsafe { xmem_virtual_alloc(at as *mut c_void, len, 0x2040_6000, 0x27, 4) };
            assert_eq!(got as usize, at);
            at += len;
        }
        // A piece is replaced once, and only at its exact bounds.
        assert!(unsafe { xmem_virtual_alloc(base, pieces[0], 0x2040_6000, 0x27, 4) }.is_null());
        // Given back keeping the placeholder, it can be replaced again.
        assert_eq!(unsafe { kernel_virtual_free(base, 0, 0x8002) }, 1);
        let again = unsafe { xmem_virtual_alloc(base, pieces[0], 0x2040_6000, 0x27, 4) };
        assert_eq!(again, base);
        // Releasing every piece gives the reservation's address space back.
        let mut at = base as usize;
        for &len in &pieces {
            assert!(crate::xmem_reserve::with_table(|t| t.is_base(base as u64)));
            assert_eq!(
                unsafe { kernel_virtual_free(at as *mut c_void, 0, MEM_RELEASE) },
                1
            );
            at += len;
        }
        assert!(!crate::xmem_reserve::with_table(|t| t.is_base(base as u64)));
    }

    #[test]
    fn xmem_va_range_matches_xbox_attribute_bits() {
        assert_eq!(xmem_va_range(0x1_0000, 0), None);
        assert_eq!(
            xmem_va_range(0, XMEM_VA_ATTR_32BIT),
            Some((0, XMEM_LOW_CEILING))
        );
        // Default 64-bit: [4 GiB, 2^40 - 1].
        assert_eq!(xmem_va_range(0, 0), Some((1u64 << 32, (1u64 << 40) - 1)));
        // Bits 12..15 = 3 => 47 - 3 = 44 bits.
        assert_eq!(
            xmem_va_range(0, 3 << 12),
            Some((1u64 << 32, (1u64 << 44) - 1))
        );
        // 0x27 has bit 2 set (32-bit); bits 3..6 must not alter the ceiling.
        assert_eq!(xmem_va_range(0, 0x27), Some((0, XMEM_LOW_CEILING)));
        // 0x23 has bit 2 clear and bits 3..6 = 4, bits 12..15 = 0 => default 40-bit.
        assert_eq!(xmem_va_range(0, 0x23), Some((1u64 << 32, (1u64 << 40) - 1)));
    }

    #[test]
    fn title_memory_is_placed_clear_of_device_addresses() {
        const GIB: u64 = 1 << 30;
        let (lo, hi) = xmem_va_range(0, 0).unwrap();
        assert_eq!(clear_of_device_addresses(lo, hi, GIB), 0x10_0000_0000);
        assert_eq!(clear_of_device_addresses(lo, hi, 16 * GIB), 0x40_0000_0000);
        // Too big for what is left up there: anywhere the title allows.
        assert_eq!(clear_of_device_addresses(lo, hi, 900 * GIB), lo);
        // 32-bit memory stays below 4 GiB.
        assert_eq!(clear_of_device_addresses(0, XMEM_LOW_CEILING, GIB), 0);
        // The title's big window, as it reserves it.
        let len = (16 * GIB) as usize;
        let base =
            unsafe { xmem_virtual_alloc(std::ptr::null_mut(), len, MEM_RESERVE, 0x23, 0x04) };
        assert!(!base.is_null());
        assert!(base as u64 >= 0x40_0000_0000 && base as u64 + len as u64 <= 1 << 40);
        assert_eq!(unsafe { kernel_virtual_free(base, 0, MEM_RELEASE) }, 1);
    }

    #[test]
    fn pages_64k_reservation_acts_as_splittable_placeholder() {
        const PAGE: usize = XMEM_PAGE_BYTES;
        let total = 4 * PAGE;
        // 0x2040_2000 = MEM_RESERVE | PAGES_64K, attributes = 0x23 (64-bit), protect = 0x2404.
        let base =
            unsafe { xmem_virtual_alloc(std::ptr::null_mut(), total, 0x2040_2000, 0x23, 0x2404) };
        assert!(!base.is_null());
        let base_u64 = base as u64;
        assert!(base_u64 >= (1u64 << 32) && base_u64 + (total as u64) <= (1u64 << 40));
        // Split first 2 pages with MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER (0x8002).
        assert_eq!(unsafe { kernel_virtual_free(base, 2 * PAGE, 0x8002) }, 1);
        assert!(crate::xmem_reserve::with_table(|t| t.is_base(base_u64)));
        // Replace both halves with 0x2040_6000 (MEM_RESERVE | PAGES_64K | MEM_REPLACE_PLACEHOLDER).
        let second = (base as usize + 2 * PAGE) as *mut c_void;
        assert_eq!(
            unsafe { xmem_virtual_alloc(base, 2 * PAGE, 0x2040_6000, 0x23, 0x2404) },
            base
        );
        assert_eq!(
            unsafe { xmem_virtual_alloc(second, 2 * PAGE, 0x2040_6000, 0x23, 0x2404) },
            second
        );
        // Release both halves; backing VA reservation is freed only after the last piece.
        assert_eq!(unsafe { kernel_virtual_free(base, 0, MEM_RELEASE) }, 1);
        assert!(crate::xmem_reserve::with_table(|t| t.is_base(base_u64)));
        assert_eq!(unsafe { kernel_virtual_free(second, 0, MEM_RELEASE) }, 1);
        assert!(!crate::xmem_reserve::with_table(|t| t.is_base(base_u64)));
    }

    #[test]
    fn preserve_placeholder_free_on_non_placeholder_reservation_does_not_release_it() {
        const PAGE: usize = XMEM_PAGE_BYTES;
        let base =
            unsafe { xmem_virtual_alloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE, 0x23, 0x04) };
        assert!(!base.is_null());
        let base_u64 = base as u64;
        assert!(crate::xmem_reserve::with_table(|t| t.is_base(base_u64)));
        // MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER on a plain reservation must fail without freeing it.
        assert_eq!(unsafe { kernel_virtual_free(base, PAGE, 0x8002) }, 0);
        assert!(crate::xmem_reserve::with_table(|t| t.is_base(base_u64)));
        assert_eq!(unsafe { kernel_virtual_free(base, 0, MEM_RELEASE) }, 1);
        assert!(!crate::xmem_reserve::with_table(|t| t.is_base(base_u64)));
    }

    #[test]
    fn working_set_limit_uses_console_profile_budget() {
        let expected = crate::config::runtime().console.title_memory_bytes;
        assert_eq!(xmem_title_memory_limit_bytes(), expected);
        assert_ne!(expected, 10 * 1024 * 1024 * 1024);
    }

    #[test]
    fn xmem_win32_heap_and_write_watch_exports_resolve_and_roundtrip_name() {
        for name in [
            "XMemCreateWin32Heap",
            "XMemGetTitleHeap",
            "XMemSetWin32HeapName",
            "XMemGetWin32HeapName",
            "XMemSetOption",
            "XMemGetWriteWatch",
            "XMemResetWriteWatch",
        ] {
            assert!(
                resolve_hle("xmem.dll", name).is_some(),
                "missing xmem.dll!{name}"
            );
        }

        let fake_heap = 0x1234_5678usize as *mut c_void;
        let label = b"TitleHeap";
        assert_eq!(
            unsafe { xmem_set_win32_heap_name(fake_heap, label.as_ptr(), label.len()) },
            1
        );
        let mut needed = 0usize;
        assert_eq!(
            unsafe { xmem_get_win32_heap_name(fake_heap, std::ptr::null_mut(), 0, &mut needed) },
            0
        );
        assert_eq!(needed, label.len() + 1);
        let mut buf = [0u8; 32];
        assert_eq!(
            unsafe {
                xmem_get_win32_heap_name(fake_heap, buf.as_mut_ptr(), buf.len(), &mut needed)
            },
            1
        );
        assert_eq!(&buf[..label.len()], label);
        assert_eq!(buf[label.len()], 0);
    }
}

#[cfg(test)]
mod pre_exposure_tests {
    #[test]
    fn only_a_record_of_inverses_is_said() {
        assert_eq!(
            super::pre_exposure_note([Some([8.0, 0.125]), Some([8.0, 8.0])]),
            "1/pre-exposure 8.00 ?"
        );
        assert_eq!(super::pre_exposure_note([None, None]), "1/pre-exposure ? ?");
    }

    /// Run G295's records at 229 s, one frame apart. The line read one address
    /// from an earlier run and neither through the UMA, so all 962 lines of
    /// that run said `? ?`.
    #[test]
    fn the_exposure_line_reads_the_records_the_passes_name() {
        let said = super::pre_exposure_from(|at| match at {
            0x3_82e5_fff0 => Some([1.453_986_9, 0.687_764_1]),
            0x3_89f7_fc70 => Some([4.465_212, 0.223_953_53]),
            _ => None,
        });
        assert_eq!(said, "1/pre-exposure 1.45 4.47");
    }
}
