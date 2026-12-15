//! Console DirectStorage (`xcrdapi.dll!DStorageGetFactory`): the Xbox
//! `IDStorageFactoryX2`, `IDStorageQueueX2`, `IDStorageFileX` and
//! `IDStorageStatusArrayX` interfaces.
//!
//! Evidence for the layout below, which all agree:
//! - the title binary itself: it asks `DStorageGetFactory` for the factory
//!   id `62959d11-…` (`IDStorageFactoryX2`), calls slot 8 with a 32 MiB size
//!   (`SetStagingBufferSize`) and slot 10 with a 32-byte queue description
//!   whose last word is 1 (`CreateQueue1`, auto-submit disabled), and asks for
//!   the file, status-array and queue ids listed here;
//! - `XSEmu/core/crates/storage/src/abi.rs` (ids, slot order, structures);
//! - `mandy/runtime/shims/dstorage_xs_abi.h` (structures, error codes).
//!
//! Requests reuse the PC path's worker, decompression and landing; only the
//! 72-byte console `DSTORAGE_REQUEST` and its options word are decoded here.

use super::*;

/// A GUID in memory order.
const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> [u8; 16] {
    let a = d1.to_le_bytes();
    let b = d2.to_le_bytes();
    let c = d3.to_le_bytes();
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d4[0], d4[1], d4[2], d4[3], d4[4], d4[5],
        d4[6], d4[7],
    ]
}

pub const IID_FACTORY_X: [u8; 16] = guid(
    0xfb3b54ac,
    0xbf82,
    0x463a,
    [0xb7, 0x77, 0x73, 0x19, 0x58, 0x37, 0x86, 0x4d],
);
pub const IID_FACTORY_X1: [u8; 16] = guid(
    0xc74c2a5b,
    0x1e43,
    0x46a5,
    [0xa2, 0x24, 0x91, 0x16, 0x35, 0x8e, 0x11, 0x18],
);
pub const IID_FACTORY_X2: [u8; 16] = guid(
    0x62959d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
pub const IID_FILE_X: [u8; 16] = guid(
    0x43704f9f,
    0x27c6,
    0x4a9f,
    [0x88, 0x15, 0xd1, 0x65, 0x27, 0x89, 0x4d, 0xf4],
);
pub const IID_STATUS_ARRAY_X: [u8; 16] = guid(
    0xcd66d752,
    0x2786,
    0x44f7,
    [0x90, 0x70, 0xe2, 0xa6, 0xfd, 0xad, 0x3f, 0x1b],
);
pub const IID_QUEUE_X: [u8; 16] = guid(
    0xa3f6649a,
    0x8c2c,
    0x4b3a,
    [0x8b, 0x6e, 0x10, 0x18, 0x6a, 0x04, 0xb9, 0xbc],
);
pub const IID_QUEUE_X1: [u8; 16] = guid(
    0x3c02cb0c,
    0xc050,
    0x4195,
    [0x99, 0xa1, 0xa1, 0xce, 0x94, 0xba, 0x33, 0xc5],
);
pub const IID_QUEUE_X2: [u8; 16] = guid(
    0x3af5c948,
    0x6297,
    0x426c,
    [0xbf, 0xfc, 0x8f, 0x18, 0x95, 0x9f, 0xb8, 0x7b],
);

const FACTORY_IDS: &[[u8; 16]] = &[IID_FACTORY_X, IID_FACTORY_X1, IID_FACTORY_X2];
const QUEUE_IDS: &[[u8; 16]] = &[IID_QUEUE_X, IID_QUEUE_X1, IID_QUEUE_X2];
const FILE_IDS: &[[u8; 16]] = &[IID_FILE_X];
const STATUS_IDS: &[[u8; 16]] = &[IID_STATUS_ARRAY_X];

/// The console's DirectStorage errors (facility 2340, `0x8924_0000 | n`).
pub mod error {
    const fn e(n: u32) -> i32 {
        (0x8924_0000 | n) as i32
    }
    pub const ACCESS_VIOLATION: i32 = e(0x09);
    pub const FILE_NOT_OPEN: i32 = e(0x0B);
    pub const RESERVED_FIELDS: i32 = e(0x0C);
    pub const INVALID_BCPACK_MODE: i32 = e(0x0D);
    pub const INVALID_SWIZZLE_MODE: i32 = e(0x0E);
    pub const INVALID_DESTINATION_SIZE: i32 = e(0x0F);
    pub const INVALID_INTERMEDIATE_SIZE: i32 = e(0x1C);
    pub const INVALID_STAGING_BUFFER_SIZE: i32 = e(0x20);
}

/// Interface families, for `QueryInterface` and creation checks.
const FAMILY_FACTORY: u8 = 0;
const FAMILY_FILE: u8 = 1;
const FAMILY_STATUS: u8 = 2;
const FAMILY_QUEUE: u8 = 3;

const fn family(kind: u8) -> &'static [[u8; 16]] {
    match kind {
        FAMILY_FACTORY => FACTORY_IDS,
        FAMILY_FILE => FILE_IDS,
        FAMILY_STATUS => STATUS_IDS,
        _ => QUEUE_IDS,
    }
}

/// Whether an object of `kind` serves `asked` (a derived interface serves its
/// bases: one object implements the whole chain).
fn serves(kind: u8, asked: &[u8; 16]) -> bool {
    *asked == IID_IUNKNOWN || family(kind).contains(asked)
}

/// Checks a creating call's `riid` (null means "the default interface").
unsafe fn accept_riid(kind: u8, riid: *const c_void) -> Result<[u8; 16], i32> {
    let asked = unsafe { read_iid(riid) };
    if asked == [0; 16] || serves(kind, &asked) {
        Ok(asked)
    } else {
        crate::crash::log_line(&format!(
            "DirectStorage (console): interface {} is not served",
            format_iid(&asked)
        ));
        Err(E_NOINTERFACE)
    }
}

unsafe extern "system" fn xs_qi<const KIND: u8>(
    this: *mut c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() || riid.is_null() {
        return E_INVALIDARG;
    }
    let asked = unsafe { read_iid(riid) };
    unsafe {
        if !serves(KIND, &asked) {
            *out = std::ptr::null_mut();
            crate::crash::log_line(&format!(
                "DirectStorage (console): QueryInterface for unsupported interface {} refused",
                format_iid(&asked)
            ));
            return E_NOINTERFACE;
        }
        (*(this as *const Com<()>))
            .refs
            .fetch_add(1, Ordering::Relaxed);
        *out = this;
    }
    S_OK
}

// ============================================================================
// Files and status arrays
// ============================================================================

/// `HANDLE GetHandle()`: returns a duplicated OS handle (caller owns and closes it; null once closed).
unsafe extern "system" fn xfile_get_handle(this: *mut c_void) -> *mut c_void {
    let f = &unsafe { com::<Arc<FileInner>>(this) }.inner;
    let guard = f.file.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        guard.as_ref().map_or(std::ptr::null_mut(), |file| {
            os::duplicate_handle(file.as_raw_handle())
        })
    }
    #[cfg(not(windows))]
    {
        let _ = guard;
        std::ptr::null_mut()
    }
}

/// `UINT64 GetId()` (slot 7): stable per-file identifier.
unsafe extern "system" fn xfile_get_id(this: *mut c_void) -> u64 {
    let f = &unsafe { com::<Arc<FileInner>>(this) }.inner;
    Arc::as_ptr(f) as u64
}

unsafe extern "system" fn xfile_unimpl_slot() -> i32 {
    E_NOTIMPL
}

static XS_FILE_VTABLE: [Slot; 12] = guarded_vtable!(1, [
    Slot(xs_qi::<FAMILY_FILE> as *const ()),
    Slot(add_ref as *const ()),
    Slot(release::<Arc<FileInner>> as *const ()),
    Slot(file_close as *const ()),
    Slot(xfile_get_handle as *const ()),
    Slot(xfile_unimpl_slot as *const ()),
    Slot(xfile_unimpl_slot as *const ()),
    Slot(xfile_get_id as *const ()),
], guards: [8, 9, 10, 11]);

static XS_STATUS_VTABLE: [Slot; 12] = guarded_vtable!(2, [
    Slot(xs_qi::<FAMILY_STATUS> as *const ()),
    Slot(add_ref as *const ()),
    Slot(release::<Arc<StatusInner>> as *const ()),
    Slot(status_is_complete as *const ()),
    Slot(status_get_hresult as *const ()),
], guards: [5, 6, 7, 8, 9, 10, 11]);

// ============================================================================
// Requests
// ============================================================================

/// The console `DSTORAGE_REQUEST` (72 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RequestX {
    pub options: u64,
    /// The destination address, or with `DestinationIsPhysicalPages` an
    /// array of 64 KiB physical page numbers.
    pub destination: u64,
    /// The offset into the first destination page (low 16 bits).
    pub destination_page_offset: u64,
    pub destination_size: u32,
    /// The `IDStorageFileX`, the source address, or a source page array.
    pub source: u64,
    /// The file offset, or the offset into the first source page.
    pub file_offset: u64,
    pub source_size: u32,
    /// The size between zlib and BCPack when a request has both.
    pub intermediate_size: u32,
    pub cancellation_tag: u64,
    pub name: *const u8,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<RequestX>() == 72);
    assert!(offset_of!(RequestX, destination_size) == 24 && offset_of!(RequestX, source) == 32);
    assert!(
        offset_of!(RequestX, source_size) == 48 && offset_of!(RequestX, intermediate_size) == 52
    );
    assert!(offset_of!(RequestX, cancellation_tag) == 56 && offset_of!(RequestX, name) == 64);
};

/// `DSTORAGE_REQUEST_OPTIONS` bit fields.
mod opt {
    pub const ZLIB: u64 = 1;
    pub const BCPACK_SHIFT: u32 = 1;
    pub const SWIZZLE_SHIFT: u32 = 5;
    pub const DESTINATION_PAGES: u64 = 1 << 21;
    pub const SOURCE_MEMORY: u64 = 1 << 22;
    pub const SOURCE_PAGES: u64 = 1 << 23;
    pub const RESERVED: u64 = !((1 << 24) - 1);
}

/// `STRATA_TRACE_PAGES=1`: physical-page arrays as read at enqueue and again
/// at submit.
pub(super) fn trace_pages_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_TRACE_PAGES").is_ok_and(|v| v == "1"))
}

static PENDING_ARRAYS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Logs the page array at `ptr` (`count` entries) and, at enqueue, keeps it
/// to be logged again at submit.
pub(super) fn trace_pages(when: &str, ptr: usize, count: usize) {
    if !trace_pages_on() {
        return;
    }
    // SAFETY: the title's page array, `count` entries.
    let pfns = unsafe { std::slice::from_raw_parts(ptr as *const u64, count.min(8)) };
    if when == "enqueue" && !pfns.contains(&0) {
        return;
    }
    let named: Vec<String> = pfns
        .iter()
        .map(|&p| {
            format!(
                "{p:#x}@{}",
                crate::thunks::xmem_pfn_view(p).map_or("-".into(), |v| format!("{v:#x}"))
            )
        })
        .collect();
    eprintln!(
        "[strata-pages] {when} {ptr:#x} n={count} [{}]",
        named.join(" ")
    );
    if when == "enqueue" {
        PENDING_ARRAYS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((ptr, count));
    }
}

/// At submit: every array enqueued since, as it reads now.
pub(super) fn trace_pages_submit() {
    if !trace_pages_on() {
        return;
    }
    let all = std::mem::take(&mut *PENDING_ARRAYS.lock().unwrap_or_else(|e| e.into_inner()));
    for (ptr, count) in all {
        trace_pages("submit", ptr, count);
    }
}

/// 64 KiB physical pages (`XMemAllocatePhysicalPages`).
const PAGE_BYTES: u64 = 64 * 1024;

/// A decoded console request, before it is queued.
struct Decoded {
    source: Source,
    format: u8,
    uncompressed: u32,
    intermediate: u32,
    destination: Destination,
}

fn log_once(flag: &AtomicBool, msg: &str) {
    if !flag.swap(true, Ordering::Relaxed) {
        crate::crash::log_line(msg);
    }
}

/// Decodes `r`. `file` turns the source word into an open file, and
/// `pfn_view` a physical page number into the address it is mapped at.
///
/// # Safety
/// With `DestinationIsPhysicalPages`, `r.destination` must point at the
/// request's page numbers.
#[cfg(test)]
unsafe fn decode(
    r: &RequestX,
    file: impl Fn(u64) -> Option<Arc<FileInner>>,
    pfn_view: impl Fn(u64) -> Option<u64>,
) -> Result<Decoded, i32> {
    unsafe { decode_mode(r, file, pfn_view, PageListReadMode::AtEnqueue) }
}

/// [`decode`] with the page-list read mode: `AtSubmit` keeps the PFN array
/// pointer and translates at landing, so a title that rewrites its page table
/// between enqueue and submit lands on the final pages.
///
/// # Safety
/// As [`decode`]; with `AtSubmit` the array must also stay valid until landing.
unsafe fn decode_mode(
    r: &RequestX,
    file: impl Fn(u64) -> Option<Arc<FileInner>>,
    pfn_view: impl Fn(u64) -> Option<u64>,
    mode: PageListReadMode,
) -> Result<Decoded, i32> {
    static SWIZZLE_NOTED: AtomicBool = AtomicBool::new(false);
    let o = r.options;
    if o & opt::RESERVED != 0 {
        return Err(error::RESERVED_FIELDS);
    }
    let zlib = o & opt::ZLIB != 0;
    let bcpack = ((o >> opt::BCPACK_SHIFT) & 0xF) as u8;
    let swizzle = (o >> opt::SWIZZLE_SHIFT) & 0xFFFF;
    if bcpack > 7 {
        return Err(error::INVALID_BCPACK_MODE);
    }
    if swizzle > 4 {
        return Err(error::INVALID_SWIZZLE_MODE);
    }
    if swizzle != 0 {
        // Console swizzle modes reorder 4 KiB blocks for the console's GPU
        // tiling; Strata's resources are linear, so the bytes land as read.
        log_once(
            &SWIZZLE_NOTED,
            "DirectStorage (console): swizzled requests land linearly (Strata textures are linear)",
        );
    }
    let size = r.destination_size;
    if size == 0 {
        return Err(error::INVALID_DESTINATION_SIZE);
    }
    let (format, intermediate) = match (zlib, bcpack) {
        (false, 0) => (COMPRESSION_NONE, 0),
        (true, 0) => (COMPRESSION_ZLIB, 0),
        (false, m) => (COMPRESSION_BCPACK + m - 1, 0),
        (true, m) => {
            if r.intermediate_size == 0 {
                return Err(error::INVALID_INTERMEDIATE_SIZE);
            }
            (COMPRESSION_ZLIB_BCPACK + m - 1, r.intermediate_size)
        }
    };
    let source = if o & opt::SOURCE_PAGES != 0 {
        return Err(E_NOTIMPL);
    } else if o & opt::SOURCE_MEMORY != 0 {
        if r.source == 0 {
            return Err(E_INVALIDARG);
        }
        Source::Memory(r.source as usize, r.source_size)
    } else {
        let f = file(r.source).ok_or(error::FILE_NOT_OPEN)?;
        Source::File(f, r.file_offset, r.source_size)
    };
    let destination = if o & opt::DESTINATION_PAGES != 0 {
        if r.destination == 0 {
            return Err(E_INVALIDARG);
        }
        let first = r.destination_page_offset & 0xFFFF;
        if first >= PAGE_BYTES {
            return Err(E_INVALIDARG);
        }
        let count = (first + u64::from(size)).div_ceil(PAGE_BYTES) as usize;
        trace_pages("enqueue", r.destination as usize, count);
        if mode == PageListReadMode::AtSubmit {
            let list = PageDestinationList::Pfns {
                list_ptr: r.destination as usize,
                count,
                first,
                size,
                view: crate::thunks::xmem_pfn_view,
            };
            return Ok(Decoded {
                source,
                format,
                uncompressed: size,
                intermediate,
                destination: Destination::PageList(list),
            });
        }
        // SAFETY: the caller's page array names every page the bytes reach.
        let pfns = unsafe { std::slice::from_raw_parts(r.destination as *const u64, count) };
        match super::pfn_rows(pfns, first, size, &pfn_view, |_| Vec::new()) {
            Some(d) => d,
            None => {
                static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    let named: Vec<String> = pfns
                        .iter()
                        .map(|&p| {
                            format!(
                                "{p:#x}:{}",
                                pfn_view(p).map_or("-".into(), |v| format!("{v:#x}"))
                            )
                        })
                        .collect();
                    eprintln!(
                        "[strata-dstorage] page destination unresolved: first={first:#x} size={size:#x} pages=[{}]",
                        named.join(" ")
                    );
                }
                return Err(error::ACCESS_VIOLATION);
            }
        }
    } else {
        if r.destination == 0 {
            return Err(E_INVALIDARG);
        }
        Destination::Memory(r.destination as usize, size)
    };
    Ok(Decoded {
        source,
        format,
        uncompressed: size,
        intermediate,
        destination,
    })
}

// ============================================================================
// Queues
// ============================================================================

/// A console queue: the shared queue first (the shared slots read it through
/// the same pointer), then the console description and error event.
#[repr(C)]
pub struct XsQueue {
    base: QueueInner,
    /// `DSTORAGE_QUEUE_DESC1` as created (24-byte desc, then options).
    desc1: [u64; 4],
    error_event: usize,
}

impl Drop for XsQueue {
    fn drop(&mut self) {
        os::close_event(self.error_event);
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    unsafe extern "system" {
        fn CreateEventW(
            attrs: *const c_void,
            manual: i32,
            initial: i32,
            name: *const u16,
        ) -> *mut c_void;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn ResetEvent(h: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn DuplicateHandle(
            src_proc: *mut c_void,
            src_handle: *mut c_void,
            dst_proc: *mut c_void,
            dst_handle: *mut *mut c_void,
            desired_access: u32,
            inherit: i32,
            options: u32,
        ) -> i32;
    }
    const DUPLICATE_SAME_ACCESS: u32 = 2;
    /// A manual-reset event that starts unsignalled.
    pub fn new_event() -> usize {
        // SAFETY: anonymous event with default security.
        unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) as usize }
    }
    pub fn duplicate_handle(h: *mut c_void) -> *mut c_void {
        if h.is_null() {
            return std::ptr::null_mut();
        }
        let mut dup = std::ptr::null_mut();
        // SAFETY: current process handle is always valid; dup receives the duplicated handle.
        let ok = unsafe {
            let proc = GetCurrentProcess();
            DuplicateHandle(proc, h, proc, &mut dup, 0, 0, DUPLICATE_SAME_ACCESS)
        };
        if ok != 0 { dup } else { std::ptr::null_mut() }
    }
    pub fn reset_event(h: usize) {
        if h != 0 {
            // SAFETY: `h` was returned by `CreateEventW`.
            unsafe {
                ResetEvent(h as *mut c_void);
            }
        }
    }
    pub fn close_event(h: usize) {
        if h != 0 {
            // SAFETY: `h` came from `new_event` and is closed once.
            unsafe { CloseHandle(h as *mut c_void) };
        }
    }
}

#[cfg(not(windows))]
mod os {
    use std::ffi::c_void;
    pub fn new_event() -> usize {
        0
    }
    pub fn close_event(_h: usize) {}
    pub fn duplicate_handle(h: *mut c_void) -> *mut c_void {
        h
    }
    pub fn reset_event(_h: usize) {}
}

fn xqueue<'a>(this: *mut c_void) -> &'a XsQueue {
    // SAFETY: called from this queue's own vtable.
    &unsafe { com::<XsQueue>(this) }.inner
}

unsafe extern "system" fn xq_enqueue_request(this: *mut c_void, req: *const RequestX) {
    let q = &xqueue(this).base;
    if req.is_null() {
        q.batch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Op::Error(E_INVALIDARG));
        return;
    }
    let r = unsafe { *req };
    let file = |p: u64| {
        // SAFETY: a non-null source word of a file request is an `IDStorageFileX`.
        (p != 0).then(|| Arc::clone(&unsafe { com::<Arc<FileInner>>(p as *mut c_void) }.inner))
    };
    let mode = page_list_read_mode();
    match unsafe { decode_mode(&r, file, crate::thunks::xmem_pfn_view, mode) } {
        Ok(d) => {
            let aliases = if mode == PageListReadMode::AtEnqueue
                && r.options & opt::DESTINATION_PAGES != 0
            {
                let first = r.destination_page_offset & 0xffff;
                let count = (first + u64::from(r.destination_size)).div_ceil(PAGE_BYTES) as usize;
                let list = PageDestinationList::Pfns {
                    list_ptr: r.destination as usize,
                    count,
                    first,
                    size: r.destination_size,
                    view: crate::thunks::xmem_pfn_view,
                };
                // SAFETY: decode has validated this array while it remains valid at enqueue.
                unsafe { list.snapshot_pfns() }
                    .map_or_else(|_| Vec::new(), |owned| super::pfn_aliases(&owned))
            } else {
                Vec::new()
            };
            push_request(
                q,
                d.source,
                d.format,
                d.uncompressed,
                d.intermediate,
                d.destination,
                r.cancellation_tag,
                aliases,
            )
        }
        Err(hr) => {
            static REJECTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if failure_details_enabled()
                || REJECTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32
            {
                eprintln!(
                    "[strata-dstorage] console request rejected: options=0x{:x} hr=0x{:08x}",
                    r.options, hr as u32
                );
            }
            q.batch
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Op::Error(hr));
        }
    }
}

unsafe extern "system" fn xq_get_error_event(this: *mut c_void) -> *mut c_void {
    os::duplicate_handle(xqueue(this).error_event as *mut c_void)
}

unsafe extern "system" fn xq_retrieve_error_record(this: *mut c_void, out: *mut u32) {
    unsafe { q_retrieve_error_record(this, out) };
    os::reset_event(xqueue(this).error_event);
}

/// Writes the queue description (`bytes` of it), then the empty-slot and
/// until-auto-submit counts reflecting pending enqueued operations.
unsafe fn write_info(q: &XsQueue, out: *mut u8, bytes: usize) {
    let capacity = (q.desc1[1] & 0xFFFF) as u16;
    let pending = q
        .base
        .batch
        .lock()
        .map(|b| b.len().min(usize::from(u16::MAX)) as u16)
        .unwrap_or(0);
    let empty = capacity.saturating_sub(pending);
    let auto_submit_disabled = (q.desc1[3] & 1) != 0;
    let until_auto_submit = if auto_submit_disabled { 0 } else { empty };
    unsafe {
        std::ptr::copy_nonoverlapping(q.desc1.as_ptr() as *const u8, out, bytes);
        (out.add(bytes) as *mut u16).write_unaligned(empty);
        (out.add(bytes + 2) as *mut u16).write_unaligned(until_auto_submit);
    }
}

/// `Query(DSTORAGE_QUEUE_INFO*)`.
unsafe extern "system" fn xq_query(this: *mut c_void, out: *mut u8) {
    if !out.is_null() {
        unsafe { write_info(xqueue(this), out, 24) };
    }
}

/// `Query1(DSTORAGE_QUEUE_INFO1*)`.
unsafe extern "system" fn xq_query1(this: *mut c_void, out: *mut u8) {
    if !out.is_null() {
        unsafe { write_info(xqueue(this), out, 32) };
    }
}

static XS_QUEUE_VTABLE: [Slot; 20] = guarded_vtable!(3, [
    Slot(xs_qi::<FAMILY_QUEUE> as *const ()),
    Slot(add_ref as *const ()),
    Slot(release::<XsQueue> as *const ()),
    Slot(xq_enqueue_request as *const ()),
    Slot(q_enqueue_status as *const ()),
    Slot(q_enqueue_signal as *const ()),
    Slot(q_submit as *const ()),
    Slot(q_cancel as *const ()),
    Slot(q_close as *const ()),
    Slot(xq_get_error_event as *const ()),
    Slot(xq_retrieve_error_record as *const ()),
    Slot(xq_query as *const ()),
    Slot(q_enqueue_set_event as *const ()),
    Slot(xq_query1 as *const ()),
], guards: [14, 15, 16, 17, 18, 19]);

// ============================================================================
// Factory
// ============================================================================

/// Creates a queue from a description of `bytes` (24 or 32).
unsafe fn create_queue(
    desc: *const u8,
    bytes: usize,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    static CAPACITY_NOTED: AtomicBool = AtomicBool::new(false);
    if out.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = std::ptr::null_mut() };
    let iid = match unsafe { accept_riid(FAMILY_QUEUE, riid) } {
        Ok(iid) => iid,
        Err(hr) => return hr,
    };
    let mut desc1 = [0u64; 4];
    unsafe { std::ptr::copy_nonoverlapping(desc, desc1.as_mut_ptr() as *mut u8, bytes) };
    let capacity = (desc1[1] & 0xFFFF) as u16;
    if !(0x80..=0x2000).contains(&capacity) {
        // Requests never wait for queue slots here, so any capacity works.
        log_once(
            &CAPACITY_NOTED,
            &format!(
                "DirectStorage (console): queue capacity {capacity} is outside 128..=8192; accepted"
            ),
        );
    }
    let Some(base) = new_queue_inner(desc1) else {
        return E_FAIL;
    };
    let queue = XsQueue {
        base,
        desc1,
        error_event: os::new_event(),
    };
    unsafe { *out = boxed_as(&XS_QUEUE_VTABLE, iid, queue) };
    S_OK
}

/// `CreateQueue(const DSTORAGE_QUEUE_DESC*, REFIID, void**)`.
unsafe extern "system" fn xf_create_queue(
    _this: *mut c_void,
    desc: *const u8,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { create_queue(desc, 24, riid, out) }
}

/// `CreateQueue1(const DSTORAGE_QUEUE_DESC1*, REFIID, void**)`.
unsafe extern "system" fn xf_create_queue1(
    _this: *mut c_void,
    desc: *const u8,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { create_queue(desc, 32, riid, out) }
}

unsafe extern "system" fn xf_open_file(
    this: *mut c_void,
    path: *const u16,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if let Err(hr) = unsafe { accept_riid(FAMILY_FILE, riid) } {
        if !out.is_null() {
            unsafe { *out = std::ptr::null_mut() };
        }
        return hr;
    }
    unsafe { open_file_as(this, path, riid, out, &XS_FILE_VTABLE) }
}

unsafe extern "system" fn xf_create_status_array(
    _this: *mut c_void,
    capacity: u32,
    _name: *const u8,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if let Err(hr) = unsafe { accept_riid(FAMILY_STATUS, riid) } {
        if !out.is_null() {
            unsafe { *out = std::ptr::null_mut() };
        }
        return hr;
    }
    unsafe { create_status_array_as(capacity, riid, out, &XS_STATUS_VTABLE) }
}

/// `SetCpuAffinity(UINT64)`: the worker threads keep Strata's own affinity.
unsafe extern "system" fn xf_set_cpu_affinity(_this: *mut c_void, _mask: u64) -> i32 {
    S_OK
}

/// Valid staging buffer sizes: 0, or 16 to 32 MiB in 4 MiB steps.
pub fn staging_size_valid(size: u32) -> bool {
    const MIB: u32 = 1 << 20;
    size == 0 || ((16 * MIB..=32 * MIB).contains(&size) && size.is_multiple_of(4 * MIB))
}

/// `SetStagingBufferSize(UINT32)`: validated; Strata's staging is per request.
unsafe extern "system" fn xf_set_staging_buffer_size(_this: *mut c_void, size: u32) -> i32 {
    if staging_size_valid(size) {
        S_OK
    } else {
        error::INVALID_STAGING_BUFFER_SIZE
    }
}

/// `GetStats(DSTORAGE_STATS*)`: no counters are kept, so all read zero.
unsafe extern "system" fn xf_get_stats(_this: *mut c_void, out: *mut u8) {
    if !out.is_null() {
        unsafe { std::ptr::write_bytes(out, 0, 256) };
    }
}

static XS_FACTORY_VTABLE: [Slot; 16] = guarded_vtable!(0, [
    Slot(xs_qi::<FAMILY_FACTORY> as *const ()),
    Slot(add_ref as *const ()),
    Slot(release::<FactoryInner> as *const ()),
    Slot(xf_create_queue as *const ()),
    Slot(xf_open_file as *const ()),
    Slot(xf_create_status_array as *const ()),
    Slot(xf_set_cpu_affinity as *const ()),
    Slot(f_void as *const ()), // SetDebugFlags
    Slot(xf_set_staging_buffer_size as *const ()),
    Slot(xf_get_stats as *const ()),
    Slot(xf_create_queue1 as *const ()),
], guards: [11, 12, 13, 14, 15]);

/// `xcrdapi.dll!DStorageGetFactory(REFIID, void**)`: the console factory.
///
/// # Safety
/// `riid` is null or points at an IID; `out` is null or writable.
pub unsafe extern "system" fn get_factory(riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = std::ptr::null_mut() };
    let iid = match unsafe { accept_riid(FAMILY_FACTORY, riid) } {
        Ok(iid) => iid,
        Err(hr) => return hr,
    };
    let vfs = crate::vfs::global()
        .read()
        .map(|v| v.clone())
        .unwrap_or_default();
    unsafe { *out = boxed_as(&XS_FACTORY_VTABLE, iid, FactoryInner { vfs }) };
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    type Fn3 =
        unsafe extern "system" fn(*mut c_void, *const u8, *const c_void, *mut *mut c_void) -> i32;

    unsafe fn slot<T: Copy>(p: *mut c_void, i: usize) -> T {
        unsafe {
            let vt = *(p as *const *const Slot);
            std::mem::transmute_copy(&(*vt.add(i)).0)
        }
    }

    unsafe fn release_obj(p: *mut c_void) {
        unsafe { slot::<unsafe extern "system" fn(*mut c_void) -> u32>(p, 2)(p) };
    }

    #[test]
    fn ids_match_the_titles_own() {
        // The ids `vice_game.exe` passes, read from its .rdata.
        assert_eq!(
            format_iid(&IID_FACTORY_X2),
            "{62959D11-D45F-4884-A0A3-F7862EA243AE}"
        );
        assert_eq!(
            format_iid(&IID_QUEUE_X1),
            "{3C02CB0C-C050-4195-99A1-A1CE94BA33C5}"
        );
        assert_eq!(
            format_iid(&IID_STATUS_ARRAY_X),
            "{CD66D752-2786-44F7-9070-E2A6FDAD3F1B}"
        );
        assert_eq!(
            format_iid(&IID_FILE_X),
            "{43704F9F-27C6-4A9F-8815-D16527894DF4}"
        );
    }

    #[test]
    fn staging_sizes() {
        for ok in [0, 16 << 20, 20 << 20, 32 << 20] {
            assert!(staging_size_valid(ok));
        }
        for bad in [1, 8 << 20, 18 << 20, 36 << 20] {
            assert!(!staging_size_valid(bad));
        }
    }

    fn req(options: u64) -> RequestX {
        RequestX {
            options,
            destination: 0x1000,
            destination_page_offset: 0,
            destination_size: 4096,
            source: 0x2000,
            file_offset: 0,
            source_size: 100,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        }
    }

    fn no_file(_: u64) -> Option<Arc<FileInner>> {
        None
    }

    #[test]
    fn options_select_formats_and_sources() {
        let mem = opt::SOURCE_MEMORY;
        let d = unsafe { decode(&req(mem), no_file, |_| None) }.unwrap();
        assert_eq!(d.format, COMPRESSION_NONE);
        assert!(matches!(d.source, Source::Memory(0x2000, 100)));
        assert!(matches!(d.destination, Destination::Memory(0x1000, 4096)));
        let d = unsafe { decode(&req(mem | opt::ZLIB), no_file, |_| None) }.unwrap();
        assert_eq!(d.format, COMPRESSION_ZLIB);
        let d = unsafe { decode(&req(mem | (7 << opt::BCPACK_SHIFT)), no_file, |_| None) }.unwrap();
        assert_eq!(d.format, 0x87);
        // zlib + BCPack needs the intermediate size.
        let both = mem | opt::ZLIB | (1 << opt::BCPACK_SHIFT);
        assert_eq!(
            unsafe { decode(&req(both), no_file, |_| None) }.err(),
            Some(error::INVALID_INTERMEDIATE_SIZE)
        );
        let mut r = req(both);
        r.intermediate_size = 2048;
        let d = unsafe { decode(&r, no_file, |_| None) }.unwrap();
        assert_eq!((d.format, d.intermediate), (COMPRESSION_ZLIB_BCPACK, 2048));
        // A file request without a file.
        assert_eq!(
            unsafe { decode(&req(0), no_file, |_| None) }.err(),
            Some(error::FILE_NOT_OPEN)
        );
        assert_eq!(
            unsafe { decode(&req(mem | (1 << 30)), no_file, |_| None) }.err(),
            Some(error::RESERVED_FIELDS)
        );
        assert_eq!(
            unsafe { decode(&req(mem | (8 << opt::BCPACK_SHIFT)), no_file, |_| None) }.err(),
            Some(error::INVALID_BCPACK_MODE)
        );
    }

    #[test]
    fn page_destinations_scatter_through_mapped_views() {
        let pfns = [7u64, 9];
        let mut r = req(opt::SOURCE_MEMORY | opt::DESTINATION_PAGES);
        r.destination = pfns.as_ptr() as u64;
        r.destination_page_offset = 0xF000;
        r.destination_size = 0x2000; // 4 KiB in page 7, 4 KiB in page 9.
        let view = |pfn: u64| Some(pfn << 20);
        let d = unsafe { decode(&r, no_file, view) }.unwrap();
        let Destination::Rows(rows) = d.destination else {
            panic!("expected rows");
        };
        assert_eq!(rows, vec![((7 << 20) + 0xF000, 0x1000), (9 << 20, 0x1000)]);
        // An unmapped page fails instead of landing anywhere.
        assert_eq!(
            unsafe { decode(&r, no_file, |_| None) }.err(),
            Some(error::ACCESS_VIOLATION)
        );
    }

    #[test]
    fn page_destinations_defer_the_pfn_array_at_submit_mode() {
        let pfns = [7u64, 9];
        let mut r = req(opt::SOURCE_MEMORY | opt::DESTINATION_PAGES);
        r.destination = pfns.as_ptr() as u64;
        r.destination_page_offset = 0xF000;
        r.destination_size = 0x2000;
        // No view is consulted at decode time, so unmapped pages still decode.
        let d = unsafe { decode_mode(&r, no_file, |_| None, PageListReadMode::AtSubmit) }.unwrap();
        let Destination::PageList(PageDestinationList::Pfns {
            count, first, size, ..
        }) = d.destination
        else {
            panic!("expected a deferred pfn list");
        };
        assert_eq!((count, first, size), (2, 0xF000, 0x2000));
    }

    #[test]
    fn factory_slots_follow_the_console_layout() {
        let mut f = std::ptr::null_mut();
        let iid = IID_FACTORY_X2;
        assert_eq!(unsafe { get_factory(iid.as_ptr().cast(), &mut f) }, S_OK);
        unsafe {
            // Slot 8: SetStagingBufferSize, as the title calls it.
            let set_staging: unsafe extern "system" fn(*mut c_void, u32) -> i32 = slot(f, 8);
            assert_eq!(set_staging(f, 0x200_0000), S_OK);
            assert_eq!(set_staging(f, 3), error::INVALID_STAGING_BUFFER_SIZE);
            // Slot 10: CreateQueue1, with the title's description shape.
            let name = c"q";
            let desc: [u64; 4] = [1, 0x80 | (1 << 16), name.as_ptr() as u64, 1];
            let mut q = std::ptr::null_mut();
            let create1: Fn3 = slot(f, 10);
            assert_eq!(
                create1(
                    f,
                    desc.as_ptr().cast(),
                    IID_QUEUE_X1.as_ptr().cast(),
                    &mut q
                ),
                S_OK
            );
            // Query1 echoes the description and capacity.
            let mut info = [0u8; 40];
            let query1: unsafe extern "system" fn(*mut c_void, *mut u8) = slot(q, 13);
            query1(q, info.as_mut_ptr());
            assert_eq!(
                &info[..32],
                std::slice::from_raw_parts(desc.as_ptr().cast::<u8>(), 32)
            );
            assert_eq!(u16::from_le_bytes([info[32], info[33]]), 0x80);
            // A memory -> memory request through the console request layout.
            let src = [0xABu8; 64];
            let mut dst = [0u8; 64];
            let r = RequestX {
                options: opt::SOURCE_MEMORY,
                destination: dst.as_mut_ptr() as u64,
                destination_page_offset: 0,
                destination_size: 64,
                source: src.as_ptr() as u64,
                file_offset: 0,
                source_size: 64,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            };
            let mut status = std::ptr::null_mut();
            let create_status: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const u8,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = slot(f, 5);
            assert_eq!(
                create_status(
                    f,
                    1,
                    std::ptr::null(),
                    IID_STATUS_ARRAY_X.as_ptr().cast(),
                    &mut status
                ),
                S_OK
            );
            slot::<unsafe extern "system" fn(*mut c_void, *const RequestX)>(q, 3)(q, &r);
            slot::<unsafe extern "system" fn(*mut c_void, *mut c_void, u32)>(q, 4)(q, status, 0);
            slot::<unsafe extern "system" fn(*mut c_void)>(q, 6)(q);
            xqueue(q).base.wait_idle(1);
            let is_complete: unsafe extern "system" fn(*mut c_void, u32) -> u8 = slot(status, 3);
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> i32 = slot(status, 4);
            assert_eq!((is_complete(status, 0), hresult(status, 0)), (1, S_OK));
            assert_eq!(dst, src);
            // The error event is a real handle on Windows.
            let ev: unsafe extern "system" fn(*mut c_void) -> *mut c_void = slot(q, 9);
            assert_eq!(ev(q).is_null(), cfg!(not(windows)));
            release_obj(status);
            release_obj(q);
            release_obj(f);
        }
    }

    #[test]
    fn pc_ids_are_refused() {
        let pc_factory: [u8; 16] = guid(
            0x6924ea0c,
            0xc3cd,
            0x4826,
            [0xb1, 0x0a, 0xf6, 0x4f, 0x4e, 0xd9, 0x27, 0xc1],
        );
        let mut f = std::ptr::null_mut();
        assert_eq!(
            unsafe { get_factory(pc_factory.as_ptr().cast(), &mut f) },
            E_NOINTERFACE
        );
        assert!(f.is_null());
    }
}
