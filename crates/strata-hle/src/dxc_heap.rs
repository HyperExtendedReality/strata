//! Per-worker DXC COM `IMalloc` heap isolation.
//!
//! DXC allocates through the COM `IMalloc` allocator passed to `DxcCreateInstance2`.
//! By default it uses the process task allocator, causing fragmentation and retained
//! commit across parallel shader compiles. `WorkerHeap` wraps a dedicated OS heap
//! (`HeapCreate(0, 0, 0)` on Windows) behind a COM `IMalloc` object; when the worker
//! releases its compiler and no live allocations or external refs remain, `WorkerHeap::end`
//! destroys the entire heap and returns all commit to the OS.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

pub const S_OK: i32 = 0;
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
pub const E_POINTER: i32 = 0x8000_4003u32 as i32;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const IID_IUNKNOWN: Guid = Guid {
    data1: 0,
    data2: 0,
    data3: 0,
    data4: [0xC0, 0, 0, 0, 0, 0, 0, 0x46],
};

pub const IID_IMALLOC: Guid = Guid {
    data1: 2,
    data2: 0,
    data3: 0,
    data4: [0xC0, 0, 0, 0, 0, 0, 0, 0x46],
};

#[cfg(windows)]
unsafe extern "system" {
    fn HeapCreate(flOptions: u32, dwInitialSize: usize, dwMaximumSize: usize) -> *mut c_void;
    fn HeapDestroy(hHeap: *mut c_void) -> i32;
    fn HeapAlloc(hHeap: *mut c_void, dwFlags: u32, dwBytes: usize) -> *mut c_void;
    fn HeapReAlloc(
        hHeap: *mut c_void,
        dwFlags: u32,
        lpMem: *mut c_void,
        dwBytes: usize,
    ) -> *mut c_void;
    fn HeapFree(hHeap: *mut c_void, dwFlags: u32, lpMem: *mut c_void) -> i32;
    fn HeapSize(hHeap: *mut c_void, dwFlags: u32, lpMem: *const c_void) -> usize;
    fn HeapValidate(hHeap: *mut c_void, dwFlags: u32, lpMem: *const c_void) -> i32;
    fn HeapCompact(hHeap: *mut c_void, dwFlags: u32) -> usize;
}

static MADE: AtomicU64 = AtomicU64::new(0);
static ENDED: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static CHECK: AtomicBool = AtomicBool::new(false);
static FOREIGN: AtomicU64 = AtomicU64::new(0);

/// Enable/disable per-block `HeapValidate` check before free/realloc to detect foreign blocks.
pub fn check(on: bool) {
    CHECK.store(on, Relaxed);
}

/// Number of foreign blocks detected when `check(true)` is enabled.
pub fn foreign() -> u64 {
    FOREIGN.load(Relaxed)
}

/// `(heaps_made, heaps_destroyed, live_bytes_across_all_heaps)`.
pub fn counts() -> (u64, u64, usize) {
    (MADE.load(Relaxed), ENDED.load(Relaxed), BYTES.load(Relaxed))
}

#[repr(C)]
struct Vtbl {
    query_interface: unsafe extern "system" fn(*mut Malloc, *const Guid, *mut *mut c_void) -> i32,
    add_ref: unsafe extern "system" fn(*mut Malloc) -> u32,
    release: unsafe extern "system" fn(*mut Malloc) -> u32,
    alloc: unsafe extern "system" fn(*mut Malloc, usize) -> *mut c_void,
    realloc: unsafe extern "system" fn(*mut Malloc, *mut c_void, usize) -> *mut c_void,
    free: unsafe extern "system" fn(*mut Malloc, *mut c_void),
    get_size: unsafe extern "system" fn(*mut Malloc, *mut c_void) -> usize,
    did_alloc: unsafe extern "system" fn(*mut Malloc, *mut c_void) -> i32,
    heap_minimize: unsafe extern "system" fn(*mut Malloc),
}

static VTBL: Vtbl = Vtbl {
    query_interface,
    add_ref,
    release,
    alloc,
    realloc,
    free,
    get_size,
    did_alloc,
    heap_minimize,
};

#[repr(C)]
struct Malloc {
    vtbl: *const Vtbl,
    refs: AtomicU32,
    heap: usize,
    live: AtomicUsize,
    bytes: AtomicUsize,
    peak: AtomicUsize,
}

impl Malloc {
    #[cfg(windows)]
    fn heap_handle(&self) -> *mut c_void {
        self.heap as *mut c_void
    }

    #[cfg(windows)]
    unsafe fn block_size(&self, p: *mut c_void) -> usize {
        match unsafe { HeapSize(self.heap_handle(), 0, p) } {
            usize::MAX => 0,
            n => n,
        }
    }

    #[cfg(windows)]
    unsafe fn is_foreign(&self, p: *mut c_void) -> bool {
        let foreign = CHECK.load(Relaxed) && unsafe { HeapValidate(self.heap_handle(), 0, p) } == 0;
        if foreign {
            FOREIGN.fetch_add(1, Relaxed);
        }
        foreign
    }

    fn grew(&self, by: usize) {
        let now = self.bytes.fetch_add(by, Relaxed) + by;
        self.peak.fetch_max(now, Relaxed);
        BYTES.fetch_add(by, Relaxed);
    }

    fn shrank(&self, by: usize) {
        self.bytes.fetch_sub(by, Relaxed);
        BYTES.fetch_sub(by, Relaxed);
    }
}

unsafe extern "system" fn query_interface(
    this: *mut Malloc,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    unsafe {
        if *iid == IID_IUNKNOWN || *iid == IID_IMALLOC {
            add_ref(this);
            *out = this.cast();
            return S_OK;
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut Malloc) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut Malloc) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Relaxed) - 1 };
    if left == 0 {
        unsafe {
            let m = Box::from_raw(this);
            BYTES.fetch_sub(m.bytes.load(Relaxed), Relaxed);
            #[cfg(windows)]
            {
                HeapDestroy(m.heap_handle());
            }
            ENDED.fetch_add(1, Relaxed);
        }
    }
    left
}

unsafe extern "system" fn alloc(this: *mut Malloc, bytes: usize) -> *mut c_void {
    #[cfg(windows)]
    unsafe {
        let m = &*this;
        let p = HeapAlloc(m.heap_handle(), 0, bytes);
        if !p.is_null() {
            m.live.fetch_add(1, Relaxed);
            m.grew(m.block_size(p));
        }
        p
    }
    #[cfg(not(windows))]
    {
        let _ = (this, bytes);
        std::ptr::null_mut()
    }
}

unsafe extern "system" fn realloc(
    this: *mut Malloc,
    p: *mut c_void,
    bytes: usize,
) -> *mut c_void {
    if p.is_null() {
        return unsafe { alloc(this, bytes) };
    }
    if bytes == 0 {
        unsafe { free(this, p) };
        return std::ptr::null_mut();
    }
    #[cfg(windows)]
    unsafe {
        let m = &*this;
        if m.is_foreign(p) {
            return std::ptr::null_mut();
        }
        let old = m.block_size(p);
        let q = HeapReAlloc(m.heap_handle(), 0, p, bytes);
        if !q.is_null() {
            m.shrank(old);
            m.grew(m.block_size(q));
        }
        q
    }
    #[cfg(not(windows))]
    {
        let _ = (this, p, bytes);
        std::ptr::null_mut()
    }
}

unsafe extern "system" fn free(this: *mut Malloc, p: *mut c_void) {
    if p.is_null() {
        return;
    }
    #[cfg(windows)]
    unsafe {
        let m = &*this;
        if m.is_foreign(p) {
            return;
        }
        let size = m.block_size(p);
        if HeapFree(m.heap_handle(), 0, p) != 0 {
            m.live.fetch_sub(1, Relaxed);
            m.shrank(size);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, p);
}

unsafe extern "system" fn get_size(this: *mut Malloc, p: *mut c_void) -> usize {
    if p.is_null() {
        return usize::MAX;
    }
    #[cfg(windows)]
    unsafe {
        HeapSize((*this).heap_handle(), 0, p)
    }
    #[cfg(not(windows))]
    {
        let _ = (this, p);
        usize::MAX
    }
}

unsafe extern "system" fn did_alloc(_this: *mut Malloc, _p: *mut c_void) -> i32 {
    -1
}

unsafe extern "system" fn heap_minimize(this: *mut Malloc) {
    #[cfg(windows)]
    unsafe {
        HeapCompact((*this).heap_handle(), 0);
    }
    #[cfg(not(windows))]
    let _ = this;
}

/// A DXC compile worker's isolated OS heap and COM `IMalloc` interface.
pub struct WorkerHeap {
    m: *mut Malloc,
}

// SAFETY: Win32 HeapCreate(0, ...) creates a serialized thread-safe heap and Malloc uses atomics.
unsafe impl Send for WorkerHeap {}

impl WorkerHeap {
    /// Creates a new isolated worker heap. Returns `None` if `HeapCreate` fails.
    pub fn new() -> Option<Self> {
        #[cfg(windows)]
        let heap = {
            let h = unsafe { HeapCreate(0, 0, 0) };
            if h.is_null() {
                return None;
            }
            h as usize
        };
        #[cfg(not(windows))]
        let heap = 1usize;

        MADE.fetch_add(1, Relaxed);
        let m = Malloc {
            vtbl: &VTBL,
            refs: AtomicU32::new(1),
            heap,
            live: AtomicUsize::new(0),
            bytes: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        };
        Some(Self {
            m: Box::into_raw(Box::new(m)),
        })
    }

    /// Raw `IMalloc*` pointer suitable for `DxcCreateInstance2`.
    pub fn imalloc(&self) -> *mut c_void {
        self.m.cast()
    }

    /// `(live_blocks, live_bytes)` currently allocated in this heap.
    pub fn live(&self) -> (usize, usize) {
        let m = unsafe { &*self.m };
        (m.live.load(Relaxed), m.bytes.load(Relaxed))
    }

    /// External COM references to the `IMalloc` (excluding the worker's own reference).
    pub fn held(&self) -> u32 {
        unsafe { &*self.m }.refs.load(Relaxed).saturating_sub(1)
    }

    /// Peak bytes simultaneously allocated in this heap.
    pub fn peak(&self) -> usize {
        unsafe { &*self.m }.peak.load(Relaxed)
    }

    /// Destroys the heap and returns its peak byte usage if nothing is allocated and no
    /// external COM references remain. Otherwise returns `Err(self)` so the worker keeps it.
    pub fn end(self) -> Result<usize, Self> {
        if self.held() != 0 || self.live().0 != 0 {
            return Err(self);
        }
        Ok(self.peak())
    }
}

impl Drop for WorkerHeap {
    fn drop(&mut self) {
        unsafe {
            release(self.m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(windows)]
    fn worker_heap_lifecycle_and_imalloc_accounting() {
        let heap = WorkerHeap::new().expect("HeapCreate should succeed");
        let m = heap.imalloc() as *mut Malloc;
        unsafe {
            let a = alloc(m, 100);
            let b = alloc(m, 0);
            assert!(!a.is_null() && !b.is_null());
            assert_eq!(heap.live().0, 2);
            assert!(heap.live().1 >= 100 && get_size(m, a) >= 100);

            let a = realloc(m, a, 1 << 20);
            assert!(!a.is_null() && heap.live().0 == 2 && heap.live().1 >= 1 << 20);

            let c = realloc(m, std::ptr::null_mut(), 64);
            assert_eq!(heap.live().0, 3);
            assert!(realloc(m, c, 0).is_null());

            free(m, a);
            free(m, std::ptr::null_mut());
            let heap = heap.end().err().expect("a block is still live");

            free(m, b);
            assert_eq!(heap.live(), (0, 0));

            let mut out = std::ptr::null_mut();
            assert_eq!(query_interface(m, &IID_IMALLOC, &mut out), S_OK);
            assert_eq!((out, heap.held()), (m.cast(), 1));
            let heap = heap.end().err().expect("external IMalloc ref is held");

            assert_eq!(
                query_interface(
                    m,
                    &Guid {
                        data1: 9,
                        ..IID_IMALLOC
                    },
                    &mut out
                ),
                E_NOINTERFACE
            );
            assert_eq!(release(m), 1);

            let (ended_before, peak) = (counts().1, heap.peak());
            assert_eq!(heap.end().ok(), Some(peak));
            assert!(peak >= 1 << 20 && counts().1 > ended_before);
        }
    }
}
