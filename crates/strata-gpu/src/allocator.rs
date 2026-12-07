//! Host allocator selection (`STRATA_ALLOC`) & anti-pattern guard (Item 40, Section 11).
//!
//! Supports `STRATA_ALLOC=system` opt-out and dynamic `mimalloc.dll` dispatch on Windows
//! via [`StrataAllocator`] (`GlobalAlloc`).
//! Hard invariant (Section 11): NEVER call `mi_collect(true)` or `SetProcessWorkingSetSize(-1)`
//! periodically—those trigger immediate page-fault storms and 1–2 s stalls.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering};

pub use crate::vram::{
    PLACEMENT_BLOCK_BYTES, PLACEMENT_GRANULARITY_BYTES, PLACEMENT_SPARE_HEAPS, PlacementPool,
    PlacementSuballoc, VkPlacementPool,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostAllocatorKind {
    System,
    MimallocDynamic,
}

/// Parsed `STRATA_ALLOC` environment preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocatorPreference {
    /// Default: use `mimalloc.dll` when loaded, otherwise fall back to system allocator.
    Auto,
    /// Explicit opt-out (`STRATA_ALLOC=system`).
    System,
    /// Explicit opt-in (`STRATA_ALLOC=mimalloc`); falls back to system if unavailable.
    Mimalloc,
}

/// Parses a `STRATA_ALLOC` value into an [`AllocatorPreference`].
pub fn parse_allocator_preference(raw: Option<&str>) -> AllocatorPreference {
    match raw.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("system") => AllocatorPreference::System,
        Some(v) if v.eq_ignore_ascii_case("mimalloc") => AllocatorPreference::Mimalloc,
        _ => AllocatorPreference::Auto,
    }
}

/// Pure resolver for host allocator selection given the env value and DLL availability.
pub fn resolve_host_allocator(
    env_val: Option<&str>,
    mimalloc_available: bool,
) -> HostAllocatorKind {
    match parse_allocator_preference(env_val) {
        AllocatorPreference::System => HostAllocatorKind::System,
        AllocatorPreference::Auto | AllocatorPreference::Mimalloc => {
            if mimalloc_available {
                HostAllocatorKind::MimallocDynamic
            } else {
                HostAllocatorKind::System
            }
        }
    }
}

/// Resolves the configured host allocator mode from `STRATA_ALLOC`.
pub fn selected_host_allocator() -> HostAllocatorKind {
    let env_val = crate::envx::var("STRATA_ALLOC").ok();
    #[cfg(windows)]
    let available = has_mimalloc_dll();
    #[cfg(not(windows))]
    let available = false;
    resolve_host_allocator(env_val.as_deref(), available)
}

#[cfg(windows)]
fn has_mimalloc_dll() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleA(name: *const i8) -> *mut std::ffi::c_void;
    }
    unsafe { !GetModuleHandleA(c"mimalloc.dll".as_ptr()).is_null() }
}

/// Section 11 invariant: periodic aggressive working-set trimming is forbidden.
pub const ALLOW_PERIODIC_WORKING_SET_TRIM: bool = false;

const STATE_UNINIT: u8 = 0;
const STATE_INITING: u8 = 1;
const STATE_SYSTEM: u8 = 2;
const STATE_MIMALLOC: u8 = 3;

#[cfg(windows)]
type MiMallocAlignedFn = unsafe extern "C" fn(usize, usize) -> *mut u8;
#[cfg(windows)]
type MiZallocAlignedFn = unsafe extern "C" fn(usize, usize) -> *mut u8;
#[cfg(windows)]
type MiReallocAlignedFn = unsafe extern "C" fn(*mut u8, usize, usize) -> *mut u8;
#[cfg(windows)]
type MiFreeFn = unsafe extern "C" fn(*mut u8);

/// Allocation-free, reentrancy-safe `GlobalAlloc` that dispatches to `mimalloc.dll`
/// when present and not opted out via `STRATA_ALLOC=system`, and falls back to `System`.
pub struct StrataAllocator {
    state: AtomicU8,
    mi_malloc_aligned: AtomicPtr<std::ffi::c_void>,
    mi_zalloc_aligned: AtomicPtr<std::ffi::c_void>,
    mi_realloc_aligned: AtomicPtr<std::ffi::c_void>,
    mi_free: AtomicPtr<std::ffi::c_void>,
}

impl Default for StrataAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl StrataAllocator {
    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(STATE_UNINIT),
            mi_malloc_aligned: AtomicPtr::new(std::ptr::null_mut()),
            mi_zalloc_aligned: AtomicPtr::new(std::ptr::null_mut()),
            mi_realloc_aligned: AtomicPtr::new(std::ptr::null_mut()),
            mi_free: AtomicPtr::new(std::ptr::null_mut()),
        }
    }

    /// Returns the active backend after lazy initialization.
    pub fn active_kind(&self) -> HostAllocatorKind {
        match self.ensure_init() {
            STATE_MIMALLOC => HostAllocatorKind::MimallocDynamic,
            _ => HostAllocatorKind::System,
        }
    }

    #[inline]
    fn ensure_init(&self) -> u8 {
        let s = self.state.load(Ordering::Acquire);
        if s >= STATE_SYSTEM {
            return s;
        }
        if self
            .state
            .compare_exchange(
                STATE_UNINIT,
                STATE_INITING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            // Another thread is probing. Falling back to System here would hand out
            // a System pointer that a later `mi_free` (state flips to mimalloc)
            // would receive, so wait for the probe (allocation-free, short).
            for _ in 0..1_000_000u32 {
                let s = self.state.load(Ordering::Acquire);
                if s >= STATE_SYSTEM {
                    return s;
                }
                std::hint::spin_loop();
            }
            return STATE_SYSTEM;
        }
        let resolved = self.probe_backend();
        self.state.store(resolved, Ordering::Release);
        resolved
    }

    #[cfg(windows)]
    fn probe_backend(&self) -> u8 {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleA(name: *const i8) -> *mut std::ffi::c_void;
            fn GetProcAddress(
                module: *mut std::ffi::c_void,
                name: *const i8,
            ) -> *mut std::ffi::c_void;
            fn GetEnvironmentVariableA(name: *const i8, buf: *mut u8, size: u32) -> u32;
        }
        // Allocation-free STRATA_ALLOC check so we never recurse into GlobalAlloc.
        let mut buf = [0u8; 32];
        let len = unsafe {
            GetEnvironmentVariableA(c"STRATA_ALLOC".as_ptr(), buf.as_mut_ptr(), buf.len() as u32)
        } as usize;
        if len > 0 && len < buf.len() {
            if let Ok(val) = std::str::from_utf8(&buf[..len]) {
                if parse_allocator_preference(Some(val)) == AllocatorPreference::System {
                    return STATE_SYSTEM;
                }
            }
        }
        let module = unsafe { GetModuleHandleA(c"mimalloc.dll".as_ptr()) };
        if module.is_null() {
            return STATE_SYSTEM;
        }
        let malloc_fn = unsafe { GetProcAddress(module, c"mi_malloc_aligned".as_ptr()) };
        let zalloc_fn = unsafe { GetProcAddress(module, c"mi_zalloc_aligned".as_ptr()) };
        let realloc_fn = unsafe { GetProcAddress(module, c"mi_realloc_aligned".as_ptr()) };
        let free_fn = unsafe { GetProcAddress(module, c"mi_free".as_ptr()) };
        if malloc_fn.is_null() || free_fn.is_null() {
            return STATE_SYSTEM;
        }
        self.mi_malloc_aligned.store(malloc_fn, Ordering::Relaxed);
        self.mi_zalloc_aligned.store(zalloc_fn, Ordering::Relaxed);
        self.mi_realloc_aligned.store(realloc_fn, Ordering::Relaxed);
        self.mi_free.store(free_fn, Ordering::Relaxed);
        STATE_MIMALLOC
    }

    #[cfg(not(windows))]
    fn probe_backend(&self) -> u8 {
        STATE_SYSTEM
    }
}

unsafe impl GlobalAlloc for StrataAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        #[cfg(windows)]
        if self.ensure_init() == STATE_MIMALLOC {
            let ptr = self.mi_malloc_aligned.load(Ordering::Relaxed);
            if !ptr.is_null() {
                let f: MiMallocAlignedFn = std::mem::transmute(ptr);
                return f(layout.size(), layout.align());
            }
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        #[cfg(windows)]
        if self.ensure_init() == STATE_MIMALLOC {
            let ptr = self.mi_zalloc_aligned.load(Ordering::Relaxed);
            if !ptr.is_null() {
                let f: MiZallocAlignedFn = std::mem::transmute(ptr);
                return f(layout.size(), layout.align());
            }
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        #[cfg(windows)]
        if self.ensure_init() == STATE_MIMALLOC {
            let fn_ptr = self.mi_realloc_aligned.load(Ordering::Relaxed);
            if !fn_ptr.is_null() {
                let f: MiReallocAlignedFn = std::mem::transmute(fn_ptr);
                return f(ptr, new_size, layout.align());
            }
        }
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        #[cfg(windows)]
        if self.ensure_init() == STATE_MIMALLOC {
            let fn_ptr = self.mi_free.load(Ordering::Relaxed);
            if !fn_ptr.is_null() {
                let f: MiFreeFn = std::mem::transmute(fn_ptr);
                f(ptr);
                return;
            }
        }
        System.dealloc(ptr, layout)
    }
}

#[cfg(feature = "mimalloc-global")]
#[global_allocator]
static STRATA_GLOBAL_ALLOCATOR: StrataAllocator = StrataAllocator::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_working_set_trim_is_disabled() {
        assert!(!ALLOW_PERIODIC_WORKING_SET_TRIM);
        let _ = selected_host_allocator();
    }

    #[test]
    fn parse_and_resolve_allocator_preferences() {
        assert_eq!(parse_allocator_preference(None), AllocatorPreference::Auto);
        assert_eq!(
            parse_allocator_preference(Some("system")),
            AllocatorPreference::System
        );
        assert_eq!(
            parse_allocator_preference(Some("SYSTEM")),
            AllocatorPreference::System
        );
        assert_eq!(
            parse_allocator_preference(Some("mimalloc")),
            AllocatorPreference::Mimalloc
        );

        // STRATA_ALLOC=system always opts out even when mimalloc.dll is present.
        assert_eq!(
            resolve_host_allocator(Some("system"), true),
            HostAllocatorKind::System
        );
        // Auto/mimalloc selects MimallocDynamic when available, System otherwise.
        assert_eq!(
            resolve_host_allocator(None, true),
            HostAllocatorKind::MimallocDynamic
        );
        assert_eq!(
            resolve_host_allocator(None, false),
            HostAllocatorKind::System
        );
        assert_eq!(
            resolve_host_allocator(Some("mimalloc"), true),
            HostAllocatorKind::MimallocDynamic
        );
        assert_eq!(
            resolve_host_allocator(Some("mimalloc"), false),
            HostAllocatorKind::System
        );
    }

    #[test]
    fn strata_allocator_alloc_realloc_dealloc_roundtrip() {
        let alloc = StrataAllocator::new();
        let layout = Layout::from_size_align(64, 16).unwrap();
        unsafe {
            let ptr = alloc.alloc_zeroed(layout);
            assert!(!ptr.is_null());
            assert_eq!(ptr.align_offset(16), 0);
            for i in 0..64 {
                assert_eq!(*ptr.add(i), 0);
            }
            *ptr = 0xAB;
            let grown = alloc.realloc(ptr, layout, 128);
            assert!(!grown.is_null());
            assert_eq!(*grown, 0xAB);
            let grown_layout = Layout::from_size_align(128, 16).unwrap();
            alloc.dealloc(grown, grown_layout);
        }
        let _ = alloc.active_kind();
    }
}
