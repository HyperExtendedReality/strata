//! Console-only `xmem.dll` exports that need no new allocator state:
//! `XMemVirtualQuery`, the allocation-hysteresis pair, `XMemPreallocateFreeSpace`
//! and `XMemGetTitleHeap`.
//!
//! Layouts follow two sibling implementations (VIctory, Darner) that agree
//! with each other; neither is an authoritative declaration, so the query
//! output is limited to the part both agree on: the host
//! `MEMORY_BASIC_INFORMATION` prefix (0x30 bytes on x64), then `u64` flags,
//! a `u32` tag code and a 4-byte tag.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;

/// `XMEM_BASIC_INFORMATION` after the host prefix: every committed page is
/// reported as graphics-reachable (all title memory is GPU-visible here).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XmemBasicInformation {
    pub base_address: usize,
    pub allocation_base: usize,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub region_size: usize,
    pub state: u32,
    pub protect: u32,
    pub kind: u32,
    pub flags: u64,
    pub tag_code: u32,
    pub tag: [u8; 4],
}

const MEM_COMMIT: u32 = 0x1000;
/// Memory attribute reported for committed pages (bit 0 = CPU, bit 1 = GPU).
pub const FLAG_CPU: u64 = 1;
pub const FLAG_GPU: u64 = 2;
pub const FLAG_GRAPHICS: u64 = FLAG_CPU | FLAG_GPU;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_GUARD: u32 = 0x100;

/// Fills the XMem fields from a host query result.
pub fn finish_query(info: &mut XmemBasicInformation) {
    info.flags = if info.state == MEM_COMMIT {
        let cpu_readable =
            (info.protect & PAGE_GUARD) == 0 && (info.protect & 0xFF) != PAGE_NOACCESS;
        if cpu_readable {
            FLAG_GRAPHICS
        } else {
            FLAG_GPU
        }
    } else {
        0
    };
    info.tag_code = 0;
    info.tag = [0; 4];
}

#[cfg(windows)]
mod host {
    use std::ffi::c_void;
    unsafe extern "system" {
        pub fn VirtualQueryEx(
            process: *mut c_void,
            addr: *const c_void,
            info: *mut u8,
            len: usize,
        ) -> usize;
        pub fn GetProcessHeap() -> *mut c_void;
        pub fn SetLastError(code: u32);
    }
}

/// `BOOL XMemVirtualQuery(HANDLE process, LPCVOID address, XMEM_BASIC_INFORMATION* out)`.
pub unsafe extern "system" fn xmem_virtual_query(
    process: *mut c_void,
    address: *const c_void,
    out: *mut XmemBasicInformation,
) -> i32 {
    if out.is_null() {
        #[cfg(windows)]
        unsafe {
            host::SetLastError(87); // ERROR_INVALID_PARAMETER
        }
        return 0;
    }
    #[cfg(windows)]
    {
        // SAFETY: the guest supplies room for the whole structure, whose
        // first 0x30 bytes are the host's own query record.
        unsafe {
            if host::VirtualQueryEx(process, address, out.cast(), 0x30) == 0 {
                return 0;
            }
            // A block the texture watch left read-only reads as it was.
            if let Some(p) = crate::tex_watch::armed_protection((*out).base_address as u64) {
                (*out).protect = p;
            }
            finish_query(&mut *out);
        }
        1
    }
    #[cfg(not(windows))]
    {
        let _ = (process, address);
        0
    }
}

static HYSTERESIS: Mutex<BTreeMap<(u32, bool), usize>> = Mutex::new(BTreeMap::new());

/// `SIZE_T XMemGetAllocationHysteresis(UINT type, BOOL large)`: what the
/// title set, 0 until it does.
pub unsafe extern "system" fn xmem_get_allocation_hysteresis(kind: u32, large: i32) -> usize {
    let map = HYSTERESIS.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(kind, large != 0)).copied().unwrap_or(0)
}

/// `BOOL XMemSetAllocationHysteresis(UINT type, BOOL large, SIZE_T size)`.
pub unsafe extern "system" fn xmem_set_allocation_hysteresis(
    kind: u32,
    large: i32,
    size: usize,
) -> i32 {
    HYSTERESIS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((kind, large != 0), size);
    1
}

/// `BOOL XMemPreallocateFreeSpace(UINT type, BOOL large)`: allocations are
/// served as they come, so there is no pool to fill ahead of time.
pub unsafe extern "system" fn xmem_preallocate_free_space(_kind: u32, _large: i32) -> i32 {
    1
}

/// `HANDLE XMemGetTitleHeap()`: the process heap.
pub unsafe extern "system" fn xmem_get_title_heap() -> *mut c_void {
    #[cfg(windows)]
    {
        unsafe { host::GetProcessHeap() }
    }
    #[cfg(not(windows))]
    {
        std::ptr::null_mut()
    }
}

pub fn resolve(func_name: &str) -> Option<usize> {
    Some(match func_name {
        "XMemVirtualQuery" => xmem_virtual_query as *const () as usize,
        "XMemGetAllocationHysteresis" => xmem_get_allocation_hysteresis as *const () as usize,
        "XMemSetAllocationHysteresis" => xmem_set_allocation_hysteresis as *const () as usize,
        "XMemPreallocateFreeSpace" => xmem_preallocate_free_space as *const () as usize,
        "XMemGetTitleHeap" => xmem_get_title_heap as *const () as usize,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_the_documented_prefix_and_tail() {
        assert_eq!(std::mem::size_of::<XmemBasicInformation>(), 0x30 + 16);
        assert_eq!(std::mem::offset_of!(XmemBasicInformation, flags), 0x30);
    }

    #[test]
    fn hysteresis_is_per_type_and_heap_size() {
        unsafe {
            assert_eq!(xmem_get_allocation_hysteresis(7, 0), 0);
            assert_eq!(xmem_set_allocation_hysteresis(7, 1, 4096), 1);
            assert_eq!(xmem_get_allocation_hysteresis(7, 1), 4096);
            assert_eq!(xmem_get_allocation_hysteresis(7, 0), 0);
            assert_eq!(xmem_preallocate_free_space(7, 1), 1);
        }
    }

    #[cfg(windows)]
    #[test]
    fn query_reports_committed_memory_as_graphics() {
        let buf = vec![0u8; 8192];
        let mut info = XmemBasicInformation::default();
        let cur = usize::MAX as *mut c_void; // current-process pseudo handle
        unsafe {
            assert_eq!(xmem_virtual_query(cur, buf.as_ptr().cast(), &mut info), 1);
            assert_eq!(info.state, MEM_COMMIT);
            assert_eq!(info.flags, 3);
            assert_eq!(info.flags, FLAG_GRAPHICS);
            assert_eq!(
                xmem_virtual_query(cur, buf.as_ptr().cast(), std::ptr::null_mut()),
                0
            );
            assert!(!xmem_get_title_heap().is_null());
        }
    }

    #[test]
    fn names_resolve_through_the_xmem_table() {
        assert!(crate::thunks::resolve_hle("xmem.dll", "XMemVirtualQuery").is_some());
        assert!(crate::thunks::resolve_hle("xmem.dll", "XMemGetTitleHeap").is_some());
    }

    #[test]
    fn finish_query_clears_cpu_flag_for_noaccess_and_guard_pages() {
        let mut info = XmemBasicInformation {
            state: MEM_COMMIT,
            protect: PAGE_NOACCESS,
            ..Default::default()
        };
        finish_query(&mut info);
        assert_eq!(info.flags, FLAG_GPU);

        info.protect = 0x04 | PAGE_GUARD;
        finish_query(&mut info);
        assert_eq!(info.flags, FLAG_GPU);

        info.protect = 0x04; // PAGE_READWRITE
        finish_query(&mut info);
        assert_eq!(info.flags, FLAG_GRAPHICS);
    }
}
