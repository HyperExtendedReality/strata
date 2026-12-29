//! Native Linux x86-64 Windows TEB/PEB & static TLS (`arch_prctl(ARCH_SET_GS)`).
//!
//! Gives every title thread a Windows x64 Thread Environment Block reachable
//! via `GS` (`gs:[0x30]` = self, `gs:[0x58]` = static TLS pointer array,
//! `gs:[0x60]` = PEB, `gs:[0x68]` = `LastErrorValue`), backed by a 512-slot
//! TLS table and a process-wide PEB.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// TEB allocation size (8 KiB).
pub const TEB_SIZE: usize = 0x2000;
/// PEB allocation size (8 KiB).
pub const PEB_SIZE: usize = 0x2000;
/// Static TLS pointer slots per thread.
pub const TLS_SLOTS: usize = 512;

/// Minimal Windows x64 PEB layout.
#[repr(C, align(4096))]
pub struct Win64Peb {
    pub inherited_address_space: u8,
    pub read_image_file_exec_options: u8,
    pub being_debugged: u8,
    pub bit_field: u8,
    pub _pad0: u32,
    pub mutant: *mut c_void,
    pub image_base_address: *mut c_void,
    pub ldr: *mut c_void,
    pub process_parameters: *mut c_void,
    pub _reserved: [u8; PEB_SIZE - 40],
}

/// Minimal Windows x64 TEB (`NT_TIB` + key fields at exact ABI offsets).
#[repr(C, align(4096))]
pub struct Win64Teb {
    pub exception_list: *mut c_void,         // +0x00
    pub stack_base: *mut c_void,             // +0x08
    pub stack_limit: *mut c_void,            // +0x10
    pub sub_system_tib: *mut c_void,         // +0x18
    pub fiber_data: *mut c_void,             // +0x20
    pub arbitrary_user_pointer: *mut c_void, // +0x28
    pub self_ptr: *mut Win64Teb,             // +0x30
    pub environment_pointer: *mut c_void,    // +0x38
    pub process_id: usize,                   // +0x40
    pub thread_id: usize,                    // +0x48
    pub active_rpc_handle: *mut c_void,      // +0x50
    pub tls_pointer: *mut *mut c_void,       // +0x58
    pub peb: *mut Win64Peb,                  // +0x60
    pub last_error: u32,                     // +0x68
    pub _reserved: [u8; TEB_SIZE - 0x6C],
}

const _: () = {
    assert!(std::mem::offset_of!(Win64Teb, stack_base) == 0x08);
    assert!(std::mem::offset_of!(Win64Teb, stack_limit) == 0x10);
    assert!(std::mem::offset_of!(Win64Teb, self_ptr) == 0x30);
    assert!(std::mem::offset_of!(Win64Teb, process_id) == 0x40);
    assert!(std::mem::offset_of!(Win64Teb, thread_id) == 0x48);
    assert!(std::mem::offset_of!(Win64Teb, tls_pointer) == 0x58);
    assert!(std::mem::offset_of!(Win64Teb, peb) == 0x60);
    assert!(std::mem::offset_of!(Win64Teb, last_error) == 0x68);
};

struct SyncPeb(*mut Win64Peb);
// SAFETY: PEB is allocated once for the process lifetime and fields written during init.
unsafe impl Send for SyncPeb {}
unsafe impl Sync for SyncPeb {}

static PROCESS_PEB: OnceLock<SyncPeb> = OnceLock::new();
static NEXT_TID: AtomicU32 = AtomicU32::new(1);

/// Returns (initializing once) the process-wide Windows x64 PEB.
pub fn ensure_process_peb() -> *mut Win64Peb {
    PROCESS_PEB
        .get_or_init(|| {
            let peb = Box::into_raw(Box::new(Win64Peb {
                inherited_address_space: 0,
                read_image_file_exec_options: 0,
                being_debugged: 0,
                bit_field: 0,
                _pad0: 0,
                mutant: std::ptr::null_mut(),
                image_base_address: std::ptr::null_mut(),
                ldr: std::ptr::null_mut(),
                process_parameters: std::ptr::null_mut(),
                _reserved: [0u8; PEB_SIZE - 40],
            }));
            SyncPeb(peb)
        })
        .0
}

struct ThreadTebState {
    teb: Box<Win64Teb>,
    tls_slots: Box<[*mut c_void; TLS_SLOTS]>,
}

thread_local! {
    static THREAD_TEB: RefCell<Option<ThreadTebState>> = const { RefCell::new(None) };
}

/// Installs a per-thread Windows x64 TEB + 512-slot TLS array and points `GS`
/// at it via `arch_prctl(ARCH_SET_GS)` on Linux x86-64.
pub fn install_thread_teb() -> *mut Win64Teb {
    THREAD_TEB.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(ref mut state) = *slot {
            return &mut *state.teb as *mut Win64Teb;
        }
        let peb = ensure_process_peb();
        let tid = NEXT_TID.fetch_add(1, Ordering::Relaxed) as usize;
        let pid = std::process::id() as usize;
        let mut tls_slots = Box::new([std::ptr::null_mut::<c_void>(); TLS_SLOTS]);
        let tls_ptr = tls_slots.as_mut_ptr();
        let mut teb = Box::new(Win64Teb {
            exception_list: std::ptr::null_mut(),
            stack_base: std::ptr::null_mut(),
            stack_limit: std::ptr::null_mut(),
            sub_system_tib: std::ptr::null_mut(),
            fiber_data: std::ptr::null_mut(),
            arbitrary_user_pointer: std::ptr::null_mut(),
            self_ptr: std::ptr::null_mut(),
            environment_pointer: std::ptr::null_mut(),
            process_id: pid,
            thread_id: tid,
            active_rpc_handle: std::ptr::null_mut(),
            tls_pointer: tls_ptr,
            peb,
            last_error: 0,
            _reserved: [0u8; TEB_SIZE - 0x6C],
        });
        let teb_ptr = &mut *teb as *mut Win64Teb;
        teb.self_ptr = teb_ptr;

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            const SYS_ARCH_PRCTL: i64 = 158;
            const ARCH_SET_GS: i64 = 0x1001;
            unsafe extern "C" {
                fn syscall(num: i64, ...) -> i64;
            }
            let _ = unsafe { syscall(SYS_ARCH_PRCTL, ARCH_SET_GS, teb_ptr as usize) };
        }

        *slot = Some(ThreadTebState { teb, tls_slots });
        teb_ptr
    })
}

/// Sets static TLS slot `index` on the current thread's TEB.
pub fn set_tls_slot(index: usize, block: *mut c_void) -> bool {
    if index >= TLS_SLOTS {
        return false;
    }
    let _ = install_thread_teb();
    THREAD_TEB.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(ref mut state) = *slot {
            state.tls_slots[index] = block;
            true
        } else {
            false
        }
    })
}

/// Returns the current thread's TEB pointer if installed.
pub fn current_teb() -> Option<*mut Win64Teb> {
    THREAD_TEB.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|s| (&*s.teb as *const Win64Teb).cast_mut())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teb_offsets_and_tls_slot_roundtrip() {
        let handle = std::thread::spawn(|| {
            let teb = install_thread_teb();
            assert!(!teb.is_null());
            let mut dummy = 0x1234_5678u64;
            assert!(set_tls_slot(0, (&mut dummy as *mut u64).cast()));

            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            unsafe {
                let gs_self: u64;
                let gs_tls: *const *mut c_void;
                let gs_peb: u64;
                std::arch::asm!("mov {}, gs:[0x30]", out(reg) gs_self);
                std::arch::asm!("mov {}, gs:[0x58]", out(reg) gs_tls);
                std::arch::asm!("mov {}, gs:[0x60]", out(reg) gs_peb);
                assert_eq!(gs_self, teb as u64);
                assert_eq!(*gs_tls, (&mut dummy as *mut u64).cast());
                assert_eq!(gs_peb, ensure_process_peb() as u64);
            }
        });
        handle.join().unwrap();
    }
}
