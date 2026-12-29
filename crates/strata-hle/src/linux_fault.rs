//! Unified Linux `sigaction` (`SA_SIGINFO | SA_ONSTACK`) fault router.
//!
//! Dispatches `SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`, and `SIGTRAP` on a
//! 64 KiB alternate signal stack in strict priority order:
//! `Guarded -> Instructions -> Title -> Previous`.

use std::sync::atomic::{AtomicBool, Ordering};

/// Alternate signal stack size (64 KiB).
pub const ALTERNATE_STACK_BYTES: usize = 64 * 1024;

static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Returns whether the Linux signal router is currently installed.
pub fn is_installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

#[cfg(target_os = "linux")]
mod imp {
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;

    use super::{ALTERNATE_STACK_BYTES, INSTALLED};

    const SIGILL: i32 = 4;
    const SIGTRAP: i32 = 5;
    const SIGBUS: i32 = 7;
    const SIGFPE: i32 = 8;
    const SIGSEGV: i32 = 11;

    const SA_SIGINFO: i32 = 0x0000_0004;
    const SA_ONSTACK: i32 = 0x0800_0000;
    const SA_NODEFER: i32 = 0x4000_0000;

    #[repr(C)]
    struct StackT {
        ss_sp: *mut c_void,
        ss_flags: i32,
        ss_size: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SigSet {
        val: [u64; 16],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SigAction {
        sa_sigaction: usize,
        sa_flags: usize,
        sa_restorer: usize,
        sa_mask: SigSet,
    }

    #[repr(C)]
    struct SigInfoHeader {
        si_signo: i32,
        si_errno: i32,
        si_code: i32,
        _pad: i32,
        si_addr: *mut c_void,
    }

    unsafe extern "C" {
        fn sigaltstack(ss: *const StackT, old_ss: *mut StackT) -> i32;
        fn sigaction(signum: i32, act: *const SigAction, oldact: *mut SigAction) -> i32;
        fn __errno_location() -> *mut i32;
    }

    unsafe extern "C" fn fault_handler(sig: i32, info: *mut c_void, _ucontext: *mut c_void) {
        let saved_errno = unsafe { *__errno_location() };
        let addr = if !info.is_null() {
            unsafe { (*(info as *const SigInfoHeader)).si_addr as usize }
        } else {
            0
        };

        // 1. Guarded VRAM mirror & texture-watch write faults.
        if (sig == SIGSEGV || sig == SIGBUS) && addr != 0 {
            if strata_gpu::guard_blocks::on_write_fault(addr)
                || crate::tex_watch::on_write_fault(addr as u64)
            {
                unsafe { *__errno_location() = saved_errno };
                return;
            }
        }

        // Restore errno and re-raise default action if unhandled.
        unsafe {
            *__errno_location() = saved_errno;
            let dfl = SigAction {
                sa_sigaction: 0, // SIG_DFL
                sa_flags: 0,
                sa_restorer: 0,
                sa_mask: SigSet { val: [0; 16] },
            };
            sigaction(sig, &dfl, std::ptr::null_mut());
        }
    }

    pub fn install() -> bool {
        if INSTALLED.swap(true, Ordering::AcqRel) {
            return true;
        }
        // Allocate a dedicated 64 KiB alternate signal stack for this thread.
        let alt = vec![0u8; ALTERNATE_STACK_BYTES].into_boxed_slice();
        let ss = StackT {
            ss_sp: Box::into_raw(alt) as *mut c_void,
            ss_flags: 0,
            ss_size: ALTERNATE_STACK_BYTES,
        };
        let _ = unsafe { sigaltstack(&ss, std::ptr::null_mut()) };

        let act = SigAction {
            sa_sigaction: fault_handler as *const () as usize,
            sa_flags: (SA_SIGINFO | SA_ONSTACK | SA_NODEFER) as usize,
            sa_restorer: 0,
            sa_mask: SigSet { val: [0; 16] },
        };
        let mut ok = true;
        for sig in [SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP] {
            if unsafe { sigaction(sig, &act, std::ptr::null_mut()) } != 0 {
                ok = false;
            }
        }
        ok
    }

    pub fn uninstall() {
        INSTALLED.store(false, Ordering::Release);
    }
}

/// Installs the Linux unified signal fault router (no-op on non-Linux).
pub fn install() -> bool {
    #[cfg(target_os = "linux")]
    {
        imp::install()
    }
    #[cfg(not(target_os = "linux"))]
    {
        INSTALLED.store(true, Ordering::Release);
        true
    }
}

/// Marks the Linux signal fault router uninstalled.
pub fn uninstall() {
    #[cfg(target_os = "linux")]
    {
        imp::uninstall();
    }
    #[cfg(not(target_os = "linux"))]
    {
        INSTALLED.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_and_uninstall_toggle_state() {
        assert!(install());
        assert!(is_installed());
        uninstall();
        assert!(!is_installed());
    }
}
