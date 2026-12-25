//! A minimum working set, so Windows trims other programs' memory before the
//! game's. Ported: on a PC short of memory Windows took 4 GB of a run's pages
//! back in one go, and the title's next frames read them in from disk. Memory an
//! import pins (most of the title's here) is not trimmed anyway; this covers the
//! rest: the title's CPU heaps, the translator, the caches.
//!
//! The limit is soft: the system still goes under it when it must.

const GB: u64 = 1 << 30;

/// The minimum asked for on a PC with `total` bytes of memory.
fn minimum(total: u64) -> u64 {
    (total / 2).clamp(2 * GB, 8 * GB)
}

/// Raises the working set's minimum, or to the most the system takes under
/// it; `STRATA_WORKING_SET=0` leaves it.
#[cfg(windows)]
pub fn keep() {
    use core::ffi::c_void;
    const HARDWS_MIN_DISABLE: u32 = 0x2;
    const HARDWS_MAX_DISABLE: u32 = 0x8;
    use crate::kernelx_compat::MemoryStatusEx;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetProcessWorkingSetSizeEx(p: *mut c_void, min: usize, max: usize, flags: u32) -> i32;

        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    if crate::envx::var("STRATA_WORKING_SET").is_ok_and(|v| v.trim() == "0") {
        return;
    }
    let mut status = MemoryStatusEx {
        length: size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure the call fills.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 || status.total_phys == 0 {
        return;
    }
    let total = status.total_phys;
    let mut want = minimum(total);
    while want >= GB {
        // SAFETY: this process's own pseudo-handle; both limits are soft.
        let set = unsafe {
            SetProcessWorkingSetSizeEx(
                GetCurrentProcess(),
                want as usize,
                total as usize,
                HARDWS_MIN_DISABLE | HARDWS_MAX_DISABLE,
            )
        };
        if set != 0 {
            eprintln!(
                "[strata] working set: at least {:.1} GB kept of the PC's {:.1} GB",
                want as f64 / GB as f64,
                total as f64 / GB as f64
            );
            return;
        }
        want /= 2;
    }
    eprintln!(
        "[strata] working set: minimum refused ({})",
        std::io::Error::last_os_error()
    );
}

#[cfg(not(windows))]
pub fn keep() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_the_memory_within_bounds() {
        assert_eq!(minimum(3 * GB), 2 * GB);
        assert_eq!(minimum(12 * GB), 6 * GB);
        assert_eq!(minimum(32 * GB), 8 * GB);
    }
}
