//! Safe load-time code patching and hot write-site / descriptor-site
//! instrumentation registry.

use std::collections::HashSet;
use std::ffi::c_void;

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualProtect(
        addr: *mut c_void,
        size: usize,
        new_protect: u32,
        old_protect: *mut u32,
    ) -> i32;
    fn FlushInstructionCache(process: *mut c_void, base: *const c_void, size: usize) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
}

const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchResult {
    Applied,
    ByteMismatch,
    ProtectFailed,
    /// The bytes were written but the original page protection could not be
    /// restored: the page stays writable. Callers treat this as not applied.
    RestoreFailed,
}

/// Validates that `[address, address + length)` does not overflow the 64-bit
/// virtual address space, returning the exclusive end address.
#[inline]
pub fn checked_va_range(address: usize, length: usize) -> Option<usize> {
    address.checked_add(length)
}

/// Safely patches `replacement` bytes at `addr` only if the existing bytes
/// match `expected` (when non-empty), temporarily granting RWX protection and
/// flushing the CPU instruction cache.
///
/// # Safety
/// `addr` must point to at least `replacement.len()` readable/executable bytes.
pub unsafe fn write_code(addr: *mut u8, expected: &[u8], replacement: &[u8]) -> PatchResult {
    if addr.is_null()
        || replacement.is_empty()
        || checked_va_range(addr as usize, replacement.len()).is_none()
        || checked_va_range(addr as usize, expected.len()).is_none()
    {
        return PatchResult::ByteMismatch;
    }
    if !expected.is_empty() {
        let current = unsafe { std::slice::from_raw_parts(addr, expected.len()) };
        if current != expected {
            return PatchResult::ByteMismatch;
        }
    }
    #[cfg(windows)]
    {
        let mut old = 0u32;
        let ok = unsafe {
            VirtualProtect(
                addr.cast(),
                replacement.len(),
                PAGE_EXECUTE_READWRITE,
                &mut old,
            )
        };
        if ok == 0 {
            return PatchResult::ProtectFailed;
        }
        let restored = unsafe {
            std::ptr::copy_nonoverlapping(replacement.as_ptr(), addr, replacement.len());
            let mut dummy = 0u32;
            let restored = VirtualProtect(addr.cast(), replacement.len(), old, &mut dummy);
            FlushInstructionCache(GetCurrentProcess(), addr.cast(), replacement.len());
            restored
        };
        if restored == 0 {
            return PatchResult::RestoreFailed;
        }
    }
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const PROT_EXEC: i32 = 4;
        #[cfg(target_os = "linux")]
        fn linux_page_prot(addr: usize) -> Option<i32> {
            let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
            for line in maps.lines() {
                let mut fields = line.split_whitespace();
                let range = fields.next()?;
                let perms = fields.next()?;
                let (start_s, end_s) = range.split_once('-')?;
                let start = usize::from_str_radix(start_s, 16).ok()?;
                let end = usize::from_str_radix(end_s, 16).ok()?;
                if addr >= start && addr < end {
                    let mut prot = 0;
                    if perms.contains('r') {
                        prot |= PROT_READ;
                    }
                    if perms.contains('w') {
                        prot |= PROT_WRITE;
                    }
                    if perms.contains('x') {
                        prot |= PROT_EXEC;
                    }
                    return Some(prot);
                }
            }
            None
        }
        let page_size = 4096usize;
        let page_start = (addr as usize) & !(page_size - 1);
        let page_end = ((addr as usize) + replacement.len() + page_size - 1) & !(page_size - 1);
        #[cfg(target_os = "linux")]
        let orig_prot = linux_page_prot(page_start);
        #[cfg(not(target_os = "linux"))]
        let orig_prot: Option<i32> = None;
        if orig_prot.is_some_and(|p| (p & PROT_WRITE) != 0) {
            unsafe {
                std::ptr::copy_nonoverlapping(replacement.as_ptr(), addr, replacement.len());
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
        } else {
            let restore_prot = orig_prot.unwrap_or(PROT_READ | PROT_EXEC);
            let write_prot = restore_prot | PROT_WRITE;
            let ok =
                unsafe { mprotect(page_start as *mut c_void, page_end - page_start, write_prot) };
            if ok != 0 {
                return PatchResult::ProtectFailed;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(replacement.as_ptr(), addr, replacement.len());
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                let _ = mprotect(
                    page_start as *mut c_void,
                    page_end - page_start,
                    restore_prot,
                );
            }
        }
    }
    #[cfg(not(any(windows, unix)))]
    unsafe {
        std::ptr::copy_nonoverlapping(replacement.as_ptr(), addr, replacement.len());
    }
    PatchResult::Applied
}

/// Tracks hot title-code RVAs that repeatedly write unchanged bytes to guarded
/// pages or copy descriptor records into shader-visible heaps.
#[derive(Debug, Default, Clone)]
pub struct SiteTable {
    sites: HashSet<(String, usize)>,
}

impl SiteTable {
    pub fn record(&mut self, module: impl Into<String>, rva: usize) -> bool {
        self.sites.insert((module.into(), rva))
    }

    pub fn contains(&self, module: &str, rva: usize) -> bool {
        self.sites.contains(&(module.to_string(), rva))
    }

    pub fn len(&self) -> usize {
        self.sites.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Parses `<module> <hex-rva>` lines from a write-sites file.
    /// Malformed lines are dropped; see [`Self::parse_lines_checked`] to learn which.
    pub fn parse_lines(text: &str) -> Self {
        Self::parse_lines_checked(text).0
    }

    /// As [`Self::parse_lines`], also returning the 1-based numbers of the
    /// lines that were neither blank, comments nor `<module> <hex-rva>`.
    pub fn parse_lines_checked(text: &str) -> (Self, Vec<usize>) {
        let mut t = Self::default();
        let mut rejected = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            let parsed = match (parts.next(), parts.next(), parts.next()) {
                (Some(m), Some(hex), None) => {
                    let digits = hex
                        .strip_prefix("0x")
                        .or_else(|| hex.strip_prefix("0X"))
                        .unwrap_or(hex);
                    usize::from_str_radix(digits, 16).ok().map(|rva| (m, rva))
                }
                _ => None,
            };
            match parsed {
                Some((m, rva)) => {
                    t.record(m, rva);
                }
                None => rejected.push(n + 1),
            }
        }
        (t, rejected)
    }
}

// Console-only instructions (`clzero`, `monitorx`, `mwaitx`, SSE4A) are NOT
// rewritten statically: a byte scan cannot know instruction boundaries (the
// pattern also occurs inside immediates, displacements and jump tables) and a
// NOP in place of `clzero` silently skips the zeroing the title relies on.
// They fault on the host and are emulated exactly, at their real boundaries,
// by `crate::veh`. Title-specific one-off byte patches do not belong here.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_va_range_guards_against_overflow() {
        assert_eq!(checked_va_range(usize::MAX - 4, 8), None);
        assert_eq!(checked_va_range(usize::MAX, 1), None);
        assert_eq!(checked_va_range(0x1000, 0x200), Some(0x1200));
    }

    #[test]
    fn write_code_verifies_expected_bytes_and_site_table_parses() {
        let mut buf = [0x90u8, 0x90, 0xC3, 0x00];
        assert_eq!(
            unsafe { write_code(buf.as_mut_ptr(), &[0xAA, 0xBB], &[0xCC, 0xDD]) },
            PatchResult::ByteMismatch
        );
        assert_eq!(
            unsafe { write_code(buf.as_mut_ptr(), &[0x90, 0x90], &[0x31, 0xC0]) },
            PatchResult::Applied
        );
        assert_eq!(&buf[0..3], &[0x31, 0xC0, 0xC3]);

        let t = SiteTable::parse_lines("# hot sites\ntitle.exe 0x1234\ntitle.exe 5678\n");
        assert_eq!(t.len(), 2);
        assert!(t.contains("title.exe", 0x1234));
        assert!(t.contains("title.exe", 0x5678));

        let (t, rejected) = SiteTable::parse_lines_checked(
            "a.dll 0x10
bad
b.dll zz
c.dll 0X20 extra

# c
d.dll 30
",
        );
        assert_eq!(t.len(), 2);
        assert!(t.contains("a.dll", 0x10) && t.contains("d.dll", 0x30));
        assert_eq!(rejected, [2, 3, 4]);
    }
}
