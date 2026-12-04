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
        unsafe {
            std::ptr::copy_nonoverlapping(replacement.as_ptr(), addr, replacement.len());
            let mut dummy = 0u32;
            VirtualProtect(addr.cast(), replacement.len(), old, &mut dummy);
            FlushInstructionCache(GetCurrentProcess(), addr.cast(), replacement.len());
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
        let page_size = 4096usize;
        let page_start = (addr as usize) & !(page_size - 1);
        let page_end = ((addr as usize) + replacement.len() + page_size - 1) & !(page_size - 1);
        let ok = unsafe {
            mprotect(
                page_start as *mut c_void,
                page_end - page_start,
                PROT_READ | PROT_WRITE | PROT_EXEC,
            )
        };
        if ok != 0 {
            return PatchResult::ProtectFailed;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(replacement.as_ptr(), addr, replacement.len());
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            let _ = mprotect(
                page_start as *mut c_void,
                page_end - page_start,
                PROT_READ | PROT_EXEC,
            );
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
    pub fn parse_lines(text: &str) -> Self {
        let mut t = Self::default();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            if let (Some(m), Some(hex)) = (parts.next(), parts.next())
                && let Ok(rva) = usize::from_str_radix(hex.trim_start_matches("0x"), 16)
            {
                t.record(m, rva);
            }
        }
        t
    }
}

/// RVA of the `ASSERT_EXIT` block in the title image (`+0x4dcbc97`).
pub const WIN10_ASSERT_EXIT_RVA: usize = 0x04dc_bc97;
/// RVA of the leftover debug `int3` (`0xCC`) instruction (`+0x4dcbc9d`) that
/// crashes with `0x80000003` on Windows 10 instead of falling through to exit.
pub const WIN10_ASSERT_INT3_RVA: usize = 0x04dc_bc9d;

/// RVA of a second leftover debug `int3` (`+0x1e1d01b`), followed by
/// `mov rdx, [rip+disp32]` (`48 8B 15`), that raises `0x80000003` at startup.
pub const TITLE_STARTUP_INT3_RVA: usize = 0x01e1_d01b;

/// NOPs the `0xCC` at `rva` in `image` only if it is followed by `following`.
/// Returns `ByteMismatch` when out of bounds or the bytes differ.
pub fn patch_int3_at_rva_checked(image: &mut [u8], rva: usize, following: &[u8]) -> PatchResult {
    let Some(end) = rva.checked_add(1 + following.len()) else {
        return PatchResult::ByteMismatch;
    };
    let Some(window) = image.get_mut(rva..end) else {
        return PatchResult::ByteMismatch;
    };
    if window[0] != 0xCC || &window[1..] != following {
        return PatchResult::ByteMismatch;
    }
    window[0] = 0x90;
    PatchResult::Applied
}

/// NOPs the leftover Windows 10 title debug assertion `int3` (`0xCC` -> `0x90`)
/// at `image_base + WIN10_ASSERT_INT3_RVA` so execution falls through to the
/// function's common exit instead of raising `STATUS_BREAKPOINT` (`0x80000003`).
///
/// # Safety
/// `image_base` must point to a mapped title image of at least `image_size` bytes.
pub unsafe fn patch_win10_debug_assert_int3(
    image_base: *mut u8,
    image_size: usize,
) -> PatchResult {
    if image_base.is_null() || WIN10_ASSERT_INT3_RVA >= image_size {
        return PatchResult::ByteMismatch;
    }
    let target = unsafe { image_base.add(WIN10_ASSERT_INT3_RVA) };
    let res = unsafe { write_code(target, &[0xCC], &[0x90]) };
    if res == PatchResult::Applied {
        eprintln!(
            "[strata-hle][patch] NOPed Win10 debug assert int3 at +{:#x}",
            WIN10_ASSERT_INT3_RVA
        );
    }
    res
}

/// Pure-slice variant of [`patch_win10_debug_assert_int3`] for offline/unit testing.
pub fn patch_win10_debug_assert_int3_slice(image: &mut [u8], rva: usize) -> PatchResult {
    let Some(byte) = image.get_mut(rva) else {
        return PatchResult::ByteMismatch;
    };
    if *byte != 0xCC {
        return PatchResult::ByteMismatch;
    }
    *byte = 0x90;
    PatchResult::Applied
}

/// Rewrites console-only instructions (`clzero`: `0F 01 FC`) to 3-byte NOPs
/// (`0F 1F 00`) within a bounds-checked `range` of `code`.
///
/// Returns `None` if `range` is invalid or out of bounds for `code`, preventing
/// slice panics on malformed PE code sections.
pub fn rewrite_console_insns_checked(
    code: &mut [u8],
    range: std::ops::Range<usize>,
) -> Option<usize> {
    let slice = code.get_mut(range)?;
    let mut rewritten = 0usize;
    let mut i = 0usize;
    while i + 3 <= slice.len() {
        if slice[i] == 0x0F && slice[i + 1] == 0x01 && slice[i + 2] == 0xFC {
            slice[i] = 0x0F;
            slice[i + 1] = 0x1F;
            slice[i + 2] = 0x00;
            rewritten += 1;
            i += 3;
        } else {
            i += 1;
        }
    }
    Some(rewritten)
}

/// Rewrites console-only instructions within `[target_va, target_va + length)`
/// inside a code image mapped at `base_va`, guarding against 64-bit VA
/// wrap-around with `checked_add`.
pub fn rewrite_console_insns_at_va(
    code: &mut [u8],
    base_va: usize,
    target_va: usize,
    length: usize,
) -> Option<usize> {
    let target_end = checked_va_range(target_va, length)?;
    let image_end = checked_va_range(base_va, code.len())?;
    if target_va < base_va || target_end > image_end {
        return None;
    }
    let start = target_va - base_va;
    let end = target_end - base_va;
    rewrite_console_insns_checked(code, start..end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int3_at_rva_checked_requires_following_bytes() {
        let mut buf = [0xCCu8, 0x48, 0x8B, 0x15, 0x00];
        assert_eq!(
            patch_int3_at_rva_checked(&mut buf, 0, &[0x48, 0x8B, 0x15]),
            PatchResult::Applied
        );
        assert_eq!(buf[0], 0x90);
        let mut other = [0xCCu8, 0x00, 0x00, 0x00];
        assert_eq!(
            patch_int3_at_rva_checked(&mut other, 0, &[0x48, 0x8B, 0x15]),
            PatchResult::ByteMismatch
        );
        assert_eq!(
            patch_int3_at_rva_checked(&mut other, 3, &[0x48]),
            PatchResult::ByteMismatch
        );
    }

    #[test]
    fn win10_debug_assert_int3_patch_nops_matching_byte() {
        let mut buf = [0x90u8, 0xCC, 0xC3];
        assert_eq!(patch_win10_debug_assert_int3_slice(&mut buf, 1), PatchResult::Applied);
        assert_eq!(buf, [0x90, 0x90, 0xC3]);
        // Second call sees 0x90 instead of 0xCC and returns ByteMismatch.
        assert_eq!(
            patch_win10_debug_assert_int3_slice(&mut buf, 1),
            PatchResult::ByteMismatch
        );
        // Out of bounds returns ByteMismatch.
        assert_eq!(
            patch_win10_debug_assert_int3_slice(&mut buf, 10),
            PatchResult::ByteMismatch
        );
        assert_eq!(WIN10_ASSERT_INT3_RVA - WIN10_ASSERT_EXIT_RVA, 6);
    }

    #[test]
    fn checked_va_range_guards_against_overflow() {
        assert_eq!(checked_va_range(usize::MAX - 4, 8), None);
        assert_eq!(checked_va_range(usize::MAX, 1), None);
        assert_eq!(checked_va_range(0x1000, 0x200), Some(0x1200));

        let mut code = [0x90, 0x0F, 0x01, 0xFC, 0xC3];
        // Overflowing target VA range returns None instead of wrapping.
        assert_eq!(
            rewrite_console_insns_at_va(&mut code, 0x1000, usize::MAX - 2, 16),
            None
        );
        // Valid VA range rewrites clzero cleanly.
        assert_eq!(
            rewrite_console_insns_at_va(&mut code, 0x1000, 0x1000, 5),
            Some(1)
        );
        assert_eq!(code, [0x90, 0x0F, 0x1F, 0x00, 0xC3]);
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
    }

    #[test]
    fn console_insn_rewriter_checks_ranges_and_rewrites_clzero() {
        let mut code = [0x90, 0x0F, 0x01, 0xFC, 0xC3];
        // Out-of-bounds range safely returns None.
        assert_eq!(rewrite_console_insns_checked(&mut code, 0..10), None);
        // Valid range rewrites clzero to 3-byte NOP.
        assert_eq!(rewrite_console_insns_checked(&mut code, 0..5), Some(1));
        assert_eq!(code, [0x90, 0x0F, 0x1F, 0x00, 0xC3]);
    }
}
