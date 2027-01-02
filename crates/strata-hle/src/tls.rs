//! Static TLS of a title executable that the Windows loader maps as a DLL.
//!
//! The loader allocates the image's TLS block for every thread, existing and
//! future, and writes the index it chose into the image's `_tls_index`. Two
//! things are left to us:
//!
//! - An executable always owns TLS index 0, so the compiler may reach the
//!   thread's block as `mov r64, gs:[0x58]` followed by `[r64]` without ever
//!   reading `_tls_index`. Mapped beside the host executable (which owns
//!   index 0 itself), the title gets another index. Every such load is
//!   turned into a call to a small thunk that yields `&array[index]`, and
//!   `_tls_index` is set to 0 so CRT code that does read it (and adds it to
//!   the array pointer) lands on the same entry.
//! - TLS callbacks. The patched image hands the loader no callback list, so
//!   nothing in the title runs before its imports are bound; the callbacks
//!   are collected here and run by [`crate::loader::MappedImage`].

use std::ffi::c_void;

use crate::pe::Pe64Info;

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
    fn VirtualProtect(addr: *mut c_void, size: usize, new_protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(process: *mut c_void, addr: *const c_void, size: usize) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
}

const MEM_COMMIT_RESERVE: u32 = 0x3000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// `mov r64, gs:[0x58]` is `65 REX.W 8B ModRM(00,reg,100) SIB(25) 58 00 00 00`.
const GS_LOAD_LEN: usize = 9;
const THUNK_SLOT: usize = 32;
const THUNK_PAGE: usize = 16 * THUNK_SLOT;
/// Largest static TLS block (`raw template + SizeOfZeroFill`) accepted. Every
/// thread gets its own copy, so a corrupt or hostile `SizeOfZeroFill` (up to
/// 4 GiB) would otherwise be allocated and zeroed per thread. Real titles use
/// kilobytes; 64 MiB leaves ample headroom.
pub const MAX_TLS_BLOCK_BYTES: usize = 64 << 20;

/// Validates a static TLS block of `raw_template` + `zero_fill` bytes against
/// [`MAX_TLS_BLOCK_BYTES`], returning its total size.
pub fn check_tls_block_size(raw_template: usize, zero_fill: usize) -> Result<usize, String> {
    match raw_template.checked_add(zero_fill) {
        Some(total) if total <= MAX_TLS_BLOCK_BYTES => Ok(total),
        _ => Err(format!(
            "static TLS block too large: {raw_template} template bytes + {zero_fill} zero-fill bytes exceeds the {MAX_TLS_BLOCK_BYTES}-byte limit"
        )),
    }
}

/// Allocation granularity: thunk pages are searched for in steps of this.
const GRANULARITY: usize = 0x1_0000;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ImageTlsDirectory64 {
    pub start_address_of_raw_data: u64,
    pub end_address_of_raw_data: u64,
    pub address_of_index: u64,
    pub address_of_callbacks: u64,
    pub size_of_zero_fill: u32,
    pub characteristics: u32,
}

/// Offset of `AddressOfCallBacks` inside `IMAGE_TLS_DIRECTORY64`.
pub(crate) const TLS_DIR_CALLBACKS_OFFSET: usize = 24;

#[derive(Debug)]
pub struct TlsSetup {
    /// TLS index the Windows loader gave the image.
    pub os_index: u32,
    /// `mov r64, gs:[0x58]` loads redirected to `&array[os_index]`.
    pub patched_loads: usize,
    /// RVAs of `gs:[0x58]` byte patterns left alone because they overlap a
    /// base-relocation target (pointer data, not code). Reported, not errors.
    pub skipped_gs_loads: Vec<u32>,
    pub raw_template_bytes: usize,
    pub zero_fill_bytes: usize,
    /// Absolute addresses of the image's TLS callbacks, in order.
    pub callbacks: Vec<usize>,
    thunks: *mut u8,
}

// SAFETY: `thunks` is an executable page owned by this value; it is only
// freed in `Drop` and never written after setup.
unsafe impl Send for TlsSetup {}

static TITLE_INDEX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// Told of the slot the loader gave the executable's static TLS.
pub(crate) fn note_title_index(index: u32) {
    TITLE_INDEX.store(index, std::sync::atomic::Ordering::Relaxed);
}

/// The slot of the thread's TLS array that holds the title's block.
pub(crate) fn title_index() -> Option<u32> {
    let index = TITLE_INDEX.load(std::sync::atomic::Ordering::Relaxed);
    (index != u32::MAX).then_some(index)
}

static REDIRECTED: std::sync::OnceLock<Vec<(u32, u8)>> = std::sync::OnceLock::new();

/// Where the title's loads of the TLS array were redirected, in order, and the
/// register each is for.
pub(crate) fn redirected_loads() -> &'static [(u32, u8)] {
    REDIRECTED.get().map_or(&[], Vec::as_slice)
}

impl TlsSetup {
    /// Reads the TLS directory of an image the Windows loader has mapped at
    /// `base`, redirects its index-0 TLS loads, and collects its callbacks.
    ///
    /// `original_callbacks` is `AddressOfCallBacks` as the unpatched image
    /// had it (a VA relative to `pe.image_base`). `reloc_targets` are the
    /// sorted RVAs of the image's DIR64 relocation targets: a `gs:[0x58]`
    /// byte pattern overlapping one is pointer data and is not patched.
    ///
    /// # Safety
    /// `base` is the image `pe` describes, mapped by the OS loader, with no
    /// thread running its code yet.
    #[cfg(not(windows))]
    pub unsafe fn init_for_loaded_image(
        base: *mut u8,
        pe: &Pe64Info,
        original_callbacks: u64,
        _reloc_targets: &[u32],
    ) -> Result<Option<Self>, &'static str> {
        let size = pe.size_of_image as usize;
        let rva = pe.tls_dir_rva as usize;
        if rva == 0 {
            return Ok(None);
        }
        if rva.saturating_add(std::mem::size_of::<ImageTlsDirectory64>()) > size {
            return Err("TLS directory lies outside the image");
        }
        let base_addr = base as u64;
        let end_addr = base_addr + size as u64;
        let in_image = |va: u64, len: u64| va >= base_addr && va.saturating_add(len) <= end_addr;
        let dir = unsafe { (base.add(rva) as *const ImageTlsDirectory64).read_unaligned() };
        if in_image(dir.address_of_index, 4) {
            unsafe { (dir.address_of_index as *mut u32).write_unaligned(0) };
        }
        let raw_len = dir
            .end_address_of_raw_data
            .saturating_sub(dir.start_address_of_raw_data) as usize;
        let zero_len = dir.size_of_zero_fill as usize;
        let total = check_tls_block_size(raw_len, zero_len)
            .map_err(|_| "static TLS block exceeds limit")?;
        let mut block = vec![0u8; total.max(16)].into_boxed_slice();
        if raw_len > 0 && in_image(dir.start_address_of_raw_data, raw_len as u64) {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    dir.start_address_of_raw_data as *const u8,
                    block.as_mut_ptr(),
                    raw_len,
                );
            }
        }
        let block_ptr = Box::into_raw(block) as *mut c_void;
        crate::linux_teb::set_tls_slot(0, block_ptr);
        note_title_index(0);

        let mut callbacks = Vec::new();
        let cb_va = if original_callbacks != 0 {
            base_addr.wrapping_add(original_callbacks.wrapping_sub(pe.image_base))
        } else {
            dir.address_of_callbacks
        };
        if in_image(cb_va, 8) {
            let mut p = cb_va as *const u64;
            for _ in 0..64 {
                if !in_image(p as u64, 8) {
                    break;
                }
                let cb = unsafe { p.read_unaligned() };
                if cb == 0 {
                    break;
                }
                callbacks.push(cb as usize);
                p = unsafe { p.add(1) };
            }
        }
        Ok(Some(Self {
            os_index: 0,
            patched_loads: 0,
            skipped_gs_loads: Vec::new(),
            raw_template_bytes: raw_len,
            zero_fill_bytes: zero_len,
            callbacks,
            thunks: std::ptr::null_mut(),
        }))
    }

    /// As above.
    ///
    /// # Safety
    /// As above.
    #[cfg(windows)]
    pub unsafe fn init_for_loaded_image(
        base: *mut u8,
        pe: &Pe64Info,
        original_callbacks: u64,
        reloc_targets: &[u32],
    ) -> Result<Option<Self>, &'static str> {
        let size = pe.size_of_image as usize;
        let rva = pe.tls_dir_rva as usize;
        if rva == 0 {
            return Ok(None);
        }
        // A directory the header announces but the image cannot hold is a
        // malformed image, not "no TLS": running it would read unset TLS data.
        if rva.saturating_add(std::mem::size_of::<ImageTlsDirectory64>()) > size {
            return Err("TLS directory lies outside the image");
        }
        let base_addr = base as u64;
        let end_addr = base_addr + size as u64;
        let in_image = |va: u64, len: u64| va >= base_addr && va.saturating_add(len) <= end_addr;

        // SAFETY: the directory lies inside the mapped image (checked above);
        // the OS loader has relocated its pointers.
        let dir = unsafe { (base.add(rva) as *const ImageTlsDirectory64).read_unaligned() };

        let os_index = if in_image(dir.address_of_index, 4) {
            // SAFETY: `_tls_index` is inside the image; the loader wrote it.
            unsafe { (dir.address_of_index as *const u32).read_unaligned() }
        } else if dir.address_of_index == 0 {
            0
        } else {
            return Err("TLS AddressOfIndex lies outside the image");
        };

        // The callback list is read before anything is patched, so a malformed
        // one fails the load with the image untouched.
        let mut callbacks = Vec::new();
        if original_callbacks != 0 {
            let array = original_callbacks.wrapping_sub(pe.image_base);
            let offset = usize::try_from(array)
                .ok()
                .filter(|&o| o < size)
                .ok_or("TLS callback array lies outside the image")?;
            // SAFETY: `0..size` is the mapped image.
            let image = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
            callbacks = collect_tls_callbacks(image, offset, base_addr)?;
        }

        let raw_template_bytes =
            dir.end_address_of_raw_data
                .saturating_sub(dir.start_address_of_raw_data) as usize;
        let zero_fill_bytes = dir.size_of_zero_fill as usize;
        if check_tls_block_size(raw_template_bytes, zero_fill_bytes).is_err() {
            return Err("static TLS block (template + SizeOfZeroFill) exceeds the 64 MiB limit");
        }

        let mut thunks = std::ptr::null_mut();
        let mut patched_loads = 0;
        let mut skipped_gs_loads = Vec::new();
        if os_index != 0 {
            // SAFETY: forwarded from the caller.
            let (page, count, skipped) =
                unsafe { redirect_gs_loads(base, pe, os_index, reloc_targets) }?;
            thunks = page;
            patched_loads = count;
            skipped_gs_loads = skipped;
            // CRT code reads `_tls_index` and indexes the (now redirected)
            // array pointer with it; 0 keeps it on the image's own entry.
            // SAFETY: checked inside the image above.
            if !unsafe { write_u32_protected(dir.address_of_index as *mut u8, 0) } {
                if !thunks.is_null() {
                    // SAFETY: allocated by `alloc_near`, never published.
                    unsafe { VirtualFree(thunks as *mut c_void, 0, MEM_RELEASE) };
                }
                return Err("cannot write the image's TLS index");
            }
        }

        Ok(Some(Self {
            os_index,
            patched_loads,
            skipped_gs_loads,
            raw_template_bytes,
            zero_fill_bytes,
            callbacks,
            thunks,
        }))
    }

    /// Total static TLS block size (`raw_template_bytes + zero_fill_bytes`),
    /// ensuring `SizeOfZeroFill` is always accounted for on Win11 dynamic DLLs.
    pub const fn total_tls_bytes(&self) -> usize {
        self.raw_template_bytes.saturating_add(self.zero_fill_bytes)
    }

    /// Byte range `[raw_template_bytes .. raw_template_bytes + zero_fill_bytes)`
    /// that must be backed and zero-initialized in every thread's TLS slot.
    pub const fn zero_fill_range(&self) -> std::ops::Range<usize> {
        self.raw_template_bytes..self.total_tls_bytes()
    }
}

/// Builds a fully backed static TLS block from `raw_template` + `zero_fill_bytes`
/// for the Win11 dynamic-DLL `SizeOfZeroFill` quirk, guaranteeing the zero-fill
/// tail is allocated and zeroed.
///
/// Errors (instead of allocating) when the block would exceed
/// [`MAX_TLS_BLOCK_BYTES`].
pub fn build_backed_tls_block(
    raw_template: &[u8],
    zero_fill_bytes: usize,
) -> Result<Vec<u8>, String> {
    let total = check_tls_block_size(raw_template.len(), zero_fill_bytes)?;
    let mut block = vec![0u8; total];
    block[..raw_template.len()].copy_from_slice(raw_template);
    Ok(block)
}

/// Explicitly zeroes the `SizeOfZeroFill` tail of an already-allocated thread
/// TLS slot (`[raw_template_bytes .. raw_template_bytes + zero_fill_bytes)`).
///
/// # Safety
/// `slot_ptr` must be valid for writes of `raw_template_bytes + zero_fill_bytes` bytes.
pub unsafe fn zero_fill_tls_slot_tail(
    slot_ptr: *mut u8,
    raw_template_bytes: usize,
    zero_fill_bytes: usize,
) -> bool {
    if slot_ptr.is_null() || zero_fill_bytes == 0 {
        return false;
    }
    // SAFETY: caller guarantees `slot_ptr` covers raw_template_bytes + zero_fill_bytes.
    unsafe {
        std::ptr::write_bytes(slot_ptr.add(raw_template_bytes), 0, zero_fill_bytes);
    }
    true
}

impl Drop for TlsSetup {
    fn drop(&mut self) {
        #[cfg(windows)]
        if !self.thunks.is_null() {
            // SAFETY: allocated by `alloc_near`; the image is unloaded first.
            unsafe { VirtualFree(self.thunks as *mut c_void, 0, MEM_RELEASE) };
        }
    }
}

/// Finds `mov r64, gs:[0x58]` in the image's code. Returns `(offset, reg)`.
pub(crate) fn find_gs_tls_loads(code: &[u8]) -> Vec<(usize, u8)> {
    let mut found = Vec::new();
    let mut i = 0;
    while i + GS_LOAD_LEN <= code.len() {
        let w = &code[i..i + GS_LOAD_LEN];
        let rex_ok = w[1] & 0xFB == 0x48; // REX.W, optionally REX.R; no X/B
        if w[0] == 0x65
            && rex_ok
            && w[2] == 0x8B
            && w[3] & 0xC7 == 0x04
            && w[4] == 0x25
            && w[5..9] == [0x58, 0, 0, 0]
        {
            let reg = ((w[3] >> 3) & 7) | if w[1] & 0x04 != 0 { 8 } else { 0 };
            // `rsp` as the target would make the call below meaningless.
            if reg != 4 {
                found.push((i, reg));
                i += GS_LOAD_LEN;
                continue;
            }
        }
        i += 1;
    }
    found
}

/// Thunk for one register: `mov reg, gs:[0x58]; lea reg, [reg + index*8]; ret`.
/// `lea` leaves the flags alone, as the original `mov` did.
fn encode_thunk(reg: u8, index: u32) -> Vec<u8> {
    let (rex_rb, low) = (if reg >= 8 { 0x05 } else { 0 }, reg & 7);
    let mut t = vec![
        0x65,
        0x48 | (rex_rb & 0x04),
        0x8B,
        0x04 | (low << 3),
        0x25,
        0x58,
        0,
        0,
        0,
    ];
    t.extend_from_slice(&[0x48 | rex_rb, 0x8D, 0x80 | (low << 3) | low]);
    if low == 4 {
        t.push(0x24); // SIB: base r12, no index
    }
    t.extend_from_slice(&(index.wrapping_mul(8)).to_le_bytes());
    t.push(0xC3);
    t
}

/// # Safety
/// `base` is the mapped image `pe` describes, with no thread running it.
#[cfg(windows)]
unsafe fn redirect_gs_loads(
    base: *mut u8,
    pe: &Pe64Info,
    index: u32,
    reloc_targets: &[u32],
) -> Result<(*mut u8, usize, Vec<u32>), &'static str> {
    let size = pe.size_of_image as usize;
    let code_sections: Vec<(usize, usize)> = pe
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
        .map(|s| {
            let va = s.virtual_addr as usize;
            (va, (s.virtual_size as usize).min(size.saturating_sub(va)))
        })
        .filter(|&(_, len)| len > 0)
        .collect();

    // SAFETY: each span lies inside the mapped image and is readable.
    let mut skipped = Vec::new();
    let sites: Vec<Vec<(usize, u8)>> = code_sections
        .iter()
        .map(|&(va, len)| {
            let mut found =
                find_gs_tls_loads(unsafe { std::slice::from_raw_parts(base.add(va), len) });
            // A pattern overlapping a rebased pointer is data: rewriting it
            // would corrupt the pointer.
            found.retain(|&(off, _)| {
                let rva = (va + off) as u32;
                let overlaps =
                    crate::loader::overlaps_dir64_target(reloc_targets, rva, GS_LOAD_LEN);
                if overlaps {
                    skipped.push(rva);
                }
                !overlaps
            });
            found
        })
        .collect();
    let total: usize = sites.iter().map(Vec::len).sum();
    if total == 0 {
        return Ok((std::ptr::null_mut(), 0, skipped));
    }

    // SAFETY: plain allocation near the image.
    let page = unsafe { alloc_near(base as usize, size, THUNK_PAGE) }
        .ok_or("no free memory within 2 GiB of the image for TLS thunks")?;
    for reg in 0..16u8 {
        let thunk = encode_thunk(reg, index);
        // SAFETY: the page is THUNK_PAGE bytes of fresh RW memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                thunk.as_ptr(),
                page.add(reg as usize * THUNK_SLOT),
                thunk.len(),
            );
        }
    }
    let mut old = 0;
    // SAFETY: the page is ours.
    let sealed =
        unsafe { VirtualProtect(page as *mut c_void, THUNK_PAGE, PAGE_EXECUTE_READ, &mut old) };
    if sealed == 0 {
        // SAFETY: allocated above and not yet referenced by any code.
        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
        return Err("cannot make the TLS thunk page executable");
    }
    // SAFETY: as above.
    unsafe { FlushInstructionCache(GetCurrentProcess(), page as *const c_void, THUNK_PAGE) };

    let mut patched = 0;
    for (&(va, len), sites) in code_sections.iter().zip(&sites) {
        if sites.is_empty() {
            continue;
        }
        // SAFETY: the section is part of the image; protection is restored below.
        let section = unsafe { base.add(va) };
        let mut prev = 0;
        if unsafe {
            VirtualProtect(
                section as *mut c_void,
                len,
                PAGE_EXECUTE_READWRITE,
                &mut prev,
            )
        } == 0
        {
            // Sites left on the raw `gs:[0x58]` load would read another
            // module's TLS entry: a half-redirected image must not run.
            // (Sites already redirected call thunks that are never freed on
            // this path, so the page stays; the image is dropped by the caller.)
            return Err("cannot make a code section writable to redirect TLS loads");
        }
        for &(off, reg) in sites {
            let site = section as usize + off;
            let target = page as usize + reg as usize * THUNK_SLOT;
            let Ok(rel) = i32::try_from(target as i64 - (site as i64 + 5)) else {
                // SAFETY: restoring what VirtualProtect reported.
                unsafe { VirtualProtect(section as *mut c_void, len, prev, &mut prev) };
                return Err("TLS thunk page is out of rel32 range of a load site");
            };
            // `call rel32` then a 4-byte nop, the same 9 bytes as the load.
            let mut call = [0xE8, 0, 0, 0, 0, 0x0F, 0x1F, 0x40, 0x00];
            call[1..5].copy_from_slice(&rel.to_le_bytes());
            // SAFETY: `site..site+9` is the matched load inside this section.
            unsafe { std::ptr::copy_nonoverlapping(call.as_ptr(), site as *mut u8, GS_LOAD_LEN) };
            patched += 1;
        }
        // SAFETY: restoring what VirtualProtect reported.
        unsafe {
            VirtualProtect(section as *mut c_void, len, prev, &mut prev);
            FlushInstructionCache(GetCurrentProcess(), section as *const c_void, len);
        }
    }
    if patched != total {
        return Err("not every TLS-array load of the image was redirected");
    }
    let mut loads: Vec<(u32, u8)> = code_sections
        .iter()
        .zip(&sites)
        .flat_map(|(&(va, _), sites)| sites.iter().map(move |&(at, reg)| ((va + at) as u32, reg)))
        .collect();
    loads.sort_unstable();
    let _ = REDIRECTED.set(loads);
    Ok((page, patched, skipped))
}

/// Writes a `u32` at `at`, lifting page protection for the write (the TLS
/// index normally sits in writable `.data`, but linkers may place it in
/// read-only data). Returns `false` if the protection cannot be changed.
///
/// # Safety
/// `at` points into a mapped image, 4 bytes in range.
#[cfg(windows)]
unsafe fn write_u32_protected(at: *mut u8, value: u32) -> bool {
    let mut old = 0u32;
    // SAFETY: forwarded from the caller.
    if unsafe { VirtualProtect(at as *mut c_void, 4, PAGE_READWRITE, &mut old) } == 0 {
        return false;
    }
    // SAFETY: just made writable.
    unsafe { (at as *mut u32).write_unaligned(value) };
    // SAFETY: restoring what VirtualProtect reported.
    unsafe { VirtualProtect(at as *mut c_void, 4, old, &mut old) };
    true
}

/// Upper bound on TLS callbacks accepted from one image (garbage defence).
pub const MAX_TLS_CALLBACKS: usize = 256;

/// Reads the NULL-terminated TLS callback array at `offset` of the mapped
/// `image` (whose load address is `base_addr`). Every callback must point
/// into the image; a missing terminator, an out-of-image callback or more than
/// [`MAX_TLS_CALLBACKS`] entries is an error rather than a silently shortened
/// list.
pub(crate) fn collect_tls_callbacks(
    image: &[u8],
    offset: usize,
    base_addr: u64,
) -> Result<Vec<usize>, &'static str> {
    let end_addr = base_addr.saturating_add(image.len() as u64);
    let mut callbacks = Vec::new();
    let mut at = offset;
    loop {
        let Some(slot) = at.checked_add(8).and_then(|end| image.get(at..end)) else {
            return Err("TLS callback array is not terminated inside the image");
        };
        let cb = u64::from_le_bytes(slot.try_into().expect("8 bytes"));
        if cb == 0 {
            return Ok(callbacks);
        }
        if cb < base_addr || cb >= end_addr {
            return Err("TLS callback points outside the image");
        }
        if callbacks.len() >= MAX_TLS_CALLBACKS {
            return Err("too many TLS callbacks");
        }
        callbacks.push(cb as usize);
        at += 8;
    }
}

/// Allocates `len` bytes of RW memory within ±2 GiB of the image, so a
/// `call rel32` from any of its code reaches it.
///
/// # Safety
/// Plain Win32 calls; the caller owns the returned memory.
#[cfg(windows)]
unsafe fn alloc_near(base: usize, size: usize, len: usize) -> Option<*mut u8> {
    const REACH: usize = 0x7000_0000;
    let above = (base + size).div_ceil(GRANULARITY) * GRANULARITY;
    let below = base & !(GRANULARITY - 1);
    let mut step = 0;
    while step <= REACH {
        let down = below.checked_sub(GRANULARITY + step).filter(|&a| a != 0);
        for addr in std::iter::once(above + step).chain(down) {
            // SAFETY: asking for a specific free range; null if taken.
            let p = unsafe {
                VirtualAlloc(addr as *mut c_void, len, MEM_COMMIT_RESERVE, PAGE_READWRITE)
            };
            if !p.is_null() {
                return Some(p as *mut u8);
            }
        }
        step += GRANULARITY;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_gs_tls_loads_for_low_and_high_registers() {
        // mov rax, gs:[58h] ; mov r9, gs:[58h] ; mov rsp, gs:[58h] (skipped)
        let code = [
            0x90, 0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0, //
            0x65, 0x4C, 0x8B, 0x0C, 0x25, 0x58, 0, 0, 0, //
            0x65, 0x48, 0x8B, 0x24, 0x25, 0x58, 0, 0, 0,
        ];
        assert_eq!(find_gs_tls_loads(&code), vec![(1, 0), (10, 9)]);
    }

    #[test]
    fn thunks_encode_lea_for_every_register() {
        assert_eq!(
            encode_thunk(0, 3),
            [
                0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0, 0x48, 0x8D, 0x80, 24, 0, 0, 0, 0xC3
            ]
        );
        // r12 needs a SIB byte; r13 does not.
        assert_eq!(
            &encode_thunk(12, 1)[9..],
            [0x4D, 0x8D, 0xA4, 0x24, 8, 0, 0, 0, 0xC3]
        );
        assert_eq!(
            &encode_thunk(13, 1)[9..],
            [0x4D, 0x8D, 0xAD, 8, 0, 0, 0, 0xC3]
        );
        assert!((0..16).all(|r| encode_thunk(r, u32::MAX).len() <= THUNK_SLOT));
    }

    #[test]
    fn backs_and_zeroes_static_tls_zero_fill_tail() {
        let raw = [0xAAu8, 0xBB, 0xCC, 0xDD];
        let mut block = build_backed_tls_block(&raw, 12).unwrap();
        assert_eq!(block.len(), 16);
        assert_eq!(&block[..4], &raw);
        assert!(block[4..].iter().all(|&b| b == 0));

        // Simulate dirty Win11 dynamic-DLL tail and verify explicit zero-fill.
        block[4..].fill(0xFE);
        assert!(unsafe { zero_fill_tls_slot_tail(block.as_mut_ptr(), 4, 12) });
        assert_eq!(&block[..4], &raw);
        assert!(block[4..].iter().all(|&b| b == 0));
    }

    #[test]
    fn oversized_tls_blocks_are_refused_not_allocated() {
        assert_eq!(check_tls_block_size(16, 48), Ok(64));
        assert_eq!(
            check_tls_block_size(MAX_TLS_BLOCK_BYTES, 0),
            Ok(MAX_TLS_BLOCK_BYTES)
        );
        assert!(check_tls_block_size(1, MAX_TLS_BLOCK_BYTES).is_err());
        assert!(check_tls_block_size(usize::MAX, 1).is_err());
        let err = build_backed_tls_block(&[0; 4], u32::MAX as usize).unwrap_err();
        assert!(err.contains("static TLS block too large"), "{err}");
    }

    #[test]
    fn gs_load_overlapping_a_relocation_target_is_detected() {
        // A `mov rax, gs:[58h]` whose bytes sit inside an 8-byte rebased
        // pointer at RVA 0x1004: the load at 0x1000 spans 0x1000..0x1009.
        let targets = [0x1004u32];
        assert!(crate::loader::overlaps_dir64_target(
            &targets,
            0x1000,
            GS_LOAD_LEN
        ));
        assert!(crate::loader::overlaps_dir64_target(
            &targets,
            0x100B,
            GS_LOAD_LEN
        ));
        assert!(!crate::loader::overlaps_dir64_target(
            &targets,
            0x100C,
            GS_LOAD_LEN
        ));
        assert!(!crate::loader::overlaps_dir64_target(
            &targets,
            0xFFB,
            GS_LOAD_LEN
        ));
        assert!(crate::loader::overlaps_dir64_target(
            &targets,
            0xFFC,
            GS_LOAD_LEN
        ));
    }

    fn image_with(words: &[u64]) -> Vec<u8> {
        let mut image = vec![0u8; 0x40];
        for (i, w) in words.iter().enumerate() {
            image[0x10 + i * 8..0x18 + i * 8].copy_from_slice(&w.to_le_bytes());
        }
        image
    }

    #[test]
    fn tls_callback_array_is_collected_until_its_terminator() {
        let base = 0x1_4000_0000u64;
        let image = image_with(&[base + 0x20, base + 0x30, 0]);
        assert_eq!(
            collect_tls_callbacks(&image, 0x10, base),
            Ok(vec![base as usize + 0x20, base as usize + 0x30])
        );
        assert_eq!(
            collect_tls_callbacks(&image_with(&[0]), 0x10, base),
            Ok(vec![])
        );
    }

    #[test]
    fn malformed_tls_callback_arrays_fail_instead_of_truncating() {
        let base = 0x1_4000_0000u64;
        // No terminator before the end of the image.
        let mut image = vec![0u8; 0x20];
        image[0x10..0x18].copy_from_slice(&(base + 0x4).to_le_bytes());
        image[0x18..0x20].copy_from_slice(&(base + 0x8).to_le_bytes());
        assert!(collect_tls_callbacks(&image, 0x10, base).is_err());
        // Array start inside the final 8 bytes.
        assert!(collect_tls_callbacks(&image, 0x1c, base).is_err());
        assert!(collect_tls_callbacks(&image, usize::MAX - 3, base).is_err());
        // A callback outside the image (below, at the end, wild).
        for bad in [base - 1, base + 0x40, 0xdead_beef_0000u64] {
            assert!(collect_tls_callbacks(&image_with(&[bad, 0]), 0x10, base).is_err());
        }
        // More callbacks than any real image has.
        let mut big = vec![0u8; (MAX_TLS_CALLBACKS + 2) * 8 + 8];
        for i in 0..=MAX_TLS_CALLBACKS {
            big[i * 8..i * 8 + 8].copy_from_slice(&(base + 8).to_le_bytes());
        }
        assert!(collect_tls_callbacks(&big, 0, base).is_err());
    }
}
