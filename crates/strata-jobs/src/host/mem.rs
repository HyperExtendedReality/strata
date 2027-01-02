//! Memory of ours near the title, and its code made writable for a change.

pub mod dirty;

use std::fmt;
use std::io;
use std::ops::Range;
use std::ptr::NonNull;

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

pub const PAGE: usize = 0x1000;
const REACH: usize = 1 << 31;
const NEAR_ALIGN: usize = 64 << 10;

pub fn page_size() -> usize {
    PAGE
}

fn invalid() -> io::Error {
    io::Error::from(io::ErrorKind::InvalidInput)
}

fn query(at: usize) -> io::Result<MEMORY_BASIC_INFORMATION> {
    // SAFETY: a structure of integers and pointers, filled by the call.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: our own structure; any address can be asked about.
    let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if got == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(info)
    }
}

fn protect(range: &Range<usize>, protection: u32) -> io::Result<()> {
    let mut before = 0;
    // SAFETY: whole pages that are mapped; no reference is made invalid.
    let ok = unsafe {
        VirtualProtect(
            range.start as *const _,
            range.len(),
            protection,
            &mut before,
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn protections(pages: &Range<usize>) -> io::Result<Left> {
    let mut parts = Vec::new();
    let mut at = pages.start;
    while at < pages.end {
        let info = query(at)?;
        if info.State != MEM_COMMIT {
            return Err(invalid());
        }
        let end = (info.BaseAddress as usize + info.RegionSize).min(pages.end);
        parts.push((at..end, info.Protect));
        at = end;
    }
    Ok(parts)
}

/// Pages and the protection that is to be theirs.
pub type Left = Vec<(Range<usize>, u32)>;

pub fn reprotect(parts: &[(Range<usize>, u32)]) -> Result<(), (io::Error, Left)> {
    let mut first = None;
    let mut refused = Vec::new();
    for (range, protection) in parts {
        if let Err(error) = protect(range, *protection) {
            first.get_or_insert(error);
            refused.push((range.clone(), *protection));
        }
    }
    first.map_or(Ok(()), |error| Err((error, refused)))
}

#[derive(Debug)]
pub struct PatchError {
    pub source: io::Error,
    /// Whether the bytes went in all the same.
    pub written: bool,
    /// Pages left writable.
    pub left: Left,
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.source)?;
        if self.written {
            f.write_str(", after the bytes went in")?;
        }
        for (range, _) in &self.left {
            write!(f, "; {:#x}..{:#x} left writable", range.start, range.end)?;
        }
        Ok(())
    }
}

impl std::error::Error for PatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// # Safety
/// Nobody else uses those bytes while `f` runs, and what it writes is what the
/// program is to find there.
pub unsafe fn patch<R>(at: usize, len: usize, f: impl FnOnce(&mut [u8]) -> R) -> io::Result<R> {
    // SAFETY: as this function's contract.
    unsafe { patch_reporting(at, len, f) }.map_err(|error| error.source)
}

/// # Safety
/// As [`patch`].
pub unsafe fn patch_reporting<R>(
    at: usize,
    len: usize,
    f: impl FnOnce(&mut [u8]) -> R,
) -> Result<R, PatchError> {
    let refused = |source| PatchError {
        source,
        written: false,
        left: Vec::new(),
    };
    if len == 0 {
        return Ok(f(&mut []));
    }
    let end = at.checked_add(len).ok_or_else(|| refused(invalid()))?;
    let pages = (at & !(PAGE - 1))..end.next_multiple_of(PAGE);
    let before = protections(&pages).map_err(refused)?;
    let code = |protection: u32| {
        protection & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE) != 0
    };
    for (range, protection) in &before {
        let open = if code(*protection) {
            PAGE_EXECUTE_READWRITE
        } else {
            PAGE_READWRITE
        };
        if let Err(source) = protect(range, open) {
            let left = reprotect(&before).err().map(|(_, left)| left);
            return Err(PatchError {
                source,
                written: false,
                left: left.unwrap_or_default(),
            });
        }
    }
    // SAFETY: mapped, and now readable and writable; the caller owns its bytes.
    let out = f(unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) });
    // SAFETY: our own process.
    unsafe { FlushInstructionCache(GetCurrentProcess(), at as *const _, len) };
    reprotect(&before).map_err(|(source, left)| PatchError {
        source,
        written: true,
        left,
    })?;
    Ok(out)
}

/// `bytes` as code of ours, anywhere, for the life of the process.
pub fn code(bytes: &[u8]) -> io::Result<NonNull<u8>> {
    if bytes.is_empty() {
        return Err(invalid());
    }
    // SAFETY: a new mapping wherever there is room.
    let place = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            bytes.len(),
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    let place = NonNull::new(place.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
    // SAFETY: fresh, writable and long enough.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), place.as_ptr(), bytes.len()) };
    seal(place, bytes.len())?;
    Ok(place)
}

/// `len` writable bytes within a 32-bit jump of every place in `range`.
pub fn near(range: Range<usize>, len: usize) -> io::Result<NonNull<u8>> {
    let len = len
        .checked_next_multiple_of(PAGE)
        .filter(|&len| len > 0 && range.start <= range.end)
        .ok_or_else(invalid)?;
    let lowest = range.end.saturating_sub(REACH).max(NEAR_ALIGN);
    let highest = range.start.checked_add(REACH).ok_or_else(invalid)?;
    let take = |at: usize| {
        // SAFETY: a free place; the system refuses one that has been taken since.
        let place = unsafe {
            VirtualAlloc(
                at as *const _,
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        NonNull::new(place.cast::<u8>())
    };
    // Upwards from the range first, then downwards.
    let mut at = range.end;
    while at < highest {
        let info = query(at)?;
        let end = info.BaseAddress as usize + info.RegionSize;
        let start = at.next_multiple_of(NEAR_ALIGN);
        if info.State == MEM_FREE
            && start + len <= end.min(highest)
            && let Some(place) = take(start)
        {
            return Ok(place);
        }
        at = end;
    }
    let mut at = range.start;
    while at > lowest {
        let info = query(at - 1)?;
        let start = info.BaseAddress as usize;
        let end = (start + info.RegionSize).min(at);
        if info.State == MEM_FREE
            && let Some(place) = end.checked_sub(len).map(|place| place & !(NEAR_ALIGN - 1))
            && place >= start.max(lowest)
            && let Some(place) = take(place)
        {
            return Ok(place);
        }
        at = start;
    }
    Err(io::Error::from(io::ErrorKind::OutOfMemory))
}

/// Closes `len` bytes from `at` (whole pages) as code: written again only through [`patch`].
pub fn seal(at: NonNull<u8>, len: usize) -> io::Result<()> {
    let start = at.as_ptr() as usize;
    protect(
        &(start..start + len.next_multiple_of(PAGE)),
        PAGE_EXECUTE_READ,
    )
}

/// Gives a [`near`] mapping back that nothing refers to.
pub fn unmap_near(at: NonNull<u8>) {
    // SAFETY: a mapping of ours, by contract unused.
    unsafe { VirtualFree(at.as_ptr().cast(), 0, MEM_RELEASE) };
}
