//! Pages for tests that run a stub.

use std::ops::Range;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
    VirtualFree, VirtualProtect,
};

#[derive(Clone, Copy)]
pub(super) enum Access {
    ReadWrite,
    ReadExecute,
}

impl Access {
    fn flag(self) -> u32 {
        match self {
            Access::ReadWrite => PAGE_READWRITE,
            Access::ReadExecute => PAGE_EXECUTE_READ,
        }
    }
}

pub(super) struct Mapping {
    at: *mut u8,
    len: usize,
}

impl Mapping {
    pub(super) fn anonymous(len: usize, access: Access) -> Option<Self> {
        // SAFETY: a fresh allocation.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                access.flag(),
            )
        };
        (!at.is_null()).then_some(Self { at: at.cast(), len })
    }
    pub(super) fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        // SAFETY: our own pages, writable until `protect`.
        Some(unsafe { std::slice::from_raw_parts_mut(self.at, self.len) })
    }
    pub(super) fn protect(&self, range: Range<usize>, access: Access) -> Option<()> {
        let mut was = 0;
        // SAFETY: inside our own pages.
        let done = unsafe {
            VirtualProtect(
                self.at.add(range.start).cast(),
                range.len(),
                access.flag(),
                &mut was,
            )
        };
        (done != 0).then_some(())
    }
    pub(super) fn addr(&self) -> usize {
        self.at as usize
    }
    pub(super) fn as_ptr(&self) -> *const u8 {
        self.at
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: allocated by `anonymous`, used by nobody any more.
        unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
    }
}

/// `bytes` as code that can run.
pub(super) fn code(bytes: &[u8]) -> Option<Mapping> {
    let mut map = Mapping::anonymous(bytes.len(), Access::ReadWrite)?;
    map.as_mut_slice()?[..bytes.len()].copy_from_slice(bytes);
    map.protect(0..bytes.len(), Access::ReadExecute)?;
    Some(map)
}
