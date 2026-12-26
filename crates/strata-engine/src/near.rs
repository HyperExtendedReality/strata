//! Memory of ours that a 32-bit displacement in the title's code reaches.

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

use crate::{Result, bail};

/// A fresh writable page within reach of `[base, base + size)`. Never freed.
pub fn near(base: usize, size: usize) -> Result<*mut u8> {
    near_block(base, size, 4096)
}

/// `len` writable, zeroed bytes within reach of `[base, base + size)`.
/// Never freed.
pub fn near_block(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    if size >= 1 << 30 {
        bail!("image too large for a page of ours within reach");
    }
    let above = (base + size).next_multiple_of(GRANULE);
    let below = (base & !(GRANULE - 1)).checked_sub(len.next_multiple_of(GRANULE));
    for k in 0..(1usize << 14) {
        let hints = [
            below.and_then(|b| b.checked_sub(k * GRANULE)),
            Some(above + k * GRANULE),
        ];
        for hint in hints.into_iter().flatten() {
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const _,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Ok(p.cast());
            }
        }
    }
    bail!("no free page near the image")
}
