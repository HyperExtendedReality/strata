//! The title's release of a resource map, checked first.
//!
//! `xmem_resource_map_release_q(manager, map)` (`+0x4f8ea40`) gives each chunk
//! back to the allocator its size names: under 0x801 bytes the tiny slab, else the
//! pager. Run G277 crashed there after 483 s: a chunk at 0x4870d20000 that held
//! about 15 KB of a streamed resource had a size of 0, the slab knew no such page
//! and read past the end of its table (`+0x550a5f6`). What cleared the size is not
//! known. A chunk like that is named here, with the map and who wrote near it, and
//! left out of the release: its memory stays handed out, at most one block.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const RELEASE_MAP: usize = 0x04f8_ea40;
/// Five pushes, `sub rsp, 20h`, `mov rdi, rcx`, `mov rcx, rdx`.
const ENTRY: [u8; 17] = [
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xcf, 0x48, 0x89,
    0xd1,
];
/// Maps with such a chunk that are reported in full.
const REPORTS: u32 = 16;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static FOUND: AtomicU32 = AtomicU32::new(0);

type ReleaseFn = unsafe extern "system" fn(usize, *mut u8) -> usize;

/// The chunks of `map` (`{source, destination, size}` of 24 bytes from +16,
/// their count the sum of bytes +0 and +1) that have a place `known` says is
/// the pager's, but no size. A map with a page count (+2) goes back whole.
///
/// # Safety
/// `map` is a live resource map.
unsafe fn sizeless(map: *const u8, known: impl Fn(usize) -> bool) -> Vec<usize> {
    // SAFETY: the map's header and chunks, by the contract.
    unsafe {
        if map.add(2).cast::<u16>().read_unaligned() != 0 {
            return Vec::new();
        }
        let count = usize::from(map.read()) + usize::from(map.add(1).read());
        (0..count)
            .filter(|i| {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                let at = chunk.add(1).read_unaligned() as usize;
                at != 0 && chunk.add(2).read_unaligned() == 0 && known(at)
            })
            .collect()
    }
}

unsafe extern "system" fn release(manager: usize, map: *mut u8) -> usize {
    // SAFETY: the title's map, alive for the call.
    for i in unsafe { sizeless(map, |at| crate::pager::in_arena(at, 1)) } {
        // SAFETY: chunk `i` of the map, as `sizeless` read it.
        let place = unsafe { map.add(16 + 24 * i + 8).cast::<u64>() };
        // SAFETY: as above.
        let at = unsafe { place.read_unaligned() };
        let n = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= REPORTS {
            crate::crash::log_line(&format!(
                "resource map release: chunk {i} at {at:#x} has no size; it is not given back ({n} so far)"
            ));
            crate::crash::log_memory("map", map as usize);
            for line in strata_gpu::watch::near(map as u64, 0x100, |_| None) {
                crate::crash::log_line(&format!("near the map: {line}"));
            }
            for line in strata_gpu::watch::near(at, 1, |_| None) {
                crate::crash::log_line(&format!("at the chunk: {line}"));
            }
        }
        // The title passes over a chunk with no place.
        // SAFETY: as above.
        unsafe { place.write_unaligned(0) };
    }
    // SAFETY: stored before the jump to here was written.
    unsafe {
        std::mem::transmute::<usize, ReleaseFn>(ORIGINAL.load(Ordering::Acquire))(manager, map)
    }
}

/// Puts the check in front of the title's release (known build only).
pub fn hook(base: usize, size: usize) {
    if RELEASE_MAP + ENTRY.len() > size {
        return;
    }
    let at = base + RELEASE_MAP;
    // SAFETY: inside the mapped image.
    if unsafe { std::slice::from_raw_parts(at as *const u8, ENTRY.len()) } != ENTRY {
        return;
    }
    let Some(original) = crate::title_fixes::relay_of(at, &ENTRY) else {
        return;
    };
    ORIGINAL.store(original, Ordering::Release);
    let mut jump = crate::title_fixes::far_jump(release as *const () as usize).to_vec();
    jump.resize(ENTRY.len(), 0xcc);
    // SAFETY: the bytes compared above; no title code has run yet.
    let done = unsafe { crate::patch::write_code(at as *mut u8, &ENTRY, &jump) };
    crate::crash::log_line(&format!(
        "title fix: resource map release checked: {}",
        if done == crate::patch::PatchResult::Applied {
            "yes"
        } else {
            "NO"
        }
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(header: [u8; 4], chunks: &[[u64; 3]]) -> Vec<u8> {
        let mut m = header.to_vec();
        m.resize(16, 0);
        for v in chunks.iter().flatten() {
            m.extend_from_slice(&v.to_le_bytes());
        }
        m
    }

    #[test]
    fn only_a_placed_chunk_of_the_pager_without_a_size_is_left_out() {
        let ours = |at: usize| at >= 0x48_0000_0000;
        let chunks = [
            [0, 0x48_70d2_0000, 0],  // run G277's
            [0, 0x48_70d2_0000, 16], // the tiny slab's
            [0, 0x48_70d3_0000, 0x5a00],
            [0, 0, 0],              // never placed
            [0, 0x10_0000_0000, 0], // not the pager's
            [0, 0x48_0000_0000, 0], // past the count
        ];
        let m = map([2, 3, 0, 0], &chunks);
        // SAFETY: a map of five chunks, as its header says.
        assert_eq!(unsafe { sizeless(m.as_ptr(), ours) }, [0]);
        let whole = map([2, 3, 1, 0], &chunks);
        // SAFETY: as above.
        assert!(unsafe { sizeless(whole.as_ptr(), ours) }.is_empty());
    }

    #[test]
    fn the_jump_fits_the_entry() {
        assert!(crate::title_fixes::far_jump(1).len() <= ENTRY.len());
    }
}
