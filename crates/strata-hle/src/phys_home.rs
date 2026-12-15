//! What a 64 KiB physical page holds while no view shows it.
//!
//! A view of a physical page (`XMemMapPhysicalPages`, `...Scatter`,
//! `CopyPageMappings*X`) is a copy of the page here, not an alias of it, and
//! a page no view shows had nowhere to keep its bytes: a DirectStorage
//! request naming such a page by number failed (`E_DSTORAGE_XS_ACCESS_VIOLATION`)
//! and the title went on with an asset that never arrived. Here each such
//! page has a home: its bytes while it is shown nowhere. A page that loses
//! its last view keeps what the view showed; a page that gains a view shows
//! what it holds (its home, or another view of it).
//!
//! A home's buffer lives until the page is freed: a request resolved to it
//! may still land after the page was mapped, and its bytes are then passed
//! on to the page's views ([`redirect`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use strata_gpu::memory::AddressSpace;

const PAGE: usize = 64 * 1024;

struct Home {
    buf: Box<[u8]>,
    /// The page is shown nowhere: this buffer is what it holds.
    live: bool,
}

#[derive(Default)]
struct Homes {
    by_pfn: HashMap<u64, Home>,
    /// Buffer address to page number.
    by_addr: BTreeMap<u64, u64>,
}

static HOMES: Mutex<Option<Homes>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Homes) -> R) -> R {
    let mut g = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Homes::default))
}

impl Homes {
    fn buf(&mut self, pfn: u64) -> &mut Home {
        let by_addr = &mut self.by_addr;
        self.by_pfn.entry(pfn).or_insert_with(|| {
            let buf = vec![0u8; PAGE].into_boxed_slice();
            by_addr.insert(buf.as_ptr() as u64, pfn);
            Home { buf, live: true }
        })
    }
}

/// The address page `pfn`'s bytes are written at while no view shows it.
pub fn home_of(pfn: u64) -> u64 {
    // A section's page: its home is the page itself.
    if let Some(home) = crate::phys_section::home(pfn) {
        return home;
    }
    with(|h| {
        let home = h.buf(pfn);
        home.live = true;
        home.buf.as_ptr() as u64
    })
}

/// Page `pfn` was freed: its home goes.
pub fn free(pfn: u64) {
    with(|h| {
        if let Some(home) = h.by_pfn.remove(&pfn) {
            h.by_addr.remove(&(home.buf.as_ptr() as u64));
        }
    });
}

/// Call before the view at `va` stops showing its page: when it is the
/// page's last view, the page keeps the bytes it shows.
pub fn before_unmap(space: &AddressSpace, va: u64) {
    let va = va & !(PAGE as u64 - 1);
    let Some(pfn) = space.physical_page_at(va) else {
        return;
    };
    // A section's page keeps its bytes in the section.
    if crate::phys_section::is_view(va) {
        return;
    }
    if space.views_of_physical_page(pfn) != [va] {
        return;
    }
    if !crate::d3d12x::readable(va, PAGE) {
        return;
    }
    // SAFETY: checked committed and readable.
    let bytes = unsafe { std::slice::from_raw_parts(va as *const u8, PAGE) };
    let kept = with(|h| {
        if !h.by_pfn.contains_key(&pfn) && bytes.iter().all(|&b| b == 0) {
            // A zero page needs no home: a new one reads zero.
            return false;
        }
        let home = h.buf(pfn);
        home.buf.copy_from_slice(bytes);
        home.live = true;
        true
    });
    if kept {
        count(&TO_HOME);
    }
}

/// Call after page `pfn` became shown at `va` (it was not before): a page
/// shown nowhere until now shows what its home holds. (Another view of a
/// page shown elsewhere is not copied: one page is often scattered over
/// thousands of slots, and the views were never copied from one another.)
pub fn after_map(space: &AddressSpace, pfn: u64, va: u64) {
    let va = va & !(PAGE as u64 - 1);
    if crate::phys_section::is_view(va) {
        // The same memory as every other view: nothing to copy.
        return;
    }
    note_aliased(space, pfn, va);
    if !with(|h| h.by_pfn.get(&pfn).is_some_and(|home| home.live)) {
        // Shown elsewhere already: the new view shows what the page holds
        // there, not what its slot held before (run 110's crash read a heap
        // node from a slot that kept another page's bytes).
        if let Some(&from) = space
            .views_of_physical_page(pfn)
            .iter()
            .find(|&&v| v & !(PAGE as u64 - 1) != va)
        {
            let mut regions = crate::d3d12x::RegionCache::default();
            if regions.writable(va, PAGE) && regions.readable(from, PAGE) {
                // SAFETY: both checked committed; distinct 64 KiB pages.
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, va as *mut u8, PAGE) };
                count(&FROM_VIEW);
            }
        }
        return;
    }
    let mut regions = crate::d3d12x::RegionCache::default();
    if !regions.writable(va, PAGE) {
        return;
    }
    with(|h| {
        if let Some(home) = h.by_pfn.get_mut(&pfn) {
            // SAFETY: checked committed and writable.
            unsafe {
                std::ptr::copy_nonoverlapping(home.buf.as_ptr(), va as *mut u8, PAGE);
            }
            home.live = false;
        }
    });
    count(&FROM_HOME);
}

static FROM_VIEW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FROM_HOME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TO_HOME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn count(c: &std::sync::atomic::AtomicU64) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = c.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() && n >= 64 {
        crate::crash::log_line(&format!(
            "physical pages: {} views filled from a home, {} from another view, {} homes kept",
            FROM_HOME.load(Relaxed),
            FROM_VIEW.load(Relaxed),
            TO_HOME.load(Relaxed)
        ));
    }
}

/// Where bytes meant for `dst..dst + len` go: there, and when `dst` is in
/// the home of a page that has since been mapped, the page's views too.
pub fn redirect(dst: usize, len: usize, views: impl Fn(u64) -> Vec<u64>) -> Vec<usize> {
    let hit = with(|h| {
        let (&base, &pfn) = h.by_addr.range(..=dst as u64).next_back()?;
        let off = dst as u64 - base;
        (off + len as u64 <= PAGE as u64 && !h.by_pfn.get(&pfn)?.live).then_some((pfn, off))
    });
    let mut out = vec![dst];
    if let Some((pfn, off)) = hit {
        out.extend(views(pfn).into_iter().map(|v| (v + off) as usize));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_home_hands_its_bytes_to_the_views_after_it() {
        let pfn = 0xABCDE;
        let at = home_of(pfn);
        // SAFETY: a home is a writable 64 KiB buffer.
        unsafe { *(at as *mut u8).add(5) = 7 };
        let mut view = vec![0u8; PAGE * 2];
        let va = (view.as_mut_ptr() as u64).next_multiple_of(PAGE as u64);
        let mut space = AddressSpace::default();
        space.map_physical_view(pfn, va);
        after_map(&space, pfn, va);
        // SAFETY: inside `view`.
        assert_eq!(unsafe { *(va as *const u8).add(5) }, 7);
        // A late write to the home reaches the view as well.
        let rows = redirect(at as usize + 5, 1, |p| {
            space.views_of_physical_page(p).to_vec()
        });
        assert_eq!(rows, vec![at as usize + 5, va as usize + 5]);
        // The last view going keeps its bytes.
        // SAFETY: inside `view`.
        unsafe { *(va as *mut u8).add(9) = 3 };
        before_unmap(&space, va);
        // SAFETY: a home is 64 KiB.
        assert_eq!(unsafe { *(at as *const u8).add(9) }, 3);
        free(pfn);
    }
}

/// Logs (the first 64 times) a page that gains a view while another view
/// still shows it: views are copies here, so the title's writes through one
/// do not reach the other, where on the console both are the same memory
/// (MiniXS maps every view of a page from one section for this). Evidence
/// for the crash at game+0x4e9b54a, a heap node read as zeros.
fn note_aliased(space: &AddressSpace, pfn: u64, va: u64) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SAID: AtomicU32 = AtomicU32::new(0);
    static ALIASED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let others: Vec<u64> = space
        .views_of_physical_page(pfn)
        .iter()
        .copied()
        .filter(|&v| v & !(PAGE as u64 - 1) != va)
        .collect();
    if others.is_empty() {
        return;
    }
    let n = ALIASED.fetch_add(1, Ordering::Relaxed) + 1;
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 || n.is_power_of_two() {
        crate::crash::log_line(&format!(
            "physical page {pfn:#x} shown at {va:#x} while also at {others:x?} ({n} such views so far)"
        ));
    }
}
