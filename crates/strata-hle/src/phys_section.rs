//! Physical pages that are the same memory at every address they are shown.
//!
//! On the console a 64 KiB physical page mapped at two addresses is one page: a
//! write through either is seen through both. Strata's views were copies
//! (`phys_home`), and the title's heap read a node from a view that never saw
//! the write made through another (the crash at `+0x4e9b54a`, runs 109 and
//! 110)., each batch of physical pages is a section here, and showing a page
//! maps a view of its piece of the section with `MapViewOfFile3` into a
//! placeholder.
//!
//! Every title XMem reservation is a placeholder ([`reserve`]), and each
//! 64 KiB slot of it is one of: still a placeholder (nothing there yet),
//! a view of a page ([`show`]), or a private page of its own ([`private`],
//! for memory the title commits without a physical page, and for a page it
//! unmaps, which reads zero as it did before). A slot changes from one to
//! another through a placeholder of exactly its size.
//!
//! Each section is also mapped whole at an address of Strata's (its *home*):
//! a write that names a page by number (DirectStorage) goes there and is
//! seen in every view.
//!
//! A GPU import pins the memory it found, so a slot that changes inside an
//! imported range is reported ([`take_changed`]) and the range imported
//! again by the caller.
//!
//! While a slot changes, it is briefly a placeholder: a title thread that
//! touches it then faults, and [`settle_fault`] (from Strata's vectored
//! handler) waits for the change and runs the access again.
//!
//! `STRATA_PHYS_SECTIONS=0` keeps the copies.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};
use strata_shader::fast_hash::HashMap;

pub const PAGE: u64 = 0x1_0000;

/// Whether physical pages are sections (set once, before the first
/// reservation).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(windows)
            && !cfg!(test)
            && crate::envx::var("STRATA_PHYS_SECTIONS").map_or(true, |v| v != "0")
    })
}

struct Section {
    handle: usize,
    home: u64,
    /// Which pages are committed, a bit each. A section is created reserved and a page is committed
    /// the first time it is shown or written through its home ([`Section::commit_page`]): a page
    /// the title allocates and never maps costs no system commit. Committed through any view, a
    /// page is committed for all.
    committed: Box<[std::sync::atomic::AtomicU64]>,
}

impl Section {
    /// Commits page `index`, through its view at `at` (or its home).
    fn commit_page(&self, index: u64, at: u64) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let (word, bit) = ((index / 64) as usize, 1u64 << (index % 64));
        if self.committed[word].load(Acquire) & bit != 0 {
            return true;
        }
        if !os::commit(at, PAGE) {
            log_commit_failure(at);
            return false;
        }
        if self.committed[word].fetch_or(bit, AcqRel) & bit == 0 {
            stats::committed(PAGE);
        }
        true
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        crate::tex_watch::section_gone(self as *const Section as usize);
        let pages: u64 = self
            .committed
            .iter()
            .map(|w| u64::from(w.load(std::sync::atomic::Ordering::Relaxed).count_ones()))
            .sum();
        stats::gone(pages * PAGE);
        os::close_section(self.handle, self.home);
    }
}

#[derive(Clone)]
struct Backing {
    section: Arc<Section>,
    index: u64,
}

impl Backing {
    fn same(&self, other: &Backing) -> bool {
        Arc::ptr_eq(&self.section, &other.section) && self.index == other.index
    }
    /// The page's identity for [`crate::tex_watch`]: its section and index.
    fn key(&self) -> (usize, u64) {
        (Arc::as_ptr(&self.section) as usize, self.index)
    }
    fn home(&self) -> u64 {
        self.section.home + self.index * PAGE
    }
    /// Commits the page (through its home).
    fn commit(&self) -> bool {
        self.section.commit_page(self.index, self.home())
    }
}

enum Slot {
    View(Backing),
    Private,
    /// A view of the shared filler page ([`fill`]): memory for a GPU import
    /// to cover where the title mapped nothing, costing no commit.
    Filler,
}

#[derive(Default)]
struct State {
    pages: HashMap<u64, Backing>,
    /// Placeholder reservations: base to length.
    reservations: BTreeMap<u64, u64>,
    /// Slots that are not placeholders, by address.
    slots: HashMap<u64, Slot>,
    /// Slots changed since [`take_changed`].
    changed: Vec<u64>,
    /// Slots decommitted (a GPU import over them is stale until renewed).
    decommitted: strata_shader::fast_hash::HashSet<u64>,
    /// Slots decommitted since the last [`take_emptied`].
    emptied: Vec<u64>,
    /// The slots showing each page (by [`Backing::key`]).
    views: HashMap<(usize, u64), Vec<u64>>,
    /// The filler page's section (made at the first [`fill`]) and how many
    /// slots show it; a new one is made after [`FILLER_SHARE`].
    filler: Option<(Arc<Section>, u32)>,
    /// Filler sections given up for a newer one (their views keep them).
    old_fillers: Vec<Arc<Section>>,
}

/// Slots one filler page is shown at, at most. Each GPU import over a
/// filler slot locks the page again, and one page locked tens of thousands
/// of times stopped every later Vulkan allocation (runs 158-200: device and
/// host memory allocation failures ~10 s after the filler passed 2 GiB,
/// with 7 GB of VRAM free). 256 slots (16 MiB) a page keeps the cost at
/// 64 KiB of commit per 16 MiB filled.
const FILLER_SHARE: u32 = 256;

/// A new committed one-page section for filler views.
fn new_filler() -> Option<Arc<Section>> {
    let (handle, home) = os::new_section(PAGE)?;
    let section = Arc::new(Section {
        handle,
        home,
        committed: vec![std::sync::atomic::AtomicU64::new(0)].into(),
    });
    section.commit_page(0, home).then_some(section)
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Slot changes made so far (a fault retried with none since is real).
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static HOLDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_FAULT: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    HOLDING.with(|h| h.set(true));
    let r = f(g.get_or_insert_with(State::default));
    HOLDING.with(|h| h.set(false));
    r
}

/// Backs freshly allocated pages `pfns` with one section, mapped whole at
/// its home. False (nothing kept) if the host refuses.
pub fn alloc(pfns: &[u64]) -> bool {
    if pfns.is_empty() {
        return true;
    }
    let n = pfns.len() as u64;
    let Some((handle, home)) = os::new_section(n * PAGE) else {
        crate::crash::log_line(&format!(
            "physical pages: a section of {n} pages was refused: {}",
            std::io::Error::last_os_error()
        ));
        return false;
    };
    let committed = (0..n.div_ceil(64))
        .map(|_| std::sync::atomic::AtomicU64::new(0))
        .collect();
    let section = Arc::new(Section {
        handle,
        home,
        committed,
    });
    stats::allocated(n * PAGE);
    with(|s| {
        for (index, &pfn) in pfns.iter().enumerate() {
            s.pages.insert(
                pfn,
                Backing {
                    section: section.clone(),
                    index: index as u64,
                },
            );
        }
    });
    true
}

/// The slots showing page `pfn` now (empty if no section backs it).
pub fn shown_at(pfn: u64) -> Vec<u64> {
    with(|s| {
        s.pages
            .get(&pfn)
            .and_then(|b| s.views.get(&b.key()).cloned())
            .unwrap_or_default()
    })
}

/// Page `pfn` was freed. Views of it stay until their slots change (the
/// section lives while any view does).
pub fn free(pfn: u64) {
    with(|s| s.pages.remove(&pfn));
}

/// The address of page `pfn` in its section's home (every view shows the
/// same bytes).
/// The page is committed first: its home is written next.
pub fn home(pfn: u64) -> Option<u64> {
    with(|s| s.pages.get(&pfn).filter(|b| b.commit()).map(Backing::home))
}

/// Whether page `pfn` is a section's.
pub fn backs(pfn: u64) -> bool {
    with(|s| s.pages.contains_key(&pfn))
}

/// Reserves `size` bytes at `addr` (or anywhere when 0) as one placeholder.
pub fn reserve(addr: u64, size: u64) -> u64 {
    let base = os::reserve_placeholder(addr, size);
    trace("sec reserve", base, size, addr);
    if base != 0 {
        with(|s| s.reservations.insert(base, size));
    }
    base
}

/// Takes over a placeholder reservation made elsewhere (`base` 0: none).
pub fn adopt(base: u64, size: u64) {
    trace("sec adopt", base, size, 0);
    if base != 0 {
        with(|s| s.reservations.insert(base, size));
    }
}

/// Whether `va` lies in a placeholder reservation.
pub fn managed(va: u64) -> bool {
    with(|s| reservation_of(s, va).is_some())
}

fn reservation_of(s: &State, va: u64) -> Option<(u64, u64)> {
    let (&b, &l) = s.reservations.range(..=va).next_back()?;
    (va < b + l).then_some((b, l))
}

fn slots_in(va: u64, len: u64) -> impl Iterator<Item = u64> {
    let start = va & !(PAGE - 1);
    let end = va.saturating_add(len).next_multiple_of(PAGE);
    (start..end).step_by(PAGE as usize)
}

/// Turns slot `at` back into a placeholder of exactly its size.
fn leave(s: &mut State, at: u64) -> bool {
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::Release);
    crate::tex_watch::slot_changing(at);
    match s.slots.remove(&at) {
        Some(Slot::View(b)) => {
            if let Some(v) = s.views.get_mut(&b.key()) {
                v.retain(|&x| x != at);
                if v.is_empty() {
                    s.views.remove(&b.key());
                }
            }
            os::unmap_view_keep_placeholder(at)
        }
        Some(Slot::Private) => os::free_keep_placeholder(at),
        Some(Slot::Filler) => os::unmap_view_keep_placeholder(at),
        None => {
            // Inside a larger placeholder: split this slot out. (Already
            // exactly this slot: the call fails, and there is nothing to do.)
            os::split_placeholder(at);
            true
        }
    }
}

/// Shows page `pfn` at slot `at` (64 KiB aligned, in a reservation). False
/// leaves the slot as it was when it can be, else a zero private page.
pub fn show(at: u64, pfn: u64) -> bool {
    static NO_VIEWS: OnceLock<bool> = OnceLock::new();
    if *NO_VIEWS
        .get_or_init(|| crate::envx::var("STRATA_SECTIONS_NO_VIEWS").is_ok_and(|v| v == "1"))
    {
        return false;
    }
    let _changing = changing(at, PAGE);
    with(|s| {
        let Some(b) = s.pages.get(&pfn).cloned() else {
            return false;
        };
        if reservation_of(s, at).is_none() {
            return false;
        }
        if let Some(Slot::View(v)) = s.slots.get(&at)
            && v.same(&b)
        {
            return true;
        }
        trace("sec show", at, PAGE, pfn);
        match s.slots.get(&at) {
            Some(Slot::Private) => tally("a view replaced a private page", &OVER_PRIVATE),
            Some(Slot::View(_)) => tally("a view replaced another view", &OVER_VIEW),
            Some(Slot::Filler) | None => {}
        }
        if !leave(s, at) {
            return false;
        }
        s.changed.push(at);
        // The page gets a view that is writable: its other views must not
        // stay read-only for the texture watch.
        crate::tex_watch::page_showing(b.key());
        if os::map_view(b.section.handle, b.index * PAGE, at) {
            if !b.section.commit_page(b.index, at) {
                // No memory for the page: the slot reads zero instead.
                os::unmap_view_keep_placeholder(at);
                if os::replace_private(at) {
                    s.slots.insert(at, Slot::Private);
                }
                return false;
            }
            s.views.entry(b.key()).or_default().push(at);
            s.slots.insert(at, Slot::View(b));
            keep_execute(at);
            crate::pin_demand::slot_filled(at);
            true
        } else {
            log_failure("map a view", at);
            if os::replace_private(at) {
                s.slots.insert(at, Slot::Private);
            }
            false
        }
    })
}

/// Makes slot `at` a private page: a fresh zero page unless it already is
/// one (its bytes are kept then).
pub fn private(at: u64) -> bool {
    let _changing = changing(at, PAGE);
    with(|s| {
        if reservation_of(s, at).is_none() {
            return false;
        }
        if matches!(s.slots.get(&at), Some(Slot::Private)) {
            return true;
        }
        trace("sec private", at, PAGE, 0);
        if !leave(s, at) {
            return false;
        }
        s.changed.push(at);
        if os::replace_private(at) {
            s.slots.insert(at, Slot::Private);
            keep_execute(at);
            crate::pin_demand::slot_filled(at);
            true
        } else {
            log_failure("commit a private page", at);
            false
        }
    })
}

/// The title unmapped slot `at`: it shows the filler page from now on, so an
/// import over it still has every page backed and no memory is held for it.
/// (A private page was put there before, one for every page the title let go
/// of.) A slot that is a private page already stays one.
pub fn unshow(at: u64) -> bool {
    let _changing = changing(at, PAGE);
    let left = with(|s| {
        if reservation_of(s, at).is_none() {
            return None;
        }
        if matches!(s.slots.get(&at), Some(Slot::Private | Slot::Filler)) {
            return Some(false);
        }
        trace("sec unshow", at, PAGE, 0);
        if !leave(s, at) {
            return None;
        }
        s.changed.push(at);
        Some(true)
    });
    match left {
        Some(true) => fill(at, PAGE),
        Some(false) => true,
        None => false,
    }
}

/// A new slot where the title made its memory executable stays so (the
/// host pages are otherwise read/write: `thunks::promote_host_execute_readwrite`).
fn keep_execute(at: u64) {
    const EXECUTE: u32 = 0xf0;
    if crate::xmem_reserve::protection_at(at) & EXECUTE != 0 {
        os::protect(at, PAGE, 0x40);
    }
}

/// Whether slot `at` shows a section page.
pub fn is_view(at: u64) -> bool {
    with(|s| matches!(s.slots.get(&(at & !(PAGE - 1))), Some(Slot::View(_))))
}

/// Commits `[va, va + len)`: each slot still a placeholder becomes a zero
/// private page; views and private pages stay. False if the range is not
/// all in reservations or the host refuses.
pub fn commit(va: u64, len: u64) -> bool {
    trace("sec commit", va, len, 0);
    // A filler slot committed changes under a reader (placeholders hold no
    // bytes a read could be writing).
    let _changing = changing(va, len);
    with(|s| {
        for at in slots_in(va, len) {
            if reservation_of(s, at).is_none() {
                return false;
            }
            let filler = matches!(s.slots.get(&at), Some(Slot::Filler));
            if s.slots.contains_key(&at) && !filler {
                continue;
            }
            if filler {
                // The title commits it: real zeroed memory, and the GPU
                // import over the filler is renewed.
                leave(s, at);
                s.changed.push(at);
            } else {
                os::split_placeholder(at);
            }
            if !os::replace_private(at) {
                log_failure("commit a private page", at);
                return false;
            }
            s.slots.insert(at, Slot::Private);
            keep_execute(at);
            crate::pin_demand::slot_filled(at);
            CHANGES.fetch_add(1, std::sync::atomic::Ordering::Release);
            // A placeholder was never imported; one decommitted may have been.
            if s.decommitted.remove(&at) {
                s.changed.push(at);
            }
        }
        true
    })
}

/// Whether `s` holds at least one real mapped slot (`View` or `Private`, not
/// empty or `Filler`) anywhere in `[va, va + len)`.
fn state_has_real_slot(s: &State, va: u64, len: u64) -> bool {
    slots_in(va, len).any(|at| matches!(s.slots.get(&at), Some(Slot::View(_) | Slot::Private)))
}

/// Whether `[va, va + len)` holds at least one real mapped slot (`View` or
/// `Private`, ignoring empty placeholders and shared `Filler` pages).
/// Returns `true` when `phys_section` is disabled or does not manage `va`.
pub fn has_real_slot(va: u64, len: u64) -> bool {
    if !enabled() || !managed(va) {
        return true;
    }
    with(|s| state_has_real_slot(s, va, len))
}

/// Whether the title has memory at all of `[va, va + len)`: no slot of it is
/// empty or shows the filler page. True where `phys_section` manages nothing.
pub fn all_real(va: u64, len: u64) -> bool {
    if !enabled() || len == 0 || !managed(va) {
        return true;
    }
    with(|s| {
        slots_in(va, len).all(|at| matches!(s.slots.get(&at), Some(Slot::View(_) | Slot::Private)))
    })
}

/// Gives every slot of `[va, va + len)` that holds nothing a view of the
/// shared filler page, so a GPU import can cover the range (it needs every
/// page backed) without a private page per slot. The title mapped nothing
/// there: on the console those addresses hold no memory either. Views and
/// private pages stay. False if the range is not all in reservations.
pub fn fill(va: u64, len: u64) -> bool {
    trace("sec fill", va, len, 0);
    let ready = with(|s| {
        if s.filler.is_none() {
            let Some(section) = new_filler() else {
                return false;
            };
            s.filler = Some((section, 0));
        }
        true
    });
    // No filler page: private pages, as before.
    if ready {
        fill_with_filler(va, len)
    } else {
        commit(va, len)
    }
}

fn fill_with_filler(va: u64, len: u64) -> bool {
    with(|s| {
        if s.filler.is_none() {
            return false;
        }
        for at in slots_in(va, len) {
            if reservation_of(s, at).is_none() {
                return false;
            }
            if s.slots.contains_key(&at) {
                continue;
            }
            if s.filler.as_ref().is_some_and(|(_, n)| *n >= FILLER_SHARE)
                && let Some(next) = new_filler()
                && let Some((old, _)) = s.filler.replace((next, 0))
            {
                s.old_fillers.push(old);
            }
            let Some((filler, uses)) = s.filler.as_mut() else {
                return false;
            };
            *uses += 1;
            let handle = filler.handle;
            os::split_placeholder(at);
            if os::map_view(handle, 0, at) {
                s.slots.insert(at, Slot::Filler);
                tally_bytes(&FILLED);
            } else if os::replace_private(at) {
                s.slots.insert(at, Slot::Private);
            } else {
                log_failure("map the filler page", at);
                return false;
            }
            CHANGES.fetch_add(1, std::sync::atomic::Ordering::Release);
            if s.decommitted.remove(&at) {
                s.changed.push(at);
            }
        }
        true
    })
}

static FILLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts filler slots made; a line at each power of two.
fn tally_bytes(c: &std::sync::atomic::AtomicU64) {
    let n = c.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 1024 {
        crate::crash::log_line(&format!(
            "sections: {} MiB of unmapped slots shown as the filler page for GPU imports (no commit)",
            (n * PAGE) >> 20
        ));
    }
}

/// Decommits `[va, va + len)`: every slot becomes a placeholder again.
pub fn decommit(va: u64, len: u64) {
    trace("sec decommit", va, len, 0);
    let _changing = changing(va, len);
    with(|s| {
        for at in slots_in(va, len) {
            if reservation_of(s, at).is_some() && s.slots.contains_key(&at) {
                leave(s, at);
                s.decommitted.insert(at);
                s.emptied.push(at);
            }
        }
    });
}

/// Releases the reservation at `base`. False if it is not one.
pub fn release(base: u64) -> bool {
    trace("sec release", base, 0, 0);
    let len = with(|s| s.reservations.get(&base).copied()).unwrap_or(0);
    let _changing = changing(base, len);
    with(|s| {
        let Some(len) = s.reservations.remove(&base) else {
            return false;
        };
        for at in slots_in(base, len) {
            if s.slots.contains_key(&at) {
                leave(s, at);
            }
        }
        os::release_placeholders(base, len);
        true
    })
}

/// Sets the protection of every committed slot in `[va, va + len)`. False
/// if a slot refused it.
pub fn protect(va: u64, len: u64, protect: u32) -> bool {
    with(|s| {
        let mut ok = true;
        for at in slots_in(va, len) {
            if s.slots.contains_key(&at) {
                // The title's protection replaces the watch's.
                crate::tex_watch::slot_changing(at);
                ok &= os::protect(at, PAGE, protect);
            }
        }
        ok
    })
}

/// Makes the committed memory at `[va, va + len)` of reservations writable
/// where it is not: it goes to a new owner.
pub fn make_writable(va: u64, len: u64) {
    const PAGE_READWRITE: u32 = 4;
    if crate::tex_watch::os::all_writable(va, len) {
        return;
    }
    protect(va, len, PAGE_READWRITE);
    if crate::tex_watch::os::all_writable(va, len) {
        return;
    }
    // Not slots of ours (sections off).
    for at in slots_in(va, len) {
        crate::tex_watch::os::protect(at, PAGE_READWRITE);
    }
}

/// Slot changes made so far: a caller that looked at slots and then acts
/// on them can tell whether any changed in between.
pub fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::Acquire)
}

/// For each 64 KiB block of `[va, va + len)`: its address, the identity of
/// the memory it shows, and every address that memory is at (its views and
/// its section's home; a private page is at its own address only). `None`
/// when a block is not a slot of a reservation.
pub fn memory_of(va: u64, len: u64) -> Option<Vec<(u64, (usize, u64), Vec<u64>)>> {
    if !enabled() {
        return None;
    }
    with(|s| {
        slots_in(va, len)
            .map(|at| match s.slots.get(&at)? {
                Slot::View(b) => {
                    let mut at_all = s.views.get(&b.key()).cloned().unwrap_or_default();
                    at_all.push(b.home());
                    Some((at, b.key(), at_all))
                }
                Slot::Private | Slot::Filler => Some((at, (0, at), vec![at])),
            })
            .collect()
    })
}

/// The slots changed since the last call (for GPU imports to renew).
pub fn take_changed() -> Vec<u64> {
    with(|s| std::mem::take(&mut s.changed))
}

/// `[va, va + len)` is about to get its first import: that finds the slots
/// as they are now, so changes up to here need none renewed (which would
/// undo title writes racing it, `pager::Strata::ready`).
pub fn import_comes(va: u64, len: u64) {
    let within = move |at: &u64| *at >= va && *at - va < len;
    with(|s| {
        s.changed.retain(|at| !within(at));
        s.emptied.retain(|at| !within(at));
    });
}

/// The slots decommitted since the last call (an import may hold nothing
/// else any more).
pub fn take_emptied() -> Vec<u64> {
    with(|s| std::mem::take(&mut s.emptied))
}

/// The reservations holding the most real memory, for the log: base, and
/// MiB of views, private pages and filler.
pub fn by_reservation() -> String {
    with(|s| {
        let mut rows: Vec<(u64, [u64; 3])> = s.reservations.keys().map(|&b| (b, [0; 3])).collect();
        rows.sort_unstable();
        for (at, slot) in &s.slots {
            let i = rows.partition_point(|r| r.0 <= *at);
            if let Some(r) = i.checked_sub(1).and_then(|i| rows.get_mut(i)) {
                r.1[match slot {
                    Slot::View(_) => 0,
                    Slot::Private => 1,
                    Slot::Filler => 2,
                }] += PAGE;
            }
        }
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.iter().sum::<u64>()));
        rows.iter()
            .take(6)
            .filter(|r| r.1 != [0; 3])
            .map(|(b, n)| format!("{b:#x} {}/{}/{}", n[0] >> 20, n[1] >> 20, n[2] >> 20))
            .collect::<Vec<_>>()
            .join(", ")
    })
}

/// An access fault at `va`: waits for any slot change in progress, then
/// says whether the slot is memory now (run the access again).
pub fn settle_fault(va: u64) -> bool {
    if !enabled() || HOLDING.with(|h| h.get()) {
        return false;
    }
    // Waits for a change in progress on another thread (the holder never
    // touches title memory).
    let shown = {
        let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref()
            .is_some_and(|s| s.slots.contains_key(&(va & !(PAGE - 1))))
    };
    if !shown {
        return false;
    }
    // Run the access again, once per change: the same fault again with no
    // change since is a real one.
    let now = (va, CHANGES.load(std::sync::atomic::Ordering::Acquire));
    LAST_FAULT.with(|l| {
        if l.get() == now {
            false
        } else {
            l.set(now);
            tally("a fault on a changing slot was run again", &SETTLED);
            true
        }
    })
}

/// A write fault at `va` in a slot the title may write, on a page left
/// read-only by nobody: opened, and the write runs again. No code of ours
/// leaves one any more; a page that is would end the title for nothing.
pub fn stray_read_only(va: u64) -> bool {
    if !enabled() || HOLDING.with(|h| h.get()) || !managed(va) {
        return false;
    }
    const WRITABLE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
    if crate::xmem_reserve::protection_at(va) & WRITABLE == 0 || !crate::tex_watch::stray_fault(va)
    {
        return false;
    }
    tally("a page left read-only by nobody was opened", &STRAYS);
    true
}

static STRAYS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// An access fault at `va` on a reserved page of a mapped view: commits it and
/// says to run the access again. Every page is committed when shown or written
/// through its home, so this is a fallback for an access that reaches a page by
/// another way. Takes no lock: a slot change in progress holds the state's.
pub fn commit_fault(va: u64) -> bool {
    if !enabled() || !stats::any() {
        return false;
    }
    if !os::reserved_view_page(va) {
        return false;
    }
    if !os::commit(va & !0xfff, 0x1000) {
        return false;
    }
    tally(
        "a reserved section page was touched and committed",
        &TOUCHED,
    );
    true
}

static TOUCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes of physical pages allocated, and how many of them are committed.
pub mod stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static ALLOCATED: AtomicU64 = AtomicU64::new(0);
    static COMMITTED: AtomicU64 = AtomicU64::new(0);
    static SAID: AtomicU64 = AtomicU64::new(0);

    pub(super) fn any() -> bool {
        ALLOCATED.load(Relaxed) != 0
    }
    pub(super) fn allocated(bytes: u64) {
        ALLOCATED.fetch_add(bytes, Relaxed);
        say();
    }
    pub(super) fn committed(bytes: u64) {
        COMMITTED.fetch_add(bytes, Relaxed);
        say();
    }
    /// A section went, `committed` bytes of it.
    pub(super) fn gone(committed: u64) {
        COMMITTED.fetch_sub(committed.min(COMMITTED.load(Relaxed)), Relaxed);
    }
    /// (views, private pages) among the reservations' slots, in bytes;
    /// None when the state is busy.
    pub fn slots() -> Option<(u64, u64, u64)> {
        let g = super::STATE.try_lock().ok()?;
        let s = g.as_ref()?;
        let (mut views, mut private, mut filler) = (0u64, 0u64, 0u64);
        for v in s.slots.values() {
            match v {
                super::Slot::View(_) => views += 1,
                super::Slot::Private => private += 1,
                super::Slot::Filler => filler += 1,
            }
        }
        Some((
            views * super::PAGE,
            private * super::PAGE,
            filler * super::PAGE,
        ))
    }
    /// (allocated, committed) bytes. Allocated counts only up: sections
    /// do not record their size.
    pub fn now() -> (u64, u64) {
        (ALLOCATED.load(Relaxed), COMMITTED.load(Relaxed))
    }
    /// A line each time either total crosses another 512 MiB.
    fn say() {
        const STEP: u64 = 512 << 20;
        let (a, c) = now();
        let mark = a / STEP + c / STEP;
        if SAID.fetch_max(mark, Relaxed) < mark {
            crate::crash::log_line(&format!(
                "physical pages: {} MiB allocated, {} MiB committed",
                a >> 20,
                c >> 20
            ));
        }
    }
}

fn log_commit_failure(at: u64) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SAID: AtomicU32 = AtomicU32::new(0);
    let error = std::io::Error::last_os_error();
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        crate::crash::log_line(&format!(
            "physical pages: committing the page at {at:#x} failed: {error} (system commit limit reached? \
             close other programs or enlarge the page file)"
        ));
    }
}

/// `STRATA_TRACE_SECTIONS=1`: every slot change, logged.
fn trace(what: &'static str, at: u64, len: u64, pfn: u64) {
    strata_gpu::watch::note(what, at, len);
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| crate::envx::var("STRATA_TRACE_SECTIONS").is_ok_and(|v| v == "1")) {
        crate::crash::log_line(&format!("sections: {what} {at:#x}+{len:#x} pfn {pfn:#x}"));
    }
}

static OVER_PRIVATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OVER_VIEW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SETTLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn tally(what: &str, c: &std::sync::atomic::AtomicU64) {
    let n = c.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::crash::log_line(&format!("sections: {what} ({n} times)"));
    }
}

fn log_failure(what: &str, at: u64) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
        crate::crash::log_line(&format!(
            "physical pages: could not {what} at {at:#x}: {}",
            std::io::Error::last_os_error()
        ));
    }
}

#[cfg(windows)]
mod os {
    use super::PAGE;
    use std::ffi::c_void;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
    const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
    const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const FILE_MAP_ALL_ACCESS: u32 = 0xf001f;
    const SEC_RESERVE: u32 = 0x400_0000;
    const MEM_MAPPED: u32 = 0x4_0000;

    #[link(name = "kernelbase", kind = "raw-dylib")]
    unsafe extern "system" {
        fn VirtualAlloc2(
            p: *mut c_void,
            a: *mut c_void,
            n: usize,
            t: u32,
            pr: u32,
            x: *mut c_void,
            c: u32,
        ) -> *mut c_void;
        fn MapViewOfFile3(
            h: *mut c_void,
            p: *mut c_void,
            a: *mut c_void,
            off: u64,
            n: usize,
            t: u32,
            pr: u32,
            x: *mut c_void,
            c: u32,
        ) -> *mut c_void;
        fn UnmapViewOfFile2(p: *mut c_void, a: *mut c_void, flags: u32) -> i32;
    }
    unsafe extern "system" {
        fn CreateFileMappingW(
            f: *mut c_void,
            s: *mut c_void,
            p: u32,
            hi: u32,
            lo: u32,
            n: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(h: *mut c_void, access: u32, hi: u32, lo: u32, n: usize) -> *mut c_void;
        fn UnmapViewOfFile(a: *const c_void) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn VirtualFree(a: *mut c_void, n: usize, t: u32) -> i32;
        fn VirtualAlloc(a: *mut c_void, n: usize, t: u32, p: u32) -> *mut c_void;
        fn VirtualQuery(a: *const c_void, info: *mut crate::tex_watch::os::Mbi, n: usize) -> usize;
        fn VirtualProtect(a: *mut c_void, n: usize, p: u32, old: *mut u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }

    /// A committed section of `bytes` and its home view.
    pub fn new_section(bytes: u64) -> Option<(usize, u64)> {
        // SAFETY: plain section creation and a view of it.
        unsafe {
            // Executable, so a view can be made so (`keep_execute`).
            let h = CreateFileMappingW(
                -1isize as *mut c_void,
                std::ptr::null_mut(),
                PAGE_EXECUTE_READWRITE | SEC_RESERVE,
                (bytes >> 32) as u32,
                bytes as u32,
                std::ptr::null(),
            );
            if h.is_null() {
                return None;
            }
            let home = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, bytes as usize);
            if home.is_null() {
                CloseHandle(h);
                return None;
            }
            Some((h as usize, home as u64))
        }
    }

    /// Commits `[at, at + len)` of a view of a reserved section.
    pub fn commit(at: u64, len: u64) -> bool {
        crate::commit_retry::commit("section pages", || {
            // SAFETY: a view of one of our reserved sections.
            unsafe {
                !VirtualAlloc(at as *mut c_void, len as usize, MEM_COMMIT, PAGE_READWRITE).is_null()
            }
        })
    }

    /// Whether the page at `va` is a reserved page of a mapped view.
    pub fn reserved_view_page(va: u64) -> bool {
        // SAFETY: plain data; a query of our own address space.
        let mut info: crate::tex_watch::os::Mbi = unsafe { std::mem::zeroed() };
        let got =
            unsafe { VirtualQuery(va as *const c_void, &mut info, std::mem::size_of_val(&info)) };
        got != 0 && info.kind == MEM_MAPPED && info.state == MEM_RESERVE
    }

    pub fn close_section(handle: usize, home: u64) {
        // SAFETY: the section's own handle and home view; views elsewhere
        // keep the section alive.
        unsafe {
            UnmapViewOfFile(home as *const c_void);
            CloseHandle(handle as *mut c_void);
        }
    }

    pub fn reserve_placeholder(addr: u64, size: u64) -> u64 {
        // SAFETY: address space only.
        unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                addr as *mut c_void,
                size as usize,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as u64
        }
    }

    pub fn split_placeholder(at: u64) -> bool {
        // SAFETY: inside a placeholder reservation of ours.
        unsafe {
            VirtualFree(
                at as *mut c_void,
                PAGE as usize,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            ) != 0
        }
    }

    pub fn map_view(handle: usize, offset: u64, at: u64) -> bool {
        // SAFETY: `at` is a placeholder of exactly one page.
        unsafe {
            MapViewOfFile3(
                handle as *mut c_void,
                GetCurrentProcess(),
                at as *mut c_void,
                offset,
                PAGE as usize,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            ) as u64
                == at
        }
    }

    pub fn unmap_view_keep_placeholder(at: u64) -> bool {
        // SAFETY: a view of ours of exactly one page.
        unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                at as *mut c_void,
                MEM_PRESERVE_PLACEHOLDER,
            ) != 0
        }
    }

    pub fn replace_private(at: u64) -> bool {
        crate::commit_retry::commit("a private page", || {
            // SAFETY: `at` is a placeholder of exactly one page.
            unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    at as *mut c_void,
                    PAGE as usize,
                    MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                ) as u64
                    == at
            }
        })
    }

    pub fn free_keep_placeholder(at: u64) -> bool {
        // SAFETY: a private page of ours that replaced a placeholder.
        unsafe {
            VirtualFree(
                at as *mut c_void,
                PAGE as usize,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            ) != 0
        }
    }

    pub fn release_placeholders(base: u64, len: u64) {
        // SAFETY: the reservation's slots are all placeholders now.
        unsafe {
            VirtualFree(
                base as *mut c_void,
                len as usize,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            );
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    pub fn protect(at: u64, len: u64, protect: u32) -> bool {
        let mut old = 0u32;
        // SAFETY: a committed slot of ours.
        unsafe { VirtualProtect(at as *mut c_void, len as usize, protect, &mut old) != 0 }
    }
}

#[cfg(target_os = "linux")]
mod os {
    use std::ffi::c_void;
    use std::sync::Mutex;

    const VIEW_GRANULARITY: u64 = 0x1_0000;

    const PROT_NONE: i32 = 0;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_SHARED: i32 = 0x01;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_FIXED: i32 = 0x10;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_NORESERVE: i32 = 0x4000;
    const MAP_FAILED: isize = -1;
    const SYS_MEMFD_CREATE: i64 = 319;
    const MFD_CLOEXEC: u32 = 1;

    unsafe extern "C" {
        fn syscall(num: i64, ...) -> i64;
        fn ftruncate(fd: i32, length: i64) -> i32;
        fn close(fd: i32) -> i32;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    }

    static SECTION_SIZES: std::sync::OnceLock<Mutex<std::collections::HashMap<usize, usize>>> =
        std::sync::OnceLock::new();

    fn sizes() -> &'static Mutex<std::collections::HashMap<usize, usize>> {
        SECTION_SIZES.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
    }

    fn win_prot_to_unix(protect: u32) -> i32 {
        match protect & 0xff {
            0x01 => PROT_NONE,
            0x02 => PROT_READ,
            0x04 | 0x08 => PROT_READ | PROT_WRITE,
            0x10 => PROT_EXEC,
            0x20 => PROT_READ | PROT_EXEC,
            0x40 | 0x80 => PROT_READ | PROT_WRITE | PROT_EXEC,
            _ => PROT_READ | PROT_WRITE,
        }
    }

    pub fn new_section(bytes: u64) -> Option<(usize, u64)> {
        let len = usize::try_from(bytes).ok()?;
        let name = c"strata-phys";
        let fd = unsafe { syscall(SYS_MEMFD_CREATE, name.as_ptr(), MFD_CLOEXEC) } as i32;
        if fd < 0 {
            return None;
        }
        if unsafe { ftruncate(fd, bytes as i64) } != 0 {
            unsafe { close(fd) };
            return None;
        }
        let home = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };
        if home as isize == MAP_FAILED {
            unsafe { close(fd) };
            return None;
        }
        unsafe {
            let _ = strata_gpu::far_pages::promote_hugepages(home.cast(), len);
        }
        let handle = fd as usize;
        sizes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle, len);
        Some((handle, home as u64))
    }

    pub fn close_section(handle: usize, home: u64) {
        let len = sizes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle)
            .unwrap_or(0);
        if home != 0 && len != 0 {
            unsafe { munmap(home as *mut c_void, len) };
        }
        if handle != 0 {
            unsafe { close(handle as i32) };
        }
    }

    pub fn commit(_at: u64, _len: u64) -> bool {
        true
    }

    pub fn reserved_view_page(_va: u64) -> bool {
        false
    }

    pub fn reserve_placeholder(addr: u64, size: u64) -> u64 {
        let Ok(len) = usize::try_from(size) else {
            return 0;
        };
        let p = unsafe {
            mmap(
                addr as *mut c_void,
                len,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p as isize == MAP_FAILED {
            0
        } else {
            p as u64
        }
    }

    pub fn split_placeholder(_at: u64) -> bool {
        true
    }

    pub fn map_view(handle: usize, offset: u64, at: u64) -> bool {
        let p = unsafe {
            mmap(
                at as *mut c_void,
                VIEW_GRANULARITY as usize,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_FIXED,
                handle as i32,
                offset as i64,
            )
        };
        p as isize != MAP_FAILED && p as u64 == at
    }

    pub fn unmap_view_keep_placeholder(at: u64) -> bool {
        let p = unsafe {
            mmap(
                at as *mut c_void,
                VIEW_GRANULARITY as usize,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE,
                -1,
                0,
            )
        };
        p as isize != MAP_FAILED && p as u64 == at
    }

    pub fn replace_private(at: u64) -> bool {
        let p = unsafe {
            mmap(
                at as *mut c_void,
                VIEW_GRANULARITY as usize,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                -1,
                0,
            )
        };
        p as isize != MAP_FAILED && p as u64 == at
    }

    pub fn free_keep_placeholder(at: u64) -> bool {
        unmap_view_keep_placeholder(at)
    }

    pub fn release_placeholders(base: u64, len: u64) {
        if let Ok(n) = usize::try_from(len) {
            unsafe { munmap(base as *mut c_void, n) };
        }
    }

    pub fn protect(at: u64, len: u64, protect: u32) -> bool {
        let Ok(n) = usize::try_from(len) else {
            return false;
        };
        unsafe { mprotect(at as *mut c_void, n, win_prot_to_unix(protect)) == 0 }
    }
}

#[cfg(all(not(windows), not(target_os = "linux")))]
mod os {
    pub fn new_section(_bytes: u64) -> Option<(usize, u64)> {
        None
    }
    pub fn close_section(_handle: usize, _home: u64) {}
    pub fn commit(_at: u64, _len: u64) -> bool {
        true
    }
    pub fn reserved_view_page(_va: u64) -> bool {
        false
    }
    pub fn reserve_placeholder(_addr: u64, _size: u64) -> u64 {
        0
    }
    pub fn split_placeholder(_at: u64) -> bool {
        false
    }
    pub fn map_view(_handle: usize, _offset: u64, _at: u64) -> bool {
        false
    }
    pub fn unmap_view_keep_placeholder(_at: u64) -> bool {
        false
    }
    pub fn replace_private(_at: u64) -> bool {
        false
    }
    pub fn free_keep_placeholder(_at: u64) -> bool {
        false
    }
    pub fn release_placeholders(_base: u64, _len: u64) {}
    pub fn protect(_at: u64, _len: u64, _protect: u32) -> bool {
        false
    }
}

#[cfg(all(test, target_os = "linux"))]
mod linux_tests {
    use super::*;

    #[test]
    fn memfd_double_mapped_views_share_backing_memory() {
        const G: u64 = 0x1_0000;
        let (handle, home) = os::new_section(2 * G).expect("memfd section");
        let base = os::reserve_placeholder(0, 2 * G);
        assert_ne!(base, 0);
        let va_a = base;
        let va_b = base + G;
        assert!(os::map_view(handle, 0, va_a));
        assert!(os::map_view(handle, 0, va_b));
        unsafe {
            *(va_a as *mut u32) = 0xCAFE_BABE;
            assert_eq!(*(va_b as *const u32), 0xCAFE_BABE);
            assert_eq!(*(home as *const u32), 0xCAFE_BABE);
        }
        assert!(os::unmap_view_keep_placeholder(va_a));
        assert!(os::unmap_view_keep_placeholder(va_b));
        os::release_placeholders(base, 2 * G);
        os::close_section(handle, home);
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    fn byte(at: u64) -> u8 {
        // SAFETY: a committed slot in the test.
        unsafe { *(at as *const u8) }
    }
    fn set(at: u64, v: u8) {
        // SAFETY: a committed slot in the test.
        unsafe { *(at as *mut u8) = v }
    }

    #[test]
    fn a_page_shown_twice_is_one_page_and_keeps_its_bytes_when_unshown() {
        let (a, b) = (0x7e57_0001u64, 0x7e57_0002u64);
        assert!(alloc(&[a, b]));
        let base = reserve(0, 8 * PAGE);
        assert_ne!(base, 0);
        let (s0, s1, s2) = (base, base + PAGE, base + 5 * PAGE);
        assert!(show(s0, a));
        assert!(show(s2, a));
        set(s0 + 3, 7);
        assert_eq!(
            byte(s2 + 3),
            7,
            "a write through one view is seen through the other"
        );
        assert_eq!(home(a).map(|h| byte(h + 3)), Some(7));
        // Its home is the page too.
        set(home(a).unwrap() + 4, 9);
        assert_eq!(byte(s2 + 4), 9);

        // Another page over one of the views; the page keeps its bytes.
        assert!(show(s2, b));
        assert_eq!(byte(s2 + 3), 0);
        assert!(show(s1, a));
        assert_eq!(byte(s1 + 3), 7);

        // Unmapped: a zero private page; committed memory: private pages
        // beside the views.
        assert!(private(s0));
        assert_eq!(byte(s0 + 3), 0);
        set(s0, 1);
        assert!(commit(base, 8 * PAGE));
        assert_eq!(byte(s0), 1, "commit keeps what a private page holds");
        assert_eq!(byte(s1 + 3), 7, "commit keeps views");
        set(base + 7 * PAGE + 10, 5);
        assert!(protect(base, 8 * PAGE, 0x02));
        assert!(protect(base, 8 * PAGE, 0x04));
        assert!(take_changed().contains(&s2));
        decommit(base + 6 * PAGE, 2 * PAGE);
        assert!(commit(base + 6 * PAGE, 2 * PAGE));
        assert_eq!(byte(base + 7 * PAGE + 10), 0);
        assert!(release(base));
        free(a);
        free(b);
    }

    #[test]
    fn a_first_import_leaves_nothing_to_renew() {
        let base = reserve(0, 4 * PAGE);
        assert!(commit(base, 4 * PAGE));
        decommit(base, 4 * PAGE);
        assert!(commit(base, 4 * PAGE));
        import_comes(base, 2 * PAGE);
        // Looked at, not taken: other tests take theirs.
        let renewed = |at: u64| with(|s| s.changed.contains(&at) || s.emptied.contains(&at));
        assert!(!renewed(base) && !renewed(base + PAGE));
        assert!(release(base));
    }

    #[test]
    fn a_page_the_title_unmaps_holds_no_memory() {
        let a = 0x7e57_0011u64;
        assert!(alloc(&[a]));
        let base = reserve(0, 4 * PAGE);
        assert_ne!(base, 0);
        assert!(show(base, a));
        set(base + 3, 7);
        assert!(with(|s| state_has_real_slot(s, base, 4 * PAGE)));
        // The view and a page never mapped: filler, not a private page each.
        assert!(unshow(base));
        assert!(unshow(base + PAGE));
        assert!(!with(|s| state_has_real_slot(s, base, 4 * PAGE)));
        assert_eq!(byte(base + 3), 0);
        // Committed memory the title put there stays its own.
        assert!(commit(base + 2 * PAGE, PAGE));
        set(base + 2 * PAGE, 5);
        assert!(unshow(base + 2 * PAGE));
        assert_eq!(byte(base + 2 * PAGE), 5);
        // Mapped again, the page kept its bytes.
        assert!(show(base, a));
        assert_eq!(byte(base + 3), 7);
        decommit(base + 2 * PAGE, PAGE);
        assert!(release(base));
        free(a);
    }

    #[test]
    fn a_renewed_import_keeps_its_device_address() {
        let Ok(runner) = strata_gpu::runner::ComputeRunner::new() else {
            return;
        };
        const LEN: u64 = 16 * PAGE;
        let base = reserve(0, 4 * LEN);
        assert!(commit(base, 4 * LEN));
        let mut uma = strata_gpu::uma::UmaManager::new();
        for k in 0..4 {
            let at = (base + k * LEN) as *mut u8;
            // SAFETY: committed above, until released below.
            assert!(unsafe { uma.xmem_import_committed_identity(&runner, at, LEN) }.is_ok());
        }
        let target = runner.alloc_vram_bda_buffer(4096, &[]).unwrap();
        // One chunk freed below the others: the driver would offer its place.
        assert!(uma.free_allocation(&runner, base));
        for k in [3, 1, 2] {
            // GPU work in flight on this thread's batch, sent without waiting.
            let batch = runner.open_batch();
            runner
                .deferrable(|| runner.fill_buffer(target.buffer, 0, 4096, 0))
                .unwrap();
            runner.flush_batch_async().unwrap();
            let at = base + k * LEN;
            let was = uma.bda_of(at);
            assert!(was.is_some());
            // SAFETY: as above.
            assert!(unsafe { uma.reimport_identity(&runner, at) });
            assert_eq!(uma.bda_of(at), was, "chunk {k}");
            drop(batch);
        }
        runner.free_bda_buffer(target);
        uma.destroy_all(&runner);
        assert!(release(base));
    }

    #[test]
    fn the_gpu_import_of_views_is_renewed_after_a_slot_changes() {
        let Ok(runner) = strata_gpu::runner::ComputeRunner::new() else {
            return;
        };
        let (a, b) = (0x7e57_1001u64, 0x7e57_1002u64);
        assert!(alloc(&[a, b]));
        let base = reserve(0, 4 * PAGE);
        assert!(commit(base, 4 * PAGE));
        assert!(show(base, a));
        let mut uma = strata_gpu::uma::UmaManager::new();
        // SAFETY: committed above, until released below.
        assert!(
            unsafe { uma.xmem_import_committed_identity(&runner, base as *mut u8, 4 * PAGE) }
                .is_ok()
        );
        assert!(show(base, b));
        set(base + 1, 4);
        // SAFETY: as above.
        assert!(unsafe { uma.reimport_identity(&runner, base) });
        assert!(uma.identity_import_at(base + PAGE).is_some());
        uma.destroy_all(&runner);
        assert!(release(base));
        free(a);
        free(b);
    }
}

// --- Reads in place and slot changes keep apart ---------------------------
//
// Ported. A slot changes through a placeholder ([`leave`]): for that moment its
// bytes are not mapped. A title thread that touches them faults and
// [`settle_fault`] runs it again, but the kernel's own write (a `ReadFile` into
// title memory) takes no fault: the read fails or lands in part, and the title
// parses what it got (archives it then could not mount, objects with their first
// bytes gone; runs 222-232). So a read in place holds the slots it writes
// ([`reading`]) and a change of a slot waits for the reads over it to end
// ([`changing`]); a read that begins while a change is asked for waits for the
// change.

/// `(id, start, end, reader thread)` of reads in place, and `(id, start,
/// end)` of changes asked for or under way.
#[derive(Default)]
struct Spans {
    next: u64,
    reads: Vec<(u64, u64, u64, std::thread::ThreadId)>,
    changes: Vec<(u64, u64, u64)>,
}

static SPANS: Mutex<Spans> = Mutex::new(Spans {
    next: 0,
    reads: Vec::new(),
    changes: Vec::new(),
});
static SPANS_CHANGED: std::sync::Condvar = std::sync::Condvar::new();
/// Waits of a change for reads, and of a read for changes (for the log).
static SPAN_WAITS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

fn meet(a: u64, a_end: u64, b: u64, b_end: u64) -> bool {
    a < b_end && b < a_end
}

fn spans() -> std::sync::MutexGuard<'static, Spans> {
    SPANS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits on [`SPANS_CHANGED`], saying once when a wait has lasted long.
fn spans_wait(
    s: std::sync::MutexGuard<'static, Spans>,
    since: std::time::Instant,
    what: &str,
    at: u64,
) -> std::sync::MutexGuard<'static, Spans> {
    let s = SPANS_CHANGED
        .wait_timeout(s, std::time::Duration::from_millis(250))
        .unwrap_or_else(|e| e.into_inner())
        .0;
    if since.elapsed() >= std::time::Duration::from_secs(2) {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::crash::log_line(&format!(
                "sections: {what} at {at:#x} has waited over 2 s (the first)"
            ));
        }
    }
    s
}

/// What a read in place holds ([`reading`]).
pub struct Reading(u64);

static ACTIVE_READS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Drop for Reading {
    fn drop(&mut self) {
        ACTIVE_READS.fetch_sub(1, std::sync::atomic::Ordering::Release);
        spans().reads.retain(|r| r.0 != self.0);
        SPANS_CHANGED.notify_all();
    }
}

/// For writing (or reading) title memory `[at, at + len)` in place from
/// outside the title's own code, a kernel read into it above all: until
/// what it returns is dropped no slot of those bytes changes, so memory
/// found mapped stays mapped. `None` (nothing held) without sections. Not to
/// be held across a change of the same bytes made on this thread.
pub fn reading(at: u64, len: u64) -> Option<Reading> {
    if !enabled() || len == 0 {
        return None;
    }
    let end = at.saturating_add(len);
    let mut s = spans();
    let since = std::time::Instant::now();
    if s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        SPAN_WAITS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        while s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
            s = spans_wait(s, since, "a read in place waiting for a slot change", at);
        }
    }
    s.next += 1;
    let id = s.next;
    s.reads.push((id, at, end, std::thread::current().id()));
    ACTIVE_READS.fetch_add(1, std::sync::atomic::Ordering::Release);
    Some(Reading(id))
}

/// Whether a read in place ([`reading`]) is under way over `[at, at + len)`.
pub fn read_under_way(at: u64, len: u64) -> bool {
    if ACTIVE_READS.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let end = at.saturating_add(len);
    spans().reads.iter().any(|r| meet(r.1, r.2, at, end))
}

/// What a change of slots holds ([`changing`]).
struct Changing(u64);

impl Drop for Changing {
    fn drop(&mut self) {
        spans().changes.retain(|c| c.0 != self.0);
        SPANS_CHANGED.notify_all();
    }
}

/// Before slots of `[at, at + len)` change: no read in place over them by
/// another thread is under way when this returns, and none begins until
/// what it returns is dropped. Taken before [`STATE`], which no reader
/// waits for.
fn changing(at: u64, len: u64) -> Changing {
    let end = at.saturating_add(len);
    let me = std::thread::current().id();
    let mut s = spans();
    s.next += 1;
    let id = s.next;
    s.changes.push((id, at, end));
    let since = std::time::Instant::now();
    if s.reads.iter().any(|r| r.3 != me && meet(r.1, r.2, at, end)) {
        SPAN_WAITS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        while s.reads.iter().any(|r| r.3 != me && meet(r.1, r.2, at, end)) {
            s = spans_wait(s, since, "a slot change waiting for a read in place", at);
        }
    }
    Changing(id)
}

/// `(changes that waited for a read, reads that waited for a change)`.
pub fn span_waits() -> (u64, u64) {
    (
        SPAN_WAITS[0].load(std::sync::atomic::Ordering::Relaxed),
        SPAN_WAITS[1].load(std::sync::atomic::Ordering::Relaxed),
    )
}

#[cfg(test)]
mod span_tests {
    use super::*;

    #[test]
    fn spans_meet_only_where_ranges_overlap() {
        assert!(meet(0, 10, 9, 20));
        assert!(!meet(0, 10, 10, 20));
        assert!(!meet(10, 20, 0, 10));
    }

    #[test]
    fn a_change_waits_for_a_read_on_another_thread_and_not_its_own() {
        // A read of [0x7000_0000, +0x100) held by this thread.
        let base = 0x7000_0000u64;
        let read = {
            let mut s = spans();
            s.next += 1;
            let id = s.next;
            s.reads
                .push((id, base, base + 0x100, std::thread::current().id()));
            ACTIVE_READS.fetch_add(1, std::sync::atomic::Ordering::Release);
            Reading(id)
        };
        // This thread's own change over it does not wait for it.
        drop(changing(base, 0x100));
        // Another thread's change waits until the read ends.
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let d = done.clone();
        let t = std::thread::spawn(move || {
            let _c = changing(base, 0x100);
            d.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!done.load(std::sync::atomic::Ordering::SeqCst));
        assert!(read_under_way(base + 0x80, 1));
        drop(read);
        t.join().unwrap();
        assert!(done.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!read_under_way(base, 0x100));
    }

    #[test]
    fn state_has_real_slot_ignores_empty_and_filler_slots() {
        let mut s = State::default();
        let base = 0x9_bb20_0000u64;
        let chunk = 16 << 20;
        assert!(!state_has_real_slot(&s, base, chunk));
        s.slots.insert(base, Slot::Filler);
        s.slots.insert(base + PAGE, Slot::Filler);
        assert!(!state_has_real_slot(&s, base, chunk));
        s.slots.insert(base + chunk, Slot::Private);
        assert!(!state_has_real_slot(&s, base, chunk));
        s.slots.insert(base + 2 * PAGE, Slot::Private);
        assert!(state_has_real_slot(&s, base, chunk));
    }
}
