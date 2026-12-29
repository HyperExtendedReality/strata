//! The layer's allocator of streamed memory, in place of the title's pager.
//!
//! Ported.
//!
//! **Why.** The title's pager hands streamed resources address ranges in
//! two windows (A for the CPU, B for the GPU) and maps pool pages under
//! them with page-mapping calls. A storage read into a block holds the
//! block on the console from its enqueue to its batch's poll, so a block
//! released meanwhile is not handed out again until the read is done.
//! Here the reads run on the layer's own queue and nothing told the pager
//! they were still writing: a small page's slot handed out again was
//! overwritten by a read for its previous owner (run 236: an object in
//! slot 6 of a small page, landed over by DirectStorage, released with a
//! zero vtable at `+0x17dc7f`).
//!
//! **What it is.** The pager's entry points are replaced whole
//! ([`hook`]): its init reserves one arena of ordinary title memory
//! (`XMemVirtualAlloc`, as the title's plain reservations), published as
//! both windows, so every address the title derives from them is the arena
//! address itself; no pool, no pool view, no copy queue. Hand-outs come
//! from it as the title's pager shapes them:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator (the lowest free address that fits).
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of
//!   16 slots); CPU and GPU chunks never share a page.
//! - A map with a page count (`small_pages`) gives back all of its last
//!   virtual chunk but its first slots.
//!
//! **Reads in flight.** A block or an emptied small page that a storage
//! read still writes (`crate::dstorage::destination_in_flight`) rests until
//! it does not, and is looked at again before the next block is taken.
//!
//! **The budget.** The title's `g_mem_stream_pool_used` is kept as the
//! title's pager keeps it, under the title's own lock. A map whose estimate
//! does not fit under `g_mem_stream_pool_budget` is refused and sets
//! `g_mem_stream_starved`. `STRATA_STREAM_BUDGET_MB` lowers the budget (and
//! the category budgets with it); a lowered budget is lent back in the
//! title's streaming pause so it does not take the pool for deadlocked.
//!
//! **Memory.** The arena's pages are committed through the layer's own `XMemVirtualAlloc` at their
//! first hand-out (Tier 1 memory: the address is the host pointer for CPU and GPU). Decommitting a
//! block's pages as it is given back would renew a GPU import for every one, so whole import chunks
//! go back once nothing was handed out in them for a while ([`State::trim`]). A hand-out and a
//! release of pages tell the texture watch that the memory is new.
//!
//! **Checks.** Every hand-out is taken from free space only; every release
//! is checked against what is live there, and one that does not match is
//! refused and said ([`breach`]).
//!
//! Enabled for the verified entry-point layout, together with the mip
//! streaming replacements. `STRATA_PAGER=0` leaves the title's own pager.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own.
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;
/// The title's streaming categories, each with a budget of its own.
const CATEGORIES: usize = 10;
/// The bit of `g_sys_pause_q` held while the title holds the game until the
/// streaming around a point is in.
pub const STREAMING_PAUSE: u8 = 1 << 1;
/// The least a loan raises the budget by past what its hand-out needs.
const LOAN_STEP: u64 = 64 << 20;

// --- This build's table ---

/// An entry point replaced whole: its offset and the bytes compared first.
struct Entry {
    name: &'static str,
    rva: usize,
    entry: &'static [u8],
}

/// `xmem_pager_init(window_size, pool_size) -> bool`.
const INIT: Entry = Entry {
    name: "xmem_pager_init",
    rva: 0x01E6_C110,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
};
/// `xmem_pager_alloc_resource_map(cmds, map) -> bool`.
const ALLOC_MAP: Entry = Entry {
    name: "xmem_pager_alloc_resource_map",
    rva: 0x0014_C640,
    entry: &[0x41, 0x56, 0x56, 0x57, 0x53],
};
/// `xmem_pager_free_resource_map(cmds, map)`.
const FREE_MAP: Entry = Entry {
    name: "xmem_pager_free_resource_map",
    rva: 0x04F8_ED40,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
};
/// `xmem_pager_span_encode(address, size) -> u64`.
const SPAN_ENCODE: Entry = Entry {
    name: "xmem_pager_span_encode",
    rva: 0x04FF_D920,
    entry: &[0x41, 0x56, 0x56, 0x57, 0x53],
};
/// `xmem_readback_item_alloc_dest_q(item) -> i64`.
const READBACK_DEST: Entry = Entry {
    name: "xmem_readback_item_alloc_dest_q",
    rva: 0x0097_99E0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
};
/// `xmem_pager_writeback_ranges_if_unaliased_q(map)`: with the windows one it
/// writes the map's chunks' cache lines back, the console's concern and not
/// the host's; it does nothing else. Here: `ret`.
const WRITEBACK: Entry = Entry {
    name: "xmem_pager_writeback_ranges_if_unaliased_q",
    rva: 0x050F_75C0,
    entry: &[0x48, 0x8B, 0x05, 0xF9, 0x64, 0xD2, 0x04],
};

// Title globals.
const WINDOW_A: usize = 0x09E1_DAC0;
const WINDOW_SIZE: usize = 0x09E1_DAC8;
const WINDOW_B: usize = 0x09E1_DAD0;
const PRERESERVED: usize = 0x071B_F970;
const PRERESERVED_SIZE: usize = 0x071B_F980;
const LOCK: usize = 0x071B_FAD8;
const LOCK_FN: usize = 0x0000_4B40;
const UNLOCK_FN: usize = 0x04D9_DAB0;
const USED: usize = 0x098D_26D8;
const BUDGET: usize = 0x09C3_E060;
const STARVED: usize = 0x098D_26D0;
const PEAK: usize = 0x075D_DB98;
const CATEGORY_BUDGETS: usize = 0x098D_26E0;
const PAUSE: usize = 0x0744_6278;

// Title functions the readback's destination calls.
const RB_SUBSTITUTE: usize = 0x0248_4B20;
const RB_BLOCKS: usize = 0x0515_1F10;
const RB_BITS: usize = 0x04D9_F3C0;
const RB_GETTER: usize = 0x0097_9BC0;
const RB_SET_GETTER: usize = 0x0019_C380;
const RB_COPY_WANTED: usize = 0x04F6_68F0;
const RB_NEW16: usize = 0x04F9_7130;
const RB_PLAIN_SIZE: usize = 0x0097_9820;

/// The title image's base, once the entry points are replaced.
static BASE: AtomicUsize = AtomicUsize::new(0);

fn say(line: &str) {
    println!("[INFO] streamed memory: {line}");
    crate::crash::log_line(&format!("streamed memory: {line}"));
}

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    pub categories: usize,
    /// `g_sys_pause_q`; 0: none known (no loan).
    pub pause: usize,
}

static TITLE: OnceLock<Title> = OnceLock::new();
/// The pool budget asked for (`STRATA_STREAM_BUDGET_MB`), in bytes; 0 for the title's.
static ASKED: AtomicU64 = AtomicU64::new(0);
/// The title's own pool budget and the one it was lowered to; both 0 while
/// the title's stands.
static OWN: AtomicU64 = AtomicU64::new(0);
static LOWERED: AtomicU64 = AtomicU64::new(0);
/// The most the budget may be lent up to in the streaming pause held now.
static CEILING: AtomicU64 = AtomicU64::new(0);
static LOANS: AtomicU64 = AtomicU64::new(0);
/// The arena's base and handed-out length (pages × PAGE), and its reservation.
static ARENA: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
static IN_FLIGHT: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// The pool the title's init was asked for (its second argument), bytes.
static POOL_SIZE: AtomicU64 = AtomicU64::new(0);

/// Whether the layer's allocator serves the pager's hand-outs.
pub fn installed() -> bool {
    INSTALLED.load(Relaxed)
}

/// The arena as `(base, len)` (len 0 before [`open`]).
pub fn arena_range() -> (u64, u64) {
    (ARENA[0].load(Relaxed) as u64, ARENA[1].load(Relaxed) as u64)
}

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub fn in_arena(at: usize, len: usize) -> bool {
    let (base, size) = (ARENA[0].load(Relaxed), ARENA[1].load(Relaxed));
    size != 0 && at >= base && at.checked_add(len).is_some_and(|end| end <= base + size)
}

/// Where the title keeps its lock and counters, `in_flight` whether a storage
/// read still writes a range, `budget` the pool budget asked for in place of
/// the title's. Call before the title runs.
pub fn install(title: Title, in_flight: fn(usize, usize) -> bool, budget: Option<u64>) {
    let _ = TITLE.set(title);
    let _ = IN_FLIGHT.set(in_flight);
    ASKED.store(budget.unwrap_or(0), Relaxed);
}

/// Scales the title's category budgets when the pool is lowered from
/// `own_pool` to `new_pool`: the non-texture categories (1..) keep at least
/// 85% of their own, within 55% of the total; category 0 (textures) the
/// rest. 64 KiB aligned.
pub(crate) fn scale_category_budgets(
    own_pool: u64,
    new_pool: u64,
    own_cats: [u64; CATEGORIES],
) -> [u64; CATEGORIES] {
    if new_pool >= own_pool || own_pool == 0 {
        return own_cats;
    }
    let mut uniform = [0u64; CATEGORIES];
    for (dst, &src) in uniform.iter_mut().zip(&own_cats) {
        *dst = ((u128::from(src) * u128::from(new_pool) / u128::from(own_pool)) as u64) & !0xFFFF;
    }
    let total_target: u64 = uniform.iter().copied().sum();
    let mut desired = [0u64; CATEGORIES];
    for i in 1..CATEGORIES {
        let floor = ((u128::from(own_cats[i]) * 85 / 100) as u64) & !0xFFFF;
        desired[i] = uniform[i].max(floor).min(own_cats[i] & !0xFFFF);
    }
    let non_tex_sum: u64 = desired[1..].iter().copied().sum();
    let non_tex_cap = ((u128::from(total_target) * 55 / 100) as u64) & !0xFFFF;
    let mut out = [0u64; CATEGORIES];
    if non_tex_sum > non_tex_cap && non_tex_sum > 0 {
        for i in 1..CATEGORIES {
            out[i] = (((u128::from(desired[i]) * u128::from(non_tex_cap)) / u128::from(non_tex_sum))
                as u64)
                & !0xFFFF;
        }
    } else {
        out[1..].copy_from_slice(&desired[1..]);
    }
    let final_non_tex_sum: u64 = out[1..].iter().copied().sum();
    out[0] = total_target
        .saturating_sub(final_non_tex_sum)
        .min(own_cats[0])
        & !0xFFFF;
    out
}

/// The budget asked for takes the place of the title's, its category
/// budgets scaled with it. Only lower: one at or above the title's leaves
/// the title's. Called from [`open`], before any hand-out.
fn lower_budget() {
    ask_budget();
    let t = title();
    // SAFETY: the title's budgets, eight bytes each in its mapped image;
    // its init waits in the pager's.
    let (pool, categories) = unsafe {
        (
            (t.budget as *const u64).read_volatile(),
            std::array::from_fn(|i| ((t.categories + i * 8) as *const u64).read_volatile()),
        )
    };
    if pool != 0 {
        *FULL.lock().unwrap_or_else(|e| e.into_inner()) = Some((pool, categories));
        NOW.store(pool, Relaxed);
    }
}

/// The budgets [`lower_budget`] set or left: the pool's and each category's,
/// the most [`follow_memory`] gives back.
static FULL: Mutex<Option<(u64, [u64; CATEGORIES])>> = Mutex::new(None);
/// The streaming budget in force ([`follow_memory`]).
static NOW: AtomicU64 = AtomicU64::new(0);
/// The card's system memory is past what [`follow_memory`] keeps it under:
/// what is unused goes back sooner.
static SHORT: AtomicBool = AtomicBool::new(false);
/// When [`follow_memory`] last looked, and last lowered the budgets.
static FOLLOWED: Mutex<(Option<std::time::Instant>, Option<std::time::Instant>)> =
    Mutex::new((None, None));

/// How long a cut waits for the title's pool to come down to it, and how
/// long after one the budget starts back up.
const PATIENCE: std::time::Duration = std::time::Duration::from_secs(30);

/// The free memory of the PC under which the streaming budget does not grow.
const LEAST_FREE: u64 = 1536 << 20;
/// The free memory of the PC the streaming budget leaves alone: the title's pool
/// may only grow into what is free past it ([`within_free`]).
const KEPT_FREE: u64 = 2 << 30;

/// The streaming budget `want`ed, held to what the PC has `free`: the title's
/// `pool` and what is free past [`KEPT_FREE`], under half of `full` (or 1 GB)
/// never. Run G314 had 3 GB free with its budget 1.5 GB past its pool; an area
/// loaded into that budget within 40 s and the run was ended at 0.2 GB free,
/// before the card's own memory was called short. A step under 64 MB waits.
fn within_free(want: u64, now: u64, full: u64, pool: u64, free: u64) -> u64 {
    let least = (full / 2).max(1 << 30).min(full);
    let most = pool
        .saturating_add(free)
        .saturating_sub(KEPT_FREE)
        .max(least)
        & !0xFFFF;
    if most >= want {
        want
    } else if want <= now && now - most.min(now) < (64 << 20) {
        want
    } else if want > now {
        most.max(now)
    } else {
        most
    }
}

/// The streaming budget wanted next, of the one `now` in force and the most
/// `full`: lowered by what the use `used` is past `target`, from what the title's
/// pool holds, `pool`, where that is less, 512 MB at most at a time and never
/// under half of `full` (nor 1 GB). The title gives memory back some time after a
/// cut: while its pool is still past the budget in force, no further cut for
/// [`PATIENCE`], unless the use is past `critical`. Run G286 cut 2 GB in 22 s for
/// a use 550 MB over, and the title threw out meshes it asked for again. Given
/// back 128 MB at a time while the use is 512 MB under, the last cut [`PATIENCE`]
/// ago (`since_cut`): the budget is only a cap, and waiting for the pool to fill
/// it left textures' category full while other categories' room went unused.
fn wanted(
    target: u64,
    critical: u64,
    used: u64,
    now: u64,
    full: u64,
    pool: u64,
    since_cut: Option<std::time::Duration>,
) -> u64 {
    let least = (full / 2).max(1 << 30).min(full);
    let waited = since_cut.is_none_or(|d| d >= PATIENCE);
    (if used > target {
        if waited || used > critical || pool <= now.saturating_add(128 << 20) {
            now.min(pool)
                .saturating_sub((used - target).min(512 << 20))
                .max(least)
                .min(now)
        } else {
            now
        }
    } else if used + (512 << 20) < target && waited {
        (now + (128 << 20)).min(full)
    } else {
        now
    }) & !0xFFFF
}

/// The title's streaming budgets follow the memory the card can reach: `used` of
/// `budget` bytes of the heap title memory is imported in. The title streams for
/// a console's memory; on the RX 580 that heap was full after 1,174 s of run
/// G270, every import was refused from there on and the picture stood still.
/// Kept 1.5 GiB under: the use falls some seconds after the budget. Only the
/// categories' budgets, over which the title lowers its level caps: the pool's
/// also admits what a load cannot do without, which was then asked for forever.
/// `STRATA_STREAM_FOLLOW=0` leaves the budgets as [`lower_budget`] left them.
/// Called once a frame.
pub fn follow_memory(figures: impl FnOnce() -> Option<(u64, u64)>) {
    const LOOKS: std::time::Duration = std::time::Duration::from_secs(2);
    const SETTLES: std::time::Duration = std::time::Duration::from_secs(4);
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| !crate::envx::var("STRATA_STREAM_FOLLOW").is_ok_and(|v| v.trim() == "0"))
    {
        return;
    }
    let Some((full, categories)) = *FULL.lock().unwrap_or_else(|e| e.into_inner()) else {
        return;
    };
    let mut followed = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
    let (looked, lowered) = *followed;
    if looked.is_some_and(|at| at.elapsed() < LOOKS) {
        return;
    }
    followed.0 = Some(std::time::Instant::now());
    let Some((used, budget)) = figures() else {
        return;
    };
    let t = title();
    // SAFETY: the title's pool use, eight aligned bytes it writes whole.
    let pool = unsafe { (t.used as *const u64).read_volatile() };
    let now = NOW.load(Relaxed);
    let target = budget.saturating_sub(1536 << 20);
    SHORT.store(used > target, Relaxed);
    let critical = budget.saturating_sub(512 << 20);
    let since_cut = lowered.map(|at| at.elapsed());
    let want = wanted(target, critical, used, now, full, pool, since_cut);
    // The PC's own memory: what is streamed past it would go to disk.
    let free = strata_gpu::compilemem::system_memory_figures().map(|m| m.free_physical);
    let want = free.map_or(want, |free| within_free(want, now, full, pool, free));
    if let Some(free) = free {
        crate::dstorage::blocks_follow_memory(free);
    }
    if want > now && free.is_some_and(|free| free < LEAST_FREE) {
        return;
    }
    if want == now || want < now && lowered.is_some_and(|at| at.elapsed() < SETTLES) {
        return;
    }
    if want < now {
        followed.1 = followed.0;
    }
    for (i, c) in scale_category_budgets(full, want, categories)
        .into_iter()
        .enumerate()
    {
        // SAFETY: the title's budgets, eight aligned bytes each in its
        // mapped image, which it reads whole.
        unsafe { ((t.categories + i * 8) as *mut u64).write_volatile(c) };
    }
    NOW.store(want, Relaxed);
    say(&format!(
        "{} of {} MB of the card's system memory in use (kept under {} MB), {} MB of the PC's free, the title's pool \
         holds {} MB: its categories' budget {} MB -> {} MB",
        used >> 20,
        budget >> 20,
        target >> 20,
        free.unwrap_or(0) >> 20,
        pool >> 20,
        now >> 20,
        want >> 20
    ));
}

/// The budget asked for, by the switch or for the card.
fn ask_budget() {
    let t = title();
    // SAFETY: the title's pool budget, eight bytes in its mapped image.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    let asked = ASKED.load(Relaxed) & !0xFFFF;
    if asked == 0 || own == 0 || asked >= own {
        say(&format!(
            "the title's pool budget stands at {} MB",
            own >> 20
        ));
        return;
    }
    let mut own_cats = [0u64; CATEGORIES];
    for (i, slot) in own_cats.iter_mut().enumerate() {
        // SAFETY: the title's ten budgets, eight bytes each, in its image.
        *slot = unsafe { ((t.categories + i * 8) as *const u64).read_volatile() };
    }
    let new_cats = scale_category_budgets(own, asked, own_cats);
    for (i, &val) in new_cats.iter().enumerate() {
        // SAFETY: as above.
        unsafe { ((t.categories + i * 8) as *mut u64).write_volatile(val) };
    }
    // SAFETY: the title's pool budget, as above.
    unsafe { (t.budget as *mut u64).write_volatile(asked) };
    OWN.store(own, Relaxed);
    LOWERED.store(asked, Relaxed);
    say(&format!(
        "the title's pool budget lowered from {} MB to {} MB (STRATA_STREAM_BUDGET_MB), its categories with it",
        own >> 20,
        asked >> 20
    ));
}

/// The arena `[base, base + len)` was reserved: hand-outs come from it.
pub fn open(base: usize, len: usize) {
    let pages = (len / PAGE) as u32;
    ARENA[0].store(base, Relaxed);
    ARENA[1].store(pages as usize * PAGE, Relaxed);
    *state() = Some(State::new(base, pages));
    lower_budget();
    say(&format!(
        "the layer's allocator serves the pager's hand-outs from {base:#x}+{:#x} (both windows)",
        pages as usize * PAGE
    ));
}

fn title() -> &'static Title {
    TITLE
        .get()
        .expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked(&'static Title);

impl Locked {
    fn take() -> Locked {
        let t = title();
        // SAFETY: the title's lock function on its lock, as its pager calls it.
        let lock: extern "win64" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
        lock(t.lock);
        Locked(t)
    }

    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    fn set_budget(&self, v: u64) {
        // SAFETY: as above; the title reads it under the lock this holds.
        unsafe { (self.0.budget as *mut u64).write_volatile(v) }
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
    /// Whether the title holds its streaming pause.
    fn streaming_pause(&self) -> bool {
        // SAFETY: the title's pause reasons, a byte in its image.
        self.0.pause != 0
            && unsafe { (self.0.pause as *const u8).read_volatile() } & STREAMING_PAUSE != 0
    }

    /// A hand-out of `asked` bytes does not fit under a lowered budget: in
    /// the title's streaming pause the budget is raised to fit it.
    fn lend(&self, asked: u64) -> bool {
        let lowered = LOWERED.load(Relaxed);
        if lowered == 0 || !self.streaming_pause() {
            return false;
        }
        let budget = self.budget();
        let mut ceiling = CEILING.load(Relaxed);
        if ceiling == 0 {
            // Streamed memory is host memory here: no card figure bounds it.
            ceiling = loan_ceiling(budget, OWN.load(Relaxed), u64::MAX);
            CEILING.store(ceiling, Relaxed);
            say(&format!(
                "the title holds the game for streaming with its pool full at {} MB: hand-outs past the budget are \
                 lent in this pause, up to {} MB",
                budget >> 20,
                ceiling >> 20
            ));
        }
        let Some(to) = loan(self.used(), asked, budget, ceiling) else {
            return false;
        };
        self.set_budget(to);
        LOANS.fetch_add(1, Relaxed);
        true
    }

    /// Outside the streaming pause, a budget raised in one steps back down
    /// with the use, to the lowered one.
    fn repay(&self) {
        let lowered = LOWERED.load(Relaxed);
        if lowered == 0
            || (CEILING.load(Relaxed) == 0 && self.budget() <= lowered)
            || self.streaming_pause()
        {
            return;
        }
        let budget = self.budget();
        if CEILING.swap(0, Relaxed) != 0 {
            say(&format!(
                "the streaming pause is over with the budget at {} MB ({} loans); it steps back to {} MB",
                budget >> 20,
                LOANS.load(Relaxed),
                lowered >> 20
            ));
        }
        let to = repaid(budget, lowered, self.used());
        if to != budget {
            self.set_budget(to);
        }
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: as in `take`.
        let unlock: extern "win64" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
        unlock(self.0.lock);
    }
}

/// The budget a hand-out of `asked` bytes raises the pool's to in the
/// streaming pause: enough for it and [`LOAN_STEP`] more, at most
/// `ceiling`, never under `budget`; `None` where it would not fit.
fn loan(used: u64, asked: u64, budget: u64, ceiling: u64) -> Option<u64> {
    let need = used.checked_add(asked)?;
    (need <= ceiling).then(|| (need.saturating_add(LOAN_STEP).min(ceiling).max(budget)) & !0xFFFF)
}

/// The most the budget is lent up to in one streaming pause.
fn loan_ceiling(budget: u64, own: u64, room: u64) -> u64 {
    own.min(budget.saturating_add(room)).max(budget) & !0xFFFF
}

/// The budget once the streaming pause is over: down to the use (in 64
/// KiB) or to the `lowered` one, whichever is more, and never up.
fn repaid(budget: u64, lowered: u64, used: u64) -> u64 {
    budget.min(lowered.max(used.saturating_add(0xFFFF) & !0xFFFF))
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Cpu,
    Gpu,
    /// A mip range (`crate::mips`): counted by the title's mip code, not here.
    Mip,
}

/// The classes of small pages: CPU and GPU chunks of the pager's maps never
/// share a page, and neither do mip ranges, whose pages the title counts
/// itself.
const CPU: u8 = 0;
const GPU: u8 = 1;
const MIP: u8 = 2;

impl Kind {
    fn class(self) -> u8 {
        match self {
            Kind::Cpu => CPU,
            Kind::Gpu => GPU,
            Kind::Mip => MIP,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Block {
    /// The pages it holds: those asked for, not the power of two they were
    /// taken from ([`State::block_as`]).
    pages: u32,
    kind: Kind,
}

/// The aligned blocks (first page, order) that make up `pages` pages from
/// `page`.
fn pieces(page: u32, pages: u32) -> impl Iterator<Item = (u32, usize)> {
    let (mut at, end) = (page, page + pages);
    std::iter::from_fn(move || {
        let left = end.checked_sub(at).filter(|&n| n != 0)?;
        let order = (at.trailing_zeros().min(left.ilog2()) as usize).min(MAX_ORDER);
        let piece = (at, order);
        at += 1 << order;
        Some(piece)
    })
}

/// A small page: its class ([`CPU`], [`GPU`], [`MIP`]), and which of its
/// 16 slots are handed out.
#[derive(Clone, Copy, Debug)]
struct Small {
    class: u8,
    used: u16,
}

/// The longest run of free slots in a small page's bitmap: start, length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32, mut available: impl FnMut(u32) -> bool) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0 && available(slot))
}

/// The buddy allocator over the arena's pages.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        while at < pages {
            let order = (0..=MAX_ORDER as u32)
                .rev()
                .find(|&k| at % (1 << k) == 0 && at as u64 + (1u64 << k) <= pages as u64)
                .unwrap_or(0);
            free[order as usize].insert(at);
            at += 1 << order;
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        let (mut k, at) = (order..=MAX_ORDER)
            .filter_map(|k| Some((k, *self.free[k].first()?)))
            .min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    /// Takes the block of 2^`order` pages at `page`, all of it free.
    fn take_at(&mut self, page: u32, order: usize) -> bool {
        for mut k in order..=MAX_ORDER {
            let mut start = page & !((1u32 << k) - 1);
            if !self.free[k].remove(&start) {
                continue;
            }
            while k > order {
                k -= 1;
                let upper = start + (1 << k);
                if page < upper {
                    self.free[k].insert(upper);
                } else {
                    self.free[k].insert(start);
                    start = upper;
                }
            }
            return true;
        }
        false
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages.next_power_of_two().trailing_zeros() as usize
}

fn round64k(bytes: u64) -> u64 {
    bytes.wrapping_add(0xFFFF) & !0xFFFF
}

/// How the arena's pages are made usable and told about: the host side
/// (Strata's `XMemVirtualAlloc`, the texture watch), swapped in tests.
trait Host {
    /// Commits `[at, at + len)`; false if refused.
    fn commit(&mut self, at: usize, len: usize) -> bool;
    /// Gives the committed pages of `[at, at + len)` back to the system.
    fn decommit(&mut self, _at: usize, _len: usize) -> bool {
        false
    }
    /// Whether pages [`Self::decommit`] gave back can be handed out again.
    fn gone(&self, _at: usize) -> bool {
        true
    }
    /// `[at, at + len)` is about to be handed out, committed or not.
    fn ready(&mut self, _at: usize, _len: usize) {}
    /// Zeroes `[at, at + len)` when reusing already-committed pages so hand-outs
    /// match fresh `MEM_COMMIT` semantics (no stale float/texture bytes from
    /// previous owners).
    fn zero(&mut self, _at: usize, _len: usize) {}
    /// The memory at `[at, at + len)` is new to whoever reads it next.
    fn renewed(&mut self, at: usize, len: usize);
    /// The title gave `[at, at + len)` back.
    fn freed(&mut self, _at: usize, _len: usize) {}
}

struct Strata;

thread_local! {
    /// This thread is in [`commit_fault`].
    static IN_FAULT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Host for Strata {
    fn commit(&mut self, at: usize, len: usize) -> bool {
        const MEM_COMMIT: u32 = 0x1000;
        const PAGE_READWRITE: u32 = 4;
        // SAFETY: inside the arena's reservation, made by the same call.
        let done = unsafe {
            crate::thunks::xmem_virtual_alloc(
                at as *mut std::ffi::c_void,
                len,
                MEM_COMMIT,
                0x21,
                PAGE_READWRITE,
            )
        };
        !done.is_null()
    }

    fn ready(&mut self, at: usize, len: usize) {
        // Whole import chunks, imported for the GPU before anyone gets the
        // memory. An import reads the first byte of every page and writes it
        // back (the driver's write probe): done while the title filled its
        // neighbours or the new pages themselves, it undid writes there, and
        // a pointer at a page start lost its low byte (the crashes of runs
        // G258, G262 and G264; `tests/import_stress.rs`). Later commits in
        // the chunk find it done. A refused import is tried again when the
        // GPU asks, as before.
        // Not from a fault: the thread may hold the locks an import takes.
        if !IN_FAULT.with(|f| f.get())
            && crate::phys_section::enabled()
            && crate::phys_section::managed(at as u64)
        {
            let _ = crate::thunks::import_before_use(at as u64, len as u64);
        }
    }

    fn decommit(&mut self, at: usize, len: usize) -> bool {
        if !crate::phys_section::enabled() || !crate::phys_section::managed(at as u64) {
            return false;
        }
        crate::phys_section::decommit(at as u64, len as u64);
        crate::d3d12x::invalidate_mapped_range(at as u64, len as u64);
        true
    }

    /// Once the import over them went too (`thunks::flush_phys_section_imports`,
    /// before a submission): taken again sooner, it would be renewed under
    /// the title's writes.
    fn gone(&self, at: usize) -> bool {
        crate::xmem_reserve::with_table(|t| t.needs_materialize_at(at as u64)).is_some()
    }

    fn zero(&mut self, at: usize, len: usize) {
        // The title makes some streamed data read-only and gives it back
        // like that; the next owner writes it (run G261: this zeroing hit
        // 24 KiB of such pages).
        crate::phys_section::make_writable(at as u64, len as u64);
        // SAFETY: `at..at+len` is already committed inside the pager arena and
        // is being handed out as a fresh allocation.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
    }

    fn renewed(&mut self, at: usize, len: usize) {
        for page in (at..at + len).step_by(PAGE) {
            crate::tex_watch::slot_changing(page as u64);
        }
        strata_gpu::dirty_log::note(at as u64, len as u64);
        strata_gpu::watch::note("pager page", at as u64, len as u64);
    }

    fn freed(&mut self, at: usize, len: usize) {
        // As for the title's own frees (`thunks`): write-backs still owed to
        // images there must not land in what is put there next.
        strata_gpu::dirty_log::note_freed(at as u64, len as u64);
        crate::page_starts::given_back(at, len);
        strata_gpu::watch::note("pager free", at as u64, len as u64);
    }
}

/// Whether memory given back can go to another. In tests of the allocator: at
/// once.
#[derive(Clone, Copy)]
enum Held {
    No,
    Gpu(strata_gpu::reuse_fence::Fence),
    #[cfg(test)]
    Until(&'static AtomicBool),
}

impl Held {
    fn now() -> Held {
        if cfg!(test) {
            Held::No
        } else {
            Held::Gpu(strata_gpu::reuse_fence::Fence::now())
        }
    }

    fn passed(&self) -> bool {
        match self {
            Held::No => true,
            Held::Gpu(f) => f.passed(),
            #[cfg(test)]
            Held::Until(over) => over.load(Relaxed),
        }
    }
}

struct State {
    base: usize,
    pages: u32,
    buddy: Buddy,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 3],
    /// Blocks given back while a storage read still wrote them (first page,
    /// order): free again once it does not.
    resting: Vec<(u32, usize)>,
    /// Committed pages (one bit each).
    committed: Vec<u64>,
    /// Import chunks (by first page) with committed pages and nothing handed
    /// out in them, and since when; and when that was last looked at.
    idle: BTreeMap<u32, std::time::Instant>,
    trimmed: Option<std::time::Instant>,
    /// Chunks given back to the system (first page), kept out of the free
    /// blocks until [`Host::gone`].
    leaving: Vec<u32>,
    /// What is handed out, by the allocator's own count.
    counted: u64,
    /// Recently freed blocks held in FIFO quarantine before returning to
    /// `buddy` so dangling worker-thread reads during streaming eviction see
    /// intact memory instead of freshly overwritten texture/mesh bytes.
    quarantine: std::collections::VecDeque<(u32, usize, std::time::Instant, Held)>,
    quarantine_bytes: u64,
    /// Slots given back (address, bytes) in pages still in use, until the GPU
    /// has finished what may write them.
    slots_held: std::collections::VecDeque<(usize, usize, Held)>,
    /// Makes the fence of memory given back now.
    fence: fn() -> Held,
    host: Box<dyn Host + Send>,
    /// Whether a storage read still writes a range.
    in_flight: Option<fn(usize, usize) -> bool>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        State::with_host(base, pages, Box::new(Strata), IN_FLIGHT.get().copied())
    }

    fn with_host(
        base: usize,
        pages: u32,
        host: Box<dyn Host + Send>,
        in_flight: Option<fn(usize, usize) -> bool>,
    ) -> State {
        State {
            base,
            pages,
            buddy: Buddy::new(pages),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting: Vec::new(),
            committed: vec![0; (pages as usize).div_ceil(64)],
            idle: BTreeMap::new(),
            trimmed: None,
            leaving: Vec::new(),
            counted: 0,
            quarantine: std::collections::VecDeque::new(),
            quarantine_bytes: 0,
            slots_held: std::collections::VecDeque::new(),
            fence: Held::now,
            host,
            in_flight,
        }
    }

    fn address(&self, page: u32) -> usize {
        self.base + page as usize * PAGE
    }

    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = (off / PAGE) as u32;
        (page < self.pages).then_some(page)
    }

    /// Whether a storage read still writes the block of 2^`order` pages at `page`.
    fn written(&self, page: u32, order: usize) -> bool {
        let Some(f) = self.in_flight else {
            return false;
        };
        add(IN_FLIGHT_ASKS, 1);
        f(self.address(page), PAGE << order)
    }

    /// A block nothing holds any more goes back to the free ones, unless a
    /// storage read still writes it: then it rests as it is.
    fn give(&mut self, page: u32, order: usize) {
        const QUARANTINE_CAP: u64 = 128 * 1024 * 1024;
        if self.written(page, order) {
            self.resting.push((page, order));
            add(RESTED, 1);
        } else if let fence = (self.fence)()
            && !(cfg!(test) && matches!(fence, Held::No))
        {
            let bytes = (PAGE << order) as u64;
            self.quarantine
                .push_back((page, order, std::time::Instant::now(), fence));
            self.quarantine_bytes += bytes;
            // (Past the cap by those the GPU may still write: loading a scene
            // gives back 128 MB within a frame.)
            while self.quarantine_bytes > QUARANTINE_CAP
                && self.quarantine.front().is_some_and(|q| q.3.passed())
            {
                let Some((qp, qo, ..)) = self.quarantine.pop_front() else {
                    break;
                };
                self.quarantine_bytes = self.quarantine_bytes.saturating_sub((PAGE << qo) as u64);
                self.buddy.give(qp, qo);
            }
        } else {
            self.buddy.give(page, order);
        }
    }

    /// The 4 MiB import chunks something handed out lies in: what the arena
    /// costs in real memory.
    fn pieces_in_use(&self) -> usize {
        let mut used = std::collections::BTreeSet::new();
        for (&page, b) in &self.blocks {
            used.extend(page / 64..=(page + b.pages - 1) / 64);
        }
        used.extend(self.small.keys().map(|p| p / 64));
        used.len()
    }

    /// Drains the quarantined blocks no GPU work writes any more back into
    /// `buddy` (fallback before OOM); the title asks again for what is
    /// refused.
    fn drain_quarantine(&mut self) {
        while self.quarantine.front().is_some_and(|q| q.3.passed()) {
            let Some((qp, qo, ..)) = self.quarantine.pop_front() else {
                break;
            };
            self.quarantine_bytes = self.quarantine_bytes.saturating_sub((PAGE << qo) as u64);
            self.buddy.give(qp, qo);
        }
    }

    /// Takes a block of `2^order` pages from `buddy`, draining quarantine first
    /// if the free lists are empty.
    fn take_order(&mut self, order: usize) -> Option<u32> {
        if let Some(p) = self.buddy.take(order) {
            return Some(p);
        }
        if !self.quarantine.is_empty() {
            self.drain_quarantine();
            return self.buddy.take(order);
        }
        None
    }

    /// Every few seconds: the pages of import chunks in which nothing has been
    /// handed out for a while go back to the system.
    fn trim(&mut self, now: std::time::Instant) {
        const EVERY: std::time::Duration = std::time::Duration::from_secs(2);
        const IDLE: std::time::Duration = std::time::Duration::from_secs(10);
        const IDLE_SHORT: std::time::Duration = std::time::Duration::from_secs(2);
        /// Pages of an import chunk (4 MiB, `thunks::reserve_only_chunk`): one
        /// word of `committed`.
        const CHUNK: u32 = 64;
        if self
            .trimmed
            .is_some_and(|t| now.saturating_duration_since(t) < EVERY)
        {
            return;
        }
        self.trimmed = Some(now);
        let wait = if SHORT.load(Relaxed) {
            IDLE_SHORT
        } else {
            IDLE
        };
        let mut idle = BTreeMap::new();
        let order = CHUNK.trailing_zeros() as usize;
        for page in std::mem::take(&mut self.leaving) {
            if self.host.gone(self.address(page)) {
                self.buddy.give(page, order);
            } else {
                self.leaving.push(page);
            }
        }
        for (k, blocks) in self.buddy.free.iter().enumerate().skip(order) {
            for &block in blocks {
                for page in (block..block + (1 << k)).step_by(CHUNK as usize) {
                    if self.committed[(page / CHUNK) as usize] != 0 {
                        idle.insert(page, self.idle.get(&page).copied().unwrap_or(now));
                    }
                }
            }
        }
        for (&page, &since) in &idle {
            let at = self.address(page);
            if now.saturating_duration_since(since) < wait || !self.buddy.take_at(page, order) {
                continue;
            }
            if self.host.decommit(at, CHUNK as usize * PAGE) {
                self.committed[(page / CHUNK) as usize] = 0;
                self.leaving.push(page);
                add(GIVEN_BACK, 1);
            } else {
                self.buddy.give(page, order);
            }
        }
        self.idle = idle;
    }

    /// The resting blocks whose reads are done go back to the free ones.
    fn settle(&mut self) {
        const QUARANTINE_TTL: std::time::Duration = std::time::Duration::from_secs(2);
        if !self.resting.is_empty() {
            for (page, order) in std::mem::take(&mut self.resting) {
                if self.written(page, order) {
                    self.resting.push((page, order));
                } else {
                    // (The card may have written it as well: until run G292
                    // such a block was free at once.)
                    self.give(page, order);
                }
            }
        }
        let now = std::time::Instant::now();
        while let Some((_, _, ts, fence)) = self.quarantine.front() {
            if now.saturating_duration_since(*ts) < QUARANTINE_TTL || !fence.passed() {
                break;
            }
            if let Some((qp, qo, ..)) = self.quarantine.pop_front() {
                self.quarantine_bytes = self.quarantine_bytes.saturating_sub((PAGE << qo) as u64);
                self.buddy.give(qp, qo);
            }
        }
        self.trim(now);
    }

    /// Makes `pages` pages from `page` usable: commits those never
    /// committed (in runs), optionally zeroes already-committed pages when
    /// handing out a fresh allocation (`zero_existing`), and says the memory
    /// is new. False if the host refused.
    fn commit(&mut self, page: u32, pages: u32, zero_existing: bool) -> bool {
        let is = |c: &[u64], p: u32| c[p as usize / 64] >> (p % 64) & 1 != 0;
        let (at, len) = (self.address(page), pages as usize * PAGE);
        self.host.ready(at, len);
        let mut p = page;
        while p < page + pages {
            if is(&self.committed, p) {
                let start = p;
                while p < page + pages && is(&self.committed, p) {
                    p += 1;
                }
                if zero_existing {
                    let (at, len) = (self.address(start), (p - start) as usize * PAGE);
                    self.host.zero(at, len);
                }
                continue;
            }
            let start = p;
            while p < page + pages && !is(&self.committed, p) {
                p += 1;
            }
            let (at, len) = (self.address(start), (p - start) as usize * PAGE);
            if !self.host.commit(at, len) {
                breach(format_args!(
                    "the host refused to commit {at:#x}+{len:#x} of the arena ({}); the hand-out is refused",
                    std::io::Error::last_os_error()
                ));
                return false;
            }
            for q in start..p {
                self.committed[q as usize / 64] |= 1 << (q % 64);
            }
            add(COMMITS, 1);
        }
        let (at, len) = (self.address(page), pages as usize * PAGE);
        self.host.renewed(at, len);
        true
    }

    /// A block that holds `bytes`, handed out as `kind`.
    fn block(&mut self, bytes: u64, kind: Kind) -> Option<usize> {
        self.block_as(bytes, kind, true)
    }

    /// As [`State::block`]; with `commit` false its pages are committed as
    /// they are written ([`State::commit`]), not now.
    fn block_as(&mut self, bytes: u64, kind: Kind, commit: bool) -> Option<usize> {
        let order = order_for(bytes);
        self.settle();
        let Some(page) = self.take_order(order) else {
            add(REFUSED_ROOM, 1);
            return None;
        };
        let pages = (round64k(bytes) / PAGE as u64) as u32;
        if commit && !self.commit(page, pages, true) {
            self.buddy.give(page, order);
            add(REFUSED_ROOM, 1);
            return None;
        }
        // The pages past those asked for serve others. Kept to the block
        // they cost their share of a 4 MiB import, all of which is real
        // memory: 11.1 GiB for 6.2 GiB in use when run G282 had none left.
        for (at, order) in pieces(page + pages, (1 << order) - pages) {
            self.buddy.give(at, order);
        }
        self.blocks.insert(page, Block { pages, kind });
        self.counted += round64k(bytes);
        Some(self.address(page))
    }

    /// Gives back the block at `address` handed out as `kind` for `bytes`.
    fn unblock(&mut self, address: usize, bytes: u64, kind: Kind, what: &str) -> Option<Block> {
        let page = self
            .page_of(address)
            .filter(|&p| self.address(p) == address);
        let Some((page, b)) = page.and_then(|p| Some((p, *self.blocks.get(&p)?))) else {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} is no block handed out; nothing is given back"
            ));
            return None;
        };
        let held = b.pages as usize * PAGE;
        if b.kind != kind || held < round64k(bytes) as usize {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} does not match the block handed out there ({:?}, {:#x} bytes); \
                 nothing is given back",
                b.kind, held
            ));
            return None;
        }
        self.blocks.remove(&page);
        for (at, order) in pieces(page, b.pages) {
            self.give(at, order);
        }
        self.counted = self.counted.saturating_sub(round64k(bytes));
        self.host.freed(address, held);
        self.host.renewed(address, held);
        Some(b)
    }

    /// Gives back the pages of the block at `address`, handed out as `kind` for
    /// `bytes`, past its first `keep` bytes. False where it is no such block.
    fn shorten(&mut self, address: usize, bytes: u64, keep: u64, kind: Kind) -> bool {
        let Some(page) = self
            .page_of(address)
            .filter(|&p| self.address(p) == address)
        else {
            return false;
        };
        let pages = (round64k(keep) / PAGE as u64) as u32;
        let Some(b) = self
            .blocks
            .get_mut(&page)
            .filter(|b| b.kind == kind && b.pages as u64 * PAGE as u64 == round64k(bytes))
        else {
            return false;
        };
        if pages == 0 || pages >= b.pages {
            return false;
        }
        let gone = b.pages - pages;
        b.pages = pages;
        for (at, order) in pieces(page + pages, gone) {
            self.give(at, order);
        }
        let (at, len) = (self.address(page + pages), gone as usize * PAGE);
        self.counted = self.counted.saturating_sub(len as u64);
        self.host.freed(at, len);
        self.host.renewed(at, len);
        true
    }

    /// Decommits physical pages past the first `keep` bytes of a block while
    /// keeping its full VA range exclusive to the owner (preventing VA overlap
    /// with neighboring textures when mip levels are dropped).
    fn decommit_tail(&mut self, address: usize, bytes: u64, keep: u64, kind: Kind) -> bool {
        let Some(page) = self
            .page_of(address)
            .filter(|&p| self.address(p) == address)
        else {
            return false;
        };
        let keep_pages = (round64k(keep) / PAGE as u64) as u32;
        let Some(total_pages) = self
            .blocks
            .get(&page)
            .filter(|b| b.kind == kind && b.pages as u64 * PAGE as u64 == round64k(bytes))
            .map(|b| b.pages)
        else {
            return false;
        };
        if keep_pages == 0 || keep_pages >= total_pages {
            return false;
        }
        let is = |c: &[u64], p: u32| (c[p as usize / 64] >> (p % 64)) & 1 != 0;
        let mut p = page + keep_pages;
        let end = page + total_pages;
        let mut decommitted_any = false;
        while p < end {
            if !is(&self.committed, p) {
                p += 1;
                continue;
            }
            let start = p;
            while p < end && is(&self.committed, p) {
                p += 1;
            }
            let (at, len) = (self.address(start), (p - start) as usize * PAGE);
            if self.host.decommit(at, len) {
                for q in start..p {
                    self.committed[q as usize / 64] &= !(1 << (q % 64));
                }
                decommitted_any = true;
            }
        }
        decommitted_any
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let run = if s.used == u16::MAX {
            0
        } else {
            longest_free(s.used).1
        } as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.class)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// `n` slots (1 to 16) in a small page of the class; a new page adds 64
    /// KiB to the title's count, unless it stands at the budget.
    fn slots(&mut self, t: &dyn Budget, n: u32, class: u8) -> Option<usize> {
        if n <= 15 {
            while self.slots_held.front().is_some_and(|h| h.2.passed()) {
                self.slots_held.pop_front();
            }
            let held = |at: usize, len: usize| {
                let mut all = self.slots_held.iter();
                all.any(|&(a, l, _)| at < a + l && a < at + len)
            };
            let mut found: Option<(u32, u32)> = None;
            for run in n as usize..=16 {
                for &page in &self.runs[usize::from(class)][run] {
                    if found.is_some_and(|(best, _)| page >= best) {
                        break;
                    }
                    if let Some(slot) = first_fit(self.small[&page].used, n, |slot| {
                        let at = self.address(page) + slot as usize * SLOT;
                        let len = n as usize * SLOT;
                        !held(at, len)
                            && self.in_flight.is_none_or(|f| {
                                add(IN_FLIGHT_ASKS, 1);
                                !f(at, len)
                            })
                    }) {
                        found = Some((page, slot));
                        break;
                    }
                }
            }
            if let Some((page, slot)) = found {
                let mut s = self.small[&page];
                s.used |= (((1u32 << n) - 1) as u16) << slot;
                self.set_small(page, s);
                let (at, len) = (self.address(page) + slot as usize * SLOT, n as usize * SLOT);
                self.host.zero(at, len);
                self.host.renewed(at, len);
                return Some(at);
            }
        }
        if t.used() >= t.budget() && !t.lend(PAGE as u64) {
            add(REFUSED_BUDGET, 1);
            return None;
        }
        self.settle();
        let Some(page) = self.take_order(0) else {
            add(REFUSED_ROOM, 1);
            return None;
        };
        if !self.commit(page, 1, true) {
            self.buddy.give(page, 0);
            add(REFUSED_ROOM, 1);
            return None;
        }
        t.set_used(t.used() + PAGE as u64);
        self.counted += PAGE as u64;
        self.set_small(
            page,
            Small {
                class,
                used: ((1u32 << n) - 1) as u16,
            },
        );
        Some(self.address(page))
    }

    /// Gives back `n` slots from `address`: a page handed out as a one-page
    /// block becomes a small page first; a small page emptied goes back and
    /// takes 64 KiB from the title's count.
    fn unslot(&mut self, t: &dyn Budget, address: usize, n: u32, what: &str) {
        let Some(page) = self.page_of(address) else {
            breach(format_args!(
                "{what}: {address:#x} is outside the arena; nothing is given back"
            ));
            return;
        };
        let slot = ((address - self.address(page)) / SLOT) as u32;
        if n == 0 || slot + n > 16 || address % SLOT != 0 {
            breach(format_args!(
                "{what}: {n} slots from {address:#x} do not lie in one small page; nothing is given back"
            ));
            return;
        }
        if !self.small.contains_key(&page) {
            match self.blocks.get(&page) {
                Some(b) if b.pages == 1 => {
                    let class = b.kind.class();
                    self.blocks.remove(&page);
                    self.set_small(
                        page,
                        Small {
                            class,
                            used: u16::MAX,
                        },
                    );
                }
                _ => {
                    breach(format_args!(
                        "{what}: {n} slots from {address:#x}, a page that is no small page; nothing is given back"
                    ));
                    return;
                }
            }
        }
        let mut s = self.small[&page];
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            breach(format_args!(
                "{what}: {n} slots from {address:#x}, of which some were not handed out (page {:#06x}); nothing is \
                 given back",
                s.used
            ));
            return;
        }
        s.used &= !mask;
        self.host.freed(address, n as usize * SLOT);
        if s.used != 0 {
            self.set_small(page, s);
            let fence = (self.fence)();
            if !fence.passed() {
                self.slots_held
                    .push_back((address, n as usize * SLOT, fence));
            }
            return;
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give(page, 0);
        t.set_used(t.used().wrapping_sub(PAGE as u64));
        self.counted = self.counted.saturating_sub(PAGE as u64);
        let at = self.address(page);
        self.host.renewed(at, PAGE);
    }
}

/// The title's counters as the allocator uses them (the title's own under
/// its lock; a plain one in tests).
trait Budget {
    fn used(&self) -> u64;
    fn set_used(&self, v: u64);
    fn budget(&self) -> u64;
    fn lend(&self, asked: u64) -> bool;
}

impl Budget for Locked {
    fn used(&self) -> u64 {
        Locked::used(self)
    }
    fn set_used(&self, v: u64) {
        Locked::set_used(self, v)
    }
    fn budget(&self) -> u64 {
        Locked::budget(self)
    }
    fn lend(&self, asked: u64) -> bool {
        Locked::lend(self, asked)
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination, size}`.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

/// The arena's bytes a chunk of `size` takes: its slots, or its block.
fn held_bytes(size: u64) -> u64 {
    if size < BIG {
        u64::from(slots_for(size)) * SLOT as u64
    } else {
        round64k(size)
    }
}

fn slots_for(size: u64) -> u32 {
    (size.wrapping_add(4095) >> 12).clamp(1, 16) as u32
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory, or none does.
///
/// # Safety
/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16).
unsafe fn alloc_map(map: *mut u8) -> bool {
    let t = Locked::take();
    // SAFETY: the map's header and chunks, by the contract.
    let (virtuals, physicals) =
        unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    let count = virtuals + physicals;
    // SAFETY: as above.
    let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
    let (mut slots, mut blocks) = (0u32, 0u64);
    for i in 0..count {
        let s = size(i);
        if s.wrapping_add(4095) < 0x10000 {
            slots = slots.wrapping_add((s.wrapping_add(4095) & 0xF000) as u32);
        } else {
            blocks = blocks.wrapping_add(round64k(s));
        }
    }
    let total = blocks.wrapping_add(u64::from(slots.wrapping_add(0xFFFF) & 0xFFFF_0000));
    t.repay();
    if t.used().wrapping_add(total) > t.budget() && !t.lend(total) {
        t.starve();
        add(REFUSED_BUDGET, 1);
        return false;
    }
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!(
            "a resource map's hand-out before the arena was opened; it is refused"
        ));
        return false;
    };
    let mut done = 0;
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        let at = if s < BIG {
            st.slots(&t, slots_for(s), if gpu { GPU } else { CPU })
        } else {
            st.block(round64k(s), if gpu { Kind::Gpu } else { Kind::Cpu })
        };
        let Some(at) = at else { break };
        // SAFETY: as above.
        unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
        done += 1;
    }
    if done < count {
        for i in (0..done).rev() {
            let s = size(i);
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                st.unslot(&t, at, slots_for(s), "a refused map's hand-out back");
            } else {
                let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock(at, round64k(s), kind, "a refused map's hand-out back");
            }
        }
        add(REFUSED_MAPS, 1);
        return false;
    }
    for i in 0..count {
        let s = size(i);
        add(BYTES_IN + usize::from(i >= virtuals), held_bytes(s));
        if s >= BIG {
            t.set_used(t.used().wrapping_add(round64k(s)));
        }
    }
    add(MAPS, 1);
    for i in 0..virtuals {
        // SAFETY: as above.
        crate::page_starts::handed_out(unsafe { chunk(map, i).add(1).read_unaligned() } as usize);
    }
    t.peak();
    // SAFETY: as above; the map takes its first chunk's address as its base.
    unsafe {
        map.add(8)
            .cast::<u64>()
            .write_unaligned(map.add(24).cast::<u64>().read_unaligned())
    };
    true
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`.
///
/// # Safety
/// As [`alloc_map`].
unsafe fn free_map(map: *mut u8) {
    let t = Locked::take();
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) = unsafe {
        (
            usize::from(map.read()),
            usize::from(map.add(1).read()),
            map.add(2).cast::<u16>().read_unaligned(),
        )
    };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!(
            "a resource map's release before the arena was opened; nothing is given back"
        ));
        return;
    };
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        trim(st, &t, at, size, kept);
        virtuals -= 1;
    } else if kept != 0 {
        breach(format_args!(
            "a map with a page count and no virtual chunk; the count is not read"
        ));
    }
    if kept != 0 && physicals != 0 {
        breach(format_args!(
            "a map with a page count and {physicals} physical chunks: the title's release walks its chunks from the \
             first to one before the last, as here"
        ));
    }
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            st.unslot(&t, at, slots_for(size), "a map's small chunk");
            add(BYTES_OUT + usize::from(gpu), held_bytes(size));
            continue;
        }
        let bytes = round64k(size);
        if st
            .unblock(
                at,
                bytes,
                if gpu { Kind::Gpu } else { Kind::Cpu },
                "a map's chunk",
            )
            .is_none()
        {
            continue;
        }
        add(BYTES_OUT + usize::from(gpu), bytes);
        t.set_used(t.used().wrapping_sub(bytes));
    }
    add(FREES, 1);
    t.repay();
}

/// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots.
fn trim(st: &mut State, t: &dyn Budget, at: usize, size: u64, kept: u16) {
    let keep = (u64::from(kept) << 12).wrapping_add(0xFFFF) & 0x1FFF_0000;
    let gone = (size.wrapping_add(4095) & !0xFFFF).wrapping_sub(keep);
    if size >= BIG {
        let Some(b) = st
            .page_of(at)
            .filter(|&p| st.address(p) == at)
            .and_then(|p| st.blocks.get(&p).copied())
        else {
            breach(format_args!(
                "a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"
            ));
            return;
        };
        if b.pages != 1 || gone != 0 {
            breach(format_args!(
                "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; the \
                 chunk is kept whole",
                b.pages
            ));
            return;
        }
        if kept & 0xF != 0 {
            st.unslot(
                t,
                at + (usize::from(kept) << 12),
                16 - u32::from(kept & 0xF),
                "a trim",
            );
        }
        return;
    }
    if gone != 0 {
        breach(format_args!(
            "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would mishandle; \
             its slots past those go back"
        ));
    }
    let n = slots_for(size);
    if u32::from(kept) < n {
        st.unslot(
            t,
            at + (usize::from(kept) << 12),
            n - u32::from(kept),
            "a trim of a small chunk",
        );
    }
}

static BREACHES: AtomicU64 = AtomicU64::new(0);

/// Something the allocator was asked that does not match what it holds.
fn breach(what: std::fmt::Arguments) {
    const SAID: u64 = 64;
    let n = BREACHES.fetch_add(1, Relaxed);
    if n < SAID {
        crate::crash::log_line(&format!(
            "streamed memory: {what} (an invariant of the allocator broken; {} so far)",
            n + 1
        ));
    }
}

// Counts since the start (said by [`report`]).
const MAPS: usize = 0;
const FREES: usize = 1;
const REFUSED_BUDGET: usize = 2;
const REFUSED_MAPS: usize = 3;
const REFUSED_ROOM: usize = 4;
const RESTED: usize = 5;
const COMMITS: usize = 6;
const IN_FLIGHT_ASKS: usize = 7;
const GIVEN_BACK: usize = 8;
/// Resource maps' bytes, by CPU and GPU chunks: handed out, then given back.
const BYTES_IN: usize = 9;
const BYTES_OUT: usize = 11;
const COUNTS: usize = 13;

static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

fn add(i: usize, n: u64) {
    TOTALS[i].fetch_add(n, Relaxed);
}

/// One line of the allocator's counts since the start, for the run's log.
pub fn report() -> Option<String> {
    if !installed() || ARENA[1].load(Relaxed) == 0 {
        return None;
    }
    let c: [u64; COUNTS] = std::array::from_fn(|i| TOTALS[i].load(Relaxed));
    let (counted, resting, small, blocks, committed, touched) =
        state().as_ref().map_or((0, 0, 0, 0, 0, 0), |s| {
            let committed: u64 = s
                .committed
                .iter()
                .map(|w| u64::from(w.count_ones()))
                .sum::<u64>()
                * PAGE as u64;
            (
                s.counted,
                s.resting.len(),
                s.small.len(),
                s.blocks.len(),
                committed,
                s.pieces_in_use(),
            )
        });
    Some(
        format!(
            "streamed memory: {} MB handed out, {} MB committed, in {touched} pieces of 4 MB ({blocks} blocks, {small} small pages), {resting} resting \
         for reads; maps \
         {} freed {}, refused {} (budget {}, room {}), rested {}, commits {}, 4 MB pieces given back {}, in-flight asks {}, breaches {}",
            counted >> 20,
            committed >> 20,
            c[MAPS],
            c[FREES],
            c[REFUSED_MAPS],
            c[REFUSED_BUDGET],
            c[REFUSED_ROOM],
            c[RESTED],
            c[COMMITS],
            c[GIVEN_BACK],
            c[IN_FLIGHT_ASKS],
            BREACHES.load(Relaxed)
        ) + &format!(
            "; maps' bytes in {} / {} MB (CPU / GPU), out {} / {} MB",
            c[BYTES_IN] >> 20,
            c[BYTES_IN + 1] >> 20,
            c[BYTES_OUT] >> 20,
            c[BYTES_OUT + 1] >> 20
        ) + &title_counts()
            + "; "
            + &crate::mips::report(),
    )
}

/// The title's own count and budget, and the pool its init asked for.
fn title_counts() -> String {
    let Some(t) = TITLE.get() else {
        return String::new();
    };
    // SAFETY: the title's counters, eight bytes each; read for a report.
    let (used, budget) = unsafe {
        (
            (t.used as *const u64).read_volatile(),
            (t.budget as *const u64).read_volatile(),
        )
    };
    format!(
        "; the title counts {} MB of {} MB (pool asked {} MB)",
        used >> 20,
        budget >> 20,
        POOL_SIZE.load(Relaxed) >> 20
    )
}

// --- Mip ranges (`crate::mips`) ---

/// The title's counters for hand-outs it counts itself: none here.
struct Uncounted;

impl Budget for Uncounted {
    fn used(&self) -> u64 {
        0
    }
    fn set_used(&self, _: u64) {}
    fn budget(&self) -> u64 {
        u64::MAX
    }
    fn lend(&self, _: u64) -> bool {
        false
    }
}

/// A range of `bytes` for the title's mip streaming, from the arena (in
/// place of its pool's `xmem_pool_reserve_q`): slots of a mip small page
/// under [`BIG`], a block of its own from it. None if the arena has no
/// room, or is not open.
pub fn mip_range(bytes: u64) -> Option<usize> {
    let mut g = state();
    let st = g.as_mut()?;
    if bytes < BIG {
        st.slots(&Uncounted, slots_for(bytes), MIP)
    } else {
        st.block(round64k(bytes), Kind::Mip)
    }
}

/// An in-place texture's range of `bytes`: its pages are committed only as
/// levels are read into it ([`mip_commit`]), as the title maps an in-place
/// texture's pages per level and counts only those.
pub fn mip_range_in_place(bytes: u64) -> Option<usize> {
    let mut g = state();
    let st = g.as_mut()?;
    if bytes < BIG {
        st.slots(&Uncounted, slots_for(bytes), MIP)
    } else {
        st.block_as(round64k(bytes), Kind::Mip, false)
    }
}

/// The range at `at` of `bytes` keeps its first `keep` bytes; the pages past
/// them go back. False where it stays as it is.
#[allow(dead_code)]
pub fn mip_range_shrink(at: usize, bytes: u64, keep: u64) -> bool {
    if bytes < BIG || keep < BIG {
        return false;
    }
    let mut g = state();
    g.as_mut()
        .is_some_and(|st| st.shorten(at, bytes, keep, Kind::Mip))
}

/// Decommits physical pages past `keep` bytes of an in-place mip range while
/// keeping its full VA range reserved and exclusive to the texture.
pub fn mip_decommit_tail(at: usize, bytes: u64, keep: u64) -> bool {
    if bytes < BIG || keep < BIG {
        return false;
    }
    let mut g = state();
    g.as_mut()
        .is_some_and(|st| st.decommit_tail(at, bytes, keep, Kind::Mip))
}

/// Commits the arena's pages under `[at, at + len)` not yet committed (a
/// level's pages, before a read writes them). False if the host refused.
pub fn mip_commit(at: usize, len: usize) -> bool {
    let mut g = state();
    let Some(st) = g.as_mut() else { return false };
    let (Some(first), Some(last)) = (st.page_of(at), st.page_of(at + len.max(1) - 1)) else {
        return false;
    };
    st.commit(first, last - first + 1, false)
}

/// VEH demand-commit handler for uncommitted pages inside the pager arena
/// (e.g. `mip_range_in_place` pages read by CPU code before `mip_commit`).
pub fn commit_fault(addr: usize) -> bool {
    if !in_arena(addr, 1) {
        return false;
    }
    let Ok(mut g) = STATE.try_lock() else {
        return false;
    };
    let Some(st) = g.as_mut() else {
        return false;
    };
    let Some(page) = st.page_of(addr) else {
        return false;
    };
    let already = (st.committed[page as usize / 64] >> (page % 64)) & 1 != 0;
    if already {
        return false;
    }
    let was = IN_FAULT.with(|f| f.replace(true));
    let done = st.commit(page, 1, false);
    IN_FAULT.with(|f| f.set(was));
    done
}

/// Gives back a range [`mip_range`] handed out for `bytes`. It rests while
/// a storage read still writes it, as the pager's own.
pub fn mip_range_back(at: usize, bytes: u64) {
    let mut g = state();
    let Some(st) = g.as_mut() else { return };
    if bytes < BIG {
        st.unslot(&Uncounted, at, slots_for(bytes), "a mip range");
    } else {
        let _ = st.unblock(at, round64k(bytes), Kind::Mip, "a mip range");
    }
}

// --- The replacements of the title's entry points ---

fn global(rva: usize) -> usize {
    BASE.load(Relaxed) + rva
}

/// In place of `xmem_pager_init(window_size, pool_size)`: the arena, of the
/// window's size (the prereserved window's, which overrides the argument
/// as in the title's code), in the title's window's address range (XMem
/// attributes 0x21), published as both windows; no pool, no queue. 0 if
/// the windows are set already, or the arena cannot be reserved.
extern "win64" fn pager_init(window_size: u64, pool_size: u64) -> u64 {
    POOL_SIZE.store(pool_size, Relaxed);
    // SAFETY: the title's globals, eight bytes each, in its mapped image.
    let read = |at: usize| unsafe { (global(at) as *const u64).read_volatile() };
    if read(WINDOW_A) != 0 {
        return 0;
    }
    let (pre, pre_size) = (read(PRERESERVED), read(PRERESERVED_SIZE));
    let size = if pre != 0 && pre_size != 0 {
        pre_size
    } else {
        window_size
    } as usize;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 4;
    // SAFETY: the layer's own XMemVirtualAlloc, as the title would call it.
    let arena = unsafe {
        crate::thunks::xmem_virtual_alloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE,
            0x21,
            PAGE_READWRITE,
        )
    };
    if arena.is_null() {
        say(&format!(
            "the arena of {size:#x} bytes could not be reserved; the pager's windows stay unset"
        ));
        return 0;
    }
    open(arena as usize, size);
    // SAFETY: the title's globals, as above; no title thread reads them
    // before the init returns.
    unsafe {
        (global(WINDOW_SIZE) as *mut u64).write_volatile(size as u64);
        (global(WINDOW_B) as *mut u64).write_volatile(arena as u64);
        (global(WINDOW_A) as *mut u64).write_volatile(arena as u64);
    }
    1
}

extern "win64" fn pager_alloc_map(_cmds: usize, map: *mut u8) -> u64 {
    // SAFETY: the title's resource map, alive for the call.
    u64::from(unsafe { alloc_map(map) })
}

extern "win64" fn pager_free_map(_cmds: usize, map: *mut u8) {
    // SAFETY: as above.
    unsafe { free_map(map) }
}

/// No span of pool pages: every read names its destination by address.
extern "win64" fn pager_span_encode(_address: u64, _size: u64) -> u64 {
    0
}

/// See [`WRITEBACK`]: nothing to do on the host.
const RET: [u8; 7] = [0xC3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90];

/// In place of `xmem_readback_item_alloc_dest_q(item)`: sizes the item and says
/// where the CPU reads the texture, as the title's does, with the copy made
/// whenever `tex_readback_copy_wanted_q` says so (the title's test that window
/// A is not window B is gone: they are one now), and the texture's address
/// taken as it is.
///
/// The item: +8 its descriptor (width +8, height +0xA, depth +0xC,
/// dimension +0xE, format +0xF), +0x18 the CPU's source, +0x24 the size,
/// +0x30 the texture, +0x38 the getter, +0x40 the mip, +0x48 the kind,
/// +0x50 the copy's destination, +0x58 the row pitch. The texture: +8 the
/// count, +0xC the stride (low 12 bits), +0xE the bind flags, +0x10 the
/// memory flags, +0x18 the memory, +0x20 the resource, +0x30 the attribute
/// list, +0x38 its descriptor, whose byte +0xC (+0x44) holds the flags.
extern "win64" fn readback_dest(item: *mut u8) -> u64 {
    let at = global;
    // SAFETY: the title's functions at their offsets in this build, with the signatures read in
    // their disassembly.
    let (substitute, blocks, bits, getter, set_getter, copy_wanted, new16, plain_size) = unsafe {
        (
            std::mem::transmute::<usize, extern "win64" fn(u32) -> u32>(at(RB_SUBSTITUTE)),
            std::mem::transmute::<usize, extern "win64" fn(u32, u32, u32) -> u32>(at(RB_BLOCKS)),
            std::mem::transmute::<usize, extern "win64" fn(u32) -> u32>(at(RB_BITS)),
            std::mem::transmute::<usize, extern "win64" fn(*mut u8) -> usize>(at(RB_GETTER)),
            std::mem::transmute::<usize, extern "win64" fn(*mut u8, usize)>(at(RB_SET_GETTER)),
            std::mem::transmute::<usize, extern "win64" fn(usize, u8) -> u64>(at(RB_COPY_WANTED)),
            std::mem::transmute::<usize, extern "win64" fn(u64) -> u64>(at(RB_NEW16)),
            std::mem::transmute::<usize, extern "win64" fn(*mut u8) -> u32>(at(RB_PLAIN_SIZE)),
        )
    };
    // SAFETY: the item the title passed and its texture, alive for the call.
    unsafe {
        let mut format = u32::from(item.add(0xF).read());
        if (format <= 0x37 && (0x0080_0100_0010_0000u64 >> format) & 1 != 0) || format == 0x76 {
            format = substitute(format);
            item.add(0xF).write(format as u8);
        }
        let texture = item.add(0x30).cast::<*mut u8>().read_unaligned();
        let bc = (format.wrapping_sub(0x46) as u8) < 0xF
            || (format.wrapping_sub(0x5E) as u8) < 6
            || (format.wrapping_sub(0x79) as u8) < 4;
        let shift = u32::from(bc) * 2;
        let width = blocks(
            u32::from(item.add(8).cast::<u16>().read_unaligned()),
            format,
            0,
        );
        let height = blocks(
            u32::from(item.add(0xA).cast::<u16>().read_unaligned()),
            format,
            0,
        );
        let row = (bits(format).wrapping_mul(width) >> ((shift ^ 3) & 31)).wrapping_add(0xFF)
            & 0xFFFF_FF00;
        let pitch = if row >= 0x101 { row } else { 0x100 };
        item.add(0x58).cast::<u32>().write_unaligned(pitch);
        let depth = if item.add(0xE).read() == 3 {
            u32::from(item.add(0xC).cast::<u16>().read_unaligned())
        } else {
            1
        };
        item.add(0x24)
            .cast::<u32>()
            .write_unaligned(depth.wrapping_mul(height).wrapping_mul(pitch >> shift));
        item.add(0x50).cast::<u64>().write_unaligned(0);
        let mut block = [0u64; 4];
        let b = block.as_mut_ptr().cast::<u8>();
        b.cast::<u64>()
            .write_unaligned(texture.add(0x38).cast::<u64>().read_unaligned());
        b.add(6)
            .cast::<u64>()
            .write_unaligned(texture.add(0x3E).cast::<u64>().read_unaligned());
        b.add(0xE).write(texture.add(0x10).read() & 3);
        b.add(0x10)
            .cast::<u64>()
            .write_unaligned(item.add(0x40).cast::<u64>().read_unaligned());
        b.add(0x18)
            .cast::<u32>()
            .write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
        b.add(0x1C).write(item.add(0x48).read());
        set_getter(item, getter(b));
        let mut memory = texture.add(0x18).cast::<u64>().read_unaligned();
        if memory == 0 {
            // The resource's GPU address (its vtable's +88).
            let resource = texture.add(0x20).cast::<*mut usize>().read_unaligned();
            let vtable = resource.read() as *const usize;
            let gpu_address: extern "win64" fn(*mut usize) -> u64 =
                std::mem::transmute(vtable.add(11).read());
            memory = gpu_address(resource);
        }
        let bytes = u32::from(texture.add(0xC).cast::<u16>().read_unaligned() & 0xFFF)
            .wrapping_mul(texture.add(8).cast::<u32>().read_unaligned());
        if copy_wanted(
            texture.add(0x30).cast::<usize>().read_unaligned(),
            texture.add(0x44).read(),
        ) != 0
        {
            memory = new16(u64::from(bytes));
            item.add(0x50).cast::<u64>().write_unaligned(memory);
        }
        item.add(0x18).cast::<u64>().write_unaligned(memory);
        let size = if bytes != 0 {
            bytes
        } else {
            plain_size(item.add(8))
        };
        item.add(0x24).cast::<u32>().write_unaligned(size);
        u64::from(size)
    }
}

/// `mov rax, to; jmp rax; nop`: rax is free at a function's entry.
fn entry_jump(to: usize) -> [u8; 13] {
    let mut code = [0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0, 0x90];
    code[2..10].copy_from_slice(&(to as u64).to_le_bytes());
    code
}

fn pager_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| v.trim() == "0")
}

/// Replaces the streaming pager's entry points in the image at `base` with
/// the layer's allocator. All or none: every entry is compared before the
/// first is written, and one that cannot be written undoes the others.
pub fn hook(base: usize, size: usize) {
    // The title's pool page table is not created by the replacement pager.
    // Its mip memory functions must therefore be replaced in the same transaction.
    if !pager_enabled(crate::envx::var("STRATA_PAGER").ok().as_deref()) {
        return;
    }
    let mut entries: Vec<(Entry, Vec<u8>)> = vec![
        (INIT, entry_jump(pager_init as *const () as usize).to_vec()),
        (
            ALLOC_MAP,
            entry_jump(pager_alloc_map as *const () as usize).to_vec(),
        ),
        (
            FREE_MAP,
            entry_jump(pager_free_map as *const () as usize).to_vec(),
        ),
        (
            SPAN_ENCODE,
            entry_jump(pager_span_encode as *const () as usize).to_vec(),
        ),
        (
            READBACK_DEST,
            entry_jump(readback_dest as *const () as usize).to_vec(),
        ),
        (WRITEBACK, RET.to_vec()),
    ];
    // The title's mip streaming takes its ranges from the pool the pager's
    // init builds: with the arena, its functions that name memory are
    // replaced too (`crate::mips`), all of them or none of anything.
    for m in crate::mips::replacements() {
        entries.push((
            Entry {
                name: m.name,
                rva: m.rva,
                entry: m.entry,
            },
            entry_jump(m.with).to_vec(),
        ));
    }
    let mut stock = Vec::with_capacity(entries.len());
    for (e, new) in &entries {
        if e.rva + new.len().max(e.entry.len()) > size {
            say(&format!(
                "{} lies outside the image; the title's own pager is left",
                e.name
            ));
            return;
        }
        // SAFETY: inside the mapped image (checked above).
        let here = unsafe { std::slice::from_raw_parts((base + e.rva) as *const u8, new.len()) };
        if !here.starts_with(e.entry) {
            say(&format!(
                "{} at title+{:#x} is not the known build's code; the title's own pager is left",
                e.name, e.rva
            ));
            return;
        }
        stock.push(here.to_vec());
    }
    let _ = TITLE.set(Title {
        lock: base + LOCK,
        lock_fn: base + LOCK_FN,
        unlock_fn: base + UNLOCK_FN,
        used: base + USED,
        budget: base + BUDGET,
        starved: base + STARVED,
        peak: base + PEAK,
        categories: base + CATEGORY_BUDGETS,
        pause: base + PAUSE,
    });
    let asked = crate::envx::var("STRATA_STREAM_BUDGET_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb != 0)
        .map(|mb| mb << 20);
    install(
        *TITLE.get().expect("set above"),
        crate::dstorage::destination_in_flight,
        asked,
    );
    BASE.store(base, Relaxed);
    crate::mips::set_base(base);
    let mut placed = 0;
    for ((e, new), old) in entries.iter().zip(&stock) {
        // SAFETY: the bytes compared above, in the mapped image; no title
        // code has run yet.
        let ok = unsafe { crate::patch::write_code((base + e.rva) as *mut u8, old, new) }
            == crate::patch::PatchResult::Applied;
        if !ok {
            for ((e, new), old) in entries.iter().zip(&stock).take(placed) {
                // SAFETY: as above: our own bytes, written just now.
                unsafe { crate::patch::write_code((base + e.rva) as *mut u8, new, old) };
            }
            say(&format!(
                "{} could not be written; the title's own pager is left whole",
                e.name
            ));
            return;
        }
        placed += 1;
    }
    INSTALLED.store(true, Relaxed);
    say(
        "the title's pager and mip streaming's memory functions are replaced by the layer's allocator (\
         pager and mips; reads in flight hold their blocks)",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_stays_within_the_free_memory_of_the_pc() {
        const MB: u64 = 1 << 20;
        let full = 3977 * MB;
        let held = |want: u64, now: u64, pool: u64, free: u64| {
            within_free(want * MB, now * MB, full, pool * MB, free * MB) / MB
        };
        // Plenty free: as wanted.
        assert_eq!(held(3977, 3977, 2400, 9000), 3977);
        assert_eq!(held(3100, 3000, 2400, 9000), 3100);
        // Run G314 before its last area: room for 1 GB more, not for 1.5.
        assert_eq!(held(3977, 3977, 2376, 3072), 3400);
        // Past the kept memory: under what the pool holds.
        assert_eq!(held(3977, 3977, 3551, 1230), 2733);
        // Never under half of the title's own.
        assert_eq!(held(3977, 3977, 2100, 300), 1988);
        // Growing stops at the memory there is, and is no cut.
        assert_eq!(held(3128, 3000, 2400, 2700), 3052);
        assert_eq!(held(3128, 3000, 2400, 2500), 3000);
        // A small step waits.
        assert_eq!(held(3000, 3000, 2400, 2608), 3000);
        // A cut wanted for the card stands where it is the lower.
        assert_eq!(held(2500, 3000, 2400, 3000), 2500);
    }

    #[test]
    fn pager_defaults_on_and_zero_opts_out() {
        assert!(pager_enabled(None));
        assert!(pager_enabled(Some("1")));
        assert!(!pager_enabled(Some("0")));
        assert!(!pager_enabled(Some(" 0 ")));
    }

    /// Run G270's figures: the heap of 15,578 MB kept under 14,042.
    #[test]
    fn the_streaming_budget_follows_the_memory_left() {
        const MB: u64 = 1 << 20;
        let after = |used: u64, now: u64, pool: u64, secs: Option<u64>| {
            wanted(
                14_042 * MB,
                15_066 * MB,
                used * MB,
                now * MB,
                3977 * MB,
                pool * MB,
                secs.map(std::time::Duration::from_secs),
            ) / MB
        };
        let next = |used, now, pool| after(used, now, pool, None);
        assert_eq!(next(12_441, 3977, 2500), 3977);
        assert_eq!(next(14_924, 3977, 3285), 2773, "512 MB at a time");
        assert_eq!(next(14_142, 3977, 3285), 3185);
        assert_eq!(next(15_578, 2100, 2000), 1988, "half at least");
        assert_eq!(next(13_800, 2773, 2700), 2773, "near it: left alone");
        assert_eq!(next(13_000, 2773, 2700), 2901);
        assert_eq!(next(13_000, 2773, 1000), 2901, "room is given back");
        // Run G286: the pool had not come down to the last cut yet.
        assert_eq!(after(14_331, 3152, 3568, Some(5)), 3152, "waits");
        assert_eq!(after(14_331, 3152, 3568, Some(31)), 2863, "not for ever");
        assert_eq!(after(15_200, 3152, 3568, Some(5)), 2640, "nearly full");
        assert_eq!(after(14_331, 3152, 3152, Some(5)), 2863, "it came down");
        assert_eq!(after(13_000, 2773, 2700, Some(5)), 2773, "just cut");
    }

    #[test]
    fn an_import_chunk_left_unused_goes_back_to_the_system() {
        struct Counting(std::sync::Arc<Mutex<Vec<(usize, usize)>>>);
        impl Host for Counting {
            fn commit(&mut self, _: usize, _: usize) -> bool {
                true
            }
            fn decommit(&mut self, at: usize, len: usize) -> bool {
                self.0.lock().unwrap().push((at, len));
                true
            }
            fn renewed(&mut self, _: usize, _: usize) {}
        }
        let back = std::sync::Arc::new(Mutex::new(Vec::new()));
        let base = 0x1_0000_0000;
        let mut st = State::with_host(base, 256, Box::new(Counting(back.clone())), None);
        let kept = st.block(MIB, Kind::Mip).unwrap();
        let gone = st.block(4 * MIB, Kind::Mip).unwrap();
        assert_eq!((kept, gone), (base, base + (4 << 20)));
        st.unblock(gone, 4 * MIB, Kind::Mip, "test").unwrap();
        let start = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let after = |s| start + std::time::Duration::from_secs(s);
        st.trim(after(0));
        st.trim(after(9));
        assert!(back.lock().unwrap().is_empty(), "too soon");
        st.trim(after(12));
        assert_eq!(*back.lock().unwrap(), [(gone, 4 << 20)]);
        st.trim(after(30));
        assert_eq!(back.lock().unwrap().len(), 1, "once, and never a used one");
        // Handed out again, it is committed again.
        assert!(st.block(4 * MIB, Kind::Mip).is_some());
        assert_ne!(st.committed[1], 0);
    }

    #[test]
    fn a_chunk_given_back_waits_for_its_import_to_go() {
        struct Slow(std::sync::Arc<std::sync::atomic::AtomicBool>);
        impl Host for Slow {
            fn commit(&mut self, _: usize, _: usize) -> bool {
                true
            }
            fn decommit(&mut self, _: usize, _: usize) -> bool {
                true
            }
            fn gone(&self, _: usize) -> bool {
                self.0.load(Relaxed)
            }
            fn renewed(&mut self, _: usize, _: usize) {}
        }
        let gone = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut st = State::with_host(0x1_0000_0000, 192, Box::new(Slow(gone.clone())), None);
        let all: Vec<usize> = (0..3)
            .map(|_| st.block(4 * MIB, Kind::Mip).unwrap())
            .collect();
        assert!(st.block(4 * MIB, Kind::Mip).is_none());
        st.unblock(all[1], 4 * MIB, Kind::Mip, "test").unwrap();
        let start = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let after = |s| start + std::time::Duration::from_secs(s);
        st.trim(after(0));
        st.trim(after(12));
        assert_eq!(st.leaving, [64]);
        assert!(st.block(4 * MIB, Kind::Mip).is_none(), "still imported");
        st.trim(after(15));
        assert_eq!(st.leaving, [64]);
        gone.store(true, Relaxed);
        st.trim(after(18));
        assert_eq!(st.block(4 * MIB, Kind::Mip), Some(all[1]));
    }

    #[test]
    fn the_pages_past_a_block_serve_others() {
        let host = || {
            Box::new(Fake {
                commits: Default::default(),
            })
        };
        let base = 0x1_0000_0000;
        let mut st = State::with_host(base, 256, host(), None);
        // 17 pages come from a block of 32; the 15 after them are free.
        let a = st.block(17 * PAGE as u64, Kind::Mip).unwrap();
        let b = st.block(8 * PAGE as u64, Kind::Mip).unwrap();
        let c = st.block(PAGE as u64, Kind::Gpu).unwrap();
        assert_eq!((a, b, c), (base, base + 24 * PAGE, base + 17 * PAGE));
        assert_eq!(st.pieces_in_use(), 1);
        st.unblock(a, 17 * PAGE as u64, Kind::Mip, "test").unwrap();
        // Only its own pages came back.
        assert!(!st.buddy.take_at(17, 0) && !st.buddy.take_at(24, 3));
        st.unblock(b, 8 * PAGE as u64, Kind::Mip, "test").unwrap();
        st.unblock(c, PAGE as u64, Kind::Gpu, "test").unwrap();
        assert!(st.buddy.take_at(0, 8), "whole again");
    }

    /// Hand-outs of mixed sizes, in and out: none overlaps another, and all
    /// of it joins again.
    #[test]
    fn blocks_of_any_size_never_overlap() {
        let base = 0x1_0000_0000usize;
        let mut st = State::with_host(
            base,
            4096,
            Box::new(Fake {
                commits: Default::default(),
            }),
            None,
        );
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut live: Vec<(usize, u64)> = Vec::new();
        let mut owner = vec![false; 4096];
        for _ in 0..20_000 {
            if live.len() < 60 || next() % 2 == 0 {
                let bytes = u64::from(next() % 40 + 1) * PAGE as u64;
                let Some(at) = st.block_as(bytes, Kind::Mip, false) else {
                    continue;
                };
                for p in 0..bytes as usize / PAGE {
                    let o = &mut owner[(at - base) / PAGE + p];
                    assert!(!*o, "handed out twice");
                    *o = true;
                }
                live.push((at, bytes));
            } else if next() % 3 == 0 {
                // Keeps its first pages.
                let i = next() as usize % live.len();
                let (at, bytes) = live[i];
                let keep = u64::from(next()) % bytes + 1;
                let kept = round64k(keep);
                assert_eq!(st.shorten(at, bytes, keep, Kind::Mip), kept < bytes);
                assert!(!st.shorten(at + PAGE, bytes, keep, Kind::Mip));
                owner[(at - base) / PAGE..][kept as usize / PAGE..bytes as usize / PAGE]
                    .fill(false);
                live[i].1 = kept;
            } else {
                let (at, bytes) = live.swap_remove(next() as usize % live.len());
                st.unblock(at, bytes, Kind::Mip, "test").unwrap();
                owner[(at - base) / PAGE..][..bytes as usize / PAGE].fill(false);
            }
        }
        for (at, bytes) in live {
            st.unblock(at, bytes, Kind::Mip, "test").unwrap();
        }
        assert_eq!(st.counted, 0);
        assert!(st.buddy.take_at(0, 12.min(MAX_ORDER)));
    }

    #[test]
    fn a_free_block_is_taken_out_of_a_larger_one() {
        let mut b = Buddy::new(256);
        assert!(b.take_at(64, 6));
        assert!(!b.take_at(64, 6));
        assert!(!b.take_at(0, 7), "half of it is taken");
        assert!(b.take_at(0, 6) && b.take_at(128, 7));
        for (page, order) in [(0, 6), (64, 6), (128, 7)] {
            b.give(page, order);
        }
        assert!(b.take_at(0, 8), "joined again");
    }

    const MIB: u64 = 1 << 20;

    struct Fake {
        commits: std::sync::Arc<Mutex<Vec<(usize, usize)>>>,
    }

    impl Host for Fake {
        fn commit(&mut self, at: usize, len: usize) -> bool {
            self.commits.lock().unwrap().push((at, len));
            true
        }
        fn renewed(&mut self, _: usize, _: usize) {}
    }

    #[test]
    fn what_the_title_gives_back_is_reported_freed() {
        struct Frees(std::sync::Arc<Mutex<Vec<(usize, usize)>>>);
        impl Host for Frees {
            fn commit(&mut self, _: usize, _: usize) -> bool {
                true
            }
            fn renewed(&mut self, _: usize, _: usize) {}
            fn freed(&mut self, at: usize, len: usize) {
                self.0.lock().unwrap().push((at, len));
            }
        }
        let freed = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut st = State::with_host(0x48_0000_0000, 256, Box::new(Frees(freed.clone())), None);
        let t = Plain {
            used: std::cell::Cell::new(0),
            budget: u64::MAX,
        };
        // Two slots of a page that stays in use, then a whole block.
        let _kept = st.slots(&t, 1, CPU).unwrap();
        let slots = st.slots(&t, 2, CPU).unwrap();
        st.unslot(&t, slots, 2, "test");
        let block = st.block(4 * PAGE as u64, Kind::Gpu).unwrap();
        assert!(
            st.unblock(block, 4 * PAGE as u64, Kind::Gpu, "test")
                .is_some()
        );
        assert_eq!(
            *freed.lock().unwrap(),
            [(slots, 2 * SLOT), (block, 4 * PAGE)]
        );
    }

    struct Plain {
        used: std::cell::Cell<u64>,
        budget: u64,
    }

    impl Budget for Plain {
        fn used(&self) -> u64 {
            self.used.get()
        }
        fn set_used(&self, v: u64) {
            self.used.set(v)
        }
        fn budget(&self) -> u64 {
            self.budget
        }
        fn lend(&self, _: u64) -> bool {
            false
        }
    }

    fn state(pages: u32) -> (State, std::sync::Arc<Mutex<Vec<(usize, usize)>>>) {
        state_with(pages, None)
    }

    fn state_with(
        pages: u32,
        in_flight: Option<fn(usize, usize) -> bool>,
    ) -> (State, std::sync::Arc<Mutex<Vec<(usize, usize)>>>) {
        let commits = std::sync::Arc::new(Mutex::new(Vec::new()));
        (
            State::with_host(
                0x1_0000_0000,
                pages,
                Box::new(Fake {
                    commits: commits.clone(),
                }),
                in_flight,
            ),
            commits,
        )
    }

    #[test]
    fn blocks_are_aligned_to_their_size_and_never_overlap() {
        let (mut st, _) = state(64);
        let a = st.block(round64k(70_000), Kind::Gpu).unwrap();
        let b = st.block(round64k(300_000), Kind::Gpu).unwrap();
        let c = st.block(round64k(70_000), Kind::Cpu).unwrap();
        assert_eq!((a - st.base) % (2 * PAGE), 0);
        assert_eq!((b - st.base) % (8 * PAGE), 0);
        for (x, xl, y, yl) in [
            (a, 2 * PAGE, b, 8 * PAGE),
            (a, 2 * PAGE, c, 2 * PAGE),
            (b, 8 * PAGE, c, 2 * PAGE),
        ] {
            assert!(x + xl <= y || y + yl <= x, "{x:#x} and {y:#x} overlap");
        }
        assert!(st.unblock(a, round64k(70_000), Kind::Gpu, "test").is_some());
        assert_eq!(
            st.block(round64k(70_000), Kind::Gpu),
            Some(a),
            "the lowest free block is taken again"
        );
    }

    #[test]
    fn pages_are_committed_once() {
        let (mut st, commits) = state(16);
        let a = st.block(round64k(200_000), Kind::Gpu).unwrap();
        st.unblock(a, round64k(200_000), Kind::Gpu, "test").unwrap();
        let b = st.block(round64k(200_000), Kind::Gpu).unwrap();
        assert_eq!(a, b);
        assert_eq!(
            commits.lock().unwrap().len(),
            1,
            "a page handed out again is already committed"
        );
    }

    #[test]
    fn small_chunks_share_pages_by_class_and_empty_pages_go_back() {
        let (mut st, _) = state(16);
        let t = Plain {
            used: 0.into(),
            budget: 64 * MIB,
        };
        let a = st.slots(&t, 2, GPU).unwrap();
        let b = st.slots(&t, 3, GPU).unwrap();
        let c = st.slots(&t, 1, CPU).unwrap();
        assert_eq!(b, a + 2 * SLOT, "the next free slots of the same page");
        assert_ne!(
            c & !(PAGE - 1),
            a & !(PAGE - 1),
            "CPU and GPU chunks never share a page"
        );
        assert_eq!(t.used(), 2 * PAGE as u64);
        st.unslot(&t, a, 2, "test");
        st.unslot(&t, b, 3, "test");
        assert_eq!(t.used(), PAGE as u64);
        assert!(!st.small.contains_key(&st.page_of(a).unwrap()));
    }

    #[test]
    fn a_slot_released_while_a_read_writes_it_is_not_handed_out_again() {
        // The run 236 crash: slots of a small page handed out again while a
        // read for their previous owner was still landing.
        static BUSY: AtomicBool = AtomicBool::new(true);
        static AT: AtomicUsize = AtomicUsize::new(0);
        fn in_flight(at: usize, len: usize) -> bool {
            let busy = AT.load(Relaxed);
            BUSY.load(Relaxed) && busy >= at && busy < at + len
        }
        let (mut st, _) = state_with(16, Some(in_flight));
        let t = Plain {
            used: 0.into(),
            budget: 64 * MIB,
        };
        let a = st.slots(&t, 16, GPU).unwrap();
        AT.store(a + 6 * SLOT, Relaxed);
        st.unslot(&t, a, 16, "test");
        assert_eq!(
            st.resting.len(),
            1,
            "the page rests while the read writes it"
        );
        let b = st.slots(&t, 16, GPU).unwrap();
        assert_ne!(b, a, "a resting page is not handed out");
        BUSY.store(false, Relaxed);
        st.unslot(&t, b, 16, "test");
        let c = st.slots(&t, 16, GPU).unwrap();
        assert_eq!(c, a, "once the read is done the page is free again");
        assert!(st.resting.is_empty());
    }

    #[test]
    fn memory_the_gpu_may_still_write_is_not_handed_out_again() {
        // The G285 crash: a texture's last level landed on the object loaded
        // into its page.
        static OVER: AtomicBool = AtomicBool::new(false);
        let (mut st, _) = state_with(4, None);
        st.fence = || Held::Until(&OVER);
        let t = Plain {
            used: 0.into(),
            budget: 64 * MIB,
        };
        let page = st.slots(&t, 16, GPU).unwrap();
        let slot = page + 6 * SLOT;
        st.unslot(&t, slot, 1, "test");
        let other = st.slots(&t, 1, GPU).unwrap();
        assert_ne!(other, slot, "a slot");
        let a = st.block(round64k(65_536), Kind::Gpu).unwrap();
        st.unblock(a, round64k(65_536), Kind::Gpu, "test").unwrap();
        let b = st.block(round64k(65_536), Kind::Cpu).unwrap();
        assert_ne!(b, a, "a block");
        // Not even when nothing else is left.
        assert_eq!(st.block(round64k(65_536), Kind::Cpu), None);
        OVER.store(true, Relaxed);
        assert_eq!(st.block(round64k(65_536), Kind::Cpu), Some(a));
        assert_eq!(st.slots(&t, 1, GPU), Some(slot));
    }

    #[test]
    fn partial_page_skips_a_busy_freed_slot_until_the_read_finishes() {
        static BUSY: AtomicBool = AtomicBool::new(true);
        static AT: AtomicUsize = AtomicUsize::new(0);
        fn in_flight(at: usize, len: usize) -> bool {
            let busy = AT.load(Relaxed);
            BUSY.load(Relaxed) && busy >= at && busy < at + len
        }
        let (mut st, _) = state_with(2, Some(in_flight));
        let t = Plain {
            used: 0.into(),
            budget: 64 * MIB,
        };
        let page = st.slots(&t, 16, GPU).unwrap();
        let slot = page + 6 * SLOT;
        AT.store(slot, Relaxed);
        st.unslot(&t, slot, 1, "test");
        let other = st.slots(&t, 1, GPU).unwrap();
        assert_ne!(
            other, slot,
            "slot 6 remains busy while its neighbor is live"
        );
        BUSY.store(false, Relaxed);
        assert_eq!(
            st.slots(&t, 1, GPU),
            Some(slot),
            "slot 6 becomes reusable after landing"
        );
    }

    #[test]
    fn a_release_that_matches_nothing_is_refused() {
        let (mut st, _) = state(16);
        let a = st.block(round64k(100_000), Kind::Gpu).unwrap();
        assert!(
            st.unblock(a, round64k(100_000), Kind::Cpu, "test")
                .is_none()
        );
        assert!(
            st.unblock(a + PAGE, round64k(100_000), Kind::Gpu, "test")
                .is_none()
        );
        assert!(
            st.unblock(a, round64k(100_000), Kind::Gpu, "test")
                .is_some()
        );
        assert!(
            st.unblock(a, round64k(100_000), Kind::Gpu, "test")
                .is_none(),
            "not twice"
        );
    }

    #[test]
    fn scale_category_budgets_protects_non_texture_categories() {
        let own_pool = 6236 * MIB;
        let own = [5200, 260, 180, 120, 90, 80, 70, 60, 50, 40].map(|m| m * MIB);
        assert_eq!(scale_category_budgets(own_pool, own_pool, own), own);
        let scaled = scale_category_budgets(own_pool, 2485 * MIB, own);
        for i in 0..CATEGORIES {
            assert_eq!(scaled[i] & 0xFFFF, 0);
            assert!(scaled[i] <= own[i]);
            if i >= 1 {
                assert!(scaled[i] >= ((u128::from(own[i]) * 85 / 100) as u64) & !0xFFFF);
            }
        }
    }

    #[test]
    fn loans_and_repayment() {
        assert_eq!(
            loan(2000 * MIB, 4 * MIB, 2000 * MIB, 3977 * MIB),
            Some(2068 * MIB)
        );
        assert_eq!(
            loan(3950 * MIB, 4 * MIB, 3950 * MIB, 3977 * MIB),
            Some(3977 * MIB)
        );
        assert_eq!(loan(3975 * MIB, 4 * MIB, 3975 * MIB, 3977 * MIB), None);
        assert_eq!(loan(u64::MAX, 1, 0, u64::MAX), None);
        assert_eq!(loan_ceiling(2000 * MIB, 3977 * MIB, u64::MAX), 3977 * MIB);
        assert_eq!(repaid(3000 * MIB, 2000 * MIB, 2500 * MIB), 2500 * MIB);
        assert_eq!(repaid(3000 * MIB, 2000 * MIB, 1800 * MIB), 2000 * MIB);
        assert_eq!(repaid(2000 * MIB, 2000 * MIB, 2600 * MIB), 2000 * MIB);
    }

    #[test]
    fn entry_jump_is_mov_rax_jmp_rax() {
        let j = entry_jump(0x1122_3344_5566_7788);
        assert_eq!(&j[..2], &[0x48, 0xb8]);
        assert_eq!(&j[10..], &[0xff, 0xe0, 0x90]);
    }

    /// Run G261: a block given back with 24 KiB of it read-only was zeroed
    /// for its next owner, and the title went down with it.
    #[cfg(windows)]
    #[test]
    fn memory_given_back_read_only_is_writable_for_its_next_owner() {
        const RESERVE_COMMIT: u32 = 0x3000;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualProtect(at: *mut u8, len: usize, new: u32, old: *mut u32) -> i32;
        }
        let len = 2 * PAGE;
        // SAFETY: a new allocation, written inside its bounds.
        unsafe {
            let at = crate::thunks::xmem_virtual_alloc(
                std::ptr::null_mut(),
                len,
                RESERVE_COMMIT,
                0x21,
                4,
            )
            .cast::<u8>();
            assert!(!at.is_null());
            at.write_bytes(7, len);
            let mut old = 0;
            assert_ne!(VirtualProtect(at.add(PAGE), 0x6000, 2, &mut old), 0);
            Strata.zero(at as usize, len);
            assert!((0..len).all(|i| at.add(i).read() == 0));
            at.add(PAGE).write(1);
        }
    }
}
