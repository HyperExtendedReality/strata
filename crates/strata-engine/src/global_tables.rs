//! One thread at a time rewrites a shared table of views.
//! GPL-3.0-or-later.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const RETAIL_BUILD: &str = crate::RETAIL_BUILD;

/// The two functions that bind a global block's shared table, as they
/// were; where the title's byte per block is and how many blocks there are
/// (no blocks until both binds are hooked); rewrites that took the writer
/// lock, and those of them that found another rewrite holding it.
static GLOBAL_TABLE_BINDS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_WRITTEN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// One reader/writer lock per global block (retail has 62), paired with an
/// even/odd rewrite sequence counter on the same cache line so already-written
/// blocks take a shared-state load path with zero RMW cache-line bouncing across
/// recording workers.
#[repr(align(64))]
struct BlockGate {
    lock: std::sync::RwLock<()>,
    seq: AtomicU64,
}

/// Marks a stripe's rewrite sequence odd for the duration of an exclusive bind
/// and publishes the next even generation on drop (including unwinds).
struct SeqGuard<'a>(&'a AtomicU64, u64);

impl<'a> SeqGuard<'a> {
    #[inline]
    fn enter(seq: &'a AtomicU64) -> Self {
        // Only the exclusive writer mutates `seq`; `SeqCst` orders the odd
        // marker before any non-atomic title write to `written` or the table.
        let prev = seq.fetch_add(1, Ordering::SeqCst);
        Self(seq, prev.wrapping_add(2))
    }
}

impl Drop for SeqGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(self.1, Ordering::Release);
    }
}

/// Per-block bind gate.
///
/// A bind whose block's byte is set takes a seqlock-validated fast path when no
/// rewrite is active (falling back to the block's read lock if a rewrite is in
/// progress), so binds of hot blocks across recording workers do not bounce the
/// `SRWLock` cache line on every draw. A rewrite holds the outer `writer` (one
/// rewrite at a time, and the only holder of the deferred lists' table locks,
/// `|| ()`) and its block's write lock: a bind of that block
/// waits for the rewrite to finish instead of reading a half-written table (the
/// one-frame A-pose of 0.4.0's sharded lock). A nested bind (a setter binding
/// another block) takes that block's write lock without the writer, and never
/// gives up a lock to go on unsynchronized.
struct GlobalTableGate {
    // A setter can bind other blocks and acquire several thin-list table
    // locks in arbitrary order. Only one outer rewrite may do that at once.
    writer: std::sync::Mutex<()>,
    blocks: [BlockGate; 64],
}

static GLOBAL_TABLE_GATE: GlobalTableGate = GlobalTableGate::new();
thread_local! {
    /// Stripes this setter already holds exclusively, including its parents.
    static GLOBAL_TABLE_INSIDE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl GlobalTableGate {
    const fn new() -> Self {
        Self {
            writer: std::sync::Mutex::new(()),
            blocks: [const {
                BlockGate {
                    lock: std::sync::RwLock::new(()),
                    seq: AtomicU64::new(0),
                }
            }; 64],
        }
    }

    /// Binds through `stripe`'s gate: `written` is the block's byte, `drain`
    /// opens the deferred lists' table ownership for an outer rewrite, and
    /// `bind` is the title's function.
    #[inline]
    fn bind<D, R>(
        &self,
        stripe: usize,
        written: impl Fn() -> bool,
        drain: impl FnOnce() -> D,
        bind: impl FnOnce() -> R,
    ) -> R {
        let stripe = stripe % self.blocks.len();
        let gate = &self.blocks[stripe];
        let bit = 1u64 << stripe;
        let inside = GLOBAL_TABLE_INSIDE.get();
        if inside & bit != 0 {
            return bind();
        }
        // Fast path: if no writer is active (`seq` even) and `written()` is set,
        // confirm `seq` stayed unchanged after `written()` before running the
        // address-only bind. This avoids `AcquireSRWLockShared` /
        // `ReleaseSRWLockShared` RMW contention across recording workers while
        // still falling back to `gate.lock.read()` whenever a rewrite sets
        // `written()` mid-rewrite (before table entries are complete).
        let s1 = gate.seq.load(Ordering::Acquire);
        if s1 & 1 == 0 && written() {
            std::sync::atomic::fence(Ordering::Acquire);
            if gate.seq.load(Ordering::Acquire) == s1 {
                return bind();
            }
        }
        // Slow probe: wait out any active writer under the block's read lock.
        // Never cache a positive result across calls: the same byte is reused
        // every frame. Once set it stays set until the title drains recording,
        // so the address-only bind itself needs neither lock.
        let probe = gate.lock.read().unwrap_or_else(|e| e.into_inner());
        let ready = written();
        drop(probe);
        if ready {
            return bind();
        }

        // Never wait for the writer while holding a stripe: the current
        // setter may need that stripe recursively. Recheck under the writer
        // before draining, and release it before a losing caller binds.
        // The probe and shared counters only feed the debug wait report.
        let report = false;
        let writer = (inside == 0).then(|| {
            if report {
                match self.writer.try_lock() {
                    Ok(held) => return held,
                    Err(std::sync::TryLockError::Poisoned(e)) => return e.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => global_table_waited(),
                }
            }
            self.writer.lock().unwrap_or_else(|e| e.into_inner())
        });
        if written() {
            drop(writer);
            return bind();
        }
        if report {
            GLOBAL_TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
        let exclusive = gate.lock.write().unwrap_or_else(|e| e.into_inner());
        let _seq = SeqGuard::enter(&gate.seq);
        let drained = writer.as_ref().map(|_| drain());
        struct InsideGuard(u64);
        impl Drop for InsideGuard {
            #[inline]
            fn drop(&mut self) {
                GLOBAL_TABLE_INSIDE.set(self.0);
            }
        }
        GLOBAL_TABLE_INSIDE.set(inside | bit);
        let _inside = InsideGuard(inside);
        let result = bind();
        drop(_inside);
        drop(drained);
        drop(_seq);
        drop(exclusive);
        drop(writer);
        result
    }
}

/// Counts a rewrite that found the writer held, said at powers of two.
fn global_table_waited() {
    let waited = GLOBAL_TABLE_COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
    if waited.is_power_of_two() {
        crate::log::debug!(
            "global tables: a frame's first bind waited for another rewrite {waited} times so far, of {} rewrites",
            GLOBAL_TABLE_COUNTS[0].load(Ordering::Relaxed) + 1
        );
    }
}

/// `STRATA_GLOBAL_TABLE_SHARD` (default on since 0.4.4; `0`/`off`/`false`/`no` opts
/// out). On, each block has its own gate stripe ([`GlobalTableGate`]). Off,
/// every block shares stripe 0: one lock for all binds, as in 0.4.3.
fn lock_shard_requested(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|o| v.eq_ignore_ascii_case(o))
    })
}

fn lock_shard_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = lock_shard_requested(std::env::var("STRATA_GLOBAL_TABLE_SHARD").ok().as_deref());
        crate::log::info!(
            on,
            "global tables: per-block bind gate (STRATA_GLOBAL_TABLE_SHARD)"
        );
        on
    })
}

/// The gate stripe of block `index`.
#[inline]
fn global_table_stripe(sharded: bool, index: usize) -> usize {
    if sharded { index } else { 0 }
}

/// Whether block `index`'s byte says its table is written this frame.
#[inline]
fn global_block_written(index: usize) -> bool {
    index < GLOBAL_TABLE_WRITTEN[1].load(Ordering::Acquire)
        // SAFETY: this build's byte per block, in its image, protected
        // against both bind functions by the stripe or the writer lock. The
        // title clears the byte between frames, so read it anew on each check.
        && unsafe { ((GLOBAL_TABLE_WRITTEN[0].load(Ordering::Relaxed) + index) as *const u8).read_volatile() } & 1 != 0
}

/// In place of `desc_global_table_bind_gfx_q(context, block)` and
/// `desc_global_table_bind_compute_q(context, block)`: the function, with
/// one rewrite at a time while the block's byte says its table is not
/// written this frame ([`GlobalTableGate`]). The first thread rewrites the
/// table and sets the byte; the others wait, find the byte set and bind the
/// address alone, so no thread rewrites a table that another already
/// records draws from (`crate::sites::GlobalTables`).
///
/// The title takes no lock here: two threads that find the byte clear both
/// rewrite the table, and a rewrite first writes the entry of the render
/// slot's state as the null view and then puts a view of a fresh copy
/// there. The console's card reads the entries when the lists run, after
/// every rewrite; the layer reads them as each draw is recorded
/// or run, where a draw on one thread met another
/// thread's rewrite and read that entry as null for one frame.
fn global_table_bound<const N: usize>(context: u64, block: u64) -> u64 {
    // SAFETY: the function as it was, two integer arguments.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(GLOBAL_TABLE_BINDS[N].load(Ordering::Acquire)) };
    let index = block as u32 as usize;
    GLOBAL_TABLE_GATE.bind(
        global_table_stripe(lock_shard_enabled(), index),
        || global_block_written(index),
        || (),
        || original(context, block),
    )
}

extern "system" fn global_table_bound_gfx(context: u64, block: u64) -> u64 {
    global_table_bound::<0>(context, block)
}

extern "system" fn global_table_bound_compute(context: u64, block: u64) -> u64 {
    global_table_bound::<1>(context, block)
}

/// Detours the two functions that bind a global block's shared table in
/// the image at `base`, if it is a build we have them for, so that one
/// thread rewrites a block's table in a frame and no other thread records
/// from it meanwhile. Call before the title runs.
pub fn global_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str =
        "threads that record may rewrite a shared table of views while another reads it";
    let Some(tables) = crate::sites::hooks(blake3_hex).and_then(|h| h.global_tables) else {
        crate::log::warn!("hook: none for this build (global tables): {WITHOUT}");
        return;
    };
    GLOBAL_TABLE_WRITTEN[0].store(base + tables.written, Ordering::Relaxed);
    let mut complete = true;
    let binds = [
        (
            "desc_global_table_bind_gfx_q",
            global_table_bound_gfx as *const () as usize,
        ),
        (
            "desc_global_table_bind_compute_q",
            global_table_bound_compute as *const () as usize,
        ),
    ];
    for (((name, hook), f), original) in binds
        .into_iter()
        .zip(&tables.binds)
        .zip(&GLOBAL_TABLE_BINDS)
    {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe {
            crate::detour::detour(base + f.rva, f.entry, f.rip_relative, hook, original)
        } {
            Ok(()) => crate::log::debug!("hook: {name} at title+{:#x} (global tables)", f.rva),
            Err(e) => {
                complete = false;
                crate::log::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; {WITHOUT} (global tables)",
                    f.rva
                );
            }
        }
    }
    // An unhooked setter does not take part in the gate: on a
    // partial install keep the hooked path conservative (every bind rewrites
    // under the writer) and never sample a byte the other function could
    // write unsynchronized.
    GLOBAL_TABLE_WRITTEN[1].store(if complete { tables.blocks } else { 0 }, Ordering::Release);
}
