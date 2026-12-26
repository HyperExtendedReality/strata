//! Title memory that only the card reads and writes.
//!
//! What shaders write to blocks living on the card goes back to title memory
//! with each batch ([`crate::card_back`]), as the title may read it there. Of
//! two kinds of memory it never does:
//!
//! - the pool its render targets and passes share within a frame, known by the
//!   arguments it is reserved with ([`POOL`]);
//! - a buffer it creates for shaders to write without the mark that says the
//!   CPU reads it, from its creation to its release ([`take`]).
//!
//! What was written there is owed: it goes to title memory when the block
//! leaves the card or the title writes to it, not before. The bus then carries
//! nothing of the ~20 MiB a frame that nobody reads on the other side.
//!
//! `STRATA_CARD_ONLY=0` sends everything back with its batch.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering::Relaxed};

use crate::card_home::BLOCK;

/// Allocation type, attributes and protection of the pool's reservation.
pub const POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Pool,
    Buffer,
}

#[derive(Default)]
struct Ranges {
    /// First address to the end.
    now: BTreeMap<u64, (u64, Kind)>,
    /// Given back since last asked: what was written there is nobody's.
    gone: Vec<(u64, u64)>,
}

static RANGES: Mutex<Ranges> = Mutex::new(Ranges {
    now: BTreeMap::new(),
    gone: Vec::new(),
});
/// Changes of [`RANGES`].
static CHANGES: AtomicU64 = AtomicU64::new(0);

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_CARD_ONLY").is_ok_and(|v| v.trim() == "0"))
}

fn ranges() -> std::sync::MutexGuard<'static, Ranges> {
    RANGES.lock().unwrap_or_else(|e| e.into_inner())
}

impl Ranges {
    /// Takes `[start, end)` out of what is known; of a pool only that part.
    fn cut(&mut self, start: u64, end: u64) -> bool {
        let hit: Vec<(u64, u64, Kind)> = self
            .now
            .range(..end)
            .filter(|(_, v)| v.0 > start)
            .map(|(&s, &(e, k))| (s, e, k))
            .collect();
        for &(s, e, kind) in &hit {
            self.now.remove(&s);
            if kind == Kind::Buffer {
                self.gone.push((s, e));
                continue;
            }
            self.gone.push((s.max(start), e.min(end)));
            if s < start {
                self.now.insert(s, (start, kind));
            }
            if end < e {
                self.now.insert(end, (e, kind));
            }
        }
        !hit.is_empty()
    }
}

/// The title reserved `[base, base + len)` with these arguments. `placed`: at
/// an address it gave (a part of a reservation of its own).
pub fn reserved(base: u64, len: u64, arguments: (u32, u64, u32), placed: bool) {
    let pool = arguments == POOL;
    if !enabled() || len == 0 || (placed && !pool) {
        return;
    }
    let mut r = ranges();
    let mut any = false;
    if pool {
        let held = r.now.range(..=base).next_back();
        if held.is_some_and(|(_, v)| v.1 == Kind::Pool && base + len <= v.0) {
            return;
        }
        // One at a time: the title gives the pool back before the next.
        let old: Vec<(u64, u64)> = r
            .now
            .iter()
            .filter(|(_, v)| v.1 == Kind::Pool)
            .map(|(&s, v)| (s, v.0))
            .collect();
        for (s, e) in old {
            r.cut(s, e);
        }
        any = true;
    }
    any |= r.cut(base, base + len);
    if pool {
        r.now.insert(base, (base + len, Kind::Pool));
    }
    if any {
        CHANGES.fetch_add(1, Relaxed);
    }
}

/// The title created a buffer over `[start, start + len)` that shaders write
/// and its CPU does not read.
pub fn take(start: u64, len: u64) {
    // (One that fills no block of its own changes nothing.)
    if !enabled() || start == 0 || len < BLOCK {
        return;
    }
    let mut r = ranges();
    r.cut(start, start + len);
    r.now.insert(start, (start + len, Kind::Buffer));
    CHANGES.fetch_add(1, Relaxed);
}

/// The memory at `start` is given back.
pub fn give_back(start: u64) {
    if !enabled() {
        return;
    }
    let mut r = ranges();
    if let Some(&(end, Kind::Buffer)) = r.now.get(&start) {
        r.cut(start, end);
        CHANGES.fetch_add(1, Relaxed);
    }
}

pub(crate) fn changes() -> u64 {
    CHANGES.load(Relaxed)
}

/// What was given back since last asked.
pub(crate) fn gone() -> Vec<(u64, u64)> {
    std::mem::take(&mut ranges().gone)
}

/// `(pools, buffers, MiB of both)` known now.
pub(crate) fn known() -> (usize, usize, u64) {
    let r = ranges();
    let pools = r.now.values().filter(|v| v.1 == Kind::Pool).count();
    let bytes: u64 = r.now.iter().map(|(s, v)| v.0 - s).sum();
    (pools, r.now.len() - pools, bytes >> 20)
}

/// Whether nothing but the card uses a block shown at `at` (all of its
/// addresses).
pub(crate) fn block(at: &[u64]) -> bool {
    let r = ranges();
    let kind = |&va: &u64| {
        let (_, v) = r.now.range(..=va).next_back()?;
        (va + BLOCK <= v.0).then_some(v.1)
    };
    // The pool is shown at a second address, which is as much the pool.
    at.iter().any(|va| kind(va) == Some(Kind::Pool))
        || (!at.is_empty() && at.iter().all(|va| kind(va).is_some()))
}

/// Blocks whose title memory is behind the card's copy, by a hash of the
/// address: the CPU's reads ask here first.
static BEHIND: [AtomicU16; 1 << 16] = [const { AtomicU16::new(0) }; 1 << 16];
static ANY_BEHIND: AtomicU64 = AtomicU64::new(0);

fn cell(va: u64) -> &'static AtomicU16 {
    &BEHIND[(va / BLOCK) as usize % BEHIND.len()]
}

pub(crate) fn set_behind(at: &[u64], behind: bool) {
    for &va in at {
        if behind {
            cell(va).fetch_add(1, Relaxed);
            ANY_BEHIND.fetch_add(1, Relaxed);
        } else {
            cell(va).fetch_sub(1, Relaxed);
            ANY_BEHIND.fetch_sub(1, Relaxed);
        }
    }
}

/// Whether title memory in `[va, va + len)` may be older than what shaders
/// wrote there ([`crate::runner::ComputeRunner::cpu_wants`] says for sure).
#[inline]
pub fn behind(va: u64, len: u64) -> bool {
    if ANY_BEHIND.load(Relaxed) == 0 || len == 0 {
        return false;
    }
    let (first, last) = (va / BLOCK, va.saturating_add(len - 1) / BLOCK);
    last - first >= BEHIND.len() as u64
        || (first..=last).any(|b| cell(b * BLOCK).load(Relaxed) != 0)
}

#[cfg(test)]
pub(crate) static ONE: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    const AT: u64 = 0x7000_0000_0000;

    #[test]
    fn blocks_are_the_cards_while_their_memory_is() {
        let _turn = ONE.lock().unwrap_or_else(|e| e.into_inner());
        gone();
        // A buffer from the middle of a block to the middle of another.
        take(AT + 0x8000, 3 * BLOCK);
        assert!(!block(&[AT]));
        assert!(block(&[AT + BLOCK]) && block(&[AT + 2 * BLOCK]));
        assert!(!block(&[AT + 3 * BLOCK]));
        // Shown somewhere else that is not known: the CPU may read it there.
        assert!(!block(&[AT + BLOCK, AT + 64 * BLOCK]));
        give_back(AT + BLOCK);
        assert!(block(&[AT + BLOCK]), "not where it starts");
        give_back(AT + 0x8000);
        assert!(!block(&[AT + BLOCK]));
        assert_eq!(gone(), [(AT + 0x8000, AT + 0x8000 + 3 * BLOCK)]);
    }

    #[test]
    fn a_pool_follows_its_reservations() {
        let _turn = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let plain = (0x2000_3000, 0x283, 0x2404);
        reserved(AT, 16 * BLOCK, POOL, false);
        // A part of it placed by the title, and its second address.
        reserved(AT + BLOCK, BLOCK, POOL, true);
        reserved(AT + BLOCK, BLOCK, plain, true);
        assert!(block(&[AT + BLOCK]) && block(&[AT, AT + 64 * BLOCK]));
        // Something else lies over the end of it.
        reserved(AT + 8 * BLOCK, 32 * BLOCK, plain, false);
        assert!(block(&[AT + 7 * BLOCK]) && !block(&[AT + 8 * BLOCK]));
        // The next pool ends this one.
        reserved(AT + 100 * BLOCK, BLOCK, POOL, false);
        assert!(!block(&[AT]) && block(&[AT + 100 * BLOCK]));
        reserved(AT + 100 * BLOCK, BLOCK, plain, false);
        assert!(!block(&[AT + 100 * BLOCK]));
        gone();
    }
}
