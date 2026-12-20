//! Debug aid: `STRATA_WATCH=0xADDR:0xLEN` records every host-side write
//! Strata makes over that range of title memory (write-backs, page remaps,
//! DirectStorage landings) in a ring; a crash report lists the recorded
//! writes near the faulting registers ([`near`]).

use std::sync::{Mutex, OnceLock};

fn range() -> Option<(u64, u64)> {
    static RANGE: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    *RANGE.get_or_init(|| {
        let v = std::env::var("STRATA_WATCH").ok()?;
        let (a, l) = v.split_once(':')?;
        let p = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
        Some((p(a)?, p(l)?))
    })
}

const RING: usize = 1 << 16;

struct Entry {
    what: &'static str,
    base: u64,
    len: u64,
    at: std::time::Instant,
}

fn ring() -> &'static Mutex<std::collections::VecDeque<Entry>> {
    static R: OnceLock<Mutex<std::collections::VecDeque<Entry>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(std::collections::VecDeque::with_capacity(RING)))
}

fn start() -> std::time::Instant {
    static S: OnceLock<std::time::Instant> = OnceLock::new();
    *S.get_or_init(std::time::Instant::now)
}

/// Whether a range is watched (`STRATA_WATCH` set).
pub fn active() -> bool {
    range().is_some()
}

/// Records `what` whatever its address (an event to line others up with).
pub fn event(what: &'static str, base: u64, len: u64) {
    if range().is_none() {
        return;
    }
    push(what, base, len);
}

/// Whether `base..base + len` overlaps the watched range.
pub fn overlaps(base: u64, len: u64) -> bool {
    range().is_some_and(|(w, wl)| base < w + wl && w < base.saturating_add(len))
}

/// Logs `text` once per `key` (stderr).
pub fn describe_once(key: u64, text: String) {
    static SEEN: OnceLock<Mutex<std::collections::HashSet<u64>>> = OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(key) {
        eprintln!("[strata-gpu] watch: {text}");
    }
}

/// Records `what` when `base..base + len` overlaps the watched range.
pub fn note(what: &'static str, base: u64, len: u64) {
    let Some((w, wl)) = range() else { return };
    if base < w + wl && w < base.saturating_add(len) {
        push(what, base, len);
    }
}

fn push(what: &'static str, base: u64, len: u64) {
    {
        start();
        let mut r = ring().lock().unwrap_or_else(|e| e.into_inner());
        if r.len() == RING {
            r.pop_front();
        }
        r.push_back(Entry {
            what,
            base,
            len,
            at: std::time::Instant::now(),
        });
    }
}

/// The last `n` records of `what` kinds starting with `prefix`, as report lines.
pub fn recent(prefix: &str, n: usize) -> Vec<String> {
    if range().is_none() {
        return Vec::new();
    }
    let Ok(r) = ring().try_lock() else {
        return vec!["watch ring busy".into()];
    };
    let now = std::time::Instant::now();
    let mut out: Vec<String> = r
        .iter()
        .rev()
        .filter(|e| e.what.starts_with(prefix))
        .take(n)
        .map(|e| {
            format!(
                "RECENT {} {:#x}+{:#x} ({:.3}s before the report)",
                e.what,
                e.base,
                e.len,
                now.duration_since(e.at).as_secs_f64()
            )
        })
        .collect();
    out.reverse();
    out
}

/// The newest recorded writes overlapping `addr - radius..addr + radius`
/// (at most 48), newest last, as report lines.
pub fn near(addr: u64, radius: u64) -> Vec<String> {
    if range().is_none() {
        return Vec::new();
    }
    let (lo, hi) = (addr.saturating_sub(radius), addr.saturating_add(radius));
    let Ok(r) = ring().try_lock() else {
        return vec!["watch ring busy".into()];
    };
    let now = std::time::Instant::now();
    // The newest 48: a store buffer the size of the title's heap matches
    // every address, once per dispatch.
    let mut hits: Vec<&Entry> = r
        .iter()
        .rev()
        .filter(|e| e.base < hi && lo < e.base.saturating_add(e.len))
        .take(48)
        .collect();
    hits.reverse();
    hits.into_iter()
        .map(|e| {
            format!(
                "WATCH {} {:#x}+{:#x} ({:.3}s before the report, t={:.3}s)",
                e.what,
                e.base,
                e.len,
                now.duration_since(e.at).as_secs_f64(),
                e.at.duration_since(start()).as_secs_f64()
            )
        })
        .collect()
}
