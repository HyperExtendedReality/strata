//! Debug aid: `STRATA_WATCH=0xADDR:0xLEN[,0xADDR:0xLEN...]` records every
//! host-side write Strata makes over those ranges of title memory (write-backs, page remaps,
//! DirectStorage landings) in a ring; a crash report lists the recorded
//! writes near the faulting registers ([`near`]).

use std::sync::{Mutex, OnceLock};

fn parse(v: &str) -> Vec<(u64, u64)> {
    let p = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    v.split(',')
        .filter_map(|r| r.split_once(':'))
        .filter_map(|(a, l)| Some((p(a)?, p(l)?)))
        .collect()
}

fn ranges() -> &'static [(u64, u64)] {
    static RANGES: OnceLock<Vec<(u64, u64)>> = OnceLock::new();
    RANGES.get_or_init(|| parse(&std::env::var("STRATA_WATCH").unwrap_or_default()))
}

const RING: usize = 1 << 18;

struct Entry {
    what: &'static str,
    base: u64,
    len: u64,
    /// Who wrote (a shader's SPIR-V hash), 0 when `what` says it all.
    by: u64,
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
    !ranges().is_empty()
}

/// Records `what` whatever its address (an event to line others up with).
pub fn event(what: &'static str, base: u64, len: u64) {
    if !active() {
        return;
    }
    push(what, base, len, 0);
}

/// Whether `base..base + len` overlaps a watched range.
pub fn overlaps(base: u64, len: u64) -> bool {
    ranges()
        .iter()
        .any(|&(w, wl)| base < w.saturating_add(wl) && w < base.saturating_add(len))
}

/// Logs `text` once per `key` (stderr).
pub fn describe_once(key: u64, text: String) {
    static SEEN: OnceLock<Mutex<std::collections::HashSet<u64>>> = OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(key) {
        eprintln!("[strata-gpu] watch: {text}");
    }
}

/// Records `what` when `base..base + len` overlaps a watched range.
pub fn note(what: &'static str, base: u64, len: u64) {
    note_by(what, base, len, 0);
}

/// [`note`], with the SPIR-V hash of the shader that writes.
pub fn note_by(what: &'static str, base: u64, len: u64, by: u64) {
    if overlaps(base, len) {
        push(what, base, len, by);
    }
}

fn push(what: &'static str, base: u64, len: u64, by: u64) {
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
            by,
            at: std::time::Instant::now(),
        });
    }
}

/// The last `n` records of `what` kinds starting with `prefix`, as report lines.
pub fn recent(prefix: &str, n: usize) -> Vec<String> {
    if !active() {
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
/// (at most 48), newest last, as report lines; `name` names a shader hash.
pub fn near(addr: u64, radius: u64, name: impl Fn(u64) -> Option<String>) -> Vec<String> {
    if !active() {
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
                "WATCH {}{} {:#x}+{:#x} ({:.3}s before the report, t={:.3}s)",
                e.what,
                match e.by {
                    0 => String::new(),
                    h => format!(" by {} [{h:016x}]", name(h).unwrap_or_default()),
                },
                e.base,
                e.len,
                now.duration_since(e.at).as_secs_f64(),
                e.at.duration_since(start()).as_secs_f64()
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn several_ranges_can_be_watched() {
        assert_eq!(
            super::parse("0x1000:0x20, 0x4800000000:0x400000000"),
            [(0x1000, 0x20), (0x48_0000_0000, 0x4_0000_0000)]
        );
        assert!(super::parse("").is_empty());
    }
}
