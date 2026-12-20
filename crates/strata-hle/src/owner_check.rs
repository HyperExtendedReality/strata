//! Debug aid (`STRATA_OWNER_CHECK=1`): who owns the title memory Strata
//! hands out, to catch memory given to two owners at once.
//!
//! World-load crashes moved to a new site every boot (runs G20–G26), and a
//! crash dump showed a live table of the title's partly overwritten by
//! another structure (run G25): memory one owner still used was written by
//! another. Strata picks title addresses in `XMemVirtualAlloc` and backs
//! physical pages; here every range it hands out is claimed, and
//!
//! - a range handed out over a live claim is reported (both owners);
//! - a release of a range nobody claimed is reported;
//! - a physical page freed while views of it are still mapped is reported
//!   (its old views keep showing it, and the title still reading them is
//!   the owner the next page's user would not expect);
//! - a crash report names, for each register, the claim holding it and any
//!   claim there released lately ([`describe`]).
//!
//! Off by default: each claim and release takes a lock.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Whether the check runs (`STRATA_OWNER_CHECK=1`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_OWNER_CHECK").is_ok_and(|v| v.trim() == "1"))
}

#[derive(Clone)]
struct Claim {
    len: u64,
    what: &'static str,
    at: Instant,
}

#[derive(Default)]
struct State {
    /// Live claims by base.
    live: BTreeMap<u64, Claim>,
    /// Lately released claims (base, claim, released at), newest last.
    gone: VecDeque<(u64, Claim, Instant)>,
    reports: u32,
}

const GONE_KEPT: usize = 8192;
const REPORTS_MAX: u32 = 64;

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(Default::default)
}

fn start() -> Instant {
    static S: OnceLock<Instant> = OnceLock::new();
    *S.get_or_init(Instant::now)
}

fn secs(t: Instant) -> f64 {
    t.duration_since(start()).as_secs_f64()
}

fn report(s: &mut State, line: String) {
    if s.reports < REPORTS_MAX {
        s.reports += 1;
        crate::crash::log_line(&format!("owner check: {line}"));
    }
}

/// Live claims overlapping `base..base + len`.
fn overlapping(s: &State, base: u64, len: u64) -> Vec<(u64, Claim)> {
    let end = base.saturating_add(len.max(1));
    let mut out: Vec<(u64, Claim)> = s
        .live
        .range(..end)
        .rev()
        .filter(|(b, c)| b.saturating_add(c.len) > base)
        .map(|(b, c)| (*b, c.clone()))
        .take(8)
        .collect();
    out.reverse();
    out
}

/// `what` was handed `base..base + len`.
pub fn claim(what: &'static str, base: u64, len: u64) {
    if !enabled() || base == 0 || len == 0 {
        return;
    }
    start();
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    for (b, c) in overlapping(&s, base, len) {
        let line = format!(
            "{what} {base:#x}+{len:#x} handed out over live {} {b:#x}+{:#x} (claimed at {:.3}s)",
            c.what,
            c.len,
            secs(c.at)
        );
        report(&mut s, line);
        s.live.remove(&b);
    }
    s.live.insert(
        base,
        Claim {
            len,
            what,
            at: Instant::now(),
        },
    );
}

/// The claim starting at `base` was given back. Returns its length.
pub fn release(what: &'static str, base: u64) -> Option<u64> {
    if !enabled() || base == 0 {
        return None;
    }
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    match s.live.remove(&base) {
        Some(c) => {
            let len = c.len;
            if s.gone.len() == GONE_KEPT {
                s.gone.pop_front();
            }
            s.gone.push_back((base, c, Instant::now()));
            Some(len)
        }
        None => {
            let inside = overlapping(&s, base, 1);
            let line = match inside.first() {
                Some((b, c)) => format!(
                    "{what} at {base:#x}, inside live {} {b:#x}+{:#x}, not its start",
                    c.what, c.len
                ),
                None => format!("{what} at {base:#x}, which nothing claimed"),
            };
            report(&mut s, line);
            None
        }
    }
}

/// Physical page `pfn` was freed with `views` views of it still mapped
/// (their addresses, at most a few).
pub fn page_freed_while_shown(pfn: u64, views: &[u64]) {
    if !enabled() || views.is_empty() {
        return;
    }
    start();
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    let shown: Vec<String> = views.iter().take(4).map(|v| format!("{v:#x}")).collect();
    let line = format!(
        "physical page {pfn:#x} freed while still shown at {} slot(s): {}",
        views.len(),
        shown.join(", ")
    );
    report(&mut s, line);
}

/// Report lines for `addr`: the live claim holding it, and claims there
/// released lately (newest last). For crash reports.
pub fn describe(addr: u64) -> Vec<String> {
    if !enabled() {
        return Vec::new();
    }
    let Ok(s) = state().try_lock() else {
        return vec!["owner check busy".into()];
    };
    let now = Instant::now();
    let mut out = Vec::new();
    for (b, c) in overlapping(&s, addr, 1) {
        out.push(format!(
            "{addr:#x} is in live {} {b:#x}+{:#x} (claimed {:.3}s before)",
            c.what,
            c.len,
            now.duration_since(c.at).as_secs_f64()
        ));
    }
    for (b, c, gone) in s
        .gone
        .iter()
        .filter(|(b, c, _)| *b <= addr && addr < b.saturating_add(c.len))
        .rev()
        .take(3)
    {
        out.push(format!(
            "{addr:#x} was in {} {b:#x}+{:#x}, released {:.3}s before",
            c.what,
            c.len,
            now.duration_since(*gone).as_secs_f64()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh() -> std::sync::MutexGuard<'static, State> {
        let mut s = state().lock().unwrap();
        *s = State::default();
        s
    }

    #[test]
    fn overlap_finds_claims_that_cover_a_range() {
        let mut s = fresh();
        let c = |len| Claim {
            len,
            what: "t",
            at: Instant::now(),
        };
        s.live.insert(0x1000, c(0x1000));
        s.live.insert(0x4000, c(0x2000));
        assert!(overlapping(&s, 0x2000, 0x1000).is_empty());
        let hit: Vec<u64> = overlapping(&s, 0x1800, 0x3000)
            .iter()
            .map(|x| x.0)
            .collect();
        assert_eq!(hit, vec![0x1000, 0x4000]);
        let inner: Vec<u64> = overlapping(&s, 0x5fff, 1).iter().map(|x| x.0).collect();
        assert_eq!(inner, vec![0x4000]);
        *s = State::default();
    }
}
