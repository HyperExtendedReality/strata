//! `STRATA_RECSET_GUARD=1|report|0` (default `1` on verified retail builds): a
//! guard on the title's own 16-bit record-set overflow.
//!
//! **The bug [exe].** A record set (container of 0x30 bytes: +8 base, +0x18
//! type mask, +0x20 id mask, +0x24 count, +0x26 used, +0x28 cap, +0x2a flags,
//! u16 each) grows in reserve/grow `0x144da2e30`: the new capacity is computed
//! in 32 bits but stored with `mov [r14+0x28],di` (`0x144da2eb0`), so a set
//! whose live records pass `0xffe0` bytes gets cap `0x00e0` and the next pushes
//! write ~64 KiB below its buffer. Type-0x1a records (48 bytes, pushed only by
//! `0x144e4e010`) are never dropped by compaction dedup, so long sessions hit
//! `0xfff0` at 1,365 records and corrupt memory.
//!
//! **The guard** verifies every instruction byte relied on against the mapped
//! image before placing an entry hook at `0x144e4e010`. When a push would take
//! live bytes past `0xff00`, the oldest live records are killed down to `0x8000`
//! via the title's own kill (`0x144e4e790`) and compacted (`0x145296600`).
//!
//! GPL-3.0-or-later.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicBool, AtomicU16, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Relaxed},
};
use std::time::{Duration, Instant};

use crate::callhook::{self, Regs};

const PREFERRED: u64 = 0x1_4000_0000;
const PUSHER: usize = 0x04e4_e010;
const PUSHER_PROLOGUE: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28];
const KILL: usize = 0x04e4_e790;
const COMPACT: usize = 0x0529_6600;
const WRAP_RET: usize = 0x04e4_df4e;

const CHECKS: &[(usize, &[u8], &str)] = &[
    (
        PUSHER,
        &[
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4d, 0x89, 0xce, 0x4c, 0x89,
            0xc3, 0x41, 0xb0, 0x1a, 0x41, 0xb1, 0x20, 0x48, 0x89, 0xce, 0xe8, 0x63, 0x4d, 0xf5,
            0xff,
        ],
        "type-0x1a pusher 0x144e4e010",
    ),
    (
        KILL,
        &[
            0x56, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb7, 0x41, 0x0c, 0xa9, 0x00, 0x10, 0x00, 0x00,
            0x75, 0x1a, 0x25, 0xff, 0xef, 0x00, 0x00, 0xc7, 0x41, 0x08, 0x00, 0x00, 0x00, 0x00,
            0xc6, 0x41, 0x0f, 0x00, 0x66, 0x89, 0x41, 0x0c,
        ],
        "record kill 0x144e4e790",
    ),
    (
        0x04e4_e7ba,
        &[0x48, 0x89, 0xce, 0xe8, 0xde, 0x34, 0xf8, 0xff],
        "record kill's release call",
    ),
    (
        COMPACT,
        &[
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83,
            0xec, 0x18,
        ],
        "compact 0x145296600",
    ),
    (
        0x04da_2eac,
        &[0x49, 0x89, 0x5e, 0x08, 0x66, 0x41, 0x89, 0x7e, 0x28],
        "grow's 16-bit cap store 0x144da2eb0",
    ),
    (
        0x04e4_e59e,
        &[0x80, 0xfb, 0x1a, 0x74, 0xb8],
        "dedup's type-0x1a exemption 0x144e4e59e",
    ),
    (
        0x04e4_df49,
        &[0xe8, 0xc2, 0x00, 0x00, 0x00],
        "the pusher's call site 0x144e4df49",
    ),
];

const NEAR: u32 = 0xff00;
const KEEP: u32 = 0x8000;
const TRACK_FROM: u16 = 256;
const SLOTS: usize = 256;
const TOLD_MOST: u64 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Report,
    Act,
}

/// Default `Act` when unset; `0`/`off`/`false`/`no` disables; `report` observes only.
pub(crate) fn parse(v: Option<&str>) -> Option<Mode> {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "1" | "on" | "true") => Some(Mode::Act),
        Some("report") => Some(Mode::Report),
        Some("0" | "off" | "false" | "no") => None,
        _ => Some(Mode::Act),
    }
}

fn guard_run<T: Default>(where_at: &'static str, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Relaxed) < 8 {
                crate::log::error!("recset guard: caught panic in {where_at}");
            }
            T::default()
        }
    }
}

static PLACED: AtomicBool = AtomicBool::new(false);
static ACT: AtomicBool = AtomicBool::new(false);
static BASE: AtomicU64 = AtomicU64::new(0);
static SIZE: AtomicU64 = AtomicU64::new(0);
static TSC_PER_US: AtomicU64 = AtomicU64::new(3000);
static T0: Mutex<Option<Instant>> = Mutex::new(None);

static PUSHES: AtomicU64 = AtomicU64::new(0);
static TICKS: AtomicU64 = AtomicU64::new(0);
static NEAR_SEEN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static WOULD: AtomicU64 = AtomicU64::new(0);
static BROKEN: AtomicU64 = AtomicU64::new(0);
static AFTER_BAD: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static FULL_TABLE: AtomicU64 = AtomicU64::new(0);
static MAX_USED: AtomicU32 = AtomicU32::new(0);
static MAX_COUNT: AtomicU32 = AtomicU32::new(0);
static FIRST_NEAR_FRAME: AtomicU64 = AtomicU64::new(0);
static FIRST_NEAR_MS: AtomicU64 = AtomicU64::new(0);

fn frames_begun() -> u64 {
    crate::host::frame()
}

#[inline]
fn tsc() -> u64 {
    // SAFETY: rdtsc has no safety preconditions on x86_64.
    unsafe { core::arch::x86_64::_rdtsc() }
}

fn secs() -> f64 {
    T0.lock()
        .ok()
        .and_then(|t| *t)
        .map_or(0.0, |t| t.elapsed().as_secs_f64())
}

fn ex(a: u64) -> String {
    let (base, size) = (BASE.load(Relaxed), SIZE.load(Relaxed));
    if a >= base && a < base + size {
        format!("{:#x}", a - base + PREFERRED)
    } else {
        format!("{a:#x}")
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Head {
    pub base: u64,
    pub count: u16,
    pub used: u16,
    pub cap: u16,
    pub flags: u16,
}

pub(crate) fn head_from(b: &[u8; 0x30]) -> Head {
    Head {
        base: u64::from_le_bytes(b[8..16].try_into().unwrap_or([0; 8])),
        count: u16::from_le_bytes([b[0x24], b[0x25]]),
        used: u16::from_le_bytes([b[0x26], b[0x27]]),
        cap: u16::from_le_bytes([b[0x28], b[0x29]]),
        flags: u16::from_le_bytes([b[0x2a], b[0x2b]]),
    }
}

/// # Safety
/// `c` is a set the title is pushing into on this thread (mapped).
unsafe fn head(c: u64) -> Head {
    // SAFETY: the caller's promise.
    head_from(&unsafe { std::ptr::read_volatile(c as *const [u8; 0x30]) })
}

fn head_text(h: &Head) -> String {
    format!(
        "count {} used {:#x} ({}) cap {:#x} flags {:#x} base {:#x}",
        h.count, h.used, h.used, h.cap, h.flags, h.base
    )
}

/// Walks the records of `h` from newest to oldest: `(address, size, type)`.
pub(crate) fn records(h: &Head, rd: impl Fn(u64) -> [u8; 16]) -> Option<Vec<(u64, u8, u8)>> {
    if h.cap == 0
        || h.used > h.cap
        || h.base < 1 << 16
        || h.base >= 1 << 47
        || u32::from(h.count) * 0x10 > u32::from(h.used)
    {
        return None;
    }
    let end = h.base + u64::from(h.cap);
    let mut pos = end - u64::from(h.used);
    let mut v = Vec::with_capacity(usize::from(h.count));
    for _ in 0..h.count {
        if pos + 0x10 > end {
            return None;
        }
        let r = rd(pos);
        let (size, ty) = (r[0xe], r[0xf]);
        if size < 0x10 || ty > 0x24 || pos + u64::from(size) > end {
            return None;
        }
        v.push((pos, size, ty));
        pos += u64::from(size);
    }
    (pos == end).then_some(v)
}

/// The one record type the title keeps any number of; of the others
/// compaction keeps one for each key.
const UNLIMITED: u8 = 0x1a;

/// Returns the live records to kill so live bytes drop to `<= keep`: the
/// oldest of type [`UNLIMITED`], which are what fills a set, and only if
/// those are not enough the oldest of any other. Another type's record is
/// its key's only value. One set once and still in use is the oldest of all;
/// killed, whoever reads the key gets its default until it is set again.
pub(crate) fn oldest_to_kill(recs: &[(u64, u8, u8)], keep: u32) -> (Vec<u64>, u32) {
    let mut live: u32 = recs
        .iter()
        .filter(|r| r.2 != 0)
        .map(|r| u32::from(r.1))
        .sum();
    let mut kill = Vec::new();
    for unlimited in [true, false] {
        for &(at, size, ty) in recs.iter().rev() {
            if live <= keep {
                break;
            }
            if ty != 0 && (ty == UNLIMITED) == unlimited {
                kill.push(at);
                live -= u32::from(size);
            }
        }
    }
    (kill, live)
}

struct Slot {
    c: AtomicU64,
    last_count: AtomicU16,
    since_reset: AtomicU64,
}

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        c: AtomicU64::new(0),
        last_count: AtomicU16::new(0),
        since_reset: AtomicU64::new(0),
    }
}; SLOTS];

fn slot(c: u64, claim: bool) -> Option<&'static Slot> {
    let h = ((c >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize;
    for k in 0..16 {
        let s = &TABLE[(h + k) % SLOTS];
        let v = s.c.load(Relaxed);
        if v == c {
            return Some(s);
        }
        if v == 0 && claim && s.c.compare_exchange(0, c, AcqRel, Relaxed).is_ok() {
            return Some(s);
        }
    }
    if claim {
        FULL_TABLE.fetch_add(1, Relaxed);
    }
    None
}

fn push_site(ret: u64, ret_slot: u64) -> u64 {
    let base = BASE.load(Relaxed);
    if ret != base + WRAP_RET as u64 {
        return 0;
    }
    // SAFETY: this thread's stack, inside the caller's frame (checked return above).
    unsafe { ((ret_slot + 0x40) as *const u64).read_unaligned() }
}

fn observe(c: u64, h: &Head) {
    MAX_USED.fetch_max(u32::from(h.used), Relaxed);
    MAX_COUNT.fetch_max(u32::from(h.count), Relaxed);
    let Some(s) = slot(c, h.count >= TRACK_FROM) else {
        return;
    };
    let last = s.last_count.swap(h.count, Relaxed);
    if h.count < last {
        s.since_reset.store(0, Relaxed);
        if last >= TRACK_FROM {
            RESETS.fetch_add(1, Relaxed);
        }
    }
    s.since_reset.fetch_add(1, Relaxed);
}

thread_local! {
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

type TitleFn = unsafe extern "C" fn(u64);

struct Plan {
    kill: Vec<u64>,
    before: Head,
    frame: u64,
    ms: u64,
    site: u64,
}

unsafe extern "C" fn e_pusher(regs: *mut Regs) {
    if BUSY.try_with(Cell::get).unwrap_or(true) {
        return;
    }
    let t0 = tsc();
    // SAFETY: the thunk's registers.
    let (c, ret, ret_slot) = unsafe { ((*regs).rcx, (*regs).ret, (&raw const (*regs).ret) as u64) };
    let plan = guard_run("type-0x1a pusher entry", || {
        PUSHES.fetch_add(1, Relaxed);
        if c == 0 || c & 7 != 0 || c >= 1 << 47 {
            return None;
        }
        // SAFETY: the set the title is pushing into on this thread.
        let h = unsafe { head(c) };
        observe(c, &h);
        if u32::from(h.used) + 0x30 > NEAR {
            let site = push_site(ret, ret_slot);
            // SAFETY: as above; this thread's own push.
            unsafe { near(c, &h, site) }
        } else {
            None
        }
    });
    if let Some(plan) = plan {
        let _ = BUSY.try_with(|b| b.set(true));
        let base = BASE.load(Relaxed) as usize;
        // SAFETY: the title's own functions (bytes checked at install), on the pushing thread.
        let (kill_fn, compact_fn): (TitleFn, TitleFn) = unsafe {
            (
                std::mem::transmute(base + KILL),
                std::mem::transmute(base + COMPACT),
            )
        };
        for &at in &plan.kill {
            // SAFETY: live record of this set verified by `records`.
            unsafe { kill_fn(at) };
        }
        // SAFETY: as above.
        unsafe { compact_fn(c) };
        let _ = BUSY.try_with(|b| b.set(false));
        guard_run("after compact", || {
            // SAFETY: as above.
            unsafe { acted(c, &plan) }
        });
    }
    TICKS.fetch_add(tsc().wrapping_sub(t0), Relaxed);
}

unsafe fn near(c: u64, h: &Head, site: u64) -> Option<Plan> {
    NEAR_SEEN.fetch_add(1, Relaxed);
    let frame = frames_begun();
    let ms = (secs() * 1e3) as u64;
    if FIRST_NEAR_FRAME
        .compare_exchange(0, frame.max(1), Relaxed, Relaxed)
        .is_ok()
    {
        FIRST_NEAR_MS.store(ms, Relaxed);
    }
    // SAFETY: reads inside [base, base + cap) verified by `records`.
    let Some(recs) = records(h, |at| unsafe {
        std::ptr::read_volatile(at as *const [u8; 16])
    }) else {
        if BROKEN.fetch_add(1, Relaxed) < TOLD_MOST {
            crate::log::warn!(
                "recset guard: set {c:#x} near 16-bit limit with broken walk (nothing done): {} frame {frame}",
                head_text(h)
            );
        }
        return None;
    };
    let live: u32 = recs
        .iter()
        .filter(|r| r.2 != 0)
        .map(|r| u32::from(r.1))
        .sum();
    if live + 0x30 <= NEAR {
        return None;
    }
    let (kill, left) = oldest_to_kill(&recs, KEEP);
    if !ACT.load(Relaxed) {
        let n = WOULD.fetch_add(1, Relaxed) + 1;
        if n <= TOLD_MOST {
            crate::log::warn!(
                "recset guard: WOULD REFUSE {n} (report): set {c:#x} frame {frame} ({:.1} s): {}; live {live:#x}; would drop {} records (live left {left:#x}); site {}",
                ms as f64 / 1e3,
                head_text(h),
                kill.len(),
                if site == 0 {
                    "unknown".into()
                } else {
                    ex(site)
                }
            );
        }
        return None;
    }
    Some(Plan {
        kill,
        before: *h,
        frame,
        ms,
        site,
    })
}

unsafe fn acted(c: u64, plan: &Plan) {
    // SAFETY: caller's promise.
    let after = unsafe { head(c) };
    // SAFETY: as above.
    let ok = records(&after, |at| unsafe {
        std::ptr::read_volatile(at as *const [u8; 16])
    })
    .is_some()
        && u32::from(after.used) + 0x30 <= NEAR;
    if !ok {
        AFTER_BAD.fetch_add(1, Relaxed);
    }
    let n = REFUSED.fetch_add(1, Relaxed) + 1;
    DROPPED.fetch_add(plan.kill.len() as u64, Relaxed);
    if n <= TOLD_MOST || !ok {
        crate::log::warn!(
            "recset guard: prevented 16-bit overflow #{n}: set {c:#x} frame {} ({:.1} s): before {}; dropped {} records and compacted: after {}{}; site {}",
            plan.frame,
            plan.ms as f64 / 1e3,
            head_text(&plan.before),
            plan.kill.len(),
            head_text(&after),
            if ok { "" } else { " (AFTER CHECK FAILED)" },
            if plan.site == 0 {
                "unknown".into()
            } else {
                ex(plan.site)
            }
        );
    }
}

fn differences(base: usize, size: usize, checks: &[(usize, &[u8], &str)]) -> Vec<String> {
    let mut bad = Vec::new();
    for &(rva, want, what) in checks {
        if rva + want.len() > size {
            bad.push(format!(
                "{:#x} ({what}): outside image",
                rva as u64 + PREFERRED
            ));
            continue;
        }
        // SAFETY: inside mapped image (size checked).
        let got = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, want.len()) };
        if got != want {
            bad.push(format!(
                "{:#x} ({what}): {got:02x?}, wanted {want:02x?}",
                rva as u64 + PREFERRED
            ));
        }
    }
    bad
}

/// Installs the 16-bit record-set overflow guard on verified retail builds.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes and no title thread runs yet.
pub unsafe fn install(base: usize, size: usize, known_build: bool) {
    let Some(mode) = parse(std::env::var("STRATA_RECSET_GUARD").ok().as_deref()) else {
        crate::log::info!("recset guard (STRATA_RECSET_GUARD=0): disabled");
        return;
    };
    if !known_build || size < COMPACT + 0x200 {
        return;
    }
    let bad = differences(base, size, CHECKS);
    if !bad.is_empty() {
        crate::log::warn!(
            "recset guard (STRATA_RECSET_GUARD): image bytes differ; skipped: {}",
            bad.join("; ")
        );
        return;
    }
    let (t0, i0) = (tsc(), Instant::now());
    std::thread::sleep(Duration::from_millis(5));
    TSC_PER_US.store(
        (tsc().wrapping_sub(t0) / (i0.elapsed().as_micros() as u64).max(1)).max(1),
        Relaxed,
    );
    BASE.store(base as u64, Relaxed);
    SIZE.store(size as u64, Relaxed);
    ACT.store(mode == Mode::Act, Relaxed);
    if let Ok(mut t) = T0.lock() {
        *t = Some(Instant::now());
    }
    // SAFETY: caller's promise; prologue checked again by `hook_entry`.
    if let Err(e) = unsafe { callhook::hook_entry(base + PUSHER, &PUSHER_PROLOGUE, e_pusher) } {
        crate::log::warn!(error = %e, "recset guard: pusher hook not placed");
        return;
    }
    PLACED.store(true, Relaxed);
    crate::log::info!(
        mode = if mode == Mode::Act { "1" } else { "report" },
        checks = CHECKS.len(),
        "recset guard (STRATA_RECSET_GUARD): installed at type-0x1a pusher 0x144e4e010"
    );
    if mode == Mode::Report {
        let _ = std::thread::Builder::new()
            .name("strata-recguard".into())
            .spawn(line_loop);
    }
}

fn line_loop() {
    let (mut p0, mut k0, mut f0, mut t) = (
        PUSHES.load(Relaxed),
        TICKS.load(Relaxed),
        frames_begun(),
        Instant::now(),
    );
    loop {
        std::thread::sleep(Duration::from_secs(5));
        let (p1, k1, f1) = (PUSHES.load(Relaxed), TICKS.load(Relaxed), frames_begun());
        let s = t.elapsed().as_secs_f64().max(1e-3);
        t = Instant::now();
        let frames = f1.saturating_sub(f0).max(1) as f64;
        let ms = k1.wrapping_sub(k0) as f64 / TSC_PER_US.load(Relaxed).max(1) as f64 / 1e3 / frames;
        let pushes = p1.wrapping_sub(p0) as f64 / s;
        (p0, k0, f0) = (p1, k1, f1);
        crate::log::info!(
            "recset guard: {s:.1} s: refused {} dropped {} would {} | 0x1a pushes/s {pushes:.0}, near {}, most used {:#x}, most count {}, resets {}, cost {ms:.4} ms/frame",
            REFUSED.load(Relaxed),
            DROPPED.load(Relaxed),
            WOULD.load(Relaxed),
            NEAR_SEEN.load(Relaxed),
            MAX_USED.load(Relaxed),
            MAX_COUNT.load(Relaxed),
            RESETS.load(Relaxed),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes() {
        assert_eq!(parse(None), Some(Mode::Act));
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("report")), Some(Mode::Report));
        assert_eq!(parse(Some(" 1 ")), Some(Mode::Act));
    }

    fn set(n: usize, cap: u16) -> (Vec<u8>, Head) {
        let mut buf = vec![0u8; usize::from(cap)];
        let used = n * 0x30;
        let start = usize::from(cap) - used;
        for i in 0..n {
            let at = start + i * 0x30;
            buf[at + 0xe] = 0x30;
            buf[at + 0xf] = 0x1a;
        }
        let base = 0x10_0000u64;
        (
            buf,
            Head {
                base,
                count: n as u16,
                used: used as u16,
                cap,
                flags: 0x5000,
            },
        )
    }

    fn rd(buf: &[u8], base: u64) -> impl Fn(u64) -> [u8; 16] + '_ {
        move |at| {
            let o = (at - base) as usize;
            buf[o..o + 16].try_into().unwrap()
        }
    }

    #[test]
    fn walk_and_oldest_half() {
        let (buf, h) = set(1364, 0xffe0);
        let recs = records(&h, rd(&buf, h.base)).unwrap();
        assert_eq!(recs.len(), 1364);
        let (kill, left) = oldest_to_kill(&recs, KEEP);
        assert!(left <= KEEP && left + 0x30 > KEEP);
        assert_eq!(kill[0], recs.last().unwrap().0);
        assert_eq!(kill.len() + (left / 0x30) as usize, 1364);
    }

    #[test]
    fn a_keys_only_value_outlives_older_unlimited_records() {
        // Newest first, as the walk gives them; the oldest is another type's.
        let mut recs: Vec<(u64, u8, u8)> = (0..1000).map(|n| (n * 0x30, 0x30, UNLIMITED)).collect();
        recs.insert(500, (0x50_0000, 0x20, 0));
        recs.push((0x60_0000, 0x20, 0x05));
        let (kill, left) = oldest_to_kill(&recs, KEEP);
        assert!(left <= KEEP);
        assert_eq!(kill[0], 999 * 0x30);
        assert!(!kill.contains(&0x50_0000) && !kill.contains(&0x60_0000));
        // Only other types left: the oldest of them go.
        let others: Vec<(u64, u8, u8)> = (0..1000).map(|n| (n * 0x30, 0x30, 0x05)).collect();
        let (kill, left) = oldest_to_kill(&others, KEEP);
        assert!(left <= KEEP && left + 0x30 > KEEP);
        assert_eq!(kill[0], 999 * 0x30);
    }

    #[test]
    fn broken_walk_is_refused() {
        let (mut buf, h) = set(10, 0x200);
        let start = 0x200 - 10 * 0x30;
        buf[start + 0x30 + 0xe] = 0x08;
        assert!(records(&h, rd(&buf, h.base)).is_none());
        let (buf, mut h) = set(10, 0x200);
        h.count = 11;
        assert!(records(&h, rd(&buf, h.base)).is_none());
    }
}
