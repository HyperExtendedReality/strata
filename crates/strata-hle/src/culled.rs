//! Work the title's culling left nothing of, not prepared for the card
//! (`STRATA_SKIP_CULLED=0` turns it off).
//!
//! The title culls on the GPU: its batch culls test every cluster against the
//! camera's and each shadow's frustum and against the depth pyramid, and put
//! how many are left in the record an indirect draw reads. On the console a
//! record of zero costs next to nothing. Here every draw had its descriptors,
//! targets and memory worked out by the replay thread first (some 35 us each,
//! 3,500 mesh draws a frame in run G316), whether anything was left or not.
//!
//! A record may only be looked at when no GPU work still writes it. Then zero is
//! what the card would have read, and the draw is left out: the picture is the
//! same. Where the culling has not run yet, waiting for it may cost more than
//! the draws behind it. So each wait is tried: what it took, against what the
//! draws left out because of it would have ([`Book`]), by the shader waited for.
//! `STRATA_SKIP_CULLED=nowait` never waits.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use strata_shader::fast_hash::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    NoWait,
    Wait,
}

fn asked(set: Option<&str>) -> Mode {
    match set.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("nowait") => Mode::NoWait,
        _ => Mode::Wait,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| asked(crate::envx::var("STRATA_SKIP_CULLED").ok().as_deref()))
}

/// Records of one execution looked at; one of more goes to the card as it is.
pub(crate) const MOST_RECORDS: u32 = 16;

/// Whether none of the records in `words`, `stride` bytes apart, asks for work.
/// A mesh dispatch (`mesh`) has one dimension, a dispatch three, a draw its
/// vertices and instances.
pub(crate) fn nothing_in(words: &[u32], stride: u32, kind: Kind) -> bool {
    words.chunks(stride as usize / 4).all(|r| {
        let zero = |n: usize| r.iter().take(n).any(|&v| v == 0);
        match kind {
            Kind::Mesh => zero(1),
            Kind::Dispatch => zero(3),
            Kind::Draw => zero(2),
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Mesh,
    Dispatch,
    Draw,
}

/// Tries of a wait before it is judged.
const TRIES: u32 = 6;
/// How long a wait that did not pay is left alone; twice as long each time it
/// is tried again for nothing, up to [`MOST_REST`]. (Five seconds for good cost
/// up to 4 % of the replay's time in run G317, where none of them paid.)
const REST: Duration = Duration::from_secs(5);
const MOST_REST: Duration = Duration::from_secs(160);
/// A wait has to save this much more than it takes.
const MARGIN: f64 = 1.25;

#[derive(Default)]
struct Page {
    tries: u32,
    /// Microseconds, a running mean each.
    paid: f64,
    saved: f64,
    again: Option<Instant>,
    /// Tries since it last paid, once given up.
    vain: u32,
}

impl Page {
    fn pays(&self) -> bool {
        self.saved > self.paid * MARGIN
    }
}

/// What the waits for each shader took and saved.
#[derive(Default)]
pub(crate) struct Book {
    pages: HashMap<u64, Page>,
    /// The last wait: for which shader, its microseconds, draws left out since.
    open: Option<(u64, f64, u32)>,
    /// What preparing one mesh draw takes, microseconds.
    each: f64,
}

impl Book {
    /// Whether to wait for the unfinished work of shader `by`. What the wait
    /// before came to is settled first: from here on its culling says nothing.
    pub(crate) fn wait_for(&mut self, by: u64, now: Instant) -> bool {
        self.settle();
        let page = self.pages.entry(by).or_default();
        if page.tries < TRIES || page.pays() {
            page.vain = 0;
            return true;
        }
        if page.again.is_none_or(|t| now >= t) {
            page.again = Some(now + (REST * (1 << page.vain.min(5))).min(MOST_REST));
            page.vain += 1;
            return true;
        }
        false
    }

    pub(crate) fn waited(&mut self, by: u64, took: Duration) {
        self.open = Some((by, took.as_secs_f64() * 1e6, 0));
    }

    pub(crate) fn left_out(&mut self) {
        if let Some(open) = &mut self.open {
            open.2 += 1;
        }
    }

    /// A mesh draw that was prepared took this long.
    pub(crate) fn prepared(&mut self, took: Duration) {
        // (One that built a pipeline or waited says nothing of the others.)
        let us = (took.as_secs_f64() * 1e6).min(200.0);
        self.each = if self.each == 0.0 {
            us
        } else {
            self.each + (us - self.each) / 64.0
        };
    }

    fn settle(&mut self) {
        let Some((by, paid, left_out)) = self.open.take() else {
            return;
        };
        let saved = f64::from(left_out) * self.each;
        let page = self.pages.entry(by).or_default();
        page.tries = page.tries.saturating_add(1);
        let part = if page.tries == 1 { 1.0 } else { 0.25 };
        page.paid += (paid - page.paid) * part;
        page.saved += (saved - page.saved) * part;
    }

    fn told(&self) -> String {
        let mut pages: Vec<_> = self.pages.iter().collect();
        pages.sort_by(|a, b| b.1.saved.total_cmp(&a.1.saved));
        let pages = pages.iter().take(6).map(|(by, p)| {
            let name = match by {
                0 => "a copy or an image".to_string(),
                by => crate::cull_first::name_of_spirv(**by).unwrap_or(format!("{by:016x}")),
            };
            format!(
                "{name}: takes {:.0} us, saves {:.0} us, {}",
                p.paid,
                p.saved,
                if p.pays() { "kept" } else { "given up" }
            )
        });
        format!(
            "a mesh draw takes {:.1} us to prepare; waits [{}]",
            self.each,
            pages.collect::<Vec<_>>().join(" | ")
        )
    }
}

thread_local! {
    static BOOK: std::cell::RefCell<Book> = std::cell::RefCell::new(Book::default());
}

pub(crate) fn book<R>(f: impl FnOnce(&mut Book) -> R) -> R {
    BOOK.with_borrow_mut(f)
}

/// By [`Kind`]: left out, with work, not known in time.
static SEEN: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];
static WAITS: AtomicU64 = AtomicU64::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);

/// `Some(true)`: left out; `Some(false)`: has work; `None`: not known.
pub(crate) fn note(kind: Kind, empty: Option<bool>) {
    let at = match empty {
        Some(true) => 0,
        Some(false) => 1,
        None => 2,
    };
    SEEN[kind as usize][at].fetch_add(1, Relaxed);
}

pub(crate) fn note_wait(took: Duration) {
    WAITS.fetch_add(1, Relaxed);
    WAITED_US.fetch_add(took.as_micros() as u64, Relaxed);
}

/// What was left out since the last call.
pub(crate) fn report() -> Option<String> {
    let [mesh, dispatch, draw] = SEEN
        .each_ref()
        .map(|k| k.each_ref().map(|n| n.swap(0, Relaxed)));
    if [mesh, dispatch, draw].iter().flatten().all(|&n| n == 0) {
        return None;
    }
    let of = |[empty, work, unknown]: [u64; 3]| {
        format!("{empty} left out, {work} with work, {unknown} not known in time")
    };
    Some(format!(
        "culled by the title: mesh draws {}; dispatches {}; draws {}; {} waits took {} ms; {}",
        of(mesh),
        of(dispatch),
        of(draw),
        WAITS.swap(0, Relaxed),
        WAITED_US.swap(0, Relaxed) / 1000,
        book(|b| b.told())
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_without_work_is_known_by_its_kind() {
        // The title's tessellation cull writes (x, 0, 0, 0): x groups.
        assert!(!nothing_in(&[5, 0, 0, 0], 16, Kind::Mesh));
        assert!(nothing_in(&[0, 1, 1, 0], 16, Kind::Mesh));
        assert!(nothing_in(&[5, 0, 1], 12, Kind::Dispatch));
        assert!(!nothing_in(&[5, 1, 1], 12, Kind::Dispatch));
        assert!(nothing_in(&[3, 0, 9, 9], 16, Kind::Draw));
        assert!(!nothing_in(&[3, 1, 0, 0], 16, Kind::Draw));
        // One of several is enough.
        assert!(!nothing_in(&[0, 1, 1, 2, 1, 1], 12, Kind::Dispatch));
        assert_eq!(asked(None), Mode::Wait);
        assert_eq!(asked(Some(" 0 ")), Mode::Off);
        assert_eq!(asked(Some("nowait")), Mode::NoWait);
    }

    #[test]
    fn a_wait_is_kept_only_while_it_pays() {
        let mut b = Book::default();
        let mut now = Instant::now();
        b.prepared(Duration::from_micros(40));
        let turn = |b: &mut Book, now, by, took, empty| {
            let wait = b.wait_for(by, now);
            if wait {
                b.waited(by, Duration::from_micros(took));
                (0..empty).for_each(|_| b.left_out());
            }
            wait
        };
        // 100 draws of 40 us for a wait of 1 ms; 5 for one of 1 ms.
        for i in 0..20 {
            assert!(turn(&mut b, now, 7, 1000, 100), "turn {i}");
            assert_eq!(turn(&mut b, now, 9, 1000, 5), i <= TRIES, "turn {i}");
        }
        // Given up, it is tried now and then, and taken up when it pays.
        now += REST;
        assert!(turn(&mut b, now, 9, 1000, 1000));
        assert!(turn(&mut b, now, 9, 1000, 1000));
        // Tried for nothing, it is left alone longer each time.
        let mut c = Book::default();
        let mut tries = 0;
        for s in 0..600 {
            tries += u32::from(turn(&mut c, now + Duration::from_secs(s), 3, 90_000, 0));
        }
        assert_eq!(tries, TRIES + 8, "5, 10, 20 .. 160 s apart");
        // One that stops paying is given up.
        for _ in 0..20 {
            turn(&mut b, now, 7, 90_000, 100);
        }
        assert!(!b.wait_for(7, now));
    }
}
