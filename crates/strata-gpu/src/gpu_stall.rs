//! What the GPU stands still in, said while it does: Windows resets it after
//! about two seconds, and the marks then read as if all work had finished.
//! A thread of its own looks: the CPU need not be waiting on a fence when the
//! GPU stops (boot G272, lost without a report).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::pipeline_refused::work;

/// Standing still this long is reported. The longest single passes take a
/// tenth of a second.
const STILL: Duration = Duration::from_millis(700);

/// How often the marks are read.
const LOOK: Duration = Duration::from_millis(30);

/// Follows the last finished work and the fence waits that ended.
#[derive(Default)]
struct Progress {
    at: Option<((u32, u64), Instant)>,
    said: bool,
}

impl Progress {
    /// Takes what was last finished, read at `now`, and whether the GPU has
    /// work: how long it has not moved with work outstanding, once per stop.
    fn look(&mut self, done: (u32, u64), outstanding: bool, now: Instant) -> Option<Duration> {
        match self.at {
            // Idle time is no standing still.
            _ if !outstanding => {
                self.at = None;
                None
            }
            Some((at, since)) if at == done => {
                let still = now.saturating_duration_since(since);
                (!self.said && still >= STILL).then(|| {
                    self.said = true;
                    still
                })
            }
            _ => {
                self.at = Some((done, now));
                self.said = false;
                None
            }
        }
    }

    /// The stop just told was no work after all: time it again.
    fn retract(&mut self) {
        self.at = None;
        self.said = false;
    }
}

/// What the runner tells the watch; atomics only, so no submission waits.
#[derive(Default)]
struct Shared {
    stop: AtomicBool,
    /// Submissions not yet seen complete. Some stay counted after the GPU is
    /// done with them, until reaped.
    in_flight: AtomicUsize,
    /// Threads in a fence wait, and waits that ended well.
    waiting: AtomicUsize,
    waited: AtomicU64,
}

/// The watch of one runner's marks. Must be stopped before the marker buffer
/// is unmapped.
pub(crate) struct StallWatch {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

/// One thread's fence wait, for as long as it lives.
pub(crate) struct Waiting<'a>(&'a Shared);

impl Waiting<'_> {
    /// The fence signalled: the GPU got on.
    pub(crate) fn signalled(&self) {
        self.0.waited.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.waiting.fetch_sub(1, Ordering::Relaxed);
    }
}

impl StallWatch {
    /// Watches `marks`; without them (no work markers) only counts.
    pub(crate) fn start(marks: Option<crate::tdr::WorkMarks>) -> Self {
        let shared = Arc::new(Shared::default());
        let thread = marks.and_then(|marks| {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("strata-gpu-stall".into())
                .spawn(move || watch(&shared, &marks))
                .ok()
        });
        Self { shared, thread }
    }

    pub(crate) fn in_flight(&self, submissions: usize) {
        self.shared.in_flight.store(submissions, Ordering::Relaxed);
    }

    pub(crate) fn waiting(&self) -> Waiting<'_> {
        self.shared.waiting.fetch_add(1, Ordering::Relaxed);
        Waiting(&self.shared)
    }

    /// Ends the thread and waits for it.
    pub(crate) fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

impl Drop for StallWatch {
    fn drop(&mut self) {
        self.stop();
    }
}

fn watch(shared: &Shared, marks: &crate::tdr::WorkMarks) {
    let mut progress = Progress::default();
    while !shared.stop.load(Ordering::Acquire) {
        std::thread::park_timeout(LOOK);
        let (reached, finished) = marks.read();
        let waiting = shared.waiting.load(Ordering::Relaxed) > 0;
        let outstanding = waiting || shared.in_flight.load(Ordering::Relaxed) > 0;
        let done = (finished, shared.waited.load(Ordering::Relaxed));
        let Some(still) = progress.look(done, outstanding, Instant::now()) else {
            continue;
        };
        // Asked only now: it takes the locks recording takes.
        if !unfinished(waiting, (reached, finished), || {
            !work::after(finished, 1).is_empty()
        }) {
            progress.retract();
            continue;
        }
        eprintln!(
            "[strata] GPU stands still for {} ms: last work reached #{reached}, last finished #{finished} ({})",
            still.as_millis(),
            named(finished)
        );
        name_unfinished(reached, finished);
        print_events();
    }
}

/// Whether the GPU has work left. A submission still counted may be done and
/// only not reaped: then nothing is waited for and the marks show no more.
fn unfinished(waiting: bool, marks: (u32, u32), more: impl FnOnce() -> bool) -> bool {
    waiting || marks.0 != marks.1 || more()
}

/// What work `seq` is.
pub(crate) fn named(seq: u32) -> String {
    match work::pipeline_of(seq) {
        Some((id, kind)) if kind == crate::gpu_times::STEP => {
            format!("step {}", crate::gpu_times::name_of(id as u32))
        }
        Some((id, kind)) => match work::groups_of(seq) {
            Some(g) => format!("{kind} pipeline {id:016x}, groups {g:?}"),
            None => format!("{kind} pipeline {id:016x}"),
        },
        None => "unknown".into(),
    }
}

/// The work to name: what may have been running, in the order the GPU runs
/// it. That is the work after `finished`, if it leads to `reached`, the last
/// begun. If it does not (the passes of a group of mesh draws run before work
/// with lower numbers), only `reached` is known to have begun.
fn suspects(reached: u32, finished: u32, after: impl Fn(u32) -> Vec<u32>) -> Vec<u32> {
    let next = after(finished);
    if reached == finished || next.contains(&reached) {
        return next;
    }
    let mut found = vec![reached];
    found.extend(after(reached));
    found
}

/// Lists the work that may have been running when the GPU stopped; the first
/// pipeline of it that is not a step of Strata's own.
pub(crate) fn name_unfinished(reached: u32, finished: u32) -> Option<u64> {
    let mut culprit = None;
    for seq in suspects(reached, finished, |seq| work::after(seq, 24)) {
        let last = if seq == reached { " (last begun)" } else { "" };
        if let Some((id, kind)) = work::pipeline_of(seq) {
            if kind == crate::gpu_times::STEP {
                eprintln!(
                    "[strata]   not begun or unfinished #{seq}{last}: {}",
                    named(seq)
                );
                continue;
            }
            if let Some(a) = work::addresses_of(seq) {
                eprintln!("[strata]   #{seq} touches {a:x?}");
            }
            eprintln!("[strata]   unfinished #{seq}{last}: {}", named(seq));
            if culprit.is_none() && id != 0 {
                culprit = Some(id);
            }
        }
    }
    culprit
}

const KEPT: usize = 48;
static EVENTS: Mutex<VecDeque<(Instant, String)>> = Mutex::new(VecDeque::new());

/// Notes a change of the memory the GPU sees, for the report.
pub(crate) fn note(event: String) {
    let mut e = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    if e.len() == KEPT {
        e.pop_front();
    }
    e.push_back((Instant::now(), event));
}

/// Prints the changes of the last ten seconds.
pub(crate) fn print_events() {
    // Copied out: a stuck stderr must not hold up `note`.
    let events = EVENTS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for (at, event) in &events {
        let ago = at.elapsed();
        if ago < Duration::from_secs(10) {
            eprintln!("[strata]   {} ms before: {event}", ago.as_millis());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run G273: #847117 was begun and #854823 the last finished.
    #[test]
    fn work_begun_out_of_order_is_named_first() {
        let after = |seq| match seq {
            10 => vec![11, 12, 13],
            7 => vec![8, 9],
            _ => Vec::new(),
        };
        assert_eq!(suspects(12, 10, after), [11, 12, 13]);
        assert_eq!(suspects(10, 10, after), [11, 12, 13]);
        assert_eq!(suspects(7, 10, after), [7, 8, 9]);
    }

    #[test]
    fn a_stop_is_told_once_and_again_after_progress() {
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        let mut p = Progress::default();
        assert_eq!(p.look((3, 0), true, ms(0)), None);
        assert_eq!(p.look((3, 0), true, ms(600)), None);
        // Work finished is progress, and so is a fence that signalled.
        assert_eq!(p.look((4, 0), true, ms(690)), None);
        assert_eq!(p.look((4, 1), true, ms(1300)), None);
        assert_eq!(p.look((4, 1), true, ms(1900)), None);
        assert_eq!(
            p.look((4, 1), true, ms(2010)),
            Some(Duration::from_millis(710))
        );
        assert_eq!(p.look((4, 1), true, ms(3000)), None);
        assert_eq!(p.look((9, 1), true, ms(3100)), None);
        assert_eq!(
            p.look((9, 1), true, ms(3900)),
            Some(Duration::from_millis(800))
        );
    }

    #[test]
    fn an_idle_gpu_is_not_reported() {
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        let mut p = Progress::default();
        assert_eq!(p.look((4, 0), false, ms(0)), None);
        assert_eq!(p.look((4, 0), false, ms(5000)), None);
        // New work after a long rest is timed from its start.
        assert_eq!(p.look((4, 0), true, ms(9000)), None);
        assert_eq!(p.look((4, 0), true, ms(9600)), None);
        assert!(p.look((4, 0), true, ms(9700)).is_some());
        // Done but not reaped: nothing waits and the marks show no more.
        assert!(!unfinished(false, (4, 4), || false));
        assert!(unfinished(false, (5, 4), || false));
        assert!(unfinished(false, (4, 4), || true));
        assert!(unfinished(true, (4, 4), || false));
        p.retract();
        assert_eq!(p.look((4, 0), true, ms(9800)), None);
    }

    #[test]
    fn the_watch_stops_and_counts_without_marks() {
        let mut w = StallWatch::start(None);
        {
            let wait = w.waiting();
            wait.signalled();
            assert_eq!(w.shared.waiting.load(Ordering::Relaxed), 1);
        }
        assert_eq!(w.shared.waiting.load(Ordering::Relaxed), 0);
        w.stop();
        w.stop();

        static MARKS: [u32; 2] = [7, 7];
        let mut w = StallWatch::start(Some(crate::tdr::WorkMarks::of(MARKS.as_ptr())));
        w.in_flight(1);
        w.stop();
        assert!(w.thread.is_none());
    }
}
