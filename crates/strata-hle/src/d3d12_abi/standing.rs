//! Queues that stand at a wait: for a memory value a command list waits for
//! ([`crate::queue_line`]), or for a fence no queue has signalled yet. What
//! is given to such a queue is held in order, its signals too, and runs once
//! another queue's work has met the wait. The title's thread goes on
//! meanwhile: it is often the one that submits that work.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::{
    Com, CommandListInner, D3D12CommandQueueX, FenceInner, QueueInner, ThinCommandList, add_ref,
    c_void, inner, release, signal_now,
};
use crate::queue_line::{self, ValueWait};

/// What a standing queue holds, in the order the title gave it. The fences
/// are referenced until they are let go.
pub(super) enum Held {
    Value {
        wait: ValueWait,
        /// The moment in the giving thread's writes ([`queue_line::now`]).
        arrived: (ThreadId, u64),
        since: Option<Instant>,
    },
    Fence {
        fence: usize,
        value: u64,
        since: Option<Instant>,
    },
    Lists {
        lists: Vec<ThinCommandList>,
        by: ThreadId,
    },
    Signal {
        fence: usize,
        value: u64,
    },
}

pub(super) type Line = Mutex<VecDeque<Held>>;

/// The queues that hold something, each with a reference, and since when.
static STANDING: Mutex<Vec<(usize, Instant)>> = Mutex::new(Vec::new());
static COUNT: AtomicUsize = AtomicUsize::new(0);
static WAKE: Condvar = Condvar::new();

/// Waits passed because nothing met them, and queues that stood.
static GIVEN_UP: AtomicU64 = AtomicU64::new(0);
static STOOD: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);

/// Submissions running now, and when the last one ended.
static RUNNING: AtomicUsize = AtomicUsize::new(0);
static LAST_WORK: Mutex<Option<Instant>> = Mutex::new(None);

/// A wait is given up when nothing met it for this long and no queue ran
/// anything either: its write is not coming.
const GIVE_UP: Duration = Duration::from_secs(2);
/// As [`GIVE_UP`] once that has happened [`OFTEN`] times: values that never
/// come may be waited for every frame.
const GIVE_UP_SOON: Duration = Duration::from_millis(100);
const OFTEN: u64 = 4;

fn patience(given_up: u64) -> Duration {
    if given_up < OFTEN {
        GIVE_UP
    } else {
        GIVE_UP_SOON
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// While a submission is replayed.
pub(super) struct Running;

impl Running {
    pub(super) fn enter() -> Self {
        RUNNING.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        *lock(&LAST_WORK) = Some(Instant::now());
        RUNNING.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Whether nothing has met a wait stood at since `since` for so long that it
/// is passed.
fn overdue(
    since: Instant,
    last_work: Option<Instant>,
    running: bool,
    now: Instant,
    patience: Duration,
) -> bool {
    let quiet = |t: Instant| now.saturating_duration_since(t) >= patience;
    !running && quiet(since) && last_work.is_none_or(quiet)
}

fn overdue_now(since: &mut Option<Instant>) -> bool {
    let now = Instant::now();
    let since = *since.get_or_insert(now);
    overdue(
        since,
        *lock(&LAST_WORK),
        RUNNING.load(Ordering::Acquire) != 0,
        now,
        patience(GIVEN_UP.load(Ordering::Relaxed)),
    )
}

fn engine(q: &QueueInner) -> Option<&D3D12CommandQueueX> {
    // SAFETY: the engine lives as long as its queue.
    q.engine.as_ref().map(|e| unsafe { &*e.0 })
}

/// Registers `this` as standing (once).
fn stand(this: *mut c_void) {
    static WATCHER: std::sync::Once = std::sync::Once::new();
    WATCHER.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("strata-queue-line".into())
            .spawn(watch);
    });
    let mut standing = lock(&STANDING);
    if !standing.iter().any(|&(p, _)| p == this as usize) {
        // SAFETY: a live queue; released when it stands no more.
        unsafe { add_ref(this) };
        standing.push((this as usize, Instant::now()));
        COUNT.store(standing.len(), Ordering::Release);
        STOOD.fetch_add(1, Ordering::Relaxed);
    }
    drop(standing);
    WAKE.notify_one();
}

/// Holds the submitted `lists` when the queue stands at a wait, or one of
/// them has a wait nothing has met, and runs what can run. `false`: none of
/// that, the caller runs them. The queue's submission lock is held.
pub(super) fn take(this: *mut c_void, q: &QueueInner, lists: &[*mut c_void]) -> bool {
    let Some(e) = engine(q) else {
        return false;
    };
    let standing = !lock(&q.held).is_empty();
    let arrived = (std::thread::current().id(), queue_line::now());
    let mut before = HashMap::new();
    let mut any = standing;
    let mut cuts = Vec::with_capacity(lists.len());
    for &p in lists {
        // SAFETY: the title's closed lists.
        let Some(l) = (unsafe { inner::<CommandListInner>(p) }) else {
            continue;
        };
        let thin = lock(&l.thin);
        let parts = queue_line::cut(&thin, &mut before, |w| {
            queue_line::met(
                w,
                arrived.1,
                e.read_label(w.va, w.wide),
                e.gpu_runner.as_deref(),
            )
        });
        any |= parts.is_some();
        cuts.push((l, parts));
    }
    if !any {
        return false;
    }
    {
        let mut held = lock(&q.held);
        let mut run = Vec::new();
        for (l, parts) in cuts {
            let parts = parts.unwrap_or_else(|| {
                let thin = lock(&l.thin);
                let mut whole = ThinCommandList::new();
                for cmd in thin.commands() {
                    whole.push(cmd.clone());
                }
                whole.hoisted_clamps = thin.hoisted_clamps.clone();
                vec![(None, whole)]
            });
            for (wait, part) in parts {
                if let Some(wait) = wait {
                    held.push_back(Held::Lists {
                        lists: std::mem::take(&mut run),
                        by: arrived.0,
                    });
                    held.push_back(Held::Value {
                        wait,
                        arrived,
                        since: None,
                    });
                }
                run.push(part);
            }
        }
        held.push_back(Held::Lists {
            lists: run,
            by: arrived.0,
        });
    }
    advance(q);
    if !lock(&q.held).is_empty() {
        if !standing {
            first_few(q);
        }
        stand(this);
    }
    true
}

/// Holds a signal behind what the queue stands at. `false`: it does not
/// stand. The queue's submission lock is held.
pub(super) fn take_signal(q: &QueueInner, fence: *mut c_void, value: u64) -> bool {
    let mut held = lock(&q.held);
    if held.is_empty() {
        return false;
    }
    // SAFETY: the title's fence; released once signalled.
    unsafe { add_ref(fence) };
    held.push_back(Held::Signal {
        fence: fence as usize,
        value,
    });
    true
}

/// Whether work of this thread's may go behind `fence` reaching `value`: it
/// has, or this thread's own signal for it is with the card already.
fn fence_met(fence: usize, value: u64) -> bool {
    // SAFETY: a referenced fence.
    unsafe { inner::<FenceInner>(fence as *mut c_void) }.is_none_or(|f| f.reached_for_queue(value))
}

/// Puts the queue behind `fence` reaching `value`. The queue's submission
/// lock is held.
pub(super) fn take_wait(this: *mut c_void, q: &QueueInner, fence: *mut c_void, value: u64) {
    let mut held = lock(&q.held);
    if held.is_empty() && fence_met(fence as usize, value) {
        drop(held);
        order(q);
        return;
    }
    // SAFETY: the title's fence; released once the wait is over.
    unsafe { add_ref(fence) };
    held.push_back(Held::Fence {
        fence: fence as usize,
        value,
        since: None,
    });
    drop(held);
    stand(this);
}

/// Orders all work after a wait behind all work before it.
fn order(q: &QueueInner) {
    if let Some(runner) = engine(q).and_then(|e| e.gpu_runner.as_ref()) {
        runner.mark_compute_barrier_needed();
        runner.push_memory_barrier(0, 0);
    }
}

/// Runs what the queue holds up to the first wait nothing has met. The
/// queue's submission lock is held. Whether anything went on.
fn advance(q: &QueueInner) -> bool {
    let Some(e) = engine(q) else {
        return false;
    };
    let lost = || e.gpu_runner.as_ref().is_some_and(|r| r.is_device_lost());
    let me = std::thread::current().id();
    let mut moved = false;
    loop {
        let next = {
            let mut held = lock(&q.held);
            let go = match held.front_mut() {
                None => return moved,
                Some(Held::Value {
                    wait,
                    arrived,
                    since,
                }) => {
                    let at = if arrived.0 == me { arrived.1 } else { u64::MAX };
                    let there = e.read_label(wait.va, wait.wide);
                    queue_line::met(wait, at, there, e.gpu_runner.as_deref())
                        || lost()
                        || overdue_now(since) && {
                            give_up(&format!("{wait:x?}, there: {there:x?}"));
                            true
                        }
                }
                Some(Held::Fence {
                    fence,
                    value,
                    since,
                }) => {
                    fence_met(*fence, *value)
                        || lost()
                        || overdue_now(since) && {
                            give_up(&format!("fence {fence:#x} at {value}"));
                            true
                        }
                }
                Some(Held::Lists { .. } | Held::Signal { .. }) => true,
            };
            if !go {
                return moved;
            }
            held.pop_front()
        };
        moved = true;
        match next {
            None => {}
            Some(Held::Value { .. }) => order(q),
            Some(Held::Fence { fence, .. }) => {
                order(q);
                // SAFETY: referenced by `take_wait`.
                unsafe { release(fence as *mut c_void) };
            }
            Some(Held::Lists { mut lists, by }) => {
                // What the replay reads on the CPU it waits for by its own
                // thread's notes: another's work must be over.
                if by != me
                    && let Some(runner) = e.gpu_runner.as_ref()
                    && runner.has_in_flight()
                {
                    let _ = runner.wait_in_flight();
                }
                if lost() {
                    continue;
                }
                let _running = Running::enter();
                if lists.len() == 1 {
                    e.execute_prepared_thin(&lists.remove(0));
                } else {
                    e.execute_command_lists(lists);
                }
            }
            Some(Held::Signal { fence, value }) => {
                let fence = fence as *mut c_void;
                // SAFETY: referenced by `take_signal`.
                unsafe {
                    signal_now(q, fence, value);
                    release(fence);
                }
            }
        }
    }
}

/// Names what the first queues stood at.
fn first_few(q: &QueueInner) {
    static N: AtomicU64 = AtomicU64::new(0);
    if let Some(Held::Value { wait, .. }) = lock(&q.held).front()
        && N.fetch_add(1, Ordering::Relaxed) < 6
    {
        crate::crash::log_line(&format!(
            "queue of type {} stands at {wait:x?}",
            q.desc.list_type
        ));
    }
}

fn give_up(what: &str) {
    let n = GIVEN_UP.fetch_add(1, Ordering::Relaxed);
    if n < 8 || n.is_power_of_two() {
        crate::crash::log_line(&format!(
            "queue wait given up after {} ms without a write that meets it ({} so far): {what}",
            patience(n).as_millis(),
            n + 1
        ));
    }
}

/// How often queues stood since the last call, and what was given up so far.
pub(crate) fn take_summary() -> String {
    format!(
        "queues stood {} times, longest {:.1} ms, {} waits given up",
        STOOD.swap(0, Ordering::Relaxed),
        LONGEST_US.swap(0, Ordering::Relaxed) as f64 / 1000.0,
        GIVEN_UP.load(Ordering::Relaxed)
    )
}

/// After work or a signal of any queue: lets the standing queues go on as
/// far as they can. No queue's submission lock may be held.
pub(super) fn go_on() {
    while COUNT.load(Ordering::Acquire) != 0 {
        let queues: Vec<usize> = {
            let standing = lock(&STANDING);
            for &(p, _) in standing.iter() {
                // SAFETY: referenced while it stands.
                unsafe { add_ref(p as *mut c_void) };
            }
            standing.iter().map(|&(p, _)| p).collect()
        };
        let mut moved = false;
        for p in queues {
            let this = p as *mut c_void;
            // SAFETY: referenced above.
            let q = unsafe { &Com::<QueueInner>::from(this).inner };
            {
                let _submission = lock(&q.submission);
                moved |= advance(q);
                // The other threads see what this one recorded in memory
                // only: it goes to the card while a queue stands.
                if let Some(runner) = engine(q).and_then(|e| e.gpu_runner.as_ref())
                    && runner.batch_pending()
                    && runner.flush_batch_async().is_err()
                {
                    let _ = runner.flush_batch();
                }
                if lock(&q.held).is_empty() {
                    let mut standing = lock(&STANDING);
                    if let Some(at) = standing.iter().position(|&(s, _)| s == p) {
                        let (_, since) = standing.swap_remove(at);
                        LONGEST_US.fetch_max(since.elapsed().as_micros() as u64, Ordering::Relaxed);
                        COUNT.store(standing.len(), Ordering::Release);
                        // SAFETY: the reference `stand` took.
                        unsafe { release(this) };
                    }
                }
            }
            // SAFETY: the reference taken above.
            unsafe { release(this) };
        }
        if !moved {
            return;
        }
    }
}

/// Before what does not go through the line (a present, tile mappings):
/// gives the queue a moment to run what it was given before.
pub(super) fn settle(q: &QueueInner) {
    let started = Instant::now();
    while !lock(&q.held).is_empty() {
        go_on();
        if started.elapsed() > Duration::from_millis(50) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                crate::crash::log_line(
                    "a frame or tile mapping went ahead of a queue that stands at a wait",
                );
            });
            return;
        }
        if !lock(&q.held).is_empty() {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

/// Lets queues go on whose wait the card, or the title's own store, has met
/// with no submission after it, and gives waits up.
fn watch() {
    loop {
        {
            let mut standing = lock(&STANDING);
            while standing.is_empty() {
                standing = WAKE.wait(standing).unwrap_or_else(|e| e.into_inner());
            }
        }
        std::thread::sleep(Duration::from_millis(1));
        go_on();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wait_is_given_up_only_when_all_queues_were_quiet() {
        let start = Instant::now();
        let late = start + GIVE_UP + Duration::from_millis(1);
        let overdue = |since, work, running, now| overdue(since, work, running, now, GIVE_UP);
        assert!(!overdue(start, None, false, start));
        assert!(overdue(start, None, false, late));
        // A long submission (pipelines being made) may still write it.
        assert!(!overdue(start, None, true, late));
        assert!(!overdue(start, Some(late), false, late));
        assert!(overdue(start, Some(start), false, late));
        assert_eq!(patience(OFTEN - 1), GIVE_UP);
        assert_eq!(patience(OFTEN), GIVE_UP_SOON);
    }
}
