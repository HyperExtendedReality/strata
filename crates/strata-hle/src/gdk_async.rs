//! `XTaskQueue` and `XAsync` as the GDK defines them (`XTaskQueue.h`,
//! `XAsync.h`, `XAsyncProvider.h`).
//!
//! * Queues are real handles (reference-counted) with a work and a
//!   completion port; a composite queue shares another queue's ports.
//! * Ports dispatch as their mode says: `ThreadPool` (Strata's worker
//!   pool), `SerializedThreadPool` (one item at a time on the pool),
//!   `Manual` (`XTaskQueueDispatch`), `Immediate` (on the submitting thread).
//! * Delayed callbacks, waiters on a Win32 handle, monitors (told of every
//!   submission), `XTaskQueueTerminate` (pending items run cancelled), and
//!   the process default queue.
//! * `XAsyncBegin` / `XAsyncSchedule` / `XAsyncComplete` / `XAsyncGetResult`
//!   drive a title's own providers (`XAsyncOp` Begin, DoWork, GetResult,
//!   Cancel, Cleanup); `XAsyncRun` wraps a work callback. Blocks Strata's
//!   own functions complete (`gdk_services`) answer the same status calls.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::gdk_services::{E_ABORT, E_INVALIDARG, E_PENDING, S_OK, XAsyncBlock};

const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007A_u32 as i32;
const E_HANDLE: i32 = 0x8007_0006_u32 as i32;
const E_OUTOFMEMORY: i32 = 0x8007_000E_u32 as i32;
#[cfg(not(windows))]
const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;
const QUEUE_MAGIC: u64 = 0x5354_5251_5545_5545; // "STRQUEUE"

type NativeCallback = unsafe extern "system" fn(*mut c_void, bool);
type TerminatedCallback = unsafe extern "system" fn(*mut c_void);
type MonitorCallback = unsafe extern "system" fn(*mut c_void, *mut Queue, u32);

/// What a port runs: a title callback `(context, canceled)` or Strata's own.
enum Work {
    Native(NativeCallback, usize),
    Rust(Box<dyn FnOnce(bool) + Send>),
}

impl Work {
    fn run(self, canceled: bool) {
        match self {
            // SAFETY: a title callback with its own context.
            Work::Native(f, ctx) => unsafe { f(ctx as *mut c_void, canceled) },
            Work::Rust(f) => f(canceled),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    ThreadPool,
    SerializedThreadPool,
    Manual,
    Immediate,
}

impl Mode {
    fn from_raw(m: u32) -> Option<Self> {
        Some(match m {
            0 => Mode::ThreadPool,
            1 => Mode::SerializedThreadPool,
            2 => Mode::Manual,
            3 => Mode::Immediate,
            _ => return None,
        })
    }
}

/// A queued callback tagged with the ID of the `Queue` handle through which it
/// was submitted, so terminating a composite queue cancels only its own pending
/// items without disturbing items owned by the underlying source queue(s).
struct QueuedWork {
    owner_queue_id: u64,
    work: Work,
}

/// One port of a queue.
pub struct Port {
    mode: Mode,
    items: Mutex<VecDeque<QueuedWork>>,
    ready: Condvar,
    /// A serialized port has a pool job draining it.
    draining: AtomicBool,
}

impl Port {
    fn new(mode: Mode) -> Arc<Self> {
        Arc::new(Self {
            mode,
            items: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            draining: AtomicBool::new(false),
        })
    }

    fn submit(self: &Arc<Self>, owner_queue_id: u64, w: Work) {
        match self.mode {
            Mode::Immediate => w.run(false),
            Mode::ThreadPool => pool().spawn(Box::new(move || w.run(false))),
            Mode::Manual => {
                self.items
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_back(QueuedWork {
                        owner_queue_id,
                        work: w,
                    });
                self.ready.notify_one();
            }
            Mode::SerializedThreadPool => {
                self.items
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_back(QueuedWork {
                        owner_queue_id,
                        work: w,
                    });
                if !self.draining.swap(true, Ordering::AcqRel) {
                    let port = Arc::clone(self);
                    pool().spawn(Box::new(move || port.drain_serial()));
                }
            }
        }
    }

    fn drain_serial(&self) {
        loop {
            let next = self
                .items
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front();
            match next {
                Some(item) => item.work.run(false),
                None => {
                    self.draining.store(false, Ordering::Release);
                    // An item may have arrived between the pop and the store.
                    if self
                        .items
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_empty()
                        || self.draining.swap(true, Ordering::AcqRel)
                    {
                        return;
                    }
                }
            }
        }
    }

    /// `XTaskQueueDispatch` on a manual port: one item, waiting up to `timeout`.
    fn dispatch(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut items = self.items.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = items.pop_front() {
                drop(items);
                item.work.run(false);
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            items = self
                .ready
                .wait_timeout(items, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// Cancel only pending items owned by `owner_queue_id`, preserving items
    /// submitted through other queues sharing this port.
    fn cancel_pending_for(&self, owner_queue_id: u64) {
        let canceled: Vec<Work> = {
            let mut items = self.items.lock().unwrap_or_else(|e| e.into_inner());
            let mut kept = VecDeque::with_capacity(items.len());
            let mut to_cancel = Vec::new();
            while let Some(item) = items.pop_front() {
                if item.owner_queue_id == owner_queue_id {
                    to_cancel.push(item.work);
                } else {
                    kept.push_back(item);
                }
            }
            *items = kept;
            to_cancel
        };
        for w in canceled {
            w.run(true);
        }
    }
}

struct QueueLifecycle {
    terminated: bool,
    in_flight: usize,
}

/// Decrements a queue's `in_flight` count when a submitted work item finishes
/// (whether executed normally or cancelled), waking any `XTaskQueueTerminate`
/// waiter when the last item drains.
struct InFlightGuard {
    lifecycle: Arc<(Mutex<QueueLifecycle>, Condvar)>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let (mu, cv) = &*self.lifecycle;
        let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
        st.in_flight = st.in_flight.saturating_sub(1);
        if st.in_flight == 0 {
            cv.notify_all();
        }
    }
}

/// `XTaskQueueHandle` points at one of these.
#[repr(C)]
pub struct Queue {
    magic: u64,
    id: u64,
    refs: AtomicU32,
    work: Arc<Port>,
    completion: Arc<Port>,
    monitors: Mutex<Vec<(u64, MonitorCallback, usize)>>,
    has_monitors: AtomicBool,
    waiters: Mutex<HashMap<u64, Arc<AtomicBool>>>,
    lifecycle: Arc<(Mutex<QueueLifecycle>, Condvar)>,
    is_composite: bool,
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
static NEXT_QUEUE_ID: AtomicU64 = AtomicU64::new(1);

fn queue<'a>(h: *mut Queue) -> Option<&'a Queue> {
    if h.is_null() {
        return None;
    }
    // SAFETY: a handle Strata made checks out by its magic.
    let q = unsafe { &*h };
    (q.magic == QUEUE_MAGIC).then_some(q)
}

fn new_queue(work: Arc<Port>, completion: Arc<Port>) -> *mut Queue {
    new_queue_inner(work, completion, false)
}

fn new_queue_inner(work: Arc<Port>, completion: Arc<Port>, is_composite: bool) -> *mut Queue {
    Box::into_raw(Box::new(Queue {
        magic: QUEUE_MAGIC,
        id: NEXT_QUEUE_ID.fetch_add(1, Ordering::Relaxed),
        refs: AtomicU32::new(1),
        work,
        completion,
        monitors: Mutex::new(Vec::new()),
        has_monitors: AtomicBool::new(false),
        waiters: Mutex::new(HashMap::new()),
        lifecycle: Arc::new((
            Mutex::new(QueueLifecycle {
                terminated: false,
                in_flight: 0,
            }),
            Condvar::new(),
        )),
        is_composite,
    }))
}

impl Queue {
    fn port(&self, p: u32) -> Option<&Arc<Port>> {
        match p {
            0 => Some(&self.work),
            1 => Some(&self.completion),
            _ => None,
        }
    }

    fn submit(&self, handle: *mut Queue, port: u32, w: Work) -> i32 {
        let Some(p) = self.port(port) else {
            return E_INVALIDARG;
        };
        let mut pending = Some(w);
        let buffered = matches!(p.mode, Mode::Manual | Mode::SerializedThreadPool);
        {
            let (mu, _) = &*self.lifecycle;
            let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
            if st.terminated {
                drop(st);
                pending.take().unwrap().run(true);
                return E_ABORT;
            }
            st.in_flight += 1;
            let guard = InFlightGuard {
                lifecycle: Arc::clone(&self.lifecycle),
            };
            let w = pending.take().unwrap();
            pending = Some(Work::Rust(Box::new(move |canceled| {
                let _guard = guard;
                w.run(canceled);
            })));
            // A terminating queue must not scan a buffered port between
            // admission and insertion: it would miss the work and wait
            // forever for an item no thread will dispatch.
            if buffered {
                p.submit(self.id, pending.take().unwrap());
            }
        }
        let monitors = if self.has_monitors.load(Ordering::Acquire) {
            self.monitors
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        } else {
            Vec::new()
        };
        // Immediate callbacks can reenter the queue, so never run them while
        // holding the lifecycle lock. Thread-pool jobs likewise run outside it.
        if let Some(wrapped) = pending {
            p.submit(self.id, wrapped);
        }
        for (_, cb, ctx) in monitors {
            // SAFETY: a title monitor callback with its context.
            unsafe { cb(ctx as *mut c_void, handle, port) };
        }
        S_OK
    }

    /// Admits work that will be delivered later (delayed callbacks, waiters):
    /// it counts as in flight from now on, so `XTaskQueueTerminate` waits for
    /// it and never reports termination while it can still run. Returns the
    /// guarded work, or `None` when the queue is already terminated (the
    /// work is handed back untouched for the caller to dispose of).
    fn admit_later(&self, w: Work) -> Result<Work, Work> {
        let (mu, _) = &*self.lifecycle;
        let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
        if st.terminated {
            return Err(w);
        }
        st.in_flight += 1;
        let guard = InFlightGuard {
            lifecycle: Arc::clone(&self.lifecycle),
        };
        Ok(Work::Rust(Box::new(move |canceled| {
            let _guard = guard;
            w.run(canceled);
        })))
    }

    /// Delivers work admitted by [`Self::admit_later`] to `port`. Work that
    /// reaches a terminated queue runs cancelled, before the termination
    /// callback (it is still counted in flight).
    fn deliver_admitted(&self, handle: *mut Queue, port: u32, admitted: Work) {
        let Some(p) = self.port(port) else {
            admitted.run(true);
            return;
        };
        let buffered = matches!(p.mode, Mode::Manual | Mode::SerializedThreadPool);
        let mut pending = Some(admitted);
        {
            let (mu, _) = &*self.lifecycle;
            let st = mu.lock().unwrap_or_else(|e| e.into_inner());
            if st.terminated {
                drop(st);
                pending.take().unwrap().run(true);
                return;
            }
            // Same rule as `submit`: insert into a buffered port while the
            // lifecycle lock excludes a concurrent termination scan.
            if buffered {
                p.submit(self.id, pending.take().unwrap());
            }
        }
        let monitors = if self.has_monitors.load(Ordering::Acquire) {
            self.monitors
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        } else {
            Vec::new()
        };
        if let Some(w) = pending {
            p.submit(self.id, w);
        }
        for (_, cb, ctx) in monitors {
            // SAFETY: a title monitor callback with its context.
            unsafe { cb(ctx as *mut c_void, handle, port) };
        }
    }

    /// Submits `w` after `delay`. The item is admitted now: termination wakes
    /// the timer early and runs it cancelled, and terminate waits for it.
    fn submit_delayed(&self, handle: *mut Queue, port: u32, delay: Duration, w: Work) -> i32 {
        if self.port(port).is_none() {
            return E_INVALIDARG;
        }
        let admitted = match self.admit_later(w) {
            Ok(admitted) => admitted,
            Err(w) => {
                w.run(true);
                return E_ABORT;
            }
        };
        // The timer thread holds a reference so the handle stays valid.
        self.refs.fetch_add(1, Ordering::AcqRel);
        let lifecycle = Arc::clone(&self.lifecycle);
        let hq = handle as usize;
        let spawned = std::thread::Builder::new()
            .name("strata-taskq-delay".into())
            .spawn(move || {
                let deadline = Instant::now() + delay;
                {
                    let (mu, cv) = &*lifecycle;
                    let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
                    while !st.terminated {
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        st = cv
                            .wait_timeout(st, deadline - now)
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                    }
                }
                // SAFETY: the reference taken above keeps the handle valid;
                // queue allocations are never freed.
                let q = unsafe { &*(hq as *const Queue) };
                q.deliver_admitted(hq as *mut Queue, port, admitted);
                unsafe { xtq_close(hq as *mut Queue) };
            });
        match spawned {
            Ok(_) => S_OK,
            Err(_) => {
                // The closure (and its in-flight guard) was dropped without
                // running the callback; report the failure instead.
                self.refs.fetch_sub(1, Ordering::AcqRel);
                E_OUTOFMEMORY
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The worker pool
// ---------------------------------------------------------------------------

type Job = Box<dyn FnOnce() + Send>;

const MAX_POOL_WORKERS: usize = 64;

struct Pool {
    jobs: Mutex<VecDeque<Job>>,
    ready: Condvar,
    idle: std::sync::atomic::AtomicUsize,
    workers: std::sync::atomic::AtomicUsize,
}

impl Pool {
    fn spawn_worker(&'static self, id: usize) {
        let spawned = std::thread::Builder::new()
            .name(format!("strata-taskq-{id}"))
            .spawn(move || {
                crate::cpu_topology::apply_primary_ccd_affinity();
                loop {
                    let job = {
                        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        self.idle.fetch_add(1, Ordering::AcqRel);
                        let job = loop {
                            if let Some(j) = jobs.pop_front() {
                                break j;
                            }
                            jobs = self.ready.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        };
                        self.idle.fetch_sub(1, Ordering::AcqRel);
                        job
                    };
                    job();
                }
            });
        if spawned.is_err() {
            self.workers.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn spawn(&'static self, job: Job) {
        let queued = {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            jobs.push_back(job);
            jobs.len()
        };
        // Grow on starvation: if queued jobs exceed idle workers (e.g. callbacks
        // blocking on other callbacks), spin up an extra worker up to the cap.
        if queued > self.idle.load(Ordering::Acquire) {
            let cur = self.workers.load(Ordering::Acquire);
            if cur < MAX_POOL_WORKERS
                && self
                    .workers
                    .compare_exchange(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                self.spawn_worker(cur);
            }
        }
        self.ready.notify_one();
    }
}

fn pool() -> &'static Pool {
    static P: OnceLock<&'static Pool> = OnceLock::new();
    P.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8));
        let p: &'static Pool = Box::leak(Box::new(Pool {
            jobs: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            idle: std::sync::atomic::AtomicUsize::new(0),
            workers: std::sync::atomic::AtomicUsize::new(n),
        }));
        for i in 0..n {
            p.spawn_worker(i);
        }
        p
    })
}

// ---------------------------------------------------------------------------
// The process queue
// ---------------------------------------------------------------------------

fn process_queue() -> &'static Mutex<usize> {
    static Q: OnceLock<Mutex<usize>> = OnceLock::new();
    Q.get_or_init(|| {
        Mutex::new(new_queue(Port::new(Mode::ThreadPool), Port::new(Mode::ThreadPool)) as usize)
    })
}

/// The queue a null handle means: the process queue (null when the title
/// set it to null).
fn resolve_queue(h: *mut Queue) -> *mut Queue {
    if h.is_null() {
        *process_queue().lock().unwrap_or_else(|e| e.into_inner()) as *mut Queue
    } else {
        h
    }
}

/// Runs Strata's own `cb` on `queue_handle`'s completion port (the process
/// queue for 0). `false` when the handle is not a queue.
pub fn submit_completion(queue_handle: usize, cb: Box<dyn FnOnce() + Send>) -> bool {
    let h = resolve_queue(queue_handle as *mut Queue);
    match queue(h) {
        Some(q) => q.submit(h, 1, Work::Rust(Box::new(move |_| cb()))) == S_OK,
        None => false,
    }
}

// ---------------------------------------------------------------------------
// XTaskQueue exports
// ---------------------------------------------------------------------------

unsafe extern "system" fn xtq_create(work: u32, completion: u32, out: *mut *mut Queue) -> i32 {
    let (Some(w), Some(c)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = new_queue(Port::new(w), Port::new(c)) };
    S_OK
}

/// Port handles point at the `Arc<Port>` inside a queue's allocation; a
/// registry maps them back to the port.
fn ports() -> &'static Mutex<HashMap<usize, Arc<Port>>> {
    static P: OnceLock<Mutex<HashMap<usize, Arc<Port>>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

unsafe extern "system" fn xtq_get_port(h: *mut Queue, port: u32, out: *mut *mut c_void) -> i32 {
    let h = resolve_queue(h);
    let (Some(q), false) = (queue(h), out.is_null()) else {
        return E_INVALIDARG;
    };
    let Some(p) = q.port(port) else {
        return E_INVALIDARG;
    };
    let ptr = Arc::as_ptr(p) as usize;
    ports()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ptr, Arc::clone(p));
    unsafe { *out = ptr as *mut c_void };
    S_OK
}

unsafe extern "system" fn xtq_create_composite(
    work: *mut c_void,
    completion: *mut c_void,
    out: *mut *mut Queue,
) -> i32 {
    let map = ports().lock().unwrap_or_else(|e| e.into_inner());
    let (Some(w), Some(c), false) = (
        map.get(&(work as usize)).cloned(),
        map.get(&(completion as usize)).cloned(),
        out.is_null(),
    ) else {
        return E_INVALIDARG;
    };
    drop(map);
    unsafe { *out = new_queue_inner(w, c, true) };
    S_OK
}

unsafe extern "system" fn xtq_duplicate(h: *mut Queue, out: *mut *mut Queue) -> i32 {
    let h = resolve_queue(h);
    let (Some(q), false) = (queue(h), out.is_null()) else {
        return E_INVALIDARG;
    };
    q.refs.fetch_add(1, Ordering::AcqRel);
    unsafe { *out = h };
    S_OK
}

unsafe extern "system" fn xtq_close(h: *mut Queue) {
    let Some(q) = queue(h) else { return };
    if h as usize == *process_queue().lock().unwrap_or_else(|e| e.into_inner())
        && q.refs.load(Ordering::Acquire) <= 1
    {
        return; // the process queue lives for the process
    }
    if q.refs.fetch_sub(1, Ordering::AcqRel) == 1 {
        for (_, stop) in q.waiters.lock().unwrap_or_else(|e| e.into_inner()).drain() {
            stop.store(true, Ordering::Release);
        }
        // Handles may still be in flight on other threads: the queue is
        // kept (its magic cleared so later calls fail cleanly).
        // SAFETY: last reference; the allocation itself is leaked.
        unsafe { std::ptr::addr_of_mut!((*h).magic).write(0) };
    }
}

unsafe extern "system" fn xtq_dispatch(h: *mut Queue, port: u32, timeout_ms: u32) -> bool {
    let h = resolve_queue(h);
    let Some(q) = queue(h) else { return false };
    match q.port(port) {
        Some(p) if p.mode == Mode::Manual => {
            p.dispatch(Duration::from_millis(u64::from(timeout_ms)))
        }
        _ => false,
    }
}

unsafe extern "system" fn xtq_submit(
    h: *mut Queue,
    port: u32,
    ctx: *mut c_void,
    cb: Option<NativeCallback>,
) -> i32 {
    let h = resolve_queue(h);
    let (Some(q), Some(cb)) = (queue(h), cb) else {
        return E_INVALIDARG;
    };
    q.submit(h, port, Work::Native(cb, ctx as usize))
}

unsafe extern "system" fn xtq_submit_delayed(
    h: *mut Queue,
    port: u32,
    delay_ms: u32,
    ctx: *mut c_void,
    cb: Option<NativeCallback>,
) -> i32 {
    let h = resolve_queue(h);
    let (Some(q), Some(cb)) = (queue(h), cb) else {
        return E_INVALIDARG;
    };
    if q.port(port).is_none() {
        return E_INVALIDARG;
    }
    if delay_ms == 0 {
        return q.submit(h, port, Work::Native(cb, ctx as usize));
    }
    q.submit_delayed(
        h,
        port,
        Duration::from_millis(u64::from(delay_ms)),
        Work::Native(cb, ctx as usize),
    )
}

#[cfg(windows)]
unsafe extern "system" {
    fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
}

unsafe extern "system" fn xtq_register_waiter(
    h: *mut Queue,
    port: u32,
    wait: *mut c_void,
    ctx: *mut c_void,
    cb: Option<NativeCallback>,
    token: *mut u64,
) -> i32 {
    let h = resolve_queue(h);
    let (Some(q), Some(cb), false) = (queue(h), cb, token.is_null()) else {
        return E_INVALIDARG;
    };
    if q.port(port).is_none() {
        return E_INVALIDARG;
    }
    #[cfg(not(windows))]
    {
        let _ = (wait, ctx, cb, token);
        return E_NOTIMPL;
    }
    #[cfg(windows)]
    {
        if wait.is_null() {
            return E_INVALIDARG;
        }
        // The callback is admitted now so termination waits for the waiter
        // thread to settle instead of racing a late signal.
        let Ok(admitted) = q.admit_later(Work::Native(cb, ctx as usize)) else {
            return E_ABORT;
        };
        let t = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
        let stop = Arc::new(AtomicBool::new(false));
        q.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(t, Arc::clone(&stop));
        let (hq, w) = (h as usize, wait as usize);
        let spawned = std::thread::Builder::new()
            .name("strata-taskq-wait".into())
            .spawn(move || {
                // SAFETY: queue allocations are never freed; `queue` checks
                // the handle is still open.
                let q = unsafe { &*(hq as *const Queue) };
                while !stop.load(Ordering::Acquire) {
                    // WAIT_OBJECT_0 = 0; a failed wait ends the waiter.
                    match unsafe { WaitForSingleObject(w as *mut c_void, 50) } {
                        0 => {
                            // Only the party that removes the token may act:
                            // an unregistered, closed or terminated waiter
                            // never fires (its admitted work is dropped).
                            if q.waiters
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove(&t)
                                .is_some()
                            {
                                q.deliver_admitted(hq as *mut Queue, port, admitted);
                            }
                            return;
                        }
                        0x102 => {} // WAIT_TIMEOUT
                        _ => break,
                    }
                }
                q.waiters
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&t);
                // Dropping `admitted` releases its in-flight count without
                // invoking the callback.
            });
        if spawned.is_err() {
            q.waiters
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&t);
            return E_OUTOFMEMORY;
        }
        unsafe { *token = t };
        S_OK
    }
}

unsafe extern "system" fn xtq_unregister_waiter(h: *mut Queue, token: u64) {
    if let Some(q) = queue(resolve_queue(h))
        && let Some(stop) = q
            .waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&token)
    {
        stop.store(true, Ordering::Release);
    }
}

unsafe extern "system" fn xtq_register_monitor(
    h: *mut Queue,
    ctx: *mut c_void,
    cb: Option<MonitorCallback>,
    token: *mut u64,
) -> i32 {
    let h = resolve_queue(h);
    let (Some(q), Some(cb), false) = (queue(h), cb, token.is_null()) else {
        return E_INVALIDARG;
    };
    let t = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    {
        let mut monitors = q.monitors.lock().unwrap_or_else(|e| e.into_inner());
        monitors.push((t, cb, ctx as usize));
        q.has_monitors.store(true, Ordering::Release);
    }
    unsafe { *token = t };
    S_OK
}

unsafe extern "system" fn xtq_unregister_monitor(h: *mut Queue, token: u64) {
    if let Some(q) = queue(resolve_queue(h)) {
        let mut monitors = q.monitors.lock().unwrap_or_else(|e| e.into_inner());
        monitors.retain(|m| m.0 != token);
        q.has_monitors
            .store(!monitors.is_empty(), Ordering::Release);
    }
}

/// `bool XTaskQueueIsEmpty(XTaskQueueHandle, XTaskQueuePort)`: nothing queued on the
/// port, and nothing admitted but unfinished on the queue (delayed callbacks count
/// as admitted). An invalid port or handle reports empty.
unsafe extern "system" fn xtq_is_empty(handle: *mut Queue, port: u32) -> bool {
    let Some(q) = queue(handle) else { return true };
    let Some(p) = q.port(port) else { return true };
    let queued = !p.items.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
    let in_flight = q
        .lifecycle
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .in_flight;
    !queued && in_flight == 0
}

unsafe extern "system" fn xtq_terminate(
    h: *mut Queue,
    wait: bool,
    ctx: *mut c_void,
    cb: Option<TerminatedCallback>,
) -> i32 {
    let h = resolve_queue(h);
    let Some(q) = queue(h) else {
        return E_HANDLE;
    };
    {
        let (mu, cv) = &*q.lifecycle;
        mu.lock().unwrap_or_else(|e| e.into_inner()).terminated = true;
        // Wake delayed callbacks so they run cancelled now.
        cv.notify_all();
    }
    for (_, stop) in q.waiters.lock().unwrap_or_else(|e| e.into_inner()).drain() {
        stop.store(true, Ordering::Release);
    }
    let queue_id = q.id;
    let _is_composite = q.is_composite;
    let (work, completion) = (Arc::clone(&q.work), Arc::clone(&q.completion));
    let lifecycle = Arc::clone(&q.lifecycle);
    let c = ctx as usize;
    let finish = move || {
        // Cancel only pending callbacks submitted through this queue handle,
        // preserving items owned by underlying source queues or other composites.
        work.cancel_pending_for(queue_id);
        completion.cancel_pending_for(queue_id);
        // Wait for any already-dispatched callbacks to drain before firing the
        // termination callback or returning from a synchronous terminate.
        let (mu, cv) = &*lifecycle;
        let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
        while st.in_flight > 0 {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        drop(st);
        if let Some(cb) = cb {
            // SAFETY: the title's terminated callback.
            unsafe { cb(c as *mut c_void) };
        }
    };
    if wait {
        finish();
    } else {
        pool().spawn(Box::new(finish));
    }
    S_OK
}

unsafe extern "system" fn xtq_get_process_queue(out: *mut *mut Queue) -> bool {
    if out.is_null() {
        return false;
    }
    let h = *process_queue().lock().unwrap_or_else(|e| e.into_inner()) as *mut Queue;
    match queue(h) {
        Some(q) => {
            q.refs.fetch_add(1, Ordering::AcqRel);
            unsafe { *out = h };
            true
        }
        None => {
            unsafe { *out = std::ptr::null_mut() };
            false
        }
    }
}

unsafe extern "system" fn xtq_set_process_queue(h: *mut Queue) {
    if let Some(q) = queue(h) {
        q.refs.fetch_add(1, Ordering::AcqRel);
    }
    *process_queue().lock().unwrap_or_else(|e| e.into_inner()) = h as usize;
}

// ---------------------------------------------------------------------------
// XAsync providers
// ---------------------------------------------------------------------------

/// `XAsyncOp`.
const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

#[repr(C)]
struct ProviderData {
    async_block: *mut XAsyncBlock,
    buffer: *mut c_void,
    buffer_size: usize,
    context: *mut c_void,
}

type Provider = unsafe extern "system" fn(u32, *const ProviderData) -> i32;
type AsyncWork = unsafe extern "system" fn(*mut XAsyncBlock) -> i32;

#[derive(Clone, Copy)]
struct ProviderState {
    generation: u64,
    provider: Option<Provider>,
    context: usize,
    status: i32,
    required: usize,
    cleaned: bool,
}

fn providers() -> &'static Mutex<HashMap<usize, ProviderState>> {
    static P: OnceLock<Mutex<HashMap<usize, ProviderState>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

fn call_provider(
    block: *mut XAsyncBlock,
    st: &ProviderState,
    op: u32,
    buf: *mut c_void,
    size: usize,
) -> i32 {
    let Some(p) = st.provider else { return S_OK };
    let data = ProviderData {
        async_block: block,
        buffer: buf,
        buffer_size: size,
        context: st.context as *mut c_void,
    };
    // SAFETY: the title's provider callback.
    unsafe { p(op, &data) }
}

fn cleanup(block: *mut XAsyncBlock) {
    let st = {
        let mut m = providers().lock().unwrap_or_else(|e| e.into_inner());
        match m.get_mut(&(block as usize)) {
            Some(s) if !s.cleaned => {
                s.cleaned = true;
                *s
            }
            _ => return,
        }
    };
    call_provider(block, &st, OP_CLEANUP, std::ptr::null_mut(), 0);
}

/// The block's completion callback on its queue's completion port.
fn notify(block: *mut XAsyncBlock) {
    // SAFETY: a live async block the title passed in.
    let b = unsafe { &*block };
    let Some(cb) = b.callback else { return };
    let addr = block as usize;
    let call = Box::new(move || unsafe { cb(addr as *mut XAsyncBlock) });
    if !submit_completion(b.queue as usize, call) {
        pool().spawn(Box::new(move || unsafe { cb(addr as *mut XAsyncBlock) }));
    }
}

unsafe extern "system" fn xasync_begin(
    block: *mut XAsyncBlock,
    context: *mut c_void,
    _identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> i32 {
    if block.is_null() || provider.is_none() {
        return E_INVALIDARG;
    }
    static NEXT_PROVIDER_GENERATION: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(1);
    let st = ProviderState {
        generation: NEXT_PROVIDER_GENERATION.fetch_add(1, Ordering::Relaxed),
        provider,
        context: context as usize,
        status: E_PENDING,
        required: 0,
        cleaned: false,
    };
    {
        let mut entries = providers().lock().unwrap_or_else(|e| e.into_inner());
        if entries
            .get(&(block as usize))
            .is_some_and(|entry| entry.status == E_PENDING)
        {
            return E_INVALIDARG;
        }
        entries.insert(block as usize, st);
    }
    crate::gdk_services::begin(block.cast());
    let hr = call_provider(block, &st, OP_BEGIN, std::ptr::null_mut(), 0);
    if hr < 0 {
        providers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(block as usize));
        crate::gdk_services::finish(block.cast());
        return hr;
    }
    S_OK
}

unsafe extern "system" fn xasync_schedule(block: *mut XAsyncBlock, delay_ms: u32) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let addr = block as usize;
    let Some(generation) = providers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&addr)
        .map(|entry| entry.generation)
    else {
        return E_INVALIDARG;
    };
    let run = move |canceled: bool| {
        let block = addr as *mut XAsyncBlock;
        let Some(st) = providers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&addr)
            .copied()
        else {
            return;
        };
        if st.generation != generation || st.status != E_PENDING {
            return;
        }
        if canceled {
            unsafe { xasync_complete(block, E_ABORT, 0) };
            return;
        }
        let hr = call_provider(block, &st, OP_DO_WORK, std::ptr::null_mut(), 0);
        if hr != E_PENDING {
            // DoWork returning anything but E_PENDING completes the call.
            unsafe { xasync_complete(block, hr, 0) };
        }
    };
    // SAFETY: the title's block.
    let q = resolve_queue(unsafe { (*block).queue } as *mut Queue);
    let Some(queue_ref) = queue(q) else {
        pool().spawn(Box::new(move || run(false)));
        return S_OK;
    };
    if delay_ms == 0 {
        return queue_ref.submit(q, 0, Work::Rust(Box::new(run)));
    }
    queue_ref.submit_delayed(
        q,
        0,
        Duration::from_millis(u64::from(delay_ms)),
        Work::Rust(Box::new(run)),
    )
}

unsafe extern "system" fn xasync_complete(block: *mut XAsyncBlock, hr: i32, required: usize) {
    if block.is_null() {
        return;
    }
    let addr = block as usize;
    let done = {
        let mut m = providers().lock().unwrap_or_else(|e| e.into_inner());
        match m.get_mut(&addr) {
            Some(s) if s.status == E_PENDING => {
                // A provider may not "complete" with E_PENDING.
                s.status = if hr == E_PENDING { E_ABORT } else { hr };
                s.required = required;
                Some(*s)
            }
            _ => None,
        }
    };
    let Some(st) = done else { return };
    crate::gdk_services::set_status(block.cast(), st.status);
    // Nothing to fetch: cleanup now. Otherwise after `XAsyncGetResult`.
    if st.status < 0 || required == 0 {
        cleanup(block);
    }
    notify(block);
}

unsafe extern "system" fn xasync_get_result(
    block: *mut XAsyncBlock,
    _identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> i32 {
    let Some(st) = providers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(block as usize))
        .copied()
    else {
        return legacy_result(block.cast(), size, buffer, used);
    };
    if st.status == E_PENDING {
        return E_PENDING;
    }
    if st.status < 0 {
        providers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(block as usize));
        crate::gdk_services::finish(block.cast());
        return st.status;
    }
    if !used.is_null() {
        unsafe { *used = st.required };
    }
    if st.required == 0 {
        providers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(block as usize));
        crate::gdk_services::finish(block.cast());
        return st.status;
    }
    if size < st.required || buffer.is_null() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let hr = call_provider(block, &st, OP_GET_RESULT, buffer, size);
    cleanup(block);
    providers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(block as usize));
    crate::gdk_services::finish(block.cast());
    if hr < 0 { hr } else { st.status }
}

/// `XAsyncGetResult` of a block one of Strata's own functions completed.
fn legacy_result(block: *mut c_void, size: usize, buffer: *mut c_void, used: *mut usize) -> i32 {
    let Some((status, bytes)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if status == E_PENDING || status < 0 {
        return status;
    }
    if !used.is_null() {
        unsafe { *used = bytes.len() };
    }
    if bytes.is_empty() {
        return status;
    }
    if size < bytes.len() || buffer.is_null() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast::<u8>(), bytes.len()) };
    crate::gdk_services::finish(block);
    status
}

unsafe extern "system" fn xasync_get_status(block: *mut XAsyncBlock, wait: bool) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    if providers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&(block as usize))
    {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let s = providers()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&(block as usize))
                .map_or(S_OK, |s| s.status);
            if s != E_PENDING || !wait || Instant::now() >= deadline {
                return s;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }
    crate::gdk_services::status(block.cast(), wait)
}

unsafe extern "system" fn xasync_get_result_size(block: *mut XAsyncBlock, out: *mut usize) -> i32 {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    if let Some(st) = providers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(block as usize))
        .copied()
    {
        if st.status == E_PENDING || st.status < 0 {
            return st.status;
        }
        unsafe { *out = st.required };
        return S_OK;
    }
    match crate::gdk_services::result(block.cast()) {
        Some((s, _)) if s == E_PENDING || s < 0 => s,
        Some((_, b)) => {
            unsafe { *out = b.len() };
            S_OK
        }
        None => E_INVALIDARG,
    }
}

unsafe extern "system" fn xasync_cancel(block: *mut XAsyncBlock) {
    let Some(st) = providers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(block as usize))
        .copied()
    else {
        return;
    };
    if st.status != E_PENDING {
        return;
    }
    call_provider(block, &st, OP_CANCEL, std::ptr::null_mut(), 0);
    unsafe { xasync_complete(block, E_ABORT, 0) };
}

/// `XAsyncRun`: a provider whose DoWork is `work`.
unsafe extern "system" fn run_provider(op: u32, data: *const ProviderData) -> i32 {
    let d = unsafe { &*data };
    match op {
        OP_BEGIN => unsafe { xasync_schedule(d.async_block, 0) },
        OP_DO_WORK => {
            // SAFETY: `context` holds the work callback.
            let work: AsyncWork = unsafe { std::mem::transmute(d.context) };
            unsafe { work(d.async_block) }
        }
        _ => S_OK,
    }
}

unsafe extern "system" fn xasync_run(block: *mut XAsyncBlock, work: Option<AsyncWork>) -> i32 {
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    unsafe {
        xasync_begin(
            block,
            work as *mut c_void,
            std::ptr::null(),
            std::ptr::null(),
            Some(run_provider),
        )
    }
}

/// Exports by name (`xgameruntime.dll`).
pub fn resolve(func: &str) -> Option<usize> {
    let p = |f: *const ()| Some(f as usize);
    match func {
        "XTaskQueueCreate" => p(xtq_create as *const ()),
        "XTaskQueueGetPort" => p(xtq_get_port as *const ()),
        "XTaskQueueCreateComposite" => p(xtq_create_composite as *const ()),
        "XTaskQueueDuplicateHandle" => p(xtq_duplicate as *const ()),
        "XTaskQueueCloseHandle" => p(xtq_close as *const ()),
        "XTaskQueueDispatch" => p(xtq_dispatch as *const ()),
        "XTaskQueueSubmitCallback" => p(xtq_submit as *const ()),
        "XTaskQueueSubmitDelayedCallback" => p(xtq_submit_delayed as *const ()),
        "XTaskQueueRegisterWaiter" => p(xtq_register_waiter as *const ()),
        "XTaskQueueUnregisterWaiter" => p(xtq_unregister_waiter as *const ()),
        "XTaskQueueRegisterMonitor" => p(xtq_register_monitor as *const ()),
        "XTaskQueueUnregisterMonitor" => p(xtq_unregister_monitor as *const ()),
        "XTaskQueueTerminate" => p(xtq_terminate as *const ()),
        "XTaskQueueIsEmpty" => p(xtq_is_empty as *const ()),
        "XTaskQueueGetCurrentProcessTaskQueue" => p(xtq_get_process_queue as *const ()),
        "XTaskQueueSetCurrentProcessTaskQueue" => p(xtq_set_process_queue as *const ()),
        "XAsyncBegin" => p(xasync_begin as *const ()),
        "XAsyncSchedule" => p(xasync_schedule as *const ()),
        "XAsyncComplete" => p(xasync_complete as *const ()),
        "XAsyncGetResult" => p(xasync_get_result as *const ()),
        "XAsyncGetStatus" => p(xasync_get_status as *const ()),
        "XAsyncGetResultSize" => p(xasync_get_result_size as *const ()),
        "XAsyncCancel" => p(xasync_cancel as *const ()),
        "XAsyncRun" => p(xasync_run as *const ()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// Held by each test that reads [`HITS`] or [`CANCELED`], which all share.
    static COUNTING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    static HITS: AtomicUsize = AtomicUsize::new(0);
    static CANCELED: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn count(_: *mut c_void, canceled: bool) {
        if canceled {
            CANCELED.fetch_add(1, Ordering::SeqCst);
        } else {
            HITS.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn is_empty_tracks_queued_and_delayed_work() {
        let _alone = COUNTING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut q = std::ptr::null_mut();
            assert_eq!(xtq_create(2, 2, &mut q), S_OK);
            assert!(xtq_is_empty(q, 0));
            xtq_submit(q, 0, std::ptr::null_mut(), Some(count));
            assert!(!xtq_is_empty(q, 0));
            assert!(xtq_dispatch(q, 0, 0));
            assert!(xtq_is_empty(q, 0));
            xtq_submit_delayed(q, 1, 20, std::ptr::null_mut(), Some(count));
            assert!(!xtq_is_empty(q, 1), "a delayed callback is still pending");
            assert!(xtq_dispatch(q, 1, 2000));
            assert!(xtq_is_empty(q, 1));
            assert!(xtq_is_empty(q, 7), "an invalid port is empty");
            assert!(xtq_is_empty(std::ptr::null_mut(), 0));
            xtq_close(q);
        }
    }

    #[test]
    fn manual_queue_ports_composite_and_terminate() {
        let _alone = COUNTING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut q = std::ptr::null_mut();
            assert_eq!(xtq_create(2, 2, &mut q), S_OK);
            let before = HITS.load(Ordering::SeqCst);
            assert_eq!(xtq_submit(q, 0, std::ptr::null_mut(), Some(count)), S_OK);
            assert_eq!(HITS.load(Ordering::SeqCst), before, "manual: not yet run");
            assert!(xtq_dispatch(q, 0, 0));
            assert_eq!(HITS.load(Ordering::SeqCst), before + 1);
            assert!(!xtq_dispatch(q, 0, 0), "empty");

            // A composite queue on the same work port.
            let (mut wp, mut cp) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert_eq!(xtq_get_port(q, 0, &mut wp), S_OK);
            assert_eq!(xtq_get_port(q, 1, &mut cp), S_OK);
            let mut c = std::ptr::null_mut();
            assert_eq!(xtq_create_composite(wp, cp, &mut c), S_OK);
            xtq_submit(c, 0, std::ptr::null_mut(), Some(count));
            assert!(xtq_dispatch(q, 0, 0), "shared port");

            // Delayed callback.
            xtq_submit_delayed(q, 1, 20, std::ptr::null_mut(), Some(count));
            assert!(!xtq_dispatch(q, 1, 0));
            assert!(xtq_dispatch(q, 1, 2000));

            // Terminate runs what is pending as cancelled.
            let c0 = CANCELED.load(Ordering::SeqCst);
            xtq_submit(q, 0, std::ptr::null_mut(), Some(count));
            assert_eq!(xtq_terminate(q, true, std::ptr::null_mut(), None), S_OK);
            assert_eq!(CANCELED.load(Ordering::SeqCst), c0 + 1);
            assert_eq!(xtq_submit(q, 0, std::ptr::null_mut(), Some(count)), E_ABORT);
            xtq_close(c);
            xtq_close(q);
        }
    }

    unsafe extern "system" fn provider(op: u32, d: *const ProviderData) -> i32 {
        let d = unsafe { &*d };
        match op {
            OP_BEGIN => unsafe { xasync_schedule(d.async_block, 0) },
            OP_DO_WORK => {
                unsafe { xasync_complete(d.async_block, S_OK, 4) };
                S_OK
            }
            OP_GET_RESULT => {
                unsafe { (d.buffer as *mut u32).write(0xfeed) };
                S_OK
            }
            _ => S_OK,
        }
    }

    unsafe extern "system" fn work(_: *mut XAsyncBlock) -> i32 {
        0x8000_4005_u32 as i32 // E_FAIL
    }

    #[test]
    fn canceled_work_cannot_complete_the_next_operation_on_a_reused_block() {
        unsafe {
            let mut q = std::ptr::null_mut();
            assert_eq!(xtq_create(2, 2, &mut q), S_OK);
            let mut block = XAsyncBlock {
                queue: q.cast(),
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 32],
            };
            let b = &mut block as *mut XAsyncBlock;
            assert_eq!(xasync_run(b, Some(work)), S_OK);
            assert_eq!(xasync_run(b, Some(work)), E_INVALIDARG);
            xasync_cancel(b);
            assert_eq!(xasync_get_status(b, false), E_ABORT);
            assert_eq!(xasync_run(b, Some(work)), S_OK);
            assert!(xtq_dispatch(q, 0, 0));
            assert_eq!(xasync_get_status(b, false), E_PENDING);
            assert!(xtq_dispatch(q, 0, 0));
            assert_eq!(xasync_get_status(b, false), 0x8000_4005_u32 as i32);
            providers()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&(b as usize));
            crate::gdk_services::finish(b.cast());
            xtq_close(q);
        }
    }

    #[test]
    fn providers_and_run_complete_through_the_queue() {
        unsafe {
            let mut q = std::ptr::null_mut();
            assert_eq!(xtq_create(2, 2, &mut q), S_OK);
            let mut block = XAsyncBlock {
                queue: q.cast(),
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 32],
            };
            let b = &mut block as *mut XAsyncBlock;
            assert_eq!(
                xasync_begin(
                    b,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    Some(provider)
                ),
                S_OK
            );
            assert_eq!(xasync_get_status(b, false), E_PENDING);
            assert!(xtq_dispatch(q, 0, 0), "DoWork on the work port");
            assert_eq!(xasync_get_status(b, false), S_OK);
            let mut size = 0;
            assert_eq!(xasync_get_result_size(b, &mut size), S_OK);
            assert_eq!(size, 4);
            let mut out = 0u32;
            let mut used = 0;
            assert_eq!(
                xasync_get_result(
                    b,
                    std::ptr::null(),
                    3,
                    (&mut out as *mut u32).cast(),
                    &mut used,
                ),
                E_NOT_SUFFICIENT_BUFFER
            );
            assert_eq!((out, used), (0, 4));

            assert_eq!(
                xasync_get_result(
                    b,
                    std::ptr::null(),
                    4,
                    (&mut out as *mut u32).cast(),
                    &mut used
                ),
                S_OK
            );
            assert_eq!((out, used), (0xfeed, 4));

            assert_eq!(xasync_run(b, Some(work)), S_OK);
            xasync_cancel(b);
            assert_eq!(xasync_get_status(b, false), E_ABORT);
            assert!(
                xtq_dispatch(q, 0, 0),
                "cancelled work is drained without running"
            );
            assert_eq!(xasync_get_status(b, false), E_ABORT);

            assert_eq!(xasync_run(b, Some(work)), S_OK);
            assert!(xtq_dispatch(q, 0, 0));
            assert_eq!(xasync_get_status(b, false), 0x8000_4005_u32 as i32);
            xtq_close(q);
        }
    }

    #[test]
    fn composite_terminate_cancels_only_composite_owned_items() {
        use std::sync::atomic::AtomicUsize;

        struct Rec {
            ran: AtomicUsize,
            canceled: AtomicUsize,
        }
        unsafe extern "system" fn cb(ctx: *mut c_void, canceled: bool) {
            let r = unsafe { &*(ctx as *const Rec) };
            if canceled {
                r.canceled.fetch_add(1, Ordering::Relaxed);
            } else {
                r.ran.fetch_add(1, Ordering::Relaxed);
            }
        }

        unsafe {
            let mut src = std::ptr::null_mut();
            assert_eq!(xtq_create(2, 2, &mut src), S_OK);
            let mut work_port = std::ptr::null_mut();
            let mut comp_port = std::ptr::null_mut();
            assert_eq!(xtq_get_port(src, 0, &mut work_port), S_OK);
            assert_eq!(xtq_get_port(src, 1, &mut comp_port), S_OK);

            let mut composite = std::ptr::null_mut();
            assert_eq!(
                xtq_create_composite(work_port, comp_port, &mut composite),
                S_OK
            );

            let src_rec = Rec {
                ran: AtomicUsize::new(0),
                canceled: AtomicUsize::new(0),
            };
            let comp_rec = Rec {
                ran: AtomicUsize::new(0),
                canceled: AtomicUsize::new(0),
            };

            assert_eq!(
                xtq_submit(src, 0, (&src_rec as *const Rec).cast_mut().cast(), Some(cb)),
                S_OK
            );
            assert_eq!(
                xtq_submit(
                    composite,
                    0,
                    (&comp_rec as *const Rec).cast_mut().cast(),
                    Some(cb)
                ),
                S_OK
            );
            assert_eq!(
                xtq_submit(
                    composite,
                    1,
                    (&comp_rec as *const Rec).cast_mut().cast(),
                    Some(cb)
                ),
                S_OK
            );

            // Terminating the composite queue cancels its own pending work & completion
            // callbacks, without touching the source queue's pending callback.
            assert_eq!(
                xtq_terminate(composite, true, std::ptr::null_mut(), None),
                S_OK
            );
            assert_eq!(comp_rec.canceled.load(Ordering::Relaxed), 2);
            assert_eq!(comp_rec.ran.load(Ordering::Relaxed), 0);
            assert_eq!(src_rec.canceled.load(Ordering::Relaxed), 0);
            assert_eq!(src_rec.ran.load(Ordering::Relaxed), 0);

            // Source queue item is still intact and dispatches normally.
            assert!(xtq_dispatch(src, 0, 0));
            assert_eq!(src_rec.ran.load(Ordering::Relaxed), 1);
            assert_eq!(src_rec.canceled.load(Ordering::Relaxed), 0);

            xtq_close(composite);
            xtq_close(src);
        }
    }

    #[test]
    fn terminate_wait_drains_in_flight_threadpool_callbacks() {
        use std::sync::atomic::AtomicBool;
        struct State {
            started: AtomicBool,
            finished: AtomicBool,
        }
        unsafe extern "system" fn slow_cb(ctx: *mut c_void, canceled: bool) {
            let st = unsafe { &*(ctx as *const State) };
            if !canceled {
                st.started.store(true, Ordering::Release);
                std::thread::sleep(Duration::from_millis(25));
                st.finished.store(true, Ordering::Release);
            }
        }

        unsafe {
            let mut q = std::ptr::null_mut();
            assert_eq!(xtq_create(0, 0, &mut q), S_OK);
            let st = State {
                started: AtomicBool::new(false),
                finished: AtomicBool::new(false),
            };
            assert_eq!(
                xtq_submit(q, 0, (&st as *const State).cast_mut().cast(), Some(slow_cb)),
                S_OK
            );
            while !st.started.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            assert_eq!(xtq_terminate(q, true, std::ptr::null_mut(), None), S_OK);
            assert!(
                st.finished.load(Ordering::Acquire),
                "xtq_terminate(wait=true) must wait for in-flight callbacks"
            );
            xtq_close(q);
        }
    }

    #[test]
    fn termination_cannot_miss_a_manual_callback_being_enqueued() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::mpsc;

        unsafe {
            let mut q = std::ptr::null_mut();
            assert_eq!(xtq_create(2, 2, &mut q), S_OK);
            let port = Arc::clone(&(*q).work);
            let lifecycle = Arc::clone(&(*q).lifecycle);
            // Stall insertion after the submitter has acquired lifecycle.
            let held_items = port.items.lock().unwrap_or_else(|e| e.into_inner());
            let canceled = Arc::new(AtomicUsize::new(0));
            let result = Arc::clone(&canceled);
            let handle = q as usize;
            let (started_tx, started_rx) = mpsc::channel();
            let submitter = std::thread::spawn(move || {
                started_tx.send(()).unwrap();
                let q = handle as *mut Queue;
                queue(q).unwrap().submit(
                    q,
                    0,
                    Work::Rust(Box::new(move |is_canceled| {
                        if is_canceled {
                            result.fetch_add(1, Ordering::Relaxed);
                        }
                    })),
                )
            });
            started_rx.recv().unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            while lifecycle.0.try_lock().is_ok() {
                assert!(
                    Instant::now() < deadline,
                    "submitter did not reach admission"
                );
                std::thread::yield_now();
            }
            let (done_tx, done_rx) = mpsc::channel();
            let terminator = std::thread::spawn(move || {
                let status = xtq_terminate(handle as *mut Queue, true, std::ptr::null_mut(), None);
                done_tx.send(status).unwrap();
            });
            drop(held_items);
            assert_eq!(submitter.join().unwrap(), S_OK);
            assert_eq!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), S_OK);
            terminator.join().unwrap();
            assert_eq!(canceled.load(Ordering::Relaxed), 1);
            xtq_close(q);
        }
    }

    #[test]
    fn terminate_cancels_delayed_callbacks_before_the_terminated_callback() {
        use std::sync::atomic::AtomicUsize;
        struct Rec {
            canceled: AtomicUsize,
            ran: AtomicUsize,
            canceled_at_termination: AtomicUsize,
        }
        unsafe extern "system" fn cb(ctx: *mut c_void, canceled: bool) {
            let r = unsafe { &*(ctx as *const Rec) };
            if canceled {
                r.canceled.fetch_add(1, Ordering::SeqCst);
            } else {
                r.ran.fetch_add(1, Ordering::SeqCst);
            }
        }
        unsafe extern "system" fn done(ctx: *mut c_void) {
            let r = unsafe { &*(ctx as *const Rec) };
            r.canceled_at_termination
                .store(r.canceled.load(Ordering::SeqCst) + 1, Ordering::SeqCst);
        }
        unsafe {
            let mut q = std::ptr::null_mut();
            assert_eq!(xtq_create(2, 2, &mut q), S_OK);
            let rec = Rec {
                canceled: AtomicUsize::new(0),
                ran: AtomicUsize::new(0),
                canceled_at_termination: AtomicUsize::new(0),
            };
            let ctx = (&rec as *const Rec).cast_mut().cast();
            assert_eq!(xtq_submit_delayed(q, 0, 60_000, ctx, Some(cb)), S_OK);
            assert_eq!(xtq_submit_delayed(q, 1, 60_000, ctx, Some(cb)), S_OK);
            assert_eq!(xtq_submit_delayed(q, 7, 10, ctx, Some(cb)), E_INVALIDARG);
            let start = Instant::now();
            assert_eq!(xtq_terminate(q, true, ctx, Some(done)), S_OK);
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "terminate must wake delayed work"
            );
            assert_eq!(rec.canceled.load(Ordering::SeqCst), 2);
            assert_eq!(rec.ran.load(Ordering::SeqCst), 0);
            // The terminated callback observed both cancellations already.
            assert_eq!(rec.canceled_at_termination.load(Ordering::SeqCst), 3);
            assert_eq!(xtq_submit_delayed(q, 0, 5, ctx, Some(cb)), E_ABORT);
            assert_eq!(rec.canceled.load(Ordering::SeqCst), 3);
            xtq_close(q);
        }
    }

    #[cfg(windows)]
    #[test]
    fn waiters_fire_once_and_never_after_unregister_or_terminate() {
        use std::sync::atomic::AtomicUsize;
        unsafe extern "system" {
            fn CreateEventW(
                sa: *const c_void,
                manual: i32,
                initial: i32,
                name: *const u16,
            ) -> *mut c_void;
            fn SetEvent(h: *mut c_void) -> i32;
            fn CloseHandle(h: *mut c_void) -> i32;
        }
        static FIRED: AtomicUsize = AtomicUsize::new(0);
        static CANCELED_WAITS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn on_wait(_: *mut c_void, canceled: bool) {
            if canceled {
                CANCELED_WAITS.fetch_add(1, Ordering::SeqCst);
            } else {
                FIRED.fetch_add(1, Ordering::SeqCst);
            }
        }
        unsafe {
            let mut q = std::ptr::null_mut();
            assert_eq!(xtq_create(2, 2, &mut q), S_OK);
            let ev = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            assert!(!ev.is_null());
            let mut token = 0u64;
            assert_eq!(
                xtq_register_waiter(
                    q,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    Some(on_wait),
                    &mut token
                ),
                E_INVALIDARG
            );

            // Unregistered before the signal: never fires.
            assert_eq!(
                xtq_register_waiter(q, 0, ev, std::ptr::null_mut(), Some(on_wait), &mut token),
                S_OK
            );
            xtq_unregister_waiter(q, token);
            SetEvent(ev);
            assert!(!xtq_dispatch(q, 0, 200));

            // Signalled (manual-reset event still set): fires exactly once.
            assert_eq!(
                xtq_register_waiter(q, 0, ev, std::ptr::null_mut(), Some(on_wait), &mut token),
                S_OK
            );
            assert!(xtq_dispatch(q, 0, 2000));
            assert!(!xtq_dispatch(q, 0, 150));
            assert_eq!(FIRED.load(Ordering::SeqCst), 1);

            // A pending waiter on a terminated queue is dropped, not invoked.
            let ev2 = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            assert_eq!(
                xtq_register_waiter(q, 0, ev2, std::ptr::null_mut(), Some(on_wait), &mut token),
                S_OK
            );
            assert_eq!(xtq_terminate(q, true, std::ptr::null_mut(), None), S_OK);
            SetEvent(ev2);
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(FIRED.load(Ordering::SeqCst), 1);
            assert_eq!(CANCELED_WAITS.load(Ordering::SeqCst), 0);
            assert_eq!(
                xtq_register_waiter(q, 0, ev2, std::ptr::null_mut(), Some(on_wait), &mut token),
                E_ABORT
            );
            CloseHandle(ev);
            CloseHandle(ev2);
            xtq_close(q);
        }
    }
}
