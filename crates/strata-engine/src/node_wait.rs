//! The threads that sleep on the lock of a node of the title's motion
//! tasks, watched. The lock is held for microseconds, or from one turn of a
//! step's job to its next. If its holder never gives it back, the sleepers
//! stay, the frame's task graph does not end, and half a minute later the
//! title's watchdog ends the run with a report that names neither the lock
//! nor the node.
//!
//! A thread about to sleep there puts itself on a list, and a thread of ours
//! looks at the list once a second. A sleep of [`NAMED`] looks is named in
//! the log. If for `STRATA_NODE_WAIT_S` looks (15; 0 turns all of this off)
//! neither the lock nor the frame count has moved, nobody is left to give
//! the lock back: every thread's stack goes to the log, and one sleeper gets
//! the lock, who gives it on. The watchdog would end that run anyway.
//!
//! Nothing keeps a node while a thread sleeps on its lock. So the thread that
//! looks reads nodes through the kernel ([`word`]), and a sleeper whose node
//! is gone is named at once and left asleep: awake it would work on whatever
//! lies there now.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use crate::poolfix::image;

/// Sleeps on a lock: 0 when the lock had changed, with the caller's copy of
/// it brought up to date.
const SLEEP: usize = 0x6180;
/// Gives permits to threads that sleep, with the same arguments and answers.
const WAKE: usize = 0x62d0;

/// The calls of [`SLEEP`] for the lock of a node.
const CALLS: [(usize, [u8; 5]); 7] = [
    (0x21_7f59, [0xe8, 0x22, 0xe2, 0xde, 0xff]),
    (0x495_35fc, [0xe8, 0x7f, 0x2b, 0x6b, 0xfb]),
    (0x4f6_5c3c, [0xe8, 0x3f, 0x05, 0x0a, 0xfb]),
    (0x50e_4c16, [0xe8, 0x65, 0x15, 0xf2, 0xfa]),
    (0x527_3040, [0xe8, 0x3b, 0x31, 0xd9, 0xfa]),
    (0x53e_5c3b, [0xe8, 0x40, 0x05, 0xc2, 0xfa]),
    (0x542_26bf, [0xe8, 0xbc, 0x3a, 0xbe, 0xfa]),
];

/// In a node: its lock, whose high half is a signed count (-n: held and n
/// threads sleep), and its network.
const NODE_LOCK: usize = 0x8;
const NODE_NETWORK: usize = 0x20;

/// Looks after which a sleep is named.
const NAMED: u32 = 3;

type OnLock = unsafe extern "system" fn(lock: *const AtomicU64, count: u32, seen: *mut u64) -> u8;

struct Title {
    base: usize,
    sleep: OnLock,
    wake: OnLock,
}

static TITLE: OnceLock<Title> = OnceLock::new();
static SLEEPERS: Mutex<Vec<Sleeper>> = Mutex::new(Vec::new());

fn sleepers() -> MutexGuard<'static, Vec<Sleeper>> {
    SLEEPERS.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sleeper {
    id: u64,
    lock: usize,
    thread: u32,
    /// The node's function table and network as the thread went to sleep.
    class: usize,
    network: usize,
    /// Looks since then, and the last of them with nothing moved.
    age: u32,
    still: u32,
    /// The lock and the frame count at the last look.
    seen: (u64, u64),
    /// The node was gone at the last look.
    gone: bool,
}

/// A sleeper's place on the list, given up when dropped.
struct Asleep(u64);

impl Asleep {
    fn on(lock: usize, class: usize, network: usize) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: a plain query.
        let thread = unsafe { GetCurrentThreadId() };
        let seen = (0, u64::MAX);
        sleepers().push(Sleeper {
            id,
            lock,
            thread,
            class,
            network,
            age: 0,
            still: 0,
            seen,
            gone: false,
        });
        Self(id)
    }
}

impl Drop for Asleep {
    fn drop(&mut self) {
        let mut list = sleepers();
        if let Some(at) = list.iter().position(|s| s.id == self.0) {
            list.swap_remove(at);
        }
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
}

/// The word at `at`, or none where nothing is mapped now.
fn word(at: usize) -> Option<u64> {
    let mut word = [0; 8];
    image::read(at, &mut word).then(|| u64::from_ne_bytes(word))
}

/// The lock a thread sleeps on, or none if its node is gone: freed, or with
/// something else in its place.
fn lock_of(s: &Sleeper) -> Option<u64> {
    if word(s.lock - NODE_LOCK)? == s.class as u64 {
        word(s.lock)
    } else {
        None
    }
}

unsafe extern "system" fn sleeps(lock: *const AtomicU64, count: u32, seen: *mut u64) -> u8 {
    let title = TITLE.get().expect("published before the call sites");
    let node = lock as usize - NODE_LOCK;
    // SAFETY: the node whose lock the title is about to sleep on.
    let (class, network) = unsafe {
        (
            (node as *const usize).read(),
            ((node + NODE_NETWORK) as *const usize).read(),
        )
    };
    let _asleep = Asleep::on(lock as usize, class, network);
    // SAFETY: the title's own function and arguments.
    unsafe { (title.sleep)(lock, count, seen) }
}

fn permits(lock: u64) -> i32 {
    (lock >> 32) as i32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Found {
    /// A sleep of [`NAMED`] looks.
    Long,
    /// The node is gone under its sleeper, who never wakes.
    Gone,
    /// Nothing has moved for `patience` looks.
    Lost,
}

/// One look at the list: what it found, each lock lost at most once.
fn look(
    list: &mut [Sleeper],
    frame: u64,
    patience: u32,
    lock: impl Fn(&Sleeper) -> Option<u64>,
) -> Vec<(Found, Sleeper)> {
    let mut found = Vec::new();
    for i in 0..list.len() {
        let s = &mut list[i];
        let now = lock(s);
        // No lock is one that nobody sleeps on: never given.
        let seen = (now.unwrap_or(0), frame);
        s.age += 1;
        s.still = if s.seen == seen { s.still + 1 } else { 0 };
        s.seen = seen;
        let was_gone = std::mem::replace(&mut s.gone, now.is_none());
        let s = *s;
        if s.gone && !was_gone {
            found.push((Found::Gone, s));
        }
        if s.age == NAMED {
            found.push((Found::Long, s));
        }
        if s.still >= patience && permits(seen.0) < 0 {
            found.push((Found::Lost, s));
            // The others wait for this one now.
            list.iter_mut()
                .filter(|o| o.lock == s.lock)
                .for_each(|o| o.still = 0);
        }
    }
    found
}

/// Gives the lock to one of its sleepers. False if none sleeps any more.
fn give(lock: &AtomicU64, wake: OnLock) -> bool {
    let mut seen = lock.load(Ordering::Acquire);
    while permits(seen) < 0 {
        // SAFETY: the title's own function on its own lock, called as a
        // holder calls it when threads sleep.
        if unsafe { wake(lock, 1, &mut seen) } != 0 {
            return true;
        }
    }
    false
}

fn watch(title: &Title, patience: u32) {
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let frame = crate::host::frame();
        let found = look(&mut sleepers(), frame, patience, lock_of);
        for (found, s) in found {
            let given = found == Found::Lost && {
                static STACKS: AtomicBool = AtomicBool::new(false);
                if !STACKS.swap(true, Ordering::Relaxed) {
                    crate::host::dump_stacks();
                }
                // Again under the list's lock: the sleeper is still there.
                let list = sleepers();
                list.iter().any(|o| o.id == s.id)
                    && lock_of(&s).is_some()
                    // SAFETY: and so is its node.
                    && give(unsafe { &*(s.lock as *const AtomicU64) }, title.wake)
            };
            crate::log::warn!(
                thread = s.thread,
                seconds = s.age,
                node = format_args!("{:#x}", s.lock - NODE_LOCK),
                class = format_args!("{:#x}", s.class.wrapping_sub(title.base)),
                network = s.network != 0,
                lock = format_args!("{:#x}", s.seen.0),
                frame,
                "hook: a thread sleeps on the lock of a motion task's node{} (STRATA_NODE_WAIT_S)",
                match (found, given) {
                    (Found::Long, _) => "",
                    (Found::Gone, _) => ", and the node is gone: left asleep",
                    (Found::Lost, true) => ", which nobody gave back: a sleeper got it",
                    (Found::Lost, false) => ", which moved again by itself",
                }
            );
        }
    }
}

/// `STRATA_NODE_WAIT_S`: 0 is off. Not below 5, or a slow frame would count.
fn patience(value: Option<&str>) -> u32 {
    match value.and_then(|v| v.trim().parse().ok()).unwrap_or(15) {
        0 => 0,
        s => s.max(5),
    }
}

pub(super) fn install(hash: &str, base: usize) {
    let patience = patience(std::env::var("STRATA_NODE_WAIT_S").ok().as_deref());
    if patience == 0 || !crate::RETAIL_BUILD.eq_ignore_ascii_case(hash) {
        return;
    }
    // SAFETY: two functions of this exact image, mapped before the title runs.
    let title = TITLE.get_or_init(|| unsafe {
        Title {
            base,
            sleep: std::mem::transmute::<usize, OnLock>(base + SLEEP),
            wake: std::mem::transmute::<usize, OnLock>(base + WAKE),
        }
    });
    let watcher = std::thread::Builder::new()
        .name("strata-nodewait".into())
        .spawn(move || watch(title, patience));
    if let Err(error) = watcher {
        crate::log::warn!(%error, "hook: sleeps on motion tasks' nodes not watched");
        return;
    }
    let mut calls = 0;
    for (rva, bytes) in CALLS {
        // SAFETY: the loader checks the call's bytes; the hook takes what the
        // function it stands in for takes, and no title code runs yet.
        match unsafe { crate::detour::call_site(base + rva, &bytes, sleeps as *const () as usize) }
        {
            Ok(()) => calls += 1,
            Err(error) => {
                crate::log::warn!(rva = format_args!("{rva:#x}"), %error, "hook: a sleep on a motion task's node not watched");
            }
        }
    }
    crate::log::info!(
        calls,
        seconds = patience,
        "hook: sleeps on motion tasks' nodes watched (STRATA_NODE_WAIT_S)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const HELD_BY_NOBODY: u64 = (-1i32 as u32 as u64) << 32 | 5;

    fn sleeper(id: u64, lock: usize) -> Sleeper {
        Sleeper {
            id,
            lock,
            thread: 1,
            class: 2,
            network: 3,
            age: 0,
            still: 0,
            seen: (0, u64::MAX),
            gone: false,
        }
    }

    /// `looks` looks with nothing moved: (look, what, whose).
    fn looks(list: &mut [Sleeper], frame: u64, looks: u32, lock: u64) -> Vec<(u32, Found, u64)> {
        (1..=looks)
            .flat_map(|n| {
                look(list, frame, 15, |_| Some(lock))
                    .into_iter()
                    .map(move |(f, s)| (n, f, s.id))
            })
            .collect()
    }

    #[test]
    fn the_calls_name_the_sleep() {
        for (rva, bytes) in CALLS {
            let to = i32::from_le_bytes(bytes[1..].try_into().unwrap());
            assert_eq!(
                (rva + 5).wrapping_add_signed(to as isize),
                SLEEP,
                "{rva:#x}"
            );
        }
    }

    #[test]
    fn a_sleep_is_named_once_and_ended_when_nothing_moves() {
        let mut list = [sleeper(7, 0x1008)];
        assert_eq!(
            looks(&mut list, 9, 15, HELD_BY_NOBODY),
            [(3, Found::Long, 7)]
        );
        assert_eq!(
            looks(&mut list, 9, 1, HELD_BY_NOBODY),
            [(1, Found::Lost, 7)]
        );
        // Still nothing: again after as long.
        assert_eq!(
            looks(&mut list, 9, 15, HELD_BY_NOBODY),
            [(15, Found::Lost, 7)]
        );
    }

    #[test]
    fn a_frame_or_a_move_at_the_lock_starts_the_count_again() {
        let mut list = [sleeper(7, 0x1008)];
        looks(&mut list, 9, 15, HELD_BY_NOBODY);
        assert_eq!(looks(&mut list, 10, 15, HELD_BY_NOBODY), []);
        // One more thread goes to sleep.
        assert_eq!(looks(&mut list, 10, 15, HELD_BY_NOBODY - (1 << 32)), []);
        // The lock was given back: whoever sleeps is about to wake.
        assert_eq!(looks(&mut list, 10, 40, 0x7f), []);
    }

    #[test]
    fn a_lost_lock_is_given_to_one_of_its_sleepers_only() {
        let mut list = [sleeper(1, 0x1008), sleeper(2, 0x1008), sleeper(3, 0x2008)];
        let lost: Vec<_> = looks(&mut list, 9, 16, HELD_BY_NOBODY)
            .into_iter()
            .filter(|f| f.1 == Found::Lost)
            .collect();
        assert_eq!(lost, [(16, Found::Lost, 1), (16, Found::Lost, 3)]);
    }

    #[test]
    fn a_lock_is_given_only_while_somebody_sleeps() {
        /// Fails once, as when another thread went to sleep meanwhile.
        unsafe extern "system" fn wake(lock: *const AtomicU64, count: u32, seen: *mut u64) -> u8 {
            // SAFETY: the test's own lock and copy.
            let (lock, seen) = unsafe { (&*lock, &mut *seen) };
            let now = lock.load(Ordering::Relaxed);
            if *seen != now {
                *seen = now;
                return 0;
            }
            lock.fetch_add(u64::from(count) << 32, Ordering::Relaxed);
            1
        }
        let lock = AtomicU64::new((-2i32 as u32 as u64) << 32 | 5);
        assert!(give(&lock, wake) && give(&lock, wake));
        assert_eq!(permits(lock.load(Ordering::Relaxed)), 0);
        assert!(!give(&lock, wake));
        assert_eq!(permits(lock.load(Ordering::Relaxed)), 0);
    }

    #[test]
    fn a_sleeper_is_on_the_list_while_the_title_sleeps_and_not_after() {
        unsafe extern "system" fn sleep(lock: *const AtomicU64, count: u32, seen: *mut u64) -> u8 {
            let list = sleepers();
            let s = list
                .iter()
                .find(|s| s.lock == lock as usize)
                .expect("on the list");
            assert_eq!((s.class, s.network, s.age), (0xc1a5, 0x4e7, 0));
            // SAFETY: the test's own word.
            unsafe { seen.write(u64::from(count) + 41) };
            1
        }
        assert!(
            TITLE
                .set(Title {
                    base: 0,
                    sleep,
                    wake: sleep
                })
                .is_ok()
        );
        let node = [const { AtomicU64::new(0) }; 8];
        node[0].store(0xc1a5, Ordering::Relaxed);
        node[NODE_NETWORK / 8].store(0x4e7, Ordering::Relaxed);
        let lock = &raw const node[NODE_LOCK / 8];
        let mut seen = 0;
        // SAFETY: a node and a word of ours, and the stand-in above.
        assert_eq!(unsafe { sleeps(lock, 1, &mut seen) }, 1);
        assert_eq!(seen, 42);
        assert!(!sleepers().iter().any(|s| s.lock == lock as usize));
    }

    #[test]
    fn a_node_that_is_gone_is_named_once_and_its_sleeper_left_asleep() {
        let node = [0xc1a5u64, HELD_BY_NOBODY];
        let lock = node.as_ptr() as usize + NODE_LOCK;
        let there = Sleeper {
            class: 0xc1a5,
            ..sleeper(1, lock)
        };
        assert_eq!(lock_of(&there), Some(HELD_BY_NOBODY));
        // Something else in its place, and nothing at all.
        let other = Sleeper {
            class: 0xc1a6,
            ..there
        };
        let nothing = Sleeper {
            lock: 0x1000 + NODE_LOCK,
            ..there
        };
        assert_eq!((lock_of(&other), lock_of(&nothing)), (None, None));
        let mut list = [other];
        assert_eq!(look(&mut list, 9, 15, lock_of), [(Found::Gone, list[0])]);
        let later: Vec<_> = (0..40)
            .flat_map(|_| look(&mut list, 9, 15, lock_of))
            .map(|f| f.0)
            .collect();
        assert_eq!(later, [Found::Long]);
    }

    #[test]
    fn the_patience_is_off_at_0_and_never_short() {
        assert_eq!(patience(None), 15);
        assert_eq!(patience(Some("later")), 15);
        assert_eq!(patience(Some(" 0 ")), 0);
        assert_eq!(patience(Some("1")), 5);
        assert_eq!(patience(Some("25")), 25);
    }
}
