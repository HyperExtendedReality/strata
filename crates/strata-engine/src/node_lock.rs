//! A node of the title's motion tasks is worked on in steps of two halves:
//! the first takes the node's lock and returns with it held, the second
//! gives it back. Between them a step can ask for another turn of its job,
//! and then the lock stays held from one turn to the next. The driver of
//! the steps and both halves first ask whether the task is to be left out
//! now (its network is gone, or physics moves its body), and if so return
//! "finished" at once.
//!
//! That answer can change while a step is open. The driver then ends the job
//! and nobody gives the lock back: the next job that wants the node sleeps
//! for ever, the frame's task graph never ends, and the title's watchdog
//! ends the run. The other way round, a second half without its first gives
//! back a lock nobody took, and from then on two threads fit into the node.
//!
//! So the places that ask keep a note of the steps that hold their lock:
//! - a step left out while it holds the lock gives it back;
//! - a second half whose step does not hold the lock takes it first.
//!
//! All else, and every answer that does not change, is the title's own.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// Whether the task is to be left out: `(node's +0x20, node's +0x28)`.
const ASK: usize = 0x50e_49a0;
/// Gives permits to threads that sleep on a lock: 0 when the lock had
/// changed, with the caller's copy of it brought up to date.
const WAKE: usize = 0x62d0;

/// The direct calls of [`ASK`] in the driver (`+0x50e4750`) and at the start
/// of the two kinds of halves (`+0x217e10`, `+0x50e4b70`).
const DRIVER: (usize, [u8; 5]) = (0x50e_477f, [0xe8, 0x1c, 0x02, 0x00, 0x00]);
const TIMED: (usize, [u8; 5]) = (0x21_7e36, [0xe8, 0x65, 0xcb, 0xec, 0x04]);
const UNTIMED: (usize, [u8; 5]) = (0x50e_4b88, [0xe8, 0x13, 0xfe, 0xff, 0xff]);

/// In a task: its node, and the driver's state byte.
const TASK_NODE: usize = 0x50;
const TASK_STATE: usize = 0x60;
/// In a node: its lock. The high half is a signed count (1: free, 0: held,
/// -n: held and n threads sleep), the low half the title's own.
const NODE_LOCK: usize = 0x8;
const ONE: u64 = 1 << 32;

/// How long a second half waits for a lock its step has lost. The title
/// holds it for microseconds; without it the half is left out.
const PATIENCE: Duration = Duration::from_millis(100);

type Ask = unsafe extern "system" fn(network: usize, owner: usize) -> u8;
type Wake = unsafe extern "system" fn(lock: *const AtomicU64, count: u32, seen: *mut u64) -> u8;

struct Title {
    base: usize,
    ask: Ask,
    wake: Wake,
}

static TITLE: OnceLock<Title> = OnceLock::new();
/// Set once all three calls are ours: with fewer, the notes would lie.
static ON: AtomicBool = AtomicBool::new(false);
static HELD: Held = Held::new();

/// The driver's two kinds of steps (its third argument).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Timed,
    Untimed,
}

impl Step {
    /// Whether the driver's state byte says that this step waits for
    /// another turn: its bit is clear only then.
    fn waits(self, state: u8) -> bool {
        state & if self == Self::Timed { 1 } else { 2 } == 0
    }
}

const SHARDS: usize = 64;

/// The steps that hold their node's lock: a few at any time.
struct Held([Mutex<Vec<(usize, Step)>>; SHARDS]);

impl Held {
    const fn new() -> Self {
        Self([const { Mutex::new(Vec::new()) }; SHARDS])
    }

    fn of(&self, node: usize) -> MutexGuard<'_, Vec<(usize, Step)>> {
        let shard = (node >> 4 ^ node >> 10) % SHARDS;
        self.0[shard].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn note(&self, node: usize, step: Step) {
        let mut held = self.of(node);
        if !held.contains(&(node, step)) {
            held.push((node, step));
        }
    }

    /// Drops the note. False if there was none.
    fn end(&self, node: usize, step: Step) -> bool {
        let mut held = self.of(node);
        let at = held.iter().position(|&h| h == (node, step));
        at.map(|at| held.swap_remove(at)).is_some()
    }
}

fn count(lock: u64) -> i32 {
    (lock >> 32) as i32
}

/// Gives the lock back the way the title's second half does. False if it
/// is free: the note was of a node that is gone, and one permit more would
/// let two threads in.
fn give_back(lock: &AtomicU64, wake: Wake) -> bool {
    let mut seen = lock.load(Ordering::Acquire);
    loop {
        match count(seen) {
            1.. => return false,
            0 => match lock.compare_exchange(seen, seen + ONE, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(now) => seen = now,
            },
            // SAFETY: the title's own function on its own lock, as the half
            // calls it when threads sleep.
            _ if unsafe { wake(lock, 1, &mut seen) } != 0 => return true,
            _ => {}
        }
    }
}

/// Takes the lock if it comes free within `patience`: a waiter without end
/// here would be the same freeze again.
fn take(lock: &AtomicU64, patience: Duration) -> bool {
    let began = Instant::now();
    loop {
        let seen = lock.load(Ordering::Acquire);
        if count(seen) > 0 {
            if lock
                .compare_exchange(seen, seen - ONE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return true;
            }
        } else if began.elapsed() < patience {
            std::thread::sleep(Duration::from_millis(1));
        } else {
            return false;
        }
    }
}

/// What came of a question, apart from the title's own answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Done {
    Nothing,
    /// The step was left out with the lock held: it is given back.
    GivenBack,
    /// The second half had no lock: it is taken for it.
    Taken,
    /// It could not be had: the half is left out.
    LeftOut,
}

/// The driver asked, for a step that `waits` for another turn or not.
fn turn(
    held: &Held,
    node: usize,
    lock: &AtomicU64,
    step: Step,
    waits: bool,
    skip: bool,
    wake: Wake,
) -> Done {
    if skip && waits && held.end(node, step) && give_back(lock, wake) {
        return Done::GivenBack;
    }
    Done::Nothing
}

/// The first half asked: unless left out it takes the lock next.
fn begins(held: &Held, node: usize, step: Step, skip: bool) {
    if skip {
        held.end(node, step);
    } else {
        held.note(node, step);
    }
}

/// The second half asked: unless left out it gives the lock back at its end.
fn ends(
    held: &Held,
    node: usize,
    lock: &AtomicU64,
    step: Step,
    skip: bool,
    wake: Wake,
    patience: Duration,
) -> Done {
    let noted = held.end(node, step);
    if skip {
        return if noted && give_back(lock, wake) {
            Done::GivenBack
        } else {
            Done::Nothing
        };
    }
    // A free lock is not held by this step, whatever an old note says.
    if noted && count(lock.load(Ordering::Acquire)) <= 0 {
        Done::Nothing
    } else if take(lock, patience) {
        Done::Taken
    } else {
        Done::LeftOut
    }
}

/// Says what was done, the first time and then ever more rarely.
#[cold]
fn report(done: Done, at: &str, step: Step, node: usize, network: usize, lock: u64) {
    static TIMES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let (n, what) = match done {
        Done::Nothing => return,
        Done::GivenBack => (0, "left out while it held its node's lock: given back"),
        Done::Taken => (1, "went on without its node's lock: taken first"),
        Done::LeftOut => (
            2,
            "went on without its node's lock, which stayed taken: left out",
        ),
    };
    let times = TIMES[n].fetch_add(1, Ordering::Relaxed) + 1;
    if !times.is_power_of_two() {
        return;
    }
    let base = TITLE.get().map_or(0, |t| t.base);
    // SAFETY: the node the title works on now, whose first field is its
    // function table.
    let class = unsafe { (node as *const usize).read() }.wrapping_sub(base);
    crate::log::warn!(
        times,
        at,
        ?step,
        node = format_args!("{node:#x}"),
        class = format_args!("{class:#x}"),
        network = network != 0,
        lock = format_args!("{lock:#x}"),
        "hook: a motion task's step was {what} (STRATA_NODE_LOCK_PAIR)"
    );
}

/// The lock of `node`.
///
/// # Safety
/// `node` is a live node of the title's.
unsafe fn lock_of<'a>(node: usize) -> &'a AtomicU64 {
    // SAFETY: by contract; the title changes it with locked instructions.
    unsafe { &*((node + NODE_LOCK) as *const AtomicU64) }
}

unsafe extern "system" fn driver_asked(
    network: usize,
    owner: usize,
    task: usize,
    timed: u32,
) -> u8 {
    let title = TITLE.get().expect("published before the call sites");
    // SAFETY: the title's own arguments.
    let answer = unsafe { (title.ask)(network, owner) };
    if answer != 0 && ON.load(Ordering::Relaxed) {
        // SAFETY: the driver has just read the node from this task, whose
        // turn is on this thread.
        let (node, state) = unsafe {
            (
                ((task + TASK_NODE) as *const usize).read(),
                ((task + TASK_STATE) as *const u8).read(),
            )
        };
        let step = if timed as u8 != 0 {
            Step::Timed
        } else {
            Step::Untimed
        };
        // SAFETY: as above.
        let lock = unsafe { lock_of(node) };
        let before = lock.load(Ordering::Relaxed);
        let done = turn(&HELD, node, lock, step, step.waits(state), true, title.wake);
        if done != Done::Nothing {
            report(done, "driver", step, node, network, before);
        }
    }
    answer
}

fn half_asked(network: usize, owner: usize, node: usize, first: bool, step: Step) -> u8 {
    let title = TITLE.get().expect("published before the call sites");
    // SAFETY: the title's own arguments.
    let answer = unsafe { (title.ask)(network, owner) };
    if !ON.load(Ordering::Relaxed) {
        return answer;
    }
    if first {
        begins(&HELD, node, step, answer != 0);
        return answer;
    }
    // SAFETY: the node this half works on.
    let lock = unsafe { lock_of(node) };
    let before = lock.load(Ordering::Relaxed);
    let done = ends(&HELD, node, lock, step, answer != 0, title.wake, PATIENCE);
    if done != Done::Nothing {
        report(done, "half", step, node, network, before);
    }
    if done == Done::LeftOut { 1 } else { answer }
}

unsafe extern "system" fn timed_asked(network: usize, owner: usize, node: usize, first: u32) -> u8 {
    half_asked(network, owner, node, first as u8 != 0, Step::Timed)
}

unsafe extern "system" fn untimed_asked(
    network: usize,
    owner: usize,
    node: usize,
    first: u32,
) -> u8 {
    half_asked(network, owner, node, first as u8 != 0, Step::Untimed)
}

// The question's own arguments do not say which step it is for. At each of
// the three calls the title keeps that in registers the call preserves.

/// The driver has its task in rsi and its third argument in r15d.
#[unsafe(naked)]
unsafe extern "system" fn driver_asks(network: usize, owner: usize) -> u8 {
    core::arch::naked_asm!("mov r8, rsi", "mov r9d, r15d", "jmp {to}", to = sym driver_asked)
}

/// The timed half has its node in rdi and in ebx whether it is the first.
#[unsafe(naked)]
unsafe extern "system" fn timed_asks(network: usize, owner: usize) -> u8 {
    core::arch::naked_asm!("mov r8, rdi", "mov r9d, ebx", "jmp {to}", to = sym timed_asked)
}

/// The other half has its node in rsi and in ebx whether it is the first.
#[unsafe(naked)]
unsafe extern "system" fn untimed_asks(network: usize, owner: usize) -> u8 {
    core::arch::naked_asm!("mov r8, rsi", "mov r9d, ebx", "jmp {to}", to = sym untimed_asked)
}

pub(super) fn install(hash: &str, base: usize) {
    if !crate::RETAIL_BUILD.eq_ignore_ascii_case(hash) {
        return;
    }
    if !crate::vehfree::on(std::env::var("STRATA_NODE_LOCK_PAIR").ok().as_deref(), true) {
        crate::log::info!("hook: motion task locks are the title's own (STRATA_NODE_LOCK_PAIR=0)");
        return;
    }
    // SAFETY: two functions of this exact image, mapped before the title runs.
    let title = unsafe {
        Title {
            base,
            ask: std::mem::transmute::<usize, Ask>(base + ASK),
            wake: std::mem::transmute::<usize, Wake>(base + WAKE),
        }
    };
    if TITLE.set(title).is_err() {
        return;
    }
    for ((rva, bytes), hook) in [
        (DRIVER, driver_asks as *const () as usize),
        (TIMED, timed_asks as *const () as usize),
        (UNTIMED, untimed_asks as *const () as usize),
    ] {
        // SAFETY: the loader checks the call's bytes; the hook takes what the
        // function it stands in for takes, and no title code runs yet.
        if let Err(error) = unsafe { crate::detour::call_site(base + rva, &bytes, hook) } {
            crate::log::warn!(rva = format_args!("{rva:#x}"), %error, "hook: motion task locks not paired");
            return;
        }
    }
    ON.store(true, Ordering::Release);
    crate::log::info!("hook: motion task locks paired (STRATA_NODE_LOCK_PAIR)");
}

#[cfg(test)]
mod tests {
    use super::*;

    const FREE: u64 = 0x1_0000_007f;
    const TAKEN: u64 = 0x7f;

    /// `+0x62d0` for one permit: with more sleepers than permits the slot
    /// stays, else the lock is free of it.
    unsafe extern "system" fn wake(lock: *const AtomicU64, n: u32, seen: *mut u64) -> u8 {
        // SAFETY: the test's own lock and copy.
        let (lock, seen) = unsafe { (&*lock, &mut *seen) };
        let next = if count(*seen).unsigned_abs() > n {
            seen.wrapping_add(u64::from(n) << 32)
        } else {
            u64::from((count(*seen) + n as i32) as u32) << 32 | *seen & 0x7fff_ff80 | 0x7f
        };
        match lock.compare_exchange(*seen, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => 1,
            Err(now) => {
                *seen = now;
                0
            }
        }
    }

    /// The title's halves around the question.
    fn first_half(held: &Held, lock: &AtomicU64, step: Step, skip: bool) {
        begins(held, 0x1000, step, skip);
        if !skip {
            assert!(take(lock, Duration::ZERO));
        }
    }

    fn second_half(held: &Held, lock: &AtomicU64, step: Step, skip: bool) -> Done {
        let done = ends(
            held,
            0x1000,
            lock,
            step,
            skip,
            wake,
            Duration::from_millis(5),
        );
        if !skip && done != Done::LeftOut {
            lock.fetch_add(ONE, Ordering::AcqRel);
        }
        done
    }

    fn open(held: &Held) -> usize {
        held.0.iter().map(|s| s.lock().unwrap().len()).sum()
    }

    #[test]
    fn the_calls_name_the_question() {
        for (rva, bytes) in [DRIVER, TIMED, UNTIMED] {
            let to = i32::from_le_bytes(bytes[1..].try_into().unwrap());
            assert_eq!((rva + 5).wrapping_add_signed(to as isize), ASK);
        }
    }

    #[test]
    fn a_step_that_runs_to_its_end_is_left_to_the_title() {
        let (held, lock) = (Held::new(), AtomicU64::new(FREE));
        for step in [Step::Timed, Step::Untimed] {
            first_half(&held, &lock, step, false);
            assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
            assert_eq!(second_half(&held, &lock, step, false), Done::Nothing);
            // Left out from its start to its end: no lock at all.
            first_half(&held, &lock, step, true);
            assert_eq!(second_half(&held, &lock, step, true), Done::Nothing);
            assert_eq!((lock.load(Ordering::Relaxed), open(&held)), (FREE, 0));
        }
    }

    #[test]
    fn a_waiting_step_that_is_left_out_does_not_keep_the_lock() {
        let (held, lock) = (Held::new(), AtomicU64::new(FREE));
        let turn = |step: Step, state: u8, skip| {
            turn(&held, 0x1000, &lock, step, step.waits(state), skip, wake)
        };
        first_half(&held, &lock, Step::Timed, false);
        // It asked for another turn (bit 0 clear), and the task still counts.
        assert_eq!(turn(Step::Timed, 2, false), Done::Nothing);
        assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
        // Another kind of step of the task that does not wait: not its lock.
        assert_eq!(turn(Step::Untimed, 2, true), Done::Nothing);
        assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
        // Left out in its next turn: this is where the lock stayed taken.
        assert_eq!(turn(Step::Timed, 2, true), Done::GivenBack);
        assert_eq!(lock.load(Ordering::Relaxed), FREE);
        assert_eq!(turn(Step::Timed, 2, true), Done::Nothing);
        assert_eq!(lock.load(Ordering::Relaxed), FREE);
        // It counts again: its second half runs with the lock, once.
        assert_eq!(turn(Step::Timed, 2, false), Done::Nothing);
        assert_eq!(second_half(&held, &lock, Step::Timed, false), Done::Taken);
        assert_eq!((lock.load(Ordering::Relaxed), open(&held)), (FREE, 0));
    }

    #[test]
    fn a_sleeper_gets_the_lock_of_a_step_that_is_left_out() {
        let (held, lock) = (Held::new(), AtomicU64::new(FREE));
        first_half(&held, &lock, Step::Untimed, false);
        // Two threads sleep on slot 5, after 0x20 spins each.
        lock.store(
            (-2i32 as u32 as u64) << 32 | 0x20 << 7 | 5,
            Ordering::Relaxed,
        );
        assert_eq!(
            second_half(&held, &lock, Step::Untimed, true),
            Done::GivenBack
        );
        assert_eq!(count(lock.load(Ordering::Relaxed)), -1);
        assert_eq!(lock.load(Ordering::Relaxed) as u32, 0x20 << 7 | 5);
        assert!(give_back(&lock, wake));
        assert_eq!(lock.load(Ordering::Relaxed), 0x20 << 7 | 0x7f);
    }

    #[test]
    fn a_second_half_without_its_first_does_not_make_a_second_permit() {
        let (held, lock) = (Held::new(), AtomicU64::new(FREE));
        first_half(&held, &lock, Step::Timed, true);
        assert_eq!(second_half(&held, &lock, Step::Timed, false), Done::Taken);
        assert_eq!(lock.load(Ordering::Relaxed), FREE);
        // Somebody else has it and keeps it: no wait without end.
        lock.store(TAKEN, Ordering::Relaxed);
        assert_eq!(second_half(&held, &lock, Step::Timed, false), Done::LeftOut);
        assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
    }

    #[test]
    fn a_note_of_a_node_that_is_gone_frees_nothing() {
        let (held, lock) = (Held::new(), AtomicU64::new(FREE));
        first_half(&held, &lock, Step::Timed, false);
        // Its place holds a new node with a free lock.
        lock.store(FREE, Ordering::Relaxed);
        assert_eq!(
            turn(&held, 0x1000, &lock, Step::Timed, true, true, wake),
            Done::Nothing
        );
        assert_eq!(lock.load(Ordering::Relaxed), FREE);
        held.note(0x1000, Step::Timed);
        assert_eq!(second_half(&held, &lock, Step::Timed, false), Done::Taken);
        assert_eq!((lock.load(Ordering::Relaxed), open(&held)), (FREE, 0));
    }

    /// Calls `asks` with the title's registers at its three calls.
    #[unsafe(naked)]
    unsafe extern "system" fn with_registers(
        asks: usize,
        network: usize,
        rdi: usize,
        rsi: usize,
        ebx: u32,
        r15d: u32,
    ) -> u8 {
        core::arch::naked_asm!(
            "push rdi",
            "push rsi",
            "push rbx",
            "push r15",
            "sub rsp, 40",
            "mov rax, rcx",
            "mov rcx, rdx",
            "xor edx, edx",
            "mov rdi, r8",
            "mov rsi, r9",
            "mov ebx, [rsp + 112]",
            "mov r15d, [rsp + 120]",
            "call rax",
            "add rsp, 40",
            "pop r15",
            "pop rbx",
            "pop rsi",
            "pop rdi",
            "ret",
        )
    }

    #[test]
    fn the_stubs_hand_on_the_titles_registers() {
        /// Its first argument is the answer.
        unsafe extern "system" fn ask(answer: usize, _: usize) -> u8 {
            answer as u8
        }
        assert!(TITLE.set(Title { base: 0, ask, wake }).is_ok());
        ON.store(true, Ordering::Release);
        let node = [const { AtomicU64::new(0) }; 16];
        let lock = &node[1];
        lock.store(FREE, Ordering::Relaxed);
        let mut task = [0u64; 16];
        let at = node.as_ptr() as usize;
        task[TASK_NODE / 8] = at as u64;
        // The upper bytes of a flag are not the title's to clear.
        let (yes, no) = (0xcafe_0001u32, 0xcafe_0000u32);
        let half = |step: Step, skip: usize, first: u32| {
            let (asks, rdi, rsi) = match step {
                Step::Timed => (timed_asks as *const () as usize, at, 0),
                Step::Untimed => (untimed_asks as *const () as usize, 0, at),
            };
            // SAFETY: the stub, with the registers it reads and a node of ours.
            unsafe { with_registers(asks, skip, rdi, rsi, first, 7) }
        };
        for (step, flag, waits) in [(Step::Timed, yes, 2u64), (Step::Untimed, no, 1)] {
            assert_eq!(half(step, 0, yes), 0);
            lock.fetch_sub(ONE, Ordering::Relaxed); // the half takes it
            task[TASK_STATE / 8] = 0xab00 | waits;
            let driver = driver_asks as *const () as usize;
            let task = task.as_ptr() as usize;
            // SAFETY: as above, with a task of ours.
            assert_eq!(unsafe { with_registers(driver, 0, 0, task, 7, flag) }, 0);
            assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
            // SAFETY: as above.
            assert_eq!(unsafe { with_registers(driver, 1, 0, task, 7, flag) }, 1);
            assert_eq!(lock.load(Ordering::Relaxed), FREE);
            // Its second half, once the task counts again.
            assert_eq!(half(step, 0, no), 0);
            assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
            lock.fetch_add(ONE, Ordering::Relaxed); // the half gives it back
            assert_eq!(open(&HELD), 0);
        }
    }
}
