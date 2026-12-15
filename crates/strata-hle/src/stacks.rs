//! All-thread stack dumper (`STRATA_STACKS=<seconds>[,<seconds>...]`) for
//! diagnosing title hangs and deadlocks across every thread in the process.

use std::ffi::c_void;
use std::time::Duration;

/// Snapshot of a single thread's instruction pointer and resolved location.
#[derive(Debug, Clone)]
pub struct ThreadStackSummary {
    pub tid: u32,
    pub rip: u64,
    pub location: String,
    /// Return-address candidates found on the stack (game and Strata code).
    pub callers: Vec<String>,
    /// What the thread waits on, when it sits in a wait system call: the
    /// handle (first argument, kept in R10 by the syscall stub) and its
    /// object type.
    pub waiting_on: Option<String>,
}

static PRESENT_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Records the thread that presents frames, which dumps then mark.
pub fn note_present_thread() {
    #[cfg(all(windows, target_arch = "x86_64"))]
    PRESENT_TID.store(
        unsafe { GetCurrentThreadId() },
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub fn present_thread() -> u32 {
    PRESENT_TID.load(std::sync::atomic::Ordering::Relaxed)
}

/// The object type of `handle` in this process (`Event`, `Semaphore`, ...).
#[cfg(all(windows, target_arch = "x86_64"))]
fn handle_type(handle: u64) -> Option<String> {
    let mut buf = [0u64; 128];
    let mut len = 0u32;
    // SAFETY: ObjectTypeInformation (2) writes a PUBLIC_OBJECT_TYPE_INFORMATION
    // (a UNICODE_STRING then more) into `buf`; a bad handle only fails.
    let status = unsafe {
        NtQueryObject(
            handle as *mut c_void,
            2,
            buf.as_mut_ptr().cast(),
            (buf.len() * 8) as u32,
            &mut len,
        )
    };
    if status != 0 {
        return None;
    }
    let bytes = (buf[0] & 0xffff) as usize;
    let ptr = buf[1] as *const u16;
    if ptr.is_null() || bytes > 256 {
        return None;
    }
    // SAFETY: the UNICODE_STRING points into `buf`.
    let name = unsafe { std::slice::from_raw_parts(ptr, bytes / 2) };
    Some(String::from_utf16_lossy(name))
}

/// Optional frame-stall hang watchdog timeout in seconds (`STRATA_HANG_WATCH_S`).
pub fn hang_watch_secs_from_env() -> Option<u64> {
    crate::envx::var("STRATA_HANG_WATCH_S")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v > 0)
}

/// Optional one-shot thread dump timestamp in seconds (`STRATA_THREAD_DUMP_AT`).
pub fn thread_dump_at_from_env() -> Option<u64> {
    crate::envx::var("STRATA_THREAD_DUMP_AT")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v > 0)
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[repr(C, align(16))]
struct ContextAmd64 {
    _pad0: [u8; 0x30],
    context_flags: u32,
    _pad1: [u8; 0x44],
    /// Rax, Rcx, Rdx, Rbx, Rsp, Rbp, Rsi, Rdi, R8-R15.
    regs: [u64; 16],
    rip: u64,
    _pad2: [u8; 0x3D0],
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[repr(C)]
struct ThreadEntry32 {
    dw_size: u32,
    cnt_usage: u32,
    th32_thread_id: u32,
    th32_owner_process_id: u32,
    tp_base_pri: i32,
    tp_delta_pri: i32,
    dw_flags: u32,
}

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "system" {
    fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
    fn Thread32First(snap: *mut c_void, entry: *mut ThreadEntry32) -> i32;
    fn Thread32Next(snap: *mut c_void, entry: *mut ThreadEntry32) -> i32;
    fn GetCurrentProcessId() -> u32;
    fn GetCurrentThreadId() -> u32;
    fn OpenThread(access: u32, inherit: i32, tid: u32) -> *mut c_void;
    fn SuspendThread(thread: *mut c_void) -> u32;
    fn ResumeThread(thread: *mut c_void) -> u32;
    fn GetThreadContext(thread: *mut c_void, ctx: *mut ContextAmd64) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn GetCurrentProcess() -> *mut c_void;

    fn ReadProcessMemory(
        process: *mut c_void,
        base: *const c_void,
        buf: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQueryObject(
        handle: *mut c_void,
        class: u32,
        info: *mut c_void,
        len: u32,
        ret: *mut u32,
    ) -> i32;
}

/// Qwords of each thread's stack copied for return-address scanning.
#[cfg(all(windows, target_arch = "x86_64"))]
const STACK_SCAN_QWORDS: usize = 4096;

static DUMP_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Captures the instruction pointer of every other thread in the current
/// process and formats each as `module+rva` when it lands in a mapped image.
pub fn dump_all_thread_stacks() -> Vec<ThreadStackSummary> {
    let Ok(_guard) = DUMP_LOCK.try_lock() else {
        return Vec::new();
    };
    let mut raw: Vec<(u32, u64, Vec<u64>, u64)> = Vec::new();
    #[cfg(all(windows, target_arch = "x86_64"))]
    unsafe {
        const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
        const THREAD_GET_CONTEXT: u32 = 0x0008;
        const THREAD_SUSPEND_RESUME: u32 = 0x0002;
        const CONTEXT_CONTROL: u32 = 0x0010_0003;

        let pid = GetCurrentProcessId();
        let self_tid = GetCurrentThreadId();
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap.is_null() || snap as isize == -1 {
            return Vec::new();
        }
        let mut entry: ThreadEntry32 = std::mem::zeroed();
        entry.dw_size = std::mem::size_of::<ThreadEntry32>() as u32;
        if Thread32First(snap, &mut entry) != 0 {
            loop {
                if entry.th32_owner_process_id == pid && entry.th32_thread_id != self_tid {
                    let h = OpenThread(
                        THREAD_GET_CONTEXT | THREAD_SUSPEND_RESUME,
                        0,
                        entry.th32_thread_id,
                    );
                    if !h.is_null() {
                        let mut captured_rip = None;
                        let mut r10 = 0u64;
                        let mut stack = vec![0u64; STACK_SCAN_QWORDS];
                        let mut got = 0usize;
                        if SuspendThread(h) != u32::MAX {
                            let mut ctx: ContextAmd64 = std::mem::zeroed();
                            ctx.context_flags = CONTEXT_CONTROL;
                            if GetThreadContext(h, &mut ctx) != 0 {
                                captured_rip = Some(ctx.rip);
                                r10 = ctx.regs[10];
                                // Copy what is readable of the stack, in
                                // shrinking pieces (it ends at its top).
                                let mut want = STACK_SCAN_QWORDS;
                                while want >= 64 && got == 0 {
                                    let mut read = 0usize;
                                    if ReadProcessMemory(
                                        GetCurrentProcess(),
                                        ctx.regs[4] as *const c_void,
                                        stack.as_mut_ptr().cast(),
                                        want * 8,
                                        &mut read,
                                    ) != 0
                                    {
                                        got = read / 8;
                                    }
                                    want /= 2;
                                }
                            }
                            ResumeThread(h);
                        }
                        CloseHandle(h);
                        if let Some(rip) = captured_rip {
                            stack.truncate(got);
                            raw.push((entry.th32_thread_id, rip, stack, r10));
                        }
                    }
                }
                if Thread32Next(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
    }
    raw.into_iter()
        .map(|(tid, rip, stack, r10)| {
            #[cfg(windows)]
            let location = crate::crash::describe_address(rip as usize);
            #[cfg(not(windows))]
            let location = format!("0x{rip:016x}");
            let mut callers = Vec::new();
            #[cfg(windows)]
            for &q in &stack {
                if callers.len() >= if tid == present_thread() { 40 } else { 10 } {
                    break;
                }
                if q < 0x10000 || q >> 48 != 0 {
                    continue;
                }
                if let Some((name, base)) = crate::crash::module_at(q as usize) {
                    let lower = name.to_ascii_lowercase();
                    if lower.starts_with("game_") || lower.starts_with("strata") {
                        callers.push(format!("{name}+0x{:x}", q as usize - base));
                    }
                }
            }
            let _ = &stack;
            #[cfg(all(windows, target_arch = "x86_64"))]
            let waiting_on = location
                .starts_with("ntdll")
                .then(|| handle_type(r10).map(|t| format!("{t} {r10:#x}")))
                .flatten();
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            let waiting_on = {
                let _ = r10;
                None
            };
            ThreadStackSummary {
                tid,
                rip,
                location,
                callers,
                waiting_on,
            }
        })
        .collect()
}

fn watchdog_gate() -> &'static (std::sync::Mutex<bool>, std::sync::Condvar) {
    static GATE: std::sync::OnceLock<(std::sync::Mutex<bool>, std::sync::Condvar)> =
        std::sync::OnceLock::new();
    GATE.get_or_init(|| (std::sync::Mutex::new(false), std::sync::Condvar::new()))
}

fn reset_watchdogs() {
    let (lock, _) = watchdog_gate();
    let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
    *stopped = false;
}

fn watchdog_handles() -> &'static std::sync::Mutex<Vec<std::thread::JoinHandle<()>>> {
    static HANDLES: std::sync::OnceLock<std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>> =
        std::sync::OnceLock::new();
    HANDLES.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// Signals all background stack-dump and hang-watch threads to exit quietly
/// without dumping stacks during or after title teardown, and joins them so
/// no watchdog can still be walking stacks while title images unload.
pub fn stop_watchdogs() {
    {
        let (lock, cv) = watchdog_gate();
        let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
        *stopped = true;
        cv.notify_all();
    }
    let handles: Vec<_> = {
        let mut guard = watchdog_handles().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    let me = std::thread::current().id();
    for handle in handles {
        if handle.thread().id() != me {
            let _ = handle.join();
        }
    }
}

/// Sleeps for `dur` unless [`stop_watchdogs`] is signaled. Returns `true` if
/// stopped early and the caller should exit quietly.
fn wait_or_stopped(dur: Duration) -> bool {
    let (lock, cv) = watchdog_gate();
    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    let (guard, _) = cv
        .wait_timeout_while(guard, dur, |stopped| !*stopped)
        .unwrap_or_else(|e| e.into_inner());
    *guard
}

/// Parses `STRATA_STACKS=<sec>[,<sec>...]` and spawns a background watchdog
/// thread that logs all thread locations at each requested offset.
pub fn schedule_from_env() {
    reset_watchdogs();
    let mut secs: Vec<u64> = crate::envx::var("STRATA_STACKS")
        .ok()
        .map(|raw| {
            raw.split(',')
                .filter_map(|s| s.trim().parse::<u64>().ok())
                .collect()
        })
        .unwrap_or_default();
    if let Some(at) = thread_dump_at_from_env() {
        secs.push(at);
    }
    if !secs.is_empty() {
        secs.sort_unstable();
        secs.dedup();
        if let Ok(handle) = std::thread::Builder::new()
            .name("strata-stacks".into())
            .spawn(move || {
                let mut elapsed = 0u64;
                for target in secs {
                    if target > elapsed {
                        if wait_or_stopped(Duration::from_secs(target - elapsed)) {
                            break;
                        }
                        elapsed = target;
                    }
                    let threads = dump_all_thread_stacks();
                    crate::crash::log_line(&format!(
                        "STRATA_STACKS @{target}s ({} threads):",
                        threads.len()
                    ));
                    for t in threads {
                        crate::crash::log_line(&format!(
                            "  tid={}{} rip={} [{}] <- {}",
                            t.tid,
                            if t.tid == present_thread() {
                                " (PRESENTS)"
                            } else {
                                ""
                            },
                            t.location,
                            t.waiting_on.as_deref().unwrap_or("-"),
                            t.callers.join(" <- ")
                        ));
                    }
                }
            })
        {
            watchdog_handles()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(handle);
        }
    }
    if let Some(watch_s) = hang_watch_secs_from_env() {
        if let Ok(handle) = std::thread::Builder::new()
            .name("strata-hang-watch".into())
            .spawn(move || {
                let mut last_beat = FRAME_HEARTBEAT.load(std::sync::atomic::Ordering::Relaxed);
                loop {
                    if wait_or_stopped(Duration::from_secs(watch_s)) {
                        break;
                    }
                    let now_beat = FRAME_HEARTBEAT.load(std::sync::atomic::Ordering::Relaxed);
                    if now_beat == last_beat {
                        if let Some(in_flight) =
                            strata_gpu::pipeline_in_flight::format_in_flight_summary()
                        {
                            crate::crash::log_line(&in_flight);
                        }
                        let threads = dump_all_thread_stacks();
                        crate::crash::log_line(&format!(
                            "STRATA_HANG_WATCH_S stalled for {watch_s}s at frame {now_beat} ({} threads):",
                            threads.len()
                        ));
                        for t in threads {
                            crate::crash::log_line(&format!("  tid={} rip={}", t.tid, t.location));
                        }
                        break;
                    }
                    last_beat = now_beat;
                }
            })
        {
            watchdog_handles()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(handle);
        }
    }
}

static FRAME_HEARTBEAT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Advances the live frame heartbeat monitored by `strata-hang-watch`.
pub fn bump_frame_heartbeat() {
    FRAME_HEARTBEAT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dumps_other_threads_without_panicking() {
        let (tx, rx) = std::sync::mpsc::channel();
        let h = std::thread::spawn(move || {
            let _ = rx.recv();
        });
        let _stacks = dump_all_thread_stacks();
        let _ = tx.send(());
        let _ = h.join();
    }

    #[test]
    fn concurrent_thread_dumps_do_not_deadlock() {
        let a = std::thread::spawn(|| {
            for _ in 0..20 {
                let _ = dump_all_thread_stacks();
            }
        });
        let b = std::thread::spawn(|| {
            for _ in 0..20 {
                let _ = dump_all_thread_stacks();
            }
        });
        a.join().unwrap();
        b.join().unwrap();
    }

    #[test]
    fn stop_watchdogs_interrupts_wait_promptly() {
        reset_watchdogs();
        let started = std::time::Instant::now();
        let h = std::thread::spawn(|| wait_or_stopped(Duration::from_secs(30)));
        std::thread::sleep(Duration::from_millis(15));
        stop_watchdogs();
        let stopped = h.join().unwrap();
        assert!(stopped, "wait_or_stopped should report early stop");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "stop_watchdogs should wake waiter promptly"
        );
    }
}
