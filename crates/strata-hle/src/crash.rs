//! Crash reporter: names a fault as `module+rva` and unwinds the faulting
//! thread's stack, writing both to stderr and a crash log.
//!
//! Installed as the unhandled-exception filter, so the title's own SEH and
//! C++ handlers (and Strata's console-instruction VEH) see every exception
//! first; only faults nobody handles reach the report. Unwinding uses the
//! `.pdata` the OS loader registered for each module.

#[cfg(not(windows))]
use crate::no_windows::GetLastError;
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Writes an all-thread crash minidump via [`crate::minidump`] to `path`.
pub fn write_crash_minidump(
    path: &Path,
    threads: &[crate::minidump::ThreadStackSnapshot],
    timestamp_secs: u32,
) -> std::io::Result<usize> {
    crate::minidump::write_all_thread_minidump(path, threads, timestamp_secs)
}

#[cfg(windows)]
unsafe extern "system" {
    fn SetUnhandledExceptionFilter(
        filter: Option<unsafe extern "win64" fn(*mut ExceptionPointers) -> i32>,
    ) -> *mut c_void;
    fn GetModuleHandleExW(flags: u32, addr: *const u16, module: *mut *mut c_void) -> i32;
    fn FreeLibrary(module: *mut c_void) -> i32;
    fn GetModuleFileNameW(module: *mut c_void, name: *mut u16, size: u32) -> u32;
    fn RtlLookupFunctionEntry(pc: u64, image_base: *mut u64, history: *mut c_void) -> *mut c_void;
    fn RtlVirtualUnwind(
        handler_type: u32,
        image_base: u64,
        pc: u64,
        function_entry: *mut c_void,
        context: *mut Context,
        handler_data: *mut *mut c_void,
        establisher_frame: *mut u64,
        context_pointers: *mut c_void,
    ) -> *mut c_void;
    fn RtlCaptureContext(context: *mut Context);
    fn GetCurrentProcess() -> *mut c_void;
    fn GetLastError() -> u32;
    fn ReadProcessMemory(
        process: *mut c_void,
        base: *const c_void,
        buffer: *mut c_void,
        size: usize,
        bytes_read: *mut usize,
    ) -> i32;
}

const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x4;
const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x2;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
const MAX_FRAMES: usize = 64;
const CONTEXT_RSP: usize = 0x98;
const CONTEXT_RIP: usize = 0xF8;

#[repr(C)]
struct ExceptionRecord {
    code: u32,
    flags: u32,
    record: *mut ExceptionRecord,
    address: *mut c_void,
    parameter_count: u32,
    information: [usize; 15],
}

#[repr(C)]
struct ExceptionPointers {
    record: *mut ExceptionRecord,
    context: *mut Context,
}

/// Windows x64 `CONTEXT`: 1232 bytes, 16-byte aligned. Only `Rsp` and `Rip`
/// are read here; the rest is passed through to the unwinder.
#[repr(C, align(16))]
#[derive(Clone)]
pub struct Context([u8; 1232]);

impl Context {
    fn reg(&self, off: usize) -> u64 {
        u64::from_le_bytes(self.0[off..off + 8].try_into().unwrap())
    }
    fn set_reg(&mut self, off: usize, v: u64) {
        self.0[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    pub fn rip(&self) -> u64 {
        self.reg(CONTEXT_RIP)
    }

    /// A copy of a `CONTEXT` (an exception's).
    ///
    /// # Safety
    /// `p` points at a whole x64 `CONTEXT`.
    pub unsafe fn from_raw(p: *const u8) -> Box<Self> {
        let mut ctx = Box::new(Self([0; 1232]));
        // SAFETY: the caller's CONTEXT is 1232 bytes.
        unsafe { std::ptr::copy_nonoverlapping(p, ctx.0.as_mut_ptr(), 1232) };
        ctx
    }

    /// The calling thread's context, as `RtlCaptureContext` reports it.
    #[cfg(windows)]
    pub fn capture() -> Box<Self> {
        let mut ctx = Box::new(Self([0; 1232]));
        // SAFETY: a properly sized and aligned CONTEXT.
        unsafe { RtlCaptureContext(&mut *ctx) };
        ctx
    }
}

fn log_path() -> &'static Mutex<PathBuf> {
    static PATH: OnceLock<Mutex<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| Mutex::new(std::env::temp_dir().join("strata-crash.log")))
}

fn ipc_pipe_path() -> &'static Mutex<Option<PathBuf>> {
    static PIPE: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
    PIPE.get_or_init(|| {
        let initial = crate::envx::var("STRATA_CRASH_PIPE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Mutex::new(initial)
    })
}

/// Configures the launcher IPC pipe (or file) path for structured crash reports.
pub fn set_ipc_pipe(path: Option<PathBuf>) {
    *ipc_pipe_path().lock().unwrap_or_else(|e| e.into_inner()) = path;
}

/// Structured crash/panic report emitted to the crash log and launcher IPC pipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrashReport {
    pub kind: &'static str,
    pub code: Option<u32>,
    pub message: String,
    pub location: Option<String>,
    pub backtrace: Vec<String>,
    pub timestamp_secs: u64,
}

impl CrashReport {
    pub fn to_json_line(&self) -> String {
        fn esc(s: &str) -> String {
            let mut out = String::with_capacity(s.len());
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out
        }
        let code_json = match self.code {
            Some(c) => format!("\"0x{c:08X}\""),
            None => "null".to_string(),
        };
        let loc_json = match &self.location {
            Some(l) => format!("\"{}\"", esc(&strata_gpu::perf::scrub_sensitive_paths(l))),
            None => "null".to_string(),
        };
        let frames: Vec<String> = self
            .backtrace
            .iter()
            .map(|f| format!("\"{}\"", esc(&strata_gpu::perf::scrub_sensitive_paths(f))))
            .collect();
        format!(
            "{{\"schema\":\"strata-crash-v1\",\"kind\":\"{}\",\"code\":{},\"message\":\"{}\",\"location\":{},\"timestamp_secs\":{},\"backtrace\":[{}]}}",
            self.kind,
            code_json,
            esc(&strata_gpu::perf::scrub_sensitive_paths(&self.message)),
            loc_json,
            self.timestamp_secs,
            frames.join(",")
        )
    }
}

fn unix_timestamp_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Emits a structured JSON crash report over the configured launcher IPC pipe, if any.
pub fn emit_ipc_crash_report(report: &CrashReport) -> bool {
    let target = ipc_pipe_path()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let Some(path) = target else {
        return false;
    };
    let line = report.to_json_line();
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        return writeln!(f, "{line}").is_ok();
    }
    false
}

/// Installs the Rust panic hook that logs panics and emits structured reports to the launcher IPC pipe.
pub fn install_panic_hook() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        // The default hook is intentionally dropped: it would print the raw,
        // unscrubbed panic message; `log_line` below prints the scrubbed form.
        let _default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = info.payload().downcast_ref::<String>() {
                s.clone()
            } else {
                "non-string panic payload".to_string()
            };
            let location = info
                .location()
                .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
            let bt = std::backtrace::Backtrace::force_capture().to_string();
            let frames: Vec<String> = bt
                .lines()
                .take(MAX_FRAMES)
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect();
            let unknown_pm4 = crate::console_list::unknown_packets();
            if !unknown_pm4.is_empty() {
                log_line(&format!("undecoded inline PM4 packets: {unknown_pm4:?}"));
            }
            let report = CrashReport {
                kind: "panic",
                code: None,
                message: msg.clone(),
                location: location.clone(),
                backtrace: frames.clone(),
                timestamp_secs: unix_timestamp_secs(),
            };
            log_line(&format!(
                "rust panic{}: {msg}",
                location
                    .as_deref()
                    .map(|l| format!(" at {l}"))
                    .unwrap_or_default()
            ));
            for frame in frames.iter().take(16) {
                log_line(&format!("  {frame}"));
            }
            let _ = emit_ipc_crash_report(&report);
            flush_log(std::time::Duration::from_secs(3));
        }));
    });
}

/// Installs the GPU device-fault callback in [`strata_gpu::tdr`] so any
/// `VK_ERROR_DEVICE_LOST` diagnostic is routed directly to `strata-crash.log`,
/// the launcher IPC crash pipe, and wakes parked multi-fence waiters.
pub fn install_gpu_fault_callback() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        strata_gpu::tdr::register_fault_log_callback(std::sync::Arc::new(report_gpu_device_fault));
    });
}

/// Logs a [`strata_gpu::tdr::DeviceFaultDiagnostic`] to `strata-crash.log` and
/// the launcher IPC pipe, and wakes parked multi-fence waiters.
pub fn report_gpu_device_fault(diag: &strata_gpu::tdr::DeviceFaultDiagnostic) {
    log_line(&format!("gpu device lost: {}", diag.to_json_line()));
    crate::hang_guard::device_lost();
    let location = diag
        .fault_address
        .map(strata_gpu::tdr::sign_extend_48bit_va)
        .map(|addr| format!("gpu:{addr:#018x}"))
        .or_else(|| {
            diag.last_marker_word
                .map(|word| format!("marker:{word:#018x}"))
        });
    if let Some(in_flight) = strata_gpu::pipeline_in_flight::format_in_flight_summary_for_tid(None)
    {
        log_line(&in_flight);
    }
    if let Some(calls) = strata_gpu::pipeline_in_flight::format_active_host_calls(None) {
        log_line(&calls);
    }
    let unknown_pm4 = crate::console_list::unknown_packets();
    if !unknown_pm4.is_empty() {
        log_line(&format!("undecoded inline PM4 packets: {unknown_pm4:?}"));
    }
    let report = CrashReport {
        kind: "gpu_device_lost",
        code: Some(0x887A_0005), // DXGI_ERROR_DEVICE_REMOVED
        message: diag.description.clone(),
        location,
        backtrace: vec![diag.to_json_line()],
        timestamp_secs: unix_timestamp_secs(),
    };
    let _ = emit_ipc_crash_report(&report);
    crate::d3d12_abi::notify_device_lost();
    close_after_device_loss();
}

/// The exit code of a run ended by a device loss
/// (`DXGI_ERROR_DEVICE_REMOVED`).
pub const DEVICE_LOST_EXIT_CODE: u32 = 0x887A_0005;

/// Set by [`install`], which only a title run calls.
static TITLE_RUNNING: AtomicBool = AtomicBool::new(false);

/// Ends a title run whose GPU is gone: every thread waited for good behind a
/// black screen. `STRATA_KEEP_AFTER_DEVICE_LOSS=1` leaves it running. The
/// delay lets the rest of the loss report (fault log, marker sentinel) be
/// written by the thread that called.
fn close_after_device_loss() {
    let keep = crate::envx::var("STRATA_KEEP_AFTER_DEVICE_LOSS").is_ok_and(|v| v.trim() == "1");
    if !closes_on_loss(
        TITLE_RUNNING.load(Ordering::Acquire),
        keep,
        cfg!(test) || is_test_binary(std::env::current_exe().ok().as_deref()),
    ) {
        return;
    }
    static CLOSING: AtomicBool = AtomicBool::new(false);
    if CLOSING.swap(true, Ordering::AcqRel) {
        return;
    }
    log_line(&format!(
        "the graphics card was reset by Windows (device lost): Strata is closing \
         (exit code {DEVICE_LOST_EXIT_CODE:#x}; STRATA_KEEP_AFTER_DEVICE_LOSS=1 keeps it open)"
    ));
    let _ = std::thread::Builder::new()
        .name("strata-device-lost".into())
        .spawn(|| {
            std::thread::sleep(std::time::Duration::from_secs(3));
            flush_log(std::time::Duration::from_secs(3));
            end_process(DEVICE_LOST_EXIT_CODE);
        });
}

/// A title is running, nothing asked to keep it, and this is no test.
fn closes_on_loss(title: bool, keep: bool, test: bool) -> bool {
    title && !keep && !test
}

/// A cargo test binary lives in `deps` (`out` since cargo 1.100), and some
/// run a title.
fn is_test_binary(exe: Option<&std::path::Path>) -> bool {
    exe.and_then(|e| e.parent()?.file_name())
        .is_some_and(|d| d == "deps" || d == "out")
}

/// Ends the process without running anything else of it: the other threads are
/// stuck behind the lost device.
fn end_process(code: u32) {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn TerminateProcess(process: isize, code: u32) -> i32;
        }
        // SAFETY: the pseudo-handle -1 is this process.
        unsafe { TerminateProcess(-1, code) };
    }
    #[cfg(not(windows))]
    std::process::exit(code as i32);
}

/// Appends a path-scrubbed line to the crash log (and stderr) without
/// clobbering the calling thread's Win32 `GetLastError()` value.
///
/// The line is queued and written by one writer thread, so the caller never
/// waits on stderr: in boots G6-G9 (2026-12-18) one write stayed in
/// `NtWriteFile` for good, and every thread that logged after it, the frame
/// thread included, waited behind it. A write stuck longer than
/// `STRATA_LOG_STALL_S` (default 60; `0` off) ends the process (code
/// `ERROR_TIMEOUT`, 1460) instead of leaving a frozen game.
pub fn log_line(text: &str) {
    crate::envx::keep_last_error(|| {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let t = START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64();
        let clean = strata_gpu::perf::scrub_sensitive_paths(text);
        log_queue::push(format!("[strata {t:7.1}s] {clean}\n"), clean);
    });
}

/// Waits up to `timeout` for queued log lines to be written.
pub fn flush_log(timeout: std::time::Duration) {
    log_queue::flush(timeout);
}

mod log_queue {
    use std::collections::VecDeque;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    /// Lines queued at most; more are counted and dropped.
    const CAP: usize = 100_000;

    struct Queue {
        lines: VecDeque<(String, String)>,
        dropped: u64,
        /// Lines taken by the writer and not yet written.
        writing: usize,
    }

    static QUEUE: Mutex<Queue> = Mutex::new(Queue {
        lines: VecDeque::new(),
        dropped: 0,
        writing: 0,
    });
    static READY: Condvar = Condvar::new();
    static DONE: Condvar = Condvar::new();
    /// Milliseconds since `EPOCH` when the write under way began (0: none).
    static BUSY_SINCE: AtomicU64 = AtomicU64::new(0);
    static EPOCH: OnceLock<Instant> = OnceLock::new();

    fn now_ms() -> u64 {
        EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
    }

    fn start() {
        static STARTED: OnceLock<bool> = OnceLock::new();
        STARTED.get_or_init(|| {
            let _ = now_ms();
            let writer = std::thread::Builder::new()
                .name("strata-log".into())
                .spawn(writer);
            if writer.is_ok() {
                let stall = crate::envx::var("STRATA_LOG_STALL_S")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(60);
                if stall > 0 {
                    let _ = std::thread::Builder::new()
                        .name("strata-log-watchdog".into())
                        .spawn(move || watchdog(stall));
                }
            }
            writer.is_ok()
        });
    }

    pub(super) fn push(line: String, clean: String) {
        start();
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.lines.len() >= CAP {
            q.dropped += 1;
            return;
        }
        q.lines.push_back((line, clean));
        drop(q);
        READY.notify_one();
    }

    pub(super) fn flush(timeout: Duration) {
        let end = Instant::now() + timeout;
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        while !q.lines.is_empty() || q.writing > 0 {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            q = DONE
                .wait_timeout(q, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    fn writer() {
        loop {
            let (batch, dropped) = {
                let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                while q.lines.is_empty() {
                    q = READY.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                let batch: Vec<_> = q.lines.drain(..).collect();
                q.writing = batch.len();
                (batch, std::mem::take(&mut q.dropped))
            };
            BUSY_SINCE.store(now_ms(), SeqCst);
            let path = super::log_path()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let mut text = String::new();
                if dropped > 0 {
                    text.push_str(&format!(
                        "{dropped} log lines dropped (the log queue was full)\n"
                    ));
                }
                for (_, clean) in &batch {
                    text.push_str(clean);
                    text.push('\n');
                }
                let _ = f.write_all(text.as_bytes());
                let _ = f.flush();
            }
            let mut out = String::new();
            if dropped > 0 {
                out.push_str(&format!(
                    "[strata] {dropped} log lines dropped (the log queue was full)\n"
                ));
            }
            for (line, _) in &batch {
                out.push_str(line);
            }
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(out.as_bytes());
            let _ = err.flush();
            BUSY_SINCE.store(0, SeqCst);
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            q.writing = 0;
            drop(q);
            DONE.notify_all();
        }
    }

    fn watchdog(stall_s: u64) {
        unsafe extern "system" {
            fn TerminateProcess(process: isize, code: u32) -> i32;
        }
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let since = BUSY_SINCE.load(SeqCst);
            if since != 0 && now_ms().saturating_sub(since) > stall_s * 1000 {
                if let Ok(path) = super::log_path().try_lock()
                    && let Ok(mut f) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&*path)
                {
                    let _ = writeln!(
                        f,
                        "log watchdog: stderr write stalled for {stall_s}s; terminating process (code 1460)"
                    );
                    let _ = f.flush();
                }
                // SAFETY: the pseudo-handle -1 is this process.
                unsafe { TerminateProcess(-1, 1460) };
            }
        }
    }
}

/// Returns the current crash-log destination.
pub fn log_destination() -> PathBuf {
    log_path().lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn announce_log_destination() {
    let path = log_destination();
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(mut f) => {
            let _ = writeln!(
                f,
                "--- strata session start (pid={}, ts={}) ---",
                std::process::id(),
                unix_timestamp_secs()
            );
            eprintln!("[strata] crash log: {}", path.display());
        }
        Err(error) => eprintln!(
            "[strata] warning: cannot write crash log {}: {error}",
            path.display()
        ),
    }
}

/// Installs the reporter. `log` overrides the default `%TEMP%\strata-crash.log`.
#[cfg(windows)]
pub fn install(log: Option<PathBuf>) {
    if let Some(log) = log {
        *log_path().lock().unwrap_or_else(|e| e.into_inner()) = log;
    }
    announce_log_destination();
    install_panic_hook();
    // SAFETY: installs a process-wide filter; the previous one is dropped.
    unsafe { SetUnhandledExceptionFilter(Some(unhandled)) };
    install_abort_reporter();
    TITLE_RUNNING.store(true, Ordering::Release);
}

/// UCRT's `abort()` raises `SIGABRT`, then ends the process with code 3 and
/// no message. It is reached from inside host DLLs too (`vcruntime`'s
/// `terminate` for an exception leaving a `noexcept` function, a pure
/// virtual call), past any import hook, so the shared UCRT signal table is
/// where the stack can still be recorded. A title that installs its own
/// `SIGABRT` handler replaces this one.
#[cfg(windows)]
fn install_abort_reporter() {
    const SIGABRT: i32 = 22;
    extern "C" fn on_sigabrt(_sig: i32) {
        log_current_stack("abort() raised SIGABRT (the process ends with code 3); stack:");
        flush_log(std::time::Duration::from_secs(3));
    }
    let signal = crate::loader::host_export("ucrtbase.dll", "signal");
    if signal != 0 {
        type Signal = unsafe extern "C" fn(i32, extern "C" fn(i32)) -> usize;
        // SAFETY: ucrtbase's `signal` has this signature.
        unsafe { std::mem::transmute::<usize, Signal>(signal)(SIGABRT, on_sigabrt) };
    }
    extern "C" fn on_purecall() {
        log_current_stack("pure virtual function call (_purecall); stack:");
        flush_log(std::time::Duration::from_secs(3));
    }
    let set_purecall = crate::loader::host_export("ucrtbase.dll", "_set_purecall_handler");
    if set_purecall != 0 {
        type SetPurecall = unsafe extern "C" fn(extern "C" fn()) -> usize;
        // SAFETY: ucrtbase's `_set_purecall_handler` has this signature.
        unsafe { std::mem::transmute::<usize, SetPurecall>(set_purecall)(on_purecall) };
    }
    extern "C" fn on_invalid_param(
        _expr: *const u16,
        _func: *const u16,
        _file: *const u16,
        _line: u32,
        _reserved: usize,
    ) {
        log_current_stack("CRT invalid parameter handler invoked; stack:");
        flush_log(std::time::Duration::from_secs(3));
    }
    let set_inv = crate::loader::host_export("ucrtbase.dll", "_set_invalid_parameter_handler");
    if set_inv != 0 {
        type InvFn = extern "C" fn(*const u16, *const u16, *const u16, u32, usize);
        type SetInv = unsafe extern "C" fn(InvFn) -> usize;
        // SAFETY: ucrtbase's `_set_invalid_parameter_handler` has this signature.
        unsafe { std::mem::transmute::<usize, SetInv>(set_inv)(on_invalid_param) };
    }
    extern "C" fn on_atexit() {
        flush_log(std::time::Duration::from_secs(2));
    }
    let atexit = crate::loader::host_export("ucrtbase.dll", "atexit");
    if atexit != 0 {
        type AtExit = unsafe extern "C" fn(extern "C" fn()) -> i32;
        // SAFETY: ucrtbase's `atexit` has this signature.
        unsafe { std::mem::transmute::<usize, AtExit>(atexit)(on_atexit) };
    }
}

/// Installs the Rust panic hook on non-Windows hosts.
#[cfg(not(windows))]
pub fn install(log: Option<PathBuf>) {
    if let Some(log) = log {
        *log_path().lock().unwrap_or_else(|e| e.into_inner()) = log;
    }
    announce_log_destination();
    install_panic_hook();
    TITLE_RUNNING.store(true, Ordering::Release);
}

/// `module+0xrva` for an address in a loaded module (title images by their
/// original name), a named stub, or the bare address.
pub fn describe_address(addr: usize) -> String {
    if let Some(site) = crate::stubs::site_of(addr) {
        return format!("<stub {}!{}>", site.dll, site.symbol);
    }
    match module_at(addr) {
        Some((name, base)) => format!("{name}+0x{:x}", addr - base),
        None => format!("0x{addr:x}"),
    }
}

/// The module holding `addr` (title images by their original name) and its
/// base address.
#[cfg(not(windows))]
pub fn module_at(addr: usize) -> Option<(String, usize)> {
    crate::title::title_module_at(addr)
}

/// The module holding `addr` (title images by their original name) and its
/// base address.
#[cfg(windows)]
pub fn module_at(addr: usize) -> Option<(String, usize)> {
    if let Some(found) = crate::title::title_module_at(addr) {
        return Some(found);
    }
    let mut module = std::ptr::null_mut();
    // SAFETY: FROM_ADDRESS takes an address in place of a name.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr as *const u16,
            &mut module,
        )
    };
    if ok == 0 || module.is_null() {
        return None;
    }
    let mut buf = [0u16; 260];
    // SAFETY: `buf` holds 260 UTF-16 units.
    let n = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&buf[..n]);
    let name = path.rsplit(['\\', '/']).next().unwrap_or(&path).to_owned();
    Some((name, module as usize))
}

/// Logs the 256 bytes around `at` (from 64 before it), if they can be read.
pub(crate) fn log_memory(name: &str, at: usize) {
    let start = at.saturating_sub(0x40) & !0xf;
    // The next page may be unmapped: fall back to this page's rest.
    let page_rest = 0x1000 - (start & 0xfff);
    if let Some(bytes) =
        read_process_bytes(start, 0x100).or_else(|| read_process_bytes(start, page_rest.min(0x100)))
    {
        log_line(&format!(
            "memory at {name}={at:#x} ({}, title reserve: {}):",
            describe_region(at),
            crate::xmem_reserve::is_reserved_range(at as u64, 1)
        ));
        for (i, row) in bytes.chunks(16).enumerate() {
            let hex: Vec<String> = row.iter().map(|b| format!("{b:02x}")).collect();
            log_line(&format!("  {:#014x}: {}", start + i * 16, hex.join(" ")));
        }
        for line in crate::stray_store::describe(at) {
            log_line(&line);
        }
    }
}

/// The title memory that the objects in `regs` point at from their first 0x60
/// bytes, and who wrote near it. The bad value of run G258 was in a table a
/// register's object pointed at, and nothing in the report showed that table.
fn log_pointed_at(regs: &[(&str, usize)]) {
    /// Title memory: the main heap and up to the end of its windows.
    const TITLE: std::ops::Range<usize> = strata_gpu::uma::TITLE_FROM as usize..0x80_0000_0000;
    const MOST: usize = 12;
    let mut seen = std::collections::BTreeSet::new();
    for (name, at) in regs.iter().filter(|(_, at)| TITLE.contains(at)) {
        let Some(bytes) = read_process_bytes(*at, 0x60) else {
            continue;
        };
        for (i, q) in bytes.chunks_exact(8).enumerate() {
            let p = u64::from_le_bytes(q.try_into().unwrap_or_default()) as usize;
            if !TITLE.contains(&p) || seen.len() >= MOST || !seen.insert(p) {
                continue;
            }
            let from = format!("[{name}+{:#x}]", i * 8);
            log_memory(&from, p);
            for line in strata_gpu::watch::near(p as u64, 0x100, |h| {
                crate::hang_guard::title_of_spirv(h).and_then(crate::hang_guard::name_of_title)
            }) {
                log_line(&format!("near {from}={p:#x}: {line}"));
            }
        }
    }
}

/// The title memory the innermost frames keep pointers to: registers a callee
/// saved hold its callers' objects (run G277's damaged map was only there).
fn log_stack_objects(rsp: usize) {
    const TITLE: std::ops::Range<usize> = strata_gpu::uma::TITLE_FROM as usize..0x80_0000_0000;
    const MOST: usize = 10;
    let Some(bytes) = read_process_bytes(rsp, 0x300) else {
        return;
    };
    let mut seen = std::collections::BTreeSet::new();
    for (i, q) in bytes.chunks_exact(8).enumerate() {
        let p = u64::from_le_bytes(q.try_into().unwrap_or_default()) as usize;
        if TITLE.contains(&p) && seen.len() < MOST && seen.insert(p) {
            log_memory(&format!("[RSP+{:#x}]", i * 8), p);
        }
    }
}

/// Reads process memory without dereferencing an address supplied by a faulting
/// thread. Unreadable or partially readable pages produce no bytes.
#[cfg(not(windows))]
pub(crate) fn read_process_bytes(_address: usize, _length: usize) -> Option<Vec<u8>> {
    None
}

/// Reads process memory without dereferencing an address supplied by a faulting
/// thread. Unreadable or partially readable pages produce no bytes.
#[cfg(windows)]
pub(crate) fn read_process_bytes(address: usize, length: usize) -> Option<Vec<u8>> {
    if length == 0 || address.checked_add(length).is_none() {
        return None;
    }
    let mut bytes = vec![0; length];
    let mut read = 0;
    // SAFETY: the output buffer is valid; Windows validates the source range.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            bytes.as_mut_ptr().cast(),
            length,
            &mut read,
        )
    };
    (ok != 0 && read == length).then_some(bytes)
}

#[cfg(windows)]
/// The Windows region holding `addr`: its allocation base, size, state,
/// protection and type (private, mapped or image).
#[cfg(windows)]
fn describe_region(addr: usize) -> String {
    #[repr(C)]
    #[derive(Default)]
    struct Mbi {
        base: usize,
        alloc_base: usize,
        alloc_protect: u32,
        partition: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(addr: *const std::ffi::c_void, info: *mut Mbi, len: usize) -> usize;
    }
    let mut m = Mbi::default();
    // SAFETY: VirtualQuery only writes the out-structure of the given size.
    let n = unsafe { VirtualQuery(addr as *const _, &mut m, std::mem::size_of::<Mbi>()) };
    if n == 0 {
        return "no region".into();
    }
    let kind = match m.kind {
        0x20000 => "private",
        0x40000 => "mapped",
        0x1000000 => "image",
        _ => "free",
    };
    format!(
        "region {:#x}+{:#x} of allocation {:#x}, state {:#x}, protect {:#x}, {kind}",
        m.base, m.region_size, m.alloc_base, m.state, m.protect
    )
}

#[cfg(not(windows))]
fn describe_region(_addr: usize) -> String {
    String::new()
}

fn breakpoint_instruction_bytes(address: usize) -> Option<String> {
    // Read from the exception address itself. A read across a page boundary
    // may fail, so retry the first byte for a minimally useful diagnostic.
    let bytes = read_process_bytes(address, 8).or_else(|| read_process_bytes(address, 1))?;
    Some(
        bytes
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" "),
    )
}

/// Logs `headline` and the calling thread's stack to the crash log, for a
/// title that ends itself without an exception (`abort`, `terminate`).
#[cfg(windows)]
pub fn log_current_stack(headline: &str) {
    log_line(headline);
    for (i, pc) in walk_stack(&Context::capture()).into_iter().enumerate() {
        log_line(&format!("  #{i:<2} {}", describe_address(pc)));
    }
}

#[cfg(not(windows))]
pub fn log_current_stack(headline: &str) {
    log_line(headline);
}

#[cfg(windows)]
struct PinnedModule(*mut c_void);

#[cfg(windows)]
impl Drop for PinnedModule {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: handle was acquired with `GetModuleHandleExW` without `UNCHANGED_REFCOUNT`.
            unsafe {
                FreeLibrary(self.0);
            }
        }
    }
}

/// Return addresses of the stack `ctx` describes, innermost first.
#[cfg(not(windows))]
pub fn walk_stack(ctx: &Context) -> Vec<usize> {
    vec![ctx.rip() as usize]
}

/// Return addresses of the stack `ctx` describes, innermost first.
#[cfg(windows)]
pub fn walk_stack(ctx: &Context) -> Vec<usize> {
    let mut ctx = ctx.clone();
    let mut frames = Vec::new();
    while frames.len() < MAX_FRAMES {
        let pc = ctx.rip();
        if pc == 0 {
            break;
        }
        frames.push(pc as usize);
        // Pin host DLLs across `RtlLookupFunctionEntry`/`RtlVirtualUnwind` so a
        // concurrently unloading DLL cannot unmap its `.pdata` mid-unwind.
        let _pin = if crate::title::title_module_at(pc as usize).is_none()
            && !crate::stubs::in_code_arena(pc as usize)
        {
            let mut module = std::ptr::null_mut();
            // SAFETY: `FROM_ADDRESS` pins the module containing `pc` until `FreeLibrary`.
            let ok = unsafe {
                GetModuleHandleExW(
                    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                    pc as *const u16,
                    &mut module,
                )
            };
            if ok == 0 || module.is_null() {
                break;
            }
            Some(PinnedModule(module))
        } else {
            None
        };
        let mut image_base = 0u64;
        // SAFETY: lookup only.
        let entry = unsafe { RtlLookupFunctionEntry(pc, &mut image_base, std::ptr::null_mut()) };
        if entry.is_null() {
            // A leaf function: its return address is at [rsp].
            let rsp = ctx.reg(CONTEXT_RSP);
            if rsp == 0 || !rsp.is_multiple_of(8) {
                break;
            }
            let Some(bytes) = read_process_bytes(rsp as usize, 8) else {
                break;
            };
            let ret = u64::from_le_bytes(bytes.try_into().unwrap());
            let Some(next_rsp) = rsp.checked_add(8) else {
                break;
            };
            ctx.set_reg(CONTEXT_RIP, ret);
            ctx.set_reg(CONTEXT_RSP, next_rsp);
        } else {
            let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
            // SAFETY: `entry` belongs to `image_base`; `ctx` is a full CONTEXT.
            unsafe {
                RtlVirtualUnwind(
                    0,
                    image_base,
                    pc,
                    entry,
                    &mut ctx,
                    &mut data,
                    &mut frame,
                    std::ptr::null_mut(),
                );
            }
        }
        if ctx.rip() == pc && frames.len() > 1 {
            break;
        }
    }
    frames
}

/// Validates that a frame establisher address `reg - frame_offset` lies within
/// `[stack_low, stack_high - 16]` and is 8-byte aligned before `RtlVirtualUnwind`.
#[allow(dead_code)]
pub(crate) fn establisher_in_bounds(
    reg: u64,
    frame_offset: u64,
    stack_low: u64,
    stack_high: u64,
) -> bool {
    let Some(est) = reg.checked_sub(frame_offset) else {
        return false;
    };
    let Some(limit) = stack_high.checked_sub(16) else {
        return false;
    };
    est >= stack_low && est <= limit && est.is_multiple_of(8)
}

fn read_register_string(addr: usize) -> Option<String> {
    if addr < 0x1_0000 {
        return None;
    }
    let bytes = read_process_bytes(addr, 256)?;
    let ascii_end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    if ascii_end >= 6
        && bytes[..ascii_end]
            .iter()
            .all(|&b| matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7E))
    {
        return String::from_utf8(bytes[..ascii_end].to_vec()).ok();
    }
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .take_while(|&u| u != 0)
        .collect();
    if units.len() >= 6
        && units
            .iter()
            .all(|&u| matches!(u, 0x09 | 0x0A | 0x0D | 0x20..=0x7E))
    {
        return String::from_utf16(&units).ok();
    }
    None
}

fn exception_name(code: u32) -> &'static str {
    match code {
        0xC000_0005 => "access violation",
        0xC000_001D => "illegal instruction",
        0xC000_0094 => "integer divide by zero",
        0xC000_00FD => "stack overflow",
        0xC000_0409 => "stack buffer overrun",
        0x8000_0003 => "breakpoint",
        0xE06D_7363 => "unhandled C++ exception",
        _ => "exception",
    }
}

/// Ends the process when a crash report hangs.
///
/// Boots G6-G8 (2026-12-18): five title threads faulted within seconds; the
/// thread writing the first report stayed in `NtWriteFile` on stderr while
/// holding its lock, the other four waited on that lock, every other thread
/// that logged waited too, and the game froze for the rest of the run instead
/// of ending. While any report is under way for longer than
/// `STRATA_CRASH_REPORT_TIMEOUT_S` (default 30; `0` off) the process is
/// ended with the exception's code. A handler that returns in time (the
/// title's recoverable faults resume) disarms it.
mod report_watchdog {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

    static ACTIVE: AtomicU32 = AtomicU32::new(0);
    /// Milliseconds since `START` when `ACTIVE` last left 0.
    static SINCE_MS: AtomicU64 = AtomicU64::new(0);
    static CODE: AtomicU32 = AtomicU32::new(0);
    static START: OnceLock<std::time::Instant> = OnceLock::new();

    fn now_ms() -> u64 {
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64
    }

    fn timeout_s() -> u64 {
        static T: OnceLock<u64> = OnceLock::new();
        *T.get_or_init(|| {
            crate::envx::var("STRATA_CRASH_REPORT_TIMEOUT_S")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(30)
        })
    }

    pub(super) struct Armed;

    /// Counts one report under way until the returned value is dropped.
    pub(super) fn arm(code: u32) -> Option<Armed> {
        let limit = timeout_s();
        if limit == 0 {
            return None;
        }
        static THREAD: OnceLock<()> = OnceLock::new();
        THREAD.get_or_init(|| {
            let _ = now_ms();
            let _ = std::thread::Builder::new()
                .name("strata-crash-watchdog".into())
                .spawn(move || {
                    #[cfg(windows)]
                    unsafe extern "system" {
                        fn TerminateProcess(process: isize, code: u32) -> i32;
                    }
                    loop {
                        std::thread::sleep(std::time::Duration::from_secs(1));
                        let since = SINCE_MS.load(SeqCst);
                        if ACTIVE.load(SeqCst) > 0 && now_ms().saturating_sub(since) > limit * 1000
                        {
                            let code = CODE.load(SeqCst);
                            if let Ok(path) = super::log_path().try_lock()
                                && let Ok(mut f) = std::fs::OpenOptions::new()
                                    .create(true)
                                    .append(true)
                                    .open(&*path)
                            {
                                let _ = std::io::Write::write_fmt(
                                    &mut f,
                                    format_args!(
                                        "crash report watchdog: report stalled for {limit}s; terminating process (code {code:#010X})\n"
                                    ),
                                );
                                let _ = std::io::Write::flush(&mut f);
                            }
                            #[cfg(not(windows))]
                            std::process::abort();
                            // SAFETY: the pseudo-handle -1 is this process.
                            #[cfg(windows)]
                            unsafe {
                                TerminateProcess(-1, code)
                            };
                        }
                    }
                });
        });
        if ACTIVE.fetch_add(1, SeqCst) == 0 {
            SINCE_MS.store(now_ms(), SeqCst);
            CODE.store(code, SeqCst);
        }
        Some(Armed)
    }

    impl Drop for Armed {
        fn drop(&mut self) {
            ACTIVE.fetch_sub(1, SeqCst);
        }
    }
}

unsafe extern "win64" fn unhandled(info: *mut ExceptionPointers) -> i32 {
    // Capture before logging or cleanup can change the faulting thread's error.
    let last_error = unsafe { GetLastError() };
    let _watch = if info.is_null() || unsafe { (*info).record.is_null() } {
        None
    } else {
        report_watchdog::arm(unsafe { (*(*info).record).code })
    };
    crate::input::stop_all_rumble();
    if info.is_null() || unsafe { (*info).record.is_null() || (*info).context.is_null() } {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the OS hands us valid pointers for the faulting thread.
    let (rec, ctx) = unsafe { (&*(*info).record, &*(*info).context) };
    let at = describe_address(rec.address as usize);
    if let Some(hash) = strata_gpu::pipeline_refused::driver_crash::on_crash() {
        log_line(&format!(
            "the driver crashed compiling pipeline {hash:016x}: it is refused from the next run on"
        ));
    }
    let mut detail = String::new();
    if rec.code == 0xC000_0005 && rec.parameter_count >= 2 {
        let op = match rec.information[0] {
            0 => "reading",
            1 => "writing",
            8 => "executing",
            _ => "touching",
        };
        detail = format!(" {op} 0x{:x}", rec.information[1]);
    }
    let headline = format!(
        "{} (0x{:08X}) at {at}{detail}",
        exception_name(rec.code),
        rec.code
    );
    log_line(&headline);
    // The raw addresses, so a report can be matched against a disassembly
    // without knowing where the image was loaded.
    let module = module_at(rec.address as usize)
        .map(|(name, base)| format!(", module {name} base 0x{base:016X}"))
        .unwrap_or_default();
    let data = if rec.code == 0xC000_0005 && rec.parameter_count >= 2 {
        format!(", data address 0x{:016X}", rec.information[1])
    } else {
        String::new()
    };
    log_line(&format!(
        "fault address 0x{:016X}{module}{data}",
        rec.address as usize
    ));
    log_line(&format!(
        "registers: RIP=0x{:016X} RSP=0x{:016X} RBP=0x{:016X} RAX=0x{:016X} RBX=0x{:016X} RCX=0x{:016X} RDX=0x{:016X} RSI=0x{:016X} RDI=0x{:016X} R8=0x{:016X} R9=0x{:016X} R10=0x{:016X} R11=0x{:016X} R12=0x{:016X} R13=0x{:016X} R14=0x{:016X} R15=0x{:016X}",
        ctx.reg(0xf8),
        ctx.reg(0x98),
        ctx.reg(0xa0),
        ctx.reg(0x78),
        ctx.reg(0x90),
        ctx.reg(0x80),
        ctx.reg(0x88),
        ctx.reg(0xa8),
        ctx.reg(0xb0),
        ctx.reg(0xb8),
        ctx.reg(0xc0),
        ctx.reg(0xc8),
        ctx.reg(0xd0),
        ctx.reg(0xd8),
        ctx.reg(0xe0),
        ctx.reg(0xe8),
        ctx.reg(0xf0),
    ));
    for off in [
        0x78usize, 0x80, 0x88, 0x90, 0xa8, 0xb0, 0xb8, 0xc0, 0xc8, 0xd0, 0xd8, 0xe0, 0xe8, 0xf0,
    ] {
        let v = ctx.reg(off);
        if v > 0x10000 {
            // Close by first: the wider list holds the newest only, and one
            // small store would not be among them (run G262: 8 bytes).
            for (what, radius) in [("at", 0x80), ("near", 0x20000)] {
                for line in strata_gpu::watch::near(v, radius, |h| {
                    crate::hang_guard::title_of_spirv(h).and_then(crate::hang_guard::name_of_title)
                }) {
                    log_line(&format!("{what} reg+{off:#x}={v:#x}: {line}"));
                }
            }
        }
    }
    for off in [
        0x78usize, 0x80, 0x88, 0x90, 0xa0, 0xa8, 0xb0, 0xb8, 0xc0, 0xc8, 0xd0, 0xd8, 0xe0, 0xe8,
        0xf0,
    ] {
        let v = ctx.reg(off);
        if v > 0x10000 {
            for line in crate::owner_check::describe(v) {
                log_line(&format!("owner of reg+{off:#x}: {line}"));
            }
        }
    }
    for line in strata_gpu::watch::recent("sec ", 60) {
        log_line(&line);
    }
    for line in strata_gpu::watch::recent("xm ", 30) {
        log_line(&line);
    }
    for line in strata_gpu::watch::recent("io ", 40) {
        log_line(&line);
    }
    for line in strata_gpu::watch::recent("ds ", 80) {
        log_line(&line);
    }
    // The memory the registers point at: a title heap check that
    // breaks on a bad block header leaves the block in a register, and
    // what overwrote the header often names the writer.
    // `RBX+RDI`: a table's base and a scaled index, as the title's resource
    // stores keep them (the Archive store's slot at its `int3`, run 231).
    let slot = (ctx.reg(0x90) as usize).wrapping_add(ctx.reg(0xb0) as usize);
    let regs = [
        ("RCX", ctx.reg(0x80) as usize),
        ("RDX", ctx.reg(0x88) as usize),
        ("RBX", ctx.reg(0x90) as usize),
        ("RSI", ctx.reg(0xa8) as usize),
        ("RDI", ctx.reg(0xb0) as usize),
        ("R12", ctx.reg(0xd8) as usize),
        ("R13", ctx.reg(0xe0) as usize),
        ("R14", ctx.reg(0xe8) as usize),
        ("R15", ctx.reg(0xf0) as usize),
        ("RBX+RDI", slot),
    ];
    if let Some(bytes) = read_process_bytes(slot, 0x60) {
        for (i, q) in bytes.chunks_exact(8).enumerate() {
            let p = u64::from_le_bytes(q.try_into().unwrap_or_default()) as usize;
            if let Some(text) = read_register_string(p) {
                log_line(&format!("string at [RBX+RDI+{:#x}]: {text:?}", i * 8));
            }
        }
    }
    for (name, at) in regs {
        if at < 0x1_0000 {
            continue;
        }
        log_memory(name, at);
    }
    log_pointed_at(&regs);
    log_stack_objects(ctx.reg(CONTEXT_RSP) as usize);
    if rec.code == 0x8000_0003 {
        log_line(&format!(
            "breakpoint context: thread GetLastError={last_error} (0x{last_error:08X}), flags=0x{:08X}",
            rec.flags
        ));
        if let Some(bytes) = breakpoint_instruction_bytes(rec.address as usize) {
            log_line(&format!("bytes at exception address: {bytes}"));
        }
        for (name, offset) in [
            ("RAX", 0x78),
            ("RCX", 0x80),
            ("RDX", 0x88),
            ("R8", 0xb8),
            ("R9", 0xc0),
        ] {
            if let Some(text) = read_register_string(ctx.reg(offset) as usize) {
                log_line(&format!("register string {name}: {text:?}"));
            }
        }
        log_line(
            "breakpoint was not handled; its source cannot be inferred from unresolved imports alone",
        );
    }
    #[cfg(windows)]
    let faulting_tid = {
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        Some(u64::from(unsafe { GetCurrentThreadId() }))
    };
    #[cfg(not(windows))]
    let faulting_tid: Option<u64> = None;
    if let Some(in_flight) =
        strata_gpu::pipeline_in_flight::format_in_flight_summary_for_tid(faulting_tid)
    {
        log_line(&in_flight);
    }
    if let Some(calls) = strata_gpu::pipeline_in_flight::format_active_host_calls(faulting_tid) {
        log_line(&calls);
    }
    let mut backtrace = Vec::new();
    for (i, pc) in walk_stack(ctx).into_iter().enumerate() {
        let frame = describe_address(pc);
        log_line(&format!("  #{i:<2} {frame}"));
        backtrace.push(frame);
    }
    // A title asserts or faults soon after the files it needs are missing;
    // name them so the report points at the install, not at the code.
    let (missing, total) = crate::files::missing_title_files();
    if total > 0 {
        log_line(&format!(
            "{total} of the title's file calls on console drives failed with not-found before this; first missing paths ({}):",
            missing.len()
        ));
        for path in &missing {
            log_line(&format!("  missing {path}"));
        }
    }
    let unknown_pm4 = crate::console_list::unknown_packets();
    if !unknown_pm4.is_empty() {
        log_line(&format!("undecoded inline PM4 packets: {unknown_pm4:?}"));
    }
    let report = CrashReport {
        kind: "exception",
        code: Some(rec.code),
        message: headline,
        location: Some(at),
        backtrace,
        timestamp_secs: unix_timestamp_secs(),
    };
    // The report's lines are queued: let them reach the log before the
    // process may end.
    flush_log(std::time::Duration::from_secs(5));
    let _ = emit_ipc_crash_report(&report);
    // The title's own filter (kept aside by `hook_set_unhandled_exception_filter`)
    // still decides what happens next, as it would without Strata.
    let title_filter = TITLE_FILTER.load(std::sync::atomic::Ordering::Acquire);
    // The title's filter is its crash reporter. In G8-G10 (2026-12-18) it
    // never returned and the process stayed frozen for the rest of the run,
    // Strata's own watchdog threads included (so it stops other threads).
    // Strata's report is written by now: the process ends here, with the
    // exception's code, unless `STRATA_TITLE_CRASH_FILTER=1` asks for the
    // title's reporter.
    let title_reporter =
        crate::envx::var("STRATA_TITLE_CRASH_FILTER").is_ok_and(|v| v.trim() == "1");
    if title_filter != 0 && !title_reporter {
        unsafe extern "system" {
            fn TerminateProcess(process: isize, code: u32) -> i32;
        }
        // SAFETY: the pseudo-handle -1 is this process.
        unsafe { TerminateProcess(-1, rec.code) };
    }
    if title_filter != 0 {
        type Filter = unsafe extern "win64" fn(*mut ExceptionPointers) -> i32;
        // SAFETY: the title registered this as its top-level filter.
        return unsafe { std::mem::transmute::<usize, Filter>(title_filter)(info) };
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// The top-level filter the title asked for; Strata's own stays installed
/// and calls it after recording the crash.
static TITLE_FILTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `SetUnhandledExceptionFilter` for the title: without this, the title's
/// filter would replace Strata's and its crashes would go unreported.
/// Returns the title's previous filter, as the real call would.
pub unsafe extern "win64" fn hook_set_unhandled_exception_filter(filter: usize) -> usize {
    TITLE_FILTER.swap(filter, std::sync::atomic::Ordering::AcqRel)
}

/// Lines of title debug output copied to the crash log before it stops
/// (the output still reaches a debugger).
const DEBUG_OUTPUT_LOG_LINES: u32 = 256;
static DEBUG_OUTPUT_LINES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn note_debug_output(text: &str) {
    let text = text.trim_end();
    if text.is_empty() {
        return;
    }
    let n = DEBUG_OUTPUT_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < DEBUG_OUTPUT_LOG_LINES {
        log_line(&format!("title debug output: {text}"));
    } else if n == DEBUG_OUTPUT_LOG_LINES {
        log_line("title debug output: further lines are not logged");
    }
}

/// `OutputDebugStringA` for the title: assertion text usually goes here just
/// before an `int3`, so it is kept in the crash log, then passed on.
///
/// # Safety
/// `text` is null or a NUL-terminated string.
pub unsafe extern "win64" fn hook_output_debug_string_a(text: *const i8) {
    if !text.is_null() {
        note_debug_output(&unsafe { std::ffi::CStr::from_ptr(text) }.to_string_lossy());
    }
    let real = crate::loader::host_export("kernel32.dll", "OutputDebugStringA");
    if real != 0 {
        type F = unsafe extern "win64" fn(*const i8);
        unsafe { std::mem::transmute::<usize, F>(real)(text) };
    }
}

/// `OutputDebugStringW`; see [`hook_output_debug_string_a`].
///
/// # Safety
/// `text` is null or a NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn hook_output_debug_string_w(text: *const u16) {
    if !text.is_null() {
        let mut n = 0usize;
        while n < 4096 && unsafe { *text.add(n) } != 0 {
            n += 1;
        }
        note_debug_output(&String::from_utf16_lossy(unsafe {
            std::slice::from_raw_parts(text, n)
        }));
    }
    let real = crate::loader::host_export("kernel32.dll", "OutputDebugStringW");
    if real != 0 {
        type F = unsafe extern "win64" fn(*const u16);
        unsafe { std::mem::transmute::<usize, F>(real)(text) };
    }
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn only_a_title_run_closes_on_a_device_loss() {
        let game = std::path::Path::new("C:/strata/target/release/strata-cli.exe");
        let test = std::path::Path::new("C:/strata/target/debug/deps/probe-1.exe");
        assert!(closes_on_loss(true, false, is_test_binary(Some(game))));
        assert!(!closes_on_loss(false, false, false));
        assert!(!closes_on_loss(true, true, false));
        assert!(!closes_on_loss(true, false, is_test_binary(Some(test))));
    }

    #[test]
    fn describes_addresses_as_module_plus_rva() {
        let text = describe_address(crate::loader::host_export("kernel32.dll", "GetTickCount"));
        assert!(text.to_ascii_lowercase().starts_with("kernel"), "{text}");
        assert!(text.contains("+0x"), "{text}");
        assert_eq!(describe_address(0x10), "0x10");
    }

    #[inline(never)]
    fn capture_here() -> Vec<usize> {
        walk_stack(&Context::capture())
    }

    #[test]
    fn unwinds_through_registered_frames() {
        let frames = capture_here();
        assert!(frames.len() >= 3, "{frames:x?}");
        let me = describe_address(frames[0]);
        let exe = std::env::current_exe().unwrap();
        let exe_name = exe.file_name().unwrap().to_string_lossy();
        assert!(me.starts_with(&*exe_name), "{me} vs {exe_name}");
    }

    #[test]
    fn diagnostic_memory_reads_reject_invalid_addresses() {
        let bytes = [0xcc, 0x90, 0xc3];
        assert_eq!(
            read_process_bytes(bytes.as_ptr() as usize, bytes.len()),
            Some(bytes.to_vec())
        );
        assert_eq!(read_process_bytes(1, 8), None);
        assert_eq!(read_process_bytes(usize::MAX, 2), None);
        assert_eq!(read_process_bytes(bytes.as_ptr() as usize, 0), None);
    }

    #[test]
    fn names_common_exception_codes() {
        assert_eq!(exception_name(0xC000_0005), "access violation");
        assert_eq!(exception_name(0x1234), "exception");
    }

    static IPC_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn emits_structured_crash_report_to_ipc_pipe() {
        let _serial = IPC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp =
            std::env::temp_dir().join(format!("strata-crash-ipc-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        set_ipc_pipe(Some(tmp.clone()));
        let unknown_pm4 = crate::console_list::unknown_packets();
        if !unknown_pm4.is_empty() {
            log_line(&format!("undecoded inline PM4 packets: {unknown_pm4:?}"));
        }
        let report = CrashReport {
            kind: "panic",
            code: None,
            message: "test panic \"quoted\"".to_string(),
            location: Some("crates/strata-cli/src/main.rs:42:5".to_string()),
            backtrace: vec!["strata_cli::main".to_string()],
            timestamp_secs: 1700000000,
        };
        assert!(emit_ipc_crash_report(&report));
        let written = std::fs::read_to_string(&tmp).unwrap();
        assert!(written.contains("\"schema\":\"strata-crash-v1\""));
        assert!(written.contains("\"kind\":\"panic\""));
        assert!(written.contains("test panic \\\"quoted\\\""));
        set_ipc_pipe(None);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn gpu_fault_callback_routes_diagnostic_to_ipc_and_log() {
        let _serial = IPC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ipc_tmp =
            std::env::temp_dir().join(format!("strata-gpu-fault-ipc-{}.jsonl", std::process::id()));
        let log_tmp =
            std::env::temp_dir().join(format!("strata-gpu-fault-log-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&ipc_tmp);
        let _ = std::fs::remove_file(&log_tmp);
        set_ipc_pipe(Some(ipc_tmp.clone()));

        install_gpu_fault_callback();
        let diag = strata_gpu::tdr::DeviceFaultDiagnostic::from_marker(
            strata_gpu::tdr::FaultMarkerBackend::SoftwareBreadcrumbOnly,
            Some(0x1234_5678),
            Some(0xDEAD_BEEF),
            "synthetic VK_ERROR_DEVICE_LOST",
        );
        strata_gpu::tdr::persist_device_fault(&diag, &log_tmp).unwrap();

        let ipc_written = std::fs::read_to_string(&ipc_tmp).unwrap();
        assert!(ipc_written.contains("\"kind\":\"gpu_device_lost\""));
        assert!(ipc_written.contains("\"code\":\"0x887A0005\""));
        assert!(ipc_written.contains("synthetic VK_ERROR_DEVICE_LOST"));
        set_ipc_pipe(None);
        let _ = std::fs::remove_file(&ipc_tmp);
        let _ = std::fs::remove_file(&log_tmp);
    }

    #[test]
    fn crash_report_json_redacts_user_names() {
        let unknown_pm4 = crate::console_list::unknown_packets();
        if !unknown_pm4.is_empty() {
            log_line(&format!("undecoded inline PM4 packets: {unknown_pm4:?}"));
        }
        let report = CrashReport {
            kind: "panic",
            code: Some(0xC0000005),
            message: r"cannot open C:\Users\alice\saves\x.dat".to_string(),
            location: Some("C:/Users/bob/src/main.rs:1:1".to_string()),
            backtrace: vec![r"at C:\Users\carol\.cargo\lib.rs".to_string()],
            timestamp_secs: 1,
        };
        let json = report.to_json_line();
        for name in ["alice", "bob", "carol"] {
            assert!(!json.contains(name), "{name} leaked: {json}");
        }
        assert!(json.contains("<USER>"));
        assert!(json.contains("\"code\":\"0xC0000005\""));
    }

    #[test]
    fn log_line_and_flush_write_complete_lines_to_log_file() {
        let _serial = IPC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp =
            std::env::temp_dir().join(format!("strata-crash-flush-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let prev = {
            let mut p = log_path().lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *p, tmp.clone())
        };
        let marker = "crash-flush-test-line-complete";
        log_line(marker);
        flush_log(std::time::Duration::from_secs(3));
        *log_path().lock().unwrap_or_else(|e| e.into_inner()) = prev;
        let written = std::fs::read_to_string(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(written.contains(&format!("{marker}\n")), "{written:?}");
    }
}

/// Logs a neutralised title `__debugbreak`'s stack and argument registers
/// (an assert's message is usually one of them): the first four per site.
#[cfg(windows)]
pub fn log_break(ctx: &Context) {
    static SEEN: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let rip = ctx.rip();
        if let Some(e) = seen.iter_mut().find(|e| e.0 == rip) {
            if e.1 >= 4 {
                return;
            }
            e.1 += 1;
        } else if seen.len() < 32 {
            seen.push((rip, 1));
        } else {
            return;
        }
    }
    // x64 CONTEXT: rcx 0x80, rdx 0x88, r8 0xb8, r9 0xc0.
    let mut regs = Vec::new();
    for (name, off) in [("rcx", 0x80), ("rdx", 0x88), ("r8", 0xb8), ("r9", 0xc0)] {
        let v = ctx.reg(off);
        let text = read_process_bytes(v as usize, 96).map(|b| {
            let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            let t = &b[..end];
            if end >= 4 && t.iter().all(|&c| (0x20..0x7f).contains(&c)) {
                format!(" \"{}\"", String::from_utf8_lossy(t))
            } else {
                String::new()
            }
        });
        regs.push(format!("{name}={v:#x}{}", text.unwrap_or_default()));
    }
    log_line(&format!(
        "title break at {}: {}",
        describe_address(ctx.rip() as usize),
        regs.join(" ")
    ));
    for (i, pc) in walk_stack(ctx).into_iter().enumerate().take(16) {
        log_line(&format!("  #{i:<2} {}", describe_address(pc)));
    }
}
