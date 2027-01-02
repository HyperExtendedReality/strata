//! Console x86-64 instruction decoder & illegal-instruction exception handler.
//!
//! Xbox Series X|S runs an AMD Zen 2 CPU; titles may emit AMD-specific
//! instructions (`clzero`, `rdpru`, `monitorx`, `mwaitx`) or ISA extensions
//! absent on older Intel/AMD CPUs (`clwb`, `rdpid`). Decoding and emulating
//! them on illegal-instruction faults prevents `0xC000001D` / `SIGILL` crashes.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use strata_gpu::write_watch::PageGuardTracker;

#[cfg(windows)]
const STATUS_GUARD_PAGE_VIOLATION: u32 = 0x8000_0001;
const STATUS_ACCESS_VIOLATION: u32 = 0xC000_0005;
#[cfg(windows)]
const STATUS_SINGLE_STEP: u32 = 0x8000_0004;

fn guard_trackers() -> &'static Mutex<Vec<Arc<PageGuardTracker>>> {
    static TRACKERS: OnceLock<Mutex<Vec<Arc<PageGuardTracker>>>> = OnceLock::new();
    TRACKERS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Registers a [`PageGuardTracker`] so `STATUS_GUARD_PAGE_VIOLATION` faults
/// caught by Strata's VEH record dirty pages automatically.
pub fn register_page_guard_tracker(tracker: Arc<PageGuardTracker>) {
    guard_trackers().lock().unwrap().push(tracker);
}

#[cfg(windows)]
unsafe extern "system" {
    fn AddVectoredExceptionHandler(
        first: u32,
        handler: unsafe extern "win64" fn(*mut ExceptionPointers) -> i32,
    ) -> *mut c_void;
    fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
    fn GetCurrentProcessorNumber() -> u32;
    fn GetCurrentThreadId() -> u32;
    fn GetCurrentProcess() -> *mut c_void;
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualProtect(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32;
    fn FlushInstructionCache(
        h_process: *mut c_void,
        lp_base_address: *const c_void,
        dw_size: usize,
    ) -> i32;
}

#[cfg(windows)]
const MEM_COMMIT: u32 = 0x0000_1000;
#[cfg(windows)]
const MEM_RESERVE: u32 = 0x0000_2000;
#[cfg(windows)]
const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[cfg(windows)]
const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
#[cfg(windows)]
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
#[cfg(windows)]
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

#[cfg(windows)]
#[repr(C)]
struct ExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut ExceptionRecord,
    exception_address: *mut c_void,
    number_parameters: u32,
    _pad: u32,
    exception_information: [usize; 2],
}

/// Minimal x86-64 `CONTEXT` prefix up to `Rip` (offset 0xF8 on Windows x64).
#[cfg(windows)]
#[repr(C)]
struct ContextX64 {
    _pad0: [u8; 0x44],
    eflags: u32,
    _pad1: [u8; 0x30],
    rax: u64,
    rcx: u64,
    rdx: u64,
    rbx: u64,
    rsp: u64,
    rbp: u64,
    rsi: u64,
    rdi: u64,
    r8: u64,
    r9: u64,
    r10: u64,
    r11: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    rip: u64,
}

#[cfg(windows)]
#[repr(C)]
struct ExceptionPointers {
    exception_record: *mut ExceptionRecord,
    context_record: *mut ContextX64,
}

static EMULATED_INSN_COUNT: AtomicU64 = AtomicU64::new(0);
static CLZERO_SINGLE_COUNT: AtomicU64 = AtomicU64::new(0);
static CLZERO_BULK_LOOPS: AtomicU64 = AtomicU64::new(0);
static CLZERO_BULK_BYTES: AtomicU64 = AtomicU64::new(0);
static RDPRU_COUNT: AtomicU64 = AtomicU64::new(0);

/// Snapshot of CPU instruction emulation counters (`STRATA_CPU_INSN_STATS=1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuInsnStats {
    pub total_emulated: u64,
    pub clzero_single: u64,
    pub clzero_bulk_loops: u64,
    pub clzero_bulk_bytes: u64,
    pub rdpru_count: u64,
}

/// Returns a snapshot of emulated CPU instruction statistics.
pub fn cpu_insn_stats() -> CpuInsnStats {
    CpuInsnStats {
        total_emulated: EMULATED_INSN_COUNT.load(Ordering::Relaxed),
        clzero_single: CLZERO_SINGLE_COUNT.load(Ordering::Relaxed),
        clzero_bulk_loops: CLZERO_BULK_LOOPS.load(Ordering::Relaxed),
        clzero_bulk_bytes: CLZERO_BULK_BYTES.load(Ordering::Relaxed),
        rdpru_count: RDPRU_COUNT.load(Ordering::Relaxed),
    }
}

/// `STRATA_CLZERO_BULK` (default `true`): enables counted-loop `CLZERO` bulk
/// clearing to eliminate per-cache-line VEH exceptions on non-CLZERO hosts.
pub fn clzero_bulk_enabled() -> bool {
    crate::envx::var("STRATA_CLZERO_BULK")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// `STRATA_CLZERO_ASK=1`: logs each fused counted `CLZERO` bulk-clear site.
pub fn clzero_ask_enabled() -> bool {
    crate::envx::var("STRATA_CLZERO_ASK").is_ok_and(|v| v == "1")
}

/// `STRATA_PATCH_WAITS` (default `true`): patches `monitorx`/`mwaitx` in-place
/// on first fault (`STRATA_PATCH_WAITS=0` disables patching and emulates each fault).
pub fn patch_waits_enabled() -> bool {
    crate::envx::var("STRATA_PATCH_WAITS")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// `STRATA_PATCH_WRITE_BACKS` (default `true`): rewrites a faulting `clwb` or
/// `clflushopt` into a NOP of the same length ([`write_back_nop`]).
pub fn patch_write_backs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_PATCH_WRITE_BACKS")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// `66 [REX] 0f ae /6|/7 m8` (`clwb`/`clflushopt`) as `66 [REX] 0f 1f /0 m8`:
/// the same prefixes, ModRM addressing, SIB and displacement, so the same
/// length, and a hinting NOP that touches no memory.
pub fn write_back_nop(code: &[u8]) -> Option<Vec<u8>> {
    let at = if code.get(1)? & 0xf0 == 0x40 { 2 } else { 1 };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    if modrm >> 6 == 3 || !matches!((modrm >> 3) & 7, 6 | 7) {
        return None;
    }
    let mut nop = code.to_vec();
    nop[at + 1] = 0x1f;
    nop[at + 2] = modrm & !0x38;
    Some(nop)
}

/// `STRATA_PATCH_CLZERO` (default `true`): patches 12-byte `clzero; add rax, 0x40; cmp rax, reg; jb`
/// loops in-place with a `jmp rel32` to a plain-store trampoline (`STRATA_PATCH_CLZERO=0` disables).
pub fn patch_clzero_enabled() -> bool {
    crate::envx::var("STRATA_PATCH_CLZERO")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// `STRATA_CPU_INSN_STATS=1`: enables periodic CPU instruction emulation stats logging.
pub fn cpu_insn_stats_enabled() -> bool {
    crate::envx::var("STRATA_CPU_INSN_STATS").is_ok_and(|v| v == "1")
}

/// Read a monotonic high-resolution counter at TSC rate for `rdpru` emulation.
pub fn emulate_rdpru_counter() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `rdtsc` is always available on x86_64 and returns the
        // monotonic TSC counter matching AMD `RDPRU` MPERF/APERF rate.
        unsafe { std::arch::x86_64::_rdtsc() }
    }
    #[cfg(all(not(target_arch = "x86_64"), windows))]
    {
        let mut qpc: i64 = 0;
        unsafe {
            QueryPerformanceCounter(&mut qpc);
        }
        qpc as u64
    }
    #[cfg(all(not(target_arch = "x86_64"), not(windows)))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    }
}

/// Read the current logical processor ID for `rdpid` emulation.
pub fn emulate_rdpid_value() -> u64 {
    #[cfg(windows)]
    unsafe {
        GetCurrentProcessorNumber() as u64
    }
    #[cfg(target_os = "linux")]
    unsafe {
        unsafe extern "C" {
            fn sched_getcpu() -> i32;
        }
        let cpu = sched_getcpu();
        if cpu < 0 { 0 } else { cpu as u64 }
    }
    #[cfg(all(not(windows), not(target_os = "linux")))]
    {
        0
    }
}

/// RAII guard for Strata's live illegal-instruction exception handler.
pub struct VehGuard {
    handle: *mut c_void,
}

impl VehGuard {
    #[cfg(windows)]
    pub fn install() -> Option<Self> {
        let handle = unsafe { AddVectoredExceptionHandler(1, console_veh_handler) };
        if handle.is_null() {
            None
        } else {
            strata_gpu::guard_blocks::handler_installed(true);
            crate::tex_watch::handler_installed(true);
            Some(Self { handle })
        }
    }

    #[cfg(not(windows))]
    pub fn install() -> Option<Self> {
        if crate::linux_fault::install() {
            strata_gpu::guard_blocks::handler_installed(true);
            crate::tex_watch::handler_installed(true);
            Some(Self {
                handle: 1usize as *mut c_void,
            })
        } else {
            None
        }
    }

    pub fn emulated_count() -> u64 {
        EMULATED_INSN_COUNT.load(Ordering::Relaxed)
    }

    pub fn patched_count() -> u64 {
        PATCHED_INSN_COUNT.load(Ordering::Relaxed)
    }
}

/// Whether opt-in local VEH fault tracing (`STRATA_TRACE_FAULTS=1`) is enabled.
pub fn trace_faults_enabled() -> bool {
    crate::envx::var("STRATA_TRACE_FAULTS").is_ok_and(|v| v == "1")
}

static PATCHED_INSN_COUNT: AtomicU64 = AtomicU64::new(0);

impl Drop for VehGuard {
    fn drop(&mut self) {
        crate::input::stop_all_rumble();
        #[cfg(windows)]
        if !self.handle.is_null() {
            strata_gpu::guard_blocks::handler_installed(false);
            crate::tex_watch::handler_installed(false);
            unsafe { RemoveVectoredExceptionHandler(self.handle) };
        }
        #[cfg(not(windows))]
        if !self.handle.is_null() {
            strata_gpu::guard_blocks::handler_installed(false);
            crate::tex_watch::handler_installed(false);
            crate::linux_fault::uninstall();
        }
    }
}

#[cfg(windows)]
unsafe extern "win64" fn console_veh_handler(info: *mut ExceptionPointers) -> i32 {
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = unsafe { &*(*info).exception_record };
    // A dead-object guard's own load faulted (a canonical pointer to nothing):
    // the guard's skip path instead.
    if rec.exception_code == STATUS_ACCESS_VIOLATION && !unsafe { (*info).context_record }.is_null()
    {
        let ctx = unsafe { &mut *(*info).context_record };
        if let Some(resume) = crate::dead_objects::probe_resume(ctx.rip, ctx.rbx, ctx.rcx) {
            ctx.rip = resume;
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    // A write to an armed block of a guarded mirror: reopened, run again.
    if rec.exception_code == STATUS_ACCESS_VIOLATION
        && rec.number_parameters >= 2
        && rec.exception_information[0] == 1
        && strata_gpu::guard_blocks::on_write_fault(rec.exception_information[1])
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // A write to a block a texture was checked from: noted, run again.
    if rec.exception_code == STATUS_ACCESS_VIOLATION
        && rec.number_parameters >= 2
        && rec.exception_information[0] == 1
        && crate::tex_watch::on_write_fault(rec.exception_information[1] as u64)
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // A physical-page slot changing under another thread: run it again.
    if rec.exception_code == STATUS_ACCESS_VIOLATION
        && rec.number_parameters >= 2
        && rec.exception_information[0] <= 1
        && crate::phys_section::settle_fault(rec.exception_information[1] as u64)
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // A page of a slot left read-only by nobody: opened, run again.
    if rec.exception_code == STATUS_ACCESS_VIOLATION
        && rec.number_parameters >= 2
        && rec.exception_information[0] == 1
        && crate::phys_section::stray_read_only(rec.exception_information[1] as u64)
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // A reserved page of a physical-page section, reached before it was
    // committed: commit it and run the access again.
    if rec.exception_code == STATUS_ACCESS_VIOLATION
        && rec.number_parameters >= 2
        && rec.exception_information[0] <= 1
        && crate::phys_section::commit_fault(rec.exception_information[1] as u64)
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if rec.exception_code == STATUS_ACCESS_VIOLATION
        && rec.number_parameters >= 2
        && rec.exception_information[0] <= 1
        && crate::thunks::on_demand_commit_fault(rec.exception_information[1] as u64)
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if rec.exception_code == STATUS_ACCESS_VIOLATION
        && rec.number_parameters >= 2
        && rec.exception_information[0] <= 1
        && crate::pager::commit_fault(rec.exception_information[1])
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // A fault one of the changes to the title's code answers.
    #[cfg(target_arch = "x86_64")]
    if matches!(rec.exception_code, STATUS_ACCESS_VIOLATION | 0x8000_0003)
        && !unsafe { (*info).context_record }.is_null()
        // SAFETY: the system's record and context of this exception.
        && unsafe {
            let (record, context) = (std::ptr::from_ref(rec).cast(), (*info).context_record.cast());
            strata_jobs::recover(record, context) || strata_engine::recover(record, context)
        }
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if rec.exception_code == STATUS_ACCESS_VIOLATION
        && rec.number_parameters >= 2
        && rec.exception_information[0] == 1
        && rec.exception_information[1] == 0
        && crate::loader::should_neutralize_title_hang_watchdog()
    {
        let ctx = unsafe { &mut *(*info).context_record };
        if ctx.rip != 0 {
            let mut bytes = [0u8; 12];
            // SAFETY: `ctx.rip` is the faulting instruction pointer that executed the write.
            unsafe {
                std::ptr::copy_nonoverlapping(ctx.rip as *const u8, bytes.as_mut_ptr(), 12);
            }
            if let Some(skip) = title_watchdog_trap_len(&bytes) {
                static LOGGED_WATCHDOG: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !LOGGED_WATCHDOG.swap(true, Ordering::Relaxed) {
                    crate::crash::log_line(&format!(
                        "neutralized title hang watchdog trap at 0x{:016x} (set STRATA_KEEP_TITLE_WATCHDOG=1 to disable)",
                        ctx.rip
                    ));
                }
                ctx.rip += skip as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
    }
    const STATUS_BREAKPOINT: u32 = 0x8000_0003;
    if rec.exception_code == STATUS_BREAKPOINT
        && crate::loader::should_neutralize_title_hang_watchdog()
    {
        let ctx = unsafe { &mut *(*info).context_record };
        if ctx.rip != 0 {
            let mut b = [0u8; 2];
            // SAFETY: `ctx.rip` is the faulting `int3` instruction.
            unsafe {
                std::ptr::copy_nonoverlapping(ctx.rip as *const u8, b.as_mut_ptr(), 2);
            }
            // Only step past a single `__debugbreak()` (`0xcc`) followed by real code
            // (not `0xcc 0xcc` inter-function padding).
            if b[0] == 0xcc && b[1] != 0xcc {
                static LOGGED_BP: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                if LOGGED_BP.fetch_add(1, Ordering::Relaxed) < 16 {
                    crate::crash::log_line(&format!(
                        "neutralized title __debugbreak() at 0x{:016x} (next byte 0x{:02x})",
                        ctx.rip, b[1]
                    ));
                }
                // SAFETY: the exception's CONTEXT record.
                crate::crash::log_break(&*unsafe {
                    crate::crash::Context::from_raw((*info).context_record.cast::<u8>())
                });
                ctx.rip += 1;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
    }
    if trace_faults_enabled() {
        crate::crash::log_line(&format!(
            "veh: code=0x{:08x} addr=0x{:016x}",
            rec.exception_code, rec.exception_address as usize
        ));
    }
    if rec.exception_code == STATUS_GUARD_PAGE_VIOLATION && rec.number_parameters >= 2 {
        let fault_va = rec.exception_information[1];
        if let Ok(list) = guard_trackers().try_lock() {
            for t in list.iter() {
                if t.record_fault(fault_va) {
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            }
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if rec.exception_code == STATUS_SINGLE_STEP {
        let ctx = unsafe { &mut *(*info).context_record };
        let base = std::ptr::from_mut(ctx).cast::<u8>();
        let dr6 = unsafe { base.add(0x68).cast::<u64>().read_unaligned() };
        let tid = unsafe { GetCurrentThreadId() };
        if crate::watchpoint::log_trap_if_watched(dr6, ctx.rip, tid) {
            // Clear DR6 status bits and resume.
            unsafe { base.add(0x68).cast::<u64>().write_unaligned(0) };
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if rec.exception_code != EXCEPTION_ILLEGAL_INSTRUCTION {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let ctx = unsafe { &mut *(*info).context_record };
    // Snapshot the faulting instruction bytes under the patch lock so a second
    // thread that faulted before the first thread finished patching can resume
    // cleanly at the installed replacement or trampoline without re-decoding
    // half-written or already-patched bytes.
    let mut snapshot = [0u8; 16];
    {
        let installed = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            std::ptr::copy_nonoverlapping(ctx.rip as *const u8, snapshot.as_mut_ptr(), 16);
        }
        if let Some(resume) = lookup_replacement_locked(&installed, ctx.rip as usize, &snapshot) {
            ctx.rip = resume as u64;
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    let code = &snapshot[..15];
    if let Some(i) = crate::bmi_emu::lookup_patched_cnt_at(ctx.rip, code)
        .or_else(|| crate::bmi_emu::decode(code))
    {
        unsafe { run_bmi(ctx, &i) };
        ctx.rip += i.len as u64;
        EMULATED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if let Some(i) = crate::avx2_emu::decode(code) {
        unsafe { run_avx2(ctx, &i) };
        ctx.rip += i.len as u64;
        EMULATED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if let Some(i) = crate::sse4a::decode(code) {
        let fault_rip = ctx.rip as *mut u8;
        unsafe { run_sse4a(ctx, &i) };
        static PATCH_SSE4A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let patch_sse4a = *PATCH_SSE4A
            .get_or_init(|| !crate::envx::var("STRATA_PATCH_SSE4A").is_ok_and(|v| v.trim() == "0"));
        if patch_sse4a && unsafe { crate::sse4a::try_patch_site(fault_rip, &i) } {
            PATCHED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        ctx.rip += i.len as u64;
        EMULATED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    let Some(insn) = decode_console_insn(code) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };

    match insn {
        ConsoleInsn::MonitorWaitX { len } => {
            if len == 3
                && patch_waits_enabled()
                && let Some(patch_bytes) = monitorx_mwaitx_patch_bytes(code)
                && unsafe {
                    patch_code_atomic(ctx.rip as usize, &code[..3], patch_bytes, ctx.rip as usize)
                }
            {
                PATCHED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
            }
            std::hint::spin_loop();
            ctx.rip += len as u64;
        }
        ConsoleInsn::Clwb { len } | ConsoleInsn::Clflushopt { len } => {
            // A write-back hint has nothing to do on the PC's coherent memory. CPUs before Zen 2
            // and Ice Lake lack `clwb`, and the title runs it a cache line at a time over whole
            // buffers (every Bink frame plane, at `+0x532f1b0`): an exception per 64 bytes kept the
            // pre-legal video at a few frames a second. The site itself becomes `0f 1f /0`, a NOP
            // of the same length with the same operand, so it faults once, ever.
            if patch_write_backs_enabled()
                && let Some(nop) = write_back_nop(&code[..len])
                && unsafe {
                    patch_code_atomic(ctx.rip as usize, &code[..len], &nop, ctx.rip as usize)
                }
            {
                PATCHED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
            }
            ctx.rip += len as u64;
        }
        ConsoleInsn::Wbnoinvd { len }
        | ConsoleInsn::Prefetchw { len }
        | ConsoleInsn::Mcommit { len } => {
            ctx.rip += len as u64;
        }
        ConsoleInsn::Rdtscp { len } => {
            let counter = emulate_rdpru_counter();
            ctx.rax = counter & 0xffff_ffff;
            ctx.rdx = counter >> 32;
            ctx.rcx = emulate_rdpid_value() & 0xffff_ffff;
            ctx.rip += len as u64;
        }
        ConsoleInsn::Clzero { len } => {
            if patch_clzero_enabled()
                && match_clzero_cmp_loop(code).is_some()
                && let Some(stub) = unsafe { try_patch_clzero_loop(ctx.rip as usize, &code[..12]) }
            {
                PATCHED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
                EMULATED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
                ctx.rip = stub as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if clzero_bulk_enabled()
                && let Some(fused) = match_clzero_loop(code)
                && ctx.rcx > 1
                && ctx.rcx <= 65_536
                && (ctx.rax & 63) == 0
                && ctx.rax != 0
            {
                let total_bytes = (ctx.rcx as usize).saturating_mul(fused.stride as usize);
                unsafe { std::ptr::write_bytes(ctx.rax as *mut u8, 0, total_bytes) };
                if clzero_ask_enabled() {
                    eprintln!(
                        "[strata-hle][veh] clzero bulk rip={:#x} addr={:#x} lines={} bytes={}",
                        ctx.rip, ctx.rax, ctx.rcx, total_bytes
                    );
                }
                CLZERO_BULK_LOOPS.fetch_add(1, Ordering::Relaxed);
                CLZERO_BULK_BYTES.fetch_add(total_bytes as u64, Ordering::Relaxed);
                ctx.rax = ctx.rax.wrapping_add(total_bytes as u64);
                ctx.rcx = 0;
                ctx.rip += fused.loop_len as u64;
            } else {
                let line = (ctx.rax & !63) as *mut u8;
                if !line.is_null() {
                    unsafe { std::ptr::write_bytes(line, 0, 64) };
                }
                CLZERO_SINGLE_COUNT.fetch_add(1, Ordering::Relaxed);
                ctx.rip += len as u64;
            }
        }
        ConsoleInsn::Rdpru { len } => {
            let counter = emulate_rdpru_counter();
            RDPRU_COUNT.fetch_add(1, Ordering::Relaxed);
            ctx.rax = counter & 0xffff_ffff;
            ctx.rdx = counter >> 32;
            ctx.rip += len as u64;
        }
        ConsoleInsn::Rdpid { len, reg } => {
            let pid = emulate_rdpid_value();
            let regs = [
                &mut ctx.rax,
                &mut ctx.rcx,
                &mut ctx.rdx,
                &mut ctx.rbx,
                &mut ctx.rsp,
                &mut ctx.rbp,
                &mut ctx.rsi,
                &mut ctx.rdi,
                &mut ctx.r8,
                &mut ctx.r9,
                &mut ctx.r10,
                &mut ctx.r11,
                &mut ctx.r12,
                &mut ctx.r13,
                &mut ctx.r14,
                &mut ctx.r15,
            ];
            if let Some(slot) = regs.into_iter().nth(reg as usize) {
                *slot = pid;
            }
            ctx.rip += len as u64;
        }
    }
    EMULATED_INSN_COUNT.fetch_add(1, Ordering::Relaxed);
    EXCEPTION_CONTINUE_EXECUTION
}

/// `CONTEXT.Xmm0`: the XMM save area (`FltSave.XmmRegisters`) on Windows x64.
#[cfg(windows)]
const CONTEXT_XMM0: usize = 0x1A0;

/// Runs an SSE4a instruction on the faulting thread's saved registers.
#[cfg(windows)]
unsafe fn run_sse4a(ctx: &mut ContextX64, i: &crate::sse4a::Insn) {
    let base = std::ptr::from_mut(ctx).cast::<u8>();
    let xmm_at = |n: usize| unsafe { base.add(CONTEXT_XMM0 + 16 * n).cast::<[u64; 2]>() };
    let mut xmm = [[0u64; 2]; 16];
    for (n, x) in xmm.iter_mut().enumerate() {
        *x = unsafe { xmm_at(n).read_unaligned() };
    }
    let gpr = [
        ctx.rax, ctx.rcx, ctx.rdx, ctx.rbx, ctx.rsp, ctx.rbp, ctx.rsi, ctx.rdi, ctx.r8, ctx.r9,
        ctx.r10, ctx.r11, ctx.r12, ctx.r13, ctx.r14, ctx.r15,
    ];
    let next_rip = ctx.rip + i.len as u64;
    crate::sse4a::execute(
        i,
        &mut xmm,
        |m| {
            let mut a = if m.rip_relative { next_rip } else { 0 };
            if let Some(b) = m.base {
                a = a.wrapping_add(gpr[b as usize]);
            }
            if let Some((x, s)) = m.index {
                a = a.wrapping_add(gpr[x as usize].wrapping_mul(u64::from(s)));
            }
            a.wrapping_add(m.disp as u64)
        },
        // SAFETY: the title's own store to its own memory.
        |a, bytes| unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), a as *mut u8, bytes.len())
        },
    );
    for (n, x) in xmm.iter().enumerate() {
        unsafe { xmm_at(n).write_unaligned(*x) };
    }
}

/// Runs a BMI1 / BMI2 / MOVBE / LZCNT / TZCNT instruction on the faulting thread's GPRs.
#[cfg(windows)]
unsafe fn run_bmi(ctx: &mut ContextX64, i: &crate::bmi_emu::BmiInsn) {
    let mut gpr = [
        ctx.rax, ctx.rcx, ctx.rdx, ctx.rbx, ctx.rsp, ctx.rbp, ctx.rsi, ctx.rdi, ctx.r8, ctx.r9,
        ctx.r10, ctx.r11, ctx.r12, ctx.r13, ctx.r14, ctx.r15,
    ];
    let next_rip = ctx.rip + i.len as u64;
    let gpr_snap = gpr;
    let (flag_mask, flags) = crate::bmi_emu::execute(
        i,
        &mut gpr,
        |m| {
            let mut a = if m.rip_relative { next_rip } else { 0 };
            if let Some(b) = m.base {
                a = a.wrapping_add(gpr_snap[b as usize]);
            }
            if let Some((x, s)) = m.index {
                a = a.wrapping_add(gpr_snap[x as usize].wrapping_mul(u64::from(s)));
            }
            a.wrapping_add(m.disp as u64)
        },
        |a, dst| unsafe {
            std::ptr::copy_nonoverlapping(a as *const u8, dst.as_mut_ptr(), dst.len())
        },
        |a, bytes| unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), a as *mut u8, bytes.len())
        },
    );
    ctx.eflags = (ctx.eflags & !flag_mask) | flags;
    ctx.rax = gpr[0];
    ctx.rcx = gpr[1];
    ctx.rdx = gpr[2];
    ctx.rbx = gpr[3];
    ctx.rsp = gpr[4];
    ctx.rbp = gpr[5];
    ctx.rsi = gpr[6];
    ctx.rdi = gpr[7];
    ctx.r8 = gpr[8];
    ctx.r9 = gpr[9];
    ctx.r10 = gpr[10];
    ctx.r11 = gpr[11];
    ctx.r12 = gpr[12];
    ctx.r13 = gpr[13];
    ctx.r14 = gpr[14];
    ctx.r15 = gpr[15];
}

/// Runs a VEX-encoded F16C / FMA3 / AVX2 instruction on the faulting thread's XMM/YMM registers.
#[cfg(windows)]
unsafe fn run_avx2(ctx: &mut ContextX64, i: &crate::avx2_emu::Avx2Insn) {
    let base = std::ptr::from_mut(ctx).cast::<u8>();
    let xmm_at = |n: usize| unsafe { base.add(CONTEXT_XMM0 + 16 * n).cast::<[u64; 2]>() };
    let mut ymm = [[0u64; 4]; 16];
    for (n, y) in ymm.iter_mut().enumerate() {
        let lo = unsafe { xmm_at(n).read_unaligned() };
        y[0] = lo[0];
        y[1] = lo[1];
    }
    let gpr = [
        ctx.rax, ctx.rcx, ctx.rdx, ctx.rbx, ctx.rsp, ctx.rbp, ctx.rsi, ctx.rdi, ctx.r8, ctx.r9,
        ctx.r10, ctx.r11, ctx.r12, ctx.r13, ctx.r14, ctx.r15,
    ];
    let next_rip = ctx.rip + i.len as u64;
    crate::avx2_emu::execute(
        i,
        &mut ymm,
        |m| {
            let mut a = if m.rip_relative { next_rip } else { 0 };
            if let Some(b) = m.base {
                a = a.wrapping_add(gpr[b as usize]);
            }
            if let Some((x, s)) = m.index {
                a = a.wrapping_add(gpr[x as usize].wrapping_mul(u64::from(s)));
            }
            a.wrapping_add(m.disp as u64)
        },
        |a, dst| unsafe {
            std::ptr::copy_nonoverlapping(a as *const u8, dst.as_mut_ptr(), dst.len())
        },
        |a, bytes| unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), a as *mut u8, bytes.len())
        },
    );
    for (n, y) in ymm.iter().enumerate() {
        unsafe { xmm_at(n).write_unaligned([y[0], y[1]]) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleInsn {
    /// `clwb m8` — cache-line write-back (no-op on coherent PC memory; present on Zen 2 & modern Intel).
    Clwb { len: usize },
    /// `clzero [rax]` — AMD-only: zeroes the 64-byte cache line at RAX.
    Clzero { len: usize },
    /// `rdpru` — AMD-only: reads user-mode performance counter into EDX:EAX (emulated via QPC/monotonic clock).
    Rdpru { len: usize },
    /// `monitorx` / `mwaitx` — AMD-only monitor/wait (no-op).
    MonitorWaitX { len: usize },
    /// `rdpid r64` — reads logical processor ID (present on Zen 2 & modern Intel; emulated via OS CPU query).
    Rdpid { len: usize, reg: u8 },
    /// `wbnoinvd` (`F3 0F 09`) — write-back without invalidate (no-op in user mode).
    Wbnoinvd { len: usize },
    /// `prefetchw m8` (`0F 0D /1`) — prefetch cache line for write (no-op).
    Prefetchw { len: usize },
    /// `clflushopt m8` (`66 0F AE /7`) — optimized cache line flush (no-op).
    Clflushopt { len: usize },
    /// `mcommit` (`F3 0F 01 FA`) — AMD memory commit barrier (no-op on coherent host).
    Mcommit { len: usize },
    /// `rdtscp` (`0F 01 F9`) — serialized TSC + processor ID into EDX:EAX and ECX.
    Rdtscp { len: usize },
}

/// Decode an AMD/console x86-64 instruction from the faulting RIP bytes.
pub fn decode_console_insn(bytes: &[u8]) -> Option<ConsoleInsn> {
    if bytes.len() < 3 {
        return None;
    }

    // `clzero`: 0F 01 FC
    if bytes[0] == 0x0F && bytes[1] == 0x01 && bytes[2] == 0xFC {
        return Some(ConsoleInsn::Clzero { len: 3 });
    }
    // `rdpru`: 0F 01 FD
    if bytes[0] == 0x0F && bytes[1] == 0x01 && bytes[2] == 0xFD {
        return Some(ConsoleInsn::Rdpru { len: 3 });
    }
    // `monitorx` (0F 01 FA) / `mwaitx` (0F 01 FB)
    if bytes[0] == 0x0F && bytes[1] == 0x01 && (bytes[2] == 0xFA || bytes[2] == 0xFB) {
        return Some(ConsoleInsn::MonitorWaitX { len: 3 });
    }
    // `rdpid r64`: F3 [41] 0F C7 F8..FF
    if bytes[0] == 0xF3 {
        let (off, rex_b) = if bytes.len() >= 5 && (bytes[1] & 0xF0) == 0x40 {
            (2, (bytes[1] & 1) << 3)
        } else {
            (1, 0)
        };
        if bytes.len() >= off + 3 && bytes[off] == 0x0F && bytes[off + 1] == 0xC7 {
            let modrm = bytes[off + 2];
            if (modrm & 0xF8) == 0xF8 {
                return Some(ConsoleInsn::Rdpid {
                    len: off + 3,
                    reg: rex_b | (modrm & 7),
                });
            }
        }
    }
    // `rdtscp`: 0F 01 F9
    if bytes[0] == 0x0F && bytes[1] == 0x01 && bytes[2] == 0xF9 {
        return Some(ConsoleInsn::Rdtscp { len: 3 });
    }
    // `wbnoinvd`: F3 0F 09
    if bytes[0] == 0xF3 && bytes[1] == 0x0F && bytes[2] == 0x09 {
        return Some(ConsoleInsn::Wbnoinvd { len: 3 });
    }
    // `mcommit`: F3 0F 01 FA
    if bytes.len() >= 4
        && bytes[0] == 0xF3
        && bytes[1] == 0x0F
        && bytes[2] == 0x01
        && bytes[3] == 0xFA
    {
        return Some(ConsoleInsn::Mcommit { len: 4 });
    }
    // `prefetchw m8`: [REX] 0F 0D /1
    {
        let off = if (bytes[0] & 0xF0) == 0x40 { 1 } else { 0 };
        if bytes.len() >= off + 3 && bytes[off] == 0x0F && bytes[off + 1] == 0x0D {
            let modrm = bytes[off + 2];
            if ((modrm >> 3) & 7) == 1 && (modrm >> 6) != 3 {
                let len = off + 3 + modrm_disp_sib_len(&bytes[off + 2..]);
                return Some(ConsoleInsn::Prefetchw { len });
            }
        }
    }
    // `clwb m8` (/6) and `clflushopt m8` (/7): 66 [REX] 0F AE /6|/7
    if bytes[0] == 0x66 {
        let off = if bytes.len() >= 5 && (bytes[1] & 0xF0) == 0x40 {
            2
        } else {
            1
        };
        if bytes.len() >= off + 3 && bytes[off] == 0x0F && bytes[off + 1] == 0xAE {
            let modrm = bytes[off + 2];
            let reg_op = (modrm >> 3) & 7;
            if (reg_op == 6 || reg_op == 7) && (modrm >> 6) != 3 {
                let len = off + 3 + modrm_disp_sib_len(&bytes[off + 2..]);
                return Some(if reg_op == 6 {
                    ConsoleInsn::Clwb { len }
                } else {
                    ConsoleInsn::Clflushopt { len }
                });
            }
        }
    }

    None
}

fn modrm_disp_sib_len(slice: &[u8]) -> usize {
    let modrm = slice[0];
    let md = modrm >> 6;
    let rm = modrm & 7;
    let mut extra = 0usize;
    let mut has_sib = false;
    if rm == 4 {
        has_sib = true;
        extra += 1;
    }
    match md {
        0 => {
            if rm == 5 || (has_sib && slice.len() > 1 && (slice[1] & 7) == 5) {
                extra += 4;
            }
        }
        1 => extra += 1,
        2 => extra += 4,
        _ => {}
    }
    extra
}

/// `STRATA_TRACE_CLZERO=1` enables counted `CLZERO` loop fusion diagnostics (Item 49).
pub fn clzero_loop_fusion_enabled() -> bool {
    crate::envx::var("STRATA_TRACE_CLZERO").is_ok_and(|v| v == "1")
}

/// First-fault `MONITORX` (3-byte `0F 01 FA`) -> 3x `NOP` (`90 90 90`) patch bytes (Item 49).
pub const MONITORX_NOP_PATCH: [u8; 3] = [0x90, 0x90, 0x90];
/// First-fault `MWAITX` (3-byte `0F 01 FB`) -> `PAUSE; NOP` (`F3 90 90`) patch bytes (Item 49).
pub const MWAITX_PAUSE_PATCH: [u8; 3] = [0xF3, 0x90, 0x90];

/// Returns the in-place 3-byte patch for `MONITORX` (`0F 01 FA`) or `MWAITX` (`0F 01 FB`).
pub fn monitorx_mwaitx_patch_bytes(code: &[u8]) -> Option<&'static [u8; 3]> {
    if code.len() < 3 || code[0] != 0x0F || code[1] != 0x01 {
        return None;
    }
    match code[2] {
        0xFA => Some(&MONITORX_NOP_PATCH),
        0xFB => Some(&MWAITX_PAUSE_PATCH),
        _ => None,
    }
}

/// Recognized counted `CLZERO` loop shape (Item 49) that can be fused into a
/// single-trap bulk `write_bytes` zeroing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClzeroLoop {
    /// Total byte length of the loop (`clzero; add rax, 64; sub/dec rcx; jnz back`).
    pub loop_len: usize,
    /// Stride added to `RAX` per iteration (typically 64).
    pub stride: u64,
}

/// Recognizes canonical counted `CLZERO` loops starting at `code[0]`:
/// - `0F 01 FC` (`clzero`)
/// - `48 83 C0 40` (`add rax, 0x40`)
/// - `48 FF C9` (`dec rcx`) OR `48 83 E9 01` (`sub rcx, 1`)
/// - `75 <rel8>` (`jnz` back to `code[0]`)
pub fn match_clzero_loop(code: &[u8]) -> Option<ClzeroLoop> {
    if code.len() < 12 || code[0..3] != [0x0F, 0x01, 0xFC] {
        return None;
    }
    if code[3..7] != [0x48, 0x83, 0xC0, 0x40] {
        return None;
    }
    let after_dec = if code.get(7..10) == Some(&[0x48, 0xFF, 0xC9]) {
        10
    } else if code.get(7..11) == Some(&[0x48, 0x83, 0xE9, 0x01]) {
        11
    } else {
        return None;
    };
    if *code.get(after_dec)? != 0x75 {
        return None;
    }
    let rel8 = *code.get(after_dec + 1)? as i8;
    let loop_len = after_dec + 2;
    if (loop_len as isize) + (rel8 as isize) == 0 {
        Some(ClzeroLoop {
            loop_len,
            stride: 64,
        })
    } else {
        None
    }
}

/// Per-thread lock-free region ring cache avoiding `VirtualQuery` overhead (Item 49).
#[derive(Debug, Default, Clone)]
pub struct ThreadRegionCache {
    entries: [(usize, usize, bool); 16], // (base, end, writable)
    cursor: usize,
}

impl ThreadRegionCache {
    pub fn lookup(&self, addr: usize) -> Option<bool> {
        self.entries
            .iter()
            .find(|&&(base, end, _)| addr >= base && addr < end)
            .map(|&(_, _, w)| w)
    }

    pub fn insert(&mut self, base: usize, len: usize, writable: bool) {
        self.entries[self.cursor] = (base, base.saturating_add(len), writable);
        self.cursor = (self.cursor + 1) % self.entries.len();
    }
}

/// Recorded in-place replacement at a patched RIP so concurrent late faults
/// on other threads can resume cleanly at `resume`.
#[derive(Debug, Clone)]
pub(crate) struct PatchReplacement {
    pub bytes: Box<[u8]>,
    pub resume: usize,
}

/// Serialises changing code protection, publishing replacements, and reading
/// faulting instruction bytes on concurrent faults.
static PATCHING: Mutex<BTreeMap<usize, PatchReplacement>> = Mutex::new(BTreeMap::new());

/// Looks up an installed replacement at `rip` whose patched bytes match `snapshot`.
pub(crate) fn lookup_replacement_locked(
    installed: &BTreeMap<usize, PatchReplacement>,
    rip: usize,
    snapshot: &[u8],
) -> Option<usize> {
    let rep = installed.get(&rip)?;
    if snapshot.starts_with(&rep.bytes) {
        Some(rep.resume)
    } else {
        None
    }
}

/// Computes an aligned 16-byte word with `patch` spliced at `at & 15`, or `None`
/// if the patch would cross a 16-byte boundary.
pub fn with_patch_u128(word: u128, at: usize, patch: &[u8]) -> Option<u128> {
    let offset = at & 15;
    if offset + patch.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[offset..offset + patch.len()].copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

/// Encodes `jmp rel32` at `at` targeting `to`, if reachable within `i32` displacement.
pub fn jump_rel32(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xE9, a, b, c, d])
}

/// Recognized pointer-register `CLZERO` loop:
/// `mov rax, ptr; add ptr, 0x40; clzero; cmp ptr, limit; jb -15`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClzeroPtrLoop {
    pub loop_len: usize,
    pub ptr_reg: u8,
    pub limit_reg: u8,
    pub stride: u64,
}

/// Recognizes a 15-byte `mov rax, ptr; add ptr, 0x40; clzero; cmp ptr, limit; jb -15`
/// loop starting at `code[0]`, where `rax` is reloaded from `ptr` each iteration.
pub fn match_clzero_ptr_loop(code: &[u8]) -> Option<ClzeroPtrLoop> {
    if code.len() < 15 {
        return None;
    }
    // 1. `mov rax, ptr`: [48|4C] 89 [C0..F8 with rm=0 (rax)]
    let mov_rex = code[0];
    if (mov_rex != 0x48 && mov_rex != 0x4C) || code[1] != 0x89 {
        return None;
    }
    let mov_modrm = code[2];
    if (mov_modrm & 0xC7) != 0xC0 {
        return None;
    }
    let ptr_reg = ((mov_modrm >> 3) & 7) | if mov_rex == 0x4C { 8 } else { 0 };
    if ptr_reg == 0 {
        return None;
    }
    // 2. `add ptr, 0x40`: [48|49] 83 [C0..C7] 40
    let add_rex = code[3];
    let want_add_rex = if ptr_reg >= 8 { 0x49 } else { 0x48 };
    if add_rex != want_add_rex
        || code[4] != 0x83
        || code[5] != (0xC0 | (ptr_reg & 7))
        || code[6] != 0x40
    {
        return None;
    }
    // 3. `clzero`: 0F 01 FC
    if code[7..10] != [0x0F, 0x01, 0xFC] {
        return None;
    }
    // 4. `cmp ptr, limit`: [48|49|4C|4D] 39 modrm (rm = ptr, reg = limit)
    let cmp_rex = code[10];
    if !matches!(cmp_rex, 0x48 | 0x49 | 0x4C | 0x4D) || code[11] != 0x39 {
        return None;
    }
    let cmp_modrm = code[12];
    if (cmp_modrm & 0xC0) != 0xC0 {
        return None;
    }
    let cmp_rm = (cmp_modrm & 7) | if (cmp_rex & 1) != 0 { 8 } else { 0 };
    if cmp_rm != ptr_reg {
        return None;
    }
    let limit_reg = ((cmp_modrm >> 3) & 7) | if (cmp_rex & 4) != 0 { 8 } else { 0 };
    // 5. `jb -15`: 72 F1
    if code[13..15] != [0x72, 0xF1] {
        return None;
    }
    Some(ClzeroPtrLoop {
        loop_len: 15,
        ptr_reg,
        limit_reg,
        stride: 64,
    })
}

/// Recognizes a 12-byte `clzero; add rax, 0x40; cmp rax, reg; jb -12` loop
/// (`0F 01 FC`, `48 83 C0 40`, `[48|4C] 39 C0..FF` with `reg != rax`, `72 F4`)
/// and returns the 3-byte `cmp rax, reg` instruction.
pub fn match_clzero_cmp_loop(code: &[u8]) -> Option<[u8; 3]> {
    if code.len() < 12 {
        return None;
    }
    if code[0..3] != [0x0F, 0x01, 0xFC]
        || code[3..7] != [0x48, 0x83, 0xC0, 0x40]
        || code[10..12] != [0x72, 0xF4]
    {
        return None;
    }
    let cmp = [code[7], code[8], code[9]];
    if !matches!(cmp[0], 0x48 | 0x4C)
        || cmp[1] != 0x39
        || (cmp[2] & 0xC7) != 0xC0
        || (cmp[0] == 0x48 && cmp[2] == 0xC0)
    {
        return None;
    }
    Some(cmp)
}

/// Emits a plain-store trampoline at `stub` equivalent to the 12-byte
/// `clzero; add rax, 0x40; cmp rax, reg; jb -12` loop at `at`.
/// Preserves all registers and flags (saves `rcx` on the stack around the 8 qword stores).
pub fn clzero_stub(at: usize, stub: usize, cmp: [u8; 3]) -> Option<Vec<u8>> {
    if !matches!(cmp[0], 0x48 | 0x4C)
        || cmp[1] != 0x39
        || (cmp[2] & 0xC7) != 0xC0
        || (cmp[0] == 0x48 && cmp[2] == 0xC0)
    {
        return None;
    }
    let mut code = vec![
        0x51, // push rcx
        0x48, 0x89, 0xC1, // mov rcx, rax
        0x48, 0x83, 0xE1, 0xC0, // and rcx, -64
    ];
    for k in 0..8u8 {
        code.extend([0x48, 0xC7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8*k], 0
    }
    code.push(0x59); // pop rcx
    code.extend([0x48, 0x83, 0xC0, 0x40]); // add rax, 0x40
    code.extend(cmp); // cmp rax, reg
    let back = -(code.len() as i64 + 2);
    code.extend([0x72, i8::try_from(back).ok()? as u8]); // jb stub
    let end = stub.checked_add(code.len())?;
    code.extend(jump_rel32(end, at.checked_add(12)?)?);
    Some(code)
}

#[cfg(windows)]
static CLZERO_STUBS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
#[cfg(windows)]
const CLZERO_STUBS_LEN: usize = 64 << 10;

#[cfg(windows)]
fn flush_icache(at: usize, len: usize) -> bool {
    unsafe { FlushInstructionCache(GetCurrentProcess(), at as *const c_void, len) != 0 }
}

#[cfg(windows)]
fn alloc_near_code(at: usize) -> Option<usize> {
    let base = at & !0xFFFF;
    (0x10_0000usize..0x7000_0000)
        .step_by(0x10_0000)
        .flat_map(|d| [base.checked_sub(d), base.checked_add(d)])
        .flatten()
        .find_map(|place| {
            let got = unsafe {
                VirtualAlloc(
                    place as *mut c_void,
                    CLZERO_STUBS_LEN,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            } as usize;
            (got != 0).then_some(got)
        })
}

/// Atomically patches `was` -> `new` at `at` using `cmpxchg16b` under `PATCHING` lock,
/// recording `resume` so concurrent late faults at `at` resume cleanly.
#[cfg(windows)]
unsafe fn patch_code_atomic(at: usize, was: &[u8], new: &[u8], resume: usize) -> bool {
    let len = new.len();
    if len != was.len() || (at & 15) + len > 16 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !std::is_x86_feature_detected!("cmpxchg16b") {
            return false;
        }
        let mut installed = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
        let word = (at & !15) as *mut u128;
        let here = (at & 15)..(at & 15) + len;
        let mut old = 0u32;
        if unsafe { VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            return false;
        }
        let mut now = unsafe {
            std::arch::x86_64::cmpxchg16b(word, 0, 0, Ordering::SeqCst, Ordering::SeqCst)
        };
        let done = loop {
            let bytes = &now.to_le_bytes()[here.clone()];
            let Some(next) = (bytes == was)
                .then(|| with_patch_u128(now, at, new))
                .flatten()
            else {
                break false;
            };
            let there = unsafe {
                std::arch::x86_64::cmpxchg16b(word, now, next, Ordering::SeqCst, Ordering::SeqCst)
            };
            if there == now {
                break true;
            }
            now = there;
        };
        unsafe { VirtualProtect(word.cast(), 16, old, &mut old) };
        if !done {
            return false;
        }
        let _ = flush_icache(at, len);
        installed.insert(
            at,
            PatchReplacement {
                bytes: new.into(),
                resume,
            },
        );
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (at, was, new, resume);
        false
    }
}

/// Patches a 12-byte `clzero; add rax, 0x40; cmp rax, reg; jb -12` loop at `at`
/// by emitting a plain-store trampoline and atomically replacing the first 5 bytes
/// with `jmp rel32` to the trampoline. Returns the trampoline address on success.
#[cfg(windows)]
unsafe fn try_patch_clzero_loop(at: usize, code: &[u8]) -> Option<usize> {
    let cmp = match_clzero_cmp_loop(code)?;
    if (at & 15) + 5 > 16 || clzero_stub(at, at, cmp).is_none() {
        return None;
    }
    let mut stubs = CLZERO_STUBS.lock().unwrap_or_else(|e| e.into_inner());
    let mut chosen = None;
    for (i, (place, used)) in stubs.iter().enumerate() {
        if *used >= CLZERO_STUBS_LEN {
            continue;
        }
        let stub = *place + *used;
        let Some(body) = clzero_stub(at, stub, cmp) else {
            continue;
        };
        if body.len() > CLZERO_STUBS_LEN - *used {
            continue;
        }
        let Some(jmp) = jump_rel32(at, stub) else {
            continue;
        };
        chosen = Some((i, body, jmp));
        break;
    }
    if chosen.is_none() {
        let place = alloc_near_code(at)?;
        let pair = (clzero_stub(at, place, cmp), jump_rel32(at, place));
        stubs.push((place, 0));
        let (Some(body), Some(jmp)) = pair else {
            return None;
        };
        chosen = Some((stubs.len() - 1, body, jmp));
    }
    let (i, body, jmp) = chosen?;
    let (place, used) = &mut stubs[i];
    let stub = *place + *used;
    unsafe { std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len()) };
    if !flush_icache(stub, body.len()) {
        return None;
    }
    *used += body.len().next_multiple_of(16);
    drop(stubs);
    if unsafe { patch_code_atomic(at, &code[..5], &jmp, stub) } {
        Some(stub)
    } else {
        None
    }
}

/// Recognizes an intentional null-address trap `mov dword ptr [0], imm32`
/// (`C7 04 25 00 00 00 00 <imm32>`) emitted by title-internal hang watchdogs,
/// returning the number of bytes to skip (12 if immediately followed by `int3`
/// `0xCC`, otherwise 11).
pub(crate) fn title_watchdog_trap_len(bytes: &[u8]) -> Option<usize> {
    if bytes.len() >= 11 && bytes[..7] == [0xC7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00] {
        Some(if bytes.get(11) == Some(&0xCC) { 12 } else { 11 })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_console_instructions_and_emulates_real_counters() {
        assert_eq!(
            decode_console_insn(&[0x0F, 0x01, 0xFC]),
            Some(ConsoleInsn::Clzero { len: 3 })
        );
        assert_eq!(
            decode_console_insn(&[0x0F, 0x01, 0xFD]),
            Some(ConsoleInsn::Rdpru { len: 3 })
        );
        assert_eq!(
            decode_console_insn(&[0x0F, 0x01, 0xFA]),
            Some(ConsoleInsn::MonitorWaitX { len: 3 })
        );
        assert_eq!(
            decode_console_insn(&[0xF3, 0x0F, 0xC7, 0xF8]),
            Some(ConsoleInsn::Rdpid { len: 4, reg: 0 })
        );
        assert_eq!(
            decode_console_insn(&[0x66, 0x0F, 0xAE, 0x70, 0x40]),
            Some(ConsoleInsn::Clwb { len: 5 })
        );

        let t0 = emulate_rdpru_counter();
        let t1 = emulate_rdpru_counter();
        assert!(
            t0 > 0,
            "rdpru emulation must return a real non-zero counter"
        );
        assert!(t1 >= t0, "rdpru counter must be monotonic");
        // rdpid returns a valid logical processor index
        let cpu = emulate_rdpid_value();
        assert!(cpu < 1024);
    }

    #[test]
    fn clzero_loop_fusion_and_monitorx_patch_and_region_cache() {
        // clzero; add rax, 64; dec rcx; jnz -12
        let dec_loop = [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0xFF, 0xC9, 0x75, 0xF4,
        ];
        assert_eq!(
            match_clzero_loop(&dec_loop),
            Some(ClzeroLoop {
                loop_len: 12,
                stride: 64
            })
        );
        // clzero; add rax, 64; sub rcx, 1; jnz -13
        let sub_loop = [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x83, 0xE9, 0x01, 0x75, 0xF3,
        ];
        assert_eq!(
            match_clzero_loop(&sub_loop),
            Some(ClzeroLoop {
                loop_len: 13,
                stride: 64
            })
        );
        // Wrong jump target must not match
        let bad_loop = [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0xFF, 0xC9, 0x75, 0xFE,
        ];
        assert_eq!(match_clzero_loop(&bad_loop), None);

        assert_eq!(
            monitorx_mwaitx_patch_bytes(&[0x0F, 0x01, 0xFA]),
            Some(&MONITORX_NOP_PATCH)
        );
        assert_eq!(
            monitorx_mwaitx_patch_bytes(&[0x0F, 0x01, 0xFB]),
            Some(&MWAITX_PAUSE_PATCH)
        );
        assert_eq!(monitorx_mwaitx_patch_bytes(&[0x0F, 0x01, 0xFC]), None);

        let mut cache = ThreadRegionCache::default();
        assert_eq!(cache.lookup(0x1000), None);
        cache.insert(0x1000, 0x4000, true);
        assert_eq!(cache.lookup(0x1234), Some(true));
        assert_eq!(cache.lookup(0x5000), None);
    }

    #[test]
    fn clzero_cmp_loop_codegen_and_boundary_checks() {
        // clzero; add rax, 0x40; cmp rax, rdx; jb -12
        let cmp_rdx_loop = [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4,
        ];
        let cmp = match_clzero_cmp_loop(&cmp_rdx_loop).expect("must match cmp rax, rdx");
        assert_eq!(cmp, [0x48, 0x39, 0xD0]);

        // Reject `cmp rax, rax` (0x48 0x39 0xC0)
        let cmp_rax_loop = [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xC0, 0x72, 0xF4,
        ];
        assert_eq!(match_clzero_cmp_loop(&cmp_rax_loop), None);

        // Emit trampoline stub and verify jmp rel32 back to at + 12
        let at = 0x1_0000_0000usize;
        let stub = 0x1_0001_0000usize;
        let body = clzero_stub(at, stub, cmp).expect("stub codegen must succeed");
        assert_eq!(body[0], 0x51); // push rcx
        assert_eq!(body[body.len() - 5], 0xE9); // jmp rel32
        let rel = i32::from_le_bytes(body[body.len() - 4..].try_into().unwrap());
        let jmp_end = (stub + body.len()) as i64;
        assert_eq!(jmp_end + rel as i64, (at + 12) as i64);

        // 16-byte boundary splicing checks
        let word = 0x0011_2233_4455_6677_8899_AABB_CCDD_EEFFu128;
        let patched = with_patch_u128(word, 0x1000, &MWAITX_PAUSE_PATCH).unwrap();
        assert_eq!(&patched.to_le_bytes()[0..3], &MWAITX_PAUSE_PATCH);
        // Crossing 16-byte boundary must return None
        assert_eq!(with_patch_u128(word, 0x100E, &MWAITX_PAUSE_PATCH), None);
    }

    #[test]
    fn concurrent_fault_replacement_lookup_is_safe() {
        let mut table = BTreeMap::new();
        let rip = 0x7FF6_0000_1000usize;
        let stub = 0x7FF6_0001_0000usize;
        let jmp = jump_rel32(rip, stub).unwrap();
        table.insert(
            rip,
            PatchReplacement {
                bytes: jmp.into(),
                resume: stub,
            },
        );

        // Matching patched bytes resume at stub
        let mut snap = [0x90u8; 16];
        snap[..5].copy_from_slice(&jmp);
        assert_eq!(lookup_replacement_locked(&table, rip, &snap), Some(stub));

        // Mismatched bytes (e.g. unmapped/reused code) do not match
        let orig = [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4, 0, 0, 0, 0,
        ];
        assert_eq!(lookup_replacement_locked(&table, rip, &orig), None);
    }

    #[test]
    fn title_watchdog_trap_len_matches_null_trap_with_or_without_int3() {
        // mov dword ptr [0], 0x2ef1e94b ; ret
        let with_ret = [
            0xC7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x4B, 0xE9, 0xF1, 0x2E, 0xC3,
        ];
        assert_eq!(title_watchdog_trap_len(&with_ret), Some(11));

        // mov dword ptr [0], 0 ; int3
        let with_int3 = [
            0xC7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xCC,
        ];
        assert_eq!(title_watchdog_trap_len(&with_int3), Some(12));

        // Ordinary register-indirect write `mov [rax], eax` must not be neutralized
        let reg_null = [
            0x89, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        assert_eq!(title_watchdog_trap_len(&reg_null), None);
    }

    #[test]
    fn write_backs_become_nops_of_the_same_length() {
        // clwb [rax] (the title's Bink plane loop).
        assert_eq!(
            write_back_nop(&[0x66, 0x0f, 0xae, 0x30]),
            Some(vec![0x66, 0x0f, 0x1f, 0x00])
        );
        // clwb [r9+0x40], with REX.B and a byte displacement.
        assert_eq!(
            write_back_nop(&[0x66, 0x41, 0x0f, 0xae, 0x71, 0x40]),
            Some(vec![0x66, 0x41, 0x0f, 0x1f, 0x41, 0x40])
        );
        // clflushopt [rsp+8]: SIB kept.
        assert_eq!(
            write_back_nop(&[0x66, 0x0f, 0xae, 0x7c, 0x24, 0x08]),
            Some(vec![0x66, 0x0f, 0x1f, 0x44, 0x24, 0x08])
        );
        // Not a write-back: xsaveopt-class /6 without 66, a register form.
        assert_eq!(write_back_nop(&[0x0f, 0xae, 0x30]), None);
        assert_eq!(write_back_nop(&[0x66, 0x0f, 0xae, 0xf0]), None);
    }
}
