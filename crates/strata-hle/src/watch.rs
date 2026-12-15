//! `STRATA_WATCH_WRITE=<hex address>`: a hardware write watchpoint on four
//! bytes of title memory, armed in every thread (re-checked as threads
//! start). Each CPU write is logged with the writing thread's stack, which
//! names what corrupts a deterministic address. Writes by the GPU or by the
//! kernel (file reads into the buffer) do not trigger it.

#[cfg(windows)]
mod imp {
    use std::collections::HashSet;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    const CONTEXT_DEBUG_REGISTERS: u32 = 0x0010_0010;
    const CTX_FLAGS: usize = 0x30;
    const CTX_DR0: usize = 0x48;
    const CTX_DR6: usize = 0x68;
    const CTX_DR7: usize = 0x70;
    const CTX_RIP: usize = 0xF8;
    /// L0 enabled, RW0 = write, LEN0 = 4 bytes.
    const DR7_WATCH: u64 = 1 | (1 << 16) | (3 << 18);
    const SINGLE_STEP: u32 = 0x8000_0004;
    const TH32CS_SNAPTHREAD: u32 = 0x4;
    const THREAD_ACCESS: u32 = 0x0002 | 0x0008 | 0x0010; // suspend, get, set context
    const MAX_LOGGED: u32 = 64;

    static ADDR: AtomicU64 = AtomicU64::new(0);
    static HITS: AtomicU32 = AtomicU32::new(0);

    #[repr(C, align(16))]
    struct Ctx([u8; 1232]);

    impl Ctx {
        fn get(&self, off: usize) -> u64 {
            u64::from_le_bytes(self.0[off..off + 8].try_into().unwrap())
        }
        fn set(&mut self, off: usize, v: u64) {
            self.0[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
    }

    #[repr(C)]
    struct ThreadEntry32 {
        size: u32,
        usage: u32,
        thread_id: u32,
        owner_process_id: u32,
        base_pri: i32,
        delta_pri: i32,
        flags: u32,
    }

    #[repr(C)]
    struct ExceptionRecord {
        code: u32,
        flags: u32,
        record: *mut ExceptionRecord,
        address: *mut c_void,
    }

    #[repr(C)]
    struct ExceptionPointers {
        record: *mut ExceptionRecord,
        context: *mut Ctx,
    }

    // Declared over `c_void` here; `veh.rs` and `stacks.rs` declare typed forms.
    #[allow(clashing_extern_declarations)]
    unsafe extern "system" {
        fn AddVectoredExceptionHandler(first: u32, handler: *const c_void) -> *mut c_void;
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn Thread32First(snap: *mut c_void, entry: *mut ThreadEntry32) -> i32;
        fn Thread32Next(snap: *mut c_void, entry: *mut ThreadEntry32) -> i32;
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> *mut c_void;
        fn SuspendThread(thread: *mut c_void) -> u32;
        fn ResumeThread(thread: *mut c_void) -> u32;
        fn GetThreadContext(thread: *mut c_void, ctx: *mut c_void) -> i32;
        fn SetThreadContext(thread: *mut c_void, ctx: *const c_void) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn GetCurrentProcessId() -> u32;
        fn GetCurrentThreadId() -> u32;
    }

    unsafe extern "system" fn on_exception(info: *mut ExceptionPointers) -> i32 {
        // SAFETY: the OS passes valid exception pointers to a VEH.
        let (rec, ctx) = unsafe { (&*(*info).record, &mut *(*info).context) };
        if rec.code != SINGLE_STEP || ctx.get(CTX_DR6) & 1 == 0 {
            return 0; // EXCEPTION_CONTINUE_SEARCH
        }
        ctx.set(CTX_DR6, 0);
        let n = HITS.fetch_add(1, Ordering::Relaxed);
        if n < MAX_LOGGED {
            let addr = ADDR.load(Ordering::Relaxed);
            // SAFETY: the watched address was just written, so it is mapped.
            let now = unsafe { std::ptr::read_volatile(addr as *const u64) };
            crate::crash::log_current_stack(&format!(
                "watch #{n}: write to {addr:#x} (now {now:#018x}) by thread {} at {}",
                // SAFETY: plain query of the current thread id.
                unsafe { GetCurrentThreadId() },
                crate::crash::describe_address(ctx.get(CTX_RIP) as usize)
            ));
        }
        -1 // EXCEPTION_CONTINUE_EXECUTION
    }

    fn arm_new_threads(armed: &mut HashSet<u32>) {
        let addr = ADDR.load(Ordering::Relaxed);
        // SAFETY: thread enumeration and context edits of this process's own
        // threads; each is suspended while its debug registers change.
        unsafe {
            let me = GetCurrentThreadId();
            let pid = GetCurrentProcessId();
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap.is_null() || snap as isize == -1 {
                return;
            }
            let mut e = ThreadEntry32 {
                size: std::mem::size_of::<ThreadEntry32>() as u32,
                usage: 0,
                thread_id: 0,
                owner_process_id: 0,
                base_pri: 0,
                delta_pri: 0,
                flags: 0,
            };
            let mut ok = Thread32First(snap, &mut e);
            while ok != 0 {
                let tid = e.thread_id;
                if e.owner_process_id == pid && tid != me && !armed.contains(&tid) {
                    let mut done = false;
                    let h = OpenThread(THREAD_ACCESS, 0, tid);
                    if !h.is_null() {
                        if SuspendThread(h) != u32::MAX {
                            let mut c = Ctx([0; 1232]); // on the stack, no allocation
                            c.0[CTX_FLAGS..CTX_FLAGS + 4]
                                .copy_from_slice(&CONTEXT_DEBUG_REGISTERS.to_le_bytes());
                            if GetThreadContext(h, (&raw mut c).cast()) != 0 {
                                c.set(CTX_DR0, addr);
                                c.set(CTX_DR7, (c.get(CTX_DR7) & !0xF_0003) | DR7_WATCH);
                                done = SetThreadContext(h, (&raw const c).cast()) != 0;
                            }
                            ResumeThread(h);
                        }
                        CloseHandle(h);
                    }
                    // Only after the thread runs again: it may hold the heap lock.
                    if done {
                        armed.insert(tid);
                    }
                }
                ok = Thread32Next(snap, &mut e);
            }
            CloseHandle(snap);
        }
    }

    pub fn install() {
        let Some(addr) = std::env::var("STRATA_WATCH_WRITE")
            .ok()
            .and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
        else {
            return;
        };
        ADDR.store(addr & !3, Ordering::Relaxed);
        // SAFETY: registers a process-wide handler that lives for the process.
        unsafe { AddVectoredExceptionHandler(1, on_exception as *const c_void) };
        crate::crash::log_line(&format!("watch: hardware write watchpoint on {addr:#x}"));
        std::thread::Builder::new()
            .name("strata-watch".into())
            .spawn(|| {
                let mut armed = HashSet::new();
                loop {
                    arm_new_threads(&mut armed);
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            })
            .expect("spawn the watch thread");
    }
}

#[cfg(windows)]
pub use imp::install;

#[cfg(not(windows))]
pub fn install() {}
