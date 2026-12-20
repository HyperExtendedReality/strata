//! A sampling profiler of the replay thread (`STRATA_REPLAY_PROFILE=<ms>`).
//!
//! The thread that binds the first descriptors ([`note_thread`]) is
//! suspended every interval just long enough to copy its instruction pointer
//! and the top of its stack, then resumed. Return addresses into Strata's
//! own module found in the copied stack (each checked to follow a call)
//! give the inclusive counts; the instruction pointer the leaf ones. Every
//! 15 s the top functions of each are logged (`replay profile:` lines),
//! named through `dbghelp` from the build's PDB. Nothing runs without the
//! switch.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

const STACK_COPY: usize = 96 * 1024;

fn interval() -> Option<Duration> {
    static V: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let ms = crate::envx::var("STRATA_REPLAY_PROFILE")
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?;
        (ms > 0).then(|| Duration::from_millis(ms.min(100)))
    })
}

static TID: AtomicU32 = AtomicU32::new(0);

/// Marks the calling thread as the one to profile (the first caller wins);
/// starts the sampler. Cheap when the switch is off.
pub fn note_thread() {
    if TID.load(Ordering::Relaxed) != 0 {
        return;
    }
    let Some(every) = interval() else {
        return;
    };
    let tid = unsafe { os::GetCurrentThreadId() };
    if TID
        .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        let _ = std::thread::Builder::new()
            .name("strata-replay-profile".into())
            .spawn(move || sampler(tid, every));
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    pub const THREAD_ALL: u32 = 0x0002 | 0x0008 | 0x0010 | 0x0040; // suspend/resume, get context, query
    pub const CONTEXT_FULL: u32 = 0x0010_000b;
    unsafe extern "system" {
        pub fn GetCurrentThreadId() -> u32;
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn OpenThread(access: u32, inherit: i32, id: u32) -> *mut c_void;
        pub fn SuspendThread(h: *mut c_void) -> u32;
        pub fn ResumeThread(h: *mut c_void) -> u32;
        pub fn GetThreadContext(h: *mut c_void, ctx: *mut u8) -> i32;
        pub fn ReadProcessMemory(
            p: *mut c_void,
            at: *const c_void,
            to: *mut c_void,
            len: usize,
            read: *mut usize,
        ) -> i32;
        pub fn GetModuleHandleExW(flags: u32, name: *const c_void, out: *mut *mut c_void) -> i32;
        pub fn RtlLookupFunctionEntry(pc: u64, base: *mut u64, history: *mut c_void)
        -> *mut c_void;
        pub fn RtlVirtualUnwind(
            kind: u32,
            base: u64,
            pc: u64,
            entry: *mut c_void,
            ctx: *mut u8,
            handler_data: *mut *mut c_void,
            frame: *mut u64,
            pointers: *mut c_void,
        ) -> *mut c_void;
    }
    #[link(name = "dbghelp")]
    unsafe extern "system" {
        pub fn SymSetOptions(o: u32) -> u32;
        pub fn SymInitializeW(p: *mut c_void, path: *const u16, invade: i32) -> i32;
        pub fn SymFromAddrW(p: *mut c_void, addr: u64, disp: *mut u64, info: *mut u8) -> i32;
        pub fn SymLoadModuleExW(
            p: *mut c_void,
            file: *mut c_void,
            image: *const u16,
            module: *const u16,
            base: u64,
            size: u32,
            data: *mut c_void,
            flags: u32,
        ) -> u64;
    }
}

/// Strata's own module: `(base, end)`.
#[cfg(windows)]
fn own_module() -> (u64, u64) {
    let mut m = std::ptr::null_mut();
    let here = own_module as *const () as *const std::ffi::c_void;
    // SAFETY: FROM_ADDRESS | UNCHANGED_REFCOUNT on our own code.
    unsafe { os::GetModuleHandleExW(0x4 | 0x2, here, &mut m) };
    let base = m as usize;
    if base == 0 {
        return (0, 0);
    }
    // SAFETY: the mapped PE headers of our own module.
    let size = unsafe {
        let nt = base + *((base + 0x3c) as *const u32) as usize;
        *((nt + 0x50) as *const u32)
    };
    (base as u64, base as u64 + u64::from(size))
}

/// The return addresses of the sampled stack, innermost first: unwound with
/// the modules' unwind data over our copy of it (`ctx` is the sampled
/// context; its stack registers are moved into the copy).
#[cfg(windows)]
fn unwind(ctx: &mut [u8; 1232], stack: &[u8]) -> Vec<u64> {
    let rd = |c: &[u8; 1232], at: usize| u64::from_le_bytes(c[at..at + 8].try_into().unwrap());
    let wr =
        |c: &mut [u8; 1232], at: usize, v: u64| c[at..at + 8].copy_from_slice(&v.to_le_bytes());
    let orig = rd(ctx, 0x98);
    let copy = stack.as_ptr() as u64;
    let len = stack.len() as u64;
    // Integer registers (rax..r15) that point into the sampled stack, as
    // frame registers do, move into the copy with it.
    for at in (0x78..=0xf0).step_by(8) {
        let v = rd(ctx, at);
        if v >= orig && v < orig + len {
            wr(ctx, at, copy + (v - orig));
        }
    }
    let mut out = Vec::new();
    for depth in 0..64 {
        let rsp = rd(ctx, 0x98);
        // Room above the stack pointer for a frame's saved registers: the
        // unwind reads past it (run G56 faulted in ntdll without this).
        if rsp < copy || rsp + 4096 > copy + len {
            break;
        }
        let pc = rd(ctx, 0xf8);
        let mut base = 0u64;
        // SAFETY: lookups in loaded modules' tables; the unwind reads only
        // our copy (its stack registers point there).
        let entry = unsafe { os::RtlLookupFunctionEntry(pc, &mut base, std::ptr::null_mut()) };
        if entry.is_null() {
            // Only the sampled frame may be a leaf; past it a frame without
            // unwind data is code we cannot walk through.
            if depth > 0 {
                break;
            }
            // A leaf: its return address is at the top.
            let ret = unsafe { *(rsp as *const u64) };
            wr(ctx, 0xf8, ret);
            wr(ctx, 0x98, rsp + 8);
        } else {
            // A frame register that is not a stack address (run G59: rbp
            // held a module base) would send the unwind's reads outside
            // the copy: keep them inside it.
            let rbp = rd(ctx, 0xa0);
            if rbp < copy || rbp + 4096 > copy + len {
                wr(ctx, 0xa0, rsp);
            }
            let mut data = std::ptr::null_mut();
            let mut frame = 0u64;
            unsafe {
                os::RtlVirtualUnwind(
                    0,
                    base,
                    pc,
                    entry,
                    ctx.as_mut_ptr(),
                    &mut data,
                    &mut frame,
                    std::ptr::null_mut(),
                )
            };
        }
        // A frame register restored from the copy points at the sampled
        // stack again: move it (and the stack pointer) back into the copy.
        for at in [0x98usize, 0xa0] {
            let v = rd(ctx, at);
            if v >= orig && v < orig + len {
                wr(ctx, at, copy + (v - orig));
            }
        }
        let ret = rd(ctx, 0xf8);
        if ret == 0 {
            break;
        }
        out.push(ret.saturating_sub(1));
    }
    out
}

#[cfg(windows)]
fn sampler(tid: u32, every: Duration) {
    let (lo, hi) = own_module();
    // SAFETY: plain Win32 calls on our own process and thread.
    let thread = unsafe { os::OpenThread(os::THREAD_ALL, 0, tid) };
    if thread.is_null() || lo == 0 {
        return;
    }
    let process = unsafe { os::GetCurrentProcess() };
    // Our own PDB sits beside the executable; load the module from there
    // explicitly (another SymInitialize in the process may have set a path
    // without it, which left run G52's frames unnamed).
    let dir: Vec<u16> = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.as_os_str().to_owned()))
        .map(|d| {
            use std::os::windows::ffi::OsStrExt;
            d.encode_wide().chain([0]).collect()
        })
        .unwrap_or_else(|| vec![0]);
    let exe: Vec<u16> = std::env::current_exe()
        .ok()
        .map(|p| {
            use std::os::windows::ffi::OsStrExt;
            p.as_os_str().encode_wide().chain([0]).collect()
        })
        .unwrap_or_else(|| vec![0]);
    unsafe {
        os::SymSetOptions(0x2 | 0x4);
        os::SymInitializeW(process, dir.as_ptr(), 1);
        os::SymLoadModuleExW(
            process,
            std::ptr::null_mut(),
            exe.as_ptr(),
            std::ptr::null(),
            lo,
            (hi - lo) as u32,
            std::ptr::null_mut(),
            0,
        );
    }
    #[repr(C, align(16))]
    struct Ctx([u8; 1232]);
    // RtlVirtualUnwind wants an aligned CONTEXT; `ctx.0` is one.
    let mut ctx = Ctx([0; 1232]);
    let mut stack = vec![0u8; STACK_COPY];
    let mut samples: Vec<(u64, Vec<u64>)> = Vec::new();
    let mut since = Instant::now();
    let mut names: HashMap<u64, String> = HashMap::new();
    crate::crash::log_line(&format!(
        "replay profile: sampling thread {tid} every {} ms",
        every.as_millis()
    ));
    loop {
        std::thread::sleep(every);
        ctx.0.fill(0);
        ctx.0[0x30..0x34].copy_from_slice(&os::CONTEXT_FULL.to_le_bytes());
        let mut got = 0usize;
        // SAFETY: the thread is suspended for the copy only; nothing here
        // takes a lock it might hold (no allocation, no unwinding).
        let rip = unsafe {
            if os::SuspendThread(thread) == u32::MAX {
                return;
            }
            let ok = os::GetThreadContext(thread, ctx.0.as_mut_ptr()) != 0;
            let rip = u64::from_le_bytes(ctx.0[0xf8..0x100].try_into().unwrap());
            let rsp = u64::from_le_bytes(ctx.0[0x98..0xa0].try_into().unwrap());
            if ok {
                os::ReadProcessMemory(
                    process,
                    rsp as *const _,
                    stack.as_mut_ptr().cast(),
                    STACK_COPY,
                    &mut got,
                );
                if got == 0 {
                    // A copy across the stack's end: take what is there.
                    os::ReadProcessMemory(
                        process,
                        rsp as *const _,
                        stack.as_mut_ptr().cast(),
                        4096 - (rsp as usize & 4095),
                        &mut got,
                    );
                }
            }
            os::ResumeThread(thread);
            if ok { rip } else { 0 }
        };
        if rip != 0 && got >= 8 {
            let rets = unwind(&mut ctx.0, &stack[..got]);
            samples.push((rip, rets));
        }
        if since.elapsed() >= Duration::from_secs(15) && !samples.is_empty() {
            report(process, &samples, &mut names, lo, hi);
            samples.clear();
            since = Instant::now();
        }
    }
}

#[cfg(not(windows))]
fn sampler(_tid: u32, _every: Duration) {}

#[cfg(windows)]
fn name_of(process: *mut std::ffi::c_void, addr: u64, names: &mut HashMap<u64, String>) -> String {
    if let Some(n) = names.get(&addr) {
        return n.clone();
    }
    #[repr(C, align(8))]
    struct Info([u8; 88 + 1024]);
    let mut info = Info([0; 88 + 1024]);
    info.0[0..4].copy_from_slice(&88u32.to_le_bytes());
    info.0[80..84].copy_from_slice(&500u32.to_le_bytes());
    let mut disp = 0u64;
    // SAFETY: a SYMBOL_INFOW with room for 500 UTF-16 units.
    let ok = unsafe { os::SymFromAddrW(process, addr, &mut disp, info.0.as_mut_ptr()) } != 0;
    let name = if ok {
        let len = u32::from_le_bytes(info.0[76..80].try_into().unwrap()).min(500) as usize;
        let units: Vec<u16> = info.0[84..84 + 2 * len]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        short(&String::from_utf16_lossy(&units))
    } else {
        let (lo, hi) = own_module();
        if (lo..hi).contains(&addr) {
            format!("strata+{:#x}", addr - lo)
        } else {
            format!("{addr:#x}")
        }
    };
    if names.len() < 200_000 {
        names.insert(addr, name.clone());
    }
    name
}

/// The last two path segments of a Rust symbol, without its hash.
fn short(full: &str) -> String {
    let s = full.split("::h").next().unwrap_or(full);
    let s = s
        .trim_end_matches(|c: char| c.is_ascii_hexdigit())
        .trim_end_matches("::h");
    let parts: Vec<&str> = s.split("::").collect();
    let n = parts.len();
    if n >= 3 {
        parts[n - 3..].join("::")
    } else {
        s.to_string()
    }
}

#[cfg(windows)]
fn report(
    process: *mut std::ffi::c_void,
    samples: &[(u64, Vec<u64>)],
    names: &mut HashMap<u64, String>,
    lo: u64,
    hi: u64,
) {
    let total = samples.len() as f64;
    let mut leaf: HashMap<String, u64> = HashMap::new();
    let mut incl: HashMap<String, u64> = HashMap::new();
    for (rip, rets) in samples {
        let l = if (lo..hi).contains(rip) {
            name_of(process, *rip, names)
        } else {
            name_of(process, *rip, names) + " (outside)"
        };
        *leaf.entry(l.clone()).or_default() += 1;
        let mut seen: Vec<String> = vec![l];
        for &r in rets {
            let n = name_of(process, r, names);
            if !seen.contains(&n) {
                seen.push(n);
            }
        }
        for n in seen {
            *incl.entry(n).or_default() += 1;
        }
    }
    // Who waits: the three callers above the first fence wait.
    let mut waits: HashMap<String, u64> = HashMap::new();
    for (rip, rets) in samples {
        let frames: Vec<String> = std::iter::once(*rip)
            .chain(rets.iter().copied())
            .map(|a| name_of(process, a, names))
            .collect();
        if let Some(i) = frames.iter().position(|n| {
            n.contains("wait_fence")
                || n.contains("submit_command_buffer_and_wait")
                || n.contains("wait_idle")
        }) {
            let chain = frames[i..]
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>()
                .join(" < ");
            *waits.entry(chain).or_default() += 1;
        }
    }
    let top = |m: HashMap<String, u64>, k: usize| {
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        v.into_iter()
            .take(k)
            .map(|(n, c)| format!("{:.1}% {n}", c as f64 * 100.0 / total))
            .collect::<Vec<_>>()
    };
    crate::crash::log_line(&format!(
        "replay profile: {} samples; leaf: {}",
        samples.len(),
        top(leaf, 25).join(" | ")
    ));
    crate::crash::log_line(&format!(
        "replay profile waits: {}",
        top(waits, 12).join(" | ")
    ));
    crate::crash::log_line(&format!(
        "replay profile inclusive: {}",
        top(incl, 45).join(" | ")
    ));
}

#[cfg(test)]
mod tests {
    use super::short;

    #[test]
    fn short_names_keep_the_last_segments() {
        assert_eq!(
            short("strata_gpu::texture::TextureCache::texture_dim::h0123456789abcdef"),
            "texture::TextureCache::texture_dim"
        );
    }
}
