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
    #[cfg(windows)]
    note_this_thread();
}

#[cfg(windows)]
fn note_this_thread() {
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

/// Undoes one frame of the function `[base + begin]` whose unwind data is at
/// `base + info`: `regs` are the integer registers in their encoding's order
/// (4 = rsp) and `at` is how far into the function the frame stands. Every
/// stack read goes through `read`. `None`: the walk left the copied stack.
#[cfg(windows)]
fn undo_frame(
    regs: &mut [u64; 16],
    base: u64,
    mut info: u32,
    at: u32,
    read: &impl Fn(u64) -> Option<u64>,
) -> Option<()> {
    let mut at = Some(at);
    // Chained parts of one function: few, and never a loop in valid data.
    for _ in 0..8 {
        let p = base + u64::from(info);
        // SAFETY: a loaded module's own unwind data (its code is running).
        let byte = |i: u64| unsafe { *((p + i) as *const u8) };
        let half = |i: u64| u16::from_le_bytes([byte(i), byte(i + 1)]);
        let (version, chained) = (byte(0) & 7, byte(0) >> 3 & 4 != 0);
        let count = u64::from(byte(2));
        let (frame_reg, frame_off) = (usize::from(byte(3) & 15), u64::from(byte(3) >> 4) * 16);
        let done = |offset: u8| at.is_none_or(|at| at >= u32::from(offset));
        let code = |i: u64| (byte(4 + 2 * i), byte(5 + 2 * i) & 15, byte(5 + 2 * i) >> 4);
        // Saved registers lie from the frame register once it is set.
        let frame_set = frame_reg != 0 && done(byte(1));
        let saves = if frame_set {
            regs[frame_reg].wrapping_sub(frame_off)
        } else {
            regs[4]
        };
        let mut i = 0;
        while i < count {
            let (offset, op, arg) = code(i);
            let slots = match (op, arg) {
                (1, 0) | (4 | 6 | 8, _) => 2,
                (1 | 5 | 9, _) => 3,
                (7, _) => {
                    if version == 1 {
                        3
                    } else {
                        2
                    }
                }
                _ => 1,
            };
            if op != 6 && op != 7 && done(offset) {
                let near = || u64::from(half(4 + 2 * (i + 1)));
                let far = || near() | u64::from(half(4 + 2 * (i + 2))) << 16;
                match op {
                    0 => {
                        regs[usize::from(arg)] = read(regs[4])?;
                        regs[4] += 8;
                    }
                    1 => {
                        regs[4] = regs[4].checked_add(if arg == 0 { near() * 8 } else { far() })?
                    }
                    2 => regs[4] += u64::from(arg) * 8 + 8,
                    3 => regs[4] = regs[frame_reg].wrapping_sub(frame_off),
                    4 => regs[usize::from(arg)] = read(saves.wrapping_add(near() * 8))?,
                    5 => regs[usize::from(arg)] = read(saves.wrapping_add(far()))?,
                    // An interrupt's frame: nothing of ours below it.
                    10 => return None,
                    _ => {}
                }
            }
            i += slots;
        }
        if !chained {
            return Some(());
        }
        let next = 4 + 2 * (count + (count & 1)) + 8;
        info = u32::from(half(next)) | u32::from(half(next + 2)) << 16;
        at = None;
    }
    None
}

/// The return addresses of the sampled stack, innermost first: unwound with
/// the modules' unwind data over our copy of it. The walk is our own:
/// `RtlVirtualUnwind` reads wherever the frames send it, and runs G56, G59
/// and G266 each found another way for that to be outside the copy.
#[cfg(windows)]
fn unwind(ctx: &[u8; 1232], stack: &[u8]) -> Vec<u64> {
    let rd = |at: usize| u64::from_le_bytes(ctx[at..at + 8].try_into().unwrap());
    // rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8..r15, as the CONTEXT has them.
    let mut regs: [u64; 16] = std::array::from_fn(|i| rd(0x78 + 8 * i));
    let mut pc = rd(0xf8);
    let orig = regs[4];
    let read = |at: u64| {
        let i = usize::try_from(at.checked_sub(orig)?).ok()?;
        let bytes = stack.get(i..i.checked_add(8)?)?;
        Some(u64::from_le_bytes(bytes.try_into().unwrap()))
    };
    let mut out = Vec::new();
    for depth in 0..64 {
        let mut base = 0u64;
        // SAFETY: a lookup in the loaded modules' tables.
        let entry = unsafe { os::RtlLookupFunctionEntry(pc, &mut base, std::ptr::null_mut()) };
        if entry.is_null() {
            // Only the sampled frame may be a leaf; past it a frame without
            // unwind data is code we cannot walk through.
            if depth > 0 {
                break;
            }
        } else {
            // SAFETY: a RUNTIME_FUNCTION of that module.
            let [begin, _, info] = unsafe { *entry.cast::<[u32; 3]>() };
            let at = (pc - base) as u32 - begin;
            if undo_frame(&mut regs, base, info, at, &read).is_none() {
                break;
            }
        }
        let Some(ret) = read(regs[4]).filter(|&ret| ret != 0) else {
            break;
        };
        regs[4] += 8;
        pc = ret;
        out.push(ret - 1);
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
    // GetThreadContext wants an aligned CONTEXT; `ctx.0` is one.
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
            let rets = unwind(&ctx.0, &stack[..got]);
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
    // Only a whole `::h<16 hex digits>` is a hash: cutting at any `::h`
    // and dropping trailing hex digits showed `has_unknown` as the module it
    // is in and `located` as `locat`.
    let s = match full.rsplit_once("::h") {
        Some((s, h)) if h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()) => s,
        _ => full,
    };
    let parts: Vec<&str> = s.split("::").collect();
    let n = parts.len();
    if n >= 3 {
        parts[n - 3..].join("::")
    } else {
        s.to_string()
    }
}

/// The `k` nearest return addresses inside our module, `[lo, hi)`.
fn own_frames(rets: &[u64], lo: u64, hi: u64, k: usize) -> Vec<u64> {
    rets.iter()
        .copied()
        .filter(|a| (lo..hi).contains(a))
        .take(k)
        .collect()
}

/// Whether function `name` is the allocator's or a list growing.
fn allocates(name: &str) -> bool {
    [
        "mi_",
        "alloc::alloc",
        "finish_grow",
        "raw_vec",
        "do_reserve",
        "grow_one",
        "GlobalAlloc",
    ]
    .iter()
    .any(|p| name.contains(p))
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
    // Who calls out: for a leaf in the driver, the C library or the kernel,
    // the two nearest frames of our own past the allocator's: "a list grew"
    // says nothing without whose list it was.
    let mut callers: HashMap<String, u64> = HashMap::new();
    for (rip, rets) in samples {
        let leaf = name_of(process, *rip, names);
        if (lo..hi).contains(rip) && !allocates(&leaf) {
            continue;
        }
        let own: Vec<String> = own_frames(rets, lo, hi, 12)
            .into_iter()
            .map(|a| name_of(process, a, names))
            .filter(|n| !allocates(n))
            .take(2)
            .collect();
        if own.is_empty() {
            continue;
        }
        let mut chain = leaf;
        for n in own {
            chain += " < ";
            chain += &n;
        }
        *callers.entry(chain).or_default() += 1;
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
        "replay profile callers: {}",
        top(callers, 20).join(" | ")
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
    use super::{allocates, own_frames, short};

    #[test]
    fn a_growing_list_is_told_from_what_grew_it() {
        assert!(allocates("finish_grow<alloc::alloc::Global>"));
        assert!(allocates("mi_theap_realloc_aligned"));
        assert!(!allocates("texture::TextureCache::lookup_ref"));
        assert!(!allocates("runner::ComputeRunner::alloc_vram_bda_buffer"));
    }

    #[test]
    fn a_name_that_starts_with_h_is_not_a_hash() {
        assert_eq!(
            short("strata_shader::resource::has_unknown"),
            "strata_shader::resource::has_unknown"
        );
        assert_eq!(
            short("uma::UmaManager::located"),
            "uma::UmaManager::located"
        );
        assert_eq!(short("a::b::c::d::h0123456789abcdef"), "b::c::d");
    }

    #[test]
    fn a_call_out_is_charged_to_our_nearest_frames() {
        assert_eq!(own_frames(&[5, 120, 7, 130, 140], 100, 200, 2), [120, 130]);
        assert!(own_frames(&[5, 300], 100, 200, 2).is_empty());
    }

    /// The profiler's own walk names the callers Windows' does.
    #[cfg(windows)]
    #[test]
    fn the_walk_of_a_copied_stack_agrees_with_windows() {
        use super::{os, unwind};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;
        #[link(name = "ntdll")]
        unsafe extern "system" {
            fn RtlCaptureStackBackTrace(
                skip: u32,
                count: u32,
                out: *mut *mut std::ffi::c_void,
                hash: *mut u32,
            ) -> u16;
        }
        static STOP: AtomicBool = AtomicBool::new(false);
        #[inline(never)]
        fn deep(n: u32, tell: &mpsc::Sender<(u32, Vec<u64>)>) -> u64 {
            // A frame of its own size at every depth, some past a page.
            let mut pad = [0u8; 5000];
            pad[n as usize] = n as u8;
            std::hint::black_box(&mut pad);
            let below = if n == 0 {
                let mut at = [std::ptr::null_mut(); 62];
                let got = unsafe {
                    RtlCaptureStackBackTrace(0, 62, at.as_mut_ptr(), std::ptr::null_mut())
                };
                let frames = at[..usize::from(got)]
                    .iter()
                    .map(|&p| p as u64 - 1)
                    .collect();
                tell.send((unsafe { os::GetCurrentThreadId() }, frames))
                    .unwrap();
                while !STOP.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                0
            } else {
                deep(n - 1, tell)
            };
            below + u64::from(pad[n as usize])
        }
        let (tell, told) = mpsc::channel();
        let sampled = std::thread::spawn(move || deep(8, &tell));
        let (tid, windows) = told.recv().unwrap();
        #[repr(C, align(16))]
        struct Ctx([u8; 1232]);
        let thread = unsafe { os::OpenThread(os::THREAD_ALL, 0, tid) };
        let mut stack = vec![0u8; 96 * 1024];
        let (mut agreed, mut short_copies) = (0, 0);
        for _ in 0..40 {
            std::thread::sleep(std::time::Duration::from_millis(1));
            let mut ctx = Ctx([0; 1232]);
            ctx.0[0x30..0x34].copy_from_slice(&os::CONTEXT_FULL.to_le_bytes());
            let mut got = 0usize;
            unsafe {
                os::SuspendThread(thread);
                os::GetThreadContext(thread, ctx.0.as_mut_ptr());
                let rsp = u64::from_le_bytes(ctx.0[0x98..0xa0].try_into().unwrap());
                // Up to the stack's end, which the first page past it stops.
                for len in (4096..=stack.len()).step_by(4096) {
                    let len = len - (rsp as usize & 4095);
                    let mut n = 0;
                    os::ReadProcessMemory(
                        os::GetCurrentProcess(),
                        rsp as *const _,
                        stack.as_mut_ptr().cast(),
                        len,
                        &mut n,
                    );
                    if n == 0 {
                        break;
                    }
                    got = n;
                }
                os::ResumeThread(thread);
            }
            let ours = unwind(&ctx.0, &stack[..got]);
            // The callers of the innermost `deep`, on which both stand.
            let callers = &windows[2..];
            if ours.windows(callers.len()).any(|w| w == callers) {
                agreed += 1;
            }
            // Cut anywhere, the copy ends the walk instead of being left.
            for cut in (8..got).step_by(got / 50 + 1) {
                let part = unwind(&ctx.0, &stack[..cut]);
                assert!(ours.starts_with(&part));
                short_copies += 1;
            }
        }
        STOP.store(true, Ordering::Release);
        sampled.join().unwrap();
        assert!(agreed >= 36, "{agreed} of 40 walks agreed");
        assert!(short_copies > 400);
    }

    #[test]
    fn short_names_keep_the_last_segments() {
        assert_eq!(
            short("strata_gpu::texture::TextureCache::texture_dim::h0123456789abcdef"),
            "texture::TextureCache::texture_dim"
        );
    }
}
