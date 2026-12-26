//! Named stubs for imports nothing implements yet.
//!
//! Every unresolved import gets its own 26 bytes of generated code:
//!
//! ```text
//! mov rcx, <&'static ImportSite>   ; 48 B9 imm64
//! mov rdx, [rsp]                   ; 48 8B 14 24   (the caller's return address)
//! mov rax, <on_unimplemented>      ; 48 B8 imm64
//! jmp rax                          ; FF E0
//! ```
//!
//! The jump leaves the title's return address on the stack, so the handler
//! returns straight to the caller, and a call names the exact `dll!function`
//! that bring-up has to implement next. The first call of each stub also
//! records its return address (see [`first_callers`]), so a run report can say
//! which title module called the unimplemented import, not only which import.

#[cfg(not(windows))]
use crate::no_windows::{DebugBreak, IsDebuggerPresent, SetLastError};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
    fn FlushInstructionCache(process: *mut c_void, addr: *const c_void, size: usize) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn IsDebuggerPresent() -> i32;
    fn DebugBreak();
    fn SetLastError(code: u32);
}

/// `ERROR_CALL_NOT_IMPLEMENTED`: what `GetLastError` reports after a stub ran.
const ERROR_CALL_NOT_IMPLEMENTED: u32 = 120;

const MEM_COMMIT_RESERVE: u32 = 0x3000;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const ARENA_BYTES: usize = 0x1_0000;
const STUB_SLOT: usize = 32;
const E_NOTIMPL: u64 = 0x8000_4001;

/// What an unimplemented import does when called.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum UnimplementedPolicy {
    /// Log, break into an attached debugger, then exit with a failure code. The default:
    /// carrying on usually crashes later, further from the cause.
    #[default]
    Trap = 0,
    /// Log once per import and return 0.
    ReturnZero = 1,
    /// Log once per import and return `E_NOTIMPL` (0x80004001).
    ReturnNotImpl = 2,
}

impl std::str::FromStr for UnimplementedPolicy {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "trap" => Ok(Self::Trap),
            "zero" => Ok(Self::ReturnZero),
            "notimpl" => Ok(Self::ReturnNotImpl),
            _ => Err(format!("unknown policy '{s}' (trap|zero|notimpl)")),
        }
    }
}

static POLICY: AtomicU8 = AtomicU8::new(UnimplementedPolicy::Trap as u8);

/// Held by every test that calls a stub, since the policy is process-wide.
#[cfg(test)]
pub(crate) fn policy_lock(policy: UnimplementedPolicy) -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_policy(policy);
    guard
}

pub fn set_policy(policy: UnimplementedPolicy) {
    POLICY.store(policy as u8, Ordering::Relaxed);
}

pub fn policy() -> UnimplementedPolicy {
    match POLICY.load(Ordering::Relaxed) {
        1 => UnimplementedPolicy::ReturnZero,
        2 => UnimplementedPolicy::ReturnNotImpl,
        _ => UnimplementedPolicy::Trap,
    }
}

/// One unresolved import. Leaked: lives as long as the process.
#[derive(Debug)]
pub struct ImportSite {
    pub dll: String,
    pub symbol: String,
    pub calls: AtomicU64,
    /// Return address of the first call (0 until called): where in the title
    /// the unimplemented import was reached from.
    first_caller: AtomicUsize,
}

impl ImportSite {
    /// Return address of the first call to this stub, if it was ever called.
    pub fn first_caller_address(&self) -> Option<usize> {
        match self.first_caller.load(Ordering::Relaxed) {
            0 => None,
            addr => Some(addr),
        }
    }
}

/// First call of one unresolved-import stub, for the run report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirstCaller {
    pub dll: String,
    pub symbol: String,
    pub calls: u64,
    /// Return address into the calling code.
    pub return_address: usize,
    /// `module+0xrva` of `return_address` (the bare address if no module
    /// owns it), resolved when this report is built.
    pub location: String,
}

/// Every stub called at least once with the place it was first called from,
/// in stub creation order.
pub fn first_callers() -> Vec<FirstCaller> {
    // Collect under the lock, resolve outside it: resolving takes other locks.
    let called: Vec<(String, String, u64, usize)> = {
        let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        reg.stubs
            .iter()
            .filter_map(|(_, s)| {
                let ret = s.first_caller_address()?;
                Some((
                    s.dll.clone(),
                    s.symbol.clone(),
                    s.calls.load(Ordering::Relaxed),
                    ret,
                ))
            })
            .collect()
    };
    called
        .into_iter()
        .map(|(dll, symbol, calls, return_address)| FirstCaller {
            dll,
            symbol,
            calls,
            return_address,
            location: describe_return_address(return_address),
        })
        .collect()
}

#[cfg(windows)]
fn describe_return_address(addr: usize) -> String {
    crate::crash::describe_address(addr)
}

#[cfg(not(windows))]
fn describe_return_address(addr: usize) -> String {
    format!("0x{addr:x}")
}

struct Arena {
    page: usize,
    used: usize,
}

struct Registry {
    arena: Option<Arena>,
    /// `(stub address, site)` for every stub made.
    stubs: Vec<(usize, &'static ImportSite)>,
}

fn registry() -> &'static Mutex<Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| {
        Mutex::new(Registry {
            arena: None,
            stubs: Vec::new(),
        })
    })
}

extern "system" fn on_unimplemented(site: &'static ImportSite, return_address: usize) -> u64 {
    crate::thunks::note_unimplemented_call();
    // First caller wins; recorded before any policy can exit the process.
    let _ =
        site.first_caller
            .compare_exchange(0, return_address, Ordering::Relaxed, Ordering::Relaxed);
    let previous = site.calls.fetch_add(1, Ordering::Relaxed);
    let (dll, symbol) = (&site.dll, &site.symbol);
    match policy() {
        UnimplementedPolicy::ReturnZero | UnimplementedPolicy::ReturnNotImpl => {
            if previous == 0 {
                let text = format!("unimplemented import {dll}!{symbol} called (not performed)");
                eprintln!("[strata] {text}");
                crate::crash::log_line(&text);
            }
            // The call did not happen: a caller that checks `GetLastError`
            // after a FALSE/NULL return learns why rather than reading a
            // stale code. (A zero return is still success to an HRESULT
            // caller; `ReturnNotImpl` is the policy that reports failure.)
            // SAFETY: no preconditions.
            unsafe { SetLastError(ERROR_CALL_NOT_IMPLEMENTED) };
            if policy() == UnimplementedPolicy::ReturnZero {
                0
            } else {
                E_NOTIMPL
            }
        }
        UnimplementedPolicy::Trap => {
            let text = format!("unimplemented import {dll}!{symbol} called");
            eprintln!("[strata] {text}");
            crate::crash::log_line(&text);
            // SAFETY: plain Win32 calls without preconditions.
            unsafe {
                if IsDebuggerPresent() != 0 {
                    DebugBreak();
                }
            }
            crate::crash::flush_log(std::time::Duration::from_secs(2));
            std::process::exit(1);
        }
    }
}

fn encode_stub(site: usize, handler: usize) -> [u8; 26] {
    let mut code = [0u8; 26];
    code[0..2].copy_from_slice(&[0x48, 0xB9]);
    code[2..10].copy_from_slice(&(site as u64).to_le_bytes());
    code[10..14].copy_from_slice(&[0x48, 0x8B, 0x14, 0x24]);
    code[14..16].copy_from_slice(&[0x48, 0xB8]);
    code[16..24].copy_from_slice(&(handler as u64).to_le_bytes());
    code[24..26].copy_from_slice(&[0xFF, 0xE0]);
    code
}

/// Titles do not run here: none is needed.
#[cfg(not(windows))]
pub fn stub_for(_dll: &str, _symbol: &str) -> Option<usize> {
    None
}

/// Makes (or reuses) the stub for `dll!symbol` and returns its address.
#[cfg(windows)]
pub fn stub_for(dll: &str, symbol: &str) -> Option<usize> {
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(addr, _)) = reg
        .stubs
        .iter()
        .find(|(_, s)| s.dll.eq_ignore_ascii_case(dll) && s.symbol == symbol)
    {
        return Some(addr);
    }
    if reg
        .arena
        .as_ref()
        .is_none_or(|a| a.used + STUB_SLOT > ARENA_BYTES)
    {
        // Executable *and* writable for the arena's life: stubs are appended
        // while other threads may be calling stubs on the same page, so the page
        // must never lose execute permission (toggling it per stub made a
        // concurrent call fault). Only unwritten slots are ever written.
        // SAFETY: a fresh allocation.
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                ARENA_BYTES,
                MEM_COMMIT_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        if page.is_null() {
            return None;
        }
        record_code_arena(page as usize, ARENA_BYTES);
        reg.arena = Some(Arena {
            page: page as usize,
            used: 0,
        });
    }
    let arena = reg.arena.as_mut()?;
    let addr = arena.page + arena.used;
    arena.used += STUB_SLOT;

    let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
        dll: dll.to_owned(),
        symbol: symbol.to_owned(),
        calls: AtomicU64::new(0),
        first_caller: AtomicUsize::new(0),
    }));
    let code = encode_stub(
        site as *const ImportSite as usize,
        on_unimplemented as *const () as usize,
    );
    // SAFETY: `addr..addr+32` lies inside our RWX arena page and is an unused
    // slot: nothing can call it before it is returned below.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), addr as *mut u8, code.len());
        FlushInstructionCache(GetCurrentProcess(), addr as *const c_void, STUB_SLOT);
    }
    reg.stubs.push((addr, site));
    Some(addr)
}

/// Dedicated list of every allocated RWX stub code arena `(base, len)`.
/// Kept separate from `registry()` so crash stack walks can query it with
/// `try_lock()` without deadlocking against a faulting stub registration.
fn code_arenas() -> &'static Mutex<Vec<(usize, usize)>> {
    static ARENAS: OnceLock<Mutex<Vec<(usize, usize)>>> = OnceLock::new();
    ARENAS.get_or_init(|| Mutex::new(Vec::new()))
}

#[cfg(windows)]
fn record_code_arena(base: usize, len: usize) {
    if let Ok(mut arenas) = code_arenas().lock() {
        arenas.push((base, len));
    }
}

/// Returns `true` if `addr` lies anywhere inside a generated stub code arena
/// (including mid-stub PCs). Uses `try_lock` so crash unwinders never deadlock.
pub fn in_code_arena(addr: usize) -> bool {
    let Ok(arenas) = code_arenas().try_lock() else {
        return false;
    };
    arenas
        .iter()
        .any(|&(base, len)| addr >= base && addr < base.saturating_add(len))
}

/// The site behind a stub address, if it is one.
pub fn site_of(addr: usize) -> Option<&'static ImportSite> {
    let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    reg.stubs.iter().find(|(a, _)| *a == addr).map(|(_, s)| *s)
}

/// Every stub made so far, called or not: `(dll, symbol, calls)`. Each is an
/// import bound to something that does not perform it.
pub fn stub_inventory() -> Vec<(String, String, u64)> {
    let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    reg.stubs
        .iter()
        .map(|(_, s)| {
            (
                s.dll.clone(),
                s.symbol.clone(),
                s.calls.load(Ordering::Relaxed),
            )
        })
        .collect()
}

/// Every stub that was called at least once: `(dll, symbol, calls)`.
pub fn called_stubs() -> Vec<(String, String, u64)> {
    let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    reg.stubs
        .iter()
        .filter_map(|(_, s)| {
            let n = s.calls.load(Ordering::Relaxed);
            (n > 0).then(|| (s.dll.clone(), s.symbol.clone(), n))
        })
        .collect()
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn stubs_are_per_import_and_name_their_site() {
        let a = stub_for("kernelx.dll", "StrataTestStubA").unwrap();
        let b = stub_for("kernelx.dll", "StrataTestStubB").unwrap();
        assert_ne!(a, b);
        assert_eq!(stub_for("KERNELX.DLL", "StrataTestStubA"), Some(a));
        assert_eq!(site_of(b).unwrap().symbol, "StrataTestStubB");
    }

    #[test]
    fn a_called_stub_counts_and_returns_per_policy() {
        let _policy = policy_lock(UnimplementedPolicy::ReturnNotImpl);
        let addr = stub_for("xstore.dll", "StrataTestStubCall").unwrap();
        let f: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(addr) };
        unsafe { SetLastError(0) };
        assert_eq!(f(1, 2), E_NOTIMPL);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(ERROR_CALL_NOT_IMPLEMENTED as i32)
        );
        assert!(
            stub_inventory()
                .iter()
                .any(|(d, s, _)| d == "xstore.dll" && s == "StrataTestStubCall")
        );
        set_policy(UnimplementedPolicy::ReturnZero);
        assert_eq!(f(1, 2), 0);
        assert_eq!(site_of(addr).unwrap().calls.load(Ordering::Relaxed), 2);
        assert!(
            called_stubs()
                .iter()
                .any(|(_, s, n)| s == "StrataTestStubCall" && *n == 2)
        );
    }

    #[test]
    fn trap_reports_import_and_exits_without_breakpoint() {
        const CHILD: &str = "STRATA_TEST_UNIMPLEMENTED_TRAP_CHILD";
        if crate::envx::var_os(CHILD).is_some() {
            set_policy(UnimplementedPolicy::Trap);
            let addr = stub_for("example.dll", "MissingExample").unwrap();
            let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(addr) };
            f();
            panic!("trap returned");
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "stubs::tests::trap_reports_import_and_exits_without_breakpoint",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("unimplemented import example.dll!MissingExample called")
        );
    }

    #[test]
    fn stub_encoding_passes_site_and_return_address() {
        let code = encode_stub(0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00u64 as usize);
        assert_eq!(&code[0..2], &[0x48, 0xB9]);
        assert_eq!(&code[2..10], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&code[10..14], &[0x48, 0x8B, 0x14, 0x24]); // mov rdx, [rsp]
        assert_eq!(&code[24..], &[0xFF, 0xE0]);
        assert!(code.len() <= STUB_SLOT);
    }

    #[test]
    fn first_caller_is_recorded_once_with_its_module() {
        let _policy = policy_lock(UnimplementedPolicy::ReturnZero);
        let addr = stub_for("firstcall.dll", "StrataFirstCaller").unwrap();
        let site = site_of(addr).unwrap();
        assert_eq!(site.first_caller_address(), None);
        assert!(
            !first_callers()
                .iter()
                .any(|c| c.symbol == "StrataFirstCaller")
        );
        let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(addr) };
        f();
        let first = site.first_caller_address().expect("recorded");
        f();
        f();
        assert_eq!(site.first_caller_address(), Some(first));
        let report = first_callers()
            .into_iter()
            .find(|c| c.symbol == "StrataFirstCaller")
            .expect("in the report");
        assert_eq!((report.calls, report.return_address), (3, first));
        // The return address is inside this test binary, so it resolves to a module.
        assert!(report.location.contains("+0x"), "{}", report.location);
    }

    #[test]
    fn policy_parses_from_cli_words() {
        assert_eq!("zero".parse(), Ok(UnimplementedPolicy::ReturnZero));
        assert!("loud".parse::<UnimplementedPolicy>().is_err());
    }

    #[test]
    fn creating_stubs_never_makes_an_existing_stub_unexecutable() {
        let _policy = policy_lock(UnimplementedPolicy::ReturnZero);
        let first = stub_for("race.dll", "StrataRaceFirst").unwrap();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (runs, running) = std::sync::mpsc::channel();
        let caller = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(first) };
                let mut calls = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    assert_eq!(f(), 0);
                    calls += 1;
                    if calls == 1 {
                        runs.send(()).unwrap();
                    }
                }
                calls
            })
        };
        // (On a busy machine it may start only after the loop below.)
        running.recv().unwrap();
        for i in 0..400 {
            assert!(stub_for("race.dll", &format!("StrataRace{i}")).is_some());
        }
        stop.store(true, Ordering::Relaxed);
        assert!(caller.join().unwrap() > 0);
    }
}
