//! What the changes ask of the runtime they are part of.

use std::sync::OnceLock;

/// Given once by the runtime, before [`crate::install`].
#[derive(Clone, Copy)]
pub struct Host {
    /// A line for the log.
    pub log: fn(&str),
    /// Frames shown so far.
    pub frame: fn() -> u64,
    /// The slot of the thread's TLS array that holds the title's block.
    pub tls_index: Option<u32>,
    /// A buffer of the title's that only the card uses: address and bytes.
    pub card_buffer: fn(u64, u64),
    /// The title gives back the memory at this address.
    pub buffer_gone: fn(u64),
}

static HOST: OnceLock<Host> = OnceLock::new();

pub fn set(host: Host) {
    let _ = HOST.set(host);
}

pub(crate) fn log(line: &str) {
    if let Some(host) = HOST.get() {
        (host.log)(line);
    }
}

pub(crate) fn frame() -> u64 {
    HOST.get().map_or(0, |host| (host.frame)())
}

pub(crate) fn card_buffer(at: u64, len: u64) {
    if let Some(host) = HOST.get() {
        (host.card_buffer)(at, len);
    }
}

pub(crate) fn buffer_gone(at: u64) {
    if let Some(host) = HOST.get() {
        (host.buffer_gone)(at);
    }
}

pub(crate) fn title_tls_index() -> Option<u32> {
    HOST.get().and_then(|host| host.tls_index)
}

/// The calling thread's block of the title's static TLS.
pub(crate) fn title_tls_block() -> Option<usize> {
    let index = title_tls_index()?;
    let array: usize;
    // SAFETY: the thread's TLS array pointer (TEB+0x58), a plain load.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags))
    };
    if array == 0 {
        return None;
    }
    // SAFETY: the array has a slot for every TLS index of the process.
    let block = unsafe { ((array + index as usize * 8) as *const usize).read() };
    (block != 0).then_some(block)
}

/// Whether the runtime knows which half of the frame is running.
pub(crate) fn run_phases_known() -> bool {
    false
}

pub(crate) fn enable_run_phases_tracking() {}

pub(crate) fn in_run_phases() -> bool {
    false
}

pub(crate) fn dump_stacks() {}

/// The vehicle the player sits in, for a test of the repair guard's; none here.
pub(crate) fn player_vehicle() -> Option<u64> {
    None
}

/// Puts the calling thread of ours behind the title's.
pub(crate) fn background_thread(_name: &str) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: the calling thread's own handle.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

/// Bytes at `address`, read through the kernel: `None` where there is nothing.
pub(crate) fn diagnostic_bytes<const N: usize>(address: usize) -> Option<[u8; N]> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = [0u8; N];
    let mut read = 0;
    // SAFETY: our own process and buffer; a bad address fails the call.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            bytes.as_mut_ptr().cast(),
            N,
            &mut read,
        )
    };
    (ok != 0 && read == N).then_some(bytes)
}

pub(crate) fn report_script_guard(write: bool, field: usize, program: u32, at: usize, n: u32) {
    log(&format!(
        "script guard: a script ({program:#010x}) {} field {field:#x} of no object at {at:#x}: {}, and the title goes on ({n} so far)",
        if write { "wrote" } else { "read" },
        if write { "left out" } else { "read as zero" }
    ));
}

/// The runtime's handler, for tests.
#[cfg(test)]
pub(crate) unsafe extern "system" fn handler(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    // SAFETY: the system passes valid exception pointers.
    let handled =
        unsafe { crate::recover((*info).ExceptionRecord.cast(), (*info).ContextRecord.cast()) };
    if handled { -1 } else { 0 }
}
