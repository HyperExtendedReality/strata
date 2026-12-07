//! x64 hardware debug-register (`Dr0`–`Dr3`) write watchpoints across all
//! threads (`STRATA_WATCH_DEVICE` / `STRATA_WATCH_DMA`).
//!
//! Installs write-only hardware breakpoints on the title's D3D12 device or DMA
//! list addresses and logs every writer's RIP / call-site when a `STATUS_SINGLE_STEP`
//! trap fires in the VEH handler.

use std::sync::Mutex;

/// Maximum number of x64 hardware debug registers (`Dr0`..`Dr3`).
pub const MAX_WATCH_SLOTS: usize = 4;

/// Watchpoint target category controlled by `STRATA_WATCH_DEVICE` / `STRATA_WATCH_DMA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchKind {
    Device,
    Dma,
}

/// x64 hardware watchpoint width (encoded into `DR7` `LENn` bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchSize {
    Byte1,
    Byte2,
    Byte4,
    Byte8,
}

impl WatchSize {
    /// Returns the 2-bit x64 `DR7` `LEN` encoding.
    pub const fn dr7_len_bits(self) -> u64 {
        match self {
            Self::Byte1 => 0b00,
            Self::Byte2 => 0b01,
            Self::Byte4 => 0b11,
            Self::Byte8 => 0b10,
        }
    }

    pub const fn bytes(self) -> usize {
        match self {
            Self::Byte1 => 1,
            Self::Byte2 => 2,
            Self::Byte4 => 4,
            Self::Byte8 => 8,
        }
    }
}

/// Returns whether `STRATA_WATCH_DEVICE` is enabled.
pub fn watch_device_enabled() -> bool {
    parse_watch_env(crate::envx::var("STRATA_WATCH_DEVICE").ok().as_deref())
}

/// Returns whether `STRATA_WATCH_DMA` is enabled.
pub fn watch_dma_enabled() -> bool {
    parse_watch_env(crate::envx::var("STRATA_WATCH_DMA").ok().as_deref())
}

/// Parses a watchpoint env var (`"1"` / `"true"` / `"on"`).
pub fn parse_watch_env(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim) else {
        return false;
    };
    s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
}

/// Encodes the `DR7` bitmask for a local write-only (`RW = 0b01`) hardware
/// watchpoint in `slot` (`0..4`).
pub const fn dr7_bits_for_slot(slot: u8, size: WatchSize) -> u64 {
    if slot >= MAX_WATCH_SLOTS as u8 {
        return 0;
    }
    let s = slot as u64;
    let local_enable = 1u64 << (s * 2);
    let rw_write_only = 0b01u64 << (16 + s * 4);
    let len_bits = size.dr7_len_bits() << (18 + s * 4);
    local_enable | rw_write_only | len_bits
}

/// Extracts the 4-bit mask of triggered `Dr0`..`Dr3` slots from `DR6`.
pub const fn dr6_triggered_mask(dr6: u64) -> u8 {
    (dr6 & 0x0F) as u8
}

/// One configured hardware write watchpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchSlot {
    pub kind: WatchKind,
    pub address: usize,
    pub size: WatchSize,
}

/// Process-wide table of up to 4 active hardware write watchpoints (`Dr0`–`Dr3`).
#[derive(Debug, Default)]
pub struct WatchpointTable {
    slots: [Option<WatchSlot>; MAX_WATCH_SLOTS],
}

impl WatchpointTable {
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_WATCH_SLOTS],
        }
    }

    /// Allocates a free debug-register slot (`0..4`) for `watch`.
    pub fn insert(&mut self, watch: WatchSlot) -> Option<u8> {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(watch);
                return Some(i as u8);
            }
        }
        None
    }

    /// Clears `slot` (`0..4`).
    pub fn remove(&mut self, slot: u8) -> Option<WatchSlot> {
        self.slots.get_mut(slot as usize).and_then(Option::take)
    }

    /// Computes the combined `DR7` control register value for all active slots.
    pub fn combined_dr7(&self) -> u64 {
        let mut dr7 = 0u64;
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(w) = slot {
                dr7 |= dr7_bits_for_slot(i as u8, w.size);
            }
        }
        dr7
    }

    /// Returns the `[Dr0, Dr1, Dr2, Dr3]` addresses.
    pub fn dr_addresses(&self) -> [u64; MAX_WATCH_SLOTS] {
        let mut out = [0u64; MAX_WATCH_SLOTS];
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(w) = slot {
                out[i] = w.address as u64;
            }
        }
        out
    }

    /// Formats a diagnostic log line when `DR6` indicates one or more watchpoint
    /// slots fired at `rip` on `thread_id`.
    pub fn format_trap(&self, dr6: u64, rip: u64, thread_id: u32) -> Option<String> {
        let mask = dr6_triggered_mask(dr6);
        if mask == 0 {
            return None;
        }
        let mut hits = Vec::new();
        for i in 0..MAX_WATCH_SLOTS {
            if (mask & (1 << i)) != 0
                && let Some(w) = self.slots[i]
            {
                hits.push(format!(
                    "Dr{i}({:?} @{:#x}, {}B)",
                    w.kind,
                    w.address,
                    w.size.bytes()
                ));
            }
        }
        if hits.is_empty() {
            return None;
        }
        Some(format!(
            "[strata-watch] tid={thread_id} rip={rip:#018x} hit {}",
            hits.join(", ")
        ))
    }
}

static GLOBAL_WATCHPOINTS: Mutex<WatchpointTable> = Mutex::new(WatchpointTable::new());

/// Registers a hardware write watchpoint in the global table and applies `Dr0`–`Dr3`
/// across all threads in the current process (on Windows x64).
pub fn register_watchpoint(kind: WatchKind, address: usize, size: WatchSize) -> Option<u8> {
    let (slot, addrs, dr7) = {
        let mut table = GLOBAL_WATCHPOINTS.lock().ok()?;
        let slot = table.insert(WatchSlot {
            kind,
            address,
            size,
        })?;
        (slot, table.dr_addresses(), table.combined_dr7())
    };
    apply_debug_registers_all_threads(addrs, dr7);
    Some(slot)
}

/// Logs a `STATUS_SINGLE_STEP` hardware watchpoint trap if `dr6` matches an
/// active slot in the global table.
pub fn log_trap_if_watched(dr6: u64, rip: u64, thread_id: u32) -> bool {
    let msg = GLOBAL_WATCHPOINTS
        .lock()
        .ok()
        .and_then(|t| t.format_trap(dr6, rip, thread_id));
    if let Some(line) = msg {
        eprintln!("{line}");
        return true;
    }
    false
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn apply_debug_registers_all_threads(addrs: [u64; MAX_WATCH_SLOTS], dr7: u64) {
    use std::ffi::c_void;

    const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
    const THREAD_SUSPEND_RESUME: u32 = 0x0002;
    const THREAD_GET_CONTEXT: u32 = 0x0008;
    const THREAD_SET_CONTEXT: u32 = 0x0010;
    const CONTEXT_AMD64: u32 = 0x0010_0000;
    const CONTEXT_DEBUG_REGISTERS: u32 = CONTEXT_AMD64 | 0x0000_0010;
    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;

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

    #[repr(C, align(16))]
    struct Context64 {
        _pad0: [u8; 48],
        context_flags: u32,
        mx_csr: u32,
        _segs: [u16; 6],
        eflags: u32,
        dr0: u64,
        dr1: u64,
        dr2: u64,
        dr3: u64,
        dr6: u64,
        dr7: u64,
        _rest: [u8; 1232 - 120],
    }

    #[allow(clashing_extern_declarations)]
    unsafe extern "system" {
        fn GetCurrentProcessId() -> u32;
        fn GetCurrentThreadId() -> u32;
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn Thread32First(snapshot: *mut c_void, te: *mut ThreadEntry32) -> i32;
        fn Thread32Next(snapshot: *mut c_void, te: *mut ThreadEntry32) -> i32;
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> *mut c_void;
        fn SuspendThread(thread: *mut c_void) -> u32;
        fn ResumeThread(thread: *mut c_void) -> u32;
        #[link_name = "GetThreadContext"]
        fn wp_get_thread_context(thread: *mut c_void, ctx: *mut c_void) -> i32;
        #[link_name = "SetThreadContext"]
        fn wp_set_thread_context(thread: *mut c_void, ctx: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    let pid = unsafe { GetCurrentProcessId() };
    let self_tid = unsafe { GetCurrentThreadId() };
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap.is_null() || snap == INVALID_HANDLE_VALUE {
        return;
    }

    let mut te = ThreadEntry32 {
        dw_size: std::mem::size_of::<ThreadEntry32>() as u32,
        cnt_usage: 0,
        th32_thread_id: 0,
        th32_owner_process_id: 0,
        tp_base_pri: 0,
        tp_delta_pri: 0,
        dw_flags: 0,
    };

    if unsafe { Thread32First(snap, &mut te) } != 0 {
        loop {
            if te.th32_owner_process_id == pid && te.th32_thread_id != self_tid {
                let h = unsafe {
                    OpenThread(
                        THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT,
                        0,
                        te.th32_thread_id,
                    )
                };
                if !h.is_null() {
                    if unsafe { SuspendThread(h) } != u32::MAX {
                        let mut ctx: Context64 = unsafe { std::mem::zeroed() };
                        ctx.context_flags = CONTEXT_DEBUG_REGISTERS;
                        if unsafe { wp_get_thread_context(h, (&mut ctx as *mut Context64).cast()) }
                            != 0
                        {
                            ctx.dr0 = addrs[0];
                            ctx.dr1 = addrs[1];
                            ctx.dr2 = addrs[2];
                            ctx.dr3 = addrs[3];
                            ctx.dr7 = dr7;
                            unsafe { wp_set_thread_context(h, (&ctx as *const Context64).cast()) };
                        }
                        unsafe { ResumeThread(h) };
                    }
                    unsafe { CloseHandle(h) };
                }
            }
            if unsafe { Thread32Next(snap, &mut te) } == 0 {
                break;
            }
        }
    }
    unsafe { CloseHandle(snap) };
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn apply_debug_registers_all_threads(_addrs: [u64; MAX_WATCH_SLOTS], _dr7: u64) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dr7_encoding_and_dr6_decoding_match_x64_spec() {
        // Slot 0, 8-byte write-only: L0=bit0, RW0=01 at bits 16..17, LEN0=10 at bits 18..19
        let dr7_0 = dr7_bits_for_slot(0, WatchSize::Byte8);
        assert_eq!(dr7_0, (1 << 0) | (0b01 << 16) | (0b10 << 18));

        // Slot 2, 4-byte write-only: L2=bit4, RW2=01 at bits 24..25, LEN2=11 at bits 26..27
        let dr7_2 = dr7_bits_for_slot(2, WatchSize::Byte4);
        assert_eq!(dr7_2, (1 << 4) | (0b01 << 24) | (0b11 << 26));

        assert_eq!(dr6_triggered_mask(0xFFFF_0FF5), 0b0101);
        assert!(parse_watch_env(Some("1")));
        assert!(parse_watch_env(Some("true")));
        assert!(!parse_watch_env(Some("0")));
        assert!(!parse_watch_env(None));
    }

    #[test]
    fn watchpoint_table_allocates_formats_and_removes() {
        let mut tbl = WatchpointTable::new();
        let s0 = tbl
            .insert(WatchSlot {
                kind: WatchKind::Device,
                address: 0x1000_2000,
                size: WatchSize::Byte8,
            })
            .unwrap();
        let s1 = tbl
            .insert(WatchSlot {
                kind: WatchKind::Dma,
                address: 0x2000_4000,
                size: WatchSize::Byte4,
            })
            .unwrap();
        assert_eq!(s0, 0);
        assert_eq!(s1, 1);
        assert_eq!(tbl.dr_addresses()[0], 0x1000_2000);
        assert_eq!(tbl.dr_addresses()[1], 0x2000_4000);

        let line = tbl.format_trap(0b0010, 0x1_4000_ABCD, 99).unwrap();
        assert!(line.contains("tid=99"));
        assert!(line.contains("Dr1(Dma @0x20004000, 4B)"));

        assert!(tbl.remove(0).is_some());
        assert_eq!(tbl.dr_addresses()[0], 0);
    }
}
