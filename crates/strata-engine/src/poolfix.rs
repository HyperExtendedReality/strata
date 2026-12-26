// SPDX-License-Identifier: GPL-3.0-or-later
//! Boot-time expansion of the title's 48-byte render record pool
//! (`g_heap_events_pool` in GPU slab R3) and 32-byte GPU record pool
//! (`DAT_148f23608[9]`, stride 32, hash `0x037D22C8` in GPU slab R4).
//!
//! Fixes repeatable `0xC0000005` write `+0x10` crashes at `title+0x4F3FC13`
//! (`FUN_144f3fad0` dereferencing NULL after hitting the `0x1FFFF` empty
//! free-list sentinel when all 20,000 stock 48-byte render records or the
//! 32-byte GPU record pool are simultaneously live near dense NPC scenes).
//!
//! Configuration (`STRATA_RECORD_POOL`):
//! - Unset / `1` / `on` / `true` / `auto`: enabled (default). Grows the 48-byte
//!   render record pool to 40,000 entries (2x stock, matching the 40,000-slot
//!   per-frame BSS deferred-free ring at `title+0x8F71F58`) and grows the
//!   32-byte GPU record pool (`pool[9]`, cap 40,000).
//! - `0` / `off` / `false` / `no`: disabled (leave stock capacities untouched).
//! - Explicit integer (e.g. `32000`): target count for both pools, clamped to
//!   `20_000..=40_000` (bounded by the 40,000-slot static BSS per-frame
//!   deferred-free ring, as well as strictly below `u16::MAX`, `0x1FFFF`, and
//!   `0x600000 / 48` checked in `FUN_140cc0f80`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::sites::Function;

/// The local pool tables all describe retail 1.0.2.1. Check the full
/// hash even if `sites` later adds more supported titles.
pub(crate) mod image {
    use crate::sites::Function;
    use std::ffi::c_void;

    pub const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn ReadProcessMemory(
            process: *mut c_void,
            src: *const c_void,
            dst: *mut c_void,
            len: usize,
            copied: *mut usize,
        ) -> i32;
    }

    // Let Windows check the source, including when an optional sampler
    // races shutdown. Never accept a short read.
    pub fn read(address: usize, bytes: &mut [u8]) -> bool {
        if address == 0 || address.checked_add(bytes.len()).is_none() {
            return false;
        }
        let mut copied = 0;
        // SAFETY: bytes is writable for the requested length.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const _,
                bytes.as_mut_ptr().cast(),
                bytes.len(),
                &mut copied,
            )
        };
        ok != 0 && copied == bytes.len()
    }

    pub fn matches(base: usize, rva: usize, expected: &[u8]) -> bool {
        let Some(addr) = base.checked_add(rva) else {
            return false;
        };
        let mut got = vec![0; expected.len()];
        base != 0 && !expected.is_empty() && read(addr, &mut got) && got == expected
    }

    pub fn verify_entries(base: usize, entries: &[Function]) -> bool {
        for f in entries {
            if !matches(base, f.rva, f.entry) {
                crate::log::warn!(
                    "pool hook: unreadable or unexpected bytes at title+{:#x}, skipping group",
                    f.rva
                );
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
struct RecordPools {
    /// `FUN_145c5ff00() -> u64`: allocates GPU slabs R3 and R4 from the u64 byte
    /// sizes stored at `r3_slab_size` and `r4_slab_size`.
    gpu_slabs_init: Function,
    r3_slab_size: usize,
    r4_slab_size: usize,
    /// `FUN_140cc8170(cfg, r4_bytes, param_3)`: slices R3/R4; reads the 48-byte
    /// render record pool count `u32` at `cfg + record48_count_offset`.
    frameheap_layout_init: Function,
    record48_count_offset: usize,
    /// `FUN_1450cef10(pool_idx: u32) -> u32`: returns the configured entry count
    /// for each of the 24 GPU sub-pools (used by R4 sizing, `atMemoryPool` setup,
    /// and graphics/compute SRV binding).
    gpupool_count_lookup: Function,
    /// Index of the 32-byte GPU record pool in `DAT_146500890[0..24]` (stride 32).
    record32_pool_index: u32,
}

const TABLE: RecordPools = RecordPools {
    // `push r15, r14, rsi, rdi, rbx; sub rsp, 40h` (0x5C5FF00).
    gpu_slabs_init: Function {
        rva: 0x5C5_FF00,
        entry: &[
            0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40,
        ],
        rip_relative: &[],
    },
    r3_slab_size: 0xA94_3918,
    r4_slab_size: 0xA94_3920,
    // `push r15, r14, r13, r12, rsi, rdi, rbp, rbx` (0x0CC8170).
    frameheap_layout_init: Function {
        rva: 0x0CC_8170,
        entry: &[
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
        ],
        rip_relative: &[],
    },
    record48_count_offset: 0x18,
    // `mov rax, [rip + 0x5AEFFD9]` (`g_gameconfig_pools`, 0x50CEF10).
    gpupool_count_lookup: Function {
        rva: 0x50C_EF10,
        entry: &[0x48, 0x8B, 0x05, 0xD9, 0xFF, 0xAE, 0x05],
        rip_relative: &[3],
    },
    record32_pool_index: 9,
};

/// Extra bytes added to GPU slabs R3 and R4 before `FUN_145c5ff00` allocates
/// them (4 MiB each, rounded to 64 KiB by the title).
const R3_EXTRA_BYTES: u64 = 4 * 1024 * 1024;
const R4_EXTRA_BYTES: u64 = 4 * 1024 * 1024;
/// Alignment and safety headroom reserved inside each extra slab allocation.
const SLAB_HEADROOM_BYTES: u64 = 1024 * 1024;

const RECORD48_STRIDE: u64 = 48;
const RECORD32_STRIDE: u64 = 32;

/// Stock 48-byte record pool count (20,000); we never shrink below stock.
const MIN_RECORD_COUNT: u32 = 20_000;
/// Default expanded count: 2x stock and equal to the 40,000-slot static BSS
/// per-frame deferred-free ring capacity (`0x27108 = 40_000 * 4 + 8`).
const DEFAULT_RECORD_COUNT: u32 = 40_000;
/// Hard ceiling matching the 40,000-slot static BSS per-frame deferred-free
/// ring (strictly below `u16::MAX`, `0x1FFFF` sentinel, and `0x60_0000 / 48`).
const MAX_RECORD_COUNT: u32 = 40_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolConfig {
    Default,
    Explicit(u32),
}

struct At {
    rp: RecordPools,
    base: usize,
    cfg: PoolConfig,
}

static AT: OnceLock<At> = OnceLock::new();
static SLABS_GROWN: AtomicBool = AtomicBool::new(false);
static LOGGED_RECORD32: AtomicBool = AtomicBool::new(false);

static ORIG_GPU_SLABS_INIT: AtomicUsize = AtomicUsize::new(0);
static ORIG_FRAMEHEAP_LAYOUT_INIT: AtomicUsize = AtomicUsize::new(0);
static ORIG_GPUPOOL_COUNT_LOOKUP: AtomicUsize = AtomicUsize::new(0);

/// Parses `STRATA_RECORD_POOL`: unset/`1`/`on`/`true`/`auto` -> `Default`,
/// `0`/`off`/`false`/`no` -> `None`, integer -> clamped `Explicit(n)`.
fn parse_config(value: Option<&str>) -> Result<Option<PoolConfig>, String> {
    let Some(raw) = value else {
        return Ok(Some(PoolConfig::Default));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Some(PoolConfig::Default));
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Ok(None),
        "1" | "on" | "true" | "auto" | "yes" => Ok(Some(PoolConfig::Default)),
        _ => match trimmed.parse::<u32>() {
            Ok(0) => Ok(None),
            Ok(n) => Ok(Some(PoolConfig::Explicit(
                n.clamp(MIN_RECORD_COUNT, MAX_RECORD_COUNT),
            ))),
            Err(_) => Err(format!("invalid STRATA_RECORD_POOL={raw:?}")),
        },
    }
}

/// Computes a safe grown count strictly bounded by `MAX_RECORD_COUNT` and the
/// extra slab bytes available for `stride`-byte entries. Never shrinks `stock`
/// and leaves `stock == 0` untouched.
fn bounded_target(stock: u32, desired: u32, stride: u64, extra_slab_bytes: u64) -> u32 {
    if stock == 0 {
        return 0;
    }
    let usable = extra_slab_bytes.saturating_sub(SLAB_HEADROOM_BYTES);
    let max_delta = (usable / stride).min(u64::from(u32::MAX)) as u32;
    let budget_cap = stock.saturating_add(max_delta).min(MAX_RECORD_COUNT);
    desired.min(budget_cap).max(stock)
}

fn record48_target_count(stock: u32, cfg: PoolConfig) -> u32 {
    let desired = match cfg {
        PoolConfig::Default => DEFAULT_RECORD_COUNT,
        PoolConfig::Explicit(n) => n,
    };
    bounded_target(stock, desired, RECORD48_STRIDE, R3_EXTRA_BYTES)
}

fn record32_target_count(stock: u32, cfg: PoolConfig) -> u32 {
    let desired = match cfg {
        PoolConfig::Default => DEFAULT_RECORD_COUNT,
        PoolConfig::Explicit(n) => n,
    };
    bounded_target(stock, desired, RECORD32_STRIDE, R4_EXTRA_BYTES)
}

/// Hook 1 (`0x5C5FF00`): expands the R3 and R4 slab sizes by +4 MiB each before
/// the title allocates its unified GPU slabs. If allocation fails on a tight-RAM
/// host, restores the original sizes, leaves `SLABS_GROWN = false`, and retries.
extern "system" fn hook_gpu_slabs_init() -> u64 {
    let orig: extern "system" fn() -> u64 =
        unsafe { std::mem::transmute(ORIG_GPU_SLABS_INIT.load(Ordering::Acquire)) };
    let Some(t) = AT.get() else { return orig() };
    let r3_ptr = (t.base + t.rp.r3_slab_size) as *mut u64;
    let r4_ptr = (t.base + t.rp.r4_slab_size) as *mut u64;

    // SAFETY: these are the title's two slab globals, used only during boot.
    unsafe { init_slabs(r3_ptr, r4_ptr, &SLABS_GROWN, || orig()) }
}

/// # Safety
/// Both pointers are writable u64 slab sizes under exclusive boot-time access.
/// On failure the allocator must have released its partial allocation.
unsafe fn init_slabs(
    r3_ptr: *mut u64,
    r4_ptr: *mut u64,
    grown: &AtomicBool,
    mut orig: impl FnMut() -> u64,
) -> u64 {
    grown.store(false, Ordering::Release);
    let (old_r3, old_r4) = unsafe { (r3_ptr.read_unaligned(), r4_ptr.read_unaligned()) };
    if old_r3 == 0 || old_r4 == 0 {
        return orig();
    }

    let (Some(new_r3), Some(new_r4)) = (
        old_r3.checked_add(R3_EXTRA_BYTES),
        old_r4.checked_add(R4_EXTRA_BYTES),
    ) else {
        crate::log::warn!("poolfix: slab size overflow, retaining stock sizes");
        return orig();
    };
    unsafe {
        r3_ptr.write_unaligned(new_r3);
        r4_ptr.write_unaligned(new_r4);
    }

    let ret = orig();
    if (ret as u8) != 0 {
        grown.store(true, Ordering::Release);
        crate::log::info!(
            "poolfix: grew GPU slabs R3 {} -> {} MiB, R4 {} -> {} MiB",
            old_r3 >> 20,
            new_r3 >> 20,
            old_r4 >> 20,
            new_r4 >> 20
        );
        return ret;
    }

    // `FUN_145c5ff00` already tore down and zeroed its partial allocation via
    // `FUN_142481c30`; restore stock slab sizes and retry cleanly.
    unsafe {
        r3_ptr.write_unaligned(old_r3);
        r4_ptr.write_unaligned(old_r4);
    }
    crate::log::warn!(
        "poolfix: expanded R3/R4 slab allocation failed; retrying with stock slab sizes"
    );
    orig()
}

/// Hook 2 (`0x0CC8170`): deepens the 48-byte render record pool count inside the
/// stack config block passed by `FUN_140cba630` before `FUN_140cc8170` slices R3
/// and sets `DAT_1477ae300`.
extern "system" fn hook_frameheap_layout_init(cfg_ptr: usize, r4_bytes: usize, param_3: i32) {
    let orig: extern "system" fn(usize, usize, i32) =
        unsafe { std::mem::transmute(ORIG_FRAMEHEAP_LAYOUT_INIT.load(Ordering::Acquire)) };

    let Some(t) = AT.get() else {
        return orig(cfg_ptr, r4_bytes, param_3);
    };
    if SLABS_GROWN.load(Ordering::Acquire) && cfg_ptr != 0 {
        let count_ptr = (cfg_ptr + t.rp.record48_count_offset) as *mut u32;
        // SAFETY: `cfg_ptr` is the live stack config block built by `FUN_140cba630`;
        // `+0x18` is the u32 48-byte render record pool entry count.
        let old_n = unsafe { count_ptr.read_unaligned() };
        let new_n = record48_target_count(old_n, t.cfg);
        if new_n > old_n {
            unsafe { count_ptr.write_unaligned(new_n) };
            let extra_kib = (u64::from(new_n - old_n) * RECORD48_STRIDE) >> 10;
            crate::log::info!(
                "poolfix: 48-byte render record pool {old_n} -> {new_n} (+{extra_kib} KiB in R3)"
            );
        }
    }

    orig(cfg_ptr, r4_bytes, param_3);
}

/// Hook 3 (`0x50CEF10`): deepens the 32-byte GPU record pool (`pool[9]`) across
/// all four title consumers (R4 sizing, `atMemoryPool` setup, and gfx/compute
/// SRV binds).
extern "system" fn hook_gpupool_count_lookup(pool_idx: u32) -> u32 {
    let orig: extern "system" fn(u32) -> u32 =
        unsafe { std::mem::transmute(ORIG_GPUPOOL_COUNT_LOOKUP.load(Ordering::Acquire)) };
    let stock = orig(pool_idx);

    let Some(t) = AT.get() else { return stock };
    if pool_idx == t.rp.record32_pool_index && SLABS_GROWN.load(Ordering::Acquire) {
        let grown = record32_target_count(stock, t.cfg);
        if grown > stock && !LOGGED_RECORD32.swap(true, Ordering::AcqRel) {
            let extra_kib = (u64::from(grown - stock) * RECORD32_STRIDE) >> 10;
            crate::log::info!(
                "poolfix: 32-byte GPU record pool[{pool_idx}] {stock} -> {grown} (+{extra_kib} KiB in R4)"
            );
        }
        return grown;
    }

    stock
}

/// Record the exact jumps we placed. A rollback must never overwrite
/// someone else's code or clear a trampoline still reachable by a hook.
/// Until the whole group succeeds, the hooks just forward to the title.
fn install_all_atomic(
    base: usize,
    detours: &[(&str, Function, usize, &AtomicUsize); 3],
    mut apply: impl FnMut(usize, &[u8], &[usize], usize, &AtomicUsize) -> Result<Vec<u8>, String>,
    mut restore: impl FnMut(usize, &[u8], &[u8]) -> Result<(), String>,
) -> Result<usize, String> {
    let mut placed = Vec::with_capacity(detours.len());
    for &(name, f, hook, original) in detours {
        let addr = base + f.rva;
        match apply(addr, f.entry, f.rip_relative, hook, original) {
            Ok(jump) => placed.push((addr, f.entry, original, jump)),
            Err(e) => {
                original.store(0, Ordering::Release);
                for (target, entry, trampoline, jump) in placed.into_iter().rev() {
                    match restore(target, &jump, entry) {
                        Ok(()) => trampoline.store(0, Ordering::Release),
                        Err(e) => {
                            crate::log::error!("poolfix: rollback at {target:#x} failed: {e}")
                        }
                    }
                }
                return Err(format!("{name} at title+{:#x} not detoured: {e}", f.rva));
            }
        }
    }
    Ok(placed.len())
}

/// Installs the render record pool and 32-byte GPU record pool expansion hooks
/// before title code runs.
#[allow(dead_code)]
pub fn install(blake3_hex: &str, base: usize) {
    let raw = std::env::var("STRATA_RECORD_POOL").ok();
    let cfg = match parse_config(raw.as_deref()) {
        Ok(Some(c)) => c,
        Ok(None) => {
            crate::log::info!("poolfix: disabled (STRATA_RECORD_POOL=0/off)");
            return;
        }
        Err(why) => {
            crate::log::warn!("poolfix: {why}; using default expansion");
            PoolConfig::Default
        }
    };

    if !blake3_hex.eq_ignore_ascii_case(image::BUILD) || AT.get().is_some() {
        crate::log::warn!("poolfix: unsupported build or already installed");
        return;
    }
    let rp = TABLE;
    if !image::verify_entries(
        base,
        &[
            rp.gpu_slabs_init,
            rp.frameheap_layout_init,
            rp.gpupool_count_lookup,
        ],
    ) {
        return;
    }
    if !image::read(base.saturating_add(rp.r3_slab_size), &mut [0; 16]) {
        crate::log::warn!("poolfix: slab sizes unavailable");
        return;
    }

    let detours: [(&str, Function, usize, &AtomicUsize); 3] = [
        (
            "gpu_slabs_init",
            rp.gpu_slabs_init,
            hook_gpu_slabs_init as *const () as usize,
            &ORIG_GPU_SLABS_INIT,
        ),
        (
            "frameheap_layout_init",
            rp.frameheap_layout_init,
            hook_frameheap_layout_init as *const () as usize,
            &ORIG_FRAMEHEAP_LAYOUT_INIT,
        ),
        (
            "gpupool_count_lookup",
            rp.gpupool_count_lookup,
            hook_gpupool_count_lookup as *const () as usize,
            &ORIG_GPUPOOL_COUNT_LOOKUP,
        ),
    ];

    match install_all_atomic(
        base,
        &detours,
        |addr, entry, rip_rel, hook, orig| {
            // SAFETY: all 3 sites verified above before any title thread runs.
            unsafe { crate::detour::detour(addr, entry, rip_rel, hook, orig) }
                .map_err(|e| e.to_string())?;
            // SAFETY: still in single-threaded setup, immediately after the write.
            Ok(unsafe { std::slice::from_raw_parts(addr as *const u8, entry.len()) }.to_vec())
        },
        |addr, jump, orig| {
            unsafe { crate::detour::patch(addr, jump, orig) }.map_err(|e| e.to_string())
        },
    ) {
        Ok(placed) => {
            let _ = AT.set(At { rp, base, cfg });
            crate::log::info!(
                "poolfix: record48 + 32-byte GPU pool expansion installed ({placed}/3 hooks)"
            );
        }
        Err(why) => {
            crate::log::warn!("poolfix: {why}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_changed_byte_in_any_entry_rejects_the_whole_group() {
        let mut entries = [
            TABLE.gpu_slabs_init,
            TABLE.frameheap_layout_init,
            TABLE.gpupool_count_lookup,
        ];
        let mut code = Vec::new();
        for f in &mut entries {
            f.rva = code.len();
            code.extend_from_slice(f.entry);
        }
        let base = code.as_ptr() as usize;
        assert!(image::verify_entries(base, &entries));
        for i in 0..code.len() {
            code[i] ^= 1;
            assert!(!image::verify_entries(base, &entries));
            code[i] ^= 1;
        }
        assert!(!image::verify_entries(0, &entries));
        assert!(!image::verify_entries(usize::MAX, &entries));
        assert!(!image::matches(1, 0, &[0]));
    }

    #[test]
    fn allocation_failure_restores_both_sizes_before_retrying_at_stock() {
        let (mut r3, mut r4) = (100u64, 200u64);
        let (a, b) = (&raw mut r3, &raw mut r4);
        let grown = AtomicBool::new(false);
        let mut attempts = Vec::new();
        // SAFETY: local sizes, read by the simulated allocator between writes.
        let result = unsafe {
            init_slabs(a, b, &grown, || {
                attempts.push((a.read(), b.read()));
                // Only the low byte of the title's return indicates success.
                if attempts.len() == 1 { 0x100 } else { 0x101 }
            })
        };
        assert_eq!(result, 0x101);
        assert_eq!(
            attempts,
            [(100 + R3_EXTRA_BYTES, 200 + R4_EXTRA_BYTES), (100, 200)]
        );
        assert!(!grown.load(Ordering::Acquire));
        assert_eq!(unsafe { init_slabs(a, b, &grown, || 1) }, 1);
        assert!(grown.load(Ordering::Acquire));
        assert_eq!((r3, r4), attempts[0]);
    }

    #[test]
    fn slab_headroom_limits_growth_to_complete_records() {
        assert_eq!(bounded_target(10, 30, 48, SLAB_HEADROOM_BYTES + 95), 11);
        assert_eq!(bounded_target(10, 30, 32, SLAB_HEADROOM_BYTES - 1), 10);
        assert_eq!(bounded_target(u32::MAX, 30, 32, u64::MAX), u32::MAX);
    }

    #[test]
    fn env_config_parses_default_disable_and_clamped_explicit() {
        assert_eq!(parse_config(None), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("1")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("auto")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("0")), Ok(None));
        assert_eq!(parse_config(Some("off")), Ok(None));
        assert_eq!(parse_config(Some("FALSE")), Ok(None));
        assert_eq!(
            parse_config(Some("32000")),
            Ok(Some(PoolConfig::Explicit(32_000)))
        );
        assert_eq!(
            parse_config(Some("50000")),
            Ok(Some(PoolConfig::Explicit(40_000)))
        );
        assert_eq!(
            parse_config(Some("500")),
            Ok(Some(PoolConfig::Explicit(MIN_RECORD_COUNT)))
        );
        assert_eq!(
            parse_config(Some("999999")),
            Ok(Some(PoolConfig::Explicit(MAX_RECORD_COUNT)))
        );
        assert!(parse_config(Some("bogus")).is_err());
    }

    #[test]
    fn targets_respect_u16_sentinel_and_slab_budgets() {
        // Hard invariants from the target title image:
        // 1. Sub-pool indices stored in u16 by gpupool_record48_rebuild_q (< 65,535).
        assert!(MAX_RECORD_COUNT < u32::from(u16::MAX));
        // 2. Free-list empty sentinel is 0x1FFFF.
        assert!(MAX_RECORD_COUNT < 0x1_FFFF);
        // 3. FUN_140cc0f80 checks byte_size < 0x60_0000 for g_heap_events_pool.
        assert!(u64::from(MAX_RECORD_COUNT) * RECORD48_STRIDE < 0x60_0000);

        // Zero stock stays zero.
        assert_eq!(record48_target_count(0, PoolConfig::Default), 0);
        assert_eq!(record32_target_count(0, PoolConfig::Default), 0);

        // Default expansion grows 20,000 -> 40,000 (matching the 40,000-slot BSS free ring).
        assert_eq!(MAX_RECORD_COUNT, 40_000);
        assert_eq!(record48_target_count(20_000, PoolConfig::Default), 40_000);
        assert_eq!(record32_target_count(20_000, PoolConfig::Default), 40_000);
        // Cap stays strictly at 40,000 (matching the 40,000-slot per-frame deferred-free ring).
        assert_eq!(record32_target_count(40_000, PoolConfig::Default), 40_000);
        // Never shrinks if stock already exceeds target.
        assert_eq!(record48_target_count(50_000, PoolConfig::Default), 50_000);
        // Explicit counts above 40,000 clamp to 40,000 and fit inside the 4 MiB R3/R4 slab growth budget.
        let r48 = record48_target_count(20_000, PoolConfig::Explicit(60_000));
        assert_eq!(r48, 40_000);
        assert!(u64::from(r48 - 20_000) * RECORD48_STRIDE <= R3_EXTRA_BYTES - SLAB_HEADROOM_BYTES);
        let r32 = record32_target_count(16_384, PoolConfig::Explicit(65_000));
        assert_eq!(r32, 40_000);
        assert!(u64::from(r32 - 16_384) * RECORD32_STRIDE <= R4_EXTRA_BYTES - SLAB_HEADROOM_BYTES);
    }

    #[test]
    fn partial_detour_failure_rolls_back_all_three_sites() {
        let rp = TABLE;
        let origs: [AtomicUsize; 3] = std::array::from_fn(|_| AtomicUsize::new(0));
        let detours = [
            ("gpu_slabs_init", rp.gpu_slabs_init, 1, &origs[0]),
            (
                "frameheap_layout_init",
                rp.frameheap_layout_init,
                2,
                &origs[1],
            ),
            (
                "gpupool_count_lookup",
                rp.gpupool_count_lookup,
                3,
                &origs[2],
            ),
        ];
        let patched: std::cell::RefCell<std::collections::BTreeMap<usize, Vec<u8>>> =
            std::cell::RefCell::new(std::collections::BTreeMap::new());
        let mut calls = 0usize;
        let res = install_all_atomic(
            0x2000_0000,
            &detours,
            |addr, entry, _rip, _hook, orig| {
                calls += 1;
                if calls == 3 {
                    return Err("injected failure on detour #3".to_owned());
                }
                patched.borrow_mut().insert(addr, vec![0xE9; entry.len()]);
                orig.store(0xBEEF_0000 + calls, Ordering::Release);
                Ok(vec![0xE9; entry.len()])
            },
            |addr, jump, orig_bytes| {
                assert_eq!(patched.borrow()[&addr], jump);
                patched.borrow_mut().insert(addr, orig_bytes.to_vec());
                Ok(())
            },
        );
        assert!(res.is_err());
        assert!(AT.get().is_none());
        let patched = patched.borrow();
        assert_eq!(
            patched
                .get(&(0x2000_0000 + rp.gpu_slabs_init.rva))
                .map(Vec::as_slice),
            Some(rp.gpu_slabs_init.entry)
        );
        assert_eq!(
            patched
                .get(&(0x2000_0000 + rp.frameheap_layout_init.rva))
                .map(Vec::as_slice),
            Some(rp.frameheap_layout_init.entry)
        );
        for orig in &origs {
            assert_eq!(orig.load(Ordering::Acquire), 0);
        }
    }
}
