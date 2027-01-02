//! Changes to the title's own code, for the one build whose bytes they name.
//! GPL-3.0-or-later.
//!
//! Each is compared with the bytes it replaces before anything is written, so
//! another build is left as it is. `STRATA_ENGINE=0` leaves the title's code
//! alone altogether, and each change has a switch of its own (docs/switches.md).
#![cfg(all(windows, target_arch = "x86_64"))]
#![allow(dead_code, clippy::missing_safety_doc)]

mod anim_opt;
mod buffer_kinds;
mod callhook;
mod detour;
mod frame_batch_take;
mod global_tables;
mod guards;
mod host;
mod image;
mod job_futex;
mod jobpool;
mod joinwake;
mod log;
mod near;
mod node_lock;
mod node_wait;
mod parachute_guard;
mod phone_exposure;
mod poolfix;
mod poolfull;
mod recguard;
mod record_room;
mod repairguard;
mod script_fixes;
mod script_guard;
mod script_null;
mod sites;
mod small;
mod spin_fixes;
mod thread_policy;
mod title_faults;
mod title_opt;
mod update_speed;
mod vehfree;
mod vehlock;
mod view_guard;
mod watchdog_lock;
mod watchdog_table;
mod water_order;

pub use host::{Host, set as set_host};
pub use guards::scene_queue::{as_shipped as scene_queue_as_shipped, queue as scene_queue};
pub use update_speed::set_rays;

/// BLAKE3 of the build the addresses are for.
pub const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

pub(crate) type Result<T> = std::result::Result<T, String>;

macro_rules! bail {
    ($($text:tt)*) => {
        return Err(format!($($text)*))
    };
}
pub(crate) use bail;

fn off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"))
}

/// Places the changes in the title's image (`size` bytes mapped at `base`,
/// whose file has the BLAKE3 `hash`). Answers with how many were left out because
/// the code there is not what they replace, or `None` for another build.
///
/// # Safety
/// `base` is the mapped image, and none of its code has run.
pub unsafe fn install(hash: &str, base: usize, size: usize) -> Option<u32> {
    if off("STRATA_ENGINE") || !hash.eq_ignore_ascii_case(RETAIL_BUILD) {
        return None;
    }
    // SAFETY: the caller's mapped image.
    let bytes = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
    let info = match image::ImageInfo::parse(bytes) {
        Ok(info) => info,
        Err(e) => {
            crate::log::warn!("the image's headers: {e}");
            return None;
        }
    };
    if !off("STRATA_PARACHUTE_GUARD") {
        parachute_guard::enable_parachute_guard(hash, base);
    }
    if !off("STRATA_SCRIPT_GUARD") {
        script_guard::enable_script_guard(hash, base);
    }
    if !off("STRATA_FIX_SCRIPT_NULL") {
        script_null::arm(hash, base);
    }
    // The order counts: some compare bytes that later ones replace.
    watchdog_lock::install(hash, base);
    node_lock::install(hash, base);
    node_wait::install(hash, base);
    watchdog_table::install(hash, base);
    small::audio_mix_unlock(hash, base);
    jobpool::install(hash, base);
    poolfix::install(hash, base);
    if std::env::var("STRATA_RECORD_POOL_FALLBACK").is_ok_and(|v| v == "1") {
        record_room::install_fallback(hash, base);
    }
    poolfull::install(hash, base);
    vehfree::install(hash, base, size);
    vehlock::install();
    // SAFETY: the caller's promise, for each of these.
    unsafe {
        repairguard::install(hash, base);
        recguard::install(base, size, true);
        joinwake::install(hash, base, None);
    }
    job_futex::sysdep_futex(hash, base);
    global_tables::global_tables(hash, base);
    small::turn_limit(hash, base);
    // SAFETY: the caller's promise. The water order compares the lock that the
    // spin fixes replace.
    unsafe {
        buffer_kinds::install(hash, base);
        view_guard::install(hash, base);
        water_order::install(hash, base, size);
    }
    spin_fixes::spin_fixes(hash, base);
    title_opt::install(hash, base, &info);
    // SAFETY: the caller's promise.
    unsafe {
        anim_opt::install(hash, base, size);
        phone_exposure::install(hash, base, size);
        title_faults::install(hash, base);
        guards::install(base, size);
        script_fixes::install(hash, base);
        update_speed::install(hash, base);
    }
    Some(log::WARNED.load(std::sync::atomic::Ordering::Relaxed))
}

/// Lets a thread of the title go on from a fault one of the changes answers.
///
/// # Safety
/// The `EXCEPTION_RECORD` and `CONTEXT` of the exception being handled on
/// this thread.
pub unsafe fn recover(record: *const std::ffi::c_void, context: *mut std::ffi::c_void) -> bool {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT};
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};
    // SAFETY: the caller's promise.
    let (fault, ctx) = unsafe {
        (
            &*record.cast::<EXCEPTION_RECORD>(),
            &mut *context.cast::<CONTEXT>(),
        )
    };
    match fault.ExceptionCode {
        EXCEPTION_ACCESS_VIOLATION => {
            parachute_guard::recover(fault, ctx)
                || script_guard::recover(fault, ctx)
                || script_null::recover(fault, ctx)
        }
        EXCEPTION_BREAKPOINT => frame_batch_take::recover(fault, ctx),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };

    static LINES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

    /// Moves the image's pointers to where the copy lies, as the loader does.
    ///
    /// # Safety
    /// `base` is the laid out copy of the file `raw`.
    pub(crate) unsafe fn relocate(base: *mut u8, raw: &[u8]) {
        let word = |at: usize| u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()) as usize;
        let header = word(0x3C) + 24;
        let preferred = u64::from_le_bytes(raw[header + 24..header + 32].try_into().unwrap());
        let moved = (base as u64).wrapping_sub(preferred);
        let (table, size) = (word(header + 112 + 5 * 8), word(header + 112 + 5 * 8 + 4));
        let mut at = 0;
        // SAFETY: the table and every place it names lie in the image.
        unsafe {
            while at < size {
                let block = base.add(table + at);
                let (page, len) = (
                    block.cast::<u32>().read() as usize,
                    block.add(4).cast::<u32>().read() as usize,
                );
                for entry in (8..len).step_by(2) {
                    let entry = block.add(entry).cast::<u16>().read();
                    if entry >> 12 == 10 {
                        let place = base.add(page + usize::from(entry & 0xFFF)).cast::<u64>();
                        place.write_unaligned(place.read_unaligned().wrapping_add(moved));
                    }
                }
                at += len;
            }
        }
    }

    /// Every change against the file it is for, laid out as the loader lays
    /// it out: each must find its bytes.
    #[test]
    #[ignore = "requires STRATA_TITLE_OPT_TEST_IMAGE pointing at the retail image"]
    fn every_change_finds_its_place() {
        let path = std::env::var_os("STRATA_TITLE_OPT_TEST_IMAGE").expect("retail image path");
        let raw = std::fs::read(path).expect("read the image");
        let hash = blake3::hash(&raw).to_hex();
        let info = image::ImageInfo::parse(&raw).unwrap();
        let size = info.size_of_image as usize;
        // SAFETY: a fresh allocation of the image's size, filled from the file.
        let base = unsafe {
            let base = VirtualAlloc(
                std::ptr::null(),
                size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            );
            assert!(!base.is_null());
            let base = base.cast::<u8>();
            std::ptr::copy_nonoverlapping(raw.as_ptr(), base, 0x1000);
            for s in &info.sections {
                let len = s.file_size.min(s.virtual_size) as usize;
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr().add(s.file_offset as usize),
                    base.add(s.rva as usize),
                    len,
                );
            }
            relocate(base, &raw);
            base as usize
        };
        set_host(Host {
            log: |line| {
                println!("{line}");
                LINES.lock().unwrap().push(line.into());
            },
            frame: || 0,
            tls_index: None,
            card_buffer: |_, _| {},
            buffer_gone: |_| {},
        });
        // SAFETY: nothing runs this copy.
        assert_eq!(unsafe { install(&hash, base, size) }, Some(0));
        let lines = LINES.lock().unwrap();
        let bad: Vec<_> = lines
            .iter()
            .filter(|l| l.contains("[WARN]") || l.contains("[ERROR]"))
            .collect();
        assert!(bad.is_empty(), "{bad:#?}");
    }
}
