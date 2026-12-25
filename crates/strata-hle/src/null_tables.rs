//! Guard for the supported build against a component table that is gone.
//!
//! The world keeps, for each component type, a table of 16-bit slots by
//! entity number (`0xffff`: this entity has none). 91 of the title's functions
//! end in the same 16 bytes, which look an entity up in one:
//!
//! ```text
//! mov rcx, [rcx+0x10]; movzx eax, ax
//! cmp word [rcx+rax*2], 0xffff; setne al; ret
//! ```
//!
//! Run G246 faulted in the one at `+0x55c2617` in its first world frame: the
//! table's address was 0. The title fills it in the world's constructor
//! (`+0x5aec74b`), frees it with the world (`+0x3f44480`) and writes it nowhere
//! else, so its memory had been cleared or reused. The crash report did not
//! show the object, so which of the two is not known.
//!
//! As the siblings' guard does with a cleared object, a missing table is skipped:
//! the answer is "this entity has none", which the functions already give for an
//! entity without an archetype. Nothing is written to the object. The stub counts
//! what it skipped and keeps the object's address, and a watcher logs the memory
//! around it, so the next run shows what the last one could not. Off with
//! `STRATA_NULL_TABLE_GUARD=0`.

use std::sync::atomic::{AtomicU64, Ordering};

/// The shared ending, replaced by a jump to the stub.
const OLD: [u8; 16] = [
    0x48, 0x8b, 0x49, 0x10, 0x0f, 0xb7, 0xc0, 0x66, 0x83, 0x3c, 0x41, 0xff, 0x0f, 0x95, 0xc0, 0xc3,
];

/// Where the ending starts in each function.
const SITES: [usize; 91] = [
    0x021f_6553,
    0x0273_ab03,
    0x0273_d083,
    0x0273_ec43,
    0x0297_256b,
    0x0297_8533,
    0x02db_7d13,
    0x02e3_3213,
    0x0351_9762,
    0x0383_6973,
    0x0383_730b,
    0x0392_a77b,
    0x0392_dda3,
    0x0393_019a,
    0x0393_71e3,
    0x0393_7b73,
    0x0393_98b3,
    0x0393_ad03,
    0x0393_b6f3,
    0x0393_c083,
    0x0395_0a03,
    0x0395_cc9b,
    0x0395_e143,
    0x0395_f453,
    0x0396_0733,
    0x0396_21eb,
    0x0396_4603,
    0x0396_5033,
    0x0396_88f3,
    0x039c_2973,
    0x03cc_8ac2,
    0x03d1_3d83,
    0x03d1_a853,
    0x03d1_cf83,
    0x03d3_3a53,
    0x03d3_9693,
    0x03d4_14d3,
    0x03d4_9d93,
    0x03d7_7c9b,
    0x03d7_8f53,
    0x03d7_9823,
    0x03e6_1333,
    0x03e6_f6d3,
    0x03e7_96f3,
    0x03e7_a903,
    0x03f6_c573,
    0x03f7_35b3,
    0x03f7_b0ab,
    0x03f8_110b,
    0x03f8_3553,
    0x03f8_480b,
    0x03f8_fdb3,
    0x03f9_4fdb,
    0x03f9_7efb,
    0x03f9_ad93,
    0x03f9_b723,
    0x03f9_c9c3,
    0x03f9_f0d3,
    0x03fa_16c3,
    0x03fa_2063,
    0x03fa_544b,
    0x03fa_70f3,
    0x03fb_28a3,
    0x03fc_8fe3,
    0x03fd_2793,
    0x03fe_0ed3,
    0x03fe_99ab,
    0x03fe_a333,
    0x03ff_0e53,
    0x03ff_70db,
    0x03ff_9d23,
    0x0400_9792,
    0x0401_2ac3,
    0x0401_6d23,
    0x0401_f0e3,
    0x0402_6153,
    0x04e9_9083,
    0x04e9_92a3,
    0x0500_38d3,
    0x0500_3a13,
    0x0500_9443,
    0x055c_25a3,
    0x055c_2623,
    0x055c_26a3,
    0x055c_27e3,
    0x055c_6023,
    0x055c_6913,
    0x0582_c762,
    0x0589_0b32,
    0x0589_0bc2,
    0x0589_0c52,
];

/// The global that holds the world, and the world's size.
const WORLD: usize = 0x0a9b_3db0;
const WORLD_LEN: u64 = 0xaf0;

/// The stub's counter and last object, after its code in the same page.
const COUNT_AT: usize = 0x80;
const HOLDER_AT: usize = 0x88;
const PAGE_LEN: usize = 0x1000;

/// The ending with a check of the table's address. `r11` is free to use: the
/// functions are leaves called by pointer, and it is volatile there.
///
/// ```text
///   mov r11, rcx; mov rcx, [rcx+0x10]; test rcx, rcx; jz none
///   movzx eax, ax; cmp word [rcx+rax*2], 0xffff; setne al; ret
/// none:
///   mov [rip+HOLDER], r11; lock inc qword [rip+COUNT]; xor eax, eax; ret
/// ```
fn stub() -> Vec<u8> {
    let mut code = vec![
        0x49, 0x89, 0xcb, 0x48, 0x8b, 0x49, 0x10, 0x48, 0x85, 0xc9, 0x74, 0x0c,
    ];
    code.extend(&OLD[4..]);
    code.extend([0x4c, 0x89, 0x1d]);
    code.extend(((HOLDER_AT - (code.len() + 4)) as u32).to_le_bytes());
    code.extend([0xf0, 0x48, 0xff, 0x05]);
    code.extend(((COUNT_AT - (code.len() + 4)) as u32).to_le_bytes());
    code.extend([0x31, 0xc0, 0xc3]);
    code
}

/// Installs the guard in the title image mapped at `base` (`size` bytes),
/// before any title code runs.
pub fn install(base: usize, size: usize) {
    if crate::envx::var("STRATA_NULL_TABLE_GUARD").is_ok_and(|v| v.trim() == "0") {
        crate::dead_objects::say("component table guard off (STRATA_NULL_TABLE_GUARD=0)");
        return;
    }
    let known = SITES.iter().all(|&at| {
        at + OLD.len() <= size
            // SAFETY: inside the mapped image; readable.
            && unsafe { std::slice::from_raw_parts((base + at) as *const u8, OLD.len()) } == OLD
    });
    if !known {
        crate::dead_objects::say(
            "component table guard not installed: the title's code is not the known build's",
        );
        return;
    }
    let Some(page) = crate::dead_objects::alloc_near_cave(base, size, PAGE_LEN) else {
        crate::dead_objects::say("component table guard not installed: no memory near the title");
        return;
    };
    let code = stub();
    // SAFETY: a fresh page of `PAGE_LEN` writable, executable bytes.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len()) };
    let placed = SITES
        .iter()
        .filter(|&&at| {
            crate::dead_objects::site_code(base + at, 5, page, true).is_some_and(|jump| {
                // SAFETY: bytes compared above; no title code runs yet.
                unsafe {
                    crate::patch::write_code((base + at) as *mut u8, &OLD[..5], &jump)
                        == crate::patch::PatchResult::Applied
                }
            })
        })
        .count();
    crate::dead_objects::say(&format!(
        "component table guard: installed at {placed} of {} sites (run G246's crash)",
        SITES.len()
    ));
    let _ = std::thread::Builder::new()
        .name("strata-null-table".into())
        .spawn(move || watch(base, page));
}

/// Logs the first skipped lookup with the memory around its object, then the
/// count each time it has doubled.
fn watch(base: usize, page: usize) {
    // SAFETY: the stub's page is never freed; both fields are aligned and only
    // written by the stub.
    let (count, holder) = unsafe {
        (
            &*((page + COUNT_AT) as *const AtomicU64),
            &*((page + HOLDER_AT) as *const AtomicU64),
        )
    };
    let mut told = 0u64;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(20));
        let n = count.load(Ordering::Relaxed);
        if n == 0 || n < told.saturating_mul(2) {
            continue;
        }
        let at = holder.load(Ordering::Relaxed);
        let world = crate::crash::read_process_bytes(base + WORLD, 8)
            .and_then(|b| Some(u64::from_le_bytes(b.try_into().ok()?)))
            .unwrap_or(0);
        crate::crash::log_line(&format!(
            "component table guard: {n} lookups skipped; last object {at:#x} ({})",
            place(at, world)
        ));
        if told == 0 {
            for line in crate::owner_check::describe(at) {
                crate::crash::log_line(&format!("  owner: {line}"));
            }
            crate::crash::log_memory("the object without a table", at as usize);
            crate::crash::log_memory("the world", world as usize);
        }
        told = n;
    }
}

/// Where the object lies: in the live world, whose memory was then cleared, or
/// outside it, in a world already freed.
fn place(at: u64, world: u64) -> String {
    match at.checked_sub(world) {
        _ if world == 0 => "no world now: it was freed".into(),
        Some(off) if off < WORLD_LEN => {
            format!("in the live world {world:#x} at +{off:#x}: its memory was cleared")
        }
        _ => format!("not in the live world {world:#x}: from a freed one"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the stub as the title's functions reach it: the object in `rcx`,
    /// the entity number in `ax` (the bits above it are not cleared there).
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn a_missing_table_answers_none_and_a_present_one_as_before() {
        let page = crate::dead_objects::alloc_near_cave(install as *const () as usize, 0, PAGE_LEN)
            .expect("a page");
        let code = stub();
        assert!(code.len() <= COUNT_AT);
        let entry = 0x100;
        // mov eax, edx; jmp stub
        let mut call = vec![0x89, 0xd0];
        call.extend(crate::dead_objects::site_code(page + entry + 2, 5, page, true).unwrap());
        // SAFETY: a fresh executable page; the code follows the C ABI.
        let has: unsafe extern "system" fn(*const u64, u32) -> u8 = unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            std::ptr::copy_nonoverlapping(call.as_ptr(), (page + entry) as *mut u8, call.len());
            std::mem::transmute(page + entry)
        };
        let field = |at: usize| unsafe { std::ptr::read_volatile((page + at) as *const u64) };
        let table: [u16; 4] = [0xffff, 7, 0xffff, 0];
        let store = [0u64, 0, table.as_ptr() as u64];
        for (i, &slot) in table.iter().enumerate() {
            let got = unsafe { has(store.as_ptr(), 0xabcd_0000 | i as u32) };
            assert_eq!(got != 0, slot != 0xffff, "entity {i}");
        }
        assert_eq!((field(COUNT_AT), field(HOLDER_AT)), (0, 0));
        let empty = [0u64; 3];
        for n in 1..=3 {
            assert_eq!(unsafe { has(empty.as_ptr(), 0x16) }, 0);
            assert_eq!(field(COUNT_AT), n);
        }
        assert_eq!(field(HOLDER_AT), empty.as_ptr() as u64);
    }

    #[test]
    fn the_sites_are_apart_and_hold_the_crash() {
        assert!(SITES.windows(2).all(|w| w[0] + OLD.len() <= w[1]));
        // The faulting compare is seven bytes into the ending.
        assert!(SITES.contains(&(0x055c_262a - 7)));
    }

    #[test]
    fn an_object_is_placed_in_the_live_world_or_a_freed_one() {
        assert!(place(0x1778, 0x1000).contains("+0x778"));
        assert!(place(0x1af0, 0x1000).contains("freed"));
        assert!(place(0x800, 0x1000).contains("freed"));
        assert!(place(0x1778, 0).contains("no world"));
    }
}
