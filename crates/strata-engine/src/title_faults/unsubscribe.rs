//! Late unsubscribe: a subscriber that leaves while its registry is being
//! destroyed walks nothing (`STRATA_FIX_LATE_UNSUBSCRIBE`).
//!
//! An entry of the title's registries of subscribers names its registry (+8).
//! To leave, it reads that name, then takes the lock of the registry's list
//! and goes through two arrays of records (one for each of a registry's two
//! lists). A registry that goes takes every entry out under the same locks and
//! clears the name in it, then gives the arrays back. An entry that read the
//! name before and has the lock after walks arrays that are gone.
//!
//! Our stub stands behind the lock, before the arrays: an entry that no
//! longer names the registry goes to the function's own end, which gives the
//! lock back.
//!
//! GPL-3.0-or-later.

/// The stub: `rcx` the registry, `rdx` the entry, `count` the first array's
/// count in the registry. It ends with the displaced
/// `mov r8d, [rcx+count]; test r8d, r8d` and the jump back to `walk`, or goes
/// to `leave`.
pub(super) fn stub(count: u8, walk: usize, leave: usize) -> Vec<u8> {
    let mut code = vec![
        0x48, 0x39, 0x4A, 0x08, // cmp [rdx+8], rcx
        0x75, 0x0D, // jne +13
        0x44, 0x8B, 0x41, count, // mov r8d, [rcx+count]
        0x45, 0x85, 0xC0, // test r8d, r8d
        0xFF, 0x25, 13, 0, 0, 0, // jmp [32]
        0xFF, 0x25, 15, 0, 0, 0, // jmp [40]
        0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    ];
    for to in [walk, leave] {
        code.extend_from_slice(&(to as u64).to_le_bytes());
    }
    code
}
