//! Empty request: a script's request to a person whose event goes while the
//! request is looked at is looked at once more (`STRATA_FIX_EMPTY_REQUEST`).
//!
//! The title goes through the requests scripts made to people. A request holds
//! its event (+0x10) through a reference that the event's end clears. For one
//! without an event the loop has a way of its own, which ends the request; it
//! tests for that at the start. It then tells the listeners and reads the
//! event again, and there the event can be gone: by what a listener did, or by
//! another thread. The title tests this second read too, for one of its two
//! uses only, and reads the event's state through null for the other.
//!
//! Our stub reads the event at that place. With none it goes back to where the
//! loop takes the same request up: the start finds no event and ends the
//! request the title's way.
//!
//! GPL-3.0-or-later.

/// The stub: `rdi` the request. It ends with the displaced
/// `mov rax, [rdi+10h]; mov r12, 0ffffffff00000000h` done, and goes `on`, or
/// `again` to the loop's look at the same request.
pub(super) fn stub(on: usize, again: usize) -> Vec<u8> {
    let mut code = vec![
        0x48, 0x8B, 0x47, 0x10, // mov rax, [rdi+10h]
        0x49, 0xBC, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, // mov r12, 0ffffffff00000000h
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x06, // je +6
        0xFF, 0x25, 7, 0, 0, 0, // jmp [32]
        0xFF, 0x25, 9, 0, 0, 0, // jmp [40]
        0xCC,
    ];
    for to in [on, again] {
        code.extend_from_slice(&(to as u64).to_le_bytes());
    }
    code
}
