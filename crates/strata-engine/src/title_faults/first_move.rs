//! First move: a thing that has just been made has not moved yet
//! (`STRATA_FIX_FIRST_MOVE`).
//!
//! Where the title updates a thing's place it keeps the step from the place
//! before, packed in a dword (+0xf4), for the records of the ray traced scene.
//! A new thing has zero for the place before, and gets a real one only behind
//! that line, so its first step is its whole place in the world. It stays
//! until the next update, which for a thing at rest may not come. The ray
//! traced shadows drop what they have gathered over time where the step is
//! large, and stay grainy there.
//!
//! Our stub stores the title's step, and zero where there is no place before.
//!
//! GPL-3.0-or-later.

/// The stub, called in place of the store: `eax` the step, `rdi` the thing,
/// `rsi` a copy of the matrix before, its place at +0x30. `rcx` is free there.
#[rustfmt::skip]
pub(super) const STUB: [u8; 19] = [
    0x48, 0x8B, 0x4E, 0x30, // mov rcx, [rsi+30h]: x and y
    0x48, 0x0B, 0x4E, 0x38, // or rcx, [rsi+38h]: z, and the last, zero in a new thing alone
    0x75, 0x02, // jnz +2
    0x31, 0xC0, // xor eax, eax
    0x89, 0x87, 0xF4, 0x00, 0x00, 0x00, // mov [rdi+0F4h], eax
    0xC3, // ret
];
