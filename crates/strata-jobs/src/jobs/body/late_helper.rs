//! A helper of the title's bodies that reads the shared work after its owner has given it up.
//! The owner (+0x32_2b60) shares a pass over its bodies with helper jobs (+0x4ba_e420), works on the pass
//! itself and waits for the helpers only after that. Its own work can end the sharing and clear the pointer
//! to the shared state (+0x1c8_88fd), which it had checked before it started the helpers. A helper that
//! reads the pointer after that gets null and reads through it (+0x4ba_e4fb). The title already lets a
//! helper go whose pass is over (+0x4ba_e5ff). A helper without shared state now leaves the same way: up to
//! there it has only raised counters of its own thread, which that way puts back.

use crate::jobs::image::{base, unchanged};
use crate::patching::detour::jump_stub;
use crate::patching::near::absolute_jump;
use std::sync::atomic::{AtomicU32, Ordering};

/// The helper up to its check of the pass, and its way out. The part between is not needed here.
const CODE: [(usize, usize, &str); 2] = [
    (
        0x4ba_e420,
        0x4ba_e50a,
        "7aea97b68c5f99ef28fc1d8ce81ead046596551207fc4ddd5fb60a7065227379",
    ),
    (
        0x4ba_e5ff,
        0x4ba_e6a0,
        "50a6e2ff90d5fbd45c924ed28a45564fbce71fffcfead0a0683d8f9c5810e6ee",
    ),
];
/// `mov rdi, [rax+0x50]` and `mov eax, [rdi+0x170]`: the shared state, and the pass it is in.
const READ: usize = 0x4ba_e4f7;
const READ_CODE: [u8; 10] = [0x48, 0x8b, 0x78, 0x50, 0x8b, 0x87, 0x70, 0x01, 0x00, 0x00];
/// The compare of that pass with the helper's own, which follows the two.
const COMPARE: usize = 0x4ba_e501;
/// Where a helper goes whose pass is over.
const OVER: usize = 0x4ba_e5ff;

static LEFT: AtomicU32 = AtomicU32::new(0);

extern "win64" fn left() {
    let times = LEFT.fetch_add(1, Ordering::Relaxed) + 1;
    if times.is_power_of_two() {
        crate::log::warn!(
            times,
            "body: a helper had no shared work left and was sent away"
        );
    }
}

/// At [`READ`] the helper needs `rax` for the read and later `rsi` and `r14`; [`OVER`] needs `rbx`, `r12`,
/// `r13` and `r15`, which a call keeps. The stack is as for one of the helper's own calls.
fn stub(left: usize, compare: usize, over: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0x8b, 0x78, 0x50, 0x48, 0x85, 0xff, 0x74, 0x14]; // mov rdi, [rax+0x50]; test rdi, rdi; jz the call
    code.extend([0x8b, 0x87, 0x70, 0x01, 0x00, 0x00]); // mov eax, [rdi+0x170]
    code.extend(absolute_jump(compare));
    code.extend([0x48, 0xb8]); // mov rax, left
    code.extend(left.to_le_bytes());
    code.extend([0xc5, 0xf8, 0x77, 0xff, 0xd0]); // vzeroupper; call rax
    code.extend(absolute_jump(over));
    code
}

pub(super) fn install() {
    if !CODE
        .iter()
        .all(|&(start, end, expected)| unchanged(start, end, expected))
    {
        crate::log::warn!(
            "body: a helper without shared work is not sent away, instructions differ"
        );
        return;
    }
    let base = base();
    let stub = stub(left as *const () as usize, base + COMPARE, base + OVER);
    match unsafe { jump_stub(base + READ, &READ_CODE, &stub) } {
        Ok(()) => crate::log::info!("body: a helper without shared work is sent away"),
        Err(error) => {
            crate::log::warn!(%error, "body: a helper without shared work is not sent away")
        }
    }
}
