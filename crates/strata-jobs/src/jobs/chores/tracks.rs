use crate::jobs::image::{base, place, unchanged};
use crate::patching::replace::{Entry, ReplaceError};
use std::sync::atomic::{AtomicUsize, Ordering};

static BUILT: AtomicUsize = AtomicUsize::new(0);

#[unsafe(naked)]
unsafe extern "win64" fn corners() {
    core::arch::naked_asm!(
        "mov r15d, 0x68",
        "jmp qword ptr [rip + {built}]",
        built = sym BUILT,
    );
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = unchanged(
        0x54d_c660,
        0x54d_cda7,
        "65777dc0d7aa384e9beb0b76a9c7a01f7b067556e3141082260a0b2f7982445f",
    ) && unchanged(
        0xf9_2890,
        0xf9_2ced,
        "c943220f577e567da392e690b9c6ff8ce0e38e7a541fc88a20851e3ab86d470d",
    );
    if !same {
        crate::log::warn!("chores: another track tessellation, keeping it");
        return Ok(());
    }
    BUILT.store(base() + 0x54d_ca85, Ordering::Release);
    let entries = [Entry {
        name: "track_corners",
        at: base() + 0x54d_ca56,
        expected: &[0x41, 0xbf, 0x68, 0x00, 0x00, 0x00],
        with: corners as *const () as usize,
    }];
    place("track_corners", &entries, &[])?;
    Ok(())
}
