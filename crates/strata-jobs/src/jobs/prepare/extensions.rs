use crate::jobs::image::{Code, base, entry, place, same};
use crate::patching::replace::ReplaceError;
use std::sync::atomic::{AtomicUsize, Ordering};

static RESUME: AtomicUsize = AtomicUsize::new(0);

const FIND: usize = 0x507_05d0;
const HEAD: [u8; 10] = [0x48, 0x8b, 0x41, 0x10, 0x41, 0xb8, 0x01, 0x00, 0x00, 0x00];

#[unsafe(naked)]
unsafe extern "win64" fn find() {
    core::arch::naked_asm!(
        "mov rax, qword ptr [rcx + 0x10]",
        "cmp edx, 31",
        "ja 3f",
        "mov r8, rax",
        "shr r8, 31",
        "bt r8d, edx",
        "jnc 2f",
        "popcnt r9d, r8d",
        "cmp r9d, dword ptr [rcx + 4]",
        "jne 3f",
        "bzhi r8d, r8d, edx",
        "popcnt r8d, r8d",
        "mov r9, qword ptr [rcx + 8]",
        "mov r9, qword ptr [r9 + r8*8]",
        "cmp dword ptr [r9 + 0x10], edx",
        "jne 3f",
        "mov rax, r9",
        "ret",
        "2:",
        "xor eax, eax",
        "ret",
        "3:",
        "mov r8d, 1",
        "jmp qword ptr [rip + {resume}]",
        resume = sym RESUME,
    );
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let code = [Code(
        FIND,
        0x507_060c,
        "4dd8530c56709b62b66b6231f22ccf13c96cdb608defae8b7f906118079a0669",
    )];
    if !same("object extensions", &code)
        || !is_x86_feature_detected!("bmi2")
        || !is_x86_feature_detected!("popcnt")
    {
        return Ok(());
    }
    RESUME.store(base() + FIND + HEAD.len(), Ordering::Release);
    place(
        "object extensions",
        &[entry(
            "object_extensions",
            FIND,
            &HEAD,
            find as *const () as usize,
        )],
        &[],
    )?;
    Ok(())
}
