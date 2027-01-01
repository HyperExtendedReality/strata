//! The scene for the rays rests while nothing traces any (`STRATA_FIX_RAY_SCENE`).
//!
//! In every frame one of the title's tasks (`+0x16EF290`) goes through the whole
//! scene for what rays would hit: 6 to 7 ms of a processor's work. Without ray
//! tracing nothing is built of it and nobody reads it. The task has a short way
//! through for the title's menus, which keeps what is there and prepares nothing;
//! it is taken while [`set_rays`] has said that no rays are traced. Until it says
//! so, which the host does only when asked, the title's own way is taken. GPL-3.0-or-later.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::title_code::{self, Site};

/// The call of the task; `cl` says whether it is to prepare everything.
const CALL: Site = Site {
    at: 0x93_CD9A,
    bytes: &[
        0x89, 0xD9, // mov ecx, ebx
        0xE8, 0xEF, 0x24, 0xDB, 0x00, // call +16EF290
    ],
};
const TASK: usize = 0x16E_F290;
/// The short way: `test cl, cl; je`.
const SHORT: Site = Site {
    at: 0x16E_F2FD,
    bytes: &[0x84, 0xC9, 0x0F, 0x84, 0xCF, 0x28, 0x00, 0x00],
};

static RESTS: AtomicU8 = AtomicU8::new(0);

/// Whether the title traces rays on the device it has.
pub fn set_rays(traced: bool) {
    RESTS.store(u8::from(!traced), Relaxed);
}

fn stub(task: usize) -> Vec<u8> {
    let mut code = vec![0x89, 0xD9, 0x48, 0xB8]; // mov ecx, ebx; mov rax, RESTS
    code.extend(RESTS.as_ptr().addr().to_le_bytes());
    code.extend([0x80, 0x38, 0x00, 0x74, 0x02, 0x31, 0xC9]); // cmp byte [rax], 0; je +2; xor ecx, ecx
    code.extend([0x48, 0xB8]); // mov rax, task
    code.extend(task.to_le_bytes());
    code.extend([0xFF, 0xE0]); // jmp rax
    code
}

/// # Safety
/// As [`super::install`].
pub(super) unsafe fn install(base: usize) {
    title_code::guard(
        "STRATA_FIX_RAY_SCENE",
        "the rest of the scene for rays",
        "it is prepared in every frame",
        || {
            // SAFETY: by contract; one whole call and what sets its argument.
            unsafe {
                title_code::compare(base, &[&CALL, &SHORT])?;
                crate::detour::call_stub(base + CALL.at, CALL.bytes, &stub(base + TASK))
                    .map_err(|e| e.to_string())
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::update_speed::title_code::image::Image;

    #[test]
    fn the_task_is_told_to_rest_only_without_rays() {
        let image = Image::new(&[&CALL, &SHORT]);
        // The task answers with what it was told.
        image.write(TASK, &[0x0F, 0xB6, 0xC1, 0xC3]); // movzx eax, cl; ret
        // SAFETY: the test's own image.
        unsafe { install(image.base) };
        // push rbx; mov ebx, ecx; sub rsp, 20h; (the call); add rsp, 20h; pop rbx; ret
        image.write(CALL.at - 7, &[0x53, 0x89, 0xCB, 0x48, 0x83, 0xEC, 0x20]);
        image.write(CALL.at + 7, &[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);
        // SAFETY: the code above.
        let ask: extern "system" fn(u32) -> u32 =
            unsafe { std::mem::transmute(image.base + CALL.at - 7) };
        assert_eq!((ask(1), ask(0)), (1, 0));
        set_rays(false);
        assert_eq!((ask(1), ask(0)), (0, 0));
        set_rays(true);
        assert_eq!((ask(1), ask(0)), (1, 0));
    }
}
