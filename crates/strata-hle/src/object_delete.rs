//! The title's delete of an object through its vtable, checked first.
//!
//! `+0x107d00(_, object)` calls `[[object]](object, 1)` unless the object is
//! null. Run 234 reached it with a vtable of zero, run G278 with 0x1a1a: a
//! streamed object at a page start, all of it right but its first eight
//! bytes. Who wrote those is not known. Such an object is named here, with
//! who wrote near it, and not deleted: its memory stays handed out.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const DELETE: usize = 0x0010_7d00;
/// `test rdx, rdx; je +0x11; mov rax, [rdx]; mov rcx, rdx; mov edx, 1;
/// mov rax, [rax]; jmp rax; ret`
const BODY: [u8; 23] = [
    0x48, 0x85, 0xd2, 0x74, 0x11, 0x48, 0x8b, 0x02, 0x48, 0x89, 0xd1, 0xba, 0x01, 0, 0, 0, 0x48,
    0x8b, 0x00, 0x48, 0xff, 0xe0, 0xc3,
];
/// Such objects that are reported in full.
const REPORTS: u32 = 16;

static IMAGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static FOUND: AtomicU32 = AtomicU32::new(0);

type Destructor = unsafe extern "system" fn(*mut usize, u32) -> usize;

/// Whether `vtable` can be one: in the title's image, or in other memory
/// that can be read (another module's).
fn usable(vtable: usize, image: std::ops::Range<usize>, readable: impl Fn(usize) -> bool) -> bool {
    vtable % 8 == 0 && (image.contains(&vtable) || (vtable >= 0x1_0000 && readable(vtable)))
}

unsafe extern "system" fn delete(_: usize, object: *mut usize) -> usize {
    if object.is_null() {
        return 0;
    }
    // SAFETY: the title's object, which its own code reads the same way.
    let vtable = unsafe { object.read_unaligned() };
    let [base, end] = [&IMAGE[0], &IMAGE[1]].map(|v| v.load(Ordering::Relaxed));
    if usable(vtable, base..end, |at| {
        crate::d3d12x::readable(at as u64, 8)
    }) {
        // SAFETY: a vtable, whose first slot is the deleting destructor.
        return unsafe {
            let first = (vtable as *const usize).read();
            std::mem::transmute::<usize, Destructor>(first)(object, 1)
        };
    }
    let n = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= REPORTS {
        let at = object as usize;
        crate::crash::log_line(&format!(
            "object delete: {at:#x} has no vtable ({vtable:#x}); it is not deleted ({n} so far)"
        ));
        crate::crash::log_memory("object", at);
        for line in strata_gpu::watch::near(at as u64, 0x100, |_| None) {
            crate::crash::log_line(&format!("near the object: {line}"));
        }
    }
    0
}

/// Puts the check in place of the title's delete (known build only).
pub fn hook(base: usize, size: usize) {
    if DELETE + BODY.len() > size {
        return;
    }
    let at = base + DELETE;
    // SAFETY: inside the mapped image.
    if unsafe { std::slice::from_raw_parts(at as *const u8, BODY.len()) } != BODY {
        return;
    }
    IMAGE[0].store(base, Ordering::Relaxed);
    IMAGE[1].store(base + size, Ordering::Relaxed);
    let mut jump = crate::title_fixes::far_jump(delete as *const () as usize).to_vec();
    jump.resize(BODY.len(), 0xcc);
    // SAFETY: the bytes compared above; no title code has run yet.
    let done = unsafe { crate::patch::write_code(at as *mut u8, &BODY, &jump) };
    crate::crash::log_line(&format!(
        "title fix: object delete checked: {}",
        if done == crate::patch::PatchResult::Applied {
            "yes"
        } else {
            "NO"
        }
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "system" fn gone(object: *mut usize, flag: u32) -> usize {
        // SAFETY: the test's object of two words.
        unsafe { object.add(1).write(flag as usize) };
        7
    }

    #[test]
    fn only_a_vtable_that_can_be_read_is_followed() {
        let image = 0x7ffa_0000_0000..0x7ffa_1000_0000;
        let ours = |v| usable(v, image.clone(), |at| at == 0x7ffb_0000_0000);
        assert!(ours(0x7ffa_0620_9118));
        assert!(ours(0x7ffb_0000_0000));
        for v in [0, 0x1a1a, 0x1a18, 0x7ffa_0620_9119, 0x5_5700_0000] {
            assert!(!ours(v), "{v:#x}");
        }
    }

    #[test]
    fn an_object_is_deleted_once_and_one_without_a_vtable_never() {
        let vtable = [gone as *const () as usize];
        let mut object = [vtable.as_ptr() as usize, 0];
        // SAFETY: an object with a vtable, one without and none.
        unsafe {
            assert_eq!(delete(0, object.as_mut_ptr()), 7);
            assert_eq!(object[1], 1);
            let mut bad = [0x1a1a, 5];
            delete(0, bad.as_mut_ptr());
            assert_eq!(bad, [0x1a1a, 5]);
            delete(0, std::ptr::null_mut());
        }
    }
}
