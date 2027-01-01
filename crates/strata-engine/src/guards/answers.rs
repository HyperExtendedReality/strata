//! Places where a function of ours answers for the title's, or runs before it.
//! GPL-3.0-or-later.
//!
//! - interiors (`+0x50E7220`): the scan of the interiors asks each for its
//!   bounds, also one that is taken but not filled in yet; that one answers an
//!   empty box, which the scan passes over by itself;
//! - menu pages (`+0x2A2ECF0`): a page that moved to another screen asked its
//!   last animation, which went with the old screen; it is forgotten first;
//! - entry types (`+0x28CDE50`): the reader of an entry's size uses the third
//!   table's answer without a test, as the reader of its type does (the fix
//!   "menu idle" of [`crate::title_faults`]); nothing found has no size. Only the
//!   place that registers a pack of files itself (`+0x1DEEAEA`) still gets no
//!   answer from either, as it would write through "no type";
//! - vehicle contacts (`+0x518D310`): what the wheels touch is an object that two
//!   threads could let go of at once; whoever takes the pointer first ends it;
//! - sound flags (`+0x43D440E`, `+0x43D491B`): `insertq`, which only some
//!   processors have, does the work of an unpack every processor has.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Change, Guard};
use crate::detour::far_jump;

/// The title's image, set before a hook goes in.
static BASE: AtomicUsize = AtomicUsize::new(0);

fn title(rva: usize) -> usize {
    BASE.load(Ordering::Relaxed) + rva
}

/// In the scan: the object taken from its place, the call for its bounds, the
/// two corners loaded and compared.
const SCAN: (usize, &[u8]) = (
    0x50E_7321,
    &[
        0x4A, 0x8B, 0x8C, 0x2B, 0x88, 0x01, 0, 0, 0xE8, 0xE2, 0x02, 0, 0, 0xC5, 0xF8, 0x28, 0x08,
        0xC5, 0xF8, 0x28, 0x50, 0x10, 0xC5, 0xF0, 0xC2, 0xC2, 0x02, 0xC5, 0xF8, 0x50, 0xC0, 0xF6,
        0xD0, 0xA8, 0x07, 0x0F, 0x85, 0x9C, 0, 0, 0,
    ],
);
/// `lea rax, [rcx+70h]; ret`.
const BOUNDS_OF: (usize, &[u8]) = (0x50E_7610, &[0x48, 0x8D, 0x41, 0x70, 0xC3]);

/// The least corner, then the greatest; the scan loads both aligned.
#[repr(C, align(16))]
struct Corners([f32; 8]);
static EMPTY: Corners = Corners([1.0, 1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0]);

extern "system" fn bounds(object: usize) -> usize {
    match object {
        0 => &raw const EMPTY as usize,
        _ => object.wrapping_add(0x70),
    }
}

pub(super) fn interiors() -> Guard {
    Guard {
        switch: "STRATA_FIX_INTERIOR_BOUNDS",
        what: "an interior without bounds yet",
        anchors: vec![SCAN, BOUNDS_OF],
        changes: vec![Change::call(
            SCAN.0 + 8,
            &[0xE8, 0xE2, 0x02, 0, 0],
            far_jump(bounds as *const () as usize),
        )],
    }
}

/// Shows a page, up to where it has stopped the last animation.
const PLAY: (usize, &[u8]) = (
    0x2A2_ECF0,
    &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x89,
        0xCB, 0x48, 0x89, 0xD1, 0x44, 0x89, 0xC7, 0x48, 0x89, 0xD6, 0xE8, 0x42, 0x3F, 0xAD, 0xFE,
        0x48, 0x8B, 0x8B, 0x08, 0x03, 0, 0, 0xE8, 0x26, 0xD3, 0xFF, 0xFF, 0x48, 0x85, 0xC0, 0x0F,
        0x84, 0x94, 0, 0, 0, 0x8B, 0x8B, 0xD8, 0x02, 0, 0, 0x48, 0x8B, 0x93, 0xE0, 0x02, 0, 0,
    ],
);
/// The widget a reference names, or 0.
const WIDGET_OF: (usize, &[u8]) = (
    0x2A2_C040,
    &[
        0x48, 0x85, 0xC9, 0x74, 0x09, 0x48, 0x8B, 0x49, 0x08, 0xE9, 0x12, 0x53, 0xB6, 0xFD, 0x31,
        0xC0, 0xC3,
    ],
);
/// The address of the animations of a widget's screen.
const ANIMATIONS_OF: (usize, &[u8]) = (
    0x1A3_47F0,
    &[
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0x77, 0x77, 0xD3, 0xFE, 0x48, 0x89, 0xC1, 0x48, 0x83, 0xC4,
        0x28, 0xE9, 0x6B, 0x8C, 0x8D, 0x03,
    ],
);
/// In the object that shows pages: the last animation's number (u32), the
/// address of its screen's animations, the reference to the animated widget.
const NUMBER: usize = 0x2D8;
const ANIMATIONS: usize = 0x2E0;
const ANIMATED: usize = 0x308;

type Lookup = unsafe extern "system" fn(usize) -> usize;

/// Forgets the last animation if it is not of the screen the page is on.
///
/// # Safety
/// `shows` has the fields above and the two functions take what is in them.
unsafe fn forget(shows: usize, widget_of: Lookup, animations_of: Lookup) {
    // SAFETY: by this function's contract.
    unsafe {
        let animations = (shows + ANIMATIONS) as *mut usize;
        if animations.read() == 0 {
            return;
        }
        let widget = widget_of(((shows + ANIMATED) as *const usize).read());
        if widget != 0 && animations.read() != animations_of(widget) {
            ((shows + NUMBER) as *mut u32).write(u32::MAX);
            animations.write(0);
        }
    }
}

unsafe extern "system" fn play(shows: usize, started: usize, name: u32) -> usize {
    // SAFETY: functions of the title compared before the hook went in; the
    // fields are those the title's function reads next, on this thread.
    unsafe {
        forget(
            shows,
            std::mem::transmute::<usize, Lookup>(title(WIDGET_OF.0)),
            std::mem::transmute::<usize, Lookup>(title(ANIMATIONS_OF.0)),
        );
        let play: unsafe extern "system" fn(usize, usize, u32) -> usize =
            std::mem::transmute(title(PLAY.0));
        play(shows, started, name)
    }
}

pub(super) fn pages(base: usize) -> Guard {
    BASE.store(base, Ordering::Relaxed);
    let hook = far_jump(play as *const () as usize);
    Guard {
        switch: "STRATA_FIX_PAGE_ANIMATION",
        what: "a menu page that moved to another screen",
        anchors: vec![PLAY, WIDGET_OF, ANIMATIONS_OF],
        changes: vec![
            Change::call(0x2A2_E99A, &[0xE8, 0x51, 0x03, 0, 0], hook),
            Change::call(0x2A2_EBEE, &[0xE8, 0xFD, 0, 0, 0], hook),
        ],
    }
}

/// The third table's search and the registration of a pack.
const THIRD: usize = 0x28C_D220;
const REGISTER: usize = 0x258_E220;

/// No type at 0Eh, no size at 0Fh.
static NONE: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0];

thread_local! {
    /// This thread registers a pack itself.
    static OWN: Cell<bool> = const { Cell::new(false) };
}

fn or_none(there: *const u8, which: u32) -> *const u8 {
    if !there.is_null() {
        return there;
    }
    if OWN.get() {
        crate::log::error!(
            "guards: a pack of the title's files has no type where it is listed (entry {which}): a file is damaged or was changed, and the title ends here"
        );
        return there;
    }
    NONE.as_ptr()
}

extern "system" fn third(list: usize, which: u32) -> *const u8 {
    // SAFETY: the title's own function with its own arguments.
    let there = unsafe {
        let search: extern "system" fn(usize, u32) -> *const u8 = std::mem::transmute(title(THIRD));
        search(list, which)
    };
    or_none(there, which)
}

extern "system" fn register(handle: usize, entry: u32) -> usize {
    // SAFETY: as in `third`.
    let register: extern "system" fn(usize, u32) -> usize =
        unsafe { std::mem::transmute(title(REGISTER)) };
    let before = OWN.replace(true);
    let result = register(handle, entry);
    OWN.set(before);
    result
}

pub(super) fn types(base: usize) -> Guard {
    BASE.store(base, Ordering::Relaxed);
    Guard {
        switch: "STRATA_FIX_ENTRY_TYPE",
        what: "a search for the type of an entry that finds nothing",
        // What the reader takes of the answer.
        anchors: vec![(
            0x28C_DEB8,
            &[0xE8, 0x63, 0xF3, 0xFF, 0xFF, 0x80, 0x78, 0x0F, 0],
        )],
        changes: vec![
            Change::call(
                0x1DE_EAEA,
                &[0xE8, 0x31, 0xF7, 0x79, 0],
                far_jump(register as *const () as usize),
            ),
            Change::call(
                0x28C_DEB8,
                &[0xE8, 0x63, 0xF3, 0xFF, 0xFF],
                far_jump(third as *const () as usize),
            ),
        ],
    }
}

/// Whether this thread registers a pack of files, which cannot take "no type".
pub(crate) fn registers_a_pack() -> bool {
    OWN.get()
}

/// `push rsi; push rdi; push rbx; sub rsp, 20h`.
const LET_GO: (usize, &[u8]) = (0x518_D310, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20]);
/// The pointer read, and cleared only when there was nothing to end.
const REST: (usize, &[u8]) = (
    0x518_D317,
    &[
        0x48, 0x8B, 0x81, 0xC0, 0, 0, 0, 0x48, 0x85, 0xC0, 0x75, 0x55, 0x48, 0xC7, 0x81, 0xC0, 0,
        0, 0, 0, 0, 0, 0,
    ],
);

/// Ends what the wheels touch if this thread is the one that gets it. The
/// title's function, which follows, then finds nothing.
///
/// # Safety
/// `wheels` are a vehicle's, with the object's address, or 0, at +0xC0; the
/// object's second function ends it.
unsafe extern "system" fn end_contacts(wheels: usize) {
    // SAFETY: by this function's contract.
    unsafe {
        let object = (*((wheels + 0xC0) as *const AtomicUsize)).swap(0, Ordering::AcqRel);
        if object != 0 {
            let end: unsafe extern "system" fn(usize, u32) -> usize =
                std::mem::transmute(*((*(object as *const usize) + 8) as *const usize));
            end(object, 1);
        }
    }
}

/// Calls `first` with the function's argument, then the function goes on.
fn before(first: usize, entry: &[u8], rest: usize) -> Vec<u8> {
    let mut code = vec![0x51, 0x48, 0x83, 0xEC, 0x20, 0x48, 0xB8]; // push rcx; sub rsp, 20h; mov rax,
    code.extend(first.to_le_bytes());
    code.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x20, 0x59]); // call rax; add rsp, 20h; pop rcx
    code.extend(entry);
    code.extend(far_jump(rest));
    code
}

pub(super) fn contacts(base: usize) -> Guard {
    let stub = before(
        end_contacts as *const () as usize,
        LET_GO.1,
        base.wrapping_add(REST.0),
    );
    Guard {
        switch: "STRATA_FIX_VEHICLE_CONTACTS",
        what: "what a vehicle's wheels touch let go of twice",
        anchors: vec![REST],
        changes: vec![Change::jump(LET_GO.0, LET_GO.1, stub)],
    }
}

/// `insertq xmm0, xmm0, 8, 8`: byte 1 becomes byte 0.
const INSERT: &[u8] = &[0xF2, 0x0F, 0x78, 0xC0, 0x08, 0x08];
/// `vpunpcklbw xmm0, xmm0, xmm0` and a no-op of two bytes. The bytes above the
/// second differ; the mask right behind drops them.
const UNPACK: [u8; 6] = [0xC5, 0xF9, 0x60, 0xC0, 0x66, 0x90];

pub(super) fn sound_flags() -> Guard {
    Guard {
        switch: "STRATA_FIX_SOUND_FLAGS",
        what: "two flags of a sound read without an instruction of one maker",
        anchors: vec![
            // vpand xmm1, xmm0, [the mask]; vmovd xmm0, [rdi+..]
            (
                0x43D_4414,
                &[
                    0xC5, 0xF9, 0xDB, 0x0D, 0xD4, 0x90, 0xDA, 0x01, 0xC5, 0xF9, 0x6E, 0x47, 0x0A,
                ],
            ),
            (
                0x43D_4921,
                &[
                    0xC5, 0xF9, 0xDB, 0x0D, 0xC7, 0x8B, 0xDA, 0x01, 0xC5, 0xF9, 0x6E, 0x47, 0x07,
                ],
            ),
            (
                0x617_D4F0,
                &[2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ),
        ],
        changes: vec![
            Change::patch(0x43D_440E, INSERT, UNPACK),
            Change::patch(0x43D_491B, INSERT, UNPACK),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::code;
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn an_interior_without_bounds_is_an_empty_box() {
        assert_eq!(bounds(0x1000), 0x1070);
        // SAFETY: the static of eight floats.
        let corners = unsafe { *(bounds(0) as *const [f32; 8]) };
        assert!((0..3).all(|axis| corners[axis] > corners[axis + 4]));
        assert_eq!(bounds(0) % 16, 0);
    }

    #[test]
    fn a_page_forgets_only_the_animation_of_another_screen() {
        unsafe extern "system" fn widget_of(reference: usize) -> usize {
            reference
        }
        unsafe extern "system" fn animations_of(widget: usize) -> usize {
            widget + 0x40
        }
        let after = |last: usize, reference: usize| {
            let mut shows = [0usize; ANIMATED / 8 + 1];
            shows[NUMBER / 8] = 5;
            shows[ANIMATIONS / 8] = last;
            shows[ANIMATED / 8] = reference;
            // SAFETY: the test's own words.
            unsafe { forget(shows.as_mut_ptr() as usize, widget_of, animations_of) };
            (shows[NUMBER / 8] as u32, shows[ANIMATIONS / 8])
        };
        assert_eq!(after(0x140, 0x100), (5, 0x140));
        assert_eq!(after(0x940, 0x100), (u32::MAX, 0));
        assert_eq!(after(0x940, 0), (5, 0x940));
        assert_eq!(after(0, 0x100), (5, 0));
    }

    #[test]
    fn only_a_packs_own_registration_gets_no_answer() {
        let entry = [3u8; 16];
        assert_eq!(or_none(entry.as_ptr(), 1), entry.as_ptr());
        assert_eq!(or_none(std::ptr::null(), 1), NONE.as_ptr());
        assert_eq!((NONE[0xE], NONE[0xF]), (0xFF, 0));
        OWN.set(true);
        assert!(or_none(std::ptr::null(), 1).is_null());
        OWN.set(false);
    }

    static ENDED: AtomicU32 = AtomicU32::new(0);
    unsafe extern "system" fn ends(_: usize, how: u32) -> usize {
        ENDED.fetch_add(how, Ordering::Relaxed);
        0
    }

    #[test]
    fn contacts_end_once_and_the_function_goes_on_with_its_argument() {
        let table = [0usize, ends as *const () as usize];
        let object = [table.as_ptr() as usize];
        let mut wheels = [0usize; 0xC8 / 8];
        wheels[0xC0 / 8] = object.as_ptr() as usize;
        // What is left of the function: mov rax, [rcx+0C0h]; add rax, rcx;
        // add rsp, 20h; pop rbx; pop rdi; pop rsi; ret
        let rest = code(&[
            0x48, 0x8B, 0x81, 0xC0, 0, 0, 0, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5F,
            0x5E, 0xC3,
        ])
        .unwrap();
        let stub = code(&before(
            end_contacts as *const () as usize,
            LET_GO.1,
            rest.addr(),
        ))
        .unwrap();
        // SAFETY: the code just written, for this signature.
        let run: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(stub.as_ptr()) };
        let at = wheels.as_mut_ptr() as usize;
        assert_eq!((run(at), run(at)), (at, at));
        assert_eq!(ENDED.load(Ordering::Relaxed), 1);
    }
}
