//! Suppresses the title's 3-frame auto-exposure adaptation reset when opening
//! or closing the in-game phone modifier (`0x89fc4a95`), leaving all other
//! script modifiers unchanged.
//!
//! Gated by `STRATA_PHONE_EXPOSURE` (default `1`, `=0` disables).

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const SET_RVA: usize = 0x03c2_3680;
const CLEAR_RVA: usize = 0x03c3_5f40;
const LOOKUP_RVA: usize = 0x0068_2040;
const EXPOSURE_REQUEST_RVA: usize = 0x05b7_d8f0;

const MODIFIER_TABLE_RVA: usize = 0x0ab4_68c0;
const MODIFIER_INDEX_RVA: usize = 0x0ab4_bb04;
const MODIFIER_SECONDARY_RVA: usize = 0x0ab4_bb0c;
const MODIFIER_TRANSITION_RVA: usize = 0x0ab4_bb18;

const PHONE_HASH: u32 = 0x89fc_4a95;
const UNSET: i32 = -1;
const RESET_FRAMES: u32 = 3;

const SET_ENTRY: &[u8] = &[
    0x48, 0x83, 0xec, 0x28, 0x89, 0xca, 0x48, 0x8d, 0x0d, 0x33, 0x32, 0xf2, 0x06, 0xe8, 0xae, 0xe9,
    0xa5, 0xfc, 0x89, 0x05, 0x6c, 0x84, 0xf2, 0x06, 0xc7, 0x05, 0x6a, 0x84, 0xf2, 0x06, 0xff, 0xff,
    0xff, 0xff, 0xb9, 0x03, 0x00, 0x00, 0x00, 0x48, 0x83, 0xc4, 0x28, 0xe9, 0x40, 0xa2, 0xf5, 0x01,
];
const CLEAR_ENTRY: &[u8] = &[
    0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x80, 0x3f, 0xb9, 0x03, 0x00, 0x00, 0x00, 0x48,
    0x89, 0x05, 0xae, 0x5b, 0xf1, 0x06, 0xc7, 0x05, 0xac, 0x5b, 0xf1, 0x06, 0xff, 0xff, 0xff, 0xff,
    0xc6, 0x05, 0xb1, 0x5b, 0xf1, 0x06, 0x00, 0xe9, 0x84, 0x79, 0xf4, 0x01,
];
const SET_HEAD: [u8; 6] = [0x48, 0x83, 0xec, 0x28, 0x89, 0xca];
const CLEAR_HEAD: [u8; 10] = [0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x80, 0x3f];

const SIGNATURES: [(usize, &[u8]); 4] = [
    (SET_RVA, SET_ENTRY),
    (CLEAR_RVA, CLEAR_ENTRY),
    (
        LOOKUP_RVA,
        &[
            0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0xe8, 0xd3, 0x2c, 0xe1, 0xff,
        ],
    ),
    (
        EXPOSURE_REQUEST_RVA,
        &[0x89, 0x0d, 0x0a, 0xbf, 0xad, 0x01, 0xc3],
    ),
];

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_SET: AtomicUsize = AtomicUsize::new(0);
static ORIG_CLEAR: AtomicUsize = AtomicUsize::new(0);

type ResolveFn = unsafe extern "system" fn(*const u8, u32) -> i32;
type RequestFn = unsafe extern "system" fn(u32);

#[repr(C, packed)]
struct Modifier {
    index: i32,
    strength: f32,
}

fn signature_mismatch(mut matches: impl FnMut(usize, &[u8]) -> bool) -> Option<usize> {
    SIGNATURES
        .into_iter()
        .find_map(|(rva, bytes)| (!matches(rva, bytes)).then_some(rva))
}

fn request_on_set(hash: u32, selected: i32) -> Option<u32> {
    (hash != PHONE_HASH || selected == UNSET).then_some(RESET_FRAMES)
}

fn request_on_clear(selected: i32, phone_index: impl FnOnce() -> i32) -> Option<u32> {
    (selected == UNSET || selected != phone_index()).then_some(RESET_FRAMES)
}

unsafe fn resolve(base: usize, hash: u32) -> i32 {
    // SAFETY: installer verified the resolver and its table reference.
    let lookup: ResolveFn = unsafe { std::mem::transmute(base + LOOKUP_RVA) };
    unsafe { lookup((base + MODIFIER_TABLE_RVA) as *const u8, hash) }
}

unsafe fn request(base: usize, frames: Option<u32>) {
    if let Some(frames) = frames {
        // SAFETY: installer verified the exposure request function.
        let setter: RequestFn = unsafe { std::mem::transmute(base + EXPOSURE_REQUEST_RVA) };
        unsafe { setter(frames) };
    }
}

unsafe extern "system" fn set_modifier(hash: u32) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified image and script-thread ownership match the original entry.
    unsafe {
        let index = resolve(base, hash);
        ((base + MODIFIER_INDEX_RVA) as *mut i32).write_volatile(index);
        ((base + MODIFIER_SECONDARY_RVA) as *mut i32).write_volatile(UNSET);
        request(base, request_on_set(hash, index));
    }
}

unsafe extern "system" fn clear_modifier() {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified image and script-thread ownership match the original entry.
    unsafe {
        let index = ((base + MODIFIER_INDEX_RVA) as *const i32).read_volatile();
        let frames = request_on_clear(index, || resolve(base, PHONE_HASH));
        ((base + MODIFIER_INDEX_RVA) as *mut Modifier).write_volatile(Modifier {
            index: UNSET,
            strength: 1.0,
        });
        ((base + MODIFIER_SECONDARY_RVA) as *mut i32).write_volatile(UNSET);
        ((base + MODIFIER_TRANSITION_RVA) as *mut u8).write_volatile(0);
        request(base, frames);
    }
}

/// Installs the phone exposure reset fix on the verified retail build.
///
/// # Safety
/// `base` is the mapped image of `size` bytes, and no title code has run.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if crate::off("STRATA_PHONE_EXPOSURE") || !hash.eq_ignore_ascii_case(crate::RETAIL_BUILD) {
        return;
    }
    let needed = SIGNATURES
        .iter()
        .map(|(rva, bytes)| rva + bytes.len())
        .max()
        .unwrap_or(0);
    if size < needed {
        crate::log::warn!("phone exposure left out: image too short");
        return;
    }
    // SAFETY: verified bounds above, mapped before title threads start.
    if let Some(rva) = signature_mismatch(|rva, expected| unsafe {
        std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected
    }) {
        crate::log::warn!("phone exposure left out: unexpected code at +{rva:#x}");
        return;
    }
    IMAGE_BASE.store(base, Relaxed);
    // SAFETY: both entries were verified above, and `detour` runs before title threads start.
    unsafe {
        if let Err(e) = crate::detour::detour(
            base + SET_RVA,
            &SET_HEAD,
            &[],
            set_modifier as *const () as usize,
            &ORIG_SET,
        ) {
            crate::log::warn!("phone exposure left out: set detour failed: {e}");
            return;
        }
        if let Err(e) = crate::detour::detour(
            base + CLEAR_RVA,
            &CLEAR_HEAD,
            &[],
            clear_modifier as *const () as usize,
            &ORIG_CLEAR,
        ) {
            crate::log::warn!("phone exposure: clear detour failed: {e}");
            return;
        }
    }
    crate::log::info!("phone exposure: installed");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_changed_instructions_anywhere_in_checked_sites() {
        let mut image = SIGNATURES.map(|(rva, bytes)| (rva, bytes.to_vec()));
        let check = |image: &[(usize, Vec<u8>)]| {
            signature_mismatch(|rva, expected| {
                image
                    .iter()
                    .any(|(address, bytes)| *address == rva && bytes == expected)
            })
        };
        assert_eq!(check(&image), None);
        for i in 0..image.len() {
            let byte = image[i].1.len() - 1;
            image[i].1[byte] ^= 1;
            assert_eq!(check(&image), Some(image[i].0));
            image[i].1[byte] ^= 1;
        }
    }

    #[test]
    fn opening_and_closing_phone_preserve_adaptation() {
        let phone_index = 42;
        assert_eq!(request_on_set(PHONE_HASH, phone_index), None);
        assert_eq!(request_on_clear(phone_index, || phone_index), None);
    }

    #[test]
    fn unrelated_and_unresolved_modifiers_keep_reset() {
        assert_eq!(request_on_set(1, 42), Some(RESET_FRAMES));
        assert_eq!(request_on_set(PHONE_HASH, UNSET), Some(RESET_FRAMES));
        assert_eq!(request_on_clear(2, || 42), Some(RESET_FRAMES));
        assert_eq!(request_on_clear(2, || UNSET), Some(RESET_FRAMES));
        assert_eq!(
            request_on_clear(UNSET, || panic!("no active modifier")),
            Some(RESET_FRAMES)
        );
    }
}
