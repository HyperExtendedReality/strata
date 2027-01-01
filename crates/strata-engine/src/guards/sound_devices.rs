//! The sound outputs of the PC, for [`super::sound_output`]: what an output is,
//! and which others the title's spatial sound can play on. GPL-3.0-or-later.

use std::ffi::c_void;
use std::ptr::{null, null_mut};

use windows_sys::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree};
use windows_sys::core::GUID;

const ENUMERATOR: GUID = GUID::from_u128(0xbcde0395_e52f_467c_8e3d_c4579291692e);
const I_ENUMERATOR: GUID = GUID::from_u128(0xa95664d2_9614_4f35_a746_de8db63617e6);
const I_SPATIAL: GUID = GUID::from_u128(0xbbf8e066_aaaa_49be_9a4d_fd2a858ea27f);

#[repr(C)]
struct Key {
    group: GUID,
    number: u32,
}
/// `PKEY_AudioEndpoint_FormFactor`.
const FORM: Key = Key {
    group: GUID::from_u128(0x1da5d803_d492_4edd_8c23_e0c0ffee7f0e),
    number: 0,
};
/// A `PROPVARIANT`: its kind, then what it holds from byte 8 on.
#[repr(C, align(8))]
struct Value {
    kind: u16,
    rest: [u16; 3],
    number: u32,
    more: [u32; 3],
}
const VT_UI4: u16 = 19;

/// A COM object we hold one reference of.
pub(super) struct Object(*mut c_void);

impl Object {
    fn new(at: *mut c_void, answer: i32) -> Option<Object> {
        (answer >= 0 && !at.is_null()).then_some(Object(at))
    }
    pub(super) fn raw(&self) -> usize {
        self.0 as usize
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: our reference; `Release` is the third of every table.
        unsafe { slot::<unsafe extern "system" fn(*mut c_void) -> u32>(self.0, 2)(self.0) };
    }
}

/// Function `n` of the object's table.
///
/// # Safety
/// `at` is a live COM object whose function `n` is an `F`.
unsafe fn slot<F: Copy>(at: *mut c_void, n: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: by contract.
    unsafe { *((*at.cast::<*const usize>()).add(n).cast::<F>()) }
}

/// The name Windows has for the output `device`.
///
/// # Safety
/// `device` is a live `IMMDevice`.
unsafe fn name(device: *mut c_void) -> Option<Vec<u16>> {
    type GetId = unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> i32;
    let mut text = null_mut();
    // SAFETY: by contract; the text ends with a 0 and is ours to free.
    unsafe {
        if slot::<GetId>(device, 5)(device, &mut text) < 0 || text.is_null() {
            return None;
        }
        let len = (0..4096).take_while(|&i| *text.add(i) != 0).count();
        let name = std::slice::from_raw_parts(text, len).to_vec();
        CoTaskMemFree(text.cast());
        Some(name)
    }
}

/// What kind of output Windows takes it for (`EndpointFormFactor`).
///
/// # Safety
/// `device` is a live `IMMDevice`.
pub(super) unsafe fn form(device: usize) -> Option<u32> {
    type Open = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type Get = unsafe extern "system" fn(*mut c_void, *const Key, *mut Value) -> i32;
    let (device, mut store) = (device as *mut c_void, null_mut());
    // SAFETY: by contract; the store is opened to read, and a number holds
    // nothing that would have to be freed.
    unsafe {
        let answer = slot::<Open>(device, 4)(device, 0, &mut store);
        let store = Object::new(store, answer)?;
        let mut value: Value = std::mem::zeroed();
        let answer = slot::<Get>(store.0, 5)(store.0, &FORM, &mut value);
        (answer >= 0 && value.kind == VT_UI4).then_some(value.number)
    }
}

/// Worn on the head (1), or not (0); the title's own word where Windows does not say.
pub(super) fn headphones(form: Option<u32>, own: u32) -> u32 {
    match form {
        Some(3 | 5) => 1,
        // speakers, line, passed through, S/PDIF, a screen
        Some(1 | 2 | 7 | 8 | 9) => 0,
        _ => own,
    }
}

/// Headphones first, then speakers, other real outputs, and what is none.
fn rank(form: Option<u32>) -> u8 {
    match form {
        Some(3 | 5) => 0,
        Some(1) => 1,
        Some(2 | 6..=9) => 2,
        _ => 3,
    }
}

/// # Safety
/// `device` is a live `IMMDevice`.
unsafe fn has_spatial(device: *mut c_void) -> bool {
    type Activate = unsafe extern "system" fn(
        *mut c_void,
        *const GUID,
        u32,
        *const c_void,
        *mut *mut c_void,
    ) -> i32;
    let mut client = null_mut();
    // SAFETY: by contract; no stream is opened.
    let answer =
        unsafe { slot::<Activate>(device, 3)(device, &I_SPATIAL, CLSCTX_ALL, null(), &mut client) };
    Object::new(client, answer).is_some()
}

/// The outputs in use beside `refused` that offer spatial sound, the best first.
///
/// # Safety
/// `refused` is 0 or a live `IMMDevice`, and COM is set up on this thread.
pub(super) unsafe fn others(refused: usize) -> Vec<(Object, Option<u32>)> {
    type List = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32;
    type Count = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
    type Item = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    let mut found = Vec::new();
    // SAFETY: by contract; each object is live as long as it is held.
    unsafe {
        let refused = (refused != 0)
            .then(|| name(refused as *mut c_void))
            .flatten();
        let mut at = null_mut();
        let answer = CoCreateInstance(&ENUMERATOR, null_mut(), CLSCTX_ALL, &I_ENUMERATOR, &mut at);
        let Some(all) = Object::new(at, answer) else {
            return found;
        };
        // those that play (0) and are plugged in (1)
        let mut at = null_mut();
        let answer = slot::<List>(all.0, 3)(all.0, 0, 1, &mut at);
        let Some(list) = Object::new(at, answer) else {
            return found;
        };
        let mut count = 0;
        if slot::<Count>(list.0, 3)(list.0, &mut count) < 0 {
            return found;
        }
        for i in 0..count.min(64) {
            let mut at = null_mut();
            let answer = slot::<Item>(list.0, 4)(list.0, i, &mut at);
            let Some(device) = Object::new(at, answer) else {
                continue;
            };
            let same = refused.is_some() && name(device.0) == refused;
            if !same && has_spatial(device.0) {
                let form = form(device.raw());
                found.push((device, form));
            }
        }
    }
    found.sort_by_key(|(_, form)| rank(*form));
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_is_worn_counts_as_headphones() {
        assert_eq!([3, 5].map(|f| headphones(Some(f), 0)), [1, 1]);
        assert_eq!([1, 2, 7, 8, 9].map(|f| headphones(Some(f), 1)), [0; 5]);
        assert_eq!((headphones(Some(10), 1), headphones(None, 0)), (1, 0));
        assert!(rank(Some(5)) < rank(Some(1)) && rank(Some(9)) < rank(Some(0)));
        assert_eq!(size_of::<Value>(), 24);
        assert_eq!(std::mem::offset_of!(Value, number), 8);
    }

    #[test]
    fn this_pcs_outputs_are_listed_without_a_fault() {
        use windows_sys::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
        // SAFETY: this test's own thread.
        unsafe {
            CoInitializeEx(null(), COINIT_MULTITHREADED as u32);
            let all = others(0);
            // Without the first one there is one less.
            if let Some((first, _)) = all.first() {
                assert_eq!(others(first.raw()).len(), all.len() - 1);
            }
        }
    }
}
