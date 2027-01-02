use crate::patching::replace::{Call, ReplaceError, patch_group, replace_all};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

const CLEAR: usize = 0x83_fc69;
const CLEARED: usize = 0x7_b99d;
const SWAP: usize = 0x83_fbc0;
const TUNE: usize = 0x50e_5c00;
const FIRST_SWAP: usize = 0x83_fb31;
const FIRST_TUNE: usize = 0x83_fb44;
const LATER_SWAP: usize = 0x50e_5bb6;

const CLEARS_ON_THE_WAY: usize = 0x80d;
const NUMBERS: usize = 0x38;
const IN_PLACE: usize = 0xd4;
const HOLDS_EARLIER: usize = 0xd5;

const SENDS_A_CLEAR: [u8; 23] = [
    0x48, 0x89, 0xf1, 0xba, 0x09, 0x00, 0x00, 0x00, 0x41, 0xb0, 0x01, 0xc6, 0x86, 0x0c, 0x08, 0x00,
    0x00, 0x00, 0xe8, 0x00, 0xbd, 0x83, 0xff,
];
const COUNTS_A_CLEAR: [u8; 23] = [
    0xc6, 0x86, 0x0c, 0x08, 0x00, 0x00, 0x00, 0xf0, 0xfe, 0x86, 0x0d, 0x08, 0x00, 0x00, 0x66, 0x0f,
    0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
];
const FORGETS_ALL_CLEARS: [u8; 7] = [0x44, 0x88, 0x81, 0x0d, 0x08, 0x00, 0x00];
const FORGETS_ONE_CLEAR: [u8; 7] = [0xf0, 0xfe, 0x89, 0x0d, 0x08, 0x00, 0x00];

type Step = unsafe extern "win64" fn(usize, usize, usize, usize);

static BASE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn swap(chain: usize, effects: usize, group: usize, values: usize) {
    unsafe {
        let holds_earlier = ((chain + HOLDS_EARLIER) as *const u8).read() != 0;
        let clears = AtomicU8::from_ptr((group + CLEARS_ON_THE_WAY) as *mut u8);
        if !holds_earlier && clears.load(Ordering::Acquire) != 0 {
            return;
        }
        let original: Step = std::mem::transmute(BASE.load(Ordering::Relaxed) + SWAP);
        original(chain, effects, group, values);
    }
}

unsafe extern "win64" fn tune(group: usize, values: usize, effects: usize, numbers: usize) {
    unsafe {
        if ((numbers - NUMBERS + IN_PLACE) as *const u8).read() == 0 {
            return;
        }
        let original: Step = std::mem::transmute(BASE.load(Ordering::Relaxed) + TUNE);
        original(group, values, effects, numbers);
    }
}

fn call(name: &'static str, base: usize, at: usize, target: usize, with: usize) -> Call<'static> {
    let [a, b, c, d] = (target as i32 - at as i32 - 5).to_le_bytes();
    Call {
        name,
        at: base + at,
        expected: [0xe8, a, b, c, d],
        with,
    }
}

pub unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let holds = |at: usize, code: &[u8]| {
        (unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) }) == code
    };
    if !holds(CLEAR, &SENDS_A_CLEAR) || !holds(CLEARED, &FORGETS_ALL_CLEARS) {
        crate::log::warn!("sound effects: keeping the title's own chains, instructions differ");
        return Ok(());
    }
    BASE.store(base, Ordering::Relaxed);
    let (swap, tune) = (swap as *const () as usize, tune as *const () as usize);
    let calls = [
        call("first_effects", base, FIRST_SWAP, SWAP, swap),
        call("first_effect_values", base, FIRST_TUNE, TUNE, tune),
        call("later_effects", base, LATER_SWAP, SWAP, swap),
    ];
    let counts = [
        (base + CLEAR, &COUNTS_A_CLEAR[..]),
        (base + CLEARED, &FORGETS_ONE_CLEAR[..]),
    ];
    let placed = unsafe {
        patch_group("effect_clears", counts).and_then(|()| replace_all(&[], &calls).map(drop))
    };
    match placed {
        Err(error) if !matches!(error, ReplaceError::NotPutBack { .. }) => {
            crate::log::warn!(%error, "sound effects: keeping the title's own chains");
            Ok(())
        }
        placed => placed,
    }
}
