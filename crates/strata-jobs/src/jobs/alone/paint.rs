use super::calls;
use crate::jobs::image::{Code, place, same, title};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::{__m256i, _mm256_set1_epi8, _mm256_storeu_si256};

const FILL: usize = 0x5f4_0580;
const BLOCK: usize = size_of::<__m256i>();

type Fill = unsafe extern "win64" fn(*mut u8, i32, usize) -> *mut u8;

#[target_feature(enable = "avx")]
unsafe fn stores(to: *mut u8, value: u8, len: usize) {
    let block = _mm256_set1_epi8(value.cast_signed());
    unsafe {
        for at in (0..len - BLOCK).step_by(BLOCK) {
            _mm256_storeu_si256(to.add(at).cast(), block);
        }
        _mm256_storeu_si256(to.add(len - BLOCK).cast(), block);
    }
}

unsafe extern "win64" fn fill(to: *mut u8, value: i32, len: usize) -> *mut u8 {
    unsafe {
        if len < BLOCK {
            return title::<Fill>(FILL)(to, value, len);
        }
        stores(to, value.to_le_bytes()[0], len);
    }
    to
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = [Code(
        0x501_ea20,
        0x501_ec6c,
        "446d00f8c0e1a1962235b3d51f67804e988b777b1409e6d840b54a660740f241",
    )];
    if is_x86_feature_detected!("avx") && same("paint rows", &known) {
        let fill = fill as *const () as usize;
        place(
            "paint_rows",
            &[],
            &calls(
                "paint_rows",
                &[(0x501_eaf2, FILL, fill), (0x501_ebe2, FILL, fill)],
            ),
        )?;
    }
    Ok(())
}
