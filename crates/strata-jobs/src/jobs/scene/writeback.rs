use crate::jobs::image::{base, kept, read};
use crate::patching::replace::{ReplaceError, patch_group};

const REST: usize = 0x4e4_b675;
const HEAD: [u8; 11] = [
    0x48, 0x83, 0xe1, 0xc0, 0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00,
];
const LINE: [u8; 4] = [0x66, 0x0f, 0xae, 0x31];
const TAIL: [u8; 10] = [0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3, 0xc3];
const RETURN: u8 = 0xc3;

fn known(rest: &[u8; 25]) -> bool {
    rest[..11] == HEAD && (rest[11..15] == LINE || rest[11..15] == [0x90; 4]) && rest[15..] == TAIL
}

pub(super) fn install() -> Result<(), ReplaceError> {
    if known(&unsafe { read::<[u8; 25]>(base() + REST) }) {
        kept("scene writeback", unsafe {
            patch_group("scene writeback", [(base() + REST, &[RETURN][..])])
        })?;
    }
    Ok(())
}
