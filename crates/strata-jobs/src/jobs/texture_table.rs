use super::image::{base, kept};
use crate::patching::replace::{ReplaceError, patch_group};

struct Reader {
    at: usize,
    claim: &'static [u8],
    past: usize,
}

const READERS: [Reader; 3] = [
    Reader {
        at: 0x13_47ab,
        claim: &[0x8d, 0x48, 0xff, 0xf0, 0x41, 0x0f, 0xb1, 0x0e],
        past: 0x13_47c0,
    },
    Reader {
        at: 0x335_5205,
        claim: &[0x8d, 0x48, 0xff, 0xf0, 0x0f, 0xb1, 0x0b],
        past: 0x335_5217,
    },
    Reader {
        at: 0x335_5355,
        claim: &[0x8d, 0x48, 0xff, 0xf0, 0x0f, 0xb1, 0x0b],
        past: 0x335_5367,
    },
];

impl Reader {
    fn holds(&self) -> bool {
        let at = (base() + self.at) as *const u8;
        unsafe { std::slice::from_raw_parts(at, self.claim.len()) == self.claim }
    }

    fn jump(&self) -> Vec<u8> {
        let mut code = vec![0xcc; self.claim.len()];
        code[..2].copy_from_slice(&[0xeb, (self.past - self.at - 2) as u8]);
        code
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    if !READERS.iter().all(Reader::holds) {
        crate::log::warn!("texture table: keeping the title's readers, instructions differ");
        return Ok(());
    }
    let jumps = READERS.map(|reader| (base() + reader.at, reader.jump()));
    let jumps = jumps.iter().map(|(at, code)| (*at, code.as_slice()));
    kept("texture table", unsafe {
        patch_group("texture table", jumps)
    })?;
    Ok(())
}
