use crate::jobs::image::base;
use crate::patching::near;
use crate::patching::replace::{ReplaceError, patch_group};

#[repr(C)]
pub(super) struct Regs {
    pub(super) r15: usize,
    pub(super) r14: usize,
    pub(super) r13: usize,
    pub(super) r12: usize,
    pub(super) r11: usize,
    pub(super) r10: usize,
    pub(super) r9: usize,
    pub(super) r8: usize,
    pub(super) rdi: usize,
    pub(super) rsi: usize,
    pub(super) rbp: usize,
    pub(super) rbx: usize,
    pub(super) rdx: usize,
    pub(super) rcx: usize,
    pub(super) rax: usize,
}

impl Regs {
    pub(super) fn rsp(&self) -> usize {
        std::ptr::from_ref(self) as usize + size_of::<Self>()
    }
}

pub(super) type Visit = unsafe extern "win64" fn(&mut Regs);

pub(super) struct Point {
    pub(super) at: usize,
    pub(super) bytes: &'static [u8],
    pub(super) kept: &'static [u8],
    pub(super) unless: &'static [u8],
    pub(super) quick: Option<Quick>,
    pub(super) visit: Visit,
}

#[derive(Clone, Copy)]
pub(super) struct Quick {
    pub(super) counter: &'static [u8],
    pub(super) result: u8,
    pub(super) spare: u8,
    pub(super) own: fn() -> Option<i32>,
}

impl Quick {
    fn code(&self, code: &mut Vec<u8>) -> Option<usize> {
        let own = (self.own)()?;
        let (result, spare) = (self.result, self.spare);
        let slot = |field: i32| (own + field).to_le_bytes();
        code.extend([0x65, 0x48, 0x8b, 0x04 | spare << 3, 0x25]);
        code.extend(slot(0));
        code.extend(self.counter);
        code.extend([0x48, 0x39, 0xc0 | spare << 3 | result]);
        code.extend([0x75, 31]);
        code.extend([0x65, 0x8b, 0x04 | result << 3, 0x25]);
        code.extend(slot(8));
        code.extend([0x65, 0x3b, 0x04 | result << 3, 0x25]);
        code.extend(slot(12));
        code.extend([0x73, 13]);
        code.extend([0x65, 0xff, 0x04, 0x25]);
        code.extend(slot(8));
        code.extend([0xe9, 0, 0, 0, 0]);
        Some(code.len())
    }
}

const SAVE: [u8; 23] = [
    0x50, 0x51, 0x52, 0x53, 0x55, 0x56, 0x57, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, 0x41,
    0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
];
const RESTORE: [u8; 23] = [
    0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58,
    0x5f, 0x5e, 0x5d, 0x5b, 0x5a, 0x59, 0x58,
];
const ENTER: [u8; 17] = [
    0x48, 0x89, 0xe1, 0x48, 0x89, 0xe3, 0x48, 0x81, 0xec, 0x80, 0, 0, 0, 0x48, 0x83, 0xe4, 0xf0,
];
const VECTORS: u8 = 6;

fn vectors(code: &mut Vec<u8>, opcode: u8) {
    for vector in 0..VECTORS {
        code.extend([
            0xc5,
            0xf8,
            opcode,
            0x44 | vector << 3,
            0x24,
            0x20 + vector * 16,
        ]);
    }
}

fn stub(stub: usize, point: &Point) -> Option<Vec<u8>> {
    let mut code = Vec::with_capacity(256);
    let mut skip = point.quick.and_then(|quick| quick.code(&mut code));
    if !point.unless.is_empty() {
        code.extend(point.unless);
        code.extend([0x0f, 0x85, 0, 0, 0, 0]);
        skip = Some(code.len());
    }
    code.extend(SAVE);
    code.extend(ENTER);
    vectors(&mut code, 0x29);
    code.extend([0x48, 0xb8]);
    code.extend((point.visit as usize).to_le_bytes());
    code.extend([0xff, 0xd0]);
    vectors(&mut code, 0x28);
    code.extend([0x48, 0x89, 0xdc]);
    code.extend(RESTORE);
    if let Some(from) = skip {
        let over = (code.len() - from) as u32;
        code[from - 4..from].copy_from_slice(&over.to_le_bytes());
    }
    code.extend(point.kept);
    let back = base() + point.at + point.bytes.len();
    code.extend(near::jump(stub + code.len(), back)?);
    Some(code)
}

pub(super) fn place(name: &'static str, points: &[Point]) -> Result<bool, ReplaceError> {
    let mut changes = Vec::with_capacity(points.len());
    for point in points {
        let at = base() + point.at;
        let found = unsafe { std::slice::from_raw_parts(at as *const u8, point.bytes.len()) };
        if found != point.bytes {
            crate::log::warn!(
                name,
                "herds: keeping the title's loop, +{:x} differs",
                point.at
            );
            return Ok(false);
        }
        let Some(jump) =
            near::emit_near_stub_reaching(name, at, at..at + point.bytes.len(), |at| {
                stub(at, point)
            })
        else {
            crate::log::warn!(name, "herds: keeping the title's loop, no room near it");
            return Ok(false);
        };
        let mut new = vec![0xcc; point.bytes.len()];
        new[..jump.len()].copy_from_slice(&jump);
        changes.push((at, new));
    }
    let changes = changes.iter().map(|(at, new)| (*at, new.as_slice()));
    match unsafe { patch_group(name, changes) } {
        Ok(()) => Ok(true),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            crate::log::warn!(%error, name, "herds: keeping the title's loop");
            Ok(false)
        }
    }
}
