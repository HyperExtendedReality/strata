mod kept;

use super::image::{Code, call, place, same, shipped, title};
use crate::patching::replace::ReplaceError;
use std::sync::OnceLock;

const UPDATED: usize = 0x53_7580;

type Update = unsafe extern "win64" fn(*const u8) -> u32;

static UPDATE: OnceLock<Update> = OnceLock::new();

unsafe extern "win64" fn update(entity: *const u8) -> u32 {
    kept::settle();
    unsafe { UPDATE.get().unwrap()(entity) }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let code = [Code(
        UPDATED,
        0x53_89cc,
        "e2f0a4241d616d5a4fe14f77133b596ffbb8acd2d211201dfe7b374741b0c9ae",
    )];
    if !same("idle locks", &code) || UPDATE.set(unsafe { title(UPDATED) }).is_err() {
        return Ok(());
    }
    let with = update as *const () as usize;
    place(
        "idle locks",
        &[],
        &[call("idle_locks", 0x52f_4070, UPDATED, with)],
    )?;
    unsafe {
        kept::install(base, |at, len, bytes| {
            blake3::hash(&shipped(at, at + len)).as_bytes()[..8] == bytes.to_be_bytes()
        })
    }
}
