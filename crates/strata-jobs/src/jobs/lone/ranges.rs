use super::fan::hands;
use crate::jobs::image::{base, call, place, unchanged};
use crate::patching::replace::ReplaceError;
use std::sync::OnceLock;

type Update = unsafe extern "win64" fn(u32, u32);

static UPDATE: OnceLock<Update> = OnceLock::new();

const FEWEST: u32 = 32;

unsafe extern "win64" fn update(kind: u32, most: u32) {
    let most = if hands() > 1 { most.min(FEWEST) } else { most };
    unsafe { UPDATE.get().unwrap()(kind, most) };
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = unchanged(
        0x1222cf0,
        0x1222e03,
        "6f776272319dc7874b8b68e4ccef6fc9b4aa5c2f83d7ca3e294831e495e459be",
    ) && unchanged(
        0x31b7fa0,
        0x31b7fb0,
        "b8c61de0e9dda8b6e8d9650248c3fdb3ada8cea5f28d9275bd5c35d21b4f2f21",
    );
    if !same {
        crate::log::warn!("lone jobs: keeping the title's range length, instructions differ");
        return Ok(());
    }
    let original = unsafe { std::mem::transmute::<usize, Update>(base() + 0x122_2cf0) };
    if UPDATE.set(original).is_err() {
        return Ok(());
    }
    let with = update as *const () as usize;
    let calls = [0x1222cde, 0x21d0b8e, 0x21d0bab, 0x21d0bba]
        .map(|at| call("update_ranges", at, 0x1222cf0, with));
    place("update ranges", &[], &calls)?;
    Ok(())
}
