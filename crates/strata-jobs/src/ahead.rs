mod code;
mod deep;
mod sites;

use std::sync::atomic::AtomicU32;

use crate::patching::near;
use crate::patching::prologue::Prologue;
use crate::patching::replace::patch_group;
use code::Code;
use deep::DEEP;
use sites::{KEPT_IN_L2, SITES, Site};

const IMAGE: usize = 0xb10_0000;
/// Faults a place may have before it reads ahead no more: each costs microseconds.
const CAUGHT_MOST: i32 = 1_000;
const PLACES: usize = SITES.len() + DEEP.len();
static CAUGHT: [AtomicU32; PLACES] = [const { AtomicU32::new(0) }; PLACES];

fn sites() -> impl Iterator<Item = (&'static Site, &'static AtomicU32)> {
    SITES.iter().chain(&DEEP).zip(&CAUGHT)
}

fn holds(at: usize, bytes: &[u8]) -> bool {
    unsafe { std::slice::from_raw_parts(at as *const u8, bytes.len()) == bytes }
}

fn place(base: usize, site: &Site, caught: &'static AtomicU32) -> Result<(), String> {
    let at = base + site.at;
    let back = at + site.bytes.len();
    if !holds(at, site.bytes) {
        return Err("other code is there".to_owned());
    }
    let moved = Prologue::decode(at, site.bytes).ok_or("its instructions cannot be moved")?;
    let mut guarded = 0..0;
    let jump =
        near::emit_near_stub_reaching("title data read ahead", at, base..base + IMAGE, |stub| {
            let mut code = Code::new(stub, base);
            code.while_below(caught.as_ptr() as usize, CAUGHT_MOST, site.free);
            let start = code.place();
            (site.ahead)(&mut code);
            guarded = start..code.place();
            code.end();
            let mut bytes = code.finish()?;
            moved.emit(stub, &mut bytes)?;
            bytes.extend(near::jump(stub + bytes.len(), back)?);
            Some(bytes)
        })
        .ok_or("no room near the title")?;
    crate::host::fault::guard_counted(guarded.start, guarded.end, guarded.end, caught)?;
    let mut new = vec![0xcc; site.bytes.len()];
    new[..5].copy_from_slice(&jump);
    unsafe { patch_group("title data read ahead", [(at, &new[..])]) }
        .map_err(|error| error.to_string())
}

fn keep_in_l2(base: usize) -> Result<(), String> {
    let mut new = Vec::new();
    for &(rva, bytes) in KEPT_IN_L2 {
        if holds(base + rva, bytes) {
            let mut bytes = bytes.to_vec();
            let operand = bytes
                .iter()
                .position(|&byte| byte == 0x18)
                .map_or(0, |opcode| opcode + 1);
            bytes[operand] |= 0x08;
            new.push((base + rva, bytes));
        }
    }
    unsafe {
        patch_group(
            "title data kept in L2",
            new.iter().map(|(at, bytes)| (*at, &bytes[..])),
        )
    }
    .map_err(|error| error.to_string())
}

pub fn install(base: usize) {
    for (site, caught) in sites() {
        if let Err(why) = place(base, site, caught) {
            crate::log::warn!(
                at = format_args!("{:#x}", site.at),
                why,
                "keeping the title's reads as they are"
            );
        }
    }
    if let Err(why) = keep_in_l2(base) {
        crate::log::warn!(why, "keeping the title's prefetches out of L2");
    }
}
