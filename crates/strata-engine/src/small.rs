//! Changes of a few bytes. GPL-3.0-or-later.

use crate::sites::{Load, hooks};

fn place(switch: &str, load: Option<Load>, base: usize, what: &str) {
    if crate::off(switch) {
        crate::log::info!("{what}: off ({switch}=0)");
        return;
    }
    let Some(l) = load else { return };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`,
    // none of whose code runs yet; the bytes are compared before the write.
    match unsafe { crate::detour::patch(base + l.rva, l.old, l.new) } {
        Ok(()) => crate::log::info!("{what} (title+{:#x})", l.rva),
        Err(e) => crate::log::warn!("{what}: not placed: {e}"),
    }
}

/// The mixer gives the stream manager's lock back when it has no output.
pub fn audio_mix_unlock(hash: &str, base: usize) {
    let load = hooks(hash).and_then(|h| h.audio_mix_unlock);
    place(
        "STRATA_AUDIO_MIX_UNLOCK",
        load,
        base,
        "audio mix unlocks when it has no output",
    );
}

/// Motion vectors follow the camera through fast turns: the title's limit on
/// its turn between frames, made for 30 frames a second, is left out.
pub fn turn_limit(hash: &str, base: usize) {
    let load = hooks(hash).and_then(|h| h.turn_limit);
    place(
        "STRATA_TURN_LIMIT_FIX",
        load,
        base,
        "motion vectors follow the camera through fast turns",
    );
}
