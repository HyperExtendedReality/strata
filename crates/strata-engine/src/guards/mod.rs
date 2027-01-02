//! Crashes, endless waits and a few needless jumps of the title's streaming, each with a switch of its own
//! (its name with `=0` leaves the place as it is). Unlike the fixes of
//! [`crate::title_faults`], these are short pieces of machine code that test
//! what the title's code takes for granted and then go on with it.
//! GPL-3.0-or-later.

mod answers;
mod batch_list;
mod constant_heap;
mod entity_lookup;
mod file_streams;
mod half_gone;
mod job_overflow;
mod leg_bound;
mod loading_draw;
mod missing;
mod model_slots;
mod pair_lookup;
mod rooms;
pub mod scene_queue;
mod small_pools;
mod soft_bodies;
mod sound_devices;
mod sound_output;
mod steady_places;
mod streaming;
mod task_delete;
#[cfg(test)]
mod testing;
mod world_clear;

pub(crate) use answers::registers_a_pack;

use std::sync::atomic::AtomicUsize;

use crate::detour::{call_stub, detour, jump_stub, patch};
use crate::{Result, bail};

/// How a place is changed.
enum Code {
    /// A jump to this stub, which jumps back itself.
    Jump(Vec<u8>),
    /// A call of this stub.
    Call(Vec<u8>),
    /// A jump to this function of ours; the title's own stays callable at the
    /// address put in the slot.
    Detour(usize, &'static AtomicUsize),
    /// These bytes, as many as were there.
    Patch(Vec<u8>),
}

struct Change {
    at: usize,
    old: &'static [u8],
    code: Code,
}

impl Change {
    fn jump(at: usize, old: &'static [u8], stub: impl Into<Vec<u8>>) -> Self {
        let code = Code::Jump(stub.into());
        Self { at, old, code }
    }
    fn call(at: usize, old: &'static [u8], stub: impl Into<Vec<u8>>) -> Self {
        let code = Code::Call(stub.into());
        Self { at, old, code }
    }
    /// `old` holds no operand relative to its place.
    fn detour(at: usize, old: &'static [u8], hook: usize, original: &'static AtomicUsize) -> Self {
        let code = Code::Detour(hook, original);
        Self { at, old, code }
    }
    fn patch(at: usize, old: &'static [u8], new: impl Into<Vec<u8>>) -> Self {
        let code = Code::Patch(new.into());
        Self { at, old, code }
    }
}

struct Guard {
    switch: &'static str,
    what: &'static str,
    /// Code that has to be there, changed or only relied on.
    anchors: Vec<(usize, &'static [u8])>,
    changes: Vec<Change>,
}

/// Puts one guard in, or leaves the image as it was.
///
/// # Safety
/// The guard's places are mapped at `base` and none of that code runs yet.
unsafe fn put(base: usize, guard: &Guard) -> Result<()> {
    let places = guard.changes.iter().map(|c| (c.at, c.old));
    for (at, bytes) in guard.anchors.iter().copied().chain(places) {
        // SAFETY: a place of the mapped image.
        let now =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(at) as *const u8, bytes.len()) };
        if now != bytes {
            bail!("title+{at:#x} holds other code");
        }
    }
    for (done, change) in guard.changes.iter().enumerate() {
        let at = base.wrapping_add(change.at);
        // SAFETY: compared above; the stubs do the work of what they replace
        // and keep every register that is still needed.
        let written = unsafe {
            match &change.code {
                Code::Jump(stub) => jump_stub(at, change.old, stub),
                Code::Call(stub) => call_stub(at, change.old, stub),
                Code::Detour(hook, original) => detour(at, change.old, &[], *hook, original),
                Code::Patch(new) => patch(at, change.old, new),
            }
        };
        if let Err(e) = written {
            for change in guard.changes[..done].iter().rev() {
                let at = base.wrapping_add(change.at);
                // SAFETY: written a moment ago, and not run since.
                unsafe {
                    let now = std::slice::from_raw_parts(at as *const u8, change.old.len());
                    let _ = patch(at, &now.to_vec(), change.old);
                }
            }
            bail!("title+{:#x}: {e}", change.at);
        }
    }
    Ok(())
}

/// Puts in every guard that is not switched off.
///
/// # Safety
/// `base` is the title's image of `size` bytes, the build the places are
/// for, and none of its code has run.
pub(crate) unsafe fn install(base: usize, size: usize) {
    let guards: [(&str, &dyn Fn() -> Option<Guard>); 32] = [
        ("STRATA_FIX_LEG_BOUND", &|| Some(leg_bound::guard(base))),
        ("STRATA_FIX_SOFT_BODIES", &|| Some(soft_bodies::guard(base))),
        ("STRATA_FIX_PAIR_LOOKUP", &|| Some(pair_lookup::guard(base))),
        ("STRATA_FIX_ENTITY_LOOKUP", &|| {
            Some(entity_lookup::guard(base))
        }),
        ("STRATA_FIX_SCENE_QUEUE", &|| scene_queue::guard(base, size)),
        ("STRATA_FIX_JOB_OVERFLOW", &|| {
            Some(job_overflow::guard(base))
        }),
        ("STRATA_FIX_TASK_DELETE", &|| Some(task_delete::guard(base))),
        ("STRATA_FIX_WORLD_CLEAR", &|| Some(world_clear::guard(base))),
        ("STRATA_FIX_WHEEL_GROUND", &|| Some(missing::wheels())),
        ("STRATA_FIX_JUNCTION", &|| Some(missing::junctions())),
        ("STRATA_FIX_VEHICLE_SEARCH", &|| {
            Some(missing::vehicle_search())
        }),
        ("STRATA_FIX_ENTITY_PARTS", &|| Some(missing::parts())),
        ("STRATA_FIX_INTERIOR_BOUNDS", &|| Some(answers::interiors())),
        ("STRATA_FIX_PAGE_ANIMATION", &|| Some(answers::pages(base))),
        ("STRATA_FIX_ENTRY_TYPE", &|| Some(answers::types(base))),
        ("STRATA_FIX_VEHICLE_CONTACTS", &|| {
            Some(answers::contacts(base))
        }),
        ("STRATA_FIX_SOUND_FLAGS", &|| Some(answers::sound_flags())),
        ("STRATA_FIX_JOB_ROOM", &|| Some(rooms::job_room(base))),
        ("STRATA_FIX_OBJECT_ROOM", &|| Some(rooms::object_room(base))),
        ("STRATA_FIX_RELEASE_LISTS", &|| {
            rooms::release_lists(base, size)
        }),
        ("STRATA_FIX_STEADY_PLACES", &|| {
            Some(steady_places::guard(base))
        }),
        ("STRATA_FIX_FADE_IN", &|| Some(streaming::fade_in())),
        ("STRATA_FIX_AIM_RANGE", &|| Some(streaming::aim_range(base))),
        ("STRATA_FIX_RAY_STEPS", &|| Some(streaming::ray_steps(base))),
        ("STRATA_FIX_EVENT_POOL", &|| Some(small_pools::guard(base))),
        ("STRATA_FIX_HALF_GONE", &|| Some(half_gone::guard(base))),
        ("STRATA_FIX_MODEL_SLOTS", &|| Some(model_slots::guard(base))),
        ("STRATA_FIX_LOADING_DRAW", &|| {
            Some(loading_draw::guard(base))
        }),
        ("STRATA_FIX_SOUND_OUTPUT", &|| {
            Some(sound_output::guard(base))
        }),
        ("STRATA_FIX_BATCH_LIST", &|| Some(batch_list::guard(base))),
        ("STRATA_FIX_CONSTANT_HEAP", &|| {
            Some(constant_heap::guard(base))
        }),
        ("STRATA_FIX_FILE_STREAMS", &|| {
            Some(file_streams::guard(base))
        }),
    ];
    let mut placed = 0;
    for (switch, guard) in guards {
        if crate::off(switch) {
            continue;
        }
        let Some(guard) = guard() else {
            crate::log::warn!("{switch}: no memory near the title's image");
            continue;
        };
        debug_assert_eq!(switch, guard.switch);
        // SAFETY: the caller's promise; every place is compared first.
        match unsafe { put(base, &guard) } {
            Ok(()) => placed += 1,
            Err(e) => crate::log::warn!("{switch} ({}) is left out: {e}", guard.what),
        }
    }
    crate::log::info!("guards: {placed} of the title's crashes and endless waits are guarded");
}
