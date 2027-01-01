//! Faults of the title itself, each with a switch of its own ([`Fix`]). A fix
//! that is off installs nothing: no hook, no patch, no check in a frame.
//! GPL-3.0-or-later.
//!
//! - slow frames, event pool, probe grid, underwater glass, shadow effect:
//!   a few bytes of one place each;
//! - probe queues: one step of a loop, written again in place;
//! - part list: the order of three stores, written again in place;
//! - hair sun shadow: one test, written again in place;
//! - the rest: the module of their name, listed at [`Fix`];
//! - weather and dry rain share one detour of the weather update, once a
//!   frame on the title's own update thread: [`weather`] looks before the
//!   title's update, [`rain`] after it.

mod broken_halves;
mod detail;
mod drop_fade;
mod empty_request;
mod exposure;
mod file_type;
mod first_move;
mod fix;
mod fog;
mod frame_pool;
mod full_reflections;
mod half_placed;
mod install;
mod lamp_maps;
mod light_cache;
mod missing_part;
mod model_key;
mod photo_flash;
mod rain;
mod reflections;
mod reset_pass;
mod rope_step;
mod save_wait;
mod script_end;
mod sites;
#[cfg(test)]
mod tests;
mod title_lock;
mod unsubscribe;
mod view_edges;
mod water_step;
mod weather;
mod weather_tables;

use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) use fix::Fix;
pub(crate) use install::install;

/// Ends the title, as its own code does at these places, and says why. Only
/// where there is nothing the title could go on with.
#[cold]
fn stop(why: &str) -> ! {
    crate::log::error!("title faults: the title cannot go on: {why}");
    std::process::abort()
}

/// The title's own function behind a detour.
fn own(slot: &AtomicUsize) -> usize {
    match slot.load(Ordering::Acquire) {
        0 => stop("a hook runs that was not installed"),
        address => address,
    }
}

/// The weather update's displaced entry, set by its detour.
static WEATHER_UPDATE: AtomicUsize = AtomicUsize::new(0);

/// In place of the title's weather update `void()`.
extern "system" fn weather_update() {
    weather::before_update();
    // SAFETY: the update as the title wrote it, no argument and no result.
    let update: extern "system" fn() =
        unsafe { std::mem::transmute::<usize, extern "system" fn()>(own(&WEATHER_UPDATE)) };
    update();
    rain::after_update();
}

/// Says once that a fault was met and `fix` stood in for it.
fn acted(first: &Once, fix: Fix) {
    first.call_once(
        || crate::log::info!(fix = % fix.switch(), "title faults: a fault of the title was met"),
    );
}

/// One value of the title's memory.
///
/// # Safety
/// `at` is mapped, readable and aligned for `T`, which any bytes make.
unsafe fn read<T: Copy>(at: usize) -> T {
    // SAFETY: by this function's contract.
    unsafe { (at as *const T).read_volatile() }
}

/// Whether a mission runs, or a mission or cutscene has a preset that owns
/// the sky (the preset manager's active count, u32 at +4).
///
/// # Safety
/// The two globals of the verified image, on the title's update thread.
unsafe fn scripted(on_mission: usize, preset_manager: usize) -> bool {
    // SAFETY: by this function's contract; the manager lives for the run.
    unsafe {
        let manager: usize = read(preset_manager);
        read::<u8>(on_mission) != 0 || (manager != 0 && read::<u32>(manager + 4) != 0)
    }
}
