//! Loops of the title's own update and recording jobs, each rewritten where it
//! stands to do the same in fewer cycles. None changes a result: the tests run the
//! title's code and ours on the same input and compare what they leave behind.
//! Each has a switch of its own (`STRATA_FAST_...=0`). GPL-3.0-or-later.

mod direction_weights;
mod graph_finish;
mod hiding_triangles;
mod image;
mod masked_stores;
mod object_streaming;
mod patch_pair;
#[cfg(test)]
mod program_tests;
mod ray_scene;
mod residency_bits;
mod scene_workers;
mod title_code;
mod visible_records;
mod world_records;

pub use ray_scene::set_rays;

fn enabled(switch: &str) -> bool {
    !crate::off(switch)
}

/// # Safety
/// `at` is in the image mapped at `base`, and nothing runs that code now.
unsafe fn change(base: usize, at: usize, old: &[u8], new: &[u8], what: &str) -> Result<(), String> {
    // SAFETY: by contract; the bytes are compared.
    unsafe { crate::detour::patch(base + at, old, new) }
        .map_err(|e| format!("{what} at title+{at:#x}: {e}"))
}

/// # Safety
/// `base` is the title's image, the build the places are for, and none of its
/// code has run.
pub(crate) unsafe fn install(hash: &str, base: usize) {
    if hash != image::BUILD {
        return;
    }
    // SAFETY: by contract; each compares the code before it changes it.
    unsafe {
        graph_finish::install(base);
        direction_weights::install(base);
        hiding_triangles::install(base);
        visible_records::install(hash, base);
        world_records::install(base);
        masked_stores::install(base);
        residency_bits::install(base);
        ray_scene::install(base);
        for done in [
            scene_workers::install(base),
            object_streaming::install(hash, base),
        ] {
            if let Err(e) = done {
                crate::log::error!("update speed: {e}");
            }
        }
    }
}
