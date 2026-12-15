//! Title memory the GPU asked for and did not find imported.
//!
//! Title memory the CPU touches first is committed for the CPU only: an
//! import pins its pages (they can no longer be paged out), and most of what
//! a title touches first with the CPU is its own heaps, which the GPU never
//! reads. A lookup that misses ([`missed`]) tells the layer above, which
//! imports that memory before the next submission.

use std::sync::OnceLock;

static HOOK: OnceLock<fn(u64)> = OnceLock::new();

/// Installs what a miss calls (once).
pub fn set_hook(hook: fn(u64)) {
    let _ = HOOK.set(hook);
}

/// A GPU-side lookup of `addr` found no imported memory.
#[inline]
pub fn missed(addr: u64) {
    if let Some(hook) = HOOK.get() {
        hook(addr);
    }
}
