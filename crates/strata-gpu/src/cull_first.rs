//! The title's culling chain never runs without its pipelines (vodka
//! `larp-gpu/src/cullfirst.rs`, from DILIH's `cullwatch`; `STRATA_CULL_FIRST=0`
//! turns it off). A dispatch or draw of the depth pyramid, the culling's
//! count resets or the culls themselves left out while the driver builds
//! its pipeline leaves the indirect mesh dispatches that read those counts
//! with another frame's, or the reset's, counts. Pipelines of these
//! programs are built on the title's thread, however long it takes.
//! `strata-hle` names the programs from their containers and marks their
//! translated SPIR-V here.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

static MARKED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

/// `STRATA_CULL_FIRST` (on by default).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !crate::envx::var("STRATA_CULL_FIRST").is_ok_and(|v| {
            let v = v.trim();
            v == "0" || v.eq_ignore_ascii_case("off")
        })
    })
}

/// The SPIR-V hashing to `spirv_hash` ([`crate::runner::spirv_hash`]) is
/// a culling-chain program.
pub fn mark(spirv_hash: u64) {
    MARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(spirv_hash);
}

/// Whether a pipeline of the SPIR-V hashing to `spirv_hash` is waited for.
pub fn waits(spirv_hash: u64) -> bool {
    on() && MARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&spirv_hash))
}

#[cfg(test)]
mod tests {
    #[test]
    fn marked_programs_wait() {
        super::mark(0x1234);
        assert!(super::waits(0x1234));
        assert!(!super::waits(0x5678));
    }
}
