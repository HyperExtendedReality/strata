//! Two changes that go in together or not at all.

/// # Safety
/// Both places are in the idle image. `write` changes only the bytes it is given
/// and leaves them alone when it fails.
pub(super) unsafe fn apply(
    base: usize,
    what: &str,
    sites: [(usize, &[u8]); 2],
    mut write: impl FnMut(usize, usize, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    for (at, old) in sites {
        if !super::image::matches(base, at, old) {
            crate::log::warn!("{what}: title+{at:#x} holds other code, left as it is");
            return Ok(());
        }
    }
    for (i, (at, old)) in sites.into_iter().enumerate() {
        if let Err(why) = write(i, base + at, old) {
            if i == 1 {
                let (first, bytes) = sites[0];
                let mut now = vec![0; bytes.len()];
                if !super::image::read(base + first, &mut now) {
                    return Err(format!("{what}: {why}, and the first cannot be read back"));
                }
                // SAFETY: written a moment ago, and nothing runs yet.
                unsafe { crate::detour::patch(base + first, &now, bytes) }
                    .map_err(|e| format!("{what}: {why}, and the first stays changed: {e}"))?;
            }
            crate::log::warn!("{what}: {why}, left as it is");
            return Ok(());
        }
    }
    Ok(())
}
