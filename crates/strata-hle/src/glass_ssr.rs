//! Glass screen-space reflections binary patch (`STRATA_GLASS_SSR`, off by default).
//!
//! In `game_scarlett_master.exe` (1.0.2.1), the reflection pre-pass selector
//! at `+0x35915a0` tests a bitmask of the surface type (`1 << type`: bit 0 =
//! opaque, bit 1 = glass/alpha, bit 2 = water) against `0x05` (`test cl, 5`
//! at `+0x3592854`, bytes `f6 c1 05`), allowing only opaque and water to pick
//! their `*_SSR` pre-pass. Glass therefore always runs `CS_RayPrePass_Alpha`
//! (no screen march) instead of `CS_RayPrePass_Alpha_SSR`.
//!
//! Changing the single immediate byte at `+0x3592856` from `0x05` to `0x07`
//! includes glass (`1 << 1`) in the SSR path. The surrounding 16 bytes are
//! verified before patching so another build is left untouched.

/// Where the `test cl, 5` instruction sits in `game_scarlett_master.exe`
/// (1.0.2.1, image RVA).
pub const SITE_AT: usize = 0x3592854;

/// Byte offset of the immediate operand (`0x05` -> `0x07`) from [`SITE_AT`].
pub const MASK_OFFSET: usize = 2;

/// Expected 16-byte instruction sequence at [`SITE_AT`]:
/// `test cl, 5 ; setne cl ; mov edx, ecx ; not dl ; or dl, al ; test dl, 1 ; je +4`
pub const EXPECTED: [u8; 16] = [
    0xf6, 0xc1, 0x05, 0x0f, 0x95, 0xc1, 0x89, 0xca, 0xf6, 0xd2, 0x08, 0xc2, 0xf6, 0xc2, 0x01, 0x74,
];

/// Replacement immediate (`0b111`: opaque, glass, water).
pub const MASK_WITH_GLASS: u8 = 0x07;

/// Whether `STRATA_GLASS_SSR` (or legacy `STRATA_GLASS_SSR`) asks for the patch
/// (`1`, `on`, or `true`; unset, `0`, or `off`: disabled).
pub fn asked() -> bool {
    let val = crate::envx::var("STRATA_GLASS_SSR")
        .ok();
    parse(val.as_deref())
}

/// Parses an environment toggle string for glass SSR patching.
pub fn parse(set: Option<&str>) -> bool {
    matches!(
        set.map(str::trim),
        Some("1" | "on" | "ON" | "true" | "TRUE")
    )
}

/// Outcome of attempting to apply the glass SSR binary patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    /// Immediate byte flipped from `0x05` to `0x07`.
    Done,
    /// Bytes at [`SITE_AT`] do not match [`EXPECTED`]: left untouched.
    Differs,
    /// Image bounds or memory protection failure.
    Failed(&'static str),
}

/// Safe slice-based patcher for testing and offline image patching.
pub fn apply_to_slice(image: &mut [u8], site_at: usize) -> Patched {
    let Some(end) = site_at.checked_add(EXPECTED.len()) else {
        return Patched::Failed("site_at overflow");
    };
    if end > image.len() {
        return Patched::Failed("patch site out of image bounds");
    }
    if image[site_at..end] != EXPECTED {
        return Patched::Differs;
    }
    image[site_at + MASK_OFFSET] = MASK_WITH_GLASS;
    Patched::Done
}

/// Checks `image` (`size` bytes at `base`) and flips `test cl, 5` -> `test cl, 7`
/// at `base + SITE_AT + MASK_OFFSET` when [`EXPECTED`] matches.
///
/// # Safety
/// The image must stay mapped and writable (or page-protectable) for `[base, base + size)`,
/// and no thread may be executing the patched instruction concurrently.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize) -> Patched {
    // SAFETY: caller's contract.
    unsafe { apply_at(base, size, SITE_AT) }
}

#[cfg(windows)]
unsafe fn apply_at(base: usize, size: usize, site_at: usize) -> Patched {
    let Some(end) = site_at.checked_add(EXPECTED.len()) else {
        return Patched::Failed("site_at overflow");
    };
    if base == 0 || end > size {
        return Patched::Failed("patch site out of image bounds");
    }
    let ptr = (base + site_at) as *mut u8;
    // SAFETY: caller guarantees `[base, base + size)` is mapped.
    let slice = unsafe { std::slice::from_raw_parts(ptr, EXPECTED.len()) };
    if slice != EXPECTED {
        return Patched::Differs;
    }
    unsafe extern "system" {
        fn VirtualProtect(
            lp_address: *mut std::ffi::c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
    }
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    let mut old_protect: u32 = 0;
    let ok = unsafe {
        VirtualProtect(
            ptr as *mut std::ffi::c_void,
            EXPECTED.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old_protect,
        )
    };
    if ok == 0 {
        return Patched::Failed("VirtualProtect RWX failed");
    }
    // SAFETY: page is now RWX and no thread executes it per caller contract.
    unsafe {
        *ptr.add(MASK_OFFSET) = MASK_WITH_GLASS;
        let _ = VirtualProtect(
            ptr as *mut std::ffi::c_void,
            EXPECTED.len(),
            old_protect,
            &mut old_protect,
        );
    }
    Patched::Done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_toggle_values() {
        assert!(!parse(None));
        assert!(!parse(Some("")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
        assert!(parse(Some("1")));
        assert!(parse(Some("on")));
        assert!(parse(Some("true")));
        assert!(parse(Some(" 1 ")));
    }

    #[test]
    fn apply_to_slice_patches_matching_site() {
        let mut img = vec![0x90u8; 64];
        img[16..32].copy_from_slice(&EXPECTED);
        assert_eq!(apply_to_slice(&mut img, 16), Patched::Done);
        assert_eq!(img[16 + MASK_OFFSET], MASK_WITH_GLASS);
        // Second application sees 0x07 instead of 0x05 -> Differs.
        assert_eq!(apply_to_slice(&mut img, 16), Patched::Differs);
    }

    #[test]
    fn apply_to_slice_rejects_mismatch_and_oob() {
        let mut img = vec![0xCCu8; 32];
        assert_eq!(apply_to_slice(&mut img, 0), Patched::Differs);
        assert_eq!(
            apply_to_slice(&mut img, 24),
            Patched::Failed("patch site out of image bounds")
        );
    }
}
