//! Inline x64 `call rel32` (`E8 xx xx xx xx`) site hooking for title-code
//! instrumentation (e.g. `STRATA_NATIVE_MOUSE` camera/map hooks).

use crate::patch::{PatchResult, checked_va_range, write_code};

/// Length of an x64 near relative `call rel32` instruction (`E8 + i32`).
pub const CALL_REL32_LEN: usize = 5;

/// Decodes an x64 `call rel32` at `site_va`, returning the resolved target VA.
pub fn decode_rel32_call(site_va: usize, bytes: &[u8]) -> Option<usize> {
    if bytes.len() < CALL_REL32_LEN || bytes[0] != 0xE8 {
        return None;
    }
    let next_rip = checked_va_range(site_va, CALL_REL32_LEN)?;
    let disp = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    next_rip.checked_add_signed(disp as isize)
}

/// Encodes an x64 `call rel32` from `site_va` to `target_va`.
/// Returns `None` if the displacement does not fit in a signed 32-bit offset
/// or if `site_va + 5` overflows.
pub fn encode_rel32_call(site_va: usize, target_va: usize) -> Option<[u8; CALL_REL32_LEN]> {
    let next_rip = checked_va_range(site_va, CALL_REL32_LEN)?;
    let disp = (target_va as i128) - (next_rip as i128);
    let rel32 = i32::try_from(disp).ok()?;
    let b = rel32.to_le_bytes();
    Some([0xE8, b[0], b[1], b[2], b[3]])
}

/// An installed inline `call rel32` hook that can be cleanly restored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallHook {
    site: usize,
    original_bytes: [u8; CALL_REL32_LEN],
    original_target: usize,
    detour_target: usize,
}

impl CallHook {
    /// Installs a `call rel32` hook at `site`, redirecting it to `detour`.
    ///
    /// # Safety
    /// `site` must point to a valid 5-byte `call rel32` (`E8`) instruction in
    /// readable/executable memory, and `detour` must be within ±2 GiB of `site + 5`.
    pub unsafe fn install(site: *mut u8, detour: usize) -> Option<Self> {
        let site_va = site as usize;
        checked_va_range(site_va, CALL_REL32_LEN)?;
        let current = unsafe { std::slice::from_raw_parts(site, CALL_REL32_LEN) };
        let original_target = decode_rel32_call(site_va, current)?;
        let replacement = encode_rel32_call(site_va, detour)?;
        let mut original_bytes = [0u8; CALL_REL32_LEN];
        original_bytes.copy_from_slice(current);

        if unsafe { write_code(site, &original_bytes, &replacement) } != PatchResult::Applied {
            return None;
        }
        Some(Self {
            site: site_va,
            original_bytes,
            original_target,
            detour_target: detour,
        })
    }

    /// Restores the original `call rel32` bytes at the hooked site.
    ///
    /// # Safety
    /// The hooked site must still be mapped and writable via `VirtualProtect`.
    pub unsafe fn uninstall(self) -> bool {
        let expected = match encode_rel32_call(self.site, self.detour_target) {
            Some(b) => b,
            None => return false,
        };
        let res = unsafe { write_code(self.site as *mut u8, &expected, &self.original_bytes) };
        res == PatchResult::Applied
    }

    pub fn site(&self) -> usize {
        self.site
    }

    pub fn original_target(&self) -> usize {
        self.original_target
    }

    pub fn detour_target(&self) -> usize {
        self.detour_target
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_and_encode_rel32_call_roundtrip() {
        let site_va = 0x1_4000_1000usize;
        let target_va = 0x1_4000_2345usize;
        let encoded = encode_rel32_call(site_va, target_va).unwrap();
        assert_eq!(encoded[0], 0xE8);
        assert_eq!(decode_rel32_call(site_va, &encoded), Some(target_va));

        // Out-of-range (±2 GiB) target fails cleanly.
        assert_eq!(encode_rel32_call(site_va, site_va + 0x1_0000_0000), None);
        // Overflow near usize::MAX fails cleanly.
        assert_eq!(encode_rel32_call(usize::MAX - 2, 0x1000), None);
    }

    #[test]
    fn install_and_uninstall_callhook_on_buffer() {
        let mut code = [0xE8u8, 0x10, 0x00, 0x00, 0x00, 0xC3];
        let site = code.as_mut_ptr();
        let site_va = site as usize;
        let orig_target = decode_rel32_call(site_va, &code).unwrap();
        let detour = site_va + 0x200;

        let hook = unsafe { CallHook::install(site, detour) }.expect("install should succeed");
        assert_eq!(hook.original_target(), orig_target);
        assert_eq!(hook.detour_target(), detour);
        assert_eq!(decode_rel32_call(site_va, &code), Some(detour));

        assert!(unsafe { hook.uninstall() });
        assert_eq!(decode_rel32_call(site_va, &code), Some(orig_target));
    }
}
