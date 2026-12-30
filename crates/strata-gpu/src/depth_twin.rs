//! Actual `f118` depth-UAV colour twin + `PlanePass` D24S8 writeback (#18).
//!
//! On hosts where a D24S8/D32S8 depth buffer cannot be bound directly as a
//! storage image / UAV (RADV/Windows D3D12 restrictions for `f118` depth-UAV
//! shaders), allocates a paired `R32_UINT` colour twin and runs a `PlanePass`
//! writeback to copy modified depth/stencil planes back into the D24S8 target.

use std::collections::HashMap;

/// Format tag for `f118` depth-UAV colour twin pairing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthTwinFormat {
    D24UnormS8Uint,
    D32FloatS8Uint,
}

/// Paired colour twin resource backing a depth-UAV binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthUavColourTwin {
    pub depth_resource_id: u64,
    pub colour_twin_id: u64,
    pub width: u32,
    pub height: u32,
    pub depth_format: DepthTwinFormat,
    /// `true` when a UAV shader has written the colour twin and a `PlanePass`
    /// writeback into the D24S8 depth buffer is pending.
    pub dirty_for_writeback: bool,
}

/// A scheduled `PlanePass` writeback from a `R32_UINT` colour twin back to D24S8.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanePassWriteback {
    pub src_colour_twin_id: u64,
    pub dst_depth_id: u64,
    pub width: u32,
    pub height: u32,
    pub depth_format: DepthTwinFormat,
}

/// Manages `f118` depth-UAV colour twins and `PlanePass` D24S8 writebacks.
#[derive(Debug, Default)]
pub struct DepthTwinRegistry {
    next_twin_id: u64,
    twins: HashMap<u64, DepthUavColourTwin>,
    touched_this_list: std::collections::HashSet<u64>,
}

/// Returns `true` when per-command-list untouched-plane twin-copy elision is enabled
/// (`STRATA_TWIN_SAME`, default `true`).
pub fn twin_same_enabled() -> bool {
    twin_same_enabled_from(|k| crate::envx::var(k).ok())
}

pub fn twin_same_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    match get("STRATA_TWIN_SAME") {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

impl DepthTwinRegistry {
    pub fn new() -> Self {
        Self {
            next_twin_id: 0xF118_0001,
            twins: HashMap::new(),
            touched_this_list: std::collections::HashSet::new(),
        }
    }

    /// Starts a new command list scope for untouched-plane twin copy elision.
    pub fn begin_command_list(&mut self) {
        self.touched_this_list.clear();
    }

    /// Records that `depth_resource_id`'s plane was modified in the current command list.
    pub fn mark_plane_touched(&mut self, depth_resource_id: u64) {
        self.touched_this_list.insert(depth_resource_id);
    }

    /// Returns `true` when copying the depth plane into its twin can be elided
    /// in the current command list because the plane has not been touched and
    /// `STRATA_TWIN_SAME` is enabled.
    pub fn can_elide_twin_copy(&self, depth_resource_id: u64) -> bool {
        twin_same_enabled()
            && self.twins.contains_key(&depth_resource_id)
            && !self.touched_this_list.contains(&depth_resource_id)
    }

    /// Gets or creates the `R32_UINT` colour twin for `depth_resource_id`.
    pub fn get_or_create(
        &mut self,
        depth_resource_id: u64,
        width: u32,
        height: u32,
        depth_format: DepthTwinFormat,
    ) -> DepthUavColourTwin {
        if let Some(&existing) = self.twins.get(&depth_resource_id)
            && existing.width == width
            && existing.height == height
            && existing.depth_format == depth_format
        {
            return existing;
        }
        let twin_id = self.next_twin_id;
        self.next_twin_id += 1;
        let twin = DepthUavColourTwin {
            depth_resource_id,
            colour_twin_id: twin_id,
            width,
            height,
            depth_format,
            dirty_for_writeback: false,
        };
        self.twins.insert(depth_resource_id, twin);
        twin
    }

    /// Marks the colour twin as written by an `f118` depth-UAV dispatch.
    pub fn mark_uav_written(&mut self, depth_resource_id: u64) {
        if let Some(twin) = self.twins.get_mut(&depth_resource_id) {
            twin.dirty_for_writeback = true;
        }
    }

    /// Emits a `PlanePass` D24S8 writeback if the colour twin was modified by a UAV
    /// and clears its dirty flag.
    pub fn take_plane_pass_writeback(
        &mut self,
        depth_resource_id: u64,
    ) -> Option<PlanePassWriteback> {
        let twin = self.twins.get_mut(&depth_resource_id)?;
        if !twin.dirty_for_writeback {
            return None;
        }
        twin.dirty_for_writeback = false;
        Some(PlanePassWriteback {
            src_colour_twin_id: twin.colour_twin_id,
            dst_depth_id: twin.depth_resource_id,
            width: twin.width,
            height: twin.height,
            depth_format: twin.depth_format,
        })
    }

    /// Packs a 24-bit normalized depth + 8-bit stencil pair into a `R32_UINT` twin texel.
    pub const fn pack_d24s8(depth24: u32, stencil8: u8) -> u32 {
        (depth24 & 0x00FF_FFFF) | ((stencil8 as u32) << 24)
    }

    /// Unpacks a `R32_UINT` twin texel back into `(depth24, stencil8)` for `PlanePass`.
    pub const fn unpack_d24s8(packed: u32) -> (u32, u8) {
        (packed & 0x00FF_FFFF, (packed >> 24) as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_twin_creates_and_emits_plane_pass_writeback() {
        let mut reg = DepthTwinRegistry::new();
        let twin = reg.get_or_create(42, 1920, 1080, DepthTwinFormat::D24UnormS8Uint);
        assert_eq!(twin.depth_resource_id, 42);
        assert!(reg.take_plane_pass_writeback(42).is_none());

        reg.mark_uav_written(42);
        let wb = reg.take_plane_pass_writeback(42).unwrap();
        assert_eq!(wb.src_colour_twin_id, twin.colour_twin_id);
        assert_eq!(wb.dst_depth_id, 42);
        assert_eq!(wb.width, 1920);
        assert_eq!(wb.height, 1080);
        // Dirty flag cleared after writeback
        assert!(reg.take_plane_pass_writeback(42).is_none());

        let packed = DepthTwinRegistry::pack_d24s8(0x00AB_CDEF, 0x5A);
        assert_eq!(DepthTwinRegistry::unpack_d24s8(packed), (0x00AB_CDEF, 0x5A));
    }

    #[test]
    fn twin_same_elides_untouched_plane_within_command_list() {
        assert!(twin_same_enabled_from(|_| None));
        assert!(!twin_same_enabled_from(|_| Some("0".into())));
        let mut reg = DepthTwinRegistry::new();
        reg.get_or_create(7, 1280, 720, DepthTwinFormat::D24UnormS8Uint);
        reg.begin_command_list();
        assert!(reg.can_elide_twin_copy(7));
        assert!(!reg.can_elide_twin_copy(999));
        reg.mark_plane_touched(7);
        assert!(!reg.can_elide_twin_copy(7));
        reg.begin_command_list();
        assert!(reg.can_elide_twin_copy(7));
    }
}

// ============================================================================
// Item 1.11: f118..=120 Depth-UAV Colour Twin & inplace_active Cold-Eviction Guard
// ============================================================================

/// Returns `true` when `STRATA_DEPTH_TWINS` (or `STRATA_DEPTH_TWINS`) is enabled.
/// Defaults to `true` so depth-UAV colour twins are active unless explicitly disabled (`0`).
pub fn depth_twins_enabled() -> bool {
    depth_twins_enabled_from(|k| crate::envx::var(k).ok())
}

pub fn depth_twins_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    match get("STRATA_DEPTH_TWINS") {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Returns `true` when `guest_fmt` is in the `118..=120` depth-UAV range that
/// requires a colour twin on hosts where depth buffers cannot bind as UAVs (Item 1.11).
#[inline]
pub const fn is_depth_uav_guest_fmt(guest_fmt: u32) -> bool {
    matches!(guest_fmt, 118..=120)
}

/// Maps a `guest_fmt` in `118..=120` to its [`DepthTwinFormat`].
#[inline]
pub const fn depth_twin_format_for_guest_fmt(guest_fmt: u32) -> Option<DepthTwinFormat> {
    match guest_fmt {
        118 => Some(DepthTwinFormat::D24UnormS8Uint),
        119 | 120 => Some(DepthTwinFormat::D32FloatS8Uint),
        _ => None,
    }
}

/// Tracks `live_inplace_slots()` to guard cold eviction and stale-slot reclamation
/// against evicting active in-place depth-UAV / RT slots (Item 1.11).
#[derive(Debug, Default)]
pub struct InplaceSlotGuard {
    live_slots: std::collections::HashSet<u32>,
}

impl InplaceSlotGuard {
    pub fn set_slot_active(&mut self, slot: u32, active: bool) {
        if active {
            self.live_slots.insert(slot);
        } else {
            self.live_slots.remove(&slot);
        }
    }

    pub fn live_inplace_slots(&self) -> &std::collections::HashSet<u32> {
        &self.live_slots
    }

    /// Returns `true` if `slot` is safe to reclaim or cold-evict.
    #[inline]
    pub fn can_reclaim_slot(&self, slot: u32) -> bool {
        !self.live_slots.contains(&slot)
    }
}

#[cfg(test)]
mod f118_120_and_inplace_tests {
    use super::*;

    #[test]
    fn guest_fmt_118_to_120_and_inplace_slot_guard() {
        assert!(!is_depth_uav_guest_fmt(117));
        assert!(is_depth_uav_guest_fmt(118));
        assert!(is_depth_uav_guest_fmt(119));
        assert!(is_depth_uav_guest_fmt(120));
        assert!(!is_depth_uav_guest_fmt(121));
        assert_eq!(
            depth_twin_format_for_guest_fmt(118),
            Some(DepthTwinFormat::D24UnormS8Uint)
        );
        assert_eq!(
            depth_twin_format_for_guest_fmt(120),
            Some(DepthTwinFormat::D32FloatS8Uint)
        );

        let mut guard = InplaceSlotGuard::default();
        assert!(guard.can_reclaim_slot(7));
        guard.set_slot_active(7, true);
        assert!(!guard.can_reclaim_slot(7));
        assert!(guard.live_inplace_slots().contains(&7));
        guard.set_slot_active(7, false);
        assert!(guard.can_reclaim_slot(7));
    }
}
