//! Native 1:1 mouse camera aiming (`STRATA_NATIVE_MOUSE`), pause-map mouse
//! dragging, and cursor-pivot map zooming.

use std::sync::atomic::{AtomicI64, Ordering};

/// Configuration for `STRATA_NATIVE_MOUSE`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NativeMouseConfig {
    /// Master enable (`STRATA_NATIVE_MOUSE=1` / `true` / sensitivity float).
    pub enabled: bool,
    /// Radians per raw mouse count for 1:1 camera aiming.
    pub sensitivity: f32,
    /// Invert vertical pitch axis.
    pub invert_y: bool,
    /// Enable pause-map click-and-drag panning.
    pub pause_map_drag: bool,
    /// Enable cursor-pivot map zooming on mouse wheel.
    pub cursor_pivot_zoom: bool,
}

impl Default for NativeMouseConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            sensitivity: 0.0022,
            invert_y: false,
            pause_map_drag: true,
            cursor_pivot_zoom: true,
        }
    }
}

impl NativeMouseConfig {
    /// Parses `STRATA_NATIVE_MOUSE` from the environment.
    pub fn from_env() -> Self {
        let Ok(raw) = crate::envx::var("STRATA_NATIVE_MOUSE") else {
            return Self::default();
        };
        Self::parse(&raw)
    }

    /// Parses a `STRATA_NATIVE_MOUSE` value:
    /// - `"0"` / `"false"` / `"off"` -> disabled
    /// - `"1"` / `"true"` / `"on"` -> enabled with default sensitivity
    /// - positive float (e.g. `"0.003"`) -> enabled with custom sensitivity
    pub fn parse(raw: &str) -> Self {
        let s = raw.trim();
        if s.is_empty()
            || s == "0"
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("off")
        {
            return Self::default();
        }
        if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") {
            return Self {
                enabled: true,
                ..Self::default()
            };
        }
        if let Ok(sens) = s.parse::<f32>()
            && sens.is_finite()
            && sens > 0.0
        {
            return Self {
                enabled: true,
                sensitivity: sens,
                ..Self::default()
            };
        }
        Self::default()
    }
}

/// Returns whether `STRATA_NATIVE_MOUSE` is enabled in the environment.
pub fn native_mouse_enabled() -> bool {
    NativeMouseConfig::from_env().enabled
}

/// Lock-free 1:1 raw mouse delta accumulator for direct camera-angle injection
/// (bypassing gamepad stick acceleration and deadzones).
#[derive(Debug, Default)]
pub struct NativeMouseAccumulator {
    dx: AtomicI64,
    dy: AtomicI64,
}

impl NativeMouseAccumulator {
    pub const fn new() -> Self {
        Self {
            dx: AtomicI64::new(0),
            dy: AtomicI64::new(0),
        }
    }

    /// Records raw WM_INPUT mouse counts from the host message loop.
    pub fn push_raw_delta(&self, dx: i32, dy: i32) {
        self.dx.fetch_add(i64::from(dx), Ordering::Relaxed);
        self.dy.fetch_add(i64::from(dy), Ordering::Relaxed);
    }

    /// Consumes accumulated raw deltas and returns `(yaw_rad, pitch_rad)` for
    /// 1:1 camera aiming.
    pub fn take_camera_radians(&self, cfg: &NativeMouseConfig) -> (f32, f32) {
        let dx = self.dx.swap(0, Ordering::AcqRel) as f32;
        let dy = self.dy.swap(0, Ordering::AcqRel) as f32;
        if !cfg.enabled {
            return (0.0, 0.0);
        }
        let yaw = dx * cfg.sensitivity;
        let pitch = (if cfg.invert_y { dy } else { -dy }) * cfg.sensitivity;
        (yaw, pitch)
    }
}

/// Pause-map click-and-drag state machine.
#[derive(Debug, Default, Clone, Copy)]
pub struct PauseMapDrag {
    dragging: bool,
    last_x: f32,
    last_y: f32,
}

impl PauseMapDrag {
    /// Updates drag state on left mouse button press/release.
    pub fn set_button(&mut self, down: bool, cursor_x: f32, cursor_y: f32) {
        self.dragging = down;
        self.last_x = cursor_x;
        self.last_y = cursor_y;
    }

    /// Updates cursor position and returns `(pan_dx, pan_dy)` in map units
    /// scaled by `map_units_per_pixel` while dragging.
    pub fn on_move(
        &mut self,
        cursor_x: f32,
        cursor_y: f32,
        map_units_per_pixel: f32,
    ) -> (f32, f32) {
        let dx = cursor_x - self.last_x;
        let dy = cursor_y - self.last_y;
        self.last_x = cursor_x;
        self.last_y = cursor_y;
        if !self.dragging {
            return (0.0, 0.0);
        }
        (-dx * map_units_per_pixel, -dy * map_units_per_pixel)
    }

    pub fn is_dragging(&self) -> bool {
        self.dragging
    }
}

/// Computes the new `(map_center_x, map_center_y, new_zoom)` for cursor-pivot
/// map zooming so the world point currently under `cursor_offset` (offset from
/// viewport center in screen units) stays anchored under the cursor.
pub fn cursor_pivot_zoom(
    map_center: (f32, f32),
    current_zoom: f32,
    cursor_offset: (f32, f32),
    wheel_notches: i32,
    min_zoom: f32,
    max_zoom: f32,
) -> ((f32, f32), f32) {
    let cur = current_zoom.max(1e-4);
    let factor = 1.15f32.powi(wheel_notches);
    let next = (cur * factor).clamp(min_zoom.max(1e-4), max_zoom.max(min_zoom.max(1e-4)));
    if (next - cur).abs() < 1e-6 {
        return (map_center, next);
    }
    // World point under cursor before zoom:
    //   world = map_center + cursor_offset / cur
    // Keep same world point under cursor after zoom:
    //   new_center + cursor_offset / next == map_center + cursor_offset / cur
    //   new_center = map_center + cursor_offset * (1/cur - 1/next)
    let scale_delta = (1.0 / cur) - (1.0 / next);
    let new_center = (
        map_center.0 + cursor_offset.0 * scale_delta,
        map_center.1 + cursor_offset.1 * scale_delta,
    );
    (new_center, next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_mouse_config_parses_env_values() {
        assert!(!NativeMouseConfig::parse("0").enabled);
        assert!(!NativeMouseConfig::parse("false").enabled);
        let on = NativeMouseConfig::parse("1");
        assert!(on.enabled);
        assert!((on.sensitivity - 0.0022).abs() < 1e-6);

        let custom = NativeMouseConfig::parse("0.004");
        assert!(custom.enabled);
        assert!((custom.sensitivity - 0.004).abs() < 1e-6);
    }

    #[test]
    fn accumulator_produces_1_to_1_camera_radians() {
        let acc = NativeMouseAccumulator::new();
        acc.push_raw_delta(100, -50);
        let cfg = NativeMouseConfig {
            enabled: true,
            sensitivity: 0.002,
            invert_y: false,
            ..Default::default()
        };
        let (yaw, pitch) = acc.take_camera_radians(&cfg);
        assert!((yaw - 0.2).abs() < 1e-6);
        assert!((pitch - 0.1).abs() < 1e-6);
        // Second read is drained.
        assert_eq!(acc.take_camera_radians(&cfg), (0.0, 0.0));
    }

    #[test]
    fn pause_map_drag_and_cursor_pivot_zoom_preserve_world_anchor() {
        let mut drag = PauseMapDrag::default();
        assert_eq!(drag.on_move(10.0, 20.0, 2.0), (0.0, 0.0));
        drag.set_button(true, 10.0, 20.0);
        assert!(drag.is_dragging());
        let (dx, dy) = drag.on_move(25.0, 15.0, 2.0);
        assert!((dx - (-30.0)).abs() < 1e-5);
        assert!((dy - 10.0).abs() < 1e-5);

        // Cursor-pivot zoom: world point under cursor before == after.
        let center = (100.0, 200.0);
        let zoom = 1.0;
        let cursor = (50.0, -40.0);
        let world_before = (center.0 + cursor.0 / zoom, center.1 + cursor.1 / zoom);
        let (new_center, new_zoom) = cursor_pivot_zoom(center, zoom, cursor, 2, 0.5, 8.0);
        let world_after = (
            new_center.0 + cursor.0 / new_zoom,
            new_center.1 + cursor.1 / new_zoom,
        );
        assert!((world_before.0 - world_after.0).abs() < 1e-4);
        assert!((world_before.1 - world_after.1).abs() < 1e-4);
        assert!(new_zoom > zoom);
    }
}
