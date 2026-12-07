//! In-game F1 settings menu (persisted, "last choice wins", render-scale preservation)
//! and live window-title FPS caption formatter (Item #54).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Environment variable that marks settings as launcher-owned (`STRATA_LAUNCHER_SETTINGS=1`).
/// When set, the in-game F1 menu respects launcher overrides instead of overwriting them on startup.
pub const LAUNCHER_SETTINGS_ENV: &str = "STRATA_LAUNCHER_SETTINGS";

/// Upscaler mode selectable from the in-game F1 menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum MenuUpscaler {
    #[default]
    Auto,
    Native,
    Fsr3,
    Fsr4,
    Dlss,
    Xess,
}

impl MenuUpscaler {
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::Native,
        Self::Fsr3,
        Self::Fsr4,
        Self::Dlss,
        Self::Xess,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Native => "Native",
            Self::Fsr3 => "FSR 3",
            Self::Fsr4 => "FSR 4",
            Self::Dlss => "DLSS",
            Self::Xess => "XeSS",
        }
    }

    pub fn step(self, delta: isize) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as isize;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as isize) as usize;
        Self::ALL[next]
    }
}

/// Frame generation mode selectable from the in-game F1 menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum MenuFrameGen {
    #[default]
    Off,
    Fsr3Fg,
    DlssFg2x,
    MagpieXessFg,
}

impl MenuFrameGen {
    pub const ALL: [Self; 4] = [Self::Off, Self::Fsr3Fg, Self::DlssFg2x, Self::MagpieXessFg];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Fsr3Fg => "FSR 3 FG",
            Self::DlssFg2x => "DLSS FG 2x",
            Self::MagpieXessFg => "Magpie XeSS FG",
        }
    }

    pub fn step(self, delta: isize) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as isize;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as isize) as usize;
        Self::ALL[next]
    }
}

/// Persisted F1 menu settings.
///
/// Uses "last choice wins" semantics: each user edit bumps `revision` and writes atomically
/// to disk, and `render_scale_percent` is preserved across restarts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct F1MenuSettings {
    /// Monotonic revision counter for "last choice wins" conflict resolution.
    pub revision: u64,
    /// Render scale percentage (50..=100), preserved across restarts.
    pub render_scale_percent: u8,
    /// Active upscaler selection.
    pub upscaler: MenuUpscaler,
    /// Active frame-generation mode.
    pub frame_gen: MenuFrameGen,
    /// Frame rate cap (0 = uncapped, otherwise 30..=240).
    pub frame_cap: u32,
    /// V-Sync toggle.
    pub vsync: bool,
    /// Show live FPS in the window title bar.
    pub window_title_fps: bool,
    /// Performance HUD overlay toggle.
    pub hud_overlay: bool,
}

impl Default for F1MenuSettings {
    fn default() -> Self {
        Self {
            revision: 0,
            render_scale_percent: 100,
            upscaler: MenuUpscaler::Auto,
            frame_gen: MenuFrameGen::Off,
            frame_cap: 0,
            vsync: true,
            window_title_fps: true,
            hud_overlay: false,
        }
    }
}

impl F1MenuSettings {
    pub const MIN_RENDER_SCALE: u8 = 50;
    pub const MAX_RENDER_SCALE: u8 = 100;

    /// Clamp fields to valid ranges.
    pub fn sanitize(&mut self) {
        self.render_scale_percent = self
            .render_scale_percent
            .clamp(Self::MIN_RENDER_SCALE, Self::MAX_RENDER_SCALE);
        if self.frame_cap > 240 {
            self.frame_cap = 240;
        }
    }

    /// Merge two settings snapshots using "last choice wins" (higher revision wins; ties prefer `other`).
    pub fn merge_last_choice_wins(&self, other: &Self) -> Self {
        if other.revision >= self.revision {
            let mut merged = other.clone();
            merged.sanitize();
            merged
        } else {
            let mut merged = self.clone();
            merged.sanitize();
            merged
        }
    }

    /// Load persisted settings from `path`, returning defaults if missing or unreadable.
    pub fn load_from(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        let mut parsed: Self = serde_json::from_str(&raw).unwrap_or_default();
        parsed.sanitize();
        parsed
    }

    /// Atomically persist settings to `path`.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension("json.tmp");
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(&tmp, body)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Returns true when the launcher owns settings (`STRATA_LAUNCHER_SETTINGS=1`).
pub fn launcher_owns_settings() -> bool {
    crate::envx::var(LAUNCHER_SETTINGS_ENV)
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false)
}

/// Navigable rows in the F1 settings menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuRow {
    RenderScale,
    Upscaler,
    FrameGen,
    FrameCap,
    Vsync,
    WindowTitleFps,
    HudOverlay,
}

impl MenuRow {
    pub const ALL: [Self; 7] = [
        Self::RenderScale,
        Self::Upscaler,
        Self::FrameGen,
        Self::FrameCap,
        Self::Vsync,
        Self::WindowTitleFps,
        Self::HudOverlay,
    ];
}

/// Discrete navigation inputs for the F1 menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuInput {
    ToggleOpen,
    Up,
    Down,
    Left,
    Right,
    ResetDefaults,
}

/// Interactive F1 settings menu state.
#[derive(Debug, Clone)]
pub struct F1MenuState {
    pub open: bool,
    pub selected_index: usize,
    pub settings: F1MenuSettings,
    pub launcher_owned: bool,
    pub persist_path: Option<PathBuf>,
    pub dirty: bool,
}

impl F1MenuState {
    /// Create a new F1 menu state, loading persisted settings unless `launcher_owned` overrides.
    pub fn new(persist_path: Option<PathBuf>, launcher_owned: bool) -> Self {
        let settings = match persist_path.as_deref() {
            Some(path) if !launcher_owned => F1MenuSettings::load_from(path),
            _ => F1MenuSettings::default(),
        };
        Self {
            open: false,
            selected_index: 0,
            settings,
            launcher_owned,
            persist_path,
            dirty: false,
        }
    }

    /// Create from environment (`STRATA_LAUNCHER_SETTINGS`).
    pub fn from_env(persist_path: Option<PathBuf>) -> Self {
        Self::new(persist_path, launcher_owns_settings())
    }

    pub fn selected_row(&self) -> MenuRow {
        MenuRow::ALL[self.selected_index.min(MenuRow::ALL.len() - 1)]
    }

    /// Apply a discrete menu input. Returns `true` if settings changed.
    pub fn handle_input(&mut self, input: MenuInput) -> bool {
        match input {
            MenuInput::ToggleOpen => {
                self.open = !self.open;
                false
            }
            MenuInput::Up => {
                if self.open {
                    let len = MenuRow::ALL.len();
                    self.selected_index = (self.selected_index + len - 1) % len;
                }
                false
            }
            MenuInput::Down => {
                if self.open {
                    self.selected_index = (self.selected_index + 1) % MenuRow::ALL.len();
                }
                false
            }
            MenuInput::Left => self.adjust_selected(-1),
            MenuInput::Right => self.adjust_selected(1),
            MenuInput::ResetDefaults => {
                if !self.open || self.launcher_owned {
                    return false;
                }
                let next_rev = self.settings.revision.saturating_add(1);
                let preserved_scale = self.settings.render_scale_percent;
                self.settings = F1MenuSettings {
                    revision: next_rev,
                    render_scale_percent: preserved_scale,
                    ..F1MenuSettings::default()
                };
                self.dirty = true;
                self.flush_if_needed();
                true
            }
        }
    }

    fn adjust_selected(&mut self, delta: isize) -> bool {
        if !self.open || self.launcher_owned {
            return false;
        }
        match self.selected_row() {
            MenuRow::RenderScale => {
                let next = (self.settings.render_scale_percent as isize + delta * 5).clamp(
                    F1MenuSettings::MIN_RENDER_SCALE as isize,
                    F1MenuSettings::MAX_RENDER_SCALE as isize,
                ) as u8;
                self.settings.render_scale_percent = next;
            }
            MenuRow::Upscaler => {
                self.settings.upscaler = self.settings.upscaler.step(delta);
            }
            MenuRow::FrameGen => {
                self.settings.frame_gen = self.settings.frame_gen.step(delta);
            }
            MenuRow::FrameCap => {
                const CAPS: [u32; 6] = [0, 30, 40, 60, 120, 144];
                let idx = CAPS
                    .iter()
                    .position(|&c| c == self.settings.frame_cap)
                    .unwrap_or(0) as isize;
                let next = (idx + delta).rem_euclid(CAPS.len() as isize) as usize;
                self.settings.frame_cap = CAPS[next];
            }
            MenuRow::Vsync => {
                self.settings.vsync = !self.settings.vsync;
            }
            MenuRow::WindowTitleFps => {
                self.settings.window_title_fps = !self.settings.window_title_fps;
            }
            MenuRow::HudOverlay => {
                self.settings.hud_overlay = !self.settings.hud_overlay;
            }
        }
        self.settings.revision = self.settings.revision.saturating_add(1);
        self.settings.sanitize();
        self.dirty = true;
        self.flush_if_needed();
        true
    }

    fn flush_if_needed(&mut self) {
        if self.dirty && !self.launcher_owned {
            if let Some(path) = self.persist_path.as_deref() {
                if self.settings.save_to(path).is_ok() {
                    self.dirty = false;
                }
            }
        }
    }

    /// Render a compact text representation of the F1 menu for HUD / overlay drawing.
    pub fn render_lines(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(MenuRow::ALL.len() + 2);
        let header = if self.launcher_owned {
            "Strata Settings (F1) [Launcher-Owned]"
        } else {
            "Strata Settings (F1)"
        };
        lines.push(header.to_string());
        for (idx, row) in MenuRow::ALL.iter().enumerate() {
            let cursor = if idx == self.selected_index { ">" } else { " " };
            let text = match row {
                MenuRow::RenderScale => {
                    format!(
                        "{cursor} Render Scale: {}%",
                        self.settings.render_scale_percent
                    )
                }
                MenuRow::Upscaler => {
                    format!("{cursor} Upscaler: {}", self.settings.upscaler.label())
                }
                MenuRow::FrameGen => {
                    format!("{cursor} Frame Gen: {}", self.settings.frame_gen.label())
                }
                MenuRow::FrameCap => {
                    if self.settings.frame_cap == 0 {
                        format!("{cursor} Frame Cap: Uncapped")
                    } else {
                        format!("{cursor} Frame Cap: {} FPS", self.settings.frame_cap)
                    }
                }
                MenuRow::Vsync => {
                    format!(
                        "{cursor} V-Sync: {}",
                        if self.settings.vsync { "On" } else { "Off" }
                    )
                }
                MenuRow::WindowTitleFps => {
                    format!(
                        "{cursor} Window Title FPS: {}",
                        if self.settings.window_title_fps {
                            "On"
                        } else {
                            "Off"
                        }
                    )
                }
                MenuRow::HudOverlay => {
                    format!(
                        "{cursor} HUD Overlay: {}",
                        if self.settings.hud_overlay {
                            "On"
                        } else {
                            "Off"
                        }
                    )
                }
            };
            lines.push(text);
        }
        lines
    }
}

/// Live window-title FPS caption formatter.
///
/// Tracks rendered frames and shown/presented frames (which differ when Frame Generation is active)
/// and emits a throttled window title string at most once per `update_interval`.
#[derive(Debug, Clone)]
pub struct WindowTitleFps {
    base_title: String,
    update_interval: Duration,
    last_update: Instant,
    rendered_frames: u64,
    shown_frames: u64,
    last_caption: String,
}

impl WindowTitleFps {
    pub fn new(base_title: impl Into<String>, update_interval: Duration) -> Self {
        let base_title = base_title.into();
        let last_caption = base_title.clone();
        Self {
            base_title,
            update_interval,
            last_update: Instant::now(),
            rendered_frames: 0,
            shown_frames: 0,
            last_caption,
        }
    }

    /// Record a rendered frame and how many frames were actually presented (1 native, 2 for 2x FG).
    pub fn record_frame(&mut self, shown_count: u64) {
        self.rendered_frames = self.rendered_frames.saturating_add(1);
        self.shown_frames = self.shown_frames.saturating_add(shown_count.max(1));
    }

    /// Poll for a refreshed window title if `update_interval` has elapsed.
    pub fn poll_title(&mut self, now: Instant) -> Option<&str> {
        let elapsed = now.saturating_duration_since(self.last_update);
        if elapsed < self.update_interval {
            return None;
        }
        let secs = elapsed.as_secs_f64().max(1e-6);
        let rendered_fps = self.rendered_frames as f64 / secs;
        let shown_fps = self.shown_frames as f64 / secs;
        self.last_caption = Self::format_caption(&self.base_title, rendered_fps, shown_fps);
        self.rendered_frames = 0;
        self.shown_frames = 0;
        self.last_update = now;
        Some(&self.last_caption)
    }

    /// Format a live window-title FPS string.
    pub fn format_caption(base_title: &str, rendered_fps: f64, shown_fps: f64) -> String {
        if (shown_fps - rendered_fps).abs() >= 1.5 {
            format!("{base_title} — {rendered_fps:.1} fps (shown {shown_fps:.1} fps)")
        } else {
            format!("{base_title} — {rendered_fps:.1} fps")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f1_menu_persists_render_scale_and_last_choice_wins() {
        let dir = std::env::temp_dir().join(format!("strata_f1_menu_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("f1_settings.json");
        let _ = fs::remove_file(&path);

        let mut menu = F1MenuState::new(Some(path.clone()), false);
        menu.handle_input(MenuInput::ToggleOpen);
        assert!(menu.open);
        // Decrease render scale from 100 -> 90 (2 steps of 5)
        assert!(menu.handle_input(MenuInput::Left));
        assert!(menu.handle_input(MenuInput::Left));
        assert_eq!(menu.settings.render_scale_percent, 90);
        assert_eq!(menu.settings.revision, 2);

        // Reload on simulated restart: render scale must be preserved.
        let reloaded = F1MenuState::new(Some(path.clone()), false);
        assert_eq!(reloaded.settings.render_scale_percent, 90);
        assert_eq!(reloaded.settings.revision, 2);

        // Last choice wins: higher revision beats lower revision.
        let older = F1MenuSettings {
            revision: 1,
            render_scale_percent: 75,
            ..F1MenuSettings::default()
        };
        let merged = older.merge_last_choice_wins(&reloaded.settings);
        assert_eq!(merged.render_scale_percent, 90);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn launcher_owned_settings_blocks_in_game_mutation() {
        let mut menu = F1MenuState::new(None, true);
        menu.handle_input(MenuInput::ToggleOpen);
        assert!(!menu.handle_input(MenuInput::Left));
        assert_eq!(menu.settings.render_scale_percent, 100);
        assert!(menu.render_lines()[0].contains("Launcher-Owned"));
    }

    #[test]
    fn window_title_fps_formats_native_and_framegen() {
        assert_eq!(
            WindowTitleFps::format_caption("Strata", 60.0, 60.0),
            "Strata — 60.0 fps"
        );
        assert_eq!(
            WindowTitleFps::format_caption("Strata", 60.0, 120.0),
            "Strata — 60.0 fps (shown 120.0 fps)"
        );
    }
}
