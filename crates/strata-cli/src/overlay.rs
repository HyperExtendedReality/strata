//! In-game overlay model, live atomic runtime switches, and dual-FPS window title formatter.
//!
//! Wires `hot_ab::HotAbSwitches` into atomic toggles that can be flipped at runtime without
//! restarting the title, and formats rendered + frame-generated (FG) FPS for the window title.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::hot_ab::SwitchChange;

/// Maximum number of frame-time samples retained for the overlay sparkline.
pub const OVERLAY_GRAPH_SAMPLES: usize = 120;

/// Live atomic switches toggled by the in-game overlay or `STRATA_HOT_AB` file watcher.
#[allow(dead_code)]
#[derive(Debug)]
pub struct LiveAtomicSwitches {
    pub overlay_visible: AtomicBool,
    pub fps_only: AtomicBool,
    pub cas_enabled: AtomicBool,
    pub fg_enabled: AtomicBool,
    pub no_draws: AtomicBool,
    pub hot_ab_side_b: AtomicBool,
    pub frame_cap_fps: AtomicU32,
    pub screenshot_requested: AtomicBool,
    pub save_share_menu_open: AtomicBool,
}

impl Default for LiveAtomicSwitches {
    fn default() -> Self {
        Self {
            overlay_visible: AtomicBool::new(
                std::env::var("STRATA_OVERLAY").as_deref() == Ok("1"),
            ),
            fps_only: AtomicBool::new(std::env::var("STRATA_FPS_ONLY").as_deref() == Ok("1")),
            cas_enabled: AtomicBool::new(std::env::var("STRATA_CAS").as_deref() == Ok("1")),
            fg_enabled: AtomicBool::new(std::env::var("STRATA_FG").as_deref() == Ok("1")),
            no_draws: AtomicBool::new(std::env::var("STRATA_NO_DRAWS").as_deref() == Ok("1")),
            hot_ab_side_b: AtomicBool::new(false),
            frame_cap_fps: AtomicU32::new(
                std::env::var("STRATA_FRAME_CAP")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(0),
            ),
            screenshot_requested: AtomicBool::new(false),
            save_share_menu_open: AtomicBool::new(false),
        }
    }
}

impl LiveAtomicSwitches {
    /// Applies a `SwitchChange` from `HotAbSwitches::poll_reload()` to the live atomics.
    pub fn apply_change(&self, change: &SwitchChange) -> bool {
        let parse_bool = |v: Option<&str>| -> bool {
            matches!(v, Some("1") | Some("true") | Some("TRUE") | Some("on"))
        };
        let val = change.new_value.as_deref();
        match change.key.as_str() {
            "STRATA_OVERLAY" => {
                self.overlay_visible.store(parse_bool(val), Ordering::Relaxed);
                true
            }
            "STRATA_FPS_ONLY" => {
                self.fps_only.store(parse_bool(val), Ordering::Relaxed);
                true
            }
            "STRATA_CAS" => {
                self.cas_enabled.store(parse_bool(val), Ordering::Relaxed);
                true
            }
            "STRATA_FG" => {
                self.fg_enabled.store(parse_bool(val), Ordering::Relaxed);
                true
            }
            "STRATA_NO_DRAWS" => {
                self.no_draws.store(parse_bool(val), Ordering::Relaxed);
                true
            }
            "STRATA_FRAME_CAP" => {
                let cap = val.and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                self.frame_cap_fps.store(cap, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    pub fn snapshot(&self) -> LiveSwitchSnapshot {
        LiveSwitchSnapshot {
            overlay_visible: self.overlay_visible.load(Ordering::Relaxed),
            fps_only: self.fps_only.load(Ordering::Relaxed),
            cas_enabled: self.cas_enabled.load(Ordering::Relaxed),
            fg_enabled: self.fg_enabled.load(Ordering::Relaxed),
            no_draws: self.no_draws.load(Ordering::Relaxed),
            hot_ab_side_b: self.hot_ab_side_b.load(Ordering::Relaxed),
            frame_cap_fps: self.frame_cap_fps.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSwitchSnapshot {
    pub overlay_visible: bool,
    pub fps_only: bool,
    pub cas_enabled: bool,
    pub fg_enabled: bool,
    pub no_draws: bool,
    pub hot_ab_side_b: bool,
    pub frame_cap_fps: u32,
}

/// Active display viewport vs. window dimensions for pillarbox/letterbox reporting (Item 7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameViewport {
    pub window_w: u32,
    pub window_h: u32,
    pub active_w: u32,
    pub active_h: u32,
}

impl FrameViewport {
    pub fn is_pillarboxed(&self) -> bool {
        self.active_w < self.window_w && self.active_h == self.window_h
    }

    pub fn is_letterboxed(&self) -> bool {
        self.active_h < self.window_h && self.active_w == self.window_w
    }

    pub fn format_label(&self) -> String {
        if self.is_pillarboxed() {
            format!(
                "{}x{} (active {}x{} pillarboxed)",
                self.window_w, self.window_h, self.active_w, self.active_h
            )
        } else if self.is_letterboxed() {
            format!(
                "{}x{} (active {}x{} letterboxed)",
                self.window_w, self.window_h, self.active_w, self.active_h
            )
        } else {
            format!("{}x{}", self.active_w, self.active_h)
        }
    }
}

/// Action rows at the bottom of the F1 modmenu (Item 7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MenuAction {
    None,
    SaveAndRestart,
    SaveAndQuit,
}

/// Descriptor for a toggleable switch in the F1 menu with unsupported-switch gating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MenuSwitchEntry {
    pub key: String,
    pub label: String,
    pub enabled: bool,
    pub supported: bool,
    pub unsupported_reason: Option<String>,
}

impl MenuSwitchEntry {
    pub fn can_toggle(&self) -> bool {
        self.supported
    }
}

/// Dual-FPS (rendered + frame-generated) window title formatter.
#[derive(Debug)]
pub struct DualFpsTitle {
    title_name: String,
    last_sample: Instant,
    last_native_frames: u64,
    last_generated_frames: u64,
    pub rendered_fps: f64,
    pub fg_total_fps: f64,
    pub last_frametime_ms: f64,
}

impl DualFpsTitle {
    pub fn new(title_name: impl Into<String>) -> Self {
        Self {
            title_name: title_name.into(),
            last_sample: Instant::now(),
            last_native_frames: 0,
            last_generated_frames: 0,
            rendered_fps: 0.0,
            fg_total_fps: 0.0,
            last_frametime_ms: 0.0,
        }
    }

    /// Updates FPS counters from cumulative native + generated frame counts.
    /// Returns `Some(formatted_title)` whenever the sampling window (>= 250 ms) elapses.
    pub fn update(&mut self, native_frames: u64, generated_frames: u64) -> Option<String> {
        let elapsed = self.last_sample.elapsed().as_secs_f64();
        if elapsed < 0.25 {
            return None;
        }
        let d_native = native_frames.saturating_sub(self.last_native_frames);
        let d_gen = generated_frames.saturating_sub(self.last_generated_frames);
        self.rendered_fps = d_native as f64 / elapsed;
        self.fg_total_fps = (d_native + d_gen) as f64 / elapsed;
        self.last_frametime_ms = if self.rendered_fps > 0.01 {
            1000.0 / self.rendered_fps
        } else {
            0.0
        };
        self.last_native_frames = native_frames;
        self.last_generated_frames = generated_frames;
        self.last_sample = Instant::now();
        Some(self.format_title(d_gen > 0))
    }

    /// Formats the dual-FPS window title string.
    pub fn format_title(&self, fg_active: bool) -> String {
        if fg_active && self.fg_total_fps > self.rendered_fps + 0.5 {
            format!(
                "Strata - {} | {:.1} FPS (FG: {:.1} FPS) | {:.1} ms",
                self.title_name, self.rendered_fps, self.fg_total_fps, self.last_frametime_ms
            )
        } else {
            format!(
                "Strata - {} | {:.1} FPS | {:.1} ms",
                self.title_name, self.rendered_fps, self.last_frametime_ms
            )
        }
    }
}

/// Paintable egui-style overlay frame model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayFrameModel {
    pub visible: bool,
    pub fps_only: bool,
    pub window_title: String,
    pub rendered_fps: f64,
    pub fg_total_fps: f64,
    pub frametime_ms: f64,
    pub frametime_history_ms: Vec<f64>,
    pub viewport: Option<FrameViewport>,
    pub switches: LiveSwitchSnapshot,
    pub hud_lines: Vec<String>,
}

/// Stateful in-game overlay controller.
#[derive(Debug)]
pub struct OverlayState {
    frametimes: VecDeque<f64>,
    pub title: DualFpsTitle,
    pub last_title_text: String,
    pub viewport: Option<FrameViewport>,
    pub pending_action: MenuAction,
}

impl OverlayState {
    pub fn new(title_name: impl Into<String>) -> Self {
        let title = DualFpsTitle::new(title_name);
        let last_title_text = title.format_title(false);
        Self {
            frametimes: VecDeque::with_capacity(OVERLAY_GRAPH_SAMPLES),
            title,
            last_title_text,
            viewport: None,
            pending_action: MenuAction::None,
        }
    }

    pub fn set_viewport(&mut self, viewport: FrameViewport) {
        self.viewport = Some(viewport);
    }

    pub fn request_action(&mut self, action: MenuAction) {
        self.pending_action = action;
    }

    /// Builds the F1 menu switch list with unsupported-switch gating and save/restart/quit rows.
    pub fn build_f1_menu_entries(
        &self,
        snap: &LiveSwitchSnapshot,
        fg_supported: bool,
        cas_supported: bool,
    ) -> (Vec<MenuSwitchEntry>, Vec<MenuAction>) {
        let entries = vec![
            MenuSwitchEntry {
                key: "STRATA_FPS_ONLY".into(),
                label: "FPS-Only HUD".into(),
                enabled: snap.fps_only,
                supported: true,
                unsupported_reason: None,
            },
            MenuSwitchEntry {
                key: "STRATA_CAS".into(),
                label: "CAS Sharpening".into(),
                enabled: snap.cas_enabled,
                supported: cas_supported,
                unsupported_reason: (!cas_supported).then(|| "CAS shader unavailable".into()),
            },
            MenuSwitchEntry {
                key: "STRATA_FG".into(),
                label: "Frame Generation".into(),
                enabled: snap.fg_enabled,
                supported: fg_supported,
                unsupported_reason: (!fg_supported).then(|| "GPU/SDK lacks Frame Generation".into()),
            },
        ];
        let actions = vec![MenuAction::SaveAndRestart, MenuAction::SaveAndQuit];
        (entries, actions)
    }

    pub fn push_frametime_ms(&mut self, ms: f64) {
        if self.frametimes.len() >= OVERLAY_GRAPH_SAMPLES {
            self.frametimes.pop_front();
        }
        self.frametimes.push_back(ms);
    }

    pub fn on_present(
        &mut self,
        frametime_ms: f64,
        native_frames: u64,
        generated_frames: u64,
        switches: &LiveAtomicSwitches,
    ) -> OverlayFrameModel {
        self.push_frametime_ms(frametime_ms);
        if let Some(updated) = self.title.update(native_frames, generated_frames) {
            self.last_title_text = updated;
        }
        let snap = switches.snapshot();
        let locale = OverlayLocale::from_env();
        let hud_lines = if snap.fps_only {
            vec![format!(
                "{:.1} FPS ({:.1} ms)",
                self.title.rendered_fps, frametime_ms
            )]
        } else {
            let mut lines = vec![
                self.last_title_text.clone(),
                format!(
                    "{}: CAS={} FG={} NoDraws={} SideB={} Cap={}",
                    locale.switches_label(),
                    locale.on_off(snap.cas_enabled),
                    locale.on_off(snap.fg_enabled),
                    locale.on_off(snap.no_draws),
                    if snap.hot_ab_side_b { "B" } else { "A" },
                    snap.frame_cap_fps
                ),
            ];
            if let Some(vp) = self.viewport {
                lines.push(format!("Frame: {}", vp.format_label()));
            }
            lines
        };
        OverlayFrameModel {
            visible: snap.overlay_visible,
            fps_only: snap.fps_only,
            window_title: self.last_title_text.clone(),
            rendered_fps: self.title.rendered_fps,
            fg_total_fps: self.title.fg_total_fps,
            frametime_ms,
            frametime_history_ms: self.frametimes.iter().copied().collect(),
            viewport: self.viewport,
            switches: snap,
            hud_lines,
        }
    }
}

/// In-game overlay multi-language localization (`STRATA_OVERLAY_LANG`, Item 90).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverlayLocale {
    En,
    Es,
    Fr,
    De,
    Ja,
    Zh,
    Ar,
    Tr,
    Ru,
    Pt,
}

impl OverlayLocale {
    pub fn from_env() -> Self {
        let raw = std::env::var("STRATA_OVERLAY_LANG").unwrap_or_else(|_| "en".to_string());
        Self::parse(&raw)
    }

    pub fn parse(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().split(['-', '_']).next().unwrap_or("en") {
            "es" => Self::Es,
            "fr" => Self::Fr,
            "de" => Self::De,
            "ja" => Self::Ja,
            "zh" => Self::Zh,
            "ar" => Self::Ar,
            "tr" => Self::Tr,
            "ru" => Self::Ru,
            "pt" => Self::Pt,
            _ => Self::En,
        }
    }

    pub fn switches_label(self) -> &'static str {
        match self {
            Self::En => "Switches",
            Self::Es => "Interruptores",
            Self::Fr => "Commutateurs",
            Self::De => "Schalter",
            Self::Ja => "スイッチ",
            Self::Zh => "开关",
            Self::Ar => "المفاتيح",
            Self::Tr => "Anahtarlar",
            Self::Ru => "Переключатели",
            Self::Pt => "Interruptores",
        }
    }

    pub fn on_off(self, enabled: bool) -> &'static str {
        match (self, enabled) {
            (Self::Es, true) => "SÍ",
            (Self::Es, false) => "NO",
            (Self::Fr, true) => "OUI",
            (Self::Fr, false) => "NON",
            (Self::De, true) => "EIN",
            (Self::De, false) => "AUS",
            (Self::Tr, true) => "AÇIK",
            (Self::Tr, false) => "KAPALI",
            (Self::Ar, true) => "تشغيل",
            (Self::Ar, false) => "إيقاف",
            (_, true) => "ON",
            (_, false) => "OFF",
        }
    }
}

/// Version-keyed `warmed` marker + `STRATA_WARMUP_RESTART` helper (Item 90).
pub fn warmup_restart_needed(cache_dir: &std::path::Path, build_version: &str) -> bool {
    if std::env::var("STRATA_WARMUP_RESTART").as_deref() != Ok("1") {
        return false;
    }
    let marker = cache_dir.join("warmed");
    match std::fs::read_to_string(&marker) {
        Ok(existing) => existing.trim() != build_version.trim(),
        Err(_) => true,
    }
}

/// Writes the version-keyed `warmed` marker after first-run shader warming completes.
pub fn write_warmed_marker(cache_dir: &std::path::Path, build_version: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(cache_dir)?;
    std::fs::write(cache_dir.join("warmed"), format!("{}\n", build_version.trim()))
}

/// First-start auto-restart workaround (`STRATA_FIRST_START_RESTART`, Item 89).
///
/// Opt-in ~30 s auto-restart after world entry on the first run of a new build to clear
/// the first-run ~14 fps lock.
pub fn first_start_restart_delay_secs(cache_dir: &std::path::Path, build_version: &str) -> Option<u64> {
    let raw = std::env::var("STRATA_FIRST_START_RESTART").ok()?;
    let trimmed = raw.trim();
    if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") || trimmed.is_empty() {
        return None;
    }
    let marker = cache_dir.join("first-start-done");
    if let Ok(existing) = std::fs::read_to_string(&marker) {
        if existing.trim() == build_version.trim() {
            return None;
        }
    }
    let secs = trimmed.parse::<u64>().unwrap_or(30).max(5);
    Some(secs)
}

/// Environment variable enabling the data-streaming loading screen (`STRATA_LOADING_SCREEN=1`, Item 7.6).
pub const LOADING_SCREEN_ENV: &str = "STRATA_LOADING_SCREEN";

/// Interactive data-streaming loading screen state (`STRATA_LOADING_SCREEN`, Item 7.6).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadingScreenState {
    pub enabled: bool,
    pub active: bool,
    pub directstorage_mb_s: f64,
    pub active_archive: String,
    pub pipelines_hydrated: u32,
    pub pipelines_total: u32,
    pub audio_auto_muted: bool,
    pub f3_peek_active: bool,
}

#[allow(dead_code)]
impl LoadingScreenState {
    pub fn from_env() -> Self {
        let enabled = std::env::var(LOADING_SCREEN_ENV)
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
            .unwrap_or(false);
        Self {
            enabled,
            active: enabled,
            directstorage_mb_s: 0.0,
            active_archive: String::new(),
            pipelines_hydrated: 0,
            pipelines_total: 0,
            audio_auto_muted: enabled,
            f3_peek_active: false,
        }
    }

    pub fn update_streaming(
        &mut self,
        directstorage_mb_s: f64,
        active_archive: &str,
        pipelines_hydrated: u32,
        pipelines_total: u32,
    ) {
        self.directstorage_mb_s = directstorage_mb_s.max(0.0);
        self.active_archive = active_archive.to_string();
        self.pipelines_hydrated = pipelines_hydrated;
        self.pipelines_total = pipelines_total;
        if pipelines_total > 0 && pipelines_hydrated >= pipelines_total && directstorage_mb_s <= 0.01 {
            self.active = false;
            self.audio_auto_muted = false;
        }
    }

    /// Toggles `F3` peek so the user can inspect the underlying scene during loading.
    pub fn toggle_f3_peek(&mut self) -> bool {
        self.f3_peek_active = !self.f3_peek_active;
        self.f3_peek_active
    }

    pub fn should_mute_audio(&self) -> bool {
        self.enabled && self.active && self.audio_auto_muted && !self.f3_peek_active
    }

    pub fn progress_ratio(&self) -> f32 {
        if self.pipelines_total == 0 {
            0.0
        } else {
            (self.pipelines_hydrated as f32 / self.pipelines_total as f32).clamp(0.0, 1.0)
        }
    }

    pub fn format_overlay_lines(&self) -> Vec<String> {
        if !self.enabled || !self.active || self.f3_peek_active {
            return Vec::new();
        }
        vec![
            format!(
                "DirectStorage: {:.1} MB/s | Archive: {}",
                self.directstorage_mb_s,
                if self.active_archive.is_empty() {
                    "idle"
                } else {
                    &self.active_archive
                }
            ),
            format!(
                "Pipelines: {}/{} ({:.0}%) | Audio: {} | [F3] Peek",
                self.pipelines_hydrated,
                self.pipelines_total,
                self.progress_ratio() * 100.0,
                if self.should_mute_audio() { "MUTED" } else { "ON" }
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loading_screen_tracks_directstorage_hydration_audio_mute_and_f3_peek() {
        let mut ls = LoadingScreenState {
            enabled: true,
            active: true,
            directstorage_mb_s: 0.0,
            active_archive: String::new(),
            pipelines_hydrated: 0,
            pipelines_total: 100,
            audio_auto_muted: true,
            f3_peek_active: false,
        };
        ls.update_streaming(842.5, "data_a.pak", 50, 100);
        assert!(ls.should_mute_audio());
        assert!((ls.progress_ratio() - 0.5).abs() < 1e-5);
        let lines = ls.format_overlay_lines();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("842.5 MB/s"));
        assert!(lines[0].contains("data_a.pak"));
        assert!(lines[1].contains("50/100"));

        assert!(ls.toggle_f3_peek());
        assert!(!ls.should_mute_audio());
        assert!(ls.format_overlay_lines().is_empty());
    }

    #[test]
    fn dual_fps_title_formats_rendered_and_fg() {
        let mut title = DualFpsTitle::new("SampleTitle");
        title.rendered_fps = 60.0;
        title.fg_total_fps = 120.0;
        title.last_frametime_ms = 16.7;
        let dual = title.format_title(true);
        assert!(dual.contains("60.0 FPS (FG: 120.0 FPS)"));
        let single = title.format_title(false);
        assert!(single.contains("60.0 FPS | 16.7 ms"));
        assert!(!single.contains("FG:"));
    }

    #[test]
    fn live_atomics_apply_hot_ab_changes() {
        let switches = LiveAtomicSwitches::default();
        let change = SwitchChange {
            key: "STRATA_CAS".to_string(),
            old_value: None,
            new_value: Some("1".to_string()),
        };
        assert!(switches.apply_change(&change));
        assert!(switches.cas_enabled.load(Ordering::Relaxed));

        let cap_change = SwitchChange {
            key: "STRATA_FRAME_CAP".to_string(),
            old_value: None,
            new_value: Some("90".to_string()),
        };
        assert!(switches.apply_change(&cap_change));
        assert_eq!(switches.frame_cap_fps.load(Ordering::Relaxed), 90);
    }

    #[test]
    fn overlay_state_builds_frame_model() {
        let switches = LiveAtomicSwitches::default();
        switches.overlay_visible.store(true, Ordering::Relaxed);
        let mut overlay = OverlayState::new("TestTitle");
        let model = overlay.on_present(16.6, 60, 60, &switches);
        assert!(model.visible);
        assert_eq!(model.frametime_history_ms.len(), 1);
        assert_eq!(model.hud_lines.len(), 2);
    }
}
