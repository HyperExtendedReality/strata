//! Lightweight in-app stats overlay (F3) and live settings menu (F1)
//! composited directly onto RGBA8 swapchain/present frames with zero external
//! font or UI dependencies.

/// Live frame statistics displayed in the F3 overlay panel.
#[derive(Debug, Default, Clone, Copy)]
pub struct FrameStats {
    pub fps: f32,
    pub frame_ms: f32,
    pub draws: u32,
    pub dispatches: u32,
    pub pipelines_cached: u32,
    pub vram_used_mb: u32,
}

/// Extended telemetry for the F3 HUD, F2 `WHAT LIMITS FPS` advisor, and window title.
#[derive(Debug, Default, Clone, Copy)]
pub struct HudTelemetry {
    pub native_fps: f32,
    pub displayed_fps: f32,
    pub one_percent_low_fps: f32,
    pub ram_used_mb: u32,
    pub vram_used_mb: u32,
    pub shared_used_mb: u32,
    pub compile_queue_len: u32,
    pub cpu_pct: f32,
    pub busiest_thread_pct: f32,
    pub gpu_ms: f32,
    pub cpu_ms: f32,
}

/// 120-frame rolling frame-time graph and 1% low FPS calculator.
#[derive(Debug, Clone)]
pub struct FrameTimeHistory {
    samples_ms: [f32; 120],
    cursor: usize,
    count: usize,
}

impl Default for FrameTimeHistory {
    fn default() -> Self {
        Self {
            samples_ms: [0.0; 120],
            cursor: 0,
            count: 0,
        }
    }
}

impl FrameTimeHistory {
    pub fn push(&mut self, frame_ms: f32) {
        if !frame_ms.is_finite() || frame_ms <= 0.0 {
            return;
        }
        self.samples_ms[self.cursor] = frame_ms.max(0.001);
        self.cursor = (self.cursor + 1) % self.samples_ms.len();
        self.count = (self.count + 1).min(self.samples_ms.len());
    }

    pub fn one_percent_low_fps(&self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let mut sorted: Vec<f32> = self.samples_ms[..self.count].to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let slowest = &sorted[..sorted.len().div_ceil(100)];
        1000.0 / (slowest.iter().sum::<f32>() / slowest.len() as f32)
    }

    pub fn recent_ms(&self) -> Vec<f32> {
        let len = self.samples_ms.len();
        let first = (self.cursor + len - self.count) % len;
        let end = first + self.count;
        if end <= len {
            self.samples_ms[first..end].to_vec()
        } else {
            self.samples_ms[first..]
                .iter()
                .chain(&self.samples_ms[..end - len])
                .copied()
                .collect()
        }
    }
}

/// Automatic top compile banner text whenever the precompiler queue is non-empty.
pub fn compile_banner_text(queue_len: u32) -> Option<String> {
    (queue_len > 0).then(|| format!("COMPILING SHADERS: {queue_len} LEFT"))
}

/// F2 `WHAT LIMITS FPS` live bottleneck advisor.
pub fn bottleneck_advice(t: &HudTelemetry) -> &'static str {
    if t.compile_queue_len > 0 {
        "Shader compilation active — expect brief stutters until queue drains"
    } else if t.shared_used_mb > 1024 {
        "VRAM overflow into shared system RAM — lower texture/memory profile"
    } else if t.gpu_ms > t.cpu_ms * 1.25 {
        "GPU bound — lower resolution scale or enable upscaling"
    } else if t.cpu_ms > t.gpu_ms * 1.25 || t.busiest_thread_pct > 90.0 {
        "CPU bound — single-thread submission/simulation limit"
    } else {
        "Balanced GPU/CPU pacing"
    }
}

/// Window title telemetry summary with dual `NATIVE / FG` FPS and CPU %.
pub fn window_title_summary(t: &HudTelemetry) -> String {
    format!(
        "Strata | NATIVE {:.0} / FG {:.0} FPS (1% {:.0}) | CPU {:.0}% (top {:.0}%)",
        t.native_fps, t.displayed_fps, t.one_percent_low_fps, t.cpu_pct, t.busiest_thread_pct
    )
}

/// Interactive F1 settings menu state (Arrow Up/Down/Left/Right, Esc).
#[derive(Debug, Clone)]
pub struct SettingsMenu {
    pub open: bool,
    pub stats_visible: bool,
    pub advisor_visible: bool,
    pub save_and_close_requested: bool,
    pub selected: usize,
    pub upscale_mode: u8, // 0=Auto, 1=FSR, 2=DLSS, 3=Bilinear
    pub frame_cap_fps: u32,
}

impl Default for SettingsMenu {
    fn default() -> Self {
        Self {
            open: false,
            stats_visible: false,
            advisor_visible: false,
            save_and_close_requested: false,
            selected: 0,
            upscale_mode: 0,
            frame_cap_fps: 60,
        }
    }
}

/// Packed GPU push-constants for `overlay_hud.slang` (HDR10, dual FPS, shared-RAM bar).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct HudPushConstants {
    pub native_fps: f32,
    pub displayed_fps: f32,
    pub shared_ram_ratio: f32,
    pub compile_queue_len: u32,
    pub flags: u32, // bit 0=stats, bit 1=advisor, bit 2=menu, bit 3=hdr10
}

/// Live HUD/menu controller wiring `window::take_hotkey_flags()`, `FrameTimeHistory`,
/// `HudTelemetry`, `window_title_summary` (`SetWindowTextW`), and `SettingsMenu`.
#[derive(Debug, Default)]
pub struct HudOverlayController {
    pub menu: SettingsMenu,
    pub history: FrameTimeHistory,
    pub hdr10: bool,
}

impl HudOverlayController {
    pub fn poll_hotkeys(&mut self) -> bool {
        let flags = crate::window::take_hotkey_flags();
        if (flags & 0b0001) != 0 || (flags & 0b1000) != 0 {
            self.menu.toggle_menu();
        }
        if (flags & 0b0010) != 0 {
            self.menu.advisor_visible = !self.menu.advisor_visible;
        }
        if (flags & 0b0100) != 0 {
            self.menu.toggle_stats();
        }
        flags != 0
    }

    /// Polls F1-F4 hotkeys, updates frame history and window title, and returns
    /// GPU push constants for `overlay_hud.slang`.
    pub fn tick(
        &mut self,
        hwnd: *mut std::ffi::c_void,
        frame_ms: f32,
        mut telemetry: HudTelemetry,
    ) -> HudPushConstants {
        self.poll_hotkeys();
        self.history.push(frame_ms);
        telemetry.one_percent_low_fps = self.history.one_percent_low_fps();
        let title = window_title_summary(&telemetry);
        crate::window::set_window_title(hwnd, &title);

        let total_mem = (telemetry.vram_used_mb + telemetry.shared_used_mb).max(1) as f32;
        let mut gpu_flags = 0u32;
        if self.menu.stats_visible {
            gpu_flags |= 1 << 0;
        }
        if self.menu.advisor_visible {
            gpu_flags |= 1 << 1;
        }
        if self.menu.open {
            gpu_flags |= 1 << 2;
        }
        if self.hdr10 {
            gpu_flags |= 1 << 3;
        }
        HudPushConstants {
            native_fps: telemetry.native_fps,
            displayed_fps: telemetry.displayed_fps,
            shared_ram_ratio: (telemetry.shared_used_mb as f32 / total_mem).clamp(0.0, 1.0),
            compile_queue_len: telemetry.compile_queue_len,
            flags: gpu_flags,
        }
    }

    pub fn build_hud_lines(&self, t: &HudTelemetry) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(banner) = compile_banner_text(t.compile_queue_len) {
            lines.push(banner);
        }
        if self.menu.stats_visible {
            lines.push(format!(
                "FPS: NATIVE {:.0} / FG {:.0} (1% {:.0})",
                t.native_fps, t.displayed_fps, t.one_percent_low_fps
            ));
            lines.push(format!(
                "MEM: VRAM {} MB | SHARED {} MB | RAM {} MB",
                t.vram_used_mb, t.shared_used_mb, t.ram_used_mb
            ));
        }
        if self.menu.advisor_visible {
            lines.push(format!("WHAT LIMITS FPS: {}", bottleneck_advice(t)));
        }
        lines
    }
}

impl SettingsMenu {
    pub fn toggle_menu(&mut self) {
        self.open = !self.open;
    }

    pub fn toggle_stats(&mut self) {
        self.stats_visible = !self.stats_visible;
    }

    /// Suppresses title keyboard input while the F1 settings menu is open.
    pub fn suppresses_title_keyboard(&self) -> bool {
        self.open
    }

    pub fn move_up(&mut self) {
        self.selected = self.selected.saturating_sub(1);
    }

    pub fn move_down(&mut self) {
        self.selected = (self.selected + 1).min(1);
    }

    pub fn adjust_selected(&mut self, delta: i32) {
        match self.selected {
            0 => self.upscale_mode = ((self.upscale_mode as i32 + delta).rem_euclid(4)) as u8,
            1 => {
                let caps = [30u32, 60, 120, 0];
                let idx = caps
                    .iter()
                    .position(|&c| c == self.frame_cap_fps)
                    .unwrap_or(1) as i32;
                self.frame_cap_fps = caps[(idx + delta).rem_euclid(caps.len() as i32) as usize];
            }
            _ => {}
        }
    }

    /// Formats the F3 stats panel lines.
    pub fn format_stats_lines(stats: &FrameStats) -> Vec<String> {
        vec![
            format!("STRATA  {:.1} FPS ({:.2} ms)", stats.fps, stats.frame_ms),
            format!("DRAWS {}  DISPATCH {}", stats.draws, stats.dispatches),
            format!(
                "PSO {}  VRAM {} MB",
                stats.pipelines_cached, stats.vram_used_mb
            ),
        ]
    }
}

/// Overlay draw-skip reason diagnostics displayed when draws are skipped (D3).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DrawSkipDiagnostic {
    pub missing_pso: u32,
    pub blacklisted_pso: u32,
    pub invalid_indirect: u32,
    pub predicated_out: u32,
    pub no_draws_mode: u32,
}

impl DrawSkipDiagnostic {
    pub fn total_skipped(&self) -> u32 {
        self.missing_pso
            .saturating_add(self.blacklisted_pso)
            .saturating_add(self.invalid_indirect)
            .saturating_add(self.predicated_out)
            .saturating_add(self.no_draws_mode)
    }

    pub fn format_overlay_line(&self) -> Option<String> {
        let total = self.total_skipped();
        (total > 0).then(|| {
            format!(
                "SKIPPED DRAWS: {total} (pso={} bl={} ind={} pred={} nodraw={})",
                self.missing_pso,
                self.blacklisted_pso,
                self.invalid_indirect,
                self.predicated_out,
                self.no_draws_mode
            )
        })
    }
}

/// Blends a semi-transparent dark backdrop rectangle into an RGBA8 framebuffer
/// for the overlay panel or F1 menu.
pub fn composite_backdrop_rgba8(
    fb: &mut [u8],
    fb_w: u32,
    fb_h: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    alpha: u8,
) {
    let x1 = x.saturating_add(w).min(fb_w);
    let y1 = y.saturating_add(h).min(fb_h);
    let inv = 255u32.saturating_sub(u32::from(alpha));
    for py in y..y1 {
        for px in x..x1 {
            let idx = ((py * fb_w + px) as usize) * 4;
            if idx + 4 > fb.len() {
                continue;
            }
            fb[idx] = ((u32::from(fb[idx]) * inv) / 255) as u8;
            fb[idx + 1] = ((u32::from(fb[idx + 1]) * inv) / 255) as u8;
            fb[idx + 2] = ((u32::from(fb[idx + 2]) * inv) / 255) as u8;
            fb[idx + 3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_menu_and_backdrop_work() {
        let mut m = SettingsMenu::default();
        m.toggle_menu();
        assert!(m.open);
        m.adjust_selected(1);
        assert_eq!(m.upscale_mode, 1);
        m.move_down();
        m.adjust_selected(1);
        assert_eq!(m.frame_cap_fps, 120);

        let lines = SettingsMenu::format_stats_lines(&FrameStats {
            fps: 60.0,
            frame_ms: 16.67,
            draws: 420,
            dispatches: 95,
            pipelines_cached: 128,
            vram_used_mb: 2048,
        });
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("60.0 FPS"));

        let mut fb = vec![200u8; 16 * 16 * 4];
        composite_backdrop_rgba8(&mut fb, 16, 16, 2, 2, 4, 4, 128);
        assert!(fb[(2 * 16 + 2) * 4] < 110);
    }

    #[test]
    fn hud_telemetry_banner_advice_and_window_title() {
        let mut hist = FrameTimeHistory::default();
        for _ in 0..100 {
            hist.push(16.0);
        }
        hist.push(50.0);
        assert!(hist.one_percent_low_fps() > 0.0 && hist.one_percent_low_fps() <= 62.5);

        let tel = HudTelemetry {
            native_fps: 60.0,
            displayed_fps: 120.0,
            one_percent_low_fps: 48.0,
            cpu_pct: 42.0,
            gpu_ms: 14.0,
            cpu_ms: 8.0,
            vram_used_mb: 6000,
            shared_used_mb: 512,
            ram_used_mb: 12000,
            compile_queue_len: 5,
            busiest_thread_pct: 65.0,
        };
        assert!(compile_banner_text(tel.compile_queue_len).is_some());
        assert!(compile_banner_text(0).is_none());
        assert!(!bottleneck_advice(&tel).is_empty());
        assert!(window_title_summary(&tel).contains("120"));

        let skip = DrawSkipDiagnostic {
            missing_pso: 2,
            blacklisted_pso: 1,
            invalid_indirect: 0,
            predicated_out: 3,
            no_draws_mode: 0,
        };
        assert_eq!(skip.total_skipped(), 6);
        let line = skip.format_overlay_line().unwrap();
        assert!(line.contains("SKIPPED DRAWS: 6"));
    }

    #[test]
    fn four_cause_draw_skip_and_f4_live_debug_menu_and_csv() {
        let mut s = DrawSkip4Cause::default();
        s.untranslatable = 2;
        s.memory_deferred = 3;
        s.worker_compiling = 5;
        s.rt_skipped = 1;
        assert_eq!(s.total(), 11);
        let line = s.format_line().unwrap();
        assert!(line.contains("untrans=2"));
        assert!(line.contains("mem=3"));
        assert!(line.contains("compiling=5"));
        assert!(line.contains("rt=1"));

        let mut dbg = LiveDebugMenu::default();
        assert!(!dbg.open);
        dbg.toggle();
        assert!(dbg.open);
        assert!(!dbg.skip_rt);
        dbg.toggle_selected(); // index 0 = skip_rt
        assert!(dbg.skip_rt);
        dbg.move_down();
        dbg.toggle_selected(); // index 1 = lost_work
        assert!(dbg.lost_work);
        assert!(!dbg.render_lines().is_empty());

        let tel = HudTelemetry {
            native_fps: 60.0,
            displayed_fps: 120.0,
            one_percent_low_fps: 55.0,
            ram_used_mb: 10000,
            vram_used_mb: 6000,
            shared_used_mb: 256,
            compile_queue_len: 0,
            cpu_pct: 40.0,
            busiest_thread_pct: 70.0,
            gpu_ms: 12.0,
            cpu_ms: 8.0,
        };
        let row = MonitorCsvExporter::format_row(1, 16.67, &tel, &s);
        assert!(MonitorCsvExporter::CSV_HEADER.starts_with("frame,"));
        assert!(row.starts_with("1,16.67,60.00,120.00,55.00"));
    }
}

/// Per-frame 4-cause draw-skip attribution for the overlay (#46).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DrawSkip4Cause {
    pub untranslatable: u32,
    pub memory_deferred: u32,
    pub worker_compiling: u32,
    pub rt_skipped: u32,
}

impl DrawSkip4Cause {
    pub fn total(&self) -> u32 {
        self.untranslatable
            .saturating_add(self.memory_deferred)
            .saturating_add(self.worker_compiling)
            .saturating_add(self.rt_skipped)
    }

    pub fn format_line(&self) -> Option<String> {
        let total = self.total();
        (total > 0).then(|| {
            format!(
                "SKIP4: {total} (untrans={} mem={} compiling={} rt={})",
                self.untranslatable,
                self.memory_deferred,
                self.worker_compiling,
                self.rt_skipped
            )
        })
    }
}

/// Interactive F4 live debug menu (available in release builds, arrow-key navigable) (#46).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LiveDebugMenu {
    pub open: bool,
    pub selected: usize,
    pub skip_rt: bool,
    pub lost_work: bool,
    pub stream_log: bool,
    pub tile_kinds: bool,
    pub csv_export: bool,
}

impl LiveDebugMenu {
    pub const ITEM_COUNT: usize = 5;

    pub fn toggle(&mut self) {
        self.open = !self.open;
    }

    pub fn move_up(&mut self) {
        self.selected = self.selected.saturating_sub(1);
    }

    pub fn move_down(&mut self) {
        self.selected = (self.selected + 1).min(Self::ITEM_COUNT - 1);
    }

    pub fn toggle_selected(&mut self) {
        match self.selected {
            0 => self.skip_rt = !self.skip_rt,
            1 => self.lost_work = !self.lost_work,
            2 => self.stream_log = !self.stream_log,
            3 => self.tile_kinds = !self.tile_kinds,
            4 => self.csv_export = !self.csv_export,
            _ => {}
        }
    }

    pub fn render_lines(&self) -> Vec<String> {
        let items = [
            ("Skip RT passes", self.skip_rt),
            ("Lost-work tracker", self.lost_work),
            ("Texture stream log", self.stream_log),
            ("Tile-kind census", self.tile_kinds),
            ("Monitor CSV export", self.csv_export),
        ];
        items
            .iter()
            .enumerate()
            .map(|(i, (label, on))| {
                let cursor = if i == self.selected { ">" } else { " " };
                let state = if *on { "ON " } else { "OFF" };
                format!("{cursor} [{state}] {label}")
            })
            .collect()
    }
}

/// Monitor CSV exporter for offline performance analysis & demo feeds (#53).
pub struct MonitorCsvExporter;

impl MonitorCsvExporter {
    pub const CSV_HEADER: &'static str = "frame,frame_ms,native_fps,displayed_fps,one_pct_low_fps,vram_mb,shared_mb,ram_mb,cpu_pct,gpu_ms,cpu_ms,skip_untrans,skip_mem,skip_compiling,skip_rt";

    pub fn format_row(
        frame: u64,
        frame_ms: f32,
        t: &HudTelemetry,
        skips: &DrawSkip4Cause,
    ) -> String {
        format!(
            "{frame},{frame_ms:.2},{:.2},{:.2},{:.2},{},{},{},{:.1},{:.2},{:.2},{},{},{},{}",
            t.native_fps,
            t.displayed_fps,
            t.one_percent_low_fps,
            t.vram_used_mb,
            t.shared_used_mb,
            t.ram_used_mb,
            t.cpu_pct,
            t.gpu_ms,
            t.cpu_ms,
            skips.untranslatable,
            skips.memory_deferred,
            skips.worker_compiling,
            skips.rt_skipped
        )
    }
}


/// Live F4 debug menu runtime controller wired into present/runner hot paths (Item 94).
#[derive(Debug, Default, Clone)]
pub struct F4DebugOverlayHost {
    pub menu: LiveDebugMenu,
    pub toggles_handled: u64,
}

impl F4DebugOverlayHost {
    pub fn new() -> Self {
        Self::default()
    }

    /// Handles F4 key press to toggle the live debug menu.
    pub fn on_f4_pressed(&mut self) -> bool {
        self.menu.toggle();
        self.toggles_handled += 1;
        self.menu.open
    }

    /// Returns rendered lines for the F4 overlay when open.
    pub fn active_lines(&self) -> Vec<String> {
        if self.menu.open {
            self.menu.render_lines()
        } else {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod f4_host_tests {
    use super::*;

    #[test]
    fn f4_debug_overlay_host_toggles_and_renders_live_debug_menu() {
        let mut host = F4DebugOverlayHost::new();
        assert!(host.active_lines().is_empty());
        assert!(host.on_f4_pressed());
        assert!(!host.active_lines().is_empty());
        assert_eq!(host.toggles_handled, 1);
    }
}
