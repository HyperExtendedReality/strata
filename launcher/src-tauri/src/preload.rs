//! Out-of-process shader preload progress & live FSR/FG control panel state (Item #55).

use serde::{Deserialize, Serialize};

/// Live FSR / Frame Generation control panel state exposed to the launcher UI.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LiveUpscalerPanel {
    pub upscaler: String,
    pub quality_mode: String,
    pub frame_gen: String,
    pub render_scale_percent: u8,
    pub launcher_owned: bool,
}

impl Default for LiveUpscalerPanel {
    fn default() -> Self {
        Self {
            upscaler: "auto".into(),
            quality_mode: "quality".into(),
            frame_gen: "off".into(),
            render_scale_percent: 100,
            launcher_owned: true,
        }
    }
}

/// Snapshot emitted by an out-of-process preload worker (`strata-cli prepare --progress-json`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PreloadUiSnapshot {
    pub active: bool,
    pub compiled: usize,
    pub total: usize,
    pub failed: usize,
    pub phase: String,
}

impl PreloadUiSnapshot {
    pub fn percent(&self) -> u8 {
        if self.total == 0 {
            0
        } else {
            ((self.compiled * 100) / self.total).min(100) as u8
        }
    }
}
