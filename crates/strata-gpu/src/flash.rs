//! Foliage / luminance flash detector (`STRATA_FLASH_DIAG=1`).
//!
//! Tracks per-frame mean luminance and flags sudden single-frame luminance
//! spikes (e.g. uninitialized foliage / RT GI flashes) for capture or logging.

/// One detected luminance flash event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlashEvent {
    pub frame_index: u64,
    pub prev_luma: f32,
    pub curr_luma: f32,
    pub ratio: f32,
}

/// Foliage / luminance flash detector (`STRATA_FLASH_DIAG`).
#[derive(Debug)]
pub struct FlashDetector {
    pub enabled: bool,
    pub spike_ratio_threshold: f32,
    pub min_luma_delta: f32,
    last_luma: Option<f32>,
    events: Vec<FlashEvent>,
}

impl Default for FlashDetector {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_FLASH_DIAG")
            .map(|v| v.trim() != "0")
            .unwrap_or(false);
        Self::new(enabled, 2.5, 0.25)
    }
}

impl FlashDetector {
    pub fn new(enabled: bool, spike_ratio_threshold: f32, min_luma_delta: f32) -> Self {
        Self {
            enabled,
            spike_ratio_threshold: spike_ratio_threshold.max(1.1),
            min_luma_delta: min_luma_delta.max(0.01),
            last_luma: None,
            events: Vec::new(),
        }
    }

    /// Observe frame mean luminance; returns `Some(FlashEvent)` when a flash is detected.
    pub fn observe_frame(&mut self, frame_index: u64, mean_luma: f32) -> Option<FlashEvent> {
        let prev = self.last_luma.replace(mean_luma)?;
        if !self.enabled {
            return None;
        }
        let delta = mean_luma - prev;
        let ratio = if prev > 1e-4 {
            mean_luma / prev
        } else {
            f32::INFINITY
        };
        if delta >= self.min_luma_delta && ratio >= self.spike_ratio_threshold {
            let ev = FlashEvent {
                frame_index,
                prev_luma: prev,
                curr_luma: mean_luma,
                ratio,
            };
            self.events.push(ev);
            return Some(ev);
        }
        None
    }

    pub fn events(&self) -> &[FlashEvent] {
        &self.events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_single_frame_luminance_spike() {
        let mut det = FlashDetector::new(true, 2.5, 0.25);
        assert!(det.observe_frame(1, 0.20).is_none());
        assert!(det.observe_frame(2, 0.22).is_none());
        let ev = det.observe_frame(3, 0.85).expect("flash detected");
        assert_eq!(ev.frame_index, 3);
        assert_eq!(det.events().len(), 1);
    }
}
