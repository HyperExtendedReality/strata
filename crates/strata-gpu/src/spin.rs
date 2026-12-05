//! Automated camera-spin benchmark helper (`STRATA_SPIN`).
//!
//! Injects deterministic right-stick horizontal camera rotation for a fixed
//! duration (or frame count) so repeatable 360-degree benchmark passes can be
//! driven without manual controller input.

/// Configuration for deterministic camera-spin injection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinConfig {
    /// Enabled flag.
    pub enabled: bool,
    /// Warmup frames to wait before starting the spin.
    pub warmup_frames: u64,
    /// Duration of the spin in frames (0 = continuous).
    pub spin_frames: u64,
    /// Right-stick X deflection in `[-1.0, 1.0]`.
    pub stick_x: f32,
}

impl Default for SpinConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            warmup_frames: 60,
            spin_frames: 600,
            stick_x: 0.5,
        }
    }
}

impl SpinConfig {
    /// Parses `STRATA_SPIN`:
    /// - `"1"` / `"true"` -> default 600-frame spin at 0.5 stick_x
    /// - `"<frames>"` -> spin for `<frames>` at 0.5 stick_x
    /// - `"<frames>:<stick_x>"` -> custom frame count and stick deflection
    pub fn from_env() -> Self {
        let Ok(raw) = crate::envx::var("STRATA_SPIN") else {
            return Self::default();
        };
        Self::parse(&raw)
    }

    pub fn parse(raw: &str) -> Self {
        let s = raw.trim();
        if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("false") {
            return Self::default();
        }
        if s == "1" || s.eq_ignore_ascii_case("true") {
            return Self {
                enabled: true,
                ..Self::default()
            };
        }
        if let Some((frames_s, stick_s)) = s.split_once(':') {
            let spin_frames = frames_s.trim().parse::<u64>().unwrap_or(600);
            let stick_x = stick_s
                .trim()
                .parse::<f32>()
                .unwrap_or(0.5)
                .clamp(-1.0, 1.0);
            return Self {
                enabled: true,
                spin_frames,
                stick_x,
                ..Self::default()
            };
        }
        if let Ok(spin_frames) = s.parse::<u64>() {
            return Self {
                enabled: true,
                spin_frames,
                ..Self::default()
            };
        }
        Self::default()
    }
}

/// Stateful camera-spin driver evaluated once per gameplay frame.
#[derive(Debug, Clone)]
pub struct CameraSpinner {
    cfg: SpinConfig,
    frame: u64,
}

impl CameraSpinner {
    pub fn new(cfg: SpinConfig) -> Self {
        Self { cfg, frame: 0 }
    }

    pub fn from_env() -> Self {
        Self::new(SpinConfig::from_env())
    }

    /// Advances by one frame and returns `Some(right_stick_x)` while spinning.
    pub fn next_stick_x(&mut self) -> Option<f32> {
        if !self.cfg.enabled {
            return None;
        }
        let f = self.frame;
        self.frame = self.frame.saturating_add(1);
        if f < self.cfg.warmup_frames {
            return None;
        }
        let active = f - self.cfg.warmup_frames;
        if self.cfg.spin_frames > 0 && active >= self.cfg.spin_frames {
            return None;
        }
        Some(self.cfg.stick_x)
    }

    pub fn is_finished(&self) -> bool {
        self.cfg.enabled
            && self.cfg.spin_frames > 0
            && self.frame >= self.cfg.warmup_frames.saturating_add(self.cfg.spin_frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_respects_warmup_and_duration() {
        let cfg = SpinConfig {
            enabled: true,
            warmup_frames: 2,
            spin_frames: 3,
            stick_x: 0.75,
        };
        let mut spinner = CameraSpinner::new(cfg);
        assert_eq!(spinner.next_stick_x(), None);
        assert_eq!(spinner.next_stick_x(), None);
        assert_eq!(spinner.next_stick_x(), Some(0.75));
        assert_eq!(spinner.next_stick_x(), Some(0.75));
        assert_eq!(spinner.next_stick_x(), Some(0.75));
        assert!(spinner.is_finished());
        assert_eq!(spinner.next_stick_x(), None);
    }

    #[test]
    fn parses_env_formats() {
        let a = SpinConfig::parse("300:-0.4");
        assert!(a.enabled);
        assert_eq!(a.spin_frames, 300);
        assert!((a.stick_x - (-0.4)).abs() < 1e-6);

        let b = SpinConfig::parse("0");
        assert!(!b.enabled);
    }
}
