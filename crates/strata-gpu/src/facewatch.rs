//! Character/face draw & skinning-CBV watch diagnostics (`facewatch.rs`).
//!
//! Monitors skinned character/face draws for missing/zeroed CBV bindings or
//! late-CBV promotion anomalies that cause character deformation glitches.

/// Recorded anomaly on a watched character/face draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaceWatchAnomaly {
    pub frame_index: u64,
    pub draw_index: u32,
    pub shader_hash: u64,
    pub cbv_va: u64,
    pub cbv_size: u32,
}

/// Character/face draw diagnostic watcher.
#[derive(Debug, Default)]
pub struct FaceWatcher {
    pub enabled: bool,
    watched_hashes: Vec<u64>,
    anomalies: Vec<FaceWatchAnomaly>,
}

impl FaceWatcher {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            watched_hashes: Vec::new(),
            anomalies: Vec::new(),
        }
    }

    pub fn watch_shader(&mut self, shader_hash: u64) {
        if !self.watched_hashes.contains(&shader_hash) {
            self.watched_hashes.push(shader_hash);
        }
    }

    /// Inspect a draw's bone/skinning CBV binding; logs an anomaly if null or undersized.
    pub fn inspect_draw(
        &mut self,
        frame_index: u64,
        draw_index: u32,
        shader_hash: u64,
        cbv_va: u64,
        cbv_size: u32,
    ) -> bool {
        if !self.enabled || !self.watched_hashes.contains(&shader_hash) {
            return false;
        }
        if cbv_va == 0 || cbv_size < 256 {
            self.anomalies.push(FaceWatchAnomaly {
                frame_index,
                draw_index,
                shader_hash,
                cbv_va,
                cbv_size,
            });
            return true;
        }
        false
    }

    pub fn anomalies(&self) -> &[FaceWatchAnomaly] {
        &self.anomalies
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_null_or_undersized_skinning_cbv_on_watched_shader() {
        let mut fw = FaceWatcher::new(true);
        fw.watch_shader(0xCAFE_BABE);
        assert!(!fw.inspect_draw(1, 0, 0xCAFE_BABE, 0x10000, 1024));
        assert!(fw.inspect_draw(1, 1, 0xCAFE_BABE, 0, 0));
        assert_eq!(fw.anomalies().len(), 1);
    }
}
