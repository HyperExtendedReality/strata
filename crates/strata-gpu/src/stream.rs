//! One-line-per-frame texture stream telemetry (`STRATA_STREAM_LOG=1`).

/// Per-frame texture streaming counters emitted as a compact single-line log.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FrameStreamStats {
    pub frame_index: u64,
    pub uploads: u32,
    pub upload_bytes: u64,
    pub evictions: u32,
    pub evicted_bytes: u64,
    pub mip_promotions: u32,
    pub resident_textures: u32,
    pub resident_mb: u32,
    pub pending_queue: u32,
}

impl FrameStreamStats {
    /// Formats a single-line telemetry record for grep/CSV post-processing.
    pub fn format_line(&self) -> String {
        format!(
            "stream frame={} up={} ({:.2} MiB) evict={} ({:.2} MiB) mips={} res={} ({} MiB) q={}",
            self.frame_index,
            self.uploads,
            self.upload_bytes as f64 / (1024.0 * 1024.0),
            self.evictions,
            self.evicted_bytes as f64 / (1024.0 * 1024.0),
            self.mip_promotions,
            self.resident_textures,
            self.resident_mb,
            self.pending_queue,
        )
    }
}

/// Rolling accumulator for texture stream telemetry.
#[derive(Debug, Default)]
pub struct StreamTelemetry {
    enabled: bool,
    current: FrameStreamStats,
    total_upload_bytes: u64,
    total_evicted_bytes: u64,
}

impl StreamTelemetry {
    pub fn from_env() -> Self {
        let enabled = crate::envx::var("STRATA_STREAM_LOG")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self::new(enabled)
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            current: FrameStreamStats::default(),
            total_upload_bytes: 0,
            total_evicted_bytes: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn record_upload(&mut self, bytes: u64) {
        self.current.uploads = self.current.uploads.saturating_add(1);
        self.current.upload_bytes = self.current.upload_bytes.saturating_add(bytes);
        self.total_upload_bytes = self.total_upload_bytes.saturating_add(bytes);
    }

    pub fn record_eviction(&mut self, bytes: u64) {
        self.current.evictions = self.current.evictions.saturating_add(1);
        self.current.evicted_bytes = self.current.evicted_bytes.saturating_add(bytes);
        self.total_evicted_bytes = self.total_evicted_bytes.saturating_add(bytes);
    }

    pub fn record_mip_promotion(&mut self) {
        self.current.mip_promotions = self.current.mip_promotions.saturating_add(1);
    }

    /// Finalize the current frame and return the formatted line if enabled.
    pub fn end_frame(
        &mut self,
        frame_index: u64,
        resident_textures: u32,
        resident_mb: u32,
        pending_queue: u32,
    ) -> Option<String> {
        self.current.frame_index = frame_index;
        self.current.resident_textures = resident_textures;
        self.current.resident_mb = resident_mb;
        self.current.pending_queue = pending_queue;
        let line = self.enabled.then(|| self.current.format_line());
        self.current = FrameStreamStats::default();
        line
    }

    pub fn total_upload_bytes(&self) -> u64 {
        self.total_upload_bytes
    }

    pub fn total_evicted_bytes(&self) -> u64 {
        self.total_evicted_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_one_line_per_frame_and_resets() {
        let mut tel = StreamTelemetry::new(true);
        tel.record_upload(2 * 1024 * 1024);
        tel.record_eviction(512 * 1024);
        tel.record_mip_promotion();
        let line = tel.end_frame(42, 300, 1024, 4).expect("enabled");
        assert!(line.contains("frame=42"));
        assert!(line.contains("up=1 (2.00 MiB)"));
        assert!(line.contains("evict=1 (0.50 MiB)"));
        assert!(line.contains("mips=1"));
        assert_eq!(tel.total_upload_bytes(), 2 * 1024 * 1024);

        let next = tel.end_frame(43, 300, 1024, 0).expect("enabled");
        assert!(next.contains("up=0 (0.00 MiB)"));
    }
}
