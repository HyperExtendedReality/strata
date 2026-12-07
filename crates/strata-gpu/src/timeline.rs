//! CPU & GPU timeline profiler with Chrome Trace JSON export and pass summary.

use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanTrack {
    Cpu,
    GpuCompute,
    GpuGraphics,
    UploadCopy,
}

#[derive(Debug, Clone)]
pub struct TimelineSpan {
    pub name: String,
    pub track: SpanTrack,
    pub start_us: u64,
    pub duration_us: u64,
}

#[derive(Debug)]
pub struct TimelineProfiler {
    epoch: Instant,
    spans: Vec<TimelineSpan>,
}

impl Default for TimelineProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl TimelineProfiler {
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            spans: Vec::new(),
        }
    }

    pub fn now_us(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64
    }

    pub fn record_span(
        &mut self,
        name: impl Into<String>,
        track: SpanTrack,
        start_us: u64,
        duration_us: u64,
    ) {
        self.spans.push(TimelineSpan {
            name: name.into(),
            track,
            start_us,
            duration_us,
        });
    }

    pub fn spans(&self) -> &[TimelineSpan] {
        &self.spans
    }

    pub fn clear(&mut self) {
        self.spans.clear();
    }

    /// Export recorded spans in Chrome Trace Event JSON format (`chrome://tracing` / Perfetto).
    pub fn to_chrome_trace_json(&self) -> String {
        let mut out = String::from("{\"traceEvents\":[");
        for (i, s) in self.spans.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let tid = match s.track {
                SpanTrack::Cpu => 1,
                SpanTrack::GpuGraphics => 2,
                SpanTrack::GpuCompute => 3,
                SpanTrack::UploadCopy => 4,
            };
            out.push_str(&format!(
                "{{\"name\":\"{}\",\"ph\":\"X\",\"ts\":{},\"dur\":{},\"pid\":1,\"tid\":{}}}",
                s.name.replace('"', "\\\""),
                s.start_us,
                s.duration_us,
                tid
            ));
        }
        out.push_str("]}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_exports_chrome_trace_json() {
        let mut prof = TimelineProfiler::new();
        prof.record_span("GBuffer", SpanTrack::GpuGraphics, 100, 1250);
        prof.record_span("Upload", SpanTrack::UploadCopy, 50, 200);
        let json = prof.to_chrome_trace_json();
        assert!(json.contains("\"name\":\"GBuffer\""));
        assert!(json.contains("\"dur\":1250"));
    }
}

/// Bounded zero-wait tracker correlating fence `signal_us` timestamps with
/// `reached_us` observations and feeding [`crate::cardmeter::FrameWaitBreakdown`]
/// and [`TimelineProfiler`].
#[derive(Debug)]
pub struct FenceLatencyTracker {
    pending: std::collections::VecDeque<(u64, u64)>, // (fence_value, signal_us)
    max_pending: usize,
}

impl Default for FenceLatencyTracker {
    fn default() -> Self {
        Self::new(256)
    }
}

impl FenceLatencyTracker {
    pub fn new(max_pending: usize) -> Self {
        Self {
            pending: std::collections::VecDeque::with_capacity(max_pending.min(1024)),
            max_pending: max_pending.max(1),
        }
    }

    /// Records the CPU timestamp (us) when `fence_value` was submitted/signaled.
    pub fn record_signal(&mut self, fence_value: u64, signal_us: u64) {
        if self.pending.len() >= self.max_pending {
            self.pending.pop_front();
        }
        self.pending.push_back((fence_value, signal_us));
    }

    /// Completes all tracked fences `<= completed_fence` at `reached_us`, updating
    /// `breakdown` (if provided) and optionally recording spans into `profiler`.
    /// Returns the number of fences resolved.
    pub fn record_reached(
        &mut self,
        completed_fence: u64,
        reached_us: u64,
        breakdown: Option<&crate::cardmeter::FrameWaitBreakdown>,
        mut profiler: Option<&mut TimelineProfiler>,
    ) -> usize {
        let mut resolved = 0usize;
        while let Some(&(fence_val, signal_us)) = self.pending.front() {
            if fence_val > completed_fence {
                break;
            }
            self.pending.pop_front();
            resolved += 1;
            if let Some(fw) = breakdown {
                fw.record_fence_signal_to_reached(signal_us, reached_us);
            }
            if let Some(ref mut prof) = profiler {
                prof.record_span(
                    format!("fence#{fence_val}"),
                    SpanTrack::GpuGraphics,
                    signal_us,
                    reached_us.saturating_sub(signal_us),
                );
            }
        }
        resolved
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

#[cfg(test)]
mod fence_latency_tests {
    use super::*;

    #[test]
    fn correlates_fence_signals_to_reached_and_feeds_breakdown_and_profiler() {
        let fw = crate::cardmeter::FrameWaitBreakdown::new(true);
        let mut prof = TimelineProfiler::new();
        let mut tracker = FenceLatencyTracker::new(16);

        tracker.record_signal(1, 1_000);
        tracker.record_signal(2, 1_400);
        tracker.record_signal(3, 2_000);

        let n = tracker.record_reached(2, 1_900, Some(&fw), Some(&mut prof));
        assert_eq!(n, 2);
        assert_eq!(tracker.pending_count(), 1);

        let snap = fw.snapshot();
        assert_eq!(snap.fence_samples, 2);
        assert_eq!(snap.fence_max_us, 900);
        assert_eq!(prof.spans().len(), 2);
        assert_eq!(prof.spans()[0].name, "fence#1");
        assert_eq!(prof.spans()[0].duration_us, 900);
        assert_eq!(prof.spans()[1].duration_us, 500);
    }
}
