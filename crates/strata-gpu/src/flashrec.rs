//! F11 every-frame diagnostic ring recorder (`flashrec.rs`).
//!
//! Keeps a bounded ring of recent frame metadata/thumbnails in memory and
//! freezes/exports the ring when triggered by F11 or `FlashDetector`.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Default frame recorder capture timeout in seconds (`STRATA_RECORD_LIMIT_S`).
pub const DEFAULT_RECORD_LIMIT_SECS: u64 = 20;

/// Returns the configured frame capture timeout (`STRATA_RECORD_LIMIT_S`, default 20 s).
pub fn record_limit_from<F>(get: F) -> Duration
where
    F: Fn(&str) -> Option<String>,
{
    let secs = get("STRATA_RECORD_LIMIT_S")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_RECORD_LIMIT_SECS);
    Duration::from_secs(secs)
}

pub fn record_limit() -> Duration {
    record_limit_from(|k| crate::envx::var(k).ok())
}

/// Exact reason why a descriptor slot showed the gray stand-in texture (`7.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandInReason {
    NotResident,
    CopyQueuePending,
    FormatUnsupported,
    EvictedUnderPressure,
    MissingDescriptorWrite,
}

/// Per-slot stand-in diagnostic recorded during an F11 capture (`7.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandInSlotDiagnostic {
    pub slot_index: u32,
    pub texture_va: u64,
    pub reason: StandInReason,
}

/// Ordered indirect execution record captured for F11 frame diagnostics (`7.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndirectExecutionRecord {
    pub sequence: u32,
    pub arg_buffer_va: u64,
    pub count: u32,
    pub is_dispatch: bool,
}

/// Extended F11 frame diagnostics: depth-pyramid mip levels, culling dispatches,
/// occlusion image checksums, ordered indirect executions, torn fetches, and
/// exact stand-in slot reasons (`7.3`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FrameDiagnosticPayload {
    pub depth_pyramid_mips: Vec<(u32, u32, u32)>,
    pub culling_dispatches: Vec<(u32, u32, u32)>,
    pub occlusion_image_hash: Option<u64>,
    pub indirect_executions: Vec<IndirectExecutionRecord>,
    pub torn_fetch_count: u32,
    pub stand_in_slots: Vec<StandInSlotDiagnostic>,
}

/// Compact per-frame record stored in the F11 ring recorder.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedFrameEntry {
    pub frame_index: u64,
    pub draw_count: u32,
    pub dispatch_count: u32,
    pub mean_luma: f32,
    pub present_ms: f32,
    pub diagnostics: Option<FrameDiagnosticPayload>,
}

/// Bounded ring recorder triggered by F11 or flash detection.
#[derive(Debug)]
pub struct FlashRingRecorder {
    pub max_frames: usize,
    pub recording: bool,
    ring: VecDeque<RecordedFrameEntry>,
    pub snapshots_dumped: u64,
    /// Capture timeout (`STRATA_RECORD_LIMIT_S`, default 20 s) to abort stalled captures.
    pub capture_timeout: Duration,
    capture_started: Option<Instant>,
    pub timed_out_captures: u64,
}

impl Default for FlashRingRecorder {
    fn default() -> Self {
        Self::new(120)
    }
}

impl FlashRingRecorder {
    pub fn new(max_frames: usize) -> Self {
        Self {
            max_frames: max_frames.max(1),
            recording: true,
            ring: VecDeque::with_capacity(max_frames.max(1)),
            snapshots_dumped: 0,
            capture_timeout: record_limit(),
            capture_started: None,
            timed_out_captures: 0,
        }
    }

    /// Marks the start of an active frame capture with timeout tracking.
    pub fn begin_capture(&mut self) {
        self.recording = true;
        self.capture_started = Some(Instant::now());
    }

    /// Aborts a stalled frame capture if it has exceeded `capture_timeout` so gameplay resumes.
    /// Returns `true` if the capture was aborted due to timeout.
    pub fn check_capture_timeout(&mut self) -> bool {
        if let Some(started) = self.capture_started
            && started.elapsed() >= self.capture_timeout
        {
            self.recording = false;
            self.capture_started = None;
            self.timed_out_captures += 1;
            return true;
        }
        false
    }

    pub fn push(&mut self, entry: RecordedFrameEntry) {
        if !self.recording {
            return;
        }
        if self.ring.len() >= self.max_frames {
            self.ring.pop_front();
        }
        self.ring.push_back(entry);
    }

    /// Trigger an F11 snapshot dump, returning the ordered ring contents.
    pub fn trigger_dump(&mut self) -> Vec<RecordedFrameEntry> {
        self.snapshots_dumped += 1;
        self.ring.iter().cloned().collect()
    }

    pub fn len(&self) -> usize {
        self.ring.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_recorder_bounds_capacity_and_dumps_in_order() {
        let mut rec = FlashRingRecorder::new(3);
        for i in 1..=5 {
            rec.push(RecordedFrameEntry {
                frame_index: i,
                draw_count: i as u32 * 10,
                dispatch_count: 2,
                mean_luma: 0.3,
                present_ms: 16.6,
                diagnostics: Some(FrameDiagnosticPayload {
                    depth_pyramid_mips: vec![(1, 960, 540), (2, 480, 270)],
                    culling_dispatches: vec![(64, 1, 1)],
                    occlusion_image_hash: Some(0xDEAD_BEEF),
                    indirect_executions: vec![IndirectExecutionRecord {
                        sequence: 0,
                        arg_buffer_va: 0x4000,
                        count: 12,
                        is_dispatch: false,
                    }],
                    torn_fetch_count: 0,
                    stand_in_slots: vec![StandInSlotDiagnostic {
                        slot_index: 5,
                        texture_va: 0x8000,
                        reason: StandInReason::CopyQueuePending,
                    }],
                }),
            });
        }
        assert_eq!(rec.len(), 3);
        let dump = rec.trigger_dump();
        assert_eq!(
            dump.iter().map(|e| e.frame_index).collect::<Vec<_>>(),
            vec![3, 4, 5]
        );
        assert_eq!(
            dump[0].diagnostics.as_ref().unwrap().stand_in_slots[0].reason,
            StandInReason::CopyQueuePending
        );
        assert_eq!(rec.snapshots_dumped, 1);
    }
}
