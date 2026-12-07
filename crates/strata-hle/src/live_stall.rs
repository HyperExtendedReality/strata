//! Per-thread live stall stage attribution.
//!
//! Tracks what blocking or long-running stage each thread is currently in
//! (pipeline build, shader compile, GPU fence wait, etc.) in a fixed 64-slot
//! table so a watchdog can report the exact cause of any stall.

use std::fmt::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Execution stage attributed to a thread.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stage {
    PipelineWait,
    PipelineBuild,
    ShaderCompile,
    DriverSlot,
    DriverBuild,
    FenceWait,
    GpuMemoryWait,
    QueueFenceWait,
    Queued,
}

impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Self::PipelineWait => "pending pipeline wait",
            Self::PipelineBuild => "pipeline build",
            Self::ShaderCompile => "shader translation / compiler",
            Self::DriverSlot => "driver slot / RAM wait",
            Self::DriverBuild => "driver build (slot held)",
            Self::FenceWait => "CPU waiting on GPU fence",
            Self::GpuMemoryWait => "CPU resolving GPU memory wait",
            Self::QueueFenceWait => "GPU queue fence wait",
            Self::Queued => "urgent pipeline queued",
        }
    }

    /// True if the thread is actively blocked waiting on another subsystem.
    pub fn blocking(self) -> bool {
        matches!(
            self,
            Self::PipelineWait | Self::FenceWait | Self::GpuMemoryWait | Self::QueueFenceWait
        )
    }
}

/// Active stall attribution sample for one thread.
#[derive(Clone, Copy, Debug)]
pub struct StallSample {
    pub stage: Stage,
    pub since: Instant,
    pub tid: u32,
    pub pipeline: u64,
    pub shader: u64,
    pub target: Option<u64>,
    pub queue: Option<usize>,
}

impl StallSample {
    pub fn text(self, now: Instant) -> String {
        let mut s = format!(
            "{} {:.1}s",
            self.stage.label(),
            now.saturating_duration_since(self.since).as_secs_f32()
        );
        if self.tid != 0 {
            let _ = write!(s, " | TID {}", self.tid);
        }
        if self.pipeline != 0 {
            let _ = write!(s, " | PSO {:016x}", self.pipeline);
        }
        if self.shader != 0 {
            let _ = write!(s, " | shader key {:016x}", self.shader);
        }
        if let Some(queue) = self.queue {
            let _ = write!(s, " | q{queue}");
        }
        if let Some(target) = self.target {
            let _ = write!(s, " | target {target:#x}");
        }
        s
    }
}

struct Slot {
    active: AtomicBool,
    data: Mutex<Option<StallSample>>,
}

const MAX_SLOTS: usize = 64;
static SLOTS: [Slot; MAX_SLOTS] = [const {
    Slot {
        active: AtomicBool::new(false),
        data: Mutex::new(None),
    }
}; MAX_SLOTS];

/// RAII guard that clears the thread's stall slot on drop.
pub struct StallGuard {
    slot_idx: Option<usize>,
}

impl Drop for StallGuard {
    fn drop(&mut self) {
        if let Some(idx) = self.slot_idx {
            if let Ok(mut g) = SLOTS[idx].data.lock() {
                *g = None;
            }
            SLOTS[idx].active.store(false, Ordering::Release);
        }
    }
}

/// Enter a tracked stall stage; returns an RAII guard that exits on drop.
pub fn enter_stage(sample: StallSample) -> StallGuard {
    for (idx, slot) in SLOTS.iter().enumerate() {
        if slot
            .active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            if let Ok(mut g) = slot.data.lock() {
                *g = Some(sample);
            }
            return StallGuard {
                slot_idx: Some(idx),
            };
        }
    }
    StallGuard { slot_idx: None }
}

/// Snapshot all currently active stall samples.
pub fn active_stalls() -> Vec<StallSample> {
    let mut out = Vec::new();
    for slot in &SLOTS {
        if slot.active.load(Ordering::Acquire)
            && let Ok(g) = slot.data.lock()
            && let Some(sample) = *g
        {
            out.push(sample);
        }
    }
    out
}

/// Return the longest-running blocking stall sample, if any.
pub fn longest_blocking_stall(now: Instant) -> Option<StallSample> {
    active_stalls()
        .into_iter()
        .filter(|s| s.stage.blocking())
        .max_by_key(|s| now.saturating_duration_since(s.since))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_registers_and_clears_stall_sample() {
        let now = Instant::now();
        let guard = enter_stage(StallSample {
            stage: Stage::FenceWait,
            since: now,
            tid: 99,
            pipeline: 0xDEAD_BEEF,
            shader: 0,
            target: Some(0x42),
            queue: Some(0),
        });
        let stalls = active_stalls();
        assert!(
            stalls
                .iter()
                .any(|s| s.tid == 99 && s.stage == Stage::FenceWait)
        );
        let txt = stalls
            .iter()
            .find(|s| s.tid == 99)
            .unwrap()
            .text(Instant::now());
        assert!(txt.contains("CPU waiting on GPU fence"));
        assert!(txt.contains("TID 99"));
        assert!(txt.contains("q0"));
        drop(guard);
        assert!(!active_stalls().iter().any(|s| s.tid == 99));
    }
}
