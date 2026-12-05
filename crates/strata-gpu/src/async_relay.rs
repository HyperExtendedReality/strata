//! Async Compute Relay (`STRATA_ASYNC_COMPUTE_RELAY`).
//!
//! Relays independent compute dispatches from the primary graphics command
//! stream onto the async compute queue with timeline-semaphore handoff so
//! compute work overlaps with graphics rasterization.

use std::collections::VecDeque;

use ash::vk;

use crate::queues::{QueueKind, TimelinePoint, TimelineScheduler};

/// Whether the async compute relay is enabled (`STRATA_ASYNC_COMPUTE_RELAY`, default on).
pub fn async_compute_relay_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_ASYNC_COMPUTE_RELAY")
        .is_none_or(|v| v.trim() != "0")
}

pub fn async_compute_relay_enabled() -> bool {
    async_compute_relay_enabled_from(|k| crate::envx::var(k).ok())
}

/// A compute dispatch queued for execution on the async compute relay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayedComputeDispatch {
    pub dispatch_id: u64,
    pub shader_hash: u64,
    pub groups: [u32; 3],
    pub push_bytes: Vec<u8>,
    /// Graphics timeline value that must complete before this dispatch starts.
    pub wait_graphics_value: u64,
}

/// Result of flushing pending relayed compute dispatches through [`TimelineScheduler`].
#[derive(Debug, Clone)]
pub struct RelayFlushPlan {
    pub dispatches: Vec<RelayedComputeDispatch>,
    pub compute_signal: TimelinePoint,
    pub graphics_waits_on_compute: bool,
}

/// Batches and relays compute dispatches onto `QueueKind::AsyncCompute` with
/// timeline-semaphore synchronization against `QueueKind::Graphics`.
#[derive(Debug)]
pub struct AsyncComputeRelay {
    pub enabled: bool,
    pub max_batch: usize,
    pending: VecDeque<RelayedComputeDispatch>,
    pub total_relayed: u64,
    pub total_flushes: u64,
}

impl Default for AsyncComputeRelay {
    fn default() -> Self {
        Self::new(async_compute_relay_enabled(), 64)
    }
}

impl AsyncComputeRelay {
    pub fn new(enabled: bool, max_batch: usize) -> Self {
        Self {
            enabled,
            max_batch: max_batch.max(1),
            pending: VecDeque::new(),
            total_relayed: 0,
            total_flushes: 0,
        }
    }

    /// Enqueues a compute dispatch for async relay. Returns `false` if the relay
    /// is disabled (caller should execute inline on the graphics queue).
    pub fn enqueue(&mut self, dispatch: RelayedComputeDispatch) -> bool {
        if !self.enabled {
            return false;
        }
        self.pending.push_back(dispatch);
        true
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Flushes up to `max_batch` queued dispatches onto `QueueKind::AsyncCompute`,
    /// wiring timeline waits from `QueueKind::Graphics` and optionally registering
    /// a return wait on `QueueKind::Graphics`.
    pub fn flush(
        &mut self,
        scheduler: &mut TimelineScheduler,
        graphics_consumes_result: bool,
    ) -> Option<RelayFlushPlan> {
        if !self.enabled || self.pending.is_empty() {
            return None;
        }
        let take = self.pending.len().min(self.max_batch);
        let mut dispatches = Vec::with_capacity(take);
        let mut max_gfx_wait = 0u64;
        for _ in 0..take {
            if let Some(d) = self.pending.pop_front() {
                max_gfx_wait = max_gfx_wait.max(d.wait_graphics_value);
                dispatches.push(d);
            }
        }
        if max_gfx_wait > 0 {
            scheduler.add_wait(
                QueueKind::AsyncCompute,
                TimelinePoint {
                    queue: QueueKind::Graphics,
                    value: max_gfx_wait,
                    stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                },
            );
        }
        let submit_plan = scheduler.plan_submit(
            QueueKind::AsyncCompute,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
        );
        if graphics_consumes_result {
            scheduler.add_wait(
                QueueKind::Graphics,
                TimelinePoint {
                    queue: QueueKind::AsyncCompute,
                    value: submit_plan.signal.value,
                    stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                },
            );
        }
        self.total_relayed += dispatches.len() as u64;
        self.total_flushes += 1;
        Some(RelayFlushPlan {
            dispatches,
            compute_signal: submit_plan.signal,
            graphics_waits_on_compute: graphics_consumes_result,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_compute_relay_batches_and_wires_timeline_handoff() {
        let mut scheduler = TimelineScheduler::new();
        let gfx_sig = scheduler
            .plan_submit(QueueKind::Graphics, vk::PipelineStageFlags2::ALL_GRAPHICS)
            .signal;

        let mut relay = AsyncComputeRelay::new(true, 4);
        assert!(relay.enqueue(RelayedComputeDispatch {
            dispatch_id: 1,
            shader_hash: 0xAA,
            groups: [16, 16, 1],
            push_bytes: vec![1, 2, 3, 4],
            wait_graphics_value: gfx_sig.value,
        }));
        assert_eq!(relay.pending_len(), 1);

        let plan = relay.flush(&mut scheduler, true).expect("flush plan");
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.compute_signal.queue, QueueKind::AsyncCompute);
        assert!(plan.graphics_waits_on_compute);
        assert_eq!(relay.total_relayed, 1);
        assert_eq!(relay.total_flushes, 1);
    }

    #[test]
    fn async_compute_relay_disabled_returns_false() {
        let mut relay = AsyncComputeRelay::new(false, 4);
        assert!(!relay.enqueue(RelayedComputeDispatch {
            dispatch_id: 1,
            shader_hash: 0xBB,
            groups: [1, 1, 1],
            push_bytes: Vec::new(),
            wait_graphics_value: 0,
        }));
    }
}
