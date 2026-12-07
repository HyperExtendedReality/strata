//! Two-queue async compute planner & engine split (`STRATA_ASYNC_QUEUE=plan|1`).
//!
//! Splits independent compute dispatches onto the dedicated async compute queue
//! while inserting minimal timeline-semaphore wait/signal edges for cross-queue
//! resource hazards.

use std::collections::HashMap;

/// Execution mode for the two-queue async compute planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncQueueMode {
    Disabled,
    /// Plan-only mode: computes cross-queue edges and telemetry without routing off graphics.
    PlanOnly,
    /// Active mode: routes eligible compute passes onto the dedicated async compute queue.
    Enabled,
}

impl AsyncQueueMode {
    pub fn from_env() -> Self {
        Self::from_env_with(|k| crate::envx::var(k).ok())
    }

    pub fn from_env_with<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        // `STRATA_ONE_QUEUE=1` bisection switch forces all passes onto Graphics.
        if crate::queues::one_queue_mode_from(&get) {
            return Self::Disabled;
        }
        match get("STRATA_ASYNC_QUEUE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "1" | "on" | "true" => Self::Enabled,
            "plan" => Self::PlanOnly,
            _ => Self::Disabled,
        }
    }
}

/// Target hardware queue engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueueEngine {
    Graphics,
    AsyncCompute,
}

/// Pass descriptor fed into the two-queue planner.
#[derive(Debug, Clone)]
pub struct PlannedPass {
    pub pass_id: u32,
    pub is_compute_only: bool,
    pub reads: Vec<u64>,
    pub writes: Vec<u64>,
}

/// Cross-queue timeline semaphore synchronization edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossQueueEdge {
    pub producer_pass: u32,
    pub producer_engine: QueueEngine,
    pub consumer_pass: u32,
    pub consumer_engine: QueueEngine,
    pub timeline_value: u64,
}

/// Output of the two-queue async compute planner.
#[derive(Debug, Default, Clone)]
pub struct TwoQueuePlan {
    pub assignments: Vec<(u32, QueueEngine)>,
    pub edges: Vec<CrossQueueEdge>,
    pub async_compute_passes: usize,
}

/// Explicit cross-queue dependency planner and engine splitter.
#[derive(Debug)]
pub struct TwoQueuePlanner {
    pub mode: AsyncQueueMode,
    next_timeline: u64,
}

impl Default for TwoQueuePlanner {
    fn default() -> Self {
        Self::new(AsyncQueueMode::from_env())
    }
}

impl TwoQueuePlanner {
    pub fn new(mode: AsyncQueueMode) -> Self {
        Self {
            mode,
            next_timeline: 1,
        }
    }

    /// Assign each pass to `Graphics` or `AsyncCompute` and emit cross-queue
    /// timeline semaphore edges wherever a resource crosses engines.
    pub fn plan(&mut self, passes: &[PlannedPass]) -> TwoQueuePlan {
        let mut out = TwoQueuePlan::default();
        let mut last_writer: HashMap<u64, (u32, QueueEngine)> = HashMap::new();

        for pass in passes {
            let engine = if self.mode != AsyncQueueMode::Disabled && pass.is_compute_only {
                QueueEngine::AsyncCompute
            } else {
                QueueEngine::Graphics
            };
            if engine == QueueEngine::AsyncCompute {
                out.async_compute_passes += 1;
            }
            out.assignments.push((pass.pass_id, engine));

            for &res in pass.reads.iter().chain(pass.writes.iter()) {
                if let Some(&(prod_pass, prod_engine)) = last_writer.get(&res) {
                    if prod_engine != engine {
                        let tv = self.next_timeline;
                        self.next_timeline += 1;
                        out.edges.push(CrossQueueEdge {
                            producer_pass: prod_pass,
                            producer_engine: prod_engine,
                            consumer_pass: pass.pass_id,
                            consumer_engine: engine,
                            timeline_value: tv,
                        });
                    }
                }
            }

            for &res in &pass.writes {
                last_writer.insert(res, (pass.pass_id, engine));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planner_routes_compute_passes_and_emits_cross_queue_edges() {
        let mut planner = TwoQueuePlanner::new(AsyncQueueMode::Enabled);
        let passes = vec![
            PlannedPass {
                pass_id: 1,
                is_compute_only: false,
                reads: vec![],
                writes: vec![0x100],
            },
            PlannedPass {
                pass_id: 2,
                is_compute_only: true,
                reads: vec![0x100],
                writes: vec![0x200],
            },
            PlannedPass {
                pass_id: 3,
                is_compute_only: false,
                reads: vec![0x200],
                writes: vec![0x300],
            },
        ];
        let plan = planner.plan(&passes);
        assert_eq!(plan.async_compute_passes, 1);
        assert_eq!(plan.assignments[1], (2, QueueEngine::AsyncCompute));
        assert_eq!(plan.edges.len(), 2);
        assert_eq!(plan.edges[0].producer_pass, 1);
        assert_eq!(plan.edges[0].consumer_pass, 2);
        assert_eq!(plan.edges[1].producer_pass, 2);
        assert_eq!(plan.edges[1].consumer_pass, 3);
    }

    #[test]
    fn one_queue_switch_overrides_async_queue_mode() {
        let mode = AsyncQueueMode::from_env_with(|k| match k {
            "STRATA_ASYNC_QUEUE" => Some("1".into()),
            "STRATA_ONE_QUEUE" => Some("1".into()),
            _ => None,
        });
        assert_eq!(mode, AsyncQueueMode::Disabled);

        let enabled = AsyncQueueMode::from_env_with(|k| match k {
            "STRATA_ASYNC_QUEUE" => Some("1".into()),
            _ => None,
        });
        assert_eq!(enabled, AsyncQueueMode::Enabled);
    }
}
