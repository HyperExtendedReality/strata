//! Indirect dispatches the title leaves unordered, run together.
//!
//! Every indirect dispatch was clamped, waited for and run by itself, and
//! waited for again. The title's particle update issues some four hundred small
//! ones a frame, each a chain of reads from title memory: one behind the other
//! they took a third of the GPU's time (run G285). The references wait only
//! where the title does. Between two of the title's waits nothing may change
//! the arguments either: the clamps of all of them go first, then one wait,
//! then the dispatches.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use strata_gpu::thin_list::{IndirectArg, ThinCommand};

/// Most dispatches run without a wait between them.
pub(crate) const MOST: usize = 64;

/// One indirect dispatch of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Call {
    pub args_va: u64,
    pub count_va: u64,
    pub max_count: u32,
    pub stride: u32,
}

/// A [`Call`]'s clamped records: their buffer, offset and stride, their
/// console address, and the scratch arena's turn they were made in.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Clamped {
    pub call: Call,
    pub records: (ash::vk::Buffer, u64, u32),
    pub va: u64,
    pub turn: u64,
}

/// The clamped dispatches still to come of the run being replayed.
#[derive(Debug, Clone, Default)]
pub(crate) struct Run {
    ahead: VecDeque<Clamped>,
    first: bool,
}

/// What ends a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// The title waits.
    Wait,
    /// Any other work.
    Work,
    /// The list ends, or the run is full.
    Over,
}

fn call(cmd: &ThinCommand) -> Option<Call> {
    match cmd {
        ThinCommand::ExecuteIndirect {
            layout,
            max_count,
            args_va,
            count_va,
        } if layout.args.as_slice() == [IndirectArg::Dispatch]
            && (1..=65536).contains(max_count) =>
        {
            Some(Call {
                args_va: *args_va,
                count_va: *count_va,
                max_count: *max_count,
                stride: layout.stride,
            })
        }
        _ => None,
    }
}

/// The indirect dispatches `commands` begins with, with nothing but compute
/// state set between them.
pub(crate) fn run_of(commands: &[ThinCommand]) -> (Vec<Call>, End) {
    let mut calls = Vec::new();
    for cmd in commands {
        if let Some(c) = call(cmd) {
            calls.push(c);
            if calls.len() == MOST {
                return (calls, End::Over);
            }
            continue;
        }
        match cmd {
            ThinCommand::BindPipeline(_)
            | ThinCommand::PushUserSgprs { .. }
            | ThinCommand::SetRootLayout { .. } => {}
            ThinCommand::ResourceBarrier { .. } => return (calls, End::Wait),
            _ => return (calls, End::Work),
        }
    }
    (calls, End::Over)
}

impl Run {
    pub fn is_empty(&self) -> bool {
        self.ahead.is_empty()
    }

    pub fn begin(&mut self, clamped: Vec<Clamped>) {
        self.ahead = clamped.into();
        self.first = true;
    }

    /// The records clamped for `call`, if it is the next of the run and the
    /// arena they lie in has not turned over since; and whether it may run
    /// beside the one before it.
    pub fn next(&mut self, call: Call, turn: u64) -> Option<(Clamped, bool)> {
        let clamped = self.ahead.pop_front()?;
        if clamped.call != call || clamped.turn != turn {
            // Clamped again, as all that follow.
            self.ahead.clear();
            return None;
        }
        let beside = !std::mem::take(&mut self.first);
        Some((clamped, beside))
    }
}

/// Counts a run and what ended it; the line for the log now and then.
pub(crate) fn note(calls: usize, end: End) -> Option<String> {
    static ALL: AtomicU64 = AtomicU64::new(0);
    static TOGETHER: AtomicU64 = AtomicU64::new(0);
    static ENDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let before = ALL.fetch_add(calls as u64, Relaxed);
    let all = before + calls as u64;
    if calls > 1 {
        TOGETHER.fetch_add(calls as u64, Relaxed);
    }
    ENDS[end as usize].fetch_add(1, Relaxed);
    (before == 0 || before.ilog2() != all.ilog2()).then(|| {
        let [wait, work, over] = ENDS.each_ref().map(|n| n.load(Relaxed));
        format!(
            "indirect dispatches run together: {} of {all}; runs ended by a wait of the title's {wait}, by other work {work}, by the list's end or full {over}",
            TOGETHER.load(Relaxed)
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use strata_gpu::thin_list::IndirectLayout;

    fn dispatch(args_va: u64) -> ThinCommand {
        ThinCommand::ExecuteIndirect {
            layout: std::sync::Arc::new(IndirectLayout {
                stride: 12,
                args: vec![IndirectArg::Dispatch],
            }),
            max_count: 1,
            args_va,
            count_va: 0,
        }
    }

    fn state() -> ThinCommand {
        ThinCommand::PushUserSgprs {
            offset_dw: 0,
            values: vec![1],
        }
    }

    #[test]
    fn a_run_ends_where_the_title_waits_or_does_other_work() {
        let wait = ThinCommand::ResourceBarrier {
            resource_va: 0,
            state_before: 8,
            state_after: 0,
        };
        let other = ThinCommand::Dispatch {
            x: 1,
            y: 1,
            z: 1,
            is_thread_count: false,
        };
        let vas = |c: &[ThinCommand]| {
            let (calls, end) = run_of(c);
            (calls.iter().map(|c| c.args_va).collect::<Vec<_>>(), end)
        };
        let (a, b, c) = (dispatch(0x100), dispatch(0x200), dispatch(0x300));
        assert_eq!(
            vas(&[a.clone(), state(), b.clone(), wait, c.clone()]),
            (vec![0x100, 0x200], End::Wait)
        );
        assert_eq!(vas(&[a.clone(), other, b]), (vec![0x100], End::Work));
        assert_eq!(vas(&[a, state()]), (vec![0x100], End::Over));
        let many: Vec<_> = (0..100).map(dispatch).collect();
        assert_eq!(run_of(&many).0.len(), MOST);
    }

    #[test]
    fn records_are_used_in_order_and_only_while_their_arena_lasts() {
        let clamped = |args_va, turn| Clamped {
            call: Call {
                args_va,
                count_va: 0,
                max_count: 1,
                stride: 12,
            },
            records: (ash::vk::Buffer::from_raw(1), args_va, 12),
            va: 0,
            turn,
        };
        let of = |n| clamped(n, 7).call;
        let mut run = Run::default();
        run.begin(vec![clamped(1, 7), clamped(2, 7), clamped(3, 7)]);
        assert!(!run.next(of(1), 7).unwrap().1, "the first waits");
        assert!(run.next(of(2), 7).unwrap().1);
        assert!(run.next(of(3), 8).is_none(), "the arena turned over");
        run.begin(vec![clamped(1, 7), clamped(2, 7)]);
        assert!(run.next(of(2), 7).is_none(), "not the next one");
        assert!(run.is_empty());
    }
}
