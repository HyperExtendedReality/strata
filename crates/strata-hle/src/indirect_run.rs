//! Indirect dispatches the title leaves unordered, run together.
//!
//! Every indirect dispatch was clamped, waited for and run by itself, and
//! waited for again. The title's particle update issues some four hundred small
//! ones a frame, each a chain of reads from title memory: one behind the other
//! they took a third of the GPU's time (run G285). The references wait only
//! where the title does. Between two of the title's waits nothing may change
//! the arguments either: the clamps of all of them go first, then one wait,
//! then the dispatches.
//!
//! Indirect draws likewise (`STRATA_DRAW_CLAMP_RUNS=0`: each clamped alone,
//! as before). Alone, a draw's clamp ends the render pass and waits for all
//! work before and after it, some 300 times a frame (run G296). Between the
//! draws of a run only draw state is set, so their arguments stay as they are:
//! the title has to order a write of them behind a barrier, which ends the run.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use strata_gpu::thin_list::{IndirectArg, ThinCommand};

/// Most dispatches run without a wait between them.
pub(crate) const MOST: usize = 64;

/// One indirect execution of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Call {
    pub args_va: u64,
    pub count_va: u64,
    pub max_count: u32,
    pub stride: u32,
    /// The clamp's mode: [`DISPATCH`], 1 a draw, 2 an indexed draw.
    pub mode: u32,
}

/// [`Call::mode`] of a dispatch.
pub(crate) const DISPATCH: u32 = 0;

/// `STRATA_DRAW_CLAMP_RUNS=0`: no runs of draws.
pub(crate) fn draw_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !strata_gpu::envx::var("STRATA_DRAW_CLAMP_RUNS").is_ok_and(|v| v.trim() == "0")
    })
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

/// The clamped executions still to come of the run being replayed.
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
    let ThinCommand::ExecuteIndirect {
        layout,
        max_count,
        args_va,
        count_va,
    } = cmd
    else {
        return None;
    };
    let mode = match layout.args.as_slice() {
        [IndirectArg::Dispatch] => DISPATCH,
        // A draw's count buffer is read by the draw itself, not the clamp.
        [IndirectArg::Draw] if *count_va == 0 => 1,
        [IndirectArg::DrawIndexed] if *count_va == 0 => 2,
        _ => return None,
    };
    (1..=65536).contains(max_count).then(|| Call {
        args_va: *args_va,
        count_va: *count_va,
        max_count: *max_count,
        stride: layout.stride,
        mode,
    })
}

/// State a draw takes with it, which writes no memory.
fn draw_state(cmd: &ThinCommand) -> bool {
    matches!(
        cmd,
        ThinCommand::SetViewport(..)
            | ThinCommand::SetViewports(..)
            | ThinCommand::SetScissor(..)
            | ThinCommand::SetScissors(..)
            | ThinCommand::SetStencilRef(..)
            | ThinCommand::SetFrontAndBackStencilRef(..)
            | ThinCommand::SetBlendFactor(..)
            | ThinCommand::SetTopology(..)
            | ThinCommand::SetIndexBuffer { .. }
            | ThinCommand::SetIndexBuffer8 { .. }
            | ThinCommand::SetVertexBuffers { .. }
    )
}

/// The indirect dispatches, or the indirect draws, `commands` begins with,
/// with nothing but their state set between them.
pub(crate) fn run_of(commands: &[ThinCommand]) -> (Vec<Call>, End) {
    let mut calls: Vec<Call> = Vec::new();
    for cmd in commands {
        let draws = calls.first().is_some_and(|c| c.mode != DISPATCH);
        if let Some(c) = call(cmd) {
            if !calls.is_empty() && (c.mode != DISPATCH) != draws {
                return (calls, End::Work);
            }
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
            _ if draws && draw_state(cmd) => {}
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

    /// The execution at `args_va` is not run. Where it is the next of the run,
    /// the one after it is; and still the first, if none has run, for the
    /// first waits for the clamps.
    pub fn leave_out(&mut self, args_va: u64) {
        if self
            .ahead
            .front()
            .is_some_and(|c| c.call.args_va == args_va)
        {
            self.ahead.pop_front();
        }
    }
}

/// What the runs of one kind came to.
struct Tally {
    all: AtomicU64,
    together: AtomicU64,
    ends: [AtomicU64; 3],
}

impl Tally {
    const fn new() -> Self {
        Self {
            all: AtomicU64::new(0),
            together: AtomicU64::new(0),
            ends: [const { AtomicU64::new(0) }; 3],
        }
    }
}

/// Counts a run of dispatches or draws and what ended it; the line for the log
/// now and then.
pub(crate) fn note(draws: bool, calls: usize, end: End) -> Option<String> {
    static DISPATCHES: Tally = Tally::new();
    static DRAWS: Tally = Tally::new();
    let (tally, what) = if draws {
        (&DRAWS, "draws clamped")
    } else {
        (&DISPATCHES, "dispatches run")
    };
    let before = tally.all.fetch_add(calls as u64, Relaxed);
    let all = before + calls as u64;
    if calls > 1 {
        tally.together.fetch_add(calls as u64, Relaxed);
    }
    tally.ends[end as usize].fetch_add(1, Relaxed);
    (before == 0 || before.ilog2() != all.ilog2()).then(|| {
        let [wait, work, over] = tally.ends.each_ref().map(|n| n.load(Relaxed));
        format!(
            "indirect {what} together: {} of {all}; runs ended by a wait of the title's {wait}, by other work {work}, by the list's end or full {over}",
            tally.together.load(Relaxed)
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
    fn a_run_of_draws_goes_on_over_draw_state_and_nothing_else() {
        let draw = |args_va, indexed: bool, count_va| ThinCommand::ExecuteIndirect {
            layout: std::sync::Arc::new(IndirectLayout {
                stride: 20,
                args: vec![if indexed {
                    IndirectArg::DrawIndexed
                } else {
                    IndirectArg::Draw
                }],
            }),
            max_count: 1,
            args_va,
            count_va,
        };
        let buffers = ThinCommand::SetIndexBuffer {
            va: 0x1000,
            size: 64,
            index32: false,
        };
        let wait = ThinCommand::ResourceBarrier {
            resource_va: 0,
            state_before: 8,
            state_after: 0x200,
        };
        let copy = ThinCommand::CopyMemory {
            dst: 0x200,
            src: 0x300,
            len: 16,
        };
        let modes = |c: &[ThinCommand]| {
            let (calls, end) = run_of(c);
            (calls.iter().map(|c| c.mode).collect::<Vec<_>>(), end)
        };
        let (a, b) = (draw(0x100, false, 0), draw(0x200, true, 0));
        assert_eq!(
            modes(&[
                a.clone(),
                buffers.clone(),
                state(),
                b.clone(),
                wait,
                a.clone()
            ]),
            (vec![1, 2], End::Wait)
        );
        assert_eq!(modes(&[a.clone(), copy, b.clone()]), (vec![1], End::Work));
        // A dispatch is not of the run, nor a draw of a dispatches' run.
        assert_eq!(modes(&[a.clone(), dispatch(1)]), (vec![1], End::Work));
        assert_eq!(modes(&[dispatch(1), a.clone()]), (vec![0], End::Work));
        // Draw state ends a run of dispatches as it did.
        assert_eq!(modes(&[dispatch(1), buffers]), (vec![0], End::Work));
        // A count buffer's draw is clamped at its place.
        assert_eq!(modes(&[draw(0x100, false, 8), b]), (vec![], End::Work));
    }

    #[test]
    fn records_are_used_in_order_and_only_while_their_arena_lasts() {
        let clamped = |args_va, turn| Clamped {
            call: Call {
                args_va,
                count_va: 0,
                max_count: 1,
                stride: 12,
                mode: DISPATCH,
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
        // One left out: the next takes its place, and waits for the clamps.
        run.begin(vec![clamped(1, 7), clamped(2, 7), clamped(3, 7)]);
        run.leave_out(of(1).args_va);
        assert_eq!(run.next(of(2), 7).map(|r| r.1), Some(false));
        run.leave_out(of(9).args_va);
        assert_eq!(run.next(of(3), 7).map(|r| r.1), Some(true));
        run.begin(vec![clamped(1, 7), clamped(2, 7)]);
        assert!(run.next(of(2), 7).is_none(), "not the next one");
        assert!(run.is_empty());
    }
}
