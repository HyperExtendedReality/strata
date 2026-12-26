//! What a queue stands at: the memory values a command list waits for.
//!
//! The title runs its compute queue beside the graphics queue and orders the
//! two inside their lists: one writes a value at the bottom of its pipe, the
//! other waits for it. All queues are replayed onto one here, in the order
//! they are submitted, so a list whose value no work has written yet must
//! not run: it is cut at the wait ([`cut`]) and the rest of its queue stands
//! there until the value is written (`d3d12_abi`'s `advance`).
//!
//! Until run G302 every such wait was let through (its comparison was read
//! one off), and the pass that copies the scene's depth for the lighting ran
//! after the depth prepass instead of after the G-buffer: beds, props and
//! skin were lit at the depth of what is behind them, a frame late.

use std::cell::RefCell;
use std::collections::HashMap;

use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::{ThinCommand, ThinCommandList};

/// A wait for the value at `va`. `cmp` counts from 0 (never, less, equal,
/// less or equal, greater, not equal, greater or equal, always).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWait {
    pub va: u64,
    pub cmp: u32,
    pub reference: u64,
    pub mask: u64,
    pub wide: bool,
}

impl ValueWait {
    pub fn of(cmd: &ThinCommand) -> Option<Self> {
        match *cmd {
            ThinCommand::WaitValue {
                va,
                cmp,
                reference,
                mask,
                wide,
            } => Some(Self {
                va,
                cmp,
                reference,
                mask,
                wide,
            }),
            _ => None,
        }
    }

    /// Whether it holds nothing back whatever the value (as the console's
    /// comparisons "never" and "always" are taken).
    pub fn idle(&self) -> bool {
        self.va == 0 || !(1..=6).contains(&self.cmp)
    }

    pub fn holds_for(&self, value: u64) -> bool {
        let (a, b) = if self.wide {
            (value & self.mask, self.reference)
        } else {
            let mask = match self.mask & 0xffff_ffff {
                0 => 0xffff_ffff,
                m => m,
            };
            (value & mask, self.reference & 0xffff_ffff)
        };
        match self.cmp {
            1 => a < b,
            2 => a == b,
            3 => a <= b,
            4 => a > b,
            5 => a != b,
            6 => a >= b,
            _ => true,
        }
    }
}

/// The values one command writes, as (address, 64-bit, value).
fn written(cmd: &ThinCommand, mut note: impl FnMut(u64, bool, u64)) {
    let mut wide = |va: u64, v: u64| {
        note(va, true, v);
        note(va, false, v & 0xffff_ffff);
        note(va + 4, false, v >> 32);
    };
    match *cmd {
        ThinCommand::WriteU64 { va, value } => wide(va, value),
        ThinCommand::FillMemory {
            va,
            len: 8,
            pattern,
            dwords,
        } => {
            let second = pattern[usize::from(dwords > 1)];
            wide(va, u64::from(pattern[0]) | u64::from(second) << 32);
        }
        ThinCommand::FillMemory {
            va,
            len: 4,
            pattern,
            ..
        } => note(va, false, u64::from(pattern[0])),
        _ => {}
    }
}

/// The values this thread's replay has written, in order: memory shows them
/// only once the card has run that work, which what this thread records
/// next goes behind anyway.
#[derive(Default)]
struct Labels {
    seq: u64,
    /// By address and width: the newest last.
    values: HashMap<(u64, bool), Vec<Label>>,
}

#[derive(Clone, Copy)]
struct Label {
    seq: u64,
    value: u64,
    /// The submission that writes it (`ComputeRunner::submission_mark`).
    submission: u64,
}

impl Labels {
    /// Values kept of one address, and addresses kept.
    const DEEP: usize = 8;
    const MOST: usize = 4096;

    fn note(&mut self, cmd: &ThinCommand, submission: u64) {
        let (seq, values) = (&mut self.seq, &mut self.values);
        written(cmd, |va, wide, value| {
            *seq += 1;
            if values.len() >= Self::MOST && !values.contains_key(&(va, wide)) {
                values.clear();
            }
            let kept = values.entry((va, wide)).or_default();
            if kept.len() >= Self::DEEP {
                kept.remove(0);
            }
            kept.push(Label {
                seq: *seq,
                value,
                submission,
            });
        });
    }

    /// Whether `wait`, stood at since `arrived`, is met by what was written
    /// or by `memory`. `ran`: whether the card has finished a submission;
    /// from then on memory alone tells the value there now (the title may
    /// have set it back).
    fn met(
        &self,
        wait: &ValueWait,
        arrived: u64,
        memory: Option<u64>,
        ran: impl Fn(u64) -> bool,
    ) -> bool {
        if wait.idle() {
            return true;
        }
        let kept = self
            .values
            .get(&(wait.va, wait.wide))
            .map_or(&[][..], Vec::as_slice);
        if kept
            .iter()
            .any(|l| l.seq > arrived && wait.holds_for(l.value))
        {
            return true;
        }
        match kept.split_last() {
            Some((last, older)) if !ran(last.submission) => {
                // (An older value: the later write has yet to run.)
                last.seq <= arrived && wait.holds_for(last.value)
                    || memory
                        .is_some_and(|m| wait.holds_for(m) && !older.iter().any(|l| l.value == m))
            }
            _ => memory.is_some_and(|m| wait.holds_for(m)),
        }
    }
}

thread_local! {
    static LABELS: RefCell<Labels> = RefCell::default();
}

/// Notes what a command this thread replays writes.
pub fn note(cmd: &ThinCommand, runner: &ComputeRunner) {
    if matches!(
        cmd,
        ThinCommand::WriteU64 { .. } | ThinCommand::FillMemory { len: 4 | 8, .. }
    ) {
        let submission = runner.submission_mark();
        LABELS.with(|l| l.borrow_mut().note(cmd, submission));
    }
}

/// This moment in the thread's writes, for [`met`].
pub fn now() -> u64 {
    LABELS.with(|l| l.borrow().seq)
}

/// Whether `wait`, stood at since `arrived` ([`now`]), lets this thread go
/// on. `memory`: the value there.
pub fn met(
    wait: &ValueWait,
    arrived: u64,
    memory: Option<u64>,
    runner: Option<&ComputeRunner>,
) -> bool {
    let ran = |submission| {
        runner.is_none_or(|r| {
            r.submission_mark() > submission && r.submissions_done_before(submission + 1)
        })
    };
    LABELS.with(|l| l.borrow().met(wait, arrived, memory, ran))
}

/// Whether `cmd` only sets what the commands after it use.
fn sets_state(cmd: &ThinCommand) -> bool {
    matches!(
        cmd,
        ThinCommand::BindPipeline(_)
            | ThinCommand::PushUserSgprs { .. }
            | ThinCommand::SetRenderTargets(_)
            | ThinCommand::BindTargets { .. }
            | ThinCommand::SetViewport(_)
            | ThinCommand::SetViewports(_)
            | ThinCommand::SetScissor(_)
            | ThinCommand::SetScissors(_)
            | ThinCommand::SetStencilRef(_)
            | ThinCommand::SetFrontAndBackStencilRef(..)
            | ThinCommand::SetBlendFactor(_)
            | ThinCommand::SetTopology(_)
            | ThinCommand::SetIndexBuffer { .. }
            | ThinCommand::SetIndexBuffer8 { .. }
            | ThinCommand::SetVertexBuffers { .. }
            | ThinCommand::SetRootLayout { .. }
            | ThinCommand::SetDepthBounds { .. }
            | ThinCommand::SetShadingRate { .. }
            | ThinCommand::SetShadingRateImage { .. }
            | ThinCommand::SetStreamOutputTargets { .. }
            | ThinCommand::SetPredication { .. }
    )
}

/// A list's part and the wait it stands behind (`None`: the first).
pub type Part = (Option<ValueWait>, ThinCommandList);

/// Cuts `list` at the waits that hold it back: not those a write before them
/// in `written_before` or the list itself meets, nor those `met` says are.
/// Each part starts with the state set before it. `None`: nothing to cut.
/// `before` takes the list's writes, for the lists after it.
pub fn cut(
    list: &ThinCommandList,
    before: &mut HashMap<(u64, bool), u64>,
    met: impl Fn(&ValueWait) -> bool,
) -> Option<Vec<Part>> {
    let mut cuts = Vec::new();
    for (at, cmd) in list.commands().iter().enumerate() {
        written(cmd, |va, wide, value| {
            before.insert((va, wide), value);
        });
        let Some(wait) = ValueWait::of(cmd) else {
            continue;
        };
        let own = before.get(&(wait.va, wait.wide));
        if !wait.idle() && !own.is_some_and(|&v| wait.holds_for(v)) && !met(&wait) {
            cuts.push((at, wait));
        }
    }
    if cuts.is_empty() {
        return None;
    }
    let commands = list.commands();
    let mut parts = Vec::with_capacity(cuts.len() + 1);
    let mut from = 0;
    let mut wait = None;
    let ends = cuts
        .iter()
        .map(|&(at, w)| (at, Some(w)))
        .chain([(commands.len(), None)]);
    for (end, next) in ends {
        let mut part = ThinCommandList::new();
        for cmd in commands[..from].iter().filter(|c| sets_state(c)) {
            part.push(cmd.clone());
        }
        for cmd in &commands[from..end] {
            part.push(cmd.clone());
        }
        if parts.is_empty() {
            part.hoisted_clamps = list.hoisted_clamps.clone();
        }
        parts.push((wait, part));
        (from, wait) = (end + 1, next);
    }
    Some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(va: u64, cmp: u32, reference: u64) -> ValueWait {
        ValueWait {
            va,
            cmp,
            reference,
            mask: u64::MAX,
            wide: false,
        }
    }

    fn write(va: u64, value: u32) -> ThinCommand {
        ThinCommand::FillMemory {
            va,
            len: 4,
            pattern: [value; 4],
            dwords: 1,
        }
    }

    fn waits(w: ValueWait) -> ThinCommand {
        ThinCommand::WaitValue {
            va: w.va,
            cmp: w.cmp,
            reference: w.reference,
            mask: w.mask,
            wide: w.wide,
        }
    }

    fn dispatch(x: u32) -> ThinCommand {
        ThinCommand::Dispatch {
            x,
            y: 1,
            z: 1,
            is_thread_count: false,
        }
    }

    #[test]
    fn comparisons_compare_the_value_with_the_reference() {
        let holds = |cmp| [4, 5, 6].map(|v| wait(8, cmp, 5).holds_for(v));
        assert_eq!(holds(1), [true, false, false]);
        assert_eq!(holds(2), [false, true, false]);
        assert_eq!(holds(3), [true, true, false]);
        assert_eq!(holds(4), [false, false, true]);
        assert_eq!(holds(5), [true, false, true]);
        assert_eq!(holds(6), [false, true, true]);
        assert!(wait(8, 7, 5).idle() && wait(8, 0, 5).idle() && wait(0, 2, 5).idle());
    }

    #[test]
    fn a_narrow_wait_takes_its_mask_and_the_low_half_only() {
        let mut w = wait(8, 2, 0x0000_0003);
        w.mask = 0xff;
        assert!(w.holds_for(0xaaaa_aaaa_1234_5603));
        w.mask = 0;
        assert!(!w.holds_for(0x1234_5603));
    }

    #[test]
    fn a_wait_is_met_by_a_write_replayed_before_the_card_ran_it() {
        let mut l = Labels::default();
        let w = wait(0x100, 6, 7);
        assert!(!l.met(&w, 0, Some(6), |_| false));
        assert!(!l.met(&w, 0, None, |_| false));
        l.note(&write(0x100, 7), 1);
        assert!(l.met(&w, 0, Some(6), |_| false));
        assert!(
            l.met(&w, l.seq, Some(6), |_| false),
            "written before the wait"
        );
    }

    #[test]
    fn a_value_passed_while_a_queue_stood_there_counts() {
        let mut l = Labels::default();
        let w = wait(0x100, 2, 1);
        l.note(&write(0x100, 0), 1);
        let arrived = l.seq;
        l.note(&write(0x100, 1), 1);
        l.note(&write(0x100, 2), 1);
        assert!(l.met(&w, arrived, Some(0), |_| false));
        // One that came before it does not.
        assert!(!l.met(&w, l.seq, Some(0), |_| false));
    }

    #[test]
    fn memory_showing_a_value_written_over_since_does_not_count() {
        let mut l = Labels::default();
        l.note(&write(0x100, 1), 1);
        l.note(&write(0x100, 0), 1);
        let w = wait(0x100, 2, 1);
        assert!(!l.met(&w, l.seq, Some(1), |_| false));
    }

    #[test]
    fn a_value_the_title_set_back_after_the_card_wrote_it_does_not_count() {
        let mut l = Labels::default();
        l.note(&write(0x100, 1), 1);
        let w = wait(0x100, 2, 1);
        assert!(l.met(&w, l.seq, Some(0), |_| false));
        assert!(!l.met(&w, l.seq, Some(0), |_| true));
    }

    #[test]
    fn a_64_bit_write_meets_waits_of_both_widths() {
        let mut l = Labels::default();
        l.note(
            &ThinCommand::WriteU64 {
                va: 0x100,
                value: 0x5_0000_0009,
            },
            1,
        );
        assert!(l.met(&wait(0x100, 2, 9), 0, None, |_| false));
        assert!(l.met(&wait(0x104, 2, 5), 0, None, |_| false));
        let mut wide = wait(0x100, 2, 0x5_0000_0009);
        wide.wide = true;
        assert!(l.met(&wide, 0, None, |_| false));
    }

    #[test]
    fn a_list_is_cut_at_the_wait_nothing_has_met_and_keeps_its_state() {
        let mut list = ThinCommandList::new();
        let held = wait(0x200, 6, 3);
        list.push(ThinCommand::SetStencilRef(4));
        list.push(dispatch(1));
        list.push(waits(held));
        list.push(dispatch(2));
        let parts = cut(&list, &mut HashMap::new(), |_| false).expect("cut");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].0, None);
        assert_eq!(parts[1].0, Some(held));
        let text = |i: usize| format!("{:?}", parts[i].1.commands());
        assert_eq!(
            text(0),
            format!("{:?}", [ThinCommand::SetStencilRef(4), dispatch(1)])
        );
        assert_eq!(
            text(1),
            format!("{:?}", [ThinCommand::SetStencilRef(4), dispatch(2)])
        );
    }

    #[test]
    fn a_list_waiting_for_its_own_write_or_a_met_value_is_left_whole() {
        let mut list = ThinCommandList::new();
        list.push(write(0x200, 3));
        list.push(waits(wait(0x200, 6, 3)));
        list.push(waits(wait(0x300, 6, 1)));
        let mut before = HashMap::new();
        assert!(cut(&list, &mut before, |w| w.va == 0x300).is_none());
        // And one after it that waits for the first one's write.
        let mut next = ThinCommandList::new();
        next.push(waits(wait(0x200, 2, 3)));
        assert!(cut(&next, &mut before, |_| false).is_none());
    }
}
