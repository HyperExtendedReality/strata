//! Where a lane mask is turned into a number.
//!
//! `s_bcnt1_i32_b64`, `s_ff1_i32_b64` and the like read a saved mask's bits for the whole wave,
//! whichever lanes run just then. A subgroup ballot has only the lanes that are there, so one taken
//! behind an EXEC branch lacks the lanes that took the other way. The title's append does just
//! that: it saves EXEC, leaves one lane on and has it add the count of the saved mask to a counter.
//! It counted 1 for every wave, so the lists of tiles to blur, and others made this way, held a
//! fraction of their entries, overwriting each other. Ballots are therefore taken where the mask is
//! written.

use crate::fast_hash::HashMap;
use crate::opt::immediate_dominators;
use crate::ssa::{SsaModule, SsaOp, Terminator, ValueId};

/// Moves each ballot that fewer lanes reach than its mask was made for to
/// the block that made the mask; how many moved.
pub(crate) fn take_where_made(m: &mut SsaModule) -> usize {
    let ballots: Vec<(usize, ValueId, ValueId)> = m
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| block.insts.iter().map(move |i| (b, i)))
        .filter(|(_, i)| !i.dead)
        .filter_map(|(b, i)| match i.op {
            SsaOp::WaveBallot64(mask) => Some((b, i.id, mask)),
            _ => None,
        })
        .collect();
    if ballots.is_empty() || m.blocks.len() < 2 {
        return 0;
    }
    let mut made: HashMap<ValueId, usize> = HashMap::default();
    for (b, block) in m.blocks.iter().enumerate() {
        for i in &block.insts {
            made.insert(i.id, b);
        }
    }
    let idom = immediate_dominators(m);
    let loops = loop_bodies(m, &idom);
    let mut moved = 0;
    for (at, ballot, mask) in ballots {
        let Some(&home) = made.get(&mask) else {
            continue;
        };
        if home == at
            || !fewer_lanes(m, &idom, home, at, mask)
            // Lanes leave a loop at different turns, each with the mask of
            // its last one: behind the loop there are more of them.
            || loops.iter().any(|l| l[home] && !l[at])
        {
            continue;
        }
        let from = &mut m.blocks[at].insts;
        let i = from.iter().position(|i| i.id == ballot).expect("found");
        let inst = from.remove(i);
        let to = &mut m.blocks[home].insts;
        let after = to.iter().position(|i| i.id == mask).expect("made here") + 1;
        // Merges stay together at the block's top.
        let phis = to
            .iter()
            .rposition(|i| matches!(i.op, SsaOp::Phi { .. }))
            .map_or(0, |p| p + 1);
        to.insert(after.max(phis), inst);
        moved += 1;
    }
    moved
}

/// Whether a branch on anything but `mask` itself lies between `home`, which
/// makes the mask, and `at`, which `home` dominates.
fn fewer_lanes(
    m: &SsaModule,
    idom: &[Option<usize>],
    home: usize,
    at: usize,
    mask: ValueId,
) -> bool {
    let mut fewer = false;
    let mut b = at;
    while b != home {
        let Some(above) = idom[b] else {
            return false;
        };
        fewer |= match m.blocks[above].term {
            Terminator::BranchCond {
                cond,
                true_block,
                merge_block,
                ..
            } => b != merge_block && !(b == true_block && cond == mask),
            Terminator::Loop {
                cond: Some(cond),
                body,
                ..
            } => b == body && cond != mask,
            Terminator::Switch { merge_block, .. } => b != merge_block,
            _ => false,
        };
        b = above;
    }
    fewer
}

/// The blocks of each loop: those that reach its back edge without passing
/// its header, and the header.
fn loop_bodies(m: &SsaModule, idom: &[Option<usize>]) -> Vec<Vec<bool>> {
    let n = m.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for (b, block) in m.blocks.iter().enumerate() {
        for s in block.term.successors().into_iter().filter(|&s| s < n) {
            preds[s].push(b);
        }
    }
    let above = |head: usize, mut b: usize| loop {
        if b == head {
            return true;
        }
        match idom[b] {
            Some(up) => b = up,
            None => return false,
        }
    };
    let mut out = Vec::new();
    for head in 0..n {
        for &latch in preds[head].iter().filter(|&&p| above(head, p)) {
            let mut body = vec![false; n];
            body[head] = true;
            let mut todo = vec![latch];
            while let Some(b) = todo.pop() {
                if !std::mem::replace(&mut body[b], true) {
                    todo.extend(&preds[b]);
                }
            }
            out.push(body);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::{SsaInst, Ty};

    /// Blocks of (value, its operation) with their ends.
    fn module(blocks: Vec<(Vec<(u32, SsaOp)>, Terminator)>) -> SsaModule {
        use crate::rdna2::encode::s_endpgm;
        let decoded = crate::rdna2::decode_program(&[s_endpgm()]).unwrap();
        let wave = crate::wave::analyze_wave_liveness(&decoded);
        let mut m =
            crate::ssa::build_ssa_with(&decoded, &wave, [64, 1, 1], &Default::default()).unwrap();
        let block = m.blocks[0].clone();
        m.blocks = blocks
            .into_iter()
            .map(|(insts, term)| {
                let mut b = block.clone();
                b.insts = insts
                    .into_iter()
                    .map(|(id, op)| SsaInst {
                        id: ValueId(id),
                        ty: match op {
                            SsaOp::WaveBallot64(_) => Ty::U64,
                            _ => Ty::Bool,
                        },
                        op,
                        dead: false,
                    })
                    .collect();
                b.term = term;
                b
            })
            .collect();
        m.next_id = 100;
        m
    }

    fn place(m: &SsaModule, id: u32) -> usize {
        m.blocks
            .iter()
            .position(|b| b.insts.iter().any(|i| i.id == ValueId(id)))
            .unwrap()
    }

    const V: fn(u32) -> ValueId = ValueId;

    /// `if (on 1) { if (on 2) { ballot } }`, the inner ballot of either mask.
    fn nested(ballot_of: u32) -> SsaModule {
        let branch = |cond, to, merge| Terminator::BranchCond {
            cond: V(cond),
            true_block: to,
            false_block: merge,
            merge_block: merge,
        };
        module(vec![
            (vec![(1, SsaOp::LogicalNot(V(90)))], branch(1, 1, 4)),
            (vec![(2, SsaOp::LogicalNot(V(91)))], branch(2, 2, 3)),
            (
                vec![(3, SsaOp::WaveBallot64(V(ballot_of)))],
                Terminator::Branch(3),
            ),
            (vec![(4, SsaOp::WaveBallot64(V(1)))], Terminator::Branch(4)),
            (vec![], Terminator::Return),
        ])
    }

    #[test]
    fn a_saved_mask_is_counted_where_all_its_lanes_are() {
        let mut m = nested(1);
        assert_eq!(take_where_made(&mut m), 1);
        assert_eq!(place(&m, 3), 0);
        // Only the mask's own lanes come here, all of them.
        assert_eq!(place(&m, 4), 1 + 2);
    }

    #[test]
    fn the_running_lanes_are_counted_where_they_run() {
        let mut m = nested(2);
        assert_eq!(take_where_made(&mut m), 0);
        assert_eq!(place(&m, 3), 2);
    }

    #[test]
    fn a_mask_of_a_loops_last_turn_is_counted_behind_it() {
        let mut m = module(vec![
            (vec![], Terminator::Branch(1)),
            (
                vec![(1, SsaOp::LogicalNot(V(90)))],
                Terminator::Loop {
                    cond: None,
                    body: 2,
                    merge: 3,
                    continue_block: 2,
                },
            ),
            (
                vec![],
                Terminator::BackEdge {
                    cond: Some(V(1)),
                    header: 1,
                    exit: 3,
                },
            ),
            (
                vec![(5, SsaOp::LogicalNot(V(91)))],
                Terminator::BranchCond {
                    cond: V(5),
                    true_block: 4,
                    false_block: 5,
                    merge_block: 5,
                },
            ),
            (vec![(3, SsaOp::WaveBallot64(V(1)))], Terminator::Branch(5)),
            (vec![], Terminator::Return),
        ]);
        assert_eq!(take_where_made(&mut m), 0);
        assert_eq!(place(&m, 3), 4);
    }
}
