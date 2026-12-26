//! Memory reads the whole wave does once.
//!
//! The console reads constants and descriptors with scalar instructions: one
//! read, one result for the wave, and scalar arithmetic on it. AMD's Windows
//! driver makes every read through a pointer a read per lane, and then all
//! that follows from it. Reads of a uniform buffer it does make scalar where
//! the index is the same for the wave, so where the host has laid uniform
//! buffers over all of memory ([`enable`]) the reads found here go through
//! those.
//!
//! [`find`] takes only what is certain. A driver told that an index is one
//! for the wave takes any lane's, so a wrong answer reads wrong data: a value
//! counts as the wave's when it is made of constants, the push block and
//! other such values by operations without a lane in them; a merge of
//! branches when, besides, the branch was the whole wave's; and what a loop
//! made, outside it, when all lanes leave that loop together.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::alu::AluOp;
use crate::fast_hash::{HashMap, HashSet};
use crate::opt::for_each_operand;
use crate::ssa::{SsaModule, SsaOp, Terminator, ValueId};

static ON: AtomicBool = AtomicBool::new(false);

/// The host has the windows bound, and [`check_module`] read the right words
/// through them (called before any translation).
pub fn enable() {
    ON.store(true, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// What the translator notes for [`find`].
#[derive(Debug, Clone, Default)]
pub struct Notes {
    /// Loads that stand for scalar memory instructions. Unlike
    /// [`SsaModule::scalar_loads`] these say nothing about the address now.
    pub loads: HashSet<ValueId>,
    /// The program empties the scalar cache: it reads what it wrote itself.
    pub rereads: bool,
}

/// A window on memory starts every `1 << WINDOW_BITS` bytes.
pub const WINDOW_BITS: u32 = 31;
/// Windows: 40 bits of address.
pub const WINDOWS: u32 = 512;
/// Their descriptor set.
pub const WINDOW_SET: u32 = 2;

/// Whether a module reads through the windows (its pipeline needs the layout
/// with [`WINDOW_SET`]).
pub fn uses_windows(spirv: &[u32]) -> bool {
    const OP_FUNCTION: u32 = 54;
    const OP_DECORATE: u32 = 71;
    const DESCRIPTOR_SET: u32 = 34;
    let mut rest = spirv.get(5..).unwrap_or(&[]);
    while let Some(&head) = rest.first() {
        let (op, len) = (head & 0xffff, (head >> 16) as usize);
        if op == OP_FUNCTION || len == 0 || len > rest.len() {
            return false;
        }
        if op == OP_DECORATE && len == 4 && rest[2] == DESCRIPTOR_SET && rest[3] == WINDOW_SET {
            return true;
        }
        rest = &rest[len..];
    }
    false
}

/// The live values of each block, and which block makes each.
struct Shape {
    made_in: HashMap<ValueId, usize>,
    /// Blocks that merge the arms of exactly one two-way branch, by its
    /// condition.
    merges: HashMap<usize, ValueId>,
    loops: Vec<Loop>,
    /// The loops each block is in.
    loops_of: Vec<Vec<usize>>,
}

struct Loop {
    header: usize,
    /// Conditions that let a lane leave while others stay.
    ways_out: Vec<ValueId>,
    /// Lanes may leave in a way not followed here.
    unknown: bool,
}

/// The blocks reached from `from` without entering `stop`.
fn reach(m: &SsaModule, from: &[usize], stop: &[usize]) -> HashSet<usize> {
    let mut seen = HashSet::default();
    let mut todo: Vec<usize> = from.to_vec();
    while let Some(b) = todo.pop() {
        if !stop.contains(&b) && seen.insert(b) {
            todo.extend(m.blocks[b].term.successors());
        }
    }
    seen
}

fn shape(m: &SsaModule) -> Option<Shape> {
    if m.blocks.iter().enumerate().any(|(i, b)| b.id != i) {
        return None;
    }
    let mut made_in = HashMap::default();
    for b in &m.blocks {
        for i in b.insts.iter().filter(|i| !i.dead) {
            made_in.insert(i.id, b.id);
        }
    }
    let mut merges = HashMap::default();
    let mut twice = HashSet::default();
    let mut loops = Vec::new();
    let mut loops_of = vec![Vec::new(); m.blocks.len()];
    for b in &m.blocks {
        match &b.term {
            Terminator::BranchCond {
                cond, merge_block, ..
            } => {
                if merges.insert(*merge_block, *cond).is_some() {
                    twice.insert(*merge_block);
                }
            }
            Terminator::Switch { merge_block, .. } => {
                twice.insert(*merge_block);
            }
            Terminator::Loop {
                cond,
                body,
                merge,
                continue_block,
            } => {
                twice.extend([*merge, *continue_block, b.id]);
                let mut inside = reach(m, &[*body], &[*merge, b.id]);
                inside.insert(b.id);
                let mut l = Loop {
                    header: b.id,
                    ways_out: cond.iter().copied().collect(),
                    unknown: false,
                };
                for &i in &inside {
                    match &m.blocks[i].term {
                        Terminator::BranchCond {
                            cond,
                            true_block,
                            false_block,
                            merge_block,
                        } => {
                            let arms = reach(
                                m,
                                &[*true_block, *false_block],
                                &[*merge_block, *merge, b.id],
                            );
                            let leaves = *true_block == *merge
                                || *false_block == *merge
                                || *merge_block == *merge
                                || arms
                                    .iter()
                                    .any(|&a| m.blocks[a].term.successors().contains(merge));
                            if leaves {
                                l.ways_out.push(*cond);
                            }
                        }
                        Terminator::BackEdge {
                            cond: Some(cond),
                            header,
                            ..
                        } if *header == b.id => l.ways_out.push(*cond),
                        Terminator::Switch { .. } => l.unknown = true,
                        _ => {}
                    }
                    loops_of[i].push(loops.len());
                }
                loops.push(l);
            }
            _ => {}
        }
    }
    merges.retain(|b, _| !twice.contains(b));
    Some(Shape {
        made_in,
        merges,
        loops,
        loops_of,
    })
}

/// Whether an operation gives the wave one result when its operands are one
/// each. `one_wave`: what the title asks of its wave (its first lane, a vote)
/// is asked of the whole host wave, not of a part of it.
fn of_the_wave(op: &SsaOp, one_wave: bool) -> bool {
    use SsaOp::*;
    match op {
        ConstU32(_) | ConstF32(_) | ConstBool(_) | PushConstSgpr(_) | DynTableWord(_) => true,
        WaveReadFirstLane(_) | WaveBallot64(_) | WaveAny(_) => one_wave,
        Alu { op, .. } => {
            op.is_pure() && !matches!(op, AluOp::LaneId64 | AluOp::SubgroupLane | AluOp::LaneBit)
        }
        CodeDword { .. }
        | BitcastU32ToF32(_)
        | BitcastF32ToU32(_)
        | PackU64 { .. }
        | UnpackLoU64(_)
        | UnpackHiU64(_)
        | AddU32(..)
        | SubU32(..)
        | MulU32(..)
        | AddU64(..)
        | AndU64(..)
        | AndU32(..)
        | OrU32(..)
        | XorU32(..)
        | ShlU32(..)
        | LshrU32(..)
        | AshrI32(..)
        | BfeU32 { .. }
        | BfeI32 { .. }
        | HalfToF32(_)
        | PackHalf2x16(..)
        | RoundEvenF32(_)
        | AddF32(..)
        | SubF32(..)
        | MulF32(..)
        | MulLegacyF32(..)
        | MinF32(..)
        | MaxF32(..)
        | FmaF32(..)
        | Log2F32(_)
        | Exp2F32(_)
        | RcpF32(_)
        | RsqF32(_)
        | SqrtF32(_)
        | FloorF32(_)
        | FractF32(_)
        | CvtF32U32(_)
        | CvtU32F32(_)
        | CvtF32I32(_)
        | CvtI32F32(_)
        | Cmp { .. }
        | LogicalAnd(..)
        | LogicalOr(..)
        | LogicalXor(..)
        | LogicalNot(_)
        | SelectU32 { .. }
        | ExtractLane(..) => true,
        _ => false,
    }
}

/// Values made from the address of the looked-up table's groups, which only
/// the host writes.
fn table_values(m: &SsaModule) -> HashSet<ValueId> {
    let mut from = HashSet::default();
    for i in m.blocks.iter().flat_map(|b| &b.insts).filter(|i| !i.dead) {
        let from_table = match &i.op {
            SsaOp::DynTableWord(w) => *w < 2,
            SsaOp::PackU64 { lo, .. } => from.contains(lo),
            SsaOp::AddU64(a, b) => from.contains(a) || from.contains(b),
            _ => false,
        };
        if from_table {
            from.insert(i.id);
        }
    }
    from
}

/// The loads of a finished module that read one address for the whole wave
/// and may go through the scalar cache.
pub fn find(m: &SsaModule) -> HashSet<ValueId> {
    let none = HashSet::default();
    let live = || m.blocks.iter().flat_map(|b| &b.insts).filter(|i| !i.dead);
    if !live().any(|i| matches!(i.op, SsaOp::BdaLoad { .. })) {
        return none;
    }
    let Some(shape) = shape(m) else {
        return none;
    };
    let table = table_values(m);
    // The scalar cache does not see what shaders store. A program that stores
    // only gets for its scalar reads what the console gave them.
    let stores = m.scalar.rereads
        || live().any(|i| {
            matches!(
                i.op,
                SsaOp::BdaStore { .. }
                    | SsaOp::BdaAtomic { .. }
                    | SsaOp::Alu {
                        op: AluOp::Rmw { lds: false, .. },
                        ..
                    }
            )
        });
    let allowed = |id: ValueId, addr: ValueId| {
        table.contains(&addr) || (!m.scalar.rereads && (!stores || m.scalar.loads.contains(&id)))
    };
    // Graphics stages ask the host's wave; workgroups are laid out by lanes.
    let one_wave = !m.stage.has_workgroup()
        || m.stage_config.console_wave == 64
            && !matches!(m.stage_config.group_pack_factor, 2 | 4 | 8);

    // All values count until one operand does not: a loop's own values depend
    // on each other.
    let mut not: HashSet<ValueId> = HashSet::default();
    loop {
        let before = not.len();
        let apart: Vec<bool> = shape
            .loops
            .iter()
            .map(|l| l.unknown || l.ways_out.iter().any(|c| not.contains(c)))
            .collect();
        for b in &m.blocks {
            // As block `at` sees it.
            let one = |not: &HashSet<ValueId>, v: ValueId, at: usize| {
                !not.contains(&v)
                    && shape.made_in.get(&v).is_some_and(|&from| {
                        from == at
                            || shape.loops_of[from]
                                .iter()
                                .all(|l| !apart[*l] || shape.loops_of[at].contains(l))
                    })
            };
            for i in b.insts.iter().filter(|i| !i.dead) {
                if not.contains(&i.id) {
                    continue;
                }
                let ok = match &i.op {
                    SsaOp::Phi { incoming } => {
                        let all = incoming.iter().all(|&(_, v)| one(&not, v, b.id));
                        let first = incoming.first().map(|i| i.1);
                        let same = incoming.iter().all(|i| Some(i.1) == first);
                        let together = shape.merges.get(&b.id).is_some_and(|&c| one(&not, c, b.id))
                            || shape.loops.iter().zip(&apart).any(|(l, &apart)| {
                                // More ways in: it merges a branch too.
                                l.header == b.id && !apart && incoming.len() <= 2
                            });
                        all && (same || together)
                    }
                    SsaOp::BdaLoad { addr, .. } => allowed(i.id, *addr) && one(&not, *addr, b.id),
                    op if of_the_wave(op, one_wave) => {
                        // A lane read or a vote is one whatever goes in.
                        let mut all = true;
                        if !matches!(
                            op,
                            SsaOp::WaveReadFirstLane(_)
                                | SsaOp::WaveBallot64(_)
                                | SsaOp::WaveAny(_)
                        ) {
                            for_each_operand(op, |v| all &= one(&not, v, b.id));
                        }
                        all
                    }
                    _ => false,
                };
                if !ok {
                    not.insert(i.id);
                }
            }
        }
        if not.len() == before {
            break;
        }
    }
    live()
        .filter(|i| matches!(i.op, SsaOp::BdaLoad { .. }) && !not.contains(&i.id))
        .map(|i| i.id)
        .collect()
}

/// Dwords [`check_module`] writes.
pub const CHECK_DWORDS: usize = 5;

/// A shader that reads through the windows the dwords 1 to 4 and 0 at the
/// address in user SGPRs 0 and 1, and stores them at the one in 2 and 3.
pub fn check_module() -> Vec<u32> {
    use crate::ssa::Ty;
    let mut m = SsaModule::new([1, 1, 1]);
    let [from, to] = [0u8, 2].map(|n| {
        let lo = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(n));
        let hi = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(n + 1));
        m.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi })
    });
    let load = |byte_offset, count| SsaOp::BdaLoad {
        addr: from,
        byte_offset,
        count,
    };
    let four = m.emit(0, Ty::U32x4, load(4, 4));
    let one = m.emit(0, Ty::U32, load(0, 1));
    m.scalar.loads.extend([four, one]);
    let mut values: Vec<_> = (0..4)
        .map(|k| m.emit(0, Ty::U32, SsaOp::ExtractLane(four, k)))
        .collect();
    values.push(one);
    for (k, v) in (0u32..).zip(values) {
        m.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr: to,
                byte_offset: 4 * k,
                values: vec![v],
            },
        );
    }
    crate::spirv::emit_spirv_with(&m, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::{SsaBlock, StageInput, Ty};

    fn address(m: &mut SsaModule, block: usize, lo: ValueId) -> ValueId {
        let hi = m.emit(block, Ty::U32, SsaOp::PushConstSgpr(1));
        m.emit(block, Ty::U64, SsaOp::PackU64 { lo, hi })
    }

    fn load(m: &mut SsaModule, block: usize, lo: ValueId) -> ValueId {
        let addr = address(m, block, lo);
        let op = SsaOp::BdaLoad {
            addr,
            byte_offset: 0,
            count: 1,
        };
        m.emit(block, Ty::U32, op)
    }

    fn blocks(m: &mut SsaModule, terms: Vec<Terminator>) {
        m.blocks = terms
            .into_iter()
            .enumerate()
            .map(|(id, term)| SsaBlock {
                id,
                insts: Vec::new(),
                term,
            })
            .collect();
    }

    fn below(m: &mut SsaModule, block: usize, a: ValueId, b: ValueId) -> ValueId {
        let op = SsaOp::Cmp {
            op: crate::rdna2::CmpOp::Lt,
            ty: crate::rdna2::CmpType::U32,
            a,
            b,
        };
        m.emit(block, Ty::Bool, op)
    }

    #[test]
    fn the_check_shader_is_valid_and_reads_through_the_windows() {
        let words = check_module();
        crate::spirv_check::validate(&words).expect("valid");
        assert!(uses_windows(&words));
        assert!(!uses_windows(&crate::spirv::emit_spirv_with(
            &SsaModule::new([1, 1, 1]),
            true
        )));
    }

    #[test]
    fn a_chain_of_constants_is_the_waves_and_a_lanes_index_is_not() {
        let mut m = SsaModule::new([64, 1, 1]);
        let push = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
        let first = load(&mut m, 0, push);
        let second = load(&mut m, 0, first);
        let lane = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let own = m.emit(0, Ty::U32, SsaOp::AddU32(lane, push));
        let _third = load(&mut m, 0, own);
        assert_eq!(find(&m), [first, second].into_iter().collect());
    }

    #[test]
    fn a_first_lane_is_the_waves_where_the_host_asks_its_whole_wave() {
        for (stage, console_wave, whole) in [
            (crate::ssa::Stage::Pixel, 0, true),
            (crate::ssa::Stage::Compute, 64, true),
            (crate::ssa::Stage::Compute, 32, false),
            (crate::ssa::Stage::Compute, 0, false),
        ] {
            let mut m = SsaModule::new([64, 1, 1]);
            m.stage = stage;
            m.stage_config.console_wave = console_wave;
            let lane = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
            let first = m.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(lane));
            let l = load(&mut m, 0, first);
            assert_eq!(find(&m).contains(&l), whole, "{stage:?} {console_wave}");
        }
    }

    #[test]
    fn a_program_that_stores_keeps_its_vector_reads() {
        let mut m = SsaModule::new([64, 1, 1]);
        let push = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
        let scalar = load(&mut m, 0, push);
        let _vector = load(&mut m, 0, push);
        let addr = address(&mut m, 0, push);
        let store = SsaOp::BdaStore {
            addr,
            byte_offset: 0,
            values: vec![push],
        };
        m.emit(0, Ty::U32, store);
        m.scalar.loads.insert(scalar);
        assert_eq!(find(&m), [scalar].into_iter().collect());
        // It empties the scalar cache to see its own stores.
        m.scalar.rereads = true;
        assert!(find(&m).is_empty());
    }

    #[test]
    fn a_merge_is_the_waves_only_where_the_branch_was() {
        for whole in [true, false] {
            let mut m = SsaModule::new([64, 1, 1]);
            let end = Terminator::Return;
            blocks(
                &mut m,
                vec![
                    end.clone(),
                    Terminator::Branch(3),
                    Terminator::Branch(3),
                    end,
                ],
            );
            let a = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
            let b = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(2));
            let lane = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
            let cond = below(&mut m, 0, if whole { a } else { lane }, b);
            m.blocks[0].term = Terminator::BranchCond {
                cond,
                true_block: 1,
                false_block: 2,
                merge_block: 3,
            };
            let incoming = vec![(1, a), (2, b)];
            let phi = m.emit(3, Ty::U32, SsaOp::Phi { incoming });
            let l = load(&mut m, 3, phi);
            assert_eq!(find(&m).contains(&l), whole);
        }
    }

    /// A loop over a list whose length is the wave's or the lane's.
    #[test]
    fn what_a_loop_leaves_is_the_waves_only_when_all_lanes_leave_together() {
        for whole in [true, false] {
            let mut m = SsaModule::new([64, 1, 1]);
            blocks(
                &mut m,
                vec![
                    Terminator::Branch(1),
                    Terminator::Return,
                    Terminator::Branch(3),
                    Terminator::Return,
                    Terminator::Return,
                ],
            );
            let zero = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
            let one = m.emit(0, Ty::U32, SsaOp::ConstU32(1));
            let n = if whole {
                m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0))
            } else {
                m.emit(0, Ty::U32, SsaOp::StageInput(StageInput::VertexIndex))
            };
            let phi = m.emit(1, Ty::U32, SsaOp::Phi { incoming: vec![] });
            let inside = load(&mut m, 2, phi);
            let next = m.emit(3, Ty::U32, SsaOp::AddU32(phi, one));
            let more = below(&mut m, 3, next, n);
            m.blocks[1].term = Terminator::Loop {
                cond: None,
                body: 2,
                merge: 4,
                continue_block: 3,
            };
            m.blocks[3].term = Terminator::BackEdge {
                cond: Some(more),
                header: 1,
                exit: 4,
            };
            let at = m.blocks[1].insts.iter().position(|i| i.id == phi).unwrap();
            m.blocks[1].insts[at].op = SsaOp::Phi {
                incoming: vec![(0, zero), (3, next)],
            };
            let after = load(&mut m, 4, inside);
            let found = find(&m);
            assert_eq!(found.contains(&inside), whole);
            assert_eq!(found.contains(&after), whole);
        }
    }
}
