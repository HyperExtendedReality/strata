//! Texture reads whose places are known start together.
//!
//! A pass over the picture reads a dozen textures, one group behind the other:
//! each where it is used, and most of them at the pixel itself or at the place
//! it had in the picture before, which are known long before. The driver's
//! compiler waits for each group where it stands, and the waits of a wave add
//! up. Here such reads start where the first of them stood, in one piece of
//! code, and what used them takes what they gave.
//!
//! Every read is one each lane made before, at the same texels: only reads
//! that every lane comes to that comes to the first one, none from another
//! turn of a loop, and only from textures the program binds to read.
//!
//! The piece stands behind a question, or the compiler puts each read back in
//! front of its first use. The answer is always yes and the compiler does not
//! know it: of a number and the next one is even, so their product is, also
//! where it wraps.
//!
//! It holds texels in registers for longer, and a wave more at once can be
//! worth more than a wait less: so it is for programs it was timed on.

use crate::fast_hash::{HashMap, HashSet};
use crate::opt::{for_each_operand, immediate_dominators, is_pure, rewrite_operands};
use crate::rdna2::{CmpOp, CmpType};
use crate::ssa::{SsaBlock, SsaInst, SsaModule, SsaOp, Stage, Terminator, Ty, ValueId};

/// A piece: the number of its first read among the program's (in the order of
/// its blocks), and the numbers of those that start with it.
type Piece = (usize, &'static [usize]);

/// `(length, FNV-1a)` of the code, and its piece. Timed over saved passes on
/// an RX 580; what the title's other passes gained was nothing, or less.
#[rustfmt::skip]
const PROGRAMS: [((usize, u64), Piece); 2] = [
    // CS_TAA2_Resolve, to a larger picture: 3.88 to 3.75 ms
    ((15616, 0x6a1b_6cf6_1f31_01fe), (0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 28])),
    // CS_IndirectApplyDiffusionInScattering_HeatHaze: 0.42 to 0.40 ms
    ((3584, 0x5e36_9f20_2228_936c), (0, &[1, 2, 3, 19])),
];

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_EARLY_READS").is_ok_and(|v| v.trim() == "0"))
}

/// The piece for the program `words`, as the title has it.
pub(crate) fn piece_of(words: &[u32]) -> Option<Piece> {
    let len = words.len() * 4;
    if !PROGRAMS.iter().any(|p| p.0.0 == len) || !enabled() {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let key = (len, crate::water_tile::fnv1a_64(&bytes));
    PROGRAMS.iter().find(|p| p.0 == key).map(|p| p.1)
}

fn is_read(op: &SsaOp) -> bool {
    match op {
        SsaOp::ImageFetch { .. } | SsaOp::ImageGather { dref: None, .. } => true,
        // The quad's level hangs on where the quad's other lanes are.
        SsaOp::ImageSample { implicit, .. } => !implicit,
        _ => false,
    }
}

struct Shape {
    idom: Vec<Option<usize>>,
    /// The loops a block is in, by their headers.
    loops: Vec<Vec<usize>>,
    at: HashMap<ValueId, (usize, usize)>,
    /// Loads of constants: the same wherever they stand.
    constants: HashSet<ValueId>,
}

impl Shape {
    fn of(m: &SsaModule) -> Self {
        let idom = immediate_dominators(m);
        let mut s = Shape {
            loops: vec![vec![]; m.blocks.len()],
            idom,
            at: HashMap::default(),
            constants: HashSet::default(),
        };
        for (h, b) in m.blocks.iter().enumerate() {
            if let Terminator::Loop { merge, .. } = b.term {
                for x in 0..m.blocks.len() {
                    if s.dominates(h, x) && !s.dominates(merge, x) {
                        s.loops[x].push(h);
                    }
                }
            }
            for (k, i) in b.insts.iter().enumerate().filter(|(_, i)| !i.dead) {
                s.at.insert(i.id, (h, k));
                if !m.scalar.rereads && m.scalar.loads.contains(&i.id) {
                    s.constants.insert(i.id);
                }
            }
        }
        s
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            match self.idom[b] {
                Some(p) if p != b && p < self.idom.len() => b = p,
                _ => return false,
            }
        }
    }

    /// Whether whoever comes to `a` comes to `b`, in the same turn.
    fn goes_on_to(&self, m: &SsaModule, a: usize, b: usize) -> bool {
        if a == b {
            return true;
        }
        if !self.dominates(a, b) || self.loops[a] != self.loops[b] {
            return false;
        }
        let (mut seen, mut todo) = (HashSet::default(), vec![a]);
        while let Some(x) = todo.pop() {
            if x == b || !seen.insert(x) {
                continue;
            }
            let next = m.blocks[x].term.successors();
            if next.is_empty() || next.contains(&a) {
                return false;
            }
            todo.extend(next.into_iter().filter(|n| *n < m.blocks.len()));
        }
        true
    }

    /// What has to move in front of `to` so that `v` is there; `None` when it
    /// cannot be.
    fn needs(
        &self,
        m: &SsaModule,
        v: ValueId,
        to: (usize, usize),
        out: &mut Vec<ValueId>,
    ) -> Option<()> {
        let at = *self.at.get(&v)?;
        if (at.0 == to.0 && at.1 < to.1) || (at.0 != to.0 && self.dominates(at.0, to.0)) {
            return Some(());
        }
        if out.contains(&v) {
            return Some(());
        }
        let op = &m.blocks[at.0].insts[at.1].op;
        let moves = is_pure(op) || self.constants.contains(&v);
        if !moves || out.len() > 600 || !self.goes_on_to(m, to.0, at.0) {
            return None;
        }
        let mut of = vec![];
        for_each_operand(op, |o| of.push(o));
        for o in of {
            self.needs(m, o, to, out)?;
        }
        out.push(v);
        Some(())
    }
}

/// The program's reads, in the order of its blocks.
fn all_reads(m: &SsaModule) -> Vec<ValueId> {
    let insts = m.blocks.iter().flat_map(|b| &b.insts);
    insts
        .filter(|i| !i.dead && is_read(&i.op))
        .map(|i| i.id)
        .collect()
}

/// What moves with the read `v` to the read `first`.
fn fits(m: &SsaModule, s: &Shape, first: ValueId, v: ValueId) -> Option<Vec<ValueId>> {
    let (to, from) = (s.at[&first], s.at[&v]);
    // A loop's header and the block that closes it have to stay one.
    let plain = !matches!(
        m.blocks[to.0].term,
        Terminator::Loop { .. } | Terminator::BackEdge { .. }
    );
    if !plain || !s.goes_on_to(m, to.0, from.0) {
        return None;
    }
    let (mut of, mut moved) = (vec![], vec![]);
    for_each_operand(&m.blocks[from.0].insts[from.1].op, |o| of.push(o));
    for o in of {
        s.needs(m, o, to, &mut moved)?;
    }
    // Its texel is taken apart and nothing else.
    let apart = m.blocks.iter().all(|b| {
        b.term.cond() != Some(v)
            && b.insts.iter().filter(|i| !i.dead).all(|i| {
                let mut uses = false;
                for_each_operand(&i.op, |o| uses |= o == v);
                !uses || matches!(i.op, SsaOp::ExtractLane(..))
            })
    });
    apart.then_some(moved)
}

/// Makes the piece. Leaves the program as it is, and says so, where it is not
/// there.
pub(crate) fn start(m: &mut SsaModule, (first, with): Piece) -> bool {
    let all = all_reads(m);
    let s = Shape::of(m);
    let Some(&to) = all.get(first) else {
        return false;
    };
    let mut reads = vec![to];
    for n in with {
        match all.get(*n) {
            Some(&v) => reads.push(v),
            None => return false,
        }
    }
    if m.stage != Stage::Compute || reads.iter().any(|&v| fits(m, &s, to, v).is_none()) {
        return false;
    }
    make(m, &reads);
    true
}

fn shift_targets(t: &mut Terminator, to: impl Fn(usize) -> usize) {
    let all: Vec<&mut usize> = match t {
        Terminator::Return => vec![],
        Terminator::Branch(a) => vec![a],
        Terminator::BranchCond {
            true_block,
            false_block,
            merge_block,
            ..
        } => vec![true_block, false_block, merge_block],
        Terminator::Loop {
            body,
            merge,
            continue_block,
            ..
        } => vec![body, merge, continue_block],
        Terminator::BackEdge { header, exit, .. } => vec![header, exit],
        Terminator::Switch {
            default,
            targets,
            merge_block,
            ..
        } => targets
            .iter_mut()
            .map(|(_, a)| a)
            .chain([default, merge_block])
            .collect(),
    };
    for a in all {
        *a = to(*a);
    }
}

/// Puts `reads` into a block of their own where the first of them stands.
fn make(m: &mut SsaModule, reads: &[ValueId]) {
    let s = Shape::of(m);
    let to = s.at[&reads[0]];
    let mut moved: Vec<ValueId> = vec![];
    for &v in reads {
        for w in fits(m, &s, reads[0], v).expect("asked before") {
            if !moved.contains(&w) {
                moved.push(w);
            }
        }
    }
    // Before the split: each behind what it is made of.
    let take = |m: &mut SsaModule, v: ValueId| {
        let (b, k) = s.at[&v];
        let i = &mut m.blocks[b].insts[k];
        let taken = i.clone();
        i.dead = true;
        taken
    };
    let moved: Vec<SsaInst> = moved.into_iter().map(|v| take(m, v)).collect();
    let taken: Vec<SsaInst> = reads.iter().map(|&v| take(m, v)).collect();

    // Two blocks behind the one of the first read.
    let (b, old) = (to.0, m.blocks.len());
    let shift = |n: usize| if n > b && n < old { n + 2 } else { n };
    for block in &mut m.blocks {
        block.id = shift(block.id);
        shift_targets(&mut block.term, shift);
        for i in &mut block.insts {
            if let SsaOp::Phi { incoming } = &mut i.op {
                for (from, _) in incoming {
                    // Who came from the block comes from its second half.
                    *from = if *from == b { b + 2 } else { shift(*from) };
                }
            }
        }
    }
    if let Some((from, _)) = &mut m.state_machine_back_edge {
        *from = if *from == b { b + 2 } else { shift(*from) };
    }
    let mut next = m.next_id;
    let mut new = |ty, op, into: &mut Vec<SsaInst>| {
        let id = ValueId(next);
        next += 1;
        into.push(SsaInst {
            id,
            ty,
            op,
            dead: false,
        });
        id
    };
    let rest = m.blocks[b].insts.split_off(to.1);
    let term = std::mem::replace(&mut m.blocks[b].term, Terminator::Return);
    let front = &mut m.blocks[b].insts;
    front.extend(moved);
    let zero = new(Ty::U32, SsaOp::ConstU32(0), front);
    let one = new(Ty::U32, SsaOp::ConstU32(1), front);
    let n = new(Ty::U32, SsaOp::GroupId(0), front);
    let n1 = new(Ty::U32, SsaOp::AddU32(n, one), front);
    let both = new(Ty::U32, SsaOp::MulU32(n, n1), front);
    let odd = new(Ty::U32, SsaOp::AndU32(both, one), front);
    let yes = new(
        Ty::Bool,
        SsaOp::Cmp {
            op: CmpOp::Eq,
            ty: CmpType::U32,
            a: odd,
            b: zero,
        },
        front,
    );
    let mut piece = taken;
    let mut behind = vec![];
    let (reads, mut lanes): (HashSet<ValueId>, HashMap<(ValueId, u8), ValueId>) =
        (reads.iter().copied().collect(), HashMap::default());
    let (mut rest, mut names) = (rest, HashMap::default());
    let others = m.blocks.iter_mut().flat_map(|b| &mut b.insts);
    for i in others.chain(&mut rest).filter(|i| !i.dead) {
        let SsaOp::ExtractLane(v, lane) = i.op else {
            continue;
        };
        if !reads.contains(&v) {
            continue;
        }
        let all_ways = *lanes.entry((v, lane)).or_insert_with(|| {
            let got = new(i.ty, SsaOp::ExtractLane(v, lane), &mut piece);
            let incoming = vec![(b, zero), (b + 1, got)];
            new(i.ty, SsaOp::Phi { incoming }, &mut behind)
        });
        i.dead = true;
        names.insert(i.id, all_ways);
    }
    m.next_id = next;
    m.const_u32.extend([(zero, 0), (one, 1)]);
    behind.extend(rest);
    m.blocks[b].term = Terminator::BranchCond {
        cond: yes,
        true_block: b + 1,
        false_block: b + 2,
        merge_block: b + 2,
    };
    let after = [
        SsaBlock {
            id: b + 1,
            insts: piece,
            term: Terminator::Branch(b + 2),
        },
        SsaBlock {
            id: b + 2,
            insts: behind,
            term,
        },
    ];
    m.blocks.splice(b + 1..b + 1, after);
    for block in &mut m.blocks {
        for i in block.insts.iter_mut().filter(|i| !i.dead) {
            rewrite_operands(&mut i.op, &names);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::ImageDim;

    fn inst(id: u32, ty: Ty, op: SsaOp) -> SsaInst {
        SsaInst {
            id: ValueId(id),
            ty,
            op,
            dead: false,
        }
    }

    fn read(slot: u32, x: u32) -> SsaOp {
        SsaOp::ImageFetch {
            slot,
            slot_index: None,
            dim: ImageDim::D2,
            x: ValueId(x),
            y: ValueId(0),
            z: ValueId(0),
            lod: None,
        }
    }

    /// Reads 2, 6 (at a place made between them) and 8, whose place is a texel
    /// of the first. What comes of them is multiplied.
    fn module() -> SsaModule {
        let lane = |v| SsaOp::ExtractLane(ValueId(v), 0);
        let insts = vec![
            inst(0, Ty::U32, SsaOp::ThreadId(0)),
            inst(1, Ty::U32, SsaOp::ThreadId(1)),
            inst(2, Ty::U32x4, read(0, 1)),
            inst(3, Ty::U32, lane(2)),
            inst(4, Ty::U32, SsaOp::AddU32(ValueId(0), ValueId(1))),
            inst(6, Ty::U32x4, read(1, 4)),
            inst(7, Ty::U32, lane(6)),
            inst(8, Ty::U32x4, read(2, 3)),
            inst(9, Ty::U32, lane(8)),
            inst(10, Ty::U32, SsaOp::MulU32(ValueId(7), ValueId(9))),
        ];
        let mut m = SsaModule::new([8, 8, 1]);
        m.blocks = vec![SsaBlock {
            id: 0,
            insts,
            term: Terminator::Return,
        }];
        m.next_id = 11;
        m.texture_slots = 3;
        m
    }

    #[test]
    fn a_read_starts_with_the_first_where_its_place_is_known() {
        let mut m = module();
        assert!(start(&mut m, (0, &[1])));
        assert_eq!(m.blocks.len(), 3);
        let reads = |b: &SsaBlock| {
            let live = b.insts.iter().filter(|i| !i.dead);
            live.filter(|i| is_read(&i.op)).count()
        };
        assert_eq!([0, 1, 2].map(|b| reads(&m.blocks[b])), [0, 2, 1]);
        // Nothing reads what is not there any more.
        let live: HashSet<ValueId> = (m.blocks.iter().flat_map(|b| &b.insts))
            .filter(|i| !i.dead)
            .map(|i| i.id)
            .collect();
        for i in m.blocks.iter().flat_map(|b| &b.insts).filter(|i| !i.dead) {
            for_each_operand(&i.op, |v| assert!(live.contains(&v), "{v:?}"));
        }
    }

    #[test]
    fn a_read_at_a_texel_of_the_first_stays() {
        for with in [&[2][..], &[1, 2], &[7]] {
            let mut m = module();
            // (Lists of the program's own are static.)
            assert!(!start(&mut m, (0, with.to_vec().leak())));
            assert_eq!(m.blocks.len(), 1);
        }
    }

    /// Over the title's own programs, unpacked into `STRATA_TITLE_SHADERS`.
    #[test]
    fn the_listed_programs_have_their_pieces() {
        let Some(dir) = std::env::var_os("STRATA_TITLE_SHADERS") else {
            return;
        };
        let mut found = 0;
        for f in std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()) {
            let bytes = std::fs::read(&f).unwrap();
            for p in crate::coverage::extract_programs(&f.to_string_lossy(), &bytes) {
                if piece_of(&p.words).is_some() {
                    let size = p.workgroup_size.unwrap();
                    let made = crate::compile_rdna2_to_spirv_with_decoded(&p.words, size).unwrap();
                    crate::spirv_check::validate(&made.0.spirv).unwrap();
                    found += 1;
                }
            }
        }
        assert_eq!(found, PROGRAMS.len());
    }
}
