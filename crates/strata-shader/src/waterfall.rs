//! Redundant `WaveReadFirstLane` / waterfall-index fusion pass
//! (`STRATA_FUSE_WATERFALLS`, default on).
//!
//! Within each basic block, collapses nested `WaveReadFirstLane(WaveReadFirstLane(x))`
//! chains and deduplicates repeated `WaveReadFirstLane(x)` broadcasts of the same
//! source SSA value, rewriting downstream uses in the block to the first broadcast.

use crate::fast_hash::{HashMap, HashSet};
use crate::ssa::{SsaModule, SsaOp, ValueId};

/// `STRATA_FUSE_WATERFALLS`: fuse redundant `WaveReadFirstLane` broadcasts
/// (default on; `0` / `off` / `false` disables).
pub fn fuse_waterfalls_enabled() -> bool {
    parse_fuse_waterfalls(crate::envx::var("STRATA_FUSE_WATERFALLS").ok().as_deref())
}

fn parse_fuse_waterfalls(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn resolve_id(repl: &HashMap<ValueId, ValueId>, mut id: ValueId) -> ValueId {
    while let Some(&next) = repl.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

/// Fuses redundant `WaveReadFirstLane` broadcasts within each basic block.
/// Returns the number of fused instructions.
pub fn fuse_waterfalls(module: &mut SsaModule) -> usize {
    if !fuse_waterfalls_enabled() {
        return 0;
    }
    let mut fused = 0usize;
    let mut repl: HashMap<ValueId, ValueId> = HashMap::default();
    let mut fused_ids: HashSet<ValueId> = HashSet::default();
    for block in &mut module.blocks {
        let mut seen_first_lane: HashMap<ValueId, ValueId> = HashMap::default();
        let mut is_first_lane_out: HashSet<ValueId> = HashSet::default();
        for inst in &mut block.insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::WaveReadFirstLane(src) = inst.op {
                let resolved_src = resolve_id(&repl, src);
                // Collapse WaveReadFirstLane(WaveReadFirstLane(x)) -> inner result.
                if is_first_lane_out.contains(&resolved_src) {
                    let root = resolve_id(&repl, resolved_src);
                    repl.insert(inst.id, root);
                    fused_ids.insert(inst.id);
                    inst.dead = true;
                    fused += 1;
                    continue;
                }
                if let Some(&existing) = seen_first_lane.get(&resolved_src) {
                    let root = resolve_id(&repl, existing);
                    repl.insert(inst.id, root);
                    fused_ids.insert(inst.id);
                    inst.dead = true;
                    fused += 1;
                    continue;
                }
                seen_first_lane.insert(resolved_src, inst.id);
                is_first_lane_out.insert(inst.id);
            }
        }
    }
    if repl.is_empty() {
        return 0;
    }
    // Rewrite every instruction operand, terminator, and side-table across all
    // blocks so backward edges and loop-header OpPhis never dangle.
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if !inst.dead {
                crate::opt::rewrite_operands(&mut inst.op, &repl);
            }
        }
        if let Some(cond) = block.term.cond_mut() {
            *cond = resolve_id(&repl, *cond);
        }
        block.insts.retain(|i| !fused_ids.contains(&i.id));
    }
    module.non_uniform_values = module
        .non_uniform_values
        .iter()
        .map(|&v| resolve_id(&repl, v))
        .collect();
    module.scalar_loads = module
        .scalar_loads
        .iter()
        .map(|&v| resolve_id(&repl, v))
        .collect();
    fused
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::{SsaInst, Ty};

    #[test]
    fn env_parsing_defaults_on() {
        assert!(parse_fuse_waterfalls(None));
        assert!(parse_fuse_waterfalls(Some("1")));
        assert!(!parse_fuse_waterfalls(Some("0")));
        assert!(!parse_fuse_waterfalls(Some("off")));
    }

    #[test]
    fn fuses_duplicate_and_nested_wave_read_first_lane() {
        let mut m = SsaModule::new([64, 1, 1]);
        let v0 = ValueId(0);
        let v1 = ValueId(1);
        let v2 = ValueId(2);
        let v3 = ValueId(3);
        let v4 = ValueId(4);
        let bb = &mut m.blocks[0];
        bb.insts.push(SsaInst {
            id: v0,
            ty: Ty::U32,
            op: SsaOp::ConstU32(7),
            dead: false,
        });
        bb.insts.push(SsaInst {
            id: v1,
            ty: Ty::U32,
            op: SsaOp::WaveReadFirstLane(v0),
            dead: false,
        });
        // Duplicate of v1
        bb.insts.push(SsaInst {
            id: v2,
            ty: Ty::U32,
            op: SsaOp::WaveReadFirstLane(v0),
            dead: false,
        });
        // Nested WaveReadFirstLane(v1)
        bb.insts.push(SsaInst {
            id: v3,
            ty: Ty::U32,
            op: SsaOp::WaveReadFirstLane(v1),
            dead: false,
        });
        // Distinct source stays intact
        bb.insts.push(SsaInst {
            id: v4,
            ty: Ty::U32,
            op: SsaOp::WaveReadFirstLane(ValueId(99)),
            dead: false,
        });

        let count = fuse_waterfalls(&mut m);
        assert_eq!(count, 2);
        assert_eq!(m.blocks[0].insts.len(), 3);
        assert!(matches!(m.blocks[0].insts[1].op, SsaOp::WaveReadFirstLane(v) if v == v0));
        assert!(matches!(m.blocks[0].insts[2].op, SsaOp::WaveReadFirstLane(v) if v == ValueId(99)));
    }

    #[test]
    fn rewrites_terminator_and_earlier_phi_and_skips_dead() {
        use crate::rdna2::{CmpOp, CmpType};
        use crate::ssa::{SsaBlock, Terminator};
        let mut m = SsaModule::new([64, 1, 1]);
        let c0 = m.emit(0, Ty::U32, SsaOp::ConstU32(7));
        let dead_w = m.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(c0));
        m.blocks[0].insts.last_mut().unwrap().dead = true;
        let live_w = m.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(c0));
        let dup_w = m.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(c0));
        let cond = m.emit(
            0,
            Ty::Bool,
            SsaOp::Cmp {
                ty: CmpType::U32,
                op: CmpOp::Eq,
                a: dup_w,
                b: c0,
            },
        );
        m.blocks[0].term = Terminator::Branch(1);
        m.blocks.push(SsaBlock {
            id: 1,
            insts: vec![SsaInst {
                id: ValueId(100),
                ty: Ty::U32,
                op: SsaOp::Phi {
                    incoming: vec![(0, live_w), (2, dup_w)],
                },
                dead: false,
            }],
            term: Terminator::BranchCond {
                cond,
                true_block: 2,
                false_block: 3,
                merge_block: 3,
            },
        });
        let b2_w1 = m.emit(0, Ty::U32, SsaOp::ConstU32(1));
        m.blocks.push(SsaBlock {
            id: 2,
            insts: vec![
                SsaInst {
                    id: ValueId(101),
                    ty: Ty::U32,
                    op: SsaOp::WaveReadFirstLane(b2_w1),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(102),
                    ty: Ty::U32,
                    op: SsaOp::WaveReadFirstLane(b2_w1),
                    dead: false,
                },
            ],
            term: Terminator::Branch(3),
        });
        m.blocks.push(SsaBlock {
            id: 3,
            insts: Vec::new(),
            term: Terminator::Return,
        });
        // Add an earlier-block Phi referencing b2's fused duplicate ValueId(102).
        m.blocks[1].insts[0].op = SsaOp::Phi {
            incoming: vec![(0, live_w), (2, ValueId(102))],
        };
        m.non_uniform_values.insert(dup_w);
        m.scalar_loads.insert(ValueId(102));

        // Terminator::Switch selector rewriting.
        let sw_dup = m.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(c0));
        m.blocks[3].term = Terminator::Switch {
            selector: sw_dup,
            default: 3,
            targets: vec![],
            merge_block: 3,
        };

        let count = fuse_waterfalls(&mut m);
        assert_eq!(count, 3, "dup_w, b2 dup, and sw_dup should fuse");
        assert!(!m.non_uniform_values.contains(&dead_w));
        assert!(m.non_uniform_values.contains(&live_w));
        assert!(m.scalar_loads.contains(&ValueId(101)));
        match &m.blocks[1].insts[0].op {
            SsaOp::Phi { incoming } => assert_eq!(incoming, &[(0, live_w), (2, ValueId(101))]),
            other => panic!("expected Phi, got {other:?}"),
        }
        match &m.blocks[3].term {
            Terminator::Switch { selector, .. } => assert_eq!(*selector, live_w),
            other => panic!("expected Switch, got {other:?}"),
        }
    }
}
