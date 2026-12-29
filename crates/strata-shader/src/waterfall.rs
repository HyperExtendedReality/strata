//! Redundant `WaveReadFirstLane` / waterfall-index fusion pass
//! (`STRATA_FUSE_WATERFALLS`, default on).
//!
//! Within each basic block, collapses nested `WaveReadFirstLane(WaveReadFirstLane(x))`
//! chains and deduplicates repeated `WaveReadFirstLane(x)` broadcasts of the same
//! source SSA value, rewriting downstream uses in the block to the first broadcast.

use crate::fast_hash::HashMap;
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

/// Fuses redundant `WaveReadFirstLane` broadcasts within each basic block.
/// Returns the number of fused instructions.
pub fn fuse_waterfalls(module: &mut SsaModule) -> usize {
    if !fuse_waterfalls_enabled() {
        return 0;
    }
    let mut fused = 0usize;
    let mut repl: HashMap<ValueId, ValueId> = HashMap::default();
    for block in &mut module.blocks {
        let mut seen_first_lane: HashMap<ValueId, ValueId> = HashMap::default();
        let mut is_first_lane_out: HashMap<ValueId, ValueId> = HashMap::default();
        block.insts.retain_mut(|inst| {
            crate::opt::rewrite_operands(&mut inst.op, &repl);
            if let SsaOp::WaveReadFirstLane(src) = inst.op {
                let resolved_src = *repl.get(&src).unwrap_or(&src);
                // Collapse WaveReadFirstLane(WaveReadFirstLane(x)) -> outer result.
                if let Some(&existing) = is_first_lane_out.get(&resolved_src) {
                    repl.insert(inst.id, existing);
                    fused += 1;
                    return false;
                }
                if let Some(&existing) = seen_first_lane.get(&resolved_src) {
                    repl.insert(inst.id, existing);
                    fused += 1;
                    return false;
                }
                seen_first_lane.insert(resolved_src, inst.id);
                is_first_lane_out.insert(inst.id, inst.id);
            }
            true
        });
    }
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
}
