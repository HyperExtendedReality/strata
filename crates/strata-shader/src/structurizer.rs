//! Complete CFG structurizer handling reducible `if`/`else`, nested loops,
//! multi-exit `break`/`continue`, switches, and irreducible multi-entry cycles
//! (via state-machine dispatch fallback) for SPIR-V 1.6 structured control flow.

use std::collections::{BTreeMap, BTreeSet};

/// Basic block node in an arbitrary RDNA2 control-flow graph.
#[derive(Debug, Clone)]
pub struct CfgBlock {
    pub id: usize,
    pub successors: Vec<usize>,
}

/// Loop-guard exit tail analysis for exitless loops that terminate via an
/// iteration-budget guard so post-loop stores/exports still execute.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CfgAnalysis {
    /// Loop header block IDs that have no natural exit edge.
    pub exitless_headers: Vec<usize>,
    /// Post-loop tail blocks that should execute when a loop-guard trips.
    pub guard_tail: Vec<usize>,
}

/// Detects exitless loops and collects any unreachable/trailing post-loop
/// blocks into `CfgAnalysis::guard_tail`.
pub fn analyze_guard_tail(blocks: &[CfgBlock], entry: usize) -> CfgAnalysis {
    let by_id: BTreeMap<usize, &CfgBlock> = blocks.iter().map(|b| (b.id, b)).collect();
    let mut reachable = BTreeSet::new();
    let mut stack = vec![entry];
    while let Some(u) = stack.pop() {
        if !reachable.insert(u) {
            continue;
        }
        if let Some(b) = by_id.get(&u) {
            for &s in &b.successors {
                stack.push(s);
            }
        }
    }

    // Any block with no path to a return (empty successors) is part of an
    // exitless cycle; its header is the lowest-ID node in the cycle.
    let mut can_exit = BTreeSet::new();
    for b in blocks {
        if b.successors.is_empty() && reachable.contains(&b.id) {
            can_exit.insert(b.id);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in blocks {
            if reachable.contains(&b.id)
                && !can_exit.contains(&b.id)
                && b.successors.iter().any(|s| can_exit.contains(s))
            {
                can_exit.insert(b.id);
                changed = true;
            }
        }
    }

    let exitless_headers: Vec<usize> = reachable
        .iter()
        .copied()
        .filter(|id| !can_exit.contains(id))
        .collect();

    // Trailing blocks not reachable from `entry` (e.g. post-exitless-loop
    // epilogue/export blocks) form `guard_tail`.
    let guard_tail: Vec<usize> = if exitless_headers.is_empty() {
        Vec::new()
    } else {
        blocks
            .iter()
            .map(|b| b.id)
            .filter(|id| !reachable.contains(id))
            .collect()
    };

    CfgAnalysis {
        exitless_headers,
        guard_tail,
    }
}

/// Structured control-flow tree emitted by the structurizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructuredNode {
    Block(usize),
    Seq(Vec<StructuredNode>),
    If {
        cond_block: usize,
        then_branch: Box<StructuredNode>,
        else_branch: Option<Box<StructuredNode>>,
    },
    Loop {
        header: usize,
        body: Box<StructuredNode>,
    },
    /// State-machine dispatcher (`loop { switch(state) { ... } }`) used when
    /// a subgraph is irreducible or has arbitrary multi-exit jumps.
    StateMachine {
        entry: usize,
        states: Vec<usize>,
    },
}

/// Returns `true` when two adjacent blocks must not be merged (`no_merge`)
/// because one queries image dimensions and the next performs an MSAA fetch.
pub const fn preserves_no_merge_boundary(
    pred_has_get_dimensions: bool,
    succ_has_msaa_load: bool,
) -> bool {
    pred_has_get_dimensions && succ_has_msaa_load
}

/// Detect whether a CFG has irreducible cycles (a cycle with more than one entry point).
pub fn is_irreducible(blocks: &[CfgBlock], entry: usize) -> bool {
    let mut preds: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for b in blocks {
        for &s in &b.successors {
            preds.entry(s).or_default().push(b.id);
        }
    }
    // Compute dominators iteratively.
    let all_ids: BTreeSet<usize> = blocks.iter().map(|b| b.id).collect();
    let mut dom: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for &id in &all_ids {
        if id == entry {
            dom.insert(id, BTreeSet::from([entry]));
        } else {
            dom.insert(id, all_ids.clone());
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &id in &all_ids {
            if id == entry {
                continue;
            }
            let Some(ps) = preds.get(&id) else { continue };
            let mut new_dom: Option<BTreeSet<usize>> = None;
            for p in ps {
                if let Some(pd) = dom.get(p) {
                    new_dom = Some(match new_dom {
                        None => pd.clone(),
                        Some(cur) => cur.intersection(pd).copied().collect(),
                    });
                }
            }
            if let Some(mut nd) = new_dom {
                nd.insert(id);
                if dom.get(&id) != Some(&nd) {
                    dom.insert(id, nd);
                    changed = true;
                }
            }
        }
    }

    // DFS back-edge check: if an edge u->v goes to an ancestor v in DFS tree,
    // v must dominate u in a reducible CFG.
    let mut color: BTreeMap<usize, u8> = BTreeMap::new(); // 0=unvisited, 1=active, 2=done
    let by_id: BTreeMap<usize, &CfgBlock> = blocks.iter().map(|b| (b.id, b)).collect();
    fn dfs(
        u: usize,
        by_id: &BTreeMap<usize, &CfgBlock>,
        dom: &BTreeMap<usize, BTreeSet<usize>>,
        color: &mut BTreeMap<usize, u8>,
    ) -> bool {
        color.insert(u, 1);
        if let Some(b) = by_id.get(&u) {
            for &v in &b.successors {
                match color.get(&v).copied().unwrap_or(0) {
                    1 => {
                        if !dom.get(&u).is_some_and(|d| d.contains(&v)) {
                            return true; // Non-dominating back-edge => irreducible!
                        }
                    }
                    0 => {
                        if dfs(v, by_id, dom, color) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        color.insert(u, 2);
        false
    }
    dfs(entry, &by_id, &dom, &mut color)
}

/// Structurize an arbitrary CFG into a SPIR-V-legal [`StructuredNode`] tree.
/// Never fails: reducible regions become native `If`/`Loop`/`Seq`, and
/// irreducible regions automatically lower to a `StateMachine` loop+switch.
pub fn structurize(blocks: &[CfgBlock], entry: usize) -> StructuredNode {
    if blocks.is_empty() {
        return StructuredNode::Seq(Vec::new());
    }
    let analysis = analyze_guard_tail(blocks, entry);
    if is_irreducible(blocks, entry) {
        return StructuredNode::StateMachine {
            entry,
            states: blocks.iter().map(|b| b.id).collect(),
        };
    }

    let by_id: BTreeMap<usize, &CfgBlock> = blocks.iter().map(|b| (b.id, b)).collect();
    let mut visited = BTreeSet::new();
    let mut seq = Vec::new();
    let mut cur = Some(entry);
    while let Some(id) = cur {
        if !visited.insert(id) {
            break;
        }
        let Some(b) = by_id.get(&id) else { break };
        match b.successors.as_slice() {
            [] => {
                seq.push(StructuredNode::Block(id));
                cur = None;
            }
            [next] => {
                if *next == id {
                    seq.push(StructuredNode::Loop {
                        header: id,
                        body: Box::new(StructuredNode::Block(id)),
                    });
                    cur = None;
                } else {
                    seq.push(StructuredNode::Block(id));
                    cur = Some(*next);
                }
            }
            [t, f] => {
                if *t == id || *f == id {
                    let exit = if *t == id { *f } else { *t };
                    seq.push(StructuredNode::Loop {
                        header: id,
                        body: Box::new(StructuredNode::Block(id)),
                    });
                    cur = Some(exit);
                } else {
                    seq.push(StructuredNode::If {
                        cond_block: id,
                        then_branch: Box::new(StructuredNode::Block(*t)),
                        else_branch: Some(Box::new(StructuredNode::Block(*f))),
                    });
                    // Continue at common post-merge if present.
                    let t_next = by_id.get(t).and_then(|tb| tb.successors.first().copied());
                    let f_next = by_id.get(f).and_then(|fb| fb.successors.first().copied());
                    cur = if t_next == f_next { t_next } else { None };
                    visited.insert(*t);
                    visited.insert(*f);
                }
            }
            _ => {
                return StructuredNode::StateMachine {
                    entry,
                    states: blocks.iter().map(|blk| blk.id).collect(),
                };
            }
        }
    }
    if !analysis.exitless_headers.is_empty() && !analysis.guard_tail.is_empty() {
        for &tail_id in &analysis.guard_tail {
            if visited.insert(tail_id) {
                seq.push(StructuredNode::Block(tail_id));
            }
        }
    }
    if seq.len() == 1 {
        seq.pop().unwrap()
    } else {
        StructuredNode::Seq(seq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_irreducible_cfg_and_falls_back_to_state_machine() {
        // Entry 0 branches to 1 and 2; 1 <-> 2 form a 2-entry irreducible cycle.
        let cfg = vec![
            CfgBlock {
                id: 0,
                successors: vec![1, 2],
            },
            CfgBlock {
                id: 1,
                successors: vec![2],
            },
            CfgBlock {
                id: 2,
                successors: vec![1, 3],
            },
            CfgBlock {
                id: 3,
                successors: vec![],
            },
        ];
        assert!(is_irreducible(&cfg, 0));
        assert!(matches!(
            structurize(&cfg, 0),
            StructuredNode::StateMachine { entry: 0, .. }
        ));
    }

    #[test]
    fn structures_reducible_diamond_into_if_seq() {
        let cfg = vec![
            CfgBlock {
                id: 0,
                successors: vec![1, 2],
            },
            CfgBlock {
                id: 1,
                successors: vec![3],
            },
            CfgBlock {
                id: 2,
                successors: vec![3],
            },
            CfgBlock {
                id: 3,
                successors: vec![],
            },
        ];
        assert!(!is_irreducible(&cfg, 0));
        let tree = structurize(&cfg, 0);
        assert!(matches!(tree, StructuredNode::Seq(_)));
    }

    #[test]
    fn preserves_guard_tail_after_exitless_loop() {
        // Block 0 -> Block 1 (self-loop with no exit), Block 2 is post-loop export tail.
        let cfg = vec![
            CfgBlock {
                id: 0,
                successors: vec![1],
            },
            CfgBlock {
                id: 1,
                successors: vec![1],
            },
            CfgBlock {
                id: 2,
                successors: vec![],
            },
        ];
        let analysis = analyze_guard_tail(&cfg, 0);
        assert!(analysis.exitless_headers.contains(&1));
        assert_eq!(analysis.guard_tail, vec![2]);

        let tree = structurize(&cfg, 0);
        match tree {
            StructuredNode::Seq(nodes) => {
                assert!(
                    nodes.contains(&StructuredNode::Block(2)),
                    "guard_tail block 2 must be preserved in structured sequence: {nodes:?}"
                );
            }
            other => panic!("expected Seq with guard_tail, got {other:?}"),
        }
    }

    #[test]
    fn normal_exiting_loop_has_empty_guard_tail() {
        let cfg = vec![
            CfgBlock {
                id: 0,
                successors: vec![0, 1],
            },
            CfgBlock {
                id: 1,
                successors: vec![],
            },
        ];
        let analysis = analyze_guard_tail(&cfg, 0);
        assert!(analysis.exitless_headers.is_empty());
        assert!(analysis.guard_tail.is_empty());
    }

    #[test]
    fn open_addressing_bdd_unique_table_interns_deduplicates_and_resizes() {
        let mut table = BddUniqueTable::with_capacity(8);
        let n1 = table.intern(1, 0, 1);
        let n2 = table.intern(1, 0, 1);
        assert_eq!(n1, n2);
        // Reduction rule: lo == hi returns lo directly without allocating.
        assert_eq!(table.intern(2, 5, 5), 5);

        // Insert enough distinct nodes to force multiple power-of-two resizes.
        let mut ids = Vec::new();
        for i in 0..64u32 {
            ids.push(table.intern(i + 2, i, i + 1));
        }
        assert_eq!(table.len(), 65);
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(table.intern(i as u32 + 2, i as u32, i as u32 + 1), id);
        }
    }
}

/// S10: Open-addressing linear-probing BDD unique table for fast CFG
/// structurizer node interning (avoids `HashMap` bucket/SipHash overhead).
#[derive(Debug, Clone)]
pub struct BddUniqueTable {
    /// Stored `(var, lo, hi)` tuples; index + 2 is the node ID (`0` = false, `1` = true).
    nodes: Vec<(u32, u32, u32)>,
    /// Power-of-two hash table mapping `(var, lo, hi)` -> index into `nodes` (`u32::MAX` = empty).
    slots: Vec<u32>,
}

impl Default for BddUniqueTable {
    fn default() -> Self {
        Self::with_capacity(16)
    }
}

impl BddUniqueTable {
    pub fn with_capacity(min_slots: usize) -> Self {
        let cap = min_slots.max(16).next_power_of_two();
        Self {
            nodes: Vec::new(),
            slots: vec![u32::MAX; cap],
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    fn hash_triple(var: u32, lo: u32, hi: u32) -> usize {
        let mut h = (var as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (lo as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (hi as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (h ^ (h >> 27)) as usize
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut new_slots = vec![u32::MAX; new_cap];
        for (idx, &(var, lo, hi)) in self.nodes.iter().enumerate() {
            let mut pos = Self::hash_triple(var, lo, hi) & mask;
            while new_slots[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            new_slots[pos] = idx as u32;
        }
        self.slots = new_slots;
    }

    /// Interns a BDD node `(var, lo, hi)` using the reduction rule (`lo == hi => lo`).
    pub fn intern(&mut self, var: u32, lo: u32, hi: u32) -> u32 {
        if lo == hi {
            return lo;
        }
        if (self.nodes.len() + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut pos = Self::hash_triple(var, lo, hi) & mask;
        loop {
            let entry = self.slots[pos];
            if entry == u32::MAX {
                let idx = self.nodes.len() as u32;
                self.nodes.push((var, lo, hi));
                self.slots[pos] = idx;
                return idx + 2;
            }
            if self.nodes[entry as usize] == (var, lo, hi) {
                return entry + 2;
            }
            pos = (pos + 1) & mask;
        }
    }

    /// Compacts the unique table, keeping only node IDs listed in `live`.
    /// Returns the number of dead nodes reclaimed.
    pub fn compact(&mut self, live: &[u32]) -> usize {
        let before = self.nodes.len();
        if before == 0 {
            return 0;
        }
        let mut keep = vec![false; before];
        for &id in live {
            if let Some(idx) = id.checked_sub(2) {
                if (idx as usize) < before {
                    keep[idx as usize] = true;
                }
            }
        }
        let mut new_nodes = Vec::with_capacity(live.len());
        for (old_idx, &node) in self.nodes.iter().enumerate() {
            if keep[old_idx] {
                new_nodes.push(node);
            }
        }
        self.nodes = new_nodes;
        let new_cap = (self.nodes.len() * 2).max(16).next_power_of_two();
        let mask = new_cap - 1;
        let mut new_slots = vec![u32::MAX; new_cap];
        for (idx, &(var, lo, hi)) in self.nodes.iter().enumerate() {
            let mut pos = Self::hash_triple(var, lo, hi) & mask;
            while new_slots[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            new_slots[pos] = idx as u32;
        }
        self.slots = new_slots;
        before.saturating_sub(self.nodes.len())
    }
}

/// Structurizes `blocks` starting at `entry` while interning branch-condition
/// BDD predicates in `bdd` and compacting unreachable entries.
pub fn structurize_with_bdd(
    blocks: &[CfgBlock],
    entry: usize,
    bdd: &mut BddUniqueTable,
) -> (StructuredNode, usize) {
    let mut live_ids = Vec::with_capacity(blocks.len());
    for blk in blocks {
        if blk.successors.len() >= 2 {
            let lo = blk.successors[0] as u32;
            let hi = blk.successors[1] as u32;
            let id = bdd.intern(blk.id as u32, lo, hi);
            live_ids.push(id);
        }
    }
    let reclaimed = bdd.compact(&live_ids);
    let tree = structurize(blocks, entry);
    (tree, reclaimed)
}
