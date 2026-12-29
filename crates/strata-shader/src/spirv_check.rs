//! In-repo structural SPIR-V validator.
//!
//! `spirv-val` is the authority, but it is not always on `PATH` (CI images,
//! developer machines), so translator tests would silently stop validating
//! anything. This module implements the subset of the SPIR-V validation rules
//! that matter for translator output, with no external dependency:
//!
//! * header, word counts, id bound, single-assignment of result ids;
//! * logical module layout (capabilities, memory model, entry points, debug,
//!   annotations, types/globals, functions) and function/block framing;
//! * ids defined before use (forward references only where the spec allows
//!   them), result types that really are types, and SSA dominance of every
//!   use (including OpPhi edges) over a computed dominator tree;
//! * exactly one terminator per block, merge instructions placed directly
//!   before their branch, branch targets that exist, OpPhi parents that match
//!   the CFG predecessors, structured-merge dominance;
//! * type agreement for the arithmetic / logic / compare / select / load /
//!   store / variable / access-chain families;
//! * capability coverage for the widths and storage classes actually used,
//!   entry point shape and required execution modes.
//!
//! Unknown opcodes fail closed: add them to [`layout`] rather than skipping.

use std::collections::{HashMap, HashSet};

const MAGIC: u32 = 0x0723_0203;
const MAX_ERRORS: usize = 32;

/// Summary of a module that passed validation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    pub instructions: usize,
    pub functions: usize,
    pub blocks: usize,
    pub entry_points: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Undefined,
    Type,
    Value,
    Label,
    Function,
    Other,
}

#[derive(Clone, Copy, Debug)]
struct Def {
    kind: Kind,
    /// Type id of a value (0 when not applicable).
    ty: u32,
    /// Function-local block index, or `u32::MAX` for module scope.
    block: u32,
    /// Instruction ordinal within the function (for same-block ordering).
    pos: u32,
    global: bool,
}

const UNDEF: Def = Def {
    kind: Kind::Undefined,
    ty: 0,
    block: u32::MAX,
    pos: 0,
    global: true,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    Void,
    Bool,
    Int { width: u32 },
    Float { width: u32 },
    Vector { elem: u32, count: u32 },
    Pointer { class: u32, pointee: u32 },
    Function,
    RayQuery,
    AccelerationStructure,
    Other,
}

struct Inst<'a> {
    op: u32,
    ops: &'a [u32],
    /// Word offset into the module (for diagnostics).
    at: usize,
}

/// Operand layout: `t` result type, `r` result id, `i` id that must already be
/// defined, `f` id that may be a forward reference, `l` literal word, `s`
/// nul-terminated string, `M` image operands (mask + per-bit ids). After `*`
/// the remaining characters repeat cyclically over the remaining words.
fn layout(op: u32) -> Option<&'static str> {
    Some(match op {
        0 => "",
        1 => "tr",
        5 => "fs",
        6 => "fls",
        7 => "rs",
        2..=4 | 8 | 317 | 330 => "*l", // debug / source info: not interpreted
        10 => "s",
        11 => "rs",
        12 => "tril*i",
        14 => "ll",
        15 => "lfs*f",
        16 => "fl*l",
        17 => "l",
        19 | 20 | 26 | 5341 | 4472 => "r",
        21 => "rll",
        22 => "rl*l",
        23 | 24 => "ril",
        25 => "rillllll*l",
        27 | 29 => "ri",
        28 => "rii",
        30 => "r*i",
        31 => "rs",
        32 => "rli",
        33 => "ri*i",
        39 => "fl",
        41 | 42 | 46 | 48 | 49 => "tr",
        43 | 50 => "tr*l",
        44 | 51 => "tr*i",
        45 => "trlll",
        52 => "trl*i",
        54 => "trli",
        55 => "tr",
        56 | 252 | 253 | 255 | 218 | 219 | 5380 => "",
        57 => "trf*i",
        59 => "trl*i",
        60 => "triii",
        61 => "tri*l",
        62 | 63 => "ii*l",
        65..=68 => "tri*i",
        71 => "fl*l",
        72 => "fll*l",
        73 => "r",
        77 => "trii",
        78 => "triii",
        79 => "triil*l",
        80 => "tr*i",
        81 => "tril*l",
        82 => "triil*l",
        83 | 84 => "tri",
        86 => "trii",
        87 | 88 | 91 | 92 | 95 | 98 => "triiM",
        89 | 90 | 93 | 94 | 96 | 97 => "triiiM",
        99 => "iiiM",
        100 | 102 | 104 | 106 | 107 | 101 => "tri",
        103 | 105 => "trii",
        109..=121 | 124 | 126 | 127 => "tri",
        128..=148 => "trii",
        149..=152 => "trii",
        154..=159 | 168 | 200 | 204 | 205 => "tri",
        164..=167 | 170..=199 => "trii",
        169 => "triii",
        201 => "triiii",
        202 | 203 => "triii",
        224 => "iii",
        225 => "ii",
        227 => "triii",
        228 => "iiii",
        229 | 234..=242 => "triiii",
        230 => "triiiiii",
        232 | 233 => "triii",
        245 => "tr*ff",
        246 => "ffl*l",
        247 => "fl",
        248 => "r",
        249 => "f",
        250 => "iff*l",
        251 => "if*lf",
        254 => "i",
        333 => "tri",
        334..=336 | 338..=340 | 343 | 344 => "trii",
        337 | 341 | 345..=348 | 365 | 366 => "triii",
        342 => "trili",
        349..=361 => "trili*i",
        4447 | 5056 => "tri",
        // Ray tracing / ray query (SPV_KHR_ray_tracing, SPV_KHR_ray_query).
        4445 => "iiiiiiiiiii",
        4446 => "ii",
        4448 | 4449 => "",
        4473 => "iiiiiiii",
        4474 | 4476 => "i",
        4475 => "ii",
        4477 => "tri",
        4479 | 6018..=6025 | 6027 | 6028 | 6031 | 6032 => "trii",
        6016 | 6017 | 6026 | 6029 | 6030 => "tri",
        5294 => "iii*i",
        // SPV_KHR_cooperative_matrix
        4456 => "riiiii",
        4457 => "triii*l",
        4458 => "iiii*l",
        4459 => "triii*l",
        5295 => "ii",
        _ => return None,
    })
}

fn section_rank(op: u32) -> Option<u8> {
    Some(match op {
        0 | 8 | 317 => return None, // Nop / Line / NoLine may appear anywhere
        17 => 0,
        10 => 1,
        11 => 2,
        14 => 3,
        15 => 4,
        16 | 331 => 5,
        2..=7 | 330 => 6,
        71..=75 | 5632 | 5633 => 7,
        54..=56 => 9,
        _ => 8,
    })
}

struct Checker<'a> {
    words: &'a [u32],
    bound: u32,
    errors: Vec<String>,
    defs: Vec<Def>,
    tys: HashMap<u32, Ty>,
    caps: HashSet<u32>,
    exts: HashSet<String>,
    forward: Vec<(u32, usize)>,
    entry_funcs: Vec<(u32, u32, usize)>, // function id, model, at
    exec_modes: HashMap<u32, Vec<u32>>,
    fn_types: HashMap<u32, (u32, Vec<u32>)>,
    func_ret: HashMap<u32, (u32, u32)>, // function id -> (return type, function type)
    report: Report,
    /// Set when the current instruction's operand list is too short to index.
    bad: bool,
}

struct Block {
    label: u32,
    first: usize,
    succs: Vec<u32>,
    terminated: bool,
    merge: Option<(u32, Option<u32>, usize)>, // merge, continue, at
    has_non_phi: bool,
    has_non_var: bool,
    prev_at: usize,
}

struct FuncState {
    id: u32,
    ret: u32,
    params: Vec<u32>,
    blocks: Vec<Block>,
    label_index: HashMap<u32, u32>,
    /// (use block, use pos, id, at, phi parent label)
    uses: Vec<(u32, u32, u32, usize, Option<u32>)>,
    phis: Vec<(u32, usize, Vec<(u32, u32)>)>, // block, at, (value, parent)
    next_pos: u32,
    last_at: usize,
}

impl<'a> Checker<'a> {
    fn err(&mut self, at: usize, msg: impl Into<String>) {
        if self.errors.len() < MAX_ERRORS {
            self.errors.push(format!("word {at}: {}", msg.into()));
        }
    }

    fn ty_of(&self, id: u32) -> Option<Ty> {
        self.tys.get(&id).copied()
    }

    fn value_ty(&self, id: u32) -> u32 {
        self.defs.get(id as usize).map_or(0, |d| d.ty)
    }

    fn scalar_of(&self, ty: u32) -> Option<Ty> {
        match self.ty_of(ty)? {
            Ty::Vector { elem, .. } => self.ty_of(elem),
            t => Some(t),
        }
    }

    fn lanes(&self, ty: u32) -> u32 {
        match self.ty_of(ty) {
            Some(Ty::Vector { count, .. }) => count,
            _ => 1,
        }
    }

    fn define(&mut self, id: u32, def: Def, at: usize) {
        if id == 0 || id >= self.bound {
            self.err(at, format!("result id {id} outside bound {}", self.bound));
            return;
        }
        if self.defs[id as usize].kind != Kind::Undefined {
            self.err(at, format!("id {id} defined twice"));
            return;
        }
        self.defs[id as usize] = def;
    }

    fn run(&mut self) {
        let words = self.words;
        let mut insts: Vec<Inst> = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xffff;
            if wc == 0 || i + wc > words.len() {
                self.err(i, format!("bad word count {wc} for opcode {op}"));
                return;
            }
            insts.push(Inst {
                op,
                ops: &words[i + 1..i + wc],
                at: i,
            });
            i += wc;
        }
        self.report.instructions = insts.len();

        let mut rank = 0u8;
        let mut func: Option<FuncState> = None;
        let mut memory_model = 0;
        for inst in &insts {
            let Some(pattern) = layout(inst.op) else {
                self.err(inst.at, format!("unknown/unsupported opcode {}", inst.op));
                return;
            };
            // Logical layout (function bodies are framed separately).
            if func.is_none() {
                if let Some(r) = section_rank(inst.op) {
                    if r < rank {
                        self.err(
                            inst.at,
                            format!("opcode {} is out of logical-layout order", inst.op),
                        );
                    } else {
                        rank = r;
                    }
                }
                if rank == 9 && inst.op != 54 && section_rank(inst.op).is_some() {
                    self.err(inst.at, format!("opcode {} between functions", inst.op));
                }
            }
            if inst.op == 14 {
                memory_model += 1;
            }
            self.bad = false;
            let (ty_id, res_id) = self.parse_operands(inst, pattern, func.as_mut());
            if !self.bad {
                self.after(inst, ty_id, res_id, &mut func);
            }
        }
        if func.is_some() {
            self.err(words.len(), "module ends inside a function");
        }
        if memory_model != 1 {
            self.err(
                0,
                format!("expected exactly one OpMemoryModel, found {memory_model}"),
            );
        }
        if !self.caps.contains(&1) && !self.caps.contains(&6) {
            self.err(0, "neither Shader nor Kernel capability declared");
        }
        for (id, at) in std::mem::take(&mut self.forward) {
            if id == 0 || id >= self.bound || self.defs[id as usize].kind == Kind::Undefined {
                self.err(at, format!("forward-referenced id {id} is never defined"));
            }
        }
        self.check_entry_points();
    }

    fn check_entry_points(&mut self) {
        let entries = std::mem::take(&mut self.entry_funcs);
        self.report.entry_points = entries.len();
        if entries.is_empty() {
            self.err(0, "module has no entry point");
        }
        for (f, model, at) in entries {
            if self.defs.get(f as usize).map(|d| d.kind) != Some(Kind::Function) {
                self.err(at, format!("entry point id {f} is not a function"));
                continue;
            }
            if let Some((ret, ft)) = self.func_ret.get(&f).copied() {
                if !matches!(self.ty_of(ret), Some(Ty::Void)) {
                    self.err(at, "entry point must return void");
                }
                if self.fn_types.get(&ft).is_some_and(|(_, p)| !p.is_empty()) {
                    self.err(at, "entry point must take no parameters");
                }
            }
            let modes = self.exec_modes.get(&f).cloned().unwrap_or_default();
            match model {
                5 if !modes.contains(&17) && !modes.contains(&38) => {
                    self.err(at, "GLCompute entry point lacks LocalSize/LocalSizeId")
                }
                4 if !modes.contains(&7) && !modes.contains(&8) => {
                    self.err(at, "Fragment entry point lacks an Origin execution mode")
                }
                _ => {}
            }
        }
    }

    /// Validates operand structure for one instruction. Returns (result type
    /// id, result id) when present.
    fn parse_operands(
        &mut self,
        inst: &Inst,
        pattern: &str,
        mut func: Option<&mut FuncState>,
    ) -> (u32, u32) {
        let at = inst.at;
        let (head, rep) = match pattern.split_once('*') {
            Some((h, r)) => (h, r),
            None => (pattern, ""),
        };
        let mut ty_id = 0;
        let mut res_id = 0;
        let ops = inst.ops;
        let mut idx = 0usize;
        let use_pos = func.as_ref().map_or(0, |f| f.next_pos);
        let use_block = func
            .as_ref()
            .map_or(u32::MAX, |f| f.blocks.len().saturating_sub(1) as u32);
        let phi = inst.op == 245;
        let mut phi_pairs: Vec<(u32, u32)> = Vec::new();
        let handle = |this: &mut Self,
                      func: &mut Option<&mut FuncState>,
                      c: char,
                      idx: &mut usize,
                      ty_id: &mut u32,
                      res_id: &mut u32|
         -> bool {
            if *idx >= ops.len() {
                this.err(
                    at,
                    format!("opcode {} is missing operand {}", inst.op, *idx),
                );
                this.bad = true;
                return false;
            }
            let w = ops[*idx];
            match c {
                't' => {
                    *ty_id = w;
                    if this.defs.get(w as usize).map(|d| d.kind) != Some(Kind::Type) {
                        this.err(at, format!("result type {w} is not a defined type"));
                    }
                }
                'r' => *res_id = w,
                'i' => {
                    this.use_id(w, at, func, use_block, use_pos, None);
                }
                'f' => {
                    if phi {
                        // Handled pairwise below.
                    } else {
                        this.forward.push((w, at));
                    }
                }
                'l' => {}
                's' => {
                    // Consume through the terminating nul word.
                    let mut j = *idx;
                    loop {
                        if j >= ops.len() {
                            this.err(at, "unterminated string operand");
                            this.bad = true;
                            *idx = ops.len();
                            return false;
                        }
                        let bytes = ops[j].to_le_bytes();
                        j += 1;
                        if bytes.contains(&0) {
                            break;
                        }
                    }
                    *idx = j;
                    return true;
                }
                _ => {}
            }
            *idx += 1;
            true
        };

        for c in head.chars() {
            if c == 'M' {
                self.image_operands(inst, &mut idx, &mut func, use_block, use_pos);
                continue;
            }
            if !handle(self, &mut func, c, &mut idx, &mut ty_id, &mut res_id) {
                return (ty_id, res_id);
            }
        }
        if !rep.is_empty() {
            let rep: Vec<char> = rep.chars().collect();
            let mut k = 0usize;
            while idx < ops.len() {
                let c = rep[k % rep.len()];
                if phi && c == 'f' {
                    // Phi operands come as (value, parent) pairs.
                    if k % 2 == 0 {
                        let value = ops[idx];
                        let parent = ops.get(idx + 1).copied().unwrap_or(0);
                        self.forward.push((value, at));
                        self.forward.push((parent, at));
                        phi_pairs.push((value, parent));
                    }
                    idx += 1;
                    k += 1;
                    continue;
                }
                if !handle(self, &mut func, c, &mut idx, &mut ty_id, &mut res_id) {
                    return (ty_id, res_id);
                }
                k += 1;
            }
            if phi && k % 2 != 0 {
                self.err(at, "OpPhi has an unpaired operand");
            }
            if !rep.is_empty() && matches!(rep.len(), 2) && inst.op == 251 && k % 2 != 0 {
                self.err(at, "OpSwitch has an unpaired case operand");
            }
        } else if idx < ops.len() && !matches!(inst.op, 2..=8 | 317 | 330) {
            self.err(
                at,
                format!(
                    "opcode {} has {} trailing operand words",
                    inst.op,
                    ops.len() - idx
                ),
            );
        }
        if phi {
            if let Some(f) = func.as_mut() {
                let block = f.blocks.len().saturating_sub(1) as u32;
                f.phis.push((block, at, phi_pairs));
            }
        }
        (ty_id, res_id)
    }

    fn image_operands(
        &mut self,
        inst: &Inst,
        idx: &mut usize,
        func: &mut Option<&mut FuncState>,
        use_block: u32,
        use_pos: u32,
    ) {
        let ops = inst.ops;
        if *idx >= ops.len() {
            return; // image operands are optional on some opcodes
        }
        let mask = ops[*idx];
        *idx += 1;
        // Bias, Lod, Grad(2), ConstOffset, Offset, ConstOffsets, Sample, MinLod.
        let mut need = 0;
        for (bit, n) in [
            (0x1, 1),
            (0x2, 1),
            (0x4, 2),
            (0x8, 1),
            (0x10, 1),
            (0x20, 1),
            (0x40, 1),
            (0x80, 1),
        ] {
            if mask & bit != 0 {
                need += n;
            }
        }
        if mask & !0xff != 0 {
            self.err(inst.at, format!("unsupported image operand mask {mask:#x}"));
        }
        for _ in 0..need {
            if *idx >= ops.len() {
                self.err(inst.at, "image operands truncated");
                return;
            }
            let w = ops[*idx];
            self.use_id(w, inst.at, func, use_block, use_pos, None);
            *idx += 1;
        }
        if *idx != ops.len() {
            self.err(inst.at, "trailing words after image operands");
            *idx = ops.len();
        }
    }

    fn use_id(
        &mut self,
        id: u32,
        at: usize,
        func: &mut Option<&mut FuncState>,
        block: u32,
        pos: u32,
        phi_parent: Option<u32>,
    ) {
        if id == 0 || id >= self.bound {
            self.err(at, format!("id {id} outside bound {}", self.bound));
            return;
        }
        let d = self.defs[id as usize];
        if d.kind == Kind::Undefined {
            self.err(at, format!("id {id} used before definition"));
            return;
        }
        if !d.global {
            if let Some(f) = func.as_mut() {
                f.uses.push((block, pos, id, at, phi_parent));
            }
        }
    }

    fn after(&mut self, inst: &Inst, ty_id: u32, res_id: u32, func: &mut Option<FuncState>) {
        let at = inst.at;
        let ops = inst.ops;
        let op = inst.op;
        match op {
            17 => {
                self.caps.insert(ops[0]);
            }
            10 => {
                let bytes: Vec<u8> = ops.iter().flat_map(|w| w.to_le_bytes()).collect();
                let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                self.exts
                    .insert(String::from_utf8_lossy(&bytes[..end]).into_owned());
            }
            14 => {
                if ops[0] == 5348 && !self.caps.contains(&5347) {
                    self.err(
                        at,
                        "PhysicalStorageBuffer64 addressing without PhysicalStorageBufferAddresses",
                    );
                }
            }
            15 => self.entry_funcs.push((ops[1], ops[0], at)),
            16 => {
                if ops.len() >= 2 {
                    self.exec_modes.entry(ops[0]).or_default().push(ops[1]);
                }
            }
            11 | 7 | 73 => {
                let def = Def {
                    kind: Kind::Other,
                    ty: 0,
                    block: u32::MAX,
                    pos: 0,
                    global: true,
                };
                self.define(res_id, def, at);
            }
            19..=33 | 5341 | 4456 | 4472 => self.define_type(inst, res_id),
            41..=52 | 1 if func.is_none() => {
                let def = Def {
                    kind: Kind::Value,
                    ty: ty_id,
                    block: u32::MAX,
                    pos: 0,
                    global: true,
                };
                self.define(res_id, def, at);
            }
            _ => {}
        }
        // Function framing.
        match op {
            54 => {
                if func.is_some() {
                    self.err(at, "nested OpFunction");
                    return;
                }
                let ft = ops.get(3).copied().unwrap_or(0);
                let ret = ops[0];
                match self.fn_types.get(&ft) {
                    None => self.err(at, "OpFunction type is not an OpTypeFunction"),
                    Some((r, _)) if *r != ret => self.err(
                        at,
                        "OpFunction result type differs from its function type return type",
                    ),
                    _ => {}
                }
                let def = Def {
                    kind: Kind::Function,
                    ty: ft,
                    block: u32::MAX,
                    pos: 0,
                    global: true,
                };
                self.define(res_id, def, at);
                self.func_ret.insert(res_id, (ret, ft));
                self.report.functions += 1;
                *func = Some(FuncState {
                    id: res_id,
                    ret,
                    params: Vec::new(),
                    blocks: Vec::new(),
                    label_index: HashMap::new(),
                    uses: Vec::new(),
                    phis: Vec::new(),
                    next_pos: 0,
                    last_at: 0,
                });
                return;
            }
            56 => {
                match func.take() {
                    Some(f) => self.finish_function(f, at),
                    None => self.err(at, "OpFunctionEnd outside a function"),
                }
                return;
            }
            _ => {}
        }
        let Some(f) = func.as_mut() else {
            // Module scope.
            if op == 59 {
                let class = ops[2];
                match self.ty_of(ty_id) {
                    Some(Ty::Pointer { class: c, .. }) if c == class => {}
                    _ => self.err(
                        at,
                        "global OpVariable result type is not a matching pointer",
                    ),
                }
                if class == 7 {
                    self.err(at, "Function-class variable outside a function");
                }
                let def = Def {
                    kind: Kind::Value,
                    ty: ty_id,
                    block: u32::MAX,
                    pos: 0,
                    global: true,
                };
                self.define(res_id, def, at);
            }
            return;
        };

        let pos = f.next_pos;
        f.next_pos += 1;
        if op == 55 {
            f.params.push(ty_id);
            let def = Def {
                kind: Kind::Value,
                ty: ty_id,
                block: 0,
                pos: 0,
                global: false,
            };
            if !f.blocks.is_empty() {
                self.err(at, "OpFunctionParameter after the first block");
            }
            self.define(res_id, def, at);
            return;
        }
        if op == 248 {
            // New block.
            if f.blocks.last().is_some_and(|b| !b.terminated) {
                self.err(at, "OpLabel while the previous block has no terminator");
            }
            let index = f.blocks.len() as u32;
            f.label_index.insert(res_id, index);
            f.blocks.push(Block {
                label: res_id,
                first: at,
                succs: Vec::new(),
                terminated: false,
                merge: None,
                has_non_phi: false,
                has_non_var: false,
                prev_at: 0,
            });
            let def = Def {
                kind: Kind::Label,
                ty: 0,
                block: index,
                pos,
                global: false,
            };
            f.last_at = at;
            self.define(res_id, def, at);
            return;
        }
        if op == 0 || op == 8 || op == 317 {
            return;
        }
        let prev_at = std::mem::replace(&mut f.last_at, at);
        let Some(block_index) = f.blocks.len().checked_sub(1) else {
            self.err(at, format!("opcode {op} before the first OpLabel"));
            return;
        };
        let (terminated, has_non_phi, has_non_var) = {
            let b = &f.blocks[block_index];
            (b.terminated, b.has_non_phi, b.has_non_var)
        };
        if terminated {
            self.err(at, format!("opcode {op} after the block terminator"));
            return;
        }
        if op == 245 {
            if has_non_phi {
                self.err(at, "OpPhi after a non-phi instruction");
            }
        } else {
            f.blocks[block_index].has_non_phi = true;
        }
        if op == 59 {
            if block_index != 0 || has_non_var {
                self.err(at, "Function-class OpVariable must open the entry block");
            }
            if ops[2] != 7 {
                self.err(at, "non-Function OpVariable inside a function body");
            }
        } else if op != 245 {
            f.blocks[block_index].has_non_var = true;
        }
        match op {
            246 | 247 => {
                let cont = (op == 246).then(|| ops[1]);
                f.blocks[block_index].merge = Some((ops[0], cont, at));
            }
            249..=251 => {
                let succs: Vec<u32> = match op {
                    249 => vec![ops[0]],
                    250 => vec![ops[1], ops[2]],
                    _ => {
                        let mut s = vec![ops[1]];
                        s.extend(ops[2..].chunks(2).filter_map(|c| c.get(1).copied()));
                        s
                    }
                };
                let b = &mut f.blocks[block_index];
                b.succs = succs;
                b.terminated = true;
                b.prev_at = prev_at;
            }
            252..=255 => f.blocks[block_index].terminated = true,
            _ => {}
        }
        if op == 253 && !matches!(self.ty_of(f.ret), Some(Ty::Void)) {
            self.err(at, "OpReturn in a non-void function");
        }
        if op == 254 {
            let vt = self.value_ty(ops[0]);
            if vt != f.ret {
                self.err(
                    at,
                    "OpReturnValue type differs from the function return type",
                );
            }
        }
        if op == 250 {
            self.expect_bool(self.value_ty(ops[0]), at, "OpBranchConditional condition");
        }
        if op == 251 {
            if !matches!(self.scalar_of(self.value_ty(ops[0])), Some(Ty::Int { .. })) {
                self.err(at, "OpSwitch selector is not an integer");
            }
        }
        // Result definition and type rules for value-producing opcodes.
        if res_id != 0 && op != 245 {
            let def = Def {
                kind: Kind::Value,
                ty: ty_id,
                block: block_index as u32,
                pos,
                global: false,
            };
            self.define(res_id, def, at);
        } else if op == 245 {
            let def = Def {
                kind: Kind::Value,
                ty: ty_id,
                block: block_index as u32,
                pos,
                global: false,
            };
            self.define(res_id, def, at);
            for pair in ops[2..].chunks(2) {
                if pair.len() == 2
                    && self.value_ty_forward(pair[0]) != 0
                    && self.value_ty_forward(pair[0]) != ty_id
                {
                    self.err(at, "OpPhi operand type differs from the result type");
                }
            }
        }
        self.type_rules(inst, ty_id, res_id, f.id);
    }

    fn value_ty_forward(&self, id: u32) -> u32 {
        // Phi operands may be forward references; unknown types return 0.
        self.defs.get(id as usize).map_or(0, |d| d.ty)
    }

    fn expect_bool(&mut self, ty: u32, at: usize, what: &str) {
        if !matches!(self.scalar_of(ty), Some(Ty::Bool)) {
            self.err(at, format!("{what} is not a boolean"));
        }
    }

    fn define_type(&mut self, inst: &Inst, id: u32) {
        let ops = inst.ops;
        let at = inst.at;
        let ty = match inst.op {
            19 => Ty::Void,
            20 => Ty::Bool,
            21 => {
                match ops[1] {
                    8 if !self.caps.contains(&39) => self.err(at, "8-bit integer without Int8"),
                    16 if !self.caps.contains(&22) => self.err(at, "16-bit integer without Int16"),
                    64 if !self.caps.contains(&11) => self.err(at, "64-bit integer without Int64"),
                    8 | 16 | 32 | 64 => {}
                    w => self.err(at, format!("unsupported integer width {w}")),
                }
                Ty::Int { width: ops[1] }
            }
            22 => {
                match ops[1] {
                    16 if !self.caps.contains(&9) => self.err(at, "16-bit float without Float16"),
                    64 if !self.caps.contains(&10) => self.err(at, "64-bit float without Float64"),
                    16 | 32 | 64 => {}
                    w => self.err(at, format!("unsupported float width {w}")),
                }
                Ty::Float { width: ops[1] }
            }
            23 => {
                let elem_ok = matches!(
                    self.ty_of(ops[1]),
                    Some(Ty::Bool | Ty::Int { .. } | Ty::Float { .. })
                );
                if !elem_ok {
                    self.err(
                        at,
                        "OpTypeVector component is not a scalar numeric/bool type",
                    );
                }
                if !(2..=4).contains(&ops[2]) && !self.caps.contains(&63) {
                    self.err(at, "vector component count outside 2..=4");
                }
                Ty::Vector {
                    elem: ops[1],
                    count: ops[2],
                }
            }
            32 => {
                if ops[1] == 5349 && !self.caps.contains(&5347) {
                    self.err(
                        at,
                        "PhysicalStorageBuffer pointer without PhysicalStorageBufferAddresses",
                    );
                }
                Ty::Pointer {
                    class: ops[1],
                    pointee: ops[2],
                }
            }
            33 => {
                self.fn_types.insert(id, (ops[1], ops[2..].to_vec()));
                Ty::Function
            }
            4472 => {
                self.need_ray_support(at, "OpTypeRayQueryKHR", true, false);
                Ty::RayQuery
            }
            5341 => {
                self.need_ray_support(at, "OpTypeAccelerationStructureKHR", true, true);
                Ty::AccelerationStructure
            }
            _ => Ty::Other,
        };
        self.tys.insert(id, ty);
        let def = Def {
            kind: Kind::Type,
            ty: 0,
            block: u32::MAX,
            pos: 0,
            global: true,
        };
        self.define(id, def, at);
    }

    /// Capability + extension coverage for ray-query (`RayQueryKHR`) and
    /// ray-tracing (`RayTracingKHR`) constructs.
    fn need_ray_support(&mut self, at: usize, what: &str, rq_ok: bool, rt_ok: bool) {
        let has_rq = rq_ok && self.caps.contains(&4472);
        let has_rt = rt_ok && self.caps.contains(&4479);
        if !has_rq && !has_rt {
            let need = match (rq_ok, rt_ok) {
                (true, true) => "RayQueryKHR or RayTracingKHR",
                (true, false) => "RayQueryKHR",
                _ => "RayTracingKHR",
            };
            self.err(at, format!("{what} without the {need} capability"));
        } else if !((has_rq && self.exts.contains("SPV_KHR_ray_query"))
            || (has_rt && self.exts.contains("SPV_KHR_ray_tracing")))
        {
            self.err(at, format!("{what} without its SPV_KHR_ray_* extension"));
        }
    }

    fn expect_ray_query_ptr(&mut self, id: u32, at: usize, what: &str) {
        let ok = match self.ty_of(self.value_ty(id)) {
            Some(Ty::Pointer {
                class: 6 | 7,
                pointee,
            }) => {
                matches!(self.ty_of(pointee), Some(Ty::RayQuery))
            }
            _ => false,
        };
        if !ok {
            self.err(
                at,
                format!("{what} is not a Private/Function pointer to OpTypeRayQueryKHR"),
            );
        }
    }

    fn expect_ty(&mut self, ty: u32, at: usize, what: &str, ok: impl Fn(Ty, u32) -> bool) {
        let good = self.scalar_of(ty).is_some_and(|t| ok(t, self.lanes(ty)));
        if !good {
            self.err(at, format!("{what} has the wrong type"));
        }
    }

    /// Ray-query / ray-tracing instruction rules.
    fn ray_rules(&mut self, inst: &Inst, rt: u32) {
        let at = inst.at;
        let ops = inst.ops;
        let f32_ = |t: Ty, n: u32, want: u32| matches!(t, Ty::Float { width: 32 }) && n == want;
        let u32_ = |t: Ty| matches!(t, Ty::Int { width: 32 });
        match inst.op {
            4445 | 4446 | 4448 | 4449 => {
                self.need_ray_support(at, "ray-tracing instruction", false, true);
                if inst.op == 4445 {
                    if !matches!(
                        self.ty_of(self.value_ty(ops[0])),
                        Some(Ty::AccelerationStructure)
                    ) {
                        self.err(
                            at,
                            "OpTraceRayKHR acceleration structure operand has the wrong type",
                        );
                    }
                }
            }
            4447 => {
                self.need_ray_support(at, "OpConvertUToAccelerationStructureKHR", true, true);
                if !matches!(self.ty_of(rt), Some(Ty::AccelerationStructure)) {
                    self.err(at, "OpConvertUToAccelerationStructureKHR result is not an acceleration structure");
                }
            }
            4473 => {
                self.need_ray_support(at, "OpRayQueryInitializeKHR", true, false);
                self.expect_ray_query_ptr(ops[0], at, "ray query operand");
                if !matches!(
                    self.ty_of(self.value_ty(ops[1])),
                    Some(Ty::AccelerationStructure)
                ) {
                    self.err(
                        at,
                        "OpRayQueryInitializeKHR acceleration structure operand has the wrong type",
                    );
                }
                self.expect_ty(self.value_ty(ops[2]), at, "ray flags", |t, n| {
                    u32_(t) && n == 1
                });
                self.expect_ty(self.value_ty(ops[3]), at, "cull mask", |t, n| {
                    u32_(t) && n == 1
                });
                self.expect_ty(self.value_ty(ops[4]), at, "ray origin", |t, n| {
                    f32_(t, n, 3)
                });
                self.expect_ty(self.value_ty(ops[5]), at, "ray TMin", |t, n| f32_(t, n, 1));
                self.expect_ty(self.value_ty(ops[6]), at, "ray direction", |t, n| {
                    f32_(t, n, 3)
                });
                self.expect_ty(self.value_ty(ops[7]), at, "ray TMax", |t, n| f32_(t, n, 1));
            }
            4474 | 4476 => {
                self.need_ray_support(at, "ray query instruction", true, false);
                self.expect_ray_query_ptr(ops[0], at, "ray query operand");
            }
            4475 => {
                self.need_ray_support(at, "OpRayQueryGenerateIntersectionKHR", true, false);
                self.expect_ray_query_ptr(ops[0], at, "ray query operand");
                self.expect_ty(self.value_ty(ops[1]), at, "hit T", |t, n| f32_(t, n, 1));
            }
            4477 => {
                self.need_ray_support(at, "OpRayQueryProceedKHR", true, false);
                self.expect_ray_query_ptr(ops[2], at, "ray query operand");
                self.expect_ty(rt, at, "OpRayQueryProceedKHR result", |t, n| {
                    matches!(t, Ty::Bool) && n == 1
                });
            }
            4479 | 6016..=6032 => {
                self.need_ray_support(at, "ray query getter", true, false);
                self.expect_ray_query_ptr(ops[2], at, "ray query operand");
                if ops.len() > 3 {
                    self.expect_ty(
                        self.value_ty(ops[3]),
                        at,
                        "intersection selector",
                        |t, n| u32_(t) && n == 1,
                    );
                }
                match inst.op {
                    6016 | 6018 => self.expect_ty(rt, at, "result", |t, n| f32_(t, n, 1)),
                    4479 | 6017 | 6019..=6023 => {
                        self.expect_ty(rt, at, "result", |t, n| u32_(t) && n == 1)
                    }
                    6024 => self.expect_ty(rt, at, "result", |t, n| f32_(t, n, 2)),
                    6025 | 6026 => {
                        self.expect_ty(rt, at, "result", |t, n| matches!(t, Ty::Bool) && n == 1)
                    }
                    6027..=6030 => self.expect_ty(rt, at, "result", |t, n| f32_(t, n, 3)),
                    _ => {} // matrices: shape not modelled
                }
            }
            _ => {}
        }
    }

    fn type_rules(&mut self, inst: &Inst, rt: u32, _res: u32, _func: u32) {
        let at = inst.at;
        let ops = inst.ops;
        let op = inst.op;
        match op {
            4445..=4449 | 4473..=4479 | 6016..=6032 => self.ray_rules(inst, rt),
            // Same-type binary arithmetic / bitwise.
            128 | 130 | 132 | 134 | 135 | 137..=139 | 197..=199 => {
                self.expect_scalar(rt, at, "integer", |t| matches!(t, Ty::Int { .. }));
                self.same(rt, ops[2], at, "operand 1");
                self.same(rt, ops[3], at, "operand 2");
            }
            129 | 131 | 133 | 136 | 140 | 141 => {
                self.expect_scalar(rt, at, "float", |t| matches!(t, Ty::Float { .. }));
                self.same(rt, ops[2], at, "operand 1");
                self.same(rt, ops[3], at, "operand 2");
            }
            127 => {
                self.expect_scalar(rt, at, "float", |t| matches!(t, Ty::Float { .. }));
                self.same(rt, ops[2], at, "operand");
            }
            126 | 200 => {
                self.expect_scalar(rt, at, "integer", |t| matches!(t, Ty::Int { .. }));
                self.same(rt, ops[2], at, "operand");
            }
            194..=196 => {
                self.expect_scalar(rt, at, "integer", |t| matches!(t, Ty::Int { .. }));
                self.same(rt, ops[2], at, "shift base");
                let st = self.value_ty(ops[3]);
                if self.lanes(st) != self.lanes(rt)
                    || !matches!(self.scalar_of(st), Some(Ty::Int { .. }))
                {
                    self.err(at, "shift amount is not an integer of matching lane count");
                }
            }
            170..=191 => {
                self.expect_scalar(rt, at, "bool", |t| matches!(t, Ty::Bool));
                let a = self.value_ty(ops[2]);
                let b = self.value_ty(ops[3]);
                if a != b {
                    self.err(at, "comparison operands have different types");
                }
                if self.lanes(a) != self.lanes(rt) {
                    self.err(at, "comparison lane count differs from result");
                }
                let want_float = op >= 180;
                let ok = match self.scalar_of(a) {
                    Some(Ty::Float { .. }) => want_float,
                    Some(Ty::Int { .. }) => !want_float,
                    Some(Ty::Bool) | Some(Ty::Pointer { .. }) => false,
                    _ => false,
                };
                if !ok {
                    self.err(
                        at,
                        "comparison operand scalar kind does not suit the opcode",
                    );
                }
            }
            164..=167 => {
                self.expect_scalar(rt, at, "bool", |t| matches!(t, Ty::Bool));
                self.same(rt, ops[2], at, "operand 1");
                self.same(rt, ops[3], at, "operand 2");
            }
            168 => {
                self.expect_scalar(rt, at, "bool", |t| matches!(t, Ty::Bool));
                self.same(rt, ops[2], at, "operand");
            }
            154..=159 => {
                self.expect_scalar(rt, at, "bool", |t| matches!(t, Ty::Bool));
                if !matches!(
                    self.scalar_of(self.value_ty(ops[2])),
                    Some(Ty::Float { .. })
                ) {
                    self.err(at, "float classification operand is not a float");
                }
            }
            169 => {
                self.expect_bool(self.value_ty(ops[2]), at, "OpSelect condition");
                if self.lanes(self.value_ty(ops[2])) != self.lanes(rt)
                    && !matches!(self.ty_of(rt), Some(Ty::Other))
                {
                    self.err(at, "OpSelect condition lane count differs from result");
                }
                self.same(rt, ops[3], at, "object 1");
                self.same(rt, ops[4], at, "object 2");
            }
            61 => match self.ty_of(self.value_ty(ops[2])) {
                Some(Ty::Pointer { pointee, .. }) if pointee == rt => {}
                _ => self.err(at, "OpLoad pointer/result type mismatch"),
            },
            62 => match self.ty_of(self.value_ty(ops[0])) {
                Some(Ty::Pointer { pointee, .. }) if pointee == self.value_ty(ops[1]) => {}
                _ => self.err(at, "OpStore pointer/object type mismatch"),
            },
            59 => match self.ty_of(rt) {
                Some(Ty::Pointer { class, pointee }) if class == ops[2] => {
                    if let Some(&init) = ops.get(3) {
                        if self.value_ty(init) != pointee {
                            self.err(at, "OpVariable initializer type mismatch");
                        }
                    }
                }
                _ => self.err(at, "OpVariable result type is not a matching pointer"),
            },
            65..=67 => {
                let base = self.ty_of(self.value_ty(ops[2]));
                let res = self.ty_of(rt);
                match (base, res) {
                    (Some(Ty::Pointer { class: a, .. }), Some(Ty::Pointer { class: b, .. }))
                        if a == b => {}
                    _ => self.err(
                        at,
                        "access chain base/result are not pointers of one storage class",
                    ),
                }
            }
            124 => {
                let a = self.type_bits(self.value_ty(ops[2]));
                let b = self.type_bits(rt);
                if let (Some(a), Some(b)) = (a, b) {
                    if a != b {
                        self.err(at, "OpBitcast changes the bit width");
                    }
                }
            }
            227 | 229..=242 => {
                let ptr = self.ty_of(self.value_ty(ops[2]));
                if !matches!(ptr, Some(Ty::Pointer { .. })) {
                    self.err(at, "atomic pointer operand is not a pointer");
                }
                if matches!(self.ty_of(rt), Some(Ty::Int { width: 64 })) && !self.caps.contains(&12)
                {
                    self.err(at, "64-bit atomic without Int64Atomics");
                }
            }
            333..=366 if !self.caps.contains(&61) => {
                self.err(
                    at,
                    "group non-uniform operation without GroupNonUniform capability",
                );
            }
            _ => {}
        }
    }

    fn type_bits(&self, ty: u32) -> Option<u32> {
        match self.ty_of(ty)? {
            Ty::Int { width } | Ty::Float { width } => Some(width),
            Ty::Vector { elem, count } => match self.ty_of(elem)? {
                Ty::Int { width } | Ty::Float { width } => Some(width * count),
                _ => None,
            },
            _ => None,
        }
    }

    fn expect_scalar(&mut self, ty: u32, at: usize, what: &str, ok: impl Fn(Ty) -> bool) {
        match self.scalar_of(ty) {
            Some(t) if ok(t) => {}
            _ => self.err(at, format!("result type is not a {what} scalar/vector")),
        }
    }

    fn same(&mut self, expected: u32, operand: u32, at: usize, what: &str) {
        let have = self.value_ty(operand);
        if have != expected {
            self.err(
                at,
                format!("{what} (id {operand}) has type {have}, expected {expected}"),
            );
        }
    }

    fn finish_function(&mut self, f: FuncState, at: usize) {
        let n = f.blocks.len();
        self.report.blocks += n;
        if n == 0 {
            self.err(at, format!("function {} has no blocks", f.id));
            return;
        }
        if let Some(b) = f.blocks.last() {
            if !b.terminated {
                self.err(at, "last block has no terminator");
            }
        }
        // Parameters must match the function type.
        if let Some((_, ft)) = self.func_ret.get(&f.id).copied() {
            if let Some((_, want)) = self.fn_types.get(&ft) {
                if *want != f.params {
                    self.err(
                        at,
                        format!("function {} parameters differ from its function type", f.id),
                    );
                }
            }
        }
        // CFG edges.
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (bi, b) in f.blocks.iter().enumerate() {
            for &s in &b.succs {
                match f.label_index.get(&s) {
                    Some(&si) => {
                        if !succs[bi].contains(&(si as usize)) {
                            succs[bi].push(si as usize);
                            preds[si as usize].push(bi);
                        }
                    }
                    None => self.err(
                        b.first,
                        format!("branch target {s} is not a block of this function"),
                    ),
                }
            }
        }
        if !preds[0].is_empty() {
            self.err(f.blocks[0].first, "entry block is a branch target");
        }
        // Reachability + reverse post order.
        let mut order = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some((b, k)) = stack.pop() {
            if k < succs[b].len() {
                stack.push((b, k + 1));
                let s = succs[b][k];
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                order.push(b);
            }
        }
        order.reverse();
        let mut rpo = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            rpo[b] = i;
        }
        // Cooper-Harvey-Kennedy dominators.
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while rpo[x] > rpo[y] {
                                x = idom[x];
                            }
                            while rpo[y] > rpo[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let dominates = |a: usize, mut b: usize| -> bool {
            if idom[b] == usize::MAX {
                return true; // unreachable: no constraint
            }
            loop {
                if a == b {
                    return true;
                }
                if b == 0 {
                    return false;
                }
                b = idom[b];
            }
        };
        // Merge placement and structured-dominance.
        for (bi, b) in f.blocks.iter().enumerate() {
            let Some((merge, cont, mat)) = b.merge else {
                continue;
            };
            match f.label_index.get(&merge) {
                Some(&mi) => {
                    let mi = mi as usize;
                    if mi == bi {
                        self.err(mat, "merge block equals its header");
                    } else if idom[mi] != usize::MAX && !dominates(bi, mi) {
                        self.err(mat, "merge header does not dominate its merge block");
                    }
                }
                None => self.err(mat, "merge target is not a block of this function"),
            }
            if let Some(c) = cont {
                match f.label_index.get(&c) {
                    Some(&ci) if idom[ci as usize] != usize::MAX && !dominates(bi, ci as usize) => {
                        self.err(mat, "loop header does not dominate its continue target")
                    }
                    None => self.err(mat, "continue target is not a block of this function"),
                    _ => {}
                }
            }
            // The merge instruction must immediately precede the terminator.
            if b.terminated && b.prev_at != mat {
                self.err(
                    mat,
                    "merge instruction is not immediately before the terminator",
                );
            }
        }
        // SSA dominance of uses.
        for &(ub, upos, id, uat, parent) in &f.uses {
            let d = self.defs[id as usize];
            if d.kind == Kind::Label || d.global {
                continue;
            }
            let (use_block, use_pos) = match parent {
                Some(p) => match f.label_index.get(&p) {
                    Some(&pi) => (pi, u32::MAX),
                    None => continue,
                },
                None => (ub, upos),
            };
            let (db, ub) = (d.block as usize, use_block as usize);
            if db >= n || ub >= n {
                continue;
            }
            let ok = if db == ub {
                d.pos < use_pos
            } else {
                dominates(db, ub)
            };
            if !ok {
                self.err(uat, format!("id {id} does not dominate its use"));
            }
        }
        // OpPhi: operands match predecessors and dominate their edge.
        for (block, pat, pairs) in &f.phis {
            let b = *block as usize;
            if b >= n || idom[b] == usize::MAX {
                continue;
            }
            let want: HashSet<u32> = preds[b].iter().map(|&p| f.blocks[p].label).collect();
            let mut have = HashSet::new();
            for &(value, parent) in pairs {
                if !want.contains(&parent) {
                    if f.label_index.contains_key(&parent) {
                        // A parent that is not a predecessor is invalid unless unreachable.
                        let pi = f.label_index[&parent] as usize;
                        if idom[pi] != usize::MAX {
                            self.err(*pat, format!("OpPhi parent {parent} is not a predecessor"));
                        }
                    } else {
                        self.err(*pat, format!("OpPhi parent {parent} is not a block"));
                    }
                    continue;
                }
                if !have.insert(parent) {
                    self.err(*pat, format!("OpPhi lists parent {parent} twice"));
                }
                if let Some(d) = self.defs.get(value as usize).copied() {
                    if d.kind == Kind::Undefined {
                        continue;
                    }
                    if !d.global && d.kind != Kind::Label {
                        let pi = f.label_index[&parent] as usize;
                        let db = d.block as usize;
                        if db < n && idom[pi] != usize::MAX && !dominates(db, pi) {
                            self.err(
                                *pat,
                                format!("OpPhi value {value} does not dominate parent {parent}"),
                            );
                        }
                    }
                }
            }
            if have.len() != want.len() {
                self.err(*pat, "OpPhi does not cover every predecessor");
            }
        }
    }
}

/// Structurally validate a SPIR-V module. Returns a [`Report`] on success or
/// every violation found (capped) on failure.
pub fn validate(words: &[u32]) -> Result<Report, Vec<String>> {
    if words.len() < 5 {
        return Err(vec!["module shorter than the 5-word header".into()]);
    }
    let mut errors = Vec::new();
    if words[0] != MAGIC {
        errors.push(format!("bad magic {:#010x}", words[0]));
    }
    let (major, minor) = ((words[1] >> 16) & 0xff, (words[1] >> 8) & 0xff);
    if words[1] & 0xff00_00ff != 0 || major != 1 || minor > 6 {
        errors.push(format!("unsupported version word {:#010x}", words[1]));
    }
    if words[3] == 0 || words[3] > 0x0040_0000 {
        errors.push(format!("implausible id bound {}", words[3]));
    }
    if words[4] != 0 {
        errors.push("reserved schema word is non-zero".into());
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let bound = words[3];
    let mut c = Checker {
        words,
        bound,
        errors,
        defs: vec![UNDEF; bound as usize],
        tys: HashMap::new(),
        caps: HashSet::new(),
        exts: HashSet::new(),
        forward: Vec::new(),
        entry_funcs: Vec::new(),
        exec_modes: HashMap::new(),
        fn_types: HashMap::new(),
        func_ret: HashMap::new(),
        report: Report::default(),
        bad: false,
    };
    c.run();
    if c.errors.is_empty() {
        Ok(c.report)
    } else {
        Err(c.errors)
    }
}

/// Validate and render failures as one string, for use in `assert!`/`expect`.
pub fn check(words: &[u32]) -> Result<Report, String> {
    validate(words).map_err(|e| e.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(op: u32, ops: &[u32]) -> Vec<u32> {
        let mut v = vec![((ops.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(ops);
        v
    }

    fn name_words(s: &str) -> Vec<u32> {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        while b.len() % 4 != 0 {
            b.push(0);
        }
        b.chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Minimal valid compute module: void main() { }
    fn minimal(bound: u32, body: Vec<Vec<u32>>) -> Vec<u32> {
        let mut m = vec![MAGIC, 0x0001_0600, 0, bound, 0];
        let mut push = |v: Vec<u32>| m.extend(v);
        push(inst(17, &[1]));
        push(inst(14, &[0, 1]));
        let mut ep = vec![5, 1];
        ep.extend(name_words("main"));
        push(inst(15, &ep));
        push(inst(16, &[1, 17, 1, 1, 1]));
        push(inst(19, &[2]));
        push(inst(33, &[3, 2]));
        push(inst(54, &[2, 1, 0, 3]));
        push(inst(248, &[4]));
        for b in body {
            push(b);
        }
        push(inst(253, &[]));
        push(inst(56, &[]));
        m
    }

    #[test]
    fn accepts_minimal_module() {
        let m = minimal(5, vec![]);
        let r = validate(&m).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!((r.functions, r.blocks, r.entry_points), (1, 1, 1));
    }

    #[test]
    fn rejects_bad_header_and_truncation() {
        let mut m = minimal(5, vec![]);
        m[0] = 0;
        assert!(validate(&m).is_err());
        let mut m = minimal(5, vec![]);
        m.pop();
        assert!(validate(&m).is_err());
        assert!(validate(&[MAGIC]).is_err());
        let mut m = minimal(5, vec![]);
        m[3] = 4; // bound too small for id 4
        assert!(validate(&m).is_err());
    }

    #[test]
    fn rejects_use_before_def_and_double_def() {
        // IAdd of undefined ids 9/9 with bound 12.
        let m = minimal(12, vec![inst(128, &[5, 6, 9, 9])]);
        assert!(validate(&m).is_err());
        let m = minimal(12, vec![inst(248, &[4])]);
        assert!(validate(&m).is_err());
    }

    #[test]
    fn rejects_missing_terminator_and_dead_code() {
        let mut m = minimal(5, vec![]);
        // Replace OpReturn with OpNop: block never terminates.
        let ret = m.len() - 2;
        m[ret] = (1 << 16) | 0;
        assert!(validate(&m).is_err());
        // Instruction after the terminator.
        let mut m = minimal(5, vec![]);
        let at = m.len() - 1;
        m.splice(at..at, inst(1, &[2, 4]));
        assert!(validate(&m).is_err());
    }

    #[test]
    fn rejects_unknown_opcode_and_missing_capability() {
        let mut m = minimal(5, vec![]);
        let at = m.len() - 1;
        m.splice(at..at, inst(9999, &[]));
        assert!(validate(&m).is_err());
        // 64-bit int without Int64.
        let mut m = minimal(7, vec![]);
        let pos = find_op(&m, 19);
        m.splice(pos..pos, inst(21, &[5, 64, 0]));
        let e = validate(&m).unwrap_err();
        assert!(e.iter().any(|s| s.contains("Int64")), "{e:?}");
    }

    fn find_op(m: &[u32], op: u32) -> usize {
        let mut i = 5;
        while i < m.len() {
            if m[i] & 0xffff == op {
                return i;
            }
            i += (m[i] >> 16) as usize;
        }
        panic!("op {op} missing");
    }

    #[test]
    fn rejects_type_mismatch_and_bad_phi() {
        // ids: 5=int32 type, 6=float32 type, 7=const int, 8=const float, 9=iadd(float?)
        let mut m = vec![MAGIC, 0x0001_0600, 0, 12, 0];
        let mut push = |v: Vec<u32>| m.extend(v);
        push(inst(17, &[1]));
        push(inst(14, &[0, 1]));
        let mut ep = vec![5, 1];
        ep.extend(name_words("main"));
        push(inst(15, &ep));
        push(inst(16, &[1, 17, 1, 1, 1]));
        push(inst(19, &[2]));
        push(inst(33, &[3, 2]));
        push(inst(21, &[5, 32, 0]));
        push(inst(22, &[6, 32]));
        push(inst(43, &[5, 7, 1]));
        push(inst(43, &[6, 8, 0]));
        push(inst(54, &[2, 1, 0, 3]));
        push(inst(248, &[4]));
        push(inst(128, &[5, 9, 7, 8])); // IAdd int, int const, float const -> mismatch
        push(inst(253, &[]));
        push(inst(56, &[]));
        let e = validate(&m).unwrap_err();
        assert!(e.iter().any(|s| s.contains("expected")), "{e:?}");
    }

    #[test]
    fn dominance_and_phi_are_checked() {
        // entry -> a -> merge, entry -> b -> merge; phi must name a and b.
        let build = |phi_parents: [u32; 2], use_in_a_at_b: bool| {
            let mut m = vec![MAGIC, 0x0001_0600, 0, 20, 0];
            let mut push = |v: Vec<u32>| m.extend(v);
            push(inst(17, &[1]));
            push(inst(14, &[0, 1]));
            let mut ep = vec![5, 1];
            ep.extend(name_words("main"));
            push(inst(15, &ep));
            push(inst(16, &[1, 17, 1, 1, 1]));
            push(inst(19, &[2]));
            push(inst(33, &[3, 2]));
            push(inst(21, &[5, 32, 0]));
            push(inst(20, &[6]));
            push(inst(42, &[6, 7]));
            push(inst(43, &[5, 8, 1]));
            push(inst(54, &[2, 1, 0, 3]));
            push(inst(248, &[4])); // entry
            push(inst(247, &[12, 0]));
            push(inst(250, &[7, 10, 11]));
            push(inst(248, &[10])); // a
            push(inst(128, &[5, 13, 8, 8]));
            push(inst(249, &[12]));
            push(inst(248, &[11])); // b
            if use_in_a_at_b {
                push(inst(128, &[5, 14, 13, 8])); // 13 defined in a: does not dominate b
            } else {
                push(inst(128, &[5, 14, 8, 8]));
            }
            push(inst(249, &[12]));
            push(inst(248, &[12])); // merge
            push(inst(245, &[5, 15, 13, phi_parents[0], 14, phi_parents[1]]));
            push(inst(253, &[]));
            push(inst(56, &[]));
            m
        };
        let ok = build([10, 11], false);
        validate(&ok).unwrap_or_else(|e| panic!("{e:?}"));
        let bad_phi = build([10, 10], false);
        assert!(validate(&bad_phi).is_err());
        let bad_dom = build([10, 11], true);
        let e = validate(&bad_dom).unwrap_err();
        assert!(e.iter().any(|s| s.contains("dominate")), "{e:?}");
    }

    fn rq_body() -> Vec<Vec<u32>> {
        vec![
            inst(248, &[4]),
            inst(59, &[11, 17, 7]),
            inst(61, &[9, 18, 13]),
            inst(4473, &[17, 18, 14, 14, 16, 15, 16, 15]),
            inst(4477, &[8, 19, 17]),
            inst(6016, &[5, 20, 17]),
            inst(4479, &[7, 21, 17, 14]),
        ]
    }

    fn rq_module(caps: &[u32], exts: &[&str], body: Vec<Vec<u32>>) -> Vec<u32> {
        let mut m = vec![MAGIC, 0x0001_0600, 0, 24, 0];
        let mut push = |v: Vec<u32>| m.extend(v);
        for c in caps {
            push(inst(17, &[*c]));
        }
        for e in exts {
            push(inst(10, &name_words(e)));
        }
        push(inst(14, &[0, 1]));
        let mut ep = vec![5, 1];
        ep.extend(name_words("main"));
        push(inst(15, &ep));
        push(inst(16, &[1, 17, 1, 1, 1]));
        push(inst(19, &[2]));
        push(inst(33, &[3, 2]));
        push(inst(22, &[5, 32]));
        push(inst(23, &[6, 5, 3]));
        push(inst(21, &[7, 32, 0]));
        push(inst(20, &[8]));
        push(inst(5341, &[9]));
        push(inst(4472, &[10]));
        push(inst(32, &[11, 7, 10]));
        push(inst(32, &[12, 0, 9]));
        push(inst(59, &[12, 13, 0]));
        push(inst(43, &[7, 14, 0]));
        push(inst(43, &[5, 15, 0]));
        push(inst(44, &[6, 16, 15, 15, 15]));
        push(inst(54, &[2, 1, 0, 3]));
        for b in body {
            push(b);
        }
        push(inst(253, &[]));
        push(inst(56, &[]));
        m
    }

    const RQ: &[u32] = &[1, 4472];
    const RQ_EXT: &[&str] = &["SPV_KHR_ray_query"];

    #[test]
    fn accepts_ray_query_module() {
        let m = rq_module(RQ, RQ_EXT, rq_body());
        validate(&m).unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn ray_query_requires_capability_and_extension() {
        let e = validate(&rq_module(&[1], RQ_EXT, rq_body())).unwrap_err();
        assert!(e.iter().any(|s| s.contains("RayQueryKHR")), "{e:?}");
        let e = validate(&rq_module(RQ, &[], rq_body())).unwrap_err();
        assert!(e.iter().any(|s| s.contains("SPV_KHR_ray")), "{e:?}");
    }

    #[test]
    fn ray_query_operand_types_are_checked() {
        // Query operand that is a value, not a pointer to a ray query.
        let mut b = rq_body();
        b[4] = inst(4477, &[8, 19, 18]);
        let e = validate(&rq_module(RQ, RQ_EXT, b)).unwrap_err();
        assert!(
            e.iter().any(|s| s.contains("pointer to OpTypeRayQueryKHR")),
            "{e:?}"
        );
        // Proceed must produce bool.
        let mut b = rq_body();
        b[4] = inst(4477, &[7, 19, 17]);
        assert!(validate(&rq_module(RQ, RQ_EXT, b)).is_err());
        // Getter result of the wrong type (TMin is float).
        let mut b = rq_body();
        b[5] = inst(6016, &[7, 20, 17]);
        assert!(validate(&rq_module(RQ, RQ_EXT, b)).is_err());
        // Ray origin must be a 3-component float vector.
        let mut b = rq_body();
        b[3] = inst(4473, &[17, 18, 14, 14, 15, 15, 16, 15]);
        assert!(validate(&rq_module(RQ, RQ_EXT, b)).is_err());
        // Acceleration structure operand must be one.
        let mut b = rq_body();
        b[3] = inst(4473, &[17, 14, 14, 14, 16, 15, 16, 15]);
        assert!(validate(&rq_module(RQ, RQ_EXT, b)).is_err());
    }

    #[test]
    fn ray_tracing_ops_need_ray_tracing_and_unknown_ray_ops_fail_closed() {
        // OpIgnoreIntersectionKHR under only RayQueryKHR is rejected.
        let b = vec![inst(248, &[4]), inst(4448, &[])];
        let m = rq_module(RQ, RQ_EXT, b);
        // The extra OpReturn after the terminator also errors; either way it fails.
        assert!(validate(&m).is_err());
        // Unassigned opcode 4478 is unknown.
        let mut b = rq_body();
        b.push(inst(4478, &[17]));
        let e = validate(&rq_module(RQ, RQ_EXT, b)).unwrap_err();
        assert!(e.iter().any(|s| s.contains("unknown")), "{e:?}");
    }
}
