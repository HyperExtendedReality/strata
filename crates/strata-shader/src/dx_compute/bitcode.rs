//! Pure-Rust LLVM 3.7 bitcode reader and text IR disassembler for DXIL.
//!
//! Decodes LLVM 3.7 bitcode streams (`BC\xC0\xDE` or wrapped `0x0B17C0DE`) into
//! the textual LLVM IR subset consumed by `dx_compute::llvm`, removing the hard
//! runtime dependency on an external `dxc` binary.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::dxil::{DxilError, DxilStage};

const BITCODE_MAGIC: [u8; 4] = [b'B', b'C', 0xC0, 0xDE];
const WRAPPER_MAGIC: u32 = 0x0B17_C0DE;

const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const BAD_BC: DxilError = DxilError::InvalidProgram("malformed LLVM 3.7 bitcode");

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn bits_remaining(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    fn read_bits(&mut self, count: u32) -> Result<u64, DxilError> {
        let count = count as usize;
        if count > 64 || count > self.bits_remaining() {
            return Err(BAD_BC);
        }
        let mut out = 0u64;
        let mut read = 0usize;
        while read < count {
            let byte_idx = self.bit_pos / 8;
            let bit_off = self.bit_pos % 8;
            let take = (8 - bit_off).min(count - read);
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (self.data[byte_idx] >> bit_off) & mask;
            out |= u64::from(chunk) << read;
            self.bit_pos += take;
            read += take;
        }
        Ok(out)
    }

    fn read_vbr(&mut self, width: u32) -> Result<u64, DxilError> {
        if !(2..=32).contains(&width) {
            return Err(BAD_BC);
        }
        let data_bits = width - 1;
        let cont_bit = 1u64 << data_bits;
        let data_mask = cont_bit - 1;
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let piece = self.read_bits(width)?;
            if shift < 64 {
                result |= (piece & data_mask).wrapping_shl(shift);
            }
            if piece & cont_bit == 0 {
                return Ok(result);
            }
            shift = shift.checked_add(data_bits).ok_or(BAD_BC)?;
            if shift > 64 {
                return Err(BAD_BC);
            }
        }
    }

    fn align32(&mut self) -> Result<(), DxilError> {
        let rem = self.bit_pos % 32;
        if rem != 0 {
            let skip = 32 - rem;
            if skip > self.bits_remaining() {
                return Err(BAD_BC);
            }
            self.bit_pos += skip;
        }
        Ok(())
    }

    fn skip_words(&mut self, words: usize) -> Result<(), DxilError> {
        let bits = words.checked_mul(32).ok_or(BAD_BC)?;
        if bits > self.bits_remaining() {
            return Err(BAD_BC);
        }
        self.bit_pos += bits;
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array(Box<AbbrevOp>),
    Char6,
    Blob,
}

fn decode_char6(v: u64) -> u8 {
    match v as u8 {
        0..=25 => b'a' + (v as u8),
        26..=51 => b'A' + (v as u8 - 26),
        52..=61 => b'0' + (v as u8 - 52),
        62 => b'.',
        _ => b'_',
    }
}

fn read_abbrev_def(r: &mut BitReader<'_>) -> Result<Vec<AbbrevOp>, DxilError> {
    let num_ops = r.read_vbr(5)? as usize;
    let mut ops = Vec::with_capacity(num_ops);
    let mut i = 0;
    while i < num_ops {
        let is_lit = r.read_bits(1)?;
        if is_lit == 1 {
            ops.push(AbbrevOp::Literal(r.read_vbr(8)?));
        } else {
            let enc = r.read_bits(3)?;
            match enc {
                1 => ops.push(AbbrevOp::Fixed(r.read_vbr(5)? as u32)),
                2 => ops.push(AbbrevOp::Vbr(r.read_vbr(5)? as u32)),
                3 => {
                    // Array consumes the next operand as its element encoding.
                    i += 1;
                    if i >= num_ops {
                        return Err(BAD_BC);
                    }
                    let elem_is_lit = r.read_bits(1)?;
                    let elem = if elem_is_lit == 1 {
                        AbbrevOp::Literal(r.read_vbr(8)?)
                    } else {
                        match r.read_bits(3)? {
                            1 => AbbrevOp::Fixed(r.read_vbr(5)? as u32),
                            2 => AbbrevOp::Vbr(r.read_vbr(5)? as u32),
                            4 => AbbrevOp::Char6,
                            _ => return Err(BAD_BC),
                        }
                    };
                    ops.push(AbbrevOp::Array(Box::new(elem)));
                }
                4 => ops.push(AbbrevOp::Char6),
                5 => ops.push(AbbrevOp::Blob),
                _ => return Err(BAD_BC),
            }
        }
        i += 1;
    }
    Ok(ops)
}

fn read_abbrev_record(
    r: &mut BitReader<'_>,
    abbrev: &[AbbrevOp],
) -> Result<(u32, Vec<u64>), DxilError> {
    let mut vals = Vec::new();
    for op in abbrev {
        match op {
            AbbrevOp::Literal(v) => vals.push(*v),
            AbbrevOp::Fixed(w) => vals.push(r.read_bits(*w)?),
            AbbrevOp::Vbr(w) => vals.push(r.read_vbr(*w)?),
            AbbrevOp::Char6 => vals.push(u64::from(decode_char6(r.read_bits(6)?))),
            AbbrevOp::Array(elem) => {
                let len = r.read_vbr(6)? as usize;
                for _ in 0..len {
                    match elem.as_ref() {
                        AbbrevOp::Literal(v) => vals.push(*v),
                        AbbrevOp::Fixed(w) => vals.push(r.read_bits(*w)?),
                        AbbrevOp::Vbr(w) => vals.push(r.read_vbr(*w)?),
                        AbbrevOp::Char6 => vals.push(u64::from(decode_char6(r.read_bits(6)?))),
                        _ => return Err(BAD_BC),
                    }
                }
            }
            AbbrevOp::Blob => {
                let len = r.read_vbr(6)? as usize;
                r.align32()?;
                for _ in 0..len {
                    vals.push(r.read_bits(8)?);
                }
                r.align32()?;
            }
        }
    }
    let (&code, rest) = vals.split_first().ok_or(BAD_BC)?;
    Ok((code as u32, rest.to_vec()))
}

#[derive(Clone, Debug)]
enum LlvmTy {
    Void,
    Half,
    Float,
    Double,
    Label,
    Opaque,
    Int(u32),
    Pointer(usize, u32),
    Array(u64, usize),
    Vector(u64, usize),
    Struct(Option<String>, Vec<usize>),
    Function(usize, Vec<usize>),
    Metadata,
    Other,
}

impl LlvmTy {
    fn fmt_ty(&self, tys: &[LlvmTy]) -> String {
        match self {
            Self::Void => "void".into(),
            Self::Half => "half".into(),
            Self::Float => "float".into(),
            Self::Double => "double".into(),
            Self::Label => "label".into(),
            Self::Opaque => "opaque".into(),
            Self::Int(w) => format!("i{w}"),
            Self::Pointer(elem, addrspace) => {
                let inner = tys
                    .get(*elem)
                    .map_or_else(|| "i8".into(), |t| t.fmt_ty(tys));
                if *addrspace == 0 {
                    format!("{inner}*")
                } else {
                    format!("{inner} addrspace({addrspace})*")
                }
            }
            Self::Array(count, elem) => {
                let inner = tys
                    .get(*elem)
                    .map_or_else(|| "i8".into(), |t| t.fmt_ty(tys));
                format!("[{count} x {inner}]")
            }
            Self::Vector(count, elem) => {
                let inner = tys
                    .get(*elem)
                    .map_or_else(|| "i32".into(), |t| t.fmt_ty(tys));
                format!("<{count} x {inner}>")
            }
            Self::Struct(Some(name), _) => format!("%{name}"),
            Self::Struct(None, elems) => {
                let parts: Vec<_> = elems
                    .iter()
                    .map(|&e| tys.get(e).map_or_else(|| "i32".into(), |t| t.fmt_ty(tys)))
                    .collect();
                format!("{{ {} }}", parts.join(", "))
            }
            Self::Function(ret, params) => {
                let r = tys
                    .get(*ret)
                    .map_or_else(|| "void".into(), |t| t.fmt_ty(tys));
                let ps: Vec<_> = params
                    .iter()
                    .map(|&p| tys.get(p).map_or_else(|| "i32".into(), |t| t.fmt_ty(tys)))
                    .collect();
                format!("{r} ({})", ps.join(", "))
            }
            Self::Metadata => "metadata".into(),
            Self::Other => "i32".into(),
        }
    }
}

#[derive(Clone, Debug)]
enum MdItem {
    String(String),
    Value(usize, usize), // (ty_idx, val_id)
    Node(Vec<Option<usize>>),
}

#[derive(Clone, Debug)]
struct FunctionDecl {
    ty_idx: usize,
    is_proto: bool,
    val_id: usize,
}

#[derive(Clone, Debug)]
enum GlobalVal {
    Function(usize), // index into ModuleState::functions
    GlobalVar(usize),
    ConstInt(usize, i64),
    ConstFloat(usize, u32),
    ConstNull(usize),
    ConstUndef(usize),
}

struct ModuleState {
    types: Vec<LlvmTy>,
    pending_struct_name: Option<String>,
    functions: Vec<FunctionDecl>,
    globals: Vec<GlobalVal>,
    value_names: BTreeMap<usize, String>,
    metadata: Vec<MdItem>,
    named_metadata: BTreeMap<String, Vec<usize>>,
    pending_md_name: Option<String>,
    function_bodies: Vec<(usize, Vec<String>)>, // (func_val_id, formatted lines)
}

impl ModuleState {
    fn new() -> Self {
        Self {
            types: Vec::new(),
            pending_struct_name: None,
            functions: Vec::new(),
            globals: Vec::new(),
            value_names: BTreeMap::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            pending_md_name: None,
            function_bodies: Vec::new(),
        }
    }

    fn val_ty(&self, val_id: usize) -> usize {
        match self.globals.get(val_id) {
            Some(GlobalVal::Function(fi)) => self.functions[*fi].ty_idx,
            Some(GlobalVal::GlobalVar(t))
            | Some(GlobalVal::ConstInt(t, _))
            | Some(GlobalVal::ConstFloat(t, _))
            | Some(GlobalVal::ConstNull(t))
            | Some(GlobalVal::ConstUndef(t)) => *t,
            None => 0,
        }
    }

    fn format_value(&self, val_id: usize, local_names: &BTreeMap<usize, String>) -> String {
        if let Some(name) = local_names.get(&val_id) {
            return name.clone();
        }
        match self.globals.get(val_id) {
            Some(GlobalVal::Function(_)) => {
                let name = self
                    .value_names
                    .get(&val_id)
                    .cloned()
                    .unwrap_or_else(|| format!("fn_{val_id}"));
                format!("@{name}")
            }
            Some(GlobalVal::GlobalVar(_)) => {
                let name = self
                    .value_names
                    .get(&val_id)
                    .cloned()
                    .unwrap_or_else(|| format!("gv_{val_id}"));
                format!("@{name}")
            }
            Some(GlobalVal::ConstInt(ty_idx, v)) => {
                if matches!(self.types.get(*ty_idx), Some(LlvmTy::Int(1))) {
                    if *v == 0 {
                        "false".into()
                    } else {
                        "true".into()
                    }
                } else {
                    v.to_string()
                }
            }
            Some(GlobalVal::ConstFloat(_, bits)) => {
                let f = f32::from_bits(*bits);
                format!("0x{:016x}", f64::from(f).to_bits())
            }
            Some(GlobalVal::ConstNull(ty_idx)) => {
                if matches!(self.types.get(*ty_idx), Some(LlvmTy::Int(1))) {
                    "false".into()
                } else {
                    "0".into()
                }
            }
            Some(GlobalVal::ConstUndef(_)) => "undef".into(),
            None => format!("%v{val_id}"),
        }
    }
}

fn decode_signed_vbr(v: u64) -> i64 {
    if v & 1 == 0 {
        (v >> 1) as i64
    } else if v != 1 {
        -((v >> 1) as i64)
    } else {
        i64::MIN
    }
}

fn bytes_to_string(ops: &[u64]) -> String {
    let bytes: Vec<u8> = ops.iter().map(|&b| b as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Disassembles a raw or wrapped LLVM 3.7 bitcode slice into textual LLVM IR.
pub(crate) fn disassemble_bitcode(bitcode: &[u8], stage: DxilStage) -> Result<String, DxilError> {
    let raw = if bitcode.starts_with(&WRAPPER_MAGIC.to_le_bytes()) {
        let header = bitcode.get(..20).ok_or(DxilError::BitcodeOutOfBounds)?;
        let offset = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
        bitcode
            .get(
                offset
                    ..offset
                        .checked_add(len)
                        .ok_or(DxilError::BitcodeOutOfBounds)?,
            )
            .ok_or(DxilError::BitcodeOutOfBounds)?
    } else {
        bitcode
    };
    if !raw.starts_with(&BITCODE_MAGIC) {
        return Err(DxilError::BadBitcodeMagic);
    }
    let mut r = BitReader::new(&raw[4..]);
    let mut blockinfo: BTreeMap<u32, Vec<Vec<AbbrevOp>>> = BTreeMap::new();
    let mut state = ModuleState::new();
    let mut next_def_fn_idx = 0usize;

    while r.bits_remaining() >= 2 {
        let id = r.read_bits(2)?;
        if id != 1 {
            break;
        }
        let block_id = r.read_vbr(8)? as u32;
        let abbrev_len = r.read_vbr(4)? as u32;
        r.align32()?;
        let block_words = r.read_bits(32)? as usize;
        if block_id == MODULE_BLOCK_ID {
            parse_module_block(
                &mut r,
                abbrev_len,
                &mut blockinfo,
                &mut state,
                &mut next_def_fn_idx,
            )?;
        } else {
            r.skip_words(block_words)?;
        }
    }

    emit_text_ir(&state, stage)
}

fn parse_module_block(
    r: &mut BitReader<'_>,
    abbrev_len: u32,
    blockinfo: &mut BTreeMap<u32, Vec<Vec<AbbrevOp>>>,
    state: &mut ModuleState,
    next_def_fn_idx: &mut usize,
) -> Result<(), DxilError> {
    let mut local_abbrevs: Vec<Vec<AbbrevOp>> =
        blockinfo.get(&MODULE_BLOCK_ID).cloned().unwrap_or_default();
    loop {
        let id = r.read_bits(abbrev_len)? as u32;
        match id {
            0 => {
                r.align32()?;
                return Ok(());
            }
            1 => {
                let sub_id = r.read_vbr(8)? as u32;
                let sub_abbrev = r.read_vbr(4)? as u32;
                r.align32()?;
                let sub_words = r.read_bits(32)? as usize;
                match sub_id {
                    BLOCKINFO_BLOCK_ID => parse_blockinfo(r, sub_abbrev, blockinfo)?,
                    TYPE_BLOCK_ID_NEW => parse_type_block(r, sub_abbrev, blockinfo, state)?,
                    CONSTANTS_BLOCK_ID => parse_constants_block(r, sub_abbrev, blockinfo, state)?,
                    VALUE_SYMTAB_BLOCK_ID => parse_symtab_block(r, sub_abbrev, blockinfo, state)?,
                    METADATA_BLOCK_ID => parse_metadata_block(r, sub_abbrev, blockinfo, state)?,
                    FUNCTION_BLOCK_ID => {
                        let fn_val_id = find_next_defined_fn(state, next_def_fn_idx);
                        parse_function_block(r, sub_abbrev, blockinfo, state, fn_val_id)?;
                    }
                    _ => r.skip_words(sub_words)?,
                }
            }
            2 => local_abbrevs.push(read_abbrev_def(r)?),
            3 => {
                let code = r.read_vbr(6)? as u32;
                let n = r.read_vbr(6)? as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(r.read_vbr(6)?);
                }
                handle_module_record(code, &ops, state);
            }
            _ => {
                let abbrev = local_abbrevs.get((id - 4) as usize).ok_or(BAD_BC)?;
                let (code, ops) = read_abbrev_record(r, abbrev)?;
                handle_module_record(code, &ops, state);
            }
        }
    }
}

fn find_next_defined_fn(state: &ModuleState, next_idx: &mut usize) -> usize {
    while *next_idx < state.functions.len() {
        let f = &state.functions[*next_idx];
        *next_idx += 1;
        if !f.is_proto {
            return f.val_id;
        }
    }
    0
}

fn handle_module_record(code: u32, ops: &[u64], state: &mut ModuleState) {
    match code {
        // MODULE_CODE_GLOBALVAR = 7: [pointer type, isconst, initid, ...]
        7 if !ops.is_empty() => {
            state.globals.push(GlobalVal::GlobalVar(ops[0] as usize));
        }
        // MODULE_CODE_FUNCTION = 8: [type, callingconv, isproto, linkage, ...]
        8 if ops.len() >= 3 => {
            let ty_idx = ops[0] as usize;
            let is_proto = ops[2] != 0;
            let val_id = state.globals.len();
            let fn_idx = state.functions.len();
            state.functions.push(FunctionDecl {
                ty_idx,
                is_proto,
                val_id,
            });
            state.globals.push(GlobalVal::Function(fn_idx));
        }
        // MODULE_CODE_ALIAS = 9: [alias type, aliasee val#, linkage, ...]
        9 if !ops.is_empty() => {
            state.globals.push(GlobalVal::GlobalVar(ops[0] as usize));
        }
        _ => {}
    }
}

fn parse_blockinfo(
    r: &mut BitReader<'_>,
    abbrev_len: u32,
    blockinfo: &mut BTreeMap<u32, Vec<Vec<AbbrevOp>>>,
) -> Result<(), DxilError> {
    let mut cur_bid = 0u32;
    loop {
        let id = r.read_bits(abbrev_len)? as u32;
        match id {
            0 => {
                r.align32()?;
                return Ok(());
            }
            2 => {
                let def = read_abbrev_def(r)?;
                blockinfo.entry(cur_bid).or_default().push(def);
            }
            3 => {
                let code = r.read_vbr(6)? as u32;
                let n = r.read_vbr(6)? as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(r.read_vbr(6)?);
                }
                if code == 1 && !ops.is_empty() {
                    cur_bid = ops[0] as u32;
                }
            }
            _ => return Err(BAD_BC),
        }
    }
}

fn parse_type_block(
    r: &mut BitReader<'_>,
    abbrev_len: u32,
    blockinfo: &BTreeMap<u32, Vec<Vec<AbbrevOp>>>,
    state: &mut ModuleState,
) -> Result<(), DxilError> {
    let mut local_abbrevs = blockinfo
        .get(&TYPE_BLOCK_ID_NEW)
        .cloned()
        .unwrap_or_default();
    loop {
        let id = r.read_bits(abbrev_len)? as u32;
        let (code, ops) = match id {
            0 => {
                r.align32()?;
                return Ok(());
            }
            2 => {
                local_abbrevs.push(read_abbrev_def(r)?);
                continue;
            }
            3 => {
                let code = r.read_vbr(6)? as u32;
                let n = r.read_vbr(6)? as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(r.read_vbr(6)?);
                }
                (code, ops)
            }
            _ => {
                let abbrev = local_abbrevs.get((id - 4) as usize).ok_or(BAD_BC)?;
                read_abbrev_record(r, abbrev)?
            }
        };
        match code {
            1 => {} // NUMENTRY
            2 => state.types.push(LlvmTy::Void),
            3 => state.types.push(LlvmTy::Float),
            4 => state.types.push(LlvmTy::Double),
            5 => state.types.push(LlvmTy::Label),
            6 => state.types.push(LlvmTy::Opaque),
            7 if !ops.is_empty() => state.types.push(LlvmTy::Int(ops[0] as u32)),
            8 if !ops.is_empty() => {
                let addrspace = ops.get(1).copied().unwrap_or(0) as u32;
                state
                    .types
                    .push(LlvmTy::Pointer(ops[0] as usize, addrspace));
            }
            10 => state.types.push(LlvmTy::Half),
            11 if ops.len() >= 2 => {
                state.types.push(LlvmTy::Array(ops[0], ops[1] as usize));
            }
            12 if ops.len() >= 2 => {
                state.types.push(LlvmTy::Vector(ops[0], ops[1] as usize));
            }
            16 => state.types.push(LlvmTy::Metadata),
            19 => state.pending_struct_name = Some(bytes_to_string(&ops)),
            18 | 20 => {
                let name = if code == 20 {
                    state.pending_struct_name.take()
                } else {
                    None
                };
                let elems = ops.iter().skip(1).map(|&v| v as usize).collect();
                state.types.push(LlvmTy::Struct(name, elems));
            }
            21 if ops.len() >= 2 => {
                let ret = ops[1] as usize;
                let params = ops.iter().skip(2).map(|&v| v as usize).collect();
                state.types.push(LlvmTy::Function(ret, params));
            }
            _ => state.types.push(LlvmTy::Other),
        }
    }
}

fn parse_constants_block(
    r: &mut BitReader<'_>,
    abbrev_len: u32,
    blockinfo: &BTreeMap<u32, Vec<Vec<AbbrevOp>>>,
    state: &mut ModuleState,
) -> Result<(), DxilError> {
    let mut local_abbrevs = blockinfo
        .get(&CONSTANTS_BLOCK_ID)
        .cloned()
        .unwrap_or_default();
    let mut cur_ty = 0usize;
    loop {
        let id = r.read_bits(abbrev_len)? as u32;
        let (code, ops) = match id {
            0 => {
                r.align32()?;
                return Ok(());
            }
            2 => {
                local_abbrevs.push(read_abbrev_def(r)?);
                continue;
            }
            3 => {
                let code = r.read_vbr(6)? as u32;
                let n = r.read_vbr(6)? as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(r.read_vbr(6)?);
                }
                (code, ops)
            }
            _ => {
                let abbrev = local_abbrevs.get((id - 4) as usize).ok_or(BAD_BC)?;
                read_abbrev_record(r, abbrev)?
            }
        };
        match code {
            1 if !ops.is_empty() => cur_ty = ops[0] as usize,
            2 => state.globals.push(GlobalVal::ConstNull(cur_ty)),
            3 => state.globals.push(GlobalVal::ConstUndef(cur_ty)),
            4 if !ops.is_empty() => state
                .globals
                .push(GlobalVal::ConstInt(cur_ty, decode_signed_vbr(ops[0]))),
            6 if !ops.is_empty() => state
                .globals
                .push(GlobalVal::ConstFloat(cur_ty, ops[0] as u32)),
            _ => state.globals.push(GlobalVal::ConstNull(cur_ty)),
        }
    }
}

fn parse_symtab_block(
    r: &mut BitReader<'_>,
    abbrev_len: u32,
    blockinfo: &BTreeMap<u32, Vec<Vec<AbbrevOp>>>,
    state: &mut ModuleState,
) -> Result<(), DxilError> {
    let mut local_abbrevs = blockinfo
        .get(&VALUE_SYMTAB_BLOCK_ID)
        .cloned()
        .unwrap_or_default();
    loop {
        let id = r.read_bits(abbrev_len)? as u32;
        let (code, ops) = match id {
            0 => {
                r.align32()?;
                return Ok(());
            }
            2 => {
                local_abbrevs.push(read_abbrev_def(r)?);
                continue;
            }
            3 => {
                let code = r.read_vbr(6)? as u32;
                let n = r.read_vbr(6)? as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(r.read_vbr(6)?);
                }
                (code, ops)
            }
            _ => {
                let abbrev = local_abbrevs.get((id - 4) as usize).ok_or(BAD_BC)?;
                read_abbrev_record(r, abbrev)?
            }
        };
        if code == 1 && ops.len() >= 2 {
            let val_id = ops[0] as usize;
            state.value_names.insert(val_id, bytes_to_string(&ops[1..]));
        }
    }
}

fn parse_metadata_block(
    r: &mut BitReader<'_>,
    abbrev_len: u32,
    blockinfo: &BTreeMap<u32, Vec<Vec<AbbrevOp>>>,
    state: &mut ModuleState,
) -> Result<(), DxilError> {
    let mut local_abbrevs = blockinfo
        .get(&METADATA_BLOCK_ID)
        .cloned()
        .unwrap_or_default();
    loop {
        let id = r.read_bits(abbrev_len)? as u32;
        let (code, ops) = match id {
            0 => {
                r.align32()?;
                return Ok(());
            }
            2 => {
                local_abbrevs.push(read_abbrev_def(r)?);
                continue;
            }
            3 => {
                let code = r.read_vbr(6)? as u32;
                let n = r.read_vbr(6)? as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(r.read_vbr(6)?);
                }
                (code, ops)
            }
            _ => {
                let abbrev = local_abbrevs.get((id - 4) as usize).ok_or(BAD_BC)?;
                read_abbrev_record(r, abbrev)?
            }
        };
        match code {
            1 => state.metadata.push(MdItem::String(bytes_to_string(&ops))),
            2 if ops.len() >= 2 => {
                state
                    .metadata
                    .push(MdItem::Value(ops[0] as usize, ops[1] as usize));
            }
            3 | 5 | 8 => {
                let refs = ops
                    .iter()
                    .map(|&v| if v == 0 { None } else { Some((v - 1) as usize) })
                    .collect();
                state.metadata.push(MdItem::Node(refs));
            }
            4 => state.pending_md_name = Some(bytes_to_string(&ops)),
            10 => {
                if let Some(name) = state.pending_md_name.take() {
                    let refs = ops.iter().map(|&v| v as usize).collect();
                    state.named_metadata.insert(name, refs);
                }
            }
            _ => {}
        }
    }
}

fn parse_local_constants_block(
    r: &mut BitReader<'_>,
    abbrev_len: u32,
    blockinfo: &BTreeMap<u32, Vec<Vec<AbbrevOp>>>,
    next_val: &mut usize,
    local_names: &mut BTreeMap<usize, String>,
    local_tys: &mut BTreeMap<usize, usize>,
) -> Result<(), DxilError> {
    let mut local_abbrevs = blockinfo
        .get(&CONSTANTS_BLOCK_ID)
        .cloned()
        .unwrap_or_default();
    let mut cur_ty = 0usize;
    loop {
        let id = r.read_bits(abbrev_len)? as u32;
        let (code, ops) = match id {
            0 => {
                r.align32()?;
                return Ok(());
            }
            2 => {
                local_abbrevs.push(read_abbrev_def(r)?);
                continue;
            }
            3 => {
                let code = r.read_vbr(6)? as u32;
                let n = r.read_vbr(6)? as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(r.read_vbr(6)?);
                }
                (code, ops)
            }
            _ => {
                let abbrev = local_abbrevs.get((id - 4) as usize).ok_or(BAD_BC)?;
                read_abbrev_record(r, abbrev)?
            }
        };
        match code {
            1 if !ops.is_empty() => cur_ty = ops[0] as usize,
            2 => {
                local_names.insert(*next_val, "0".into());
                local_tys.insert(*next_val, cur_ty);
                *next_val += 1;
            }
            3 => {
                local_names.insert(*next_val, "undef".into());
                local_tys.insert(*next_val, cur_ty);
                *next_val += 1;
            }
            4 if !ops.is_empty() => {
                local_names.insert(*next_val, decode_signed_vbr(ops[0]).to_string());
                local_tys.insert(*next_val, cur_ty);
                *next_val += 1;
            }
            6 if !ops.is_empty() => {
                let f = f32::from_bits(ops[0] as u32);
                local_names.insert(*next_val, format!("0x{:016x}", f64::from(f).to_bits()));
                local_tys.insert(*next_val, cur_ty);
                *next_val += 1;
            }
            _ => {
                local_names.insert(*next_val, "0".into());
                local_tys.insert(*next_val, cur_ty);
                *next_val += 1;
            }
        }
    }
}

fn bb_label(bb: u64) -> String {
    if bb == 0 {
        "entry".into()
    } else {
        format!("bb{bb}")
    }
}

fn parse_function_block(
    r: &mut BitReader<'_>,
    abbrev_len: u32,
    blockinfo: &BTreeMap<u32, Vec<Vec<AbbrevOp>>>,
    state: &mut ModuleState,
    fn_val_id: usize,
) -> Result<(), DxilError> {
    let mut local_abbrevs = blockinfo
        .get(&FUNCTION_BLOCK_ID)
        .cloned()
        .unwrap_or_default();
    let mut next_val = state.globals.len();
    let mut local_names: BTreeMap<usize, String> = BTreeMap::new();
    let mut local_tys: BTreeMap<usize, usize> = BTreeMap::new();
    let mut lines: Vec<String> = Vec::new();
    let mut bb_idx = 0usize;
    let mut bb_started = false;

    let ensure_bb = |lines: &mut Vec<String>, bb_idx: &mut usize, bb_started: &mut bool| {
        if !*bb_started {
            if *bb_idx == 0 {
                lines.push("entry:".into());
            } else {
                lines.push(format!("bb{}:", *bb_idx));
            }
            *bb_started = true;
        }
    };

    loop {
        let id = r.read_bits(abbrev_len)? as u32;
        let (code, ops) = match id {
            0 => {
                r.align32()?;
                break;
            }
            1 => {
                let sub_id = r.read_vbr(8)? as u32;
                let sub_abbrev = r.read_vbr(4)? as u32;
                r.align32()?;
                let sub_words = r.read_bits(32)? as usize;
                if sub_id == CONSTANTS_BLOCK_ID {
                    parse_local_constants_block(
                        r,
                        sub_abbrev,
                        blockinfo,
                        &mut next_val,
                        &mut local_names,
                        &mut local_tys,
                    )?;
                } else {
                    r.skip_words(sub_words)?;
                }
                continue;
            }
            2 => {
                local_abbrevs.push(read_abbrev_def(r)?);
                continue;
            }
            3 => {
                let code = r.read_vbr(6)? as u32;
                let n = r.read_vbr(6)? as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(r.read_vbr(6)?);
                }
                (code, ops)
            }
            _ => {
                let abbrev = local_abbrevs.get((id - 4) as usize).ok_or(BAD_BC)?;
                read_abbrev_record(r, abbrev)?
            }
        };

        let resolve_rel = |rel: u64, cur: usize| -> usize { cur.saturating_sub(rel as usize) };
        let val_ty_of = |vid: usize, local_tys: &BTreeMap<usize, usize>| -> usize {
            local_tys
                .get(&vid)
                .copied()
                .unwrap_or_else(|| state.val_ty(vid))
        };
        let fmt_ty = |ty_idx: usize| -> String {
            state
                .types
                .get(ty_idx)
                .map_or_else(|| "i32".into(), |t| t.fmt_ty(&state.types))
        };

        match code {
            1 => {} // DECLAREBLOCKS
            2 if ops.len() >= 3 => {
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let lhs_id = resolve_rel(ops[0], next_val);
                let rhs_id = resolve_rel(ops[1], next_val);
                let ty_idx = val_ty_of(lhs_id, &local_tys);
                let ty_str = fmt_ty(ty_idx);
                let is_float = ty_str == "float" || ty_str == "half" || ty_str == "double";
                let op_name = match (ops[2], is_float) {
                    (0, false) => "add",
                    (0, true) => "fadd",
                    (1, false) => "sub",
                    (1, true) => "fsub",
                    (2, false) => "mul",
                    (2, true) => "fmul",
                    (3, false) => "udiv",
                    (4, false) => "sdiv",
                    (4, true) => "fdiv",
                    (5, false) => "urem",
                    (6, false) => "srem",
                    (6, true) => "frem",
                    (7, _) => "shl",
                    (8, _) => "lshr",
                    (9, _) => "ashr",
                    (10, _) => "and",
                    (11, _) => "or",
                    (12, _) => "xor",
                    _ => "add",
                };
                let dst = format!("%v{next_val}");
                local_names.insert(next_val, dst.clone());
                local_tys.insert(next_val, ty_idx);
                next_val += 1;
                let lhs = state.format_value(lhs_id, &local_names);
                let rhs = state.format_value(rhs_id, &local_names);
                lines.push(format!("  {dst} = {op_name} {ty_str} {lhs}, {rhs}"));
            }
            3 if ops.len() >= 3 => {
                // FUNC_CODE_INST_CAST: [opval, destty, castopc]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let src_id = resolve_rel(ops[0], next_val);
                let src_ty_str = fmt_ty(val_ty_of(src_id, &local_tys));
                let dst_ty_idx = ops[1] as usize;
                let dst_ty_str = fmt_ty(dst_ty_idx);
                let cast_op = match ops[2] {
                    0 => "trunc",
                    1 => "zext",
                    2 => "sext",
                    3 => "fptoui",
                    4 => "fptosi",
                    5 => "uitofp",
                    6 => "sitofp",
                    7 => "fptrunc",
                    8 => "fpext",
                    9 => "ptrtoint",
                    10 => "inttoptr",
                    11 => "bitcast",
                    12 => "addrspacecast",
                    _ => "bitcast",
                };
                let src = state.format_value(src_id, &local_names);
                let dst = format!("%v{next_val}");
                local_names.insert(next_val, dst.clone());
                local_tys.insert(next_val, dst_ty_idx);
                next_val += 1;
                lines.push(format!(
                    "  {dst} = {cast_op} {src_ty_str} {src} to {dst_ty_str}"
                ));
            }
            5 | 29 if ops.len() >= 3 => {
                // FUNC_CODE_INST_SELECT (5) / FUNC_CODE_INST_VSELECT (29): [true, false, cond]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let t_id = resolve_rel(ops[0], next_val);
                let f_id = resolve_rel(ops[1], next_val);
                let c_id = resolve_rel(ops[2], next_val);
                let ty_idx = val_ty_of(t_id, &local_tys);
                let ty_str = fmt_ty(ty_idx);
                let t_val = state.format_value(t_id, &local_names);
                let f_val = state.format_value(f_id, &local_names);
                let c_val = state.format_value(c_id, &local_names);
                let dst = format!("%v{next_val}");
                local_names.insert(next_val, dst.clone());
                local_tys.insert(next_val, ty_idx);
                next_val += 1;
                lines.push(format!(
                    "  {dst} = select i1 {c_val}, {ty_str} {t_val}, {ty_str} {f_val}"
                ));
            }
            10 => {
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                lines.push("  ret void".into());
                bb_idx += 1;
                bb_started = false;
            }
            11 if !ops.is_empty() => {
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                if ops.len() == 1 {
                    lines.push(format!("  br label %{}", bb_label(ops[0])));
                } else if ops.len() >= 3 {
                    let cond_id = resolve_rel(ops[2], next_val);
                    let cond = state.format_value(cond_id, &local_names);
                    lines.push(format!(
                        "  br i1 {cond}, label %{}, label %{}",
                        bb_label(ops[0]),
                        bb_label(ops[1])
                    ));
                }
                bb_idx += 1;
                bb_started = false;
            }
            12 | 43 if ops.len() >= 2 => {
                // FUNC_CODE_INST_GEP (12) / FUNC_CODE_INST_INBOUNDS_GEP (43): [ptr, idx...]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let ptr_id = resolve_rel(ops[0], next_val);
                let ptr_ty_idx = val_ty_of(ptr_id, &local_tys);
                let ptr_ty_str = fmt_ty(ptr_ty_idx);
                let ptr_val = state.format_value(ptr_id, &local_names);
                let mut idx_parts = Vec::new();
                for &idx_rel in &ops[1..] {
                    let idx_id = resolve_rel(idx_rel, next_val);
                    let idx_ty = fmt_ty(val_ty_of(idx_id, &local_tys));
                    let idx_val = state.format_value(idx_id, &local_names);
                    idx_parts.push(format!("{idx_ty} {idx_val}"));
                }
                let inbounds = if code == 43 { " inbounds" } else { "" };
                let dst = format!("%v{next_val}");
                local_names.insert(next_val, dst.clone());
                local_tys.insert(next_val, ptr_ty_idx);
                next_val += 1;
                lines.push(format!(
                    "  {dst} = getelementptr{inbounds} {ptr_ty_str} {ptr_val}, {}",
                    idx_parts.join(", ")
                ));
            }
            16 if ops.len() >= 3 => {
                // FUNC_CODE_INST_PHI: [ty, val0, bb0, val1, bb1, ...]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let ty_idx = ops[0] as usize;
                let ty_str = fmt_ty(ty_idx);
                let mut pairs = Vec::new();
                for chunk in ops[1..].chunks_exact(2) {
                    let signed_rel = decode_signed_vbr(chunk[0]);
                    let val_id = (next_val as i64 - signed_rel).max(0) as usize;
                    let v = state.format_value(val_id, &local_names);
                    let lbl = bb_label(chunk[1]);
                    pairs.push(format!("[ {v}, %{lbl} ]"));
                }
                let dst = format!("%v{next_val}");
                local_names.insert(next_val, dst.clone());
                local_tys.insert(next_val, ty_idx);
                next_val += 1;
                lines.push(format!("  {dst} = phi {ty_str} {}", pairs.join(", ")));
            }
            20 if !ops.is_empty() => {
                // FUNC_CODE_INST_LOAD: [ptr, align, volatile]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let ptr_id = resolve_rel(ops[0], next_val);
                let ptr_ty_idx = val_ty_of(ptr_id, &local_tys);
                let elem_ty_idx = match state.types.get(ptr_ty_idx) {
                    Some(LlvmTy::Pointer(elem, _)) => *elem,
                    _ => 0,
                };
                let elem_ty_str = fmt_ty(elem_ty_idx);
                let ptr_ty_str = fmt_ty(ptr_ty_idx);
                let ptr_val = state.format_value(ptr_id, &local_names);
                let align_enc = ops.get(1).copied().unwrap_or(0);
                let align = if align_enc > 0 {
                    1u64 << (align_enc - 1).min(30)
                } else {
                    4
                };
                let dst = format!("%v{next_val}");
                local_names.insert(next_val, dst.clone());
                local_tys.insert(next_val, elem_ty_idx);
                next_val += 1;
                lines.push(format!(
                    "  {dst} = load {elem_ty_str}, {ptr_ty_str} {ptr_val}, align {align}"
                ));
            }
            24 if ops.len() >= 2 => {
                // FUNC_CODE_INST_STORE: [ptr, val, align, volatile]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let ptr_id = resolve_rel(ops[0], next_val);
                let val_id = resolve_rel(ops[1], next_val);
                let ptr_ty_str = fmt_ty(val_ty_of(ptr_id, &local_tys));
                let val_ty_str = fmt_ty(val_ty_of(val_id, &local_tys));
                let ptr_val = state.format_value(ptr_id, &local_names);
                let val_str = state.format_value(val_id, &local_names);
                let align_enc = ops.get(2).copied().unwrap_or(0);
                let align = if align_enc > 0 {
                    1u64 << (align_enc - 1).min(30)
                } else {
                    4
                };
                lines.push(format!(
                    "  store {val_ty_str} {val_str}, {ptr_ty_str} {ptr_val}, align {align}"
                ));
            }
            26 if ops.len() >= 2 => {
                // FUNC_CODE_INST_EXTRACTVAL: [agg, idx0, ...]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let agg_id = resolve_rel(ops[0], next_val);
                let agg_ty_idx = val_ty_of(agg_id, &local_tys);
                let agg_ty_str = fmt_ty(agg_ty_idx);
                let agg_val = state.format_value(agg_id, &local_names);
                let mut cur_ty_idx = agg_ty_idx;
                let mut indices = Vec::new();
                for &idx in &ops[1..] {
                    indices.push(idx.to_string());
                    cur_ty_idx = match state.types.get(cur_ty_idx) {
                        Some(LlvmTy::Struct(_, elems)) => {
                            elems.get(idx as usize).copied().unwrap_or(0)
                        }
                        Some(LlvmTy::Array(_, elem)) => *elem,
                        _ => cur_ty_idx,
                    };
                }
                let dst = format!("%v{next_val}");
                local_names.insert(next_val, dst.clone());
                local_tys.insert(next_val, cur_ty_idx);
                next_val += 1;
                lines.push(format!(
                    "  {dst} = extractvalue {agg_ty_str} {agg_val}, {}",
                    indices.join(", ")
                ));
            }
            28 if ops.len() >= 3 => {
                // FUNC_CODE_INST_CMP2: [lhs, rhs, pred]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let lhs_id = resolve_rel(ops[0], next_val);
                let rhs_id = resolve_rel(ops[1], next_val);
                let ty_idx = val_ty_of(lhs_id, &local_tys);
                let ty_str = fmt_ty(ty_idx);
                let pred = ops[2];
                let (cmp_op, pred_str) = if pred >= 32 {
                    let p = match pred {
                        32 => "eq",
                        33 => "ne",
                        34 => "ugt",
                        35 => "uge",
                        36 => "ult",
                        37 => "ule",
                        38 => "sgt",
                        39 => "sge",
                        40 => "slt",
                        41 => "sle",
                        _ => "eq",
                    };
                    ("icmp", p)
                } else {
                    let p = match pred {
                        0 => "false",
                        1 => "oeq",
                        2 => "ogt",
                        3 => "oge",
                        4 => "olt",
                        5 => "ole",
                        6 => "one",
                        7 => "ord",
                        8 => "uno",
                        9 => "ueq",
                        10 => "ugt",
                        11 => "uge",
                        12 => "ult",
                        13 => "ule",
                        14 => "une",
                        15 => "true",
                        _ => "oeq",
                    };
                    ("fcmp", p)
                };
                let lhs = state.format_value(lhs_id, &local_names);
                let rhs = state.format_value(rhs_id, &local_names);
                let i1_ty = state
                    .types
                    .iter()
                    .position(|t| matches!(t, LlvmTy::Int(1)))
                    .unwrap_or(0);
                let dst = format!("%v{next_val}");
                local_names.insert(next_val, dst.clone());
                local_tys.insert(next_val, i1_ty);
                next_val += 1;
                lines.push(format!(
                    "  {dst} = {cmp_op} {pred_str} {ty_str} {lhs}, {rhs}"
                ));
            }
            34 if ops.len() >= 3 => {
                // FUNC_CODE_INST_CALL: [attr, cc, (fnty if cc & 1<<15), callee, args...]
                ensure_bb(&mut lines, &mut bb_idx, &mut bb_started);
                let has_explicit_ty = (ops[1] & (1 << 15)) != 0;
                let callee_pos = if has_explicit_ty { 3 } else { 2 };
                if ops.len() <= callee_pos {
                    continue;
                }
                let callee_id = resolve_rel(ops[callee_pos], next_val);
                let callee_name = state
                    .value_names
                    .get(&callee_id)
                    .cloned()
                    .unwrap_or_else(|| format!("fn_{callee_id}"));
                let fn_ty_idx = if has_explicit_ty {
                    ops[2] as usize
                } else {
                    state.val_ty(callee_id)
                };
                let (ret_ty_idx, param_tys) = match state.types.get(fn_ty_idx) {
                    Some(LlvmTy::Function(r, ps)) => (*r, ps.clone()),
                    Some(LlvmTy::Pointer(inner, _)) => match state.types.get(*inner) {
                        Some(LlvmTy::Function(r, ps)) => (*r, ps.clone()),
                        _ => (0, Vec::new()),
                    },
                    _ => (0, Vec::new()),
                };
                let ret_ty = state
                    .types
                    .get(ret_ty_idx)
                    .map_or_else(|| "void".into(), |t| t.fmt_ty(&state.types));
                let mut formatted_args = Vec::new();
                for (i, &arg_rel) in ops[callee_pos + 1..].iter().enumerate() {
                    let arg_id = resolve_rel(arg_rel, next_val);
                    let arg_ty_idx = param_tys
                        .get(i)
                        .copied()
                        .or_else(|| local_tys.get(&arg_id).copied())
                        .unwrap_or_else(|| state.val_ty(arg_id));
                    let arg_ty = fmt_ty(arg_ty_idx);
                    let arg_val = state.format_value(arg_id, &local_names);
                    formatted_args.push(format!("{arg_ty} {arg_val}"));
                }
                if ret_ty == "void" {
                    lines.push(format!(
                        "  call void @{callee_name}({})",
                        formatted_args.join(", ")
                    ));
                } else {
                    let dst = format!("%v{next_val}");
                    local_names.insert(next_val, dst.clone());
                    local_tys.insert(next_val, ret_ty_idx);
                    next_val += 1;
                    lines.push(format!(
                        "  {dst} = call {ret_ty} @{callee_name}({})",
                        formatted_args.join(", ")
                    ));
                }
            }
            _ => {}
        }
    }

    state.function_bodies.push((fn_val_id, lines));
    Ok(())
}

fn md_const_u32(state: &ModuleState, md_idx: usize) -> Option<u32> {
    match state.metadata.get(md_idx)? {
        MdItem::Value(_, val_id) => match state.globals.get(*val_id)? {
            GlobalVal::ConstInt(_, v) => u32::try_from(*v).ok(),
            GlobalVal::ConstNull(_) => Some(0),
            _ => None,
        },
        _ => None,
    }
}

fn extract_entry_metadata(state: &ModuleState) -> (Option<String>, Option<[u32; 3]>) {
    let Some(entry_ids) = state.named_metadata.get("dx.entryPoints") else {
        return (None, None);
    };
    let Some(&entry_md_idx) = entry_ids.first() else {
        return (None, None);
    };
    let Some(MdItem::Node(entry_ops)) = state.metadata.get(entry_md_idx) else {
        return (None, None);
    };
    let name = entry_ops
        .get(1)
        .and_then(|&o| o)
        .and_then(|idx| match state.metadata.get(idx) {
            Some(MdItem::String(s)) if !s.is_empty() => Some(s.clone()),
            _ => None,
        });
    let num_threads = entry_ops.get(4).and_then(|&o| o).and_then(|props_idx| {
        match state.metadata.get(props_idx) {
            Some(MdItem::Node(props)) => {
                // Properties node is a flat list of (tag, value) pairs; tag 4 = NumThreads.
                for pair in props.chunks_exact(2) {
                    if let (Some(tag_idx), Some(val_idx)) = (pair[0], pair[1])
                        && md_const_u32(state, tag_idx) == Some(4)
                        && let Some(MdItem::Node(dims)) = state.metadata.get(val_idx)
                        && dims.len() >= 3
                    {
                        let x = dims[0].and_then(|i| md_const_u32(state, i))?;
                        let y = dims[1].and_then(|i| md_const_u32(state, i))?;
                        let z = dims[2].and_then(|i| md_const_u32(state, i))?;
                        return Some([x, y, z]);
                    }
                }
                None
            }
            _ => None,
        }
    });
    (name, num_threads)
}

fn md_string(state: &ModuleState, md_idx: usize) -> Option<&str> {
    match state.metadata.get(md_idx)? {
        MdItem::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn emit_resource_bindings(state: &ModuleState, out: &mut String) {
    let Some(res_ids) = state.named_metadata.get("dx.resources") else {
        return;
    };
    let Some(&res_root_idx) = res_ids.first() else {
        return;
    };
    let Some(MdItem::Node(classes)) = state.metadata.get(res_root_idx) else {
        return;
    };
    let mut rows = Vec::new();
    for (class_idx, list_opt) in classes.iter().enumerate().take(4) {
        let Some(list_idx) = *list_opt else {
            continue;
        };
        let Some(MdItem::Node(items)) = state.metadata.get(list_idx) else {
            continue;
        };
        for item_opt in items {
            let Some(item_idx) = *item_opt else {
                continue;
            };
            let Some(MdItem::Node(fields)) = state.metadata.get(item_idx) else {
                continue;
            };
            let Some(id) = fields
                .first()
                .and_then(|&o| o)
                .and_then(|i| md_const_u32(state, i))
            else {
                continue;
            };
            let name = fields
                .get(2)
                .and_then(|&o| o)
                .and_then(|i| md_string(state, i))
                .filter(|s| !s.is_empty())
                .unwrap_or("res");
            let space = fields
                .get(3)
                .and_then(|&o| o)
                .and_then(|i| md_const_u32(state, i))
                .unwrap_or(0);
            let reg = fields
                .get(4)
                .and_then(|&o| o)
                .and_then(|i| md_const_u32(state, i))
                .unwrap_or(0);
            let count = fields
                .get(5)
                .and_then(|&o| o)
                .and_then(|i| md_const_u32(state, i))
                .unwrap_or(1);
            let shape = fields
                .get(6)
                .and_then(|&o| o)
                .and_then(|i| md_const_u32(state, i))
                .unwrap_or(11);
            let hlsl_loc = |prefix: &str| {
                if space == 0 {
                    format!("{prefix}{reg}")
                } else {
                    format!("{prefix}{reg},space{space}")
                }
            };
            let row = match class_idx {
                0 => {
                    // SRV
                    let (kind, dim) = match shape {
                        11 => ("byte", "r/o"),
                        12 => ("struct", "r/o"),
                        10 => ("typed", "r/o"),
                        1 => ("texture", "1d"),
                        2 => ("texture", "2d"),
                        3 => ("texture", "2dMS"),
                        4 => ("texture", "3d"),
                        5 => ("texture", "cube"),
                        6 => ("texture", "1darray"),
                        7 => ("texture", "2darray"),
                        8 => ("texture", "2dMSarray"),
                        9 => ("texture", "cubearray"),
                        _ => ("byte", "r/o"),
                    };
                    format!("; {name} {kind} {dim} T{id} {} {count}", hlsl_loc("t"))
                }
                1 => {
                    // UAV
                    let (kind, dim) = match shape {
                        11 => ("byte", "r/w"),
                        12 => ("struct", "r/w"),
                        10 => ("typed", "r/w"),
                        1 => ("texture", "1d"),
                        2 => ("texture", "2d"),
                        4 => ("texture", "3d"),
                        6 => ("texture", "1darray"),
                        7 => ("texture", "2darray"),
                        _ => ("byte", "r/w"),
                    };
                    format!("; {name} {kind} {dim} U{id} {} {count}", hlsl_loc("u"))
                }
                2 => format!("; {name} cbuffer NA CB{id} {} {count}", hlsl_loc("cb")),
                3 => format!("; {name} sampler NA S{id} {} {count}", hlsl_loc("s")),
                _ => continue,
            };
            rows.push(row);
        }
    }
    if !rows.is_empty() {
        writeln!(out, "; Resource Bindings:").unwrap();
        for row in rows {
            writeln!(out, "{row}").unwrap();
        }
    }
}

fn emit_text_ir(state: &ModuleState, stage: DxilStage) -> Result<String, DxilError> {
    let mut out = String::new();
    if stage == DxilStage::Library {
        writeln!(&mut out, "; Target: lib_6_6").unwrap();
    }
    let (md_entry_name, md_num_threads) = extract_entry_metadata(state);
    let entry_name = md_entry_name
        .or_else(|| {
            state
                .function_bodies
                .first()
                .and_then(|(id, _)| state.value_names.get(id))
                .cloned()
        })
        .unwrap_or_else(|| "main".into());
    writeln!(&mut out, "; EntryFunctionName: {entry_name}").unwrap();
    if stage == DxilStage::Compute {
        let [x, y, z] = md_num_threads.unwrap_or([1, 1, 1]);
        writeln!(&mut out, "; NumThreads=({x},{y},{z})").unwrap();
    }
    emit_resource_bindings(state, &mut out);
    writeln!(&mut out).unwrap();

    for (fn_val_id, body) in &state.function_bodies {
        let name = state
            .value_names
            .get(fn_val_id)
            .cloned()
            .unwrap_or_else(|| entry_name.clone());
        writeln!(&mut out, "define void @{name}() {{").unwrap();
        for line in body {
            writeln!(&mut out, "{line}").unwrap();
        }
        writeln!(&mut out, "}}\n").unwrap();
    }

    for (name, ids) in &state.named_metadata {
        let refs: Vec<_> = ids.iter().map(|id| format!("!{id}")).collect();
        writeln!(&mut out, "!{name} = !{{{}}}", refs.join(", ")).unwrap();
    }
    for (idx, item) in state.metadata.iter().enumerate() {
        match item {
            MdItem::Node(elems) => {
                let parts: Vec<_> = elems
                    .iter()
                    .map(|e| match e {
                        None => "null".into(),
                        Some(m_idx) => match state.metadata.get(*m_idx) {
                            Some(MdItem::String(s)) => format!("!\"{s}\""),
                            Some(MdItem::Value(ty_idx, val_id)) => {
                                let ty = state
                                    .types
                                    .get(*ty_idx)
                                    .map_or_else(|| "i32".into(), |t| t.fmt_ty(&state.types));
                                let v = state.format_value(*val_id, &BTreeMap::new());
                                format!("{ty} {v}")
                            }
                            _ => format!("!{m_idx}"),
                        },
                    })
                    .collect();
                writeln!(&mut out, "!{idx} = !{{{}}}", parts.join(", ")).unwrap();
            }
            MdItem::String(_) | MdItem::Value(_, _) => {}
        }
    }

    if state.function_bodies.is_empty() {
        return Err(BAD_BC);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BitWriter {
        bytes: Vec<u8>,
        cur_byte: u8,
        bit_pos: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur_byte: 0,
                bit_pos: 0,
            }
        }

        fn write_bits(&mut self, val: u64, count: u32) {
            for i in 0..count {
                let bit = ((val >> i) & 1) as u8;
                self.cur_byte |= bit << self.bit_pos;
                self.bit_pos += 1;
                if self.bit_pos == 8 {
                    self.bytes.push(self.cur_byte);
                    self.cur_byte = 0;
                    self.bit_pos = 0;
                }
            }
        }

        fn write_vbr(&mut self, mut val: u64, width: u32) {
            let data_bits = width - 1;
            let mask = (1u64 << data_bits) - 1;
            let cont = 1u64 << data_bits;
            loop {
                let chunk = val & mask;
                val >>= data_bits;
                if val == 0 {
                    self.write_bits(chunk, width);
                    break;
                } else {
                    self.write_bits(chunk | cont, width);
                }
            }
        }

        fn align32(&mut self) {
            while self.bit_pos != 0 || self.bytes.len() % 4 != 0 {
                self.write_bits(0, 1);
            }
        }

        fn write_unabbrev(&mut self, abbrev_len: u32, code: u32, ops: &[u64]) {
            self.write_bits(3, abbrev_len);
            self.write_vbr(u64::from(code), 6);
            self.write_vbr(ops.len() as u64, 6);
            for &op in ops {
                self.write_vbr(op, 6);
            }
        }

        fn finish(mut self) -> Vec<u8> {
            self.align32();
            self.bytes
        }
    }

    fn build_synthetic_bitcode() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bytes.extend_from_slice(&BITCODE_MAGIC);

        // Enter MODULE_BLOCK (id=8, abbrev_len=3)
        w.write_bits(1, 2);
        w.write_vbr(u64::from(MODULE_BLOCK_ID), 8);
        w.write_vbr(3, 4);
        w.align32();
        let mod_len_pos = w.bytes.len();
        w.write_bits(0, 32); // placeholder

        // TYPE_BLOCK_ID_NEW (id=17, abbrev_len=3)
        w.write_bits(1, 3);
        w.write_vbr(u64::from(TYPE_BLOCK_ID_NEW), 8);
        w.write_vbr(3, 4);
        w.align32();
        let ty_len_pos = w.bytes.len();
        w.write_bits(0, 32);
        w.write_unabbrev(3, 2, &[]); // ty 0: void
        w.write_unabbrev(3, 21, &[0, 0]); // ty 1: void ()
        w.write_bits(0, 3); // END_BLOCK
        w.align32();
        let ty_words = ((w.bytes.len() - ty_len_pos - 4) / 4) as u32;
        w.bytes[ty_len_pos..ty_len_pos + 4].copy_from_slice(&ty_words.to_le_bytes());

        // MODULE_CODE_FUNCTION (code=8): ty=1, cc=0, isproto=0
        w.write_unabbrev(3, 8, &[1, 0, 0]);

        // VALUE_SYMTAB_BLOCK (id=14, abbrev_len=3): val 0 -> "main"
        w.write_bits(1, 3);
        w.write_vbr(u64::from(VALUE_SYMTAB_BLOCK_ID), 8);
        w.write_vbr(3, 4);
        w.align32();
        let sym_len_pos = w.bytes.len();
        w.write_bits(0, 32);
        w.write_unabbrev(
            3,
            1,
            &[0, b'm' as u64, b'a' as u64, b'i' as u64, b'n' as u64],
        );
        w.write_bits(0, 3);
        w.align32();
        let sym_words = ((w.bytes.len() - sym_len_pos - 4) / 4) as u32;
        w.bytes[sym_len_pos..sym_len_pos + 4].copy_from_slice(&sym_words.to_le_bytes());

        // FUNCTION_BLOCK (id=12, abbrev_len=3): ret void
        w.write_bits(1, 3);
        w.write_vbr(u64::from(FUNCTION_BLOCK_ID), 8);
        w.write_vbr(3, 4);
        w.align32();
        let fn_len_pos = w.bytes.len();
        w.write_bits(0, 32);
        w.write_unabbrev(3, 1, &[1]); // DECLAREBLOCKS 1
        w.write_unabbrev(3, 10, &[]); // RET void
        w.write_bits(0, 3);
        w.align32();
        let fn_words = ((w.bytes.len() - fn_len_pos - 4) / 4) as u32;
        w.bytes[fn_len_pos..fn_len_pos + 4].copy_from_slice(&fn_words.to_le_bytes());

        // End MODULE_BLOCK
        w.write_bits(0, 3);
        w.align32();
        let mod_words = ((w.bytes.len() - mod_len_pos - 4) / 4) as u32;
        w.bytes[mod_len_pos..mod_len_pos + 4].copy_from_slice(&mod_words.to_le_bytes());

        w.finish()
    }

    #[test]
    fn pure_rust_bitcode_disassembles_and_lowers_to_spirv_without_dxc() {
        let bc = build_synthetic_bitcode();
        let ir = disassemble_bitcode(&bc, DxilStage::Compute).unwrap();
        assert!(ir.contains("; EntryFunctionName: main"));
        assert!(ir.contains("define void @main()"));
        assert!(ir.contains("ret void"));
        let spv = crate::dx_compute::compile_ir(&ir, &[]).unwrap();
        assert_eq!(spv[0], 0x0723_0203);
    }

    #[test]
    fn pure_rust_bitcode_handles_library_stage_without_dxc() {
        let bc = build_synthetic_bitcode();
        let ir = disassemble_bitcode(&bc, DxilStage::Library).unwrap();
        assert!(ir.contains("; Target: lib_6_6"));
        let spv = crate::dx_compute::compile_ir(&ir, &[]).unwrap();
        assert_eq!(spv[0], 0x0723_0203);
    }

    #[test]
    fn signed_vbr_decodes_zero_positive_negative_and_i64_min() {
        assert_eq!(decode_signed_vbr(0), 0);
        assert_eq!(decode_signed_vbr(2), 1);
        assert_eq!(decode_signed_vbr(3), -1);
        assert_eq!(decode_signed_vbr(14), 7);
        assert_eq!(decode_signed_vbr(15), -7);
        assert_eq!(decode_signed_vbr(1), i64::MIN);
    }

    #[test]
    fn bitcode_decodes_entry_num_threads_distinct_md_global_and_scalar_ops() {
        let mut w = BitWriter::new();
        w.bytes.extend_from_slice(&BITCODE_MAGIC);

        let enter_block =
            |w: &mut BitWriter, parent_abbrev: u32, id: u32, abbrev_len: u32| -> usize {
                w.write_bits(1, parent_abbrev);
                w.write_vbr(u64::from(id), 8);
                w.write_vbr(u64::from(abbrev_len), 4);
                w.align32();
                let pos = w.bytes.len();
                w.write_bits(0, 32);
                pos
            };
        let exit_block = |w: &mut BitWriter, abbrev_len: u32, len_pos: usize| {
            w.write_bits(0, abbrev_len);
            w.align32();
            let words = ((w.bytes.len() - len_pos - 4) / 4) as u32;
            w.bytes[len_pos..len_pos + 4].copy_from_slice(&words.to_le_bytes());
        };

        let mod_pos = enter_block(&mut w, 2, MODULE_BLOCK_ID, 3);

        // TYPE_BLOCK: ty 0 = void, ty 1 = i32, ty 2 = i1, ty 3 = void (), ty 4 = { i32, i32 }
        let ty_pos = enter_block(&mut w, 3, TYPE_BLOCK_ID_NEW, 3);
        w.write_unabbrev(3, 2, &[]); // 0: void
        w.write_unabbrev(3, 7, &[32]); // 1: i32
        w.write_unabbrev(3, 7, &[1]); // 2: i1
        w.write_unabbrev(3, 21, &[0, 0]); // 3: void ()
        w.write_unabbrev(3, 18, &[0, 1, 1]); // 4: { i32, i32 }
        exit_block(&mut w, 3, ty_pos);

        // MODULE_CODE_GLOBALVAR (code=7): val 0
        w.write_unabbrev(3, 7, &[1, 0, 0]);
        // MODULE_CODE_FUNCTION (code=8): val 1 = cs_main
        w.write_unabbrev(3, 8, &[3, 0, 0]);

        // CONSTANTS_BLOCK: val 2 = i32 4 (tag NumThreads), val 3 = 8, val 4 = 4, val 5 = 2
        let c_pos = enter_block(&mut w, 3, CONSTANTS_BLOCK_ID, 3);
        w.write_unabbrev(3, 1, &[1]); // SETTYPE i32
        w.write_unabbrev(3, 4, &[8]); // val 2: i32 4 (signed vbr 4 << 1 = 8)
        w.write_unabbrev(3, 4, &[16]); // val 3: i32 8
        w.write_unabbrev(3, 4, &[8]); // val 4: i32 4
        w.write_unabbrev(3, 4, &[4]); // val 5: i32 2
        exit_block(&mut w, 3, c_pos);

        // VALUE_SYMTAB_BLOCK: val 1 -> "cs_main"
        let sym_pos = enter_block(&mut w, 3, VALUE_SYMTAB_BLOCK_ID, 3);
        w.write_unabbrev(
            3,
            1,
            &[
                1,
                b'c' as u64,
                b's' as u64,
                b'_' as u64,
                b'm' as u64,
                b'a' as u64,
                b'i' as u64,
                b'n' as u64,
            ],
        );
        exit_block(&mut w, 3, sym_pos);

        // METADATA_BLOCK:
        // md 0: string "cs_main"
        // md 1: value (i32, val 2 = 4)
        // md 2: value (i32, val 3 = 8)
        // md 3: value (i32, val 4 = 4)
        // md 4: value (i32, val 5 = 2)
        // md 5: node { !2, !3, !4 } -> (8, 4, 2)
        // md 6: DISTINCT node (code=8) { !1, !5 } -> (tag 4, NumThreads)
        // md 7: node { null, !0, null, null, !6 } -> entry point
        // named "dx.entryPoints" -> [7]
        let md_pos = enter_block(&mut w, 3, METADATA_BLOCK_ID, 3);
        w.write_unabbrev(
            3,
            1,
            &[
                b'c' as u64,
                b's' as u64,
                b'_' as u64,
                b'm' as u64,
                b'a' as u64,
                b'i' as u64,
                b'n' as u64,
            ],
        );
        w.write_unabbrev(3, 2, &[1, 2]);
        w.write_unabbrev(3, 2, &[1, 3]);
        w.write_unabbrev(3, 2, &[1, 4]);
        w.write_unabbrev(3, 2, &[1, 5]);
        w.write_unabbrev(3, 3, &[3, 4, 5]); // refs are 1-based -> md 2, 3, 4
        w.write_unabbrev(3, 8, &[2, 6]); // DISTINCT node -> md 1, md 5
        w.write_unabbrev(3, 3, &[0, 1, 0, 0, 7]); // null, md 0, null, null, md 6
        w.write_unabbrev(
            3,
            4,
            &"dx.entryPoints".bytes().map(u64::from).collect::<Vec<_>>(),
        );
        w.write_unabbrev(3, 10, &[7]);
        exit_block(&mut w, 3, md_pos);

        // FUNCTION_BLOCK for val 1 (cs_main): next_val starts at 6
        let fn_pos = enter_block(&mut w, 3, FUNCTION_BLOCK_ID, 3);
        w.write_unabbrev(3, 1, &[1]); // DECLAREBLOCKS 1
        // Local constants block: val 6 = i32 10, val 7 = i32 20
        let lc_pos = enter_block(&mut w, 3, CONSTANTS_BLOCK_ID, 3);
        w.write_unabbrev(3, 1, &[1]); // SETTYPE i32
        w.write_unabbrev(3, 4, &[20]); // val 6 = 10
        w.write_unabbrev(3, 4, &[40]); // val 7 = 20
        exit_block(&mut w, 3, lc_pos);
        // val 8 = icmp eq i32 10, 20 (rel: 8-6=2, 8-7=1, pred=32)
        w.write_unabbrev(3, 28, &[2, 1, 32]);
        // val 9 = select i1 %v8, i32 10, i32 20 (rel: 9-6=3, 9-7=2, 9-8=1)
        w.write_unabbrev(3, 29, &[3, 2, 1]);
        // val 10 = trunc i32 %v9 to i1 (rel: 10-9=1, dstty=2, castop=0)
        w.write_unabbrev(3, 3, &[1, 2, 0]);
        // val 11 = zext i1 %v10 to i32 (rel: 11-10=1, dstty=1, castop=1)
        w.write_unabbrev(3, 3, &[1, 1, 1]);
        // ret void
        w.write_unabbrev(3, 10, &[]);
        exit_block(&mut w, 3, fn_pos);

        exit_block(&mut w, 3, mod_pos);
        let bc = w.finish();

        let ir = disassemble_bitcode(&bc, DxilStage::Compute).unwrap();
        assert!(ir.contains("; EntryFunctionName: cs_main"), "ir:\n{ir}");
        assert!(ir.contains("; NumThreads=(8,4,2)"), "ir:\n{ir}");
        assert!(ir.contains("icmp eq i32 10, 20"), "ir:\n{ir}");
        assert!(ir.contains("select i1 %v8, i32 10, i32 20"), "ir:\n{ir}");
        assert!(ir.contains("trunc i32 %v9 to i1"), "ir:\n{ir}");
        assert!(ir.contains("zext i1 %v10 to i32"), "ir:\n{ir}");

        let spv = crate::dx_compute::compile_ir(&ir, &[]).unwrap();
        assert_eq!(spv[0], 0x0723_0203);
    }
}
