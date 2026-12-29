//! What a translated shader reads of the push block, and whether it can
//! discard, from its SPIR-V alone; and moving its reads to other words (the
//! mesh emulation's words and a vertex shader's own user SGPRs go in words
//! the other stages sharing the block leave free).

const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_KILL: u32 = 252;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_DEMOTE_TO_HELPER: u32 = 5380;
const SC_PUSH_CONSTANT: u32 = 9;

/// Instructions of a SPIR-V module: `(opcode, operands)`.
fn insts(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut at = if words.first() == Some(&0x0723_0203) {
        5
    } else {
        words.len()
    };
    std::iter::from_fn(move || {
        let head = *words.get(at)?;
        let count = (head >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return None;
        }
        let ops = &words[at + 1..at + count];
        at += count;
        Some((head & 0xffff, ops))
    })
}

/// The push-block SGPRs `words` reads, one bit each: every access chain
/// into a push-constant variable whose word index is a constant below 64
/// (the title's 32 SGPRs, then the mesh emulation's words).
/// All bits when one is not a constant.
pub fn push_sgprs_read(words: &[u32]) -> u64 {
    let mut consts = crate::fast_hash::HashMap::default();
    let mut push_vars = crate::fast_hash::HashSet::default();
    for (op, ops) in insts(words) {
        match op {
            OP_CONSTANT if ops.len() >= 3 => {
                consts.insert(ops[1], ops[2]);
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == SC_PUSH_CONSTANT => {
                push_vars.insert(ops[1]);
            }
            _ => {}
        }
    }
    let mut mask = 0u64;
    for (op, ops) in insts(words) {
        if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN)
            && ops.len() >= 4
            && push_vars.contains(&ops[2])
        {
            // [type, result, base, member, sgpr index...]
            let member = consts.get(&ops[3]).copied();
            match (member, ops.get(4).map(|i| consts.get(i).copied())) {
                // The SGPR array is member 0.
                (Some(0), Some(Some(i))) if i < 64 => mask |= 1 << i,
                (Some(0), Some(None)) => return u64::MAX,
                // The whole array or another member (thread dimensions).
                _ => {}
            }
        }
    }
    mask
}

const OP_TYPE_INT: u32 = 21;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_FUNCTION: u32 = 54;
const DEC_OFFSET: u32 = 35;

/// `words` with every read of push word `n` turned into a read of
/// `map(n)`, and the push array cut back to 32 words when no read is past
/// them (the RX 580 takes 128 bytes of push constants), or made the wide
/// block's 40 when one is. `None` when a read
/// has an index that is not a constant (it cannot be moved) or the module
/// is not one the emitter wrote.
pub fn relocate_push_words(words: &[u32], map: impl Fn(u32) -> u32) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut consts: Vec<(u32, u32, u32, usize)> = Vec::new(); // (type, id, value, word offset)
    let mut push_vars = crate::fast_hash::HashSet::default();
    let mut push_ptr_types = crate::fast_hash::HashSet::default();
    let mut pointee = crate::fast_hash::HashMap::default();
    let mut struct_first = crate::fast_hash::HashMap::default();
    let mut arrays = crate::fast_hash::HashMap::default(); // id -> (elem, len id, word offset)
    let mut u32_type = None;
    let mut first_fn = None;
    let mut at = 5usize;
    while at < words.len() {
        let head = words[at];
        let count = (head >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return None;
        }
        let ops = &words[at + 1..at + count];
        match head & 0xffff {
            OP_CONSTANT if ops.len() >= 3 => consts.push((ops[0], ops[1], ops[2], at)),
            OP_TYPE_INT if ops.len() >= 3 && ops[1] == 32 && ops[2] == 0 => {
                u32_type.get_or_insert(ops[0]);
            }
            OP_TYPE_POINTER if ops.len() >= 3 => {
                pointee.insert(ops[0], ops[2]);
                if ops[1] == SC_PUSH_CONSTANT {
                    push_ptr_types.insert(ops[0]);
                }
            }
            OP_TYPE_STRUCT if ops.len() >= 2 => {
                struct_first.insert(ops[0], ops[1]);
            }
            OP_TYPE_ARRAY if ops.len() >= 3 => {
                arrays.insert(ops[0], (ops[1], ops[2], at));
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == SC_PUSH_CONSTANT => {
                push_vars.insert(ops[1]);
            }
            OP_FUNCTION if first_fn.is_none() => first_fn = Some(at),
            _ => {}
        }
        at += count;
    }
    let u32_type = u32_type?;
    let first_fn = first_fn?;
    let value_of = |id: u32| consts.iter().find(|c| c.1 == id).map(|c| c.2);
    let mut bound = words[3];
    let mut added: Vec<(u32, u32)> = Vec::new(); // (id, value)
    // Only reuse an existing OpConstant declared strictly before `before` so
    // an OpTypeArray length can never forward-reference a later OpConstant.
    let const_for = |v: u32, before: usize, added: &mut Vec<(u32, u32)>, bound: &mut u32| -> u32 {
        if let Some(c) = consts
            .iter()
            .find(|c| c.0 == u32_type && c.2 == v && c.3 < before)
        {
            return c.1;
        }
        if let Some(a) = added.iter().find(|a| a.1 == v) {
            return a.0;
        }
        let id = *bound;
        *bound += 1;
        added.push((id, v));
        id
    };
    let mut out = words.to_vec();
    let mut highest = 0u32;
    let mut at = 5usize;
    while at < words.len() {
        let head = words[at];
        let count = (head >> 16) as usize;
        let op = head & 0xffff;
        if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN)
            && count >= 5
            && push_vars.contains(&words[at + 3])
            && value_of(words[at + 4]) == Some(0)
        {
            let index = value_of(words[at + 5])?;
            let to = map(index);
            highest = highest.max(to);
            if to != index {
                out[at + 5] = const_for(to, first_fn, &mut added, &mut bound);
            }
        } else if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN)
            && count == 4
            && push_vars.contains(&words[at + 3])
            && value_of(words[at + 4]) == Some(0)
        {
            // The whole array: its words cannot be told apart.
            return None;
        }
        at += count;
    }
    // The push block's array: 32 words when nothing reads past them (128
    // bytes), else the wide block's 40 (a GPU with room for it).
    let target = if highest < 32 {
        32
    } else if highest < crate::geometry::PUSH_WORDS_WIDE {
        crate::geometry::PUSH_WORDS_WIDE
    } else {
        return None;
    };
    let mut min_arr_pos = first_fn;
    {
        let block = push_ptr_types
            .iter()
            .filter_map(|p| pointee.get(p).copied())
            .find(|t| struct_first.contains_key(t));
        if let Some(st) = block
            && let Some(&arr) = struct_first.get(&st)
            && let Some(&(_, len_id, arr_pos)) = arrays.get(&arr)
            && value_of(len_id).is_some_and(|n| n != target)
        {
            min_arr_pos = min_arr_pos.min(arr_pos);
            let c_len = const_for(target, arr_pos, &mut added, &mut bound);
            let mut at = 5usize;
            while at < words.len() {
                let head = words[at];
                let count = (head >> 16) as usize;
                let op = head & 0xffff;
                if op == OP_TYPE_ARRAY && words[at + 1] == arr {
                    out[at + 3] = c_len;
                }
                if op == OP_MEMBER_DECORATE
                    && count >= 5
                    && words[at + 1] == st
                    && words[at + 2] == 1
                    && words[at + 3] == DEC_OFFSET
                {
                    out[at + 4] = target * 4;
                }
                at += count;
            }
        }
    }
    if !added.is_empty() {
        // Constants used by an array type must come before it: put the new
        // ones right after the 32-bit integer type.
        let mut at = 5usize;
        let mut after_int = None;
        while at < words.len() {
            let head = words[at];
            let count = (head >> 16) as usize;
            if head & 0xffff == OP_TYPE_INT && words[at + 1] == u32_type {
                after_int = Some(at + count);
                break;
            }
            at += count;
        }
        let pos = after_int?;
        if pos > min_arr_pos {
            return None;
        }
        let mut ins = Vec::with_capacity(added.len() * 4);
        for (id, v) in &added {
            ins.extend([(4 << 16) | OP_CONSTANT, u32_type, *id, *v]);
        }
        out.splice(pos..pos, ins);
        out[3] = bound;
    }
    Some(out)
}

/// How many words the push block's SGPR array declares (`None`: no block).
pub fn push_array_words(words: &[u32]) -> Option<u32> {
    let mut consts = crate::fast_hash::HashMap::default();
    let mut ptr = Vec::new();
    let mut st = crate::fast_hash::HashMap::default();
    let mut arr = crate::fast_hash::HashMap::default();
    let mut pointee = crate::fast_hash::HashMap::default();
    for (op, ops) in insts(words) {
        match op {
            OP_CONSTANT if ops.len() >= 3 => {
                consts.insert(ops[1], ops[2]);
            }
            OP_TYPE_POINTER if ops.len() >= 3 => {
                pointee.insert(ops[0], ops[2]);
                if ops[1] == SC_PUSH_CONSTANT {
                    ptr.push(ops[0]);
                }
            }
            OP_TYPE_STRUCT if ops.len() >= 2 => {
                st.insert(ops[0], ops[1]);
            }
            OP_TYPE_ARRAY if ops.len() >= 3 => {
                arr.insert(ops[0], ops[2]);
            }
            _ => {}
        }
    }
    let s = ptr
        .iter()
        .filter_map(|p| pointee.get(p))
        .find(|t| st.contains_key(*t))?;
    consts.get(arr.get(st.get(s)?)?).copied()
}

const OP_TYPE_VECTOR: u32 = 23;
const OP_LOAD: u32 = 61;
const OP_DECORATE: u32 = 71;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_BITCAST: u32 = 124;
const OP_FUNCTION_CALL: u32 = 57;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_PTR_ACCESS_CHAIN: u32 = 67;
const OP_COPY_OBJECT: u32 = 83;
const OP_CONVERT_PTR_TO_U: u32 = 117;
const OP_SELECT: u32 = 169;
const ATOMICS: std::ops::RangeInclusive<u32> = 227..=242;
const OP_PHI: u32 = 245;
const OP_RETURN_VALUE: u32 = 254;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const MEM_ALIGNED: u32 = 0x2;

/// The most words [`push_words_to_buffer`] moves into one buffer.
pub const PUSH_BUFFER_WORDS: u32 = 16;

/// `words` with every read of push word `from` (one of `slots`, `(from,
/// slot)`) made a read of `u32` `slot` of a buffer whose address is in push
/// words `ptr.0` (low) and `ptr.1` (high): for values that find no room in
/// a 128-byte push block (the host writes them to a per-draw buffer).
/// The push array is cut back to 32 words when no read is past them.
/// `None` when a read cannot be moved (a computed index, a pointer used
/// other than by a load) or the module is not one the emitter wrote.
pub fn push_words_to_buffer(
    words: &[u32],
    slots: &[(u32, u32)],
    ptr: (u32, u32),
) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    if slots.iter().any(|&(_, sl)| sl >= PUSH_BUFFER_WORDS) {
        return None;
    }
    // What the module declares.
    let mut consts: Vec<(u32, u32, u32)> = Vec::new(); // (type, id, value)
    let mut push_vars = crate::fast_hash::HashSet::default();
    let mut u32_type = None;
    let mut uvec2 = None;
    let mut psb_u32 = None;
    let mut last_decoration = None;
    let mut after_u32 = None;
    let mut first_fn = None;
    let mut at = 5usize;
    while at < words.len() {
        let head = words[at];
        let count = (head >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return None;
        }
        let ops = &words[at + 1..at + count];
        match head & 0xffff {
            OP_CONSTANT if ops.len() >= 3 => consts.push((ops[0], ops[1], ops[2])),
            OP_TYPE_INT if ops.len() >= 3 && ops[1] == 32 && ops[2] == 0 && u32_type.is_none() => {
                u32_type = Some(ops[0]);
                after_u32 = Some(at + count);
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == SC_PUSH_CONSTANT => {
                push_vars.insert(ops[1]);
            }
            OP_DECORATE | OP_MEMBER_DECORATE => last_decoration = Some(at + count),
            OP_FUNCTION if first_fn.is_none() => first_fn = Some(at),
            _ => {}
        }
        at += count;
    }
    let first_fn = first_fn?;
    let u32_type = u32_type?;
    let after_u32 = after_u32?;
    let last_decoration = last_decoration?;
    // Types built on the 32-bit integer (non-aggregate types are declared
    // once: reuse the module's).
    let mut at = 5usize;
    while at < words.len() {
        let head = words[at];
        let count = (head >> 16) as usize;
        let ops = &words[at + 1..at + count];
        match head & 0xffff {
            OP_TYPE_VECTOR if ops.len() >= 3 && ops[1] == u32_type && ops[2] == 2 => {
                uvec2.get_or_insert(ops[0]);
            }
            OP_TYPE_POINTER
                if ops.len() >= 3 && ops[1] == SC_PHYSICAL_STORAGE_BUFFER && ops[2] == u32_type =>
            {
                psb_u32.get_or_insert(ops[0]);
            }
            _ => {}
        }
        at += count;
    }
    let value_of = |id: u32| consts.iter().find(|c| c.1 == id).map(|c| c.2);
    let mut bound = words[3];
    let mut fresh = || {
        let id = bound;
        bound += 1;
        id
    };
    let mut new_consts: Vec<(u32, u32)> = Vec::new();
    let konst = |v: u32, new_consts: &mut Vec<(u32, u32)>, fresh: &mut dyn FnMut() -> u32| {
        if let Some(c) = consts.iter().find(|c| c.0 == u32_type && c.2 == v) {
            return c.1;
        }
        if let Some(c) = new_consts.iter().find(|c| c.1 == v) {
            return c.0;
        }
        let id = fresh();
        new_consts.push((id, v));
        id
    };
    let c0 = konst(0, &mut new_consts, &mut fresh);
    let c_len = konst(PUSH_BUFFER_WORDS, &mut new_consts, &mut fresh);
    let c_lo = konst(ptr.0, &mut new_consts, &mut fresh);
    let c_hi = konst(ptr.1, &mut new_consts, &mut fresh);
    let slot_consts: Vec<(u32, u32)> = slots
        .iter()
        .map(|&(f, sl)| (f, konst(sl, &mut new_consts, &mut fresh)))
        .collect();
    let t_arr = fresh();
    let t_struct = fresh();
    let t_ptr_struct = fresh();
    let t_uvec2 = uvec2.unwrap_or_else(&mut fresh);
    let t_psb_u32 = psb_u32.unwrap_or_else(&mut fresh);
    // The body: each moved read's access chain becomes the buffer's.
    let mut body: Vec<u32> = Vec::with_capacity(words.len() + 64);
    let mut moved_ptrs = crate::fast_hash::HashSet::default();
    let mut at = 5usize;
    let mut moved_any = false;
    while at < words.len() {
        let head = words[at];
        let count = (head >> 16) as usize;
        let op = head & 0xffff;
        let inst = &words[at..at + count];
        if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN)
            && count >= 5
            && push_vars.contains(&inst[3])
            && value_of(inst[4]) == Some(0)
        {
            if count != 6 {
                return None;
            }
            let index = value_of(inst[5])?;
            if let Some(&(_, c_slot)) = slot_consts.iter().find(|s| s.0 == index) {
                let (push_ptr_ty, result, var) = (inst[1], inst[2], inst[3]);
                let (a, lo, b, hi, v, p) = (fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
                body.extend([(6 << 16) | OP_ACCESS_CHAIN, push_ptr_ty, a, var, c0, c_lo]);
                body.extend([(4 << 16) | OP_LOAD, u32_type, lo, a]);
                body.extend([(6 << 16) | OP_ACCESS_CHAIN, push_ptr_ty, b, var, c0, c_hi]);
                body.extend([(4 << 16) | OP_LOAD, u32_type, hi, b]);
                body.extend([(5 << 16) | OP_COMPOSITE_CONSTRUCT, t_uvec2, v, lo, hi]);
                body.extend([(4 << 16) | OP_BITCAST, t_ptr_struct, p, v]);
                body.extend([
                    (6 << 16) | OP_ACCESS_CHAIN,
                    t_psb_u32,
                    result,
                    p,
                    c0,
                    c_slot,
                ]);
                moved_ptrs.insert(result);
                moved_any = true;
                at += count;
                continue;
            }
        }
        if op == OP_LOAD && count == 4 && moved_ptrs.contains(&inst[3]) {
            // A buffer pointer's load says its alignment.
            body.extend([
                (6 << 16) | OP_LOAD,
                inst[1],
                inst[2],
                inst[3],
                MEM_ALIGNED,
                4,
            ]);
            at += count;
            continue;
        }
        body.extend_from_slice(inst);
        at += count;
    }
    if !moved_any {
        return Some(words.to_vec());
    }
    // Any other use of a moved pointer (not a plain load) cannot be kept.
    {
        let mut at = 0usize;
        while at < body.len() {
            let head = body[at];
            let count = (head >> 16) as usize;
            let op = head & 0xffff;
            let operands = &body[at + 1..at + count];
            // Only where an operand is an id: a literal that happens to equal
            // one (a workgroup of 128, `NClamp`'s 81) refused 3% of the
            // title's mesh programs, whose draws were then left out.
            let ids: &[u32] = match op {
                OP_LOAD | OP_VARIABLE | OP_FUNCTION => &[],
                OP_STORE | OP_COPY_MEMORY => operands.get(..2).unwrap_or(operands),
                OP_ACCESS_CHAIN if operands.first() == Some(&t_psb_u32) => &[],
                OP_ACCESS_CHAIN
                | OP_IN_BOUNDS_ACCESS_CHAIN
                | OP_PTR_ACCESS_CHAIN
                | OP_FUNCTION_CALL
                | OP_COPY_OBJECT
                | OP_CONVERT_PTR_TO_U
                | OP_BITCAST
                | OP_SELECT
                | OP_PHI
                | OP_RETURN_VALUE => operands,
                op if ATOMICS.contains(&op) => operands,
                // Nothing else takes a pointer.
                _ => &[],
            };
            if ids.iter().any(|w| moved_ptrs.contains(w)) {
                return None;
            }
            at += count;
        }
    }
    // Header and sections around the body: new decorations after the last
    // one, new constants and types after the 32-bit integer type.
    let mut out: Vec<u32> = Vec::with_capacity(body.len() + 64);
    out.extend_from_slice(&words[..5]);
    // `body` holds words[5..] rewritten; split it at the same section
    // points (they precede every function, so their offsets are unchanged).
    let (dec_split, ty_split, fn_split) = (last_decoration - 5, after_u32 - 5, first_fn - 5);
    let decs = [
        (4 << 16) | OP_DECORATE,
        t_arr,
        DEC_ARRAY_STRIDE,
        4,
        (3 << 16) | OP_DECORATE,
        t_struct,
        DEC_BLOCK,
        (5 << 16) | OP_MEMBER_DECORATE,
        t_struct,
        0,
        DEC_OFFSET,
        0,
    ];
    let mut new_c: Vec<u32> = Vec::new();
    for (id, v) in &new_consts {
        new_c.extend([(4 << 16) | OP_CONSTANT, u32_type, *id, *v]);
    }
    // Types last, before the first function: every constant they use (the
    // module's own included) is defined by then.
    let mut tys: Vec<u32> = Vec::new();
    if uvec2.is_none() {
        tys.extend([(4 << 16) | OP_TYPE_VECTOR, t_uvec2, u32_type, 2]);
    }
    tys.extend([(4 << 16) | OP_TYPE_ARRAY, t_arr, u32_type, c_len]);
    tys.extend([(3 << 16) | OP_TYPE_STRUCT, t_struct, t_arr]);
    tys.extend([
        (4 << 16) | OP_TYPE_POINTER,
        t_ptr_struct,
        SC_PHYSICAL_STORAGE_BUFFER,
        t_struct,
    ]);
    if psb_u32.is_none() {
        tys.extend([
            (4 << 16) | OP_TYPE_POINTER,
            t_psb_u32,
            SC_PHYSICAL_STORAGE_BUFFER,
            u32_type,
        ]);
    }
    if dec_split > ty_split || ty_split > fn_split {
        return None;
    }
    out.extend_from_slice(&body[..dec_split]);
    out.extend(decs);
    out.extend_from_slice(&body[dec_split..ty_split]);
    out.extend(new_c);
    out.extend_from_slice(&body[ty_split..fn_split]);
    out.extend(tys);
    out.extend_from_slice(&body[fn_split..]);
    out[3] = bound;
    // Cut the push array back where nothing reads past 32 words any more.
    relocate_push_words(&out, |n| n)
}

/// The `n` highest push words below 32 that `read` leaves free, or `None`.
pub fn free_words(read: u64, n: usize) -> Option<Vec<u8>> {
    if read == u64::MAX {
        return None;
    }
    let free: Vec<u8> = (0..32u8)
        .rev()
        .filter(|&w| read & (1 << w) == 0)
        .take(n)
        .collect();
    (free.len() == n).then_some(free)
}

/// Whether `words` can discard a fragment (`OpKill`,
/// `OpTerminateInvocation` or `OpDemoteToHelperInvocation`).
pub fn may_discard(words: &[u32]) -> bool {
    insts(words)
        .any(|(op, _)| matches!(op, OP_KILL | OP_TERMINATE_INVOCATION | OP_DEMOTE_TO_HELPER))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{MeshShaderDesc, translate_mesh_emulated_for_pixel};
    use crate::rdna2::encode::*;

    #[test]
    fn the_mesh_emulation_reads_its_scratch_sgprs_and_does_not_discard() {
        let desc = MeshShaderDesc {
            workgroup_size: [32, 1, 1],
            max_vertices: 64,
            max_primitives: 64,
            output_topology: crate::geometry::GsOutputPrimitive::TriangleStrip,
            console_wave: 0,
        };
        let mut words = Vec::new();
        words.extend(v_mov_b32_literal(0, 1.0f32.to_bits()));
        words.extend(v_mov_b32_literal(1, 0.0f32.to_bits()));
        words.extend(exp(12, 15, [0, 1, 1, 0], false, false)); // pos0
        words.extend(exp(32, 15, [0, 0, 1, 0], false, false)); // param0
        words.extend(v_mov_b32_literal(2, (2 << 20) | (1 << 10)));
        words.extend(exp(20, 1, [2, 2, 2, 2], true, false)); // prim
        words.push(s_endpgm());
        let emu = translate_mesh_emulated_for_pixel(&words, &desc, &[0]).expect("emulates");
        // Vertex pointer (32, 33), index pointer (34, 35), groups per row
        // (36) and column (39): past the title's SGPRs, none of which it
        // takes.
        let cs = push_sgprs_read(&emu.compute);
        assert_eq!(cs & (0x1f << 32), 0x1f << 32, "{cs:#x}");
        // The dump slot's address (37, 38) for threads past the outputs.
        assert_eq!(cs & (0b11 << 37), 0b11 << 37, "{cs:#x}");
        assert_ne!(cs & (1 << 39), 0, "{cs:#x}");
        assert_eq!(cs & (0x1f << 26), 0, "{cs:#x}");
        let vs = push_sgprs_read(&emu.vertex);
        assert_ne!(vs & (0b11 << 32), 0, "{vs:#x}");
        assert_eq!(vs & (0x1f << 26), 0, "{vs:#x}");
        assert!(!may_discard(&emu.compute));
        assert_eq!(push_sgprs_read(&[]), 0);
    }

    fn spirv_val(words: &[u32], tag: &str) {
        let tmp = std::env::temp_dir().join(format!("strata_push_{tag}.spv"));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&tmp, &bytes).unwrap();
        let out = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&tmp)
            .output();
        let _ = std::fs::remove_file(&tmp);
        match out {
            Ok(o) => assert!(
                o.status.success(),
                "spirv-val failed for {tag}:\n{}",
                String::from_utf8_lossy(&o.stderr)
            ),
            Err(e) => eprintln!("SKIPPED spirv-val: {tag}: {e}"),
        }
    }

    fn small_mesh() -> crate::geometry::EmulatedMeshSpirv {
        let desc = MeshShaderDesc {
            workgroup_size: [32, 1, 1],
            max_vertices: 64,
            max_primitives: 64,
            output_topology: crate::geometry::GsOutputPrimitive::TriangleStrip,
            console_wave: 0,
        };
        let mut words = Vec::new();
        words.extend(v_mov_b32_literal(0, 1.0f32.to_bits()));
        words.extend(v_mov_b32_literal(1, 0.0f32.to_bits()));
        words.extend(exp(12, 15, [0, 1, 1, 0], false, false));
        words.extend(v_mov_b32_literal(2, (2 << 20) | (1 << 10)));
        words.extend(exp(20, 1, [2, 2, 2, 2], true, false));
        words.push(s_endpgm());
        translate_mesh_emulated_for_pixel(&words, &desc, &[]).expect("emulates")
    }

    #[test]
    fn emulation_words_read_from_a_buffer_need_only_two_push_words() {
        let emu = small_mesh();
        let title = push_sgprs_read(&emu.compute) & 0xffff_ffff;
        let ptr = free_words(title, 2).expect("two free words");
        let slots: Vec<(u32, u32)> = (0..8).map(|i| (32 + i, i)).collect();
        let moved =
            push_words_to_buffer(&emu.compute, &slots, (u32::from(ptr[0]), u32::from(ptr[1])))
                .expect("rewrites");
        spirv_val(&moved, "emu_compute_buffer");
        let after = push_sgprs_read(&moved);
        assert_eq!(after >> 32, 0, "{after:#x}");
        assert_eq!(after, title | 1 << ptr[0] | 1 << ptr[1], "{after:#x}");
        assert_eq!(push_array_words(&moved), Some(32));
        // A slot past the buffer: refused (a moved word may then hold the
        // address itself: its reads are made here, not moved).
        assert!(push_words_to_buffer(&emu.compute, &[(32, PUSH_BUFFER_WORDS)], (0, 1)).is_none());
        // The vertex shader's pointer words too.
        let v = push_words_to_buffer(
            &emu.vertex,
            &[(32, 0), (33, 1)],
            (u32::from(ptr[0]), u32::from(ptr[1])),
        )
        .expect("rewrites");
        spirv_val(&v, "emu_vertex_buffer");
    }

    /// 44 of 1,588 of the title's mesh programs hold such a number.
    #[test]
    fn a_literal_equal_to_a_moved_pointers_id_is_no_use_of_it() {
        let spv = small_mesh().compute;
        let slots: Vec<(u32, u32)> = (0..8).map(|i| (32 + i, i)).collect();
        let (mut at, mut chains, mut first_decoration) = (5, Vec::new(), None);
        while at < spv.len() {
            match spv[at] & 0xffff {
                OP_ACCESS_CHAIN if spv[at] >> 16 == 6 => chains.push(spv[at + 2]),
                OP_DECORATE => first_decoration = first_decoration.or(Some(at)),
                _ => {}
            }
            at += (spv[at] >> 16) as usize;
        }
        assert!(!chains.is_empty());
        for id in chains {
            // `OpSource`: a language and a version, both literals.
            let mut with = spv.clone();
            let at = first_decoration.unwrap();
            with.splice(at..at, [(3 << 16) | 3, 0, id]);
            assert!(push_words_to_buffer(&with, &slots, (30, 29)).is_some());
        }
    }

    #[test]
    fn a_wide_block_grows_the_array_to_forty_words() {
        let emu = small_mesh();
        let moved = relocate_push_words(&emu.vertex, |n| {
            if n == 32 {
                38
            } else if n == 33 {
                39
            } else {
                n
            }
        })
        .expect("relocates");
        spirv_val(&moved, "emu_vertex_wide");
        assert_eq!(push_array_words(&moved), Some(40));
        let shrunk = relocate_push_words(&emu.vertex, |n| if n >= 32 { n - 32 + 20 } else { n })
            .expect("relocates");
        assert_eq!(push_array_words(&shrunk), Some(32));
        // Growing a 32-word array (a vertex shader moved into the wide words).
        let grown = relocate_push_words(&shrunk, |n| if n == 20 { 36 } else { n }).expect("grows");
        spirv_val(&grown, "vertex_grown");
        assert_eq!(push_array_words(&grown), Some(40));
        assert_ne!(push_sgprs_read(&grown) & (1 << 36), 0);
        assert!(relocate_push_words(&shrunk, |n| if n == 20 { 40 } else { n }).is_none());
    }

    #[test]
    fn grow_and_shrink_push_array_do_not_forward_reference_late_constants() {
        use crate::ssa::{ExportTarget, SsaModule, SsaOp, Ty};
        let mut m = SsaModule::new([64, 1, 1]);
        m.stage = crate::ssa::Stage::Vertex;
        let s31 = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(31));
        let c40 = m.emit(0, Ty::U32, SsaOp::ConstU32(40));
        let sum = m.emit(0, Ty::U32, SsaOp::AddU32(s31, c40));
        let pos = m.emit(0, Ty::F32, SsaOp::BitcastU32ToF32(sum));
        m.emit(
            0,
            Ty::U32,
            SsaOp::Export {
                target: ExportTarget::Position,
                values: [pos, pos, pos, pos],
            },
        );
        let spv = crate::spirv::emit_spirv(&m);
        assert_eq!(push_array_words(&spv), Some(32));
        let moved = relocate_push_words(&spv, |n| if n == 31 { 32 } else { n }).expect("grows");
        assert_eq!(push_array_words(&moved), Some(40));
        crate::spirv_check::validate(&moved).expect("grown SPIR-V must have no forward ref");
        spirv_val(&moved, "vertex_late_40_grown");

        // Shrink 40 -> 32 when an OpConstant 32 also appears after OpTypeArray.
        let shrunk =
            relocate_push_words(&moved, |n| if n == 32 { 31 } else { n }).expect("shrinks");
        assert_eq!(push_array_words(&shrunk), Some(32));
        crate::spirv_check::validate(&shrunk).expect("shrunk SPIR-V must have no forward ref");
        spirv_val(&shrunk, "vertex_late_32_shrunk");
    }

    #[test]
    fn push_words_move_into_free_title_words_and_the_block_fits_128_bytes() {
        let desc = MeshShaderDesc {
            workgroup_size: [32, 1, 1],
            max_vertices: 64,
            max_primitives: 64,
            output_topology: crate::geometry::GsOutputPrimitive::TriangleStrip,
            console_wave: 0,
        };
        let mut words = Vec::new();
        words.extend(v_mov_b32_literal(0, 1.0f32.to_bits()));
        words.extend(v_mov_b32_literal(1, 0.0f32.to_bits()));
        words.extend(exp(12, 15, [0, 1, 1, 0], false, false));
        words.extend(v_mov_b32_literal(2, (2 << 20) | (1 << 10)));
        words.extend(exp(20, 1, [2, 2, 2, 2], true, false));
        words.push(s_endpgm());
        let emu = translate_mesh_emulated_for_pixel(&words, &desc, &[]).expect("emulates");
        let read = push_sgprs_read(&emu.compute);
        let title = read & 0xffff_ffff;
        let free = free_words(title, 8).expect("free words");
        let map = |n: u32| {
            if (32..40).contains(&n) {
                u32::from(free[(n - 32) as usize])
            } else {
                n
            }
        };
        let moved = relocate_push_words(&emu.compute, map).expect("relocates");
        let after = push_sgprs_read(&moved);
        assert_eq!(after >> 32, 0, "{after:#x}");
        let want = free.iter().fold(title, |m, &w| m | 1 << w);
        assert_eq!(after, want, "{after:#x} vs {want:#x}");
        spirv_val(&moved, "relocated_emu_compute");
        // The array is 32 words again (128 bytes).
        assert_eq!(push_array_words(&emu.compute), Some(40));
        assert_eq!(push_array_words(&moved), Some(32));
        assert!(relocate_push_words(&moved, |n| n).is_some());
        assert_eq!(free_words(u64::MAX, 1), None);
        assert_eq!(free_words(0x7fff_ffff, 1), Some(vec![31]));
        assert_eq!(free_words(0xffff_ffff, 1), None);
    }
}
