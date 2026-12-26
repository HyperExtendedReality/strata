//! Shaders that say which blocks of memory they store to.
//!
//! What shaders write to blocks of title memory living on the card is found
//! by comparing ([`crate::card_back`]). A shader names the whole view it
//! stores through, and a few name pools of tens of MiB of which a run writes
//! a small part: in run G312 1,916 of 47,753 MiB compared had changed. A
//! variant of such a shader sets a word for each 64 KiB block it stores to,
//! and only blocks whose word is set are compared.
//!
//! The variant is the translated module with a few instructions beside each
//! store; nothing else changes, and the module as translated keeps its name
//! in the shader cache.

use strata_shader::fast_hash::{HashMap, HashSet};

/// Words of the table: one for each block address, folded ([`slot`]).
pub(crate) const SLOTS: usize = 1 << 16;

/// The word of the 64 KiB block holding `va`. The variants compute the same.
pub(crate) fn slot(va: u64) -> usize {
    let block = (va >> 16) as u32;
    ((block ^ (block >> 16)) & 0xffff) as usize
}

const PSB: u32 = 5349; // PhysicalStorageBuffer
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_CALL: u32 = 57;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_COPY_MEMORY_SIZED: u32 = 64;
const OP_CONVERT_PTR_TO_U: u32 = 117;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_U_CONVERT: u32 = 113;
const OP_I_ADD: u32 = 128;
const OP_I_MUL: u32 = 132;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_BITWISE_XOR: u32 = 198;
const OP_BITWISE_AND: u32 = 199;
const OP_ATOMIC_STORE: u32 = 228;
/// `OpAtomicExchange` to `OpAtomicXor`, and the float ones.
const ATOMICS: [std::ops::RangeInclusive<u32>; 3] = [229..=242, 5614..=5615, 6035..=6035];

/// Bytes past its address a store may reach (four dwords at most, and the
/// last one starts here). A store across a block's end marks both.
const REACH: u32 = 12;

fn op(out: &mut Vec<u32>, code: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | code);
    out.extend_from_slice(operands);
}

/// `words` with a mark beside every store to memory by address, in the table
/// at device address `table`. `None`: there is no such store, or one that
/// cannot be followed.
pub(crate) fn mark_stores(words: &[u32], table: u64) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut each = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return None;
        }
        each.push((words[at] & 0xffff, &words[at..at + len]));
        at += len;
    }
    let (mut u32_t, mut u64_t, mut to_u32) = (None, None, None);
    let mut psb_types = HashMap::default(); // to what they point
    let mut dwords = HashSet::default();
    for (code, i) in &each {
        if matches!(*code, OP_TYPE_INT | OP_TYPE_FLOAT) && i[2] <= 32 {
            dwords.insert(i[1]);
        }
        match *code {
            OP_TYPE_INT if i[2] == 32 && i[3] == 0 => u32_t = u32_t.or(Some(i[1])),
            OP_TYPE_INT if i[2] == 64 && i[3] == 0 => u64_t = u64_t.or(Some(i[1])),
            OP_TYPE_POINTER if i[2] == PSB => {
                psb_types.insert(i[1], i[3]);
                if Some(i[3]) == u32_t {
                    to_u32 = to_u32.or(Some(i[1]));
                }
            }
            _ => {}
        }
    }
    let (u32_t, u64_t) = (u32_t?, u64_t?);
    // Ids of pointers to such memory: whatever has one of their types.
    let psb: HashMap<u32, u32> = each
        .iter()
        .filter(|(code, i)| i.len() > 2 && !matches!(*code, OP_STORE | OP_TYPE_POINTER))
        .filter_map(|(_, i)| Some((i[2], *psb_types.get(&i[1])?)))
        .collect();

    let mut bound = words[3];
    let mut id = || {
        bound += 1;
        bound - 1
    };
    let mut added = Vec::new();
    let to_u32 = to_u32.unwrap_or_else(|| {
        let new = id();
        op(&mut added, OP_TYPE_POINTER, &[new, PSB, u32_t]);
        new
    });
    let mut small = |v: u32| {
        let new = id();
        op(&mut added, OP_CONSTANT, &[u32_t, new, v]);
        new
    };
    let (one, sixteen, low) = (small(1), small(16), small(0xffff));
    let mut large = |v: u64| {
        let new = id();
        op(
            &mut added,
            OP_CONSTANT,
            &[u64_t, new, v as u32, (v >> 32) as u32],
        );
        new
    };
    let (four, reach, base) = (large(4), large(u64::from(REACH)), large(table));

    let mut out = words[..5].to_vec();
    let mut stores = 0;
    let mut in_code = false;
    for (code, i) in &each {
        if *code == OP_FUNCTION && !in_code {
            in_code = true;
            out.extend_from_slice(&added);
        }
        let pointer = match *code {
            OP_STORE | OP_ATOMIC_STORE => Some(i[1]),
            c if ATOMICS.iter().any(|r| r.contains(&c)) => Some(i[3]),
            // Memory written in ways not followed here.
            OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if psb.contains_key(&i[1]) => return None,
            OP_FUNCTION_CALL if i[4..].iter().any(|a| psb.contains_key(a)) => return None,
            _ => None,
        };
        out.extend_from_slice(i);
        let Some(pointer) = pointer.filter(|p| psb.contains_key(p)) else {
            continue;
        };
        stores += 1;
        // A dword at its own alignment stays within its block; so does a
        // piece aligned to its size.
        let aligned = *code != OP_STORE
            || dwords.contains(&psb[&pointer])
            || (i.get(3) == Some(&2) && i.get(4) == Some(&16));
        let whole = id();
        op(&mut out, OP_CONVERT_PTR_TO_U, &[u64_t, whole, pointer]);
        let mut ends = vec![whole];
        if !aligned {
            let last = id();
            op(&mut out, OP_I_ADD, &[u64_t, last, whole, reach]);
            ends.push(last);
        }
        for a in ends {
            let ids: [u32; 9] = std::array::from_fn(|_| id());
            let [
                block,
                block32,
                high,
                folded,
                slot,
                wide,
                offset,
                place,
                mark,
            ] = ids;
            op(
                &mut out,
                OP_SHIFT_RIGHT_LOGICAL,
                &[u64_t, block, a, sixteen],
            );
            op(&mut out, OP_U_CONVERT, &[u32_t, block32, block]);
            op(
                &mut out,
                OP_SHIFT_RIGHT_LOGICAL,
                &[u32_t, high, block32, sixteen],
            );
            op(&mut out, OP_BITWISE_XOR, &[u32_t, folded, block32, high]);
            op(&mut out, OP_BITWISE_AND, &[u32_t, slot, folded, low]);
            op(&mut out, OP_U_CONVERT, &[u64_t, wide, slot]);
            op(&mut out, OP_I_MUL, &[u64_t, offset, wide, four]);
            op(&mut out, OP_I_ADD, &[u64_t, place, base, offset]);
            op(&mut out, OP_CONVERT_U_TO_PTR, &[to_u32, mark, place]);
            op(&mut out, OP_STORE, &[mark, one, 2, 4]); // Aligned 4
        }
    }
    out[3] = bound;
    (stores > 0).then_some(out)
}

/// Blocks a shader has to name for compares before a variant is worth a
/// pipeline: 1 GiB, a few frames of the heaviest.
const HEAVY: u64 = 1 << 14;

type Variant = std::sync::Arc<(u64, Vec<u32>)>;

enum State {
    Making(Variant),
    Made(Variant),
    /// Cannot be marked, or its pipeline could not be made.
    Never,
}

/// The shaders with a variant, and how much the others have named.
#[derive(Default)]
pub(crate) struct Marking {
    named: std::sync::Mutex<HashMap<u64, u64>>,
    states: std::sync::RwLock<HashMap<u64, State>>,
}

impl Marking {
    /// Shader `spirv` named `blocks` more blocks.
    pub(crate) fn note(&self, spirv: u64, blocks: u64) {
        let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
        *named.entry(spirv).or_default() += blocks;
    }

    fn made(&self, spirv: u64) -> Option<Variant> {
        match self
            .states
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&spirv)
        {
            Some(State::Made(v)) => Some(v.clone()),
            _ => None,
        }
    }

    fn set(&self, spirv: u64, state: State) {
        self.states
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(spirv, state);
    }
}

/// `STRATA_STORE_MARKS=0`: no variants, whole views are compared as before.
fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_STORE_MARKS").is_ok_and(|v| v.trim() == "0"))
}

impl crate::runner::ComputeRunner {
    /// The variant of a compute shader that marks what it stores, once its
    /// pipeline is there. From then on it is always there.
    pub(crate) fn marked_variant(&self, spirv: u64) -> Option<Variant> {
        self.card_back.marking.made(spirv)
    }

    /// Whether dispatches of this compute shader mark what they store from
    /// now on. Has the variant made, in the background, for one that names
    /// much. (Asked before the dispatch is recorded: one that is made in
    /// between marks what is compared whole, which does no harm.)
    pub fn marks_stores(&self, spirv: u64, words: &[u32]) -> bool {
        if !wanted() {
            return false;
        }
        let marking = &self.card_back.marking;
        let making = {
            let states = marking.states.read().unwrap_or_else(|e| e.into_inner());
            match states.get(&spirv) {
                Some(State::Made(_)) => return true,
                Some(State::Never) => return false,
                Some(State::Making(v)) => Some(v.clone()),
                None => None,
            }
        };
        let variant = match making {
            Some(v) => v,
            None => {
                let named = marking.named.lock().unwrap_or_else(|e| e.into_inner());
                if named.get(&spirv).is_none_or(|&n| n < HEAVY) {
                    return false;
                }
                drop(named);
                let made = self.marks_table().and_then(|t| mark_stores(words, t));
                let Some(made) = made else {
                    marking.set(spirv, State::Never);
                    return false;
                };
                let v = Variant::new((crate::runner::spirv_hash(&made), made));
                marking.set(spirv, State::Making(v.clone()));
                v
            }
        };
        if self.draw_pass_made(variant.0, &variant.1) {
            eprintln!("[strata-gpu] card home: shader {spirv:016x} marks the blocks it stores to");
            marking.set(spirv, State::Made(variant));
            return true;
        }
        if self.cs_async.is_failed(&(variant.0, 0)) {
            marking.set(spirv, State::Never);
        }
        false
    }

    #[cfg(test)]
    pub(crate) fn mark_from_now(&self, spirv: u64, words: &[u32]) {
        let made = mark_stores(words, self.marks_table().unwrap()).unwrap();
        let v = Variant::new((crate::runner::spirv_hash(&made), made));
        self.card_back.marking.set(spirv, State::Made(v));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_of_the_title_heap_have_words_of_their_own() {
        let heap = (0x10_0000_0000u64..0x10_48a0_0000).step_by(1 << 16);
        let all: HashSet<usize> = heap.clone().map(slot).collect();
        assert_eq!(all.len(), heap.count());
        assert!(all.iter().all(|&s| s < SLOTS));
    }

    #[test]
    fn a_module_without_stores_by_address_gets_no_variant() {
        assert!(mark_stores(&[], 0).is_none());
        assert!(mark_stores(&[0x0723_0203, 0x1_0600, 0, 1, 0], 0).is_none());
    }

    /// Writes the variants of the modules in `MARK_FROM` (`.spv`) to
    /// `MARK_TO`, for `spirv-val`.
    #[test]
    #[ignore = "a tool"]
    fn write_variants() {
        let dir = |n| std::path::PathBuf::from(std::env::var(n).unwrap());
        let (from, to) = (dir("MARK_FROM"), dir("MARK_TO"));
        let (mut made, mut none) = (0, 0);
        for f in std::fs::read_dir(from).unwrap().flatten() {
            let words: Vec<u32> = std::fs::read(f.path())
                .unwrap()
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            let Some(v) = mark_stores(&words, 0x9_1234_5678_0000) else {
                none += 1;
                continue;
            };
            made += 1;
            let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
            let name = format!("{:016x}.spv", crate::runner::spirv_hash(&words));
            std::fs::write(to.join(name), bytes).unwrap();
        }
        eprintln!("{made} variants, {none} modules without one");
    }
}
