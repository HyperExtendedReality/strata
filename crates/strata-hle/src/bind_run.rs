//! What a draw binds, kept for the next draws of the same program.
//!
//! A frame has some 3,000 draws, each with a dozen images found through
//! tables in title memory: a third of the replay thread's time (run G313).
//! Between two dispatches, copies or waits nothing the GPU does fills a table,
//! and a title may not rewrite one its submitted lists still use. So a draw
//! whose registers name the same tables binds the same images, as long as
//! nothing happened to those (`strata_gpu::texture`, `texture_memo.rs`).

use crate::d3d12x::{PipelineEntry, StageSgprs};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use strata_gpu::images::ImageBindings;
use strata_gpu::texture::{LookupRef, RunAnswers};
use strata_shader::resource::{ImageBinding, Number, Origin, ResourceKind};

/// Inline stack buffer for `Asked::tables` / `Asked::numbers` with `Vec` overflow
/// fallback so `Asked::of` performs zero heap allocations on the hot path.
#[derive(Clone, Debug)]
enum SmallWords<const N: usize> {
    Inline { buf: [u32; N], len: usize },
    Heap(Vec<u32>),
}

impl<const N: usize> Default for SmallWords<N> {
    fn default() -> Self {
        Self::Inline {
            buf: [0; N],
            len: 0,
        }
    }
}

impl<const N: usize> SmallWords<N> {
    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, v: u32) {
        match self {
            Self::Inline { buf, len } if *len < N => {
                buf[*len] = v;
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut heap = Vec::with_capacity(N * 2);
                heap.extend_from_slice(&buf[..*len]);
                heap.push(v);
                *self = Self::Heap(heap);
            }
            Self::Heap(heap) => heap.push(v),
        }
    }

    #[inline]
    fn extend_pair(&mut self, a: u32, b: u32) {
        self.push(a);
        self.push(b);
    }

    #[inline]
    fn to_vec(&self) -> Vec<u32> {
        self.as_slice().to_vec()
    }
}

impl<const N: usize> PartialEq<[u32]> for SmallWords<N> {
    #[inline]
    fn eq(&self, other: &[u32]) -> bool {
        self.as_slice() == other
    }
}

/// Programs' answers kept at once.
const KEPT: usize = 192;
/// One of so many is worked out again as well.
const CHECK_ONE_OF: u64 = 256;

/// User SGPRs, a bit each.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Regs {
    read: u32,
    /// Low words of addresses with no high word of their own: one not
    /// recorded for them is looked for among the other registers.
    lone: u32,
}

/// The registers looked through for a high word.
const ANY_HIGH: u32 = 0x8000_ffff;

impl Regs {
    fn origin(&mut self, o: &Origin, width: u32) {
        match o {
            Origin::User(n) => {
                for k in u32::from(*n)..(u32::from(*n) + width).min(32) {
                    self.read |= 1 << k;
                }
            }
            Origin::Load { base, .. } | Origin::Table { base, .. } => self.origin(base, 2),
            Origin::LoadDyn { base, soff, .. } => {
                self.origin(base, 2);
                self.origin(soff, 1);
            }
            Origin::Pair { lo, hi } => {
                self.origin(lo, 1);
                self.origin(hi, 1);
                match (lo.as_ref(), hi.as_ref()) {
                    (Origin::User(n), Origin::Const(0)) if *n < 32 => self.lone |= 1 << n,
                    (_, Origin::Const(0)) => self.read |= ANY_HIGH,
                    _ => {}
                }
            }
            Origin::Add { base, .. } | Origin::Shl { base, .. } => self.origin(base, width),
            Origin::Const(_) | Origin::Waterfall | Origin::Unknown => {}
        }
    }

    fn number(&mut self, n: &Number) {
        match n {
            Number::Is(o) => self.origin(o, 1),
            Number::Read { buffer, plus, .. } => {
                self.origin(buffer, 4);
                if let Some(p) = plus {
                    self.number(p);
                }
            }
            Number::Of(_, a, b) => {
                self.number(a);
                self.number(b);
            }
        }
    }

    fn put_small<const N: usize>(
        self,
        (sgprs, hi): (&[u32; 32], &[u32; 32]),
        to: &mut SmallWords<N>,
    ) {
        let mut read = self.read;
        let mut lone = self.lone;
        while lone != 0 {
            if hi[lone.trailing_zeros() as usize] == 0 {
                read |= ANY_HIGH;
            }
            lone &= lone - 1;
        }
        to.push(read);
        while read != 0 {
            let k = read.trailing_zeros() as usize;
            to.extend_pair(sgprs[k], hi[k]);
            read &= read - 1;
        }
    }

    #[cfg(test)]
    fn put(self, (sgprs, hi): (&[u32; 32], &[u32; 32]), to: &mut Vec<u32>) {
        let mut small = SmallWords::<64>::default();
        self.put_small((sgprs, hi), &mut small);
        to.extend_from_slice(small.as_slice());
    }
}

/// Which registers of each stage a program's images come from: the pixel
/// shader's, the geometry program's, then the further stages'.
#[derive(Clone, Debug, Default)]
pub(crate) struct BindRegs {
    /// None: such a program is always bound anew.
    stages: Option<Vec<Regs>>,
    /// Those of the numbers that pick materials, apart: another number is
    /// another material, not another table.
    picks: Vec<Regs>,
    /// The images so picked, by place in the program's list.
    pub(crate) picked: Vec<usize>,
}

/// The stage image `i` of `entry` belongs to, as [`BindRegs`] orders them.
fn stage_of(entry: &PipelineEntry, geometry: usize, i: usize) -> usize {
    match entry
        .extra_stages
        .iter()
        .position(|x| x.images.contains(&i))
    {
        Some(k) => 2 + k,
        None => usize::from(i < geometry),
    }
}

impl BindRegs {
    fn new(entry: &PipelineEntry) -> Self {
        let count = 2 + entry.extra_stages.len();
        let mut stages = vec![Regs::default(); count];
        let mut picks = vec![Regs::default(); count];
        let mut picked = Vec::new();
        for (i, (u, binding)) in entry.images.iter().enumerate() {
            if u.kind == ResourceKind::StorageImage || matches!(binding, ImageBinding::Storage(_)) {
                return Self::default();
            }
            let stage = stage_of(entry, entry.ms_image_count, i);
            let regs = &mut stages[stage];
            regs.origin(&u.resource, 8);
            if let Some(o) = &u.sampler {
                regs.origin(o, 4);
            }
            if let Some(o) = u.sampler_table() {
                regs.origin(o, 2);
            }
            if let Some(n) = &u.picked {
                picks[stage].number(n);
                picked.push(i);
            }
        }
        Self {
            stages: Some(stages),
            picks,
            picked,
        }
    }
}

/// Compact inline bitmask for up to 64 picked material whole-number flags
/// (zero heap allocation on ~73k material switches per 15 s).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WholeMask {
    bits: u64,
    len: u8,
}

impl WholeMask {
    #[inline]
    pub(crate) fn push(&mut self, is_whole: bool) -> bool {
        if self.len >= 64 {
            return false;
        }
        if is_whole {
            self.bits |= 1u64 << self.len;
        }
        self.len += 1;
        true
    }
}

struct Kept {
    program: (*const (), u64, u64),
    tables: Vec<u32>,
    numbers: Vec<u32>,
    /// Whether the picked ones were of whole numbers, which sets the sampler.
    whole: WholeMask,
    answers: RunAnswers,
    bindings: Rc<ImageBindings>,
}

#[derive(Default)]
struct Run {
    kept: Vec<Kept>,
    by_prog: strata_shader::fast_hash::HashMap<(*const (), u64, u64), Vec<usize>>,
    next: usize,
}

thread_local! {
    static RUN: std::cell::RefCell<Run> = std::cell::RefCell::default();
}

/// Something came between: what is bound next is worked out.
pub(crate) fn end() {
    RUN.with_borrow_mut(|r| {
        r.kept.clear();
        r.by_prog.clear();
        r.next = 0;
    });
}

/// Given; of those, only another material; checked and otherwise. And why
/// not: none kept for the program, other tables, something happened to an
/// image, a material that could not be told. Never asked for: of a program
/// that may store, one with written images or otherwise not told by registers.
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
pub(crate) fn count(i: usize) {
    COUNTS[i].fetch_add(1, Relaxed);
}

pub(crate) fn report() -> String {
    let [
        given,
        material,
        wrong,
        none,
        tables,
        touched,
        untold,
        stores,
        written,
    ] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    format!(
        "draws bound as one before them {given} ({material} with another material, {wrong} found \
         otherwise), worked out: {none} first of their program, {tables} with other tables, \
         {touched} after their images changed, {untold} of a material not told, {stores} of \
         programs that store, {written} with written images"
    )
}

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_BIND_RUNS").map_or(true, |v| v.trim() != "0"))
}

/// What a draw's bindings are told by.
pub(crate) struct Asked {
    program: (*const (), u64, u64),
    tables: SmallWords<64>,
    numbers: SmallWords<32>,
}

impl Asked {
    /// `None` where they cannot be kept.
    pub(crate) fn of(
        entry: &PipelineEntry,
        sgprs: &[u32; 32],
        hi: &[u32; 32],
        geometry: &StageSgprs,
    ) -> Option<Self> {
        let regs = entry.bind_regs.get_or_init(|| BindRegs::new(entry));
        let stages = regs.stages.as_ref()?;
        let words = |k: usize| match k {
            0 => Some((sgprs, hi)),
            1 => Some((&geometry.sgprs, &geometry.hi)),
            _ => geometry.extra.get(k - 2).map(|(s, h)| (s, h)),
        };
        let (mut tables, mut numbers) = (SmallWords::<64>::default(), SmallWords::<32>::default());
        for (k, r) in stages.iter().enumerate() {
            if *r != Regs::default() {
                r.put_small(words(k)?, &mut tables);
            }
        }
        for (k, r) in regs.picks.iter().enumerate() {
            if *r != Regs::default() {
                r.put_small(words(k)?, &mut numbers);
            }
        }
        Some(Self {
            program: (
                entry.images.as_ptr().cast(),
                entry.spirv_hash,
                entry.vertex_hash,
            ),
            tables,
            numbers,
        })
    }

    /// The bindings kept for them, if they still hold (`holds`), returned as a
    /// shared `Rc<ImageBindings>` with zero `Vec` cloning on the hit path.
    /// `set_lookup` computes the updated `LookupRef` (when the shader uses
    /// lookups) and mutates `Kept::bindings.lookup` in place while `strong_count == 1`.
    pub(crate) fn find_shared(
        &self,
        holds: impl FnOnce(&mut RunAnswers) -> bool,
        pick: impl FnOnce() -> Option<WholeMask>,
        set_lookup: impl FnOnce() -> Result<Option<LookupRef>, String>,
    ) -> Result<Option<Rc<ImageBindings>>, String> {
        RUN.with_borrow_mut(|run| {
            let Some(indices) = run.by_prog.get(&self.program) else {
                count(3);
                return Ok(None);
            };
            let Some(&idx) = indices
                .iter()
                .find(|&&i| run.kept[i].tables.as_slice() == self.tables.as_slice())
            else {
                count(4);
                return Ok(None);
            };
            let k = &mut run.kept[idx];
            if !holds(&mut k.answers) {
                count(5);
                return Ok(None);
            }
            // (Materials others pushed out are entered again as well.)
            let other = k.numbers.as_slice() != self.numbers.as_slice();
            if std::mem::take(&mut k.answers.renewed) || other {
                if pick() != Some(k.whole) {
                    count(6);
                    return Ok(None);
                }
                if other {
                    k.numbers.clear();
                    k.numbers.extend_from_slice(self.numbers.as_slice());
                    count(1);
                }
            }
            if let Some(lookup) = set_lookup()? {
                Rc::make_mut(&mut k.bindings).lookup = Some(lookup);
            }
            count(0);
            Ok(Some(Rc::clone(&k.bindings)))
        })
    }

    #[cfg(test)]
    pub(crate) fn find(
        &self,
        holds: impl FnOnce(&mut RunAnswers) -> bool,
        pick: impl FnOnce() -> Option<WholeMask>,
    ) -> Option<ImageBindings> {
        self.find_shared(holds, pick, || Ok(None))
            .ok()
            .flatten()
            .map(|rc| (*rc).clone())
    }

    pub(crate) fn keep(
        self,
        whole: WholeMask,
        answers: RunAnswers,
        bindings: ImageBindings,
    ) -> Rc<ImageBindings> {
        let rc = Rc::new(bindings);
        let new = Kept {
            program: self.program,
            tables: self.tables.to_vec(),
            numbers: self.numbers.to_vec(),
            whole,
            answers,
            bindings: Rc::clone(&rc),
        };
        RUN.with_borrow_mut(|run| {
            let existing = run.by_prog.get(&new.program).and_then(|v| {
                v.iter()
                    .copied()
                    .find(|&i| run.kept[i].tables == new.tables)
            });
            if let Some(i) = existing {
                run.kept[i] = new;
                return;
            }
            let slot = if run.kept.len() < KEPT {
                let i = run.kept.len();
                run.kept.push(new);
                i
            } else {
                let i = run.next;
                let old_prog = run.kept[i].program;
                if let Some(list) = run.by_prog.get_mut(&old_prog) {
                    list.retain(|&idx| idx != i);
                    if list.is_empty() {
                        run.by_prog.remove(&old_prog);
                    }
                }
                run.kept[i] = new;
                run.next = (run.next + 1) % KEPT;
                i
            };
            run.by_prog
                .entry(run.kept[slot].program)
                .or_default()
                .push(slot);
        });
        rc
    }
}

thread_local! {
    static GIVEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether this answer is to be worked out again as well.
pub(crate) fn to_check() -> bool {
    let n = GIVEN.get();
    GIVEN.set(n + 1);
    n % CHECK_ONE_OF == CHECK_ONE_OF - 1
}

/// Counts the answers from `n` on (tests).
#[cfg(test)]
pub(crate) fn to_check_after(n: u64) {
    GIVEN.set(n);
}

/// Whether `now` binds what `kept` did.
pub(crate) fn same(kept: &ImageBindings, now: &ImageBindings) -> bool {
    kept.textures == now.textures && kept.storage == now.storage
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(n: u8) -> Box<Origin> {
        Box::new(Origin::User(n))
    }

    #[test]
    fn the_registers_of_a_descriptor_are_those_on_its_way() {
        let mut r = Regs::default();
        r.origin(
            &Origin::LoadDyn {
                base: Box::new(Origin::Load {
                    base: user(4),
                    offset: 8,
                }),
                offset: 0,
                soff: user(9),
            },
            8,
        );
        assert_eq!((r.read, r.lone), (1 << 4 | 1 << 5 | 1 << 9, 0));
        let mut r = Regs::default();
        r.origin(&Origin::User(28), 8);
        assert_eq!(r.read, 0xf000_0000);
    }

    #[test]
    fn a_lone_low_word_is_told_by_every_register_its_high_word_may_be_in() {
        let mut r = Regs::default();
        r.origin(
            &Origin::Load {
                base: Box::new(Origin::Pair {
                    lo: user(3),
                    hi: Box::new(Origin::Const(0)),
                }),
                offset: 0,
            },
            8,
        );
        assert_eq!((r.read, r.lone), (1 << 3, 1 << 3));
        let sgprs = std::array::from_fn(|i| i as u32);
        let mut hi = [0; 32];
        let mut all = Vec::new();
        r.put((&sgprs, &hi), &mut all);
        assert_eq!((all[0], all.len()), (ANY_HIGH, 1 + 2 * 17));
        hi[3] = 0x10;
        let mut one = Vec::new();
        r.put((&sgprs, &hi), &mut one);
        assert_eq!(one, [1 << 3, 3, 0x10]);
    }

    #[test]
    fn kept_bindings_go_when_tables_materials_or_images_say_so() {
        let asked = |t: u32, n: u32| {
            let mut tables = SmallWords::default();
            tables.push(t);
            let mut numbers = SmallWords::default();
            numbers.push(n);
            Asked {
                program: (std::ptr::null(), 1, 2),
                tables,
                numbers,
            }
        };
        let mask_of = |vals: &[bool]| {
            let mut m = WholeMask::default();
            for &v in vals {
                assert!(m.push(v));
            }
            m
        };
        let b = ImageBindings::default();
        end();
        asked(1, 1).keep(mask_of(&[false]), RunAnswers::default(), b);
        let same = || -> Option<WholeMask> { panic!("the same material") };
        assert!(asked(1, 1).find(|_| true, same).is_some());
        assert!(asked(2, 1).find(|_| true, same).is_none());
        assert!(asked(1, 1).find(|_| false, same).is_none());
        assert!(
            asked(1, 2)
                .find(|_| true, || Some(mask_of(&[true])))
                .is_none()
        );
        assert!(asked(1, 2).find(|_| true, || None).is_none());
        assert!(
            asked(1, 2)
                .find(|_| true, || Some(mask_of(&[false])))
                .is_some()
        );
        // Entered: known from now on.
        assert!(asked(1, 2).find(|_| true, same).is_some());
        // Something left the shared table: the same material is entered
        // again, once.
        let entered = std::cell::Cell::new(0);
        let left = |a: &mut RunAnswers| {
            a.renewed = entered.get() == 0;
            true
        };
        for _ in 0..2 {
            let again = || {
                entered.set(entered.get() + 1);
                Some(mask_of(&[false]))
            };
            assert!(asked(1, 2).find(left, again).is_some());
        }
        assert_eq!(entered.get(), 1);
        end();
        assert!(asked(1, 2).find(|_| true, same).is_none());
    }

    #[test]
    fn keeps_more_than_48_programs_resident_with_indexed_lookup() {
        end();
        let b = ImageBindings::default();
        let no_pick = || -> Option<WholeMask> { None };
        for i in 0..120u64 {
            let mut tables = SmallWords::default();
            tables.push(i as u32);
            let asked = Asked {
                program: (std::ptr::null(), i, i.wrapping_add(1)),
                tables,
                numbers: SmallWords::default(),
            };
            asked.keep(WholeMask::default(), RunAnswers::default(), b.clone());
        }
        for i in 0..120u64 {
            let mut tables = SmallWords::default();
            tables.push(i as u32);
            let asked = Asked {
                program: (std::ptr::null(), i, i.wrapping_add(1)),
                tables,
                numbers: SmallWords::default(),
            };
            assert!(
                asked.find(|_| true, no_pick).is_some(),
                "program {i} evicted"
            );
        }
        end();
    }
}
