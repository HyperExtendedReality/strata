//! What a draw binds, kept for the next draws of the same program.
//!
//! A frame has some 3,000 draws, each with a dozen images found through
//! tables in title memory: a third of the replay thread's time (run G313).
//! Between two dispatches, copies or waits nothing the GPU does fills a table,
//! and a title may not rewrite one its submitted lists still use. So a draw
//! whose registers name the same tables binds the same images, as long as
//! nothing happened to those (`strata_gpu::texture`, `texture_memo.rs`).

use crate::d3d12x::{PipelineEntry, StageSgprs};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use strata_gpu::images::ImageBindings;
use strata_gpu::texture::RunAnswers;
use strata_shader::resource::{ImageBinding, Number, Origin, ResourceKind};

/// Programs' answers kept at once.
const KEPT: usize = 48;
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

    fn put(self, (sgprs, hi): (&[u32; 32], &[u32; 32]), to: &mut Vec<u32>) {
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
            to.extend([sgprs[k], hi[k]]);
            read &= read - 1;
        }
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

struct Kept {
    program: (*const (), u64, u64),
    tables: Vec<u32>,
    numbers: Vec<u32>,
    /// Whether the picked ones were of whole numbers, which sets the sampler.
    whole: Vec<bool>,
    answers: RunAnswers,
    bindings: ImageBindings,
}

#[derive(Default)]
struct Run {
    kept: Vec<Kept>,
    next: usize,
}

thread_local! {
    static RUN: std::cell::RefCell<Run> = std::cell::RefCell::default();
}

/// Something came between: what is bound next is worked out.
pub(crate) fn end() {
    RUN.with_borrow_mut(|r| {
        r.kept.clear();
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
    tables: Vec<u32>,
    numbers: Vec<u32>,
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
        let (mut tables, mut numbers) = (Vec::with_capacity(48), Vec::new());
        for (k, r) in stages.iter().enumerate() {
            if *r != Regs::default() {
                r.put(words(k)?, &mut tables);
            }
        }
        for (k, r) in regs.picks.iter().enumerate() {
            if *r != Regs::default() {
                r.put(words(k)?, &mut numbers);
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

    /// The bindings kept for them, if they still hold (`holds`). `pick` enters
    /// the materials anew where only those are others, and says which are of
    /// whole numbers.
    pub(crate) fn find(
        &self,
        holds: impl FnOnce(&mut RunAnswers) -> bool,
        pick: impl FnOnce() -> Option<Vec<bool>>,
    ) -> Option<ImageBindings> {
        RUN.with_borrow_mut(|run| {
            let mut programs = false;
            let Some(k) = run.kept.iter_mut().find(|k| {
                let same = k.program == self.program;
                programs |= same;
                same && k.tables == self.tables
            }) else {
                count(3 + usize::from(programs));
                return None;
            };
            if !holds(&mut k.answers) {
                count(5);
                return None;
            }
            // (Materials others pushed out are entered again as well.)
            let other = k.numbers != self.numbers;
            if std::mem::take(&mut k.answers.renewed) || other {
                if pick().as_ref() != Some(&k.whole) {
                    count(6);
                    return None;
                }
                if other {
                    k.numbers.clone_from(&self.numbers);
                    count(1);
                }
            }
            count(0);
            Some(k.bindings.clone())
        })
    }

    pub(crate) fn keep(self, whole: Vec<bool>, answers: RunAnswers, bindings: &ImageBindings) {
        let new = Kept {
            program: self.program,
            tables: self.tables,
            numbers: self.numbers,
            whole,
            answers,
            bindings: bindings.clone(),
        };
        RUN.with_borrow_mut(|run| {
            let same = |k: &Kept| k.program == new.program && k.tables == new.tables;
            if let Some(k) = run.kept.iter().position(same) {
                run.kept[k] = new;
            } else if run.kept.len() < KEPT {
                run.kept.push(new);
            } else {
                run.kept[run.next] = new;
                run.next = (run.next + 1) % KEPT;
            }
        });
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
        let asked = |t: u32, n: u32| Asked {
            program: (std::ptr::null(), 1, 2),
            tables: vec![t],
            numbers: vec![n],
        };
        let b = ImageBindings::default();
        end();
        asked(1, 1).keep(vec![false], RunAnswers::default(), &b);
        let same = || -> Option<Vec<bool>> { panic!("the same material") };
        assert!(asked(1, 1).find(|_| true, same).is_some());
        assert!(asked(2, 1).find(|_| true, same).is_none());
        assert!(asked(1, 1).find(|_| false, same).is_none());
        assert!(asked(1, 2).find(|_| true, || Some(vec![true])).is_none());
        assert!(asked(1, 2).find(|_| true, || None).is_none());
        assert!(asked(1, 2).find(|_| true, || Some(vec![false])).is_some());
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
                Some(vec![false])
            };
            assert!(asked(1, 2).find(left, again).is_some());
        }
        assert_eq!(entered.get(), 1);
        end();
        assert!(asked(1, 2).find(|_| true, same).is_none());
    }
}
