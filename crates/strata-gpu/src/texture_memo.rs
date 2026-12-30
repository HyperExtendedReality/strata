//! The answers of the last texture binds: a T# bound again, with nothing
//! having happened to its memory since, reads the view it read before.
//!
//! A frame binds some 45,000 sampled images, a few thousand of them different ones, and each went
//! through the cache's whole judgement: its key, the depth target of the same memory, the owed
//! images over it (run G294: a fifth of the replay thread; the render targets read back through
//! another T# alone 29 ms a frame). An answer kept per descriptor table would not hold: a title
//! rewrites its tables unseen, so they are kept per T#, by its words.
//!
//! What may change an answer is told by `TextureCache::touch`, as for the
//! table of looked-up textures; the title's own writes by the watch's token,
//! asked for at each bind as before.

use super::*;

/// Memory is told apart in pieces of this size, and pieces this many apart
/// count as one.
const PIECE_SHIFT: u32 = 18;
const PIECES: usize = 1 << 14;
/// Answers kept: [`WAYS`] places for each hash. With one place each, a few
/// thousand T#s a frame put some fifth of them in another's place, and two
/// that were bound in turn were worked out in full each time.
const SETS: usize = 1 << 14;
const WAYS: usize = 2;
/// In a release build one of so many answers is worked out again as well.
const CHECK_ONE_OF: u64 = 4096;

/// When something last happened to each piece of memory.
pub(super) struct Stamps {
    pieces: Box<[u64]>,
    all: u64,
    now: u64,
}

impl Default for Stamps {
    fn default() -> Self {
        Self {
            pieces: vec![0; PIECES].into(),
            all: 0,
            now: 0,
        }
    }
}

impl Stamps {
    fn pieces(base: u64, len: u64) -> Option<impl Iterator<Item = usize>> {
        let first = base >> PIECE_SHIFT;
        let last = base.saturating_add(len.max(1) - 1) >> PIECE_SHIFT;
        (last - first < PIECES as u64).then(|| (first..=last).map(|p| p as usize % PIECES))
    }

    pub(super) fn note(&mut self, base: u64, len: u64) {
        self.now += 1;
        match Self::pieces(base, len) {
            Some(at) => at.for_each(|p| self.pieces[p] = self.now),
            None => self.all = self.now,
        }
    }

    fn quiet_since(&self, base: u64, len: u64, since: u64) -> bool {
        self.all <= since
            && Self::pieces(base, len).is_some_and(|mut at| at.all(|p| self.pieces[p] <= since))
    }
}

/// One answer.
#[derive(Clone, Copy)]
struct Answer {
    words: [u32; 8],
    dim: ImageDim,
    view: vk::ImageView,
    /// The image read, and its memory.
    slot: u32,
    base: u64,
    len: u64,
    /// The watch's token of the image's bytes, where they are title memory's.
    token: Option<(u64, u64)>,
    /// Global watch epoch when `token` was last verified (`0` = unverified).
    watch_epoch: u64,
    since: u64,
    /// The second the evictor last heard of it.
    sec: u64,
}

pub(super) struct Memo {
    /// Tiny direct-mapped hot cache checked before hashing into `places`.
    hot: [Option<Answer>; 64],
    /// Sets of [`WAYS`], the last asked for or made first.
    places: Vec<Option<Answer>>,
    given: u64,
    /// Batched hit counter flushed to `GIVEN` / `WATCHED_CLEAN` every 64 hits.
    given_pending: u64,
    /// Monotonic counter bumped whenever a new answer is inserted into `Memo`
    /// (or a new texture entry is created), used by `write_back_later` to elide
    /// redundant `touch()` calls within the same render pass.
    pub(super) insert_seq: u64,
    /// The T#s [`TextureCache::name_unkept`] named, and how often each of
    /// those not named was worked out in full.
    named: Vec<[u32; 8]>,
    unkept: HashMap<[u32; 8], u32>,
    /// Between [`TextureCache::run_begin`] and `run_end`, as long as all
    /// images bound are known to stay; their memory; and since when.
    run: bool,
    run_ranges: Vec<(u64, u64)>,
    /// What their tables put in the table of looked-up textures.
    run_entries: table::Names,
    run_since: u64,
}

impl Default for Memo {
    fn default() -> Self {
        Self {
            hot: [None; 64],
            places: Vec::new(),
            given: 0,
            given_pending: 0,
            insert_seq: 1,
            named: Vec::new(),
            unkept: HashMap::default(),
            run: false,
            run_ranges: Vec::new(),
            run_entries: table::Names::new(),
            run_since: 0,
        }
    }
}

/// What the images one draw bound depend on ([`TextureCache::run_end`]).
#[derive(Clone, Debug, Default)]
pub struct RunAnswers {
    ranges: Box<[(u64, u64)]>,
    since: u64,
    drops: u64,
    /// The entries of the table of looked-up textures its tables put in (the
    /// materials it picks by number are not among them).
    pub(super) entries: Box<[(u32, u64)]>,
    /// Entries went since it was made or last asked for, none of these: the
    /// materials have to be entered again.
    pub renewed: bool,
}

#[inline]
fn hot_slot(words: &[u32; 8], dim: ImageDim) -> usize {
    (words[0] ^ words[1].rotate_left(7) ^ words[4].rotate_left(13) ^ (dim as u32)) as usize & 63
}

impl Memo {
    fn set(&mut self, at: usize) -> &mut [Option<Answer>] {
        if self.places.is_empty() {
            self.places.resize(SETS * WAYS, None);
        }
        &mut self.places[at * WAYS..(at + 1) * WAYS]
    }

    /// Checks the 16-entry hot cache before hashing into `places`.
    #[inline]
    fn find_fast(&mut self, words: &[u32; 8], dim: ImageDim) -> Option<&mut Answer> {
        let idx = hot_slot(words, dim);
        self.hot[idx]
            .as_mut()
            .filter(|a| a.words == *words && a.dim == dim)
    }

    /// The answer kept for these words, now first of its set.
    fn find(&mut self, at: usize, words: &[u32; 8], dim: ImageDim) -> Option<&mut Answer> {
        let copied = {
            let set = self.set(at);
            let way = set.iter().position(|a| {
                a.as_ref()
                    .is_some_and(|a| a.words == *words && a.dim == dim)
            })?;
            if way != 0 {
                set[..=way].rotate_right(1);
            }
            set[0]
        };
        self.hot[hot_slot(words, dim)] = copied;
        self.places[at * WAYS].as_mut()
    }

    /// Keeps `new` for these words in front, in place of what was kept for
    /// them, else of the one longest not asked for. `None`: only forgets.
    fn keep(&mut self, at: usize, words: &[u32; 8], dim: ImageDim, new: Option<Answer>) {
        if new.is_some() {
            self.insert_seq = self.insert_seq.wrapping_add(1);
        }
        let hslot = hot_slot(words, dim);
        if self.hot[hslot]
            .as_ref()
            .is_some_and(|a| a.words == *words && a.dim == dim)
        {
            self.hot[hslot] = new;
        } else if let Some(ans) = new {
            self.hot[hslot] = Some(ans);
        }
        let set = self.set(at);
        let same = set
            .iter()
            .position(|a| a.is_some_and(|a| a.words == *words && a.dim == dim));
        match (same, new) {
            (Some(way), None) => set[way] = None,
            (None, None) => {}
            (way, Some(new)) => {
                set[..=way.unwrap_or(WAYS - 1)].rotate_right(1);
                set[0] = Some(new);
            }
        }
    }
}

fn place(words: &[u32; 8], dim: ImageDim) -> usize {
    let mut h = dim as u64;
    for w in words.chunks_exact(2) {
        h = (h ^ (u64::from(w[0]) | u64::from(w[1]) << 32))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29);
    }
    (h ^ (h >> 32)) as usize % SETS
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_TEX_MEMO").map_or(true, |v| v.trim() != "0"))
}

static GIVEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WRONG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Why a bind was worked out in full ([`memo_misses`]).
static MISSED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn missed(why: usize) {
    MISSED[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Binds worked out in full since the last call: no answer kept for the
/// words; something the cache did to the memory since; the title wrote it;
/// and of all those, the ones whose answer could not be kept.
pub fn memo_misses() -> [u64; 4] {
    std::array::from_fn(|i| MISSED[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Answers given since the last call, and of those worked out again as well,
/// the ones that came out otherwise.
pub fn memo_counts() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [GIVEN.swap(0, Relaxed), WRONG.swap(0, Relaxed)]
}

/// What the full judgement must leave alone where an answer was right.
type State = Option<(u32, u64, bool)>;

impl TextureCache {
    fn memo_state(&self, slot: u32) -> State {
        let e = self.textures.get(self.key_by_slot.get(&slot)?)?;
        Some((e.reuploads, e.wb_synced_gen, e.dirty))
    }

    /// [`Self::texture_dim`] of a sampled image, by its last answer while
    /// that holds.
    ///
    /// `keep`: remember the answer worked out. The table of looked-up
    /// textures does not: it looks at tens of thousands of entries when the
    /// title streams, which put the draws' own answers out.
    pub(super) fn sampled_view(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        dim: ImageDim,
        read: ReadFn<'_>,
        keep: bool,
    ) -> Result<vk::ImageView, TextureError> {
        self.sampled_view_counted(runner, words, dim, read, keep)
            .map(|(v, _)| v)
    }

    /// Like [`Self::sampled_view`], also returning whether the answer came from
    /// the clean memo hit path.
    pub(super) fn sampled_view_counted(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        dim: ImageDim,
        read: ReadFn<'_>,
        keep: bool,
    ) -> Result<(vk::ImageView, bool), TextureError> {
        if !enabled() {
            if keep {
                self.note_run(None);
            }
            return self
                .judge(runner, words, false, dim, read)
                .map(|v| (v, false));
        }
        if !self.dirty_is_clean() {
            self.settle_dirty_log();
        }
        if !self.pending_part_copies.is_empty() {
            self.flush_part_copies(runner);
        }
        let mut at = None;
        // Check tiny hot cache before computing the full hash into `places`.
        let kept = match self.memo.find_fast(&words, dim) {
            Some(a) => Some(a),
            None => {
                let p = place(&words, dim);
                at = Some(p);
                self.memo.find(p, &words, dim)
            }
        };
        let none = kept.is_none();
        let clock_sec = self.clock_sec;
        let cur_watch_ep = super::current_watch_epoch();
        let known = kept.filter(|a| {
            let quiet = self.stamps.quiet_since(a.base, a.len, a.since);
            let same = quiet
                && a.token.is_none_or(|(len, tok)| {
                    (cur_watch_ep != 0 && (tok & 1) == 0 && a.watch_epoch == cur_watch_ep)
                        || WATCH
                            .get()
                            .is_some_and(|w| (w.token)(a.base, len) == Some(tok))
                });
            if keep && !same {
                missed(if quiet { 2 } else { 1 });
            }
            same
        });
        let known = known.map(|a| {
            a.watch_epoch = cur_watch_ep;
            let heard = std::mem::replace(&mut a.sec, clock_sec);
            (a.view, a.slot, heard != clock_sec, (a.base, a.len))
        });
        if keep && none {
            missed(0);
        }
        if let Some((known, slot, unheard, range)) = known {
            if keep {
                self.note_run(Some(range));
            }
            self.clean_skips += 1;
            self.memo.given += 1;
            if cfg!(test) {
                bind_stats::watched_clean();
                GIVEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.memo.given_pending += 1;
                if self.memo.given_pending >= 64 {
                    let n = std::mem::take(&mut self.memo.given_pending);
                    bind_stats::watched_clean_n(n);
                    GIVEN.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                }
            }
            if self.memo.given % 4096 == 0 {
                self.clock_sec = self.epoch.elapsed().as_secs();
            }
            if unheard {
                self.evictor.on_gpu_read(slot, clock_sec);
            }
            if !cfg!(debug_assertions) && self.memo.given % CHECK_ONE_OF != 0 {
                return Ok((known, true));
            }
            let before = self.memo_state(slot);
            let view = self.judge(runner, words, false, dim, read);
            let after = self.memo_state(slot);
            if view.as_ref().ok() != Some(&known) || before != after {
                WRONG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    eprintln!(
                        "[strata-gpu] a remembered texture answer was out of date: T# {words:08x?} \
                         {dim:?}, {before:?} then {after:?}, same view {}",
                        view.as_ref().ok() == Some(&known)
                    );
                }
                debug_assert!(false, "a remembered texture answer was out of date");
                self.memo
                    .keep(at.unwrap_or_else(|| place(&words, dim)), &words, dim, None);
            }
            return view.map(|v| (v, true));
        }
        let view = match self.judge(runner, words, false, dim, read) {
            Ok(view) => view,
            Err(e) => {
                if keep {
                    self.note_run(None);
                }
                return Err(e);
            }
        };
        if keep {
            let answer = self.answer(words, dim, view);
            self.note_run(answer.map(|a| (a.base, a.len)));
            if answer.is_none() {
                missed(3);
                self.name_unkept(&words, dim);
            }
            self.memo.keep(
                at.unwrap_or_else(|| place(&words, dim)),
                &words,
                dim,
                answer,
            );
        }
        Ok((view, false))
    }

    /// Notes the memory of every image bound from here on, up to
    /// [`Self::run_end`].
    pub fn run_begin(&mut self) {
        self.memo.run_since = self.stamps.now;
        self.memo.run_ranges.clear();
        self.memo.run_entries.clear();
        self.memo.run = true;
    }

    /// What must stay as it is for the images bound since [`Self::run_begin`]
    /// to be the answer again. `None` where one of them may change with
    /// nobody telling.
    pub fn run_end(&mut self) -> Option<RunAnswers> {
        let drops = self.lookup_drops();
        std::mem::take(&mut self.memo.run).then(|| RunAnswers {
            ranges: self.memo.run_ranges.as_slice().into(),
            since: self.memo.run_since,
            drops,
            entries: self.memo.run_entries.as_slice().into(),
            renewed: false,
        })
    }

    /// Whether they still are. The title's own writes are not asked for:
    /// that is for the caller, who knows how long ago it was.
    pub fn run_holds(&mut self, a: &mut RunAnswers) -> bool {
        self.settle_dirty_log();
        let drops = self.lookup_drops();
        if a.drops != drops {
            if !self.lookup_still_there(&a.entries) {
                return false;
            }
            a.drops = drops;
            a.renewed = true;
        }
        let quiet = self.stamps.now == a.since
            || a.ranges
                .iter()
                .all(|&(base, len)| self.stamps.quiet_since(base, len, a.since));
        if quiet {
            a.since = self.stamps.now;
        }
        quiet
    }

    fn note_run(&mut self, range: Option<(u64, u64)>) {
        if !self.memo.run {
            return;
        }
        match range {
            Some(r) if self.memo.run_ranges.contains(&r) => {}
            Some(r) => self.memo.run_ranges.push(r),
            None => self.memo.run = false,
        }
    }

    pub(super) fn note_run_entries(&mut self, names: &[(u32, u64)]) {
        if self.memo.run {
            self.memo.run_entries.extend_from_slice(names);
        }
    }

    pub(super) fn settle_dirty_log(&mut self) {
        let quiet = match &self.dirty {
            Some(q) => q.is_empty(),
            None => crate::dirty_log::sharded_generation() == self.last_dirty_gen,
        };
        if !quiet {
            self.apply_dirty_log();
        }
    }

    /// Names the first few T#s whose answers can never be kept (a new image
    /// has none for its first binds): some 1,600 binds a frame of run G304
    /// were worked out in full for that.
    fn name_unkept(&mut self, words: &[u32; 8], dim: ImageDim) {
        if self.memo.named.len() >= 24 || self.memo.named.contains(words) {
            return;
        }
        if self.memo.unkept.len() >= 4096 {
            self.memo.unkept.clear();
        }
        let times = self.memo.unkept.entry(*words).or_default();
        *times += 1;
        if *times < 256 {
            return;
        }
        self.memo.named.push(*words);
        let d = ImageDescriptor::decode(*words);
        let own = self.last_judged.and_then(|k| self.textures.get(&k));
        eprintln!(
            "[strata-gpu] texture answer not kept: {dim:?} of {:?} {:#x} format {} {}x{}x{} \
             levels {}..{}; own image {:?}, {} images at its address, {} owed over it",
            d.kind,
            d.base_address,
            d.format,
            d.width,
            d.height,
            d.depth,
            d.base_level,
            d.last_level,
            own.map(|e| (e.dirty, e.pending.is_some(), e.watch.is_some())),
            self.by_base.get(&d.base_address).map_or(0, |l| l.len()),
            self.late_wb_over(d.base_address, 1).count()
        );
    }

    /// What to remember of `view`, just given for the T# `words`: nothing
    /// where the next bind may have work to do though nobody tells.
    fn answer(&self, words: [u32; 8], dim: ImageDim, view: vk::ImageView) -> Option<Answer> {
        let gives = |e: &Entry| {
            let i = &e.image;
            [Some(i), i.twin.as_deref(), i.swizzled.as_deref()]
                .into_iter()
                .flatten()
                .any(|i| i.view_for(dim) == Some(view))
        };
        let d = ImageDescriptor::decode(words);
        let k = &self.last_judged?;
        let own = self.textures.get(k).filter(|e| gives(e));
        let mut token = None;
        let e = match own {
            Some(e) => {
                let len = e.footprint as u64;
                // The stencil of a depth target, copied since it was drawn to
                // last: whatever is drawn there again says so.
                let stencil = d.format == 5
                    && self.by_base.get(&d.base_address).is_some_and(|l| {
                        l.iter().any(|(ok, _)| {
                            ok.1 != 0
                                && self.textures.get(ok).is_some_and(|s| {
                                    s.written_gen != 0 && s.written_gen <= e.wb_synced_gen
                                })
                        })
                    });
                if !stencil
                    && self
                        .late_wb_over(e.base_address, len.max(e.tight_len))
                        .any(|w| {
                            w.epoch > e.wb_synced_gen
                                && w.conflicts(k, e.base_address, len, e.tight_len)
                        })
                {
                    return None;
                }
                // It holds a copy of an owed image, no older than that one:
                // title memory has nothing to say about it.
                let copied = stencil
                    || self
                        .late_wb_over(e.base_address, len.max(e.tight_len))
                        .any(|w| {
                            w.epoch <= e.wb_synced_gen
                                && w.conflicts(k, e.base_address, len, e.tight_len)
                        });
                if !copied && !self.late_wb_keys.contains(k) {
                    match (e.watch, WATCH.get()) {
                        (Some((tok, _)), Some(w)) => {
                            if (w.token)(e.base_address, len) != Some(tok) {
                                return None;
                            }
                            token = Some((len, tok));
                        }
                        // As the bind path itself: seen clean, and whatever
                        // makes it stale says so.
                        _ if e.clean_epoch == self.bind_epoch => {}
                        _ => return None,
                    }
                }
                e
            }
            // The image of another T# of the same memory.
            None => self
                .by_base
                .get(&d.base_address)?
                .iter()
                .filter_map(|(ok, _)| {
                    let e = self.textures.get(ok)?;
                    // Its own write-back is owed, or it is the depth target.
                    (gives(e) && (self.late_wb_keys.contains(ok) || ok.1 != 0)).then_some(e)
                })
                .next()?,
        };
        if e.pending.is_some() || e.dirty {
            return None;
        }
        Some(Answer {
            words,
            dim,
            view,
            slot: e.slot,
            base: e.base_address,
            len: (e.footprint as u64).max(e.tight_len),
            token,
            watch_epoch: 0,
            since: self.stamps.now,
            sec: self.clock_sec,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_of_memory_is_quiet_until_something_happens_to_it() {
        let mut s = Stamps::default();
        s.note(0x10_0000, 0x1000);
        let since = s.now;
        assert!(s.quiet_since(0x10_0000, 0x8_0000, since));
        s.note(0x900_0000, 0x1000);
        assert!(s.quiet_since(0x10_0000, 0x8_0000, since));
        // The last byte of the range is in the piece written.
        s.note(0x17_ffff, 1);
        assert!(!s.quiet_since(0x10_0000, 0x8_0000, since));
        let since = s.now;
        assert!(s.quiet_since(0x10_0000, 0x8_0000, since));
        s.note(0, u64::MAX);
        assert!(!s.quiet_since(0x10_0000, 0x8_0000, since));
        // A range too long to be told apart is never quiet.
        assert!(!s.quiet_since(0, u64::MAX, s.now));
        s.note(u64::MAX, 0);
    }

    fn answer(words: [u32; 8], base: u64) -> Answer {
        Answer {
            words,
            dim: ImageDim::D2,
            view: vk::ImageView::null(),
            slot: 0,
            base,
            len: 1,
            token: None,
            watch_epoch: 0,
            since: 0,
            sec: 0,
        }
    }

    #[test]
    fn two_answers_of_one_hash_are_both_kept() {
        let mut m = Memo::default();
        let w = |n: u32| [n; 8];
        let base = |m: &mut Memo, n| m.find(7, &w(n), ImageDim::D2).map(|a| a.base);
        m.keep(7, &w(1), ImageDim::D2, Some(answer(w(1), 10)));
        m.keep(7, &w(2), ImageDim::D2, Some(answer(w(2), 20)));
        assert_eq!(base(&mut m, 1), Some(10));
        assert_eq!(base(&mut m, 2), Some(20));
        // Another class of the same words is another answer.
        assert!(m.find(7, &w(1), ImageDim::D3).is_none());
        // A third takes the place of the one longest not asked for.
        m.keep(7, &w(3), ImageDim::D2, Some(answer(w(3), 30)));
        assert_eq!(base(&mut m, 1), None);
        assert_eq!(base(&mut m, 2), Some(20));
        assert_eq!(base(&mut m, 3), Some(30));
        // A newer answer replaces its own, not the other.
        m.keep(7, &w(2), ImageDim::D2, Some(answer(w(2), 21)));
        assert_eq!(base(&mut m, 3), Some(30));
        assert_eq!(base(&mut m, 2), Some(21));
        m.keep(7, &w(2), ImageDim::D2, None);
        assert_eq!(base(&mut m, 2), None);
        assert_eq!(base(&mut m, 3), Some(30));
    }

    #[test]
    fn a_place_tells_words_and_class_apart() {
        let mut w = [0x1234u32, 5, 6, 7, 8, 9, 10, 11];
        let a = place(&w, ImageDim::D2);
        assert_ne!(a, place(&w, ImageDim::D2Array));
        w[7] ^= 1;
        assert_ne!(a, place(&w, ImageDim::D2));
    }
}
