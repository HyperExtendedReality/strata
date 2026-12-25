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
/// Answers kept: one place for each hash.
const PLACES: usize = 1 << 14;
/// In a release build one of so many answers is worked out again as well.
const CHECK_ONE_OF: u64 = 512;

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
    since: u64,
    /// The second the evictor last heard of it.
    sec: u64,
}

#[derive(Default)]
pub(super) struct Memo {
    places: Vec<Option<Answer>>,
    given: u64,
}

fn place(words: &[u32; 8], dim: ImageDim) -> usize {
    let mut h = dim as u64;
    for w in words.chunks_exact(2) {
        h = (h ^ (u64::from(w[0]) | u64::from(w[1]) << 32))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29);
    }
    (h ^ (h >> 32)) as usize % PLACES
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_TEX_MEMO").map_or(true, |v| v.trim() != "0"))
}

static GIVEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WRONG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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
    pub(super) fn sampled_view(
        &mut self,
        runner: &ComputeRunner,
        words: [u32; 8],
        dim: ImageDim,
        read: ReadFn<'_>,
    ) -> Result<vk::ImageView, TextureError> {
        if !enabled() {
            return self.judge(runner, words, false, dim, read);
        }
        let quiet = match &self.dirty {
            Some(q) => q.is_empty(),
            None => crate::dirty_log::sharded_generation() == self.last_dirty_gen,
        };
        if !quiet {
            self.apply_dirty_log();
        }
        let at = place(&words, dim);
        if self.memo.places.is_empty() {
            self.memo.places.resize(PLACES, None);
        }
        let known = self.memo.places[at].filter(|a| {
            a.words == words
                && a.dim == dim
                && self.stamps.quiet_since(a.base, a.len, a.since)
                && a.token.is_none_or(|(len, tok)| {
                    WATCH
                        .get()
                        .is_some_and(|w| (w.token)(a.base, len) == Some(tok))
                })
        });
        if let Some(a) = known {
            self.clean_skips += 1;
            bind_stats::watched_clean();
            self.memo.given += 1;
            GIVEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.memo.given % 4096 == 0 {
                self.clock_sec = self.epoch.elapsed().as_secs();
            }
            if a.sec != self.clock_sec {
                self.evictor.on_gpu_read(a.slot, self.clock_sec);
                if let Some(p) = &mut self.memo.places[at] {
                    p.sec = self.clock_sec;
                }
            }
            if !cfg!(debug_assertions) && self.memo.given % CHECK_ONE_OF != 0 {
                return Ok(a.view);
            }
            let before = self.memo_state(a.slot);
            let view = self.judge(runner, words, false, dim, read);
            let after = self.memo_state(a.slot);
            if view.as_ref().ok() != Some(&a.view) || before != after {
                WRONG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    eprintln!(
                        "[strata-gpu] a remembered texture answer was out of date: T# {words:08x?} \
                         {dim:?} at {:#x}+{:#x} (token {}), {before:?} then {after:?}, same view {}",
                        a.base,
                        a.len,
                        a.token.is_some(),
                        view.as_ref().ok() == Some(&a.view)
                    );
                }
                debug_assert!(false, "a remembered texture answer was out of date");
                self.memo.places[at] = None;
            }
            return view;
        }
        let view = self.judge(runner, words, false, dim, read)?;
        self.memo.places[at] = self.answer(words, dim, view);
        Ok(view)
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
                if self
                    .late_wb_over(e.base_address, len.max(e.tight_len))
                    .any(|w| {
                        w.epoch > e.wb_synced_gen
                            && w.conflicts(k, e.base_address, len, e.tight_len)
                    })
                {
                    return None;
                }
                if !self.late_wb_keys.contains(k) {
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

    #[test]
    fn a_place_tells_words_and_class_apart() {
        let mut w = [0x1234u32, 5, 6, 7, 8, 9, 10, 11];
        let a = place(&w, ImageDim::D2);
        assert_ne!(a, place(&w, ImageDim::D2Array));
        w[7] ^= 1;
        assert_ne!(a, place(&w, ImageDim::D2));
    }
}
