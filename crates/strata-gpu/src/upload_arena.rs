//! Upload memory for images cut from a few large mapped buffers.
//!
//! A buffer of its own for every upload costs a `vkAllocateMemory` and a map
//! on each pool miss: while a scene streams in, a quarter of the replay
//! thread waited there. Pieces of up to [`PIECE_MOST`] bytes are appended to
//! [`ARENA`]-byte arenas instead. An arena starts over only when no piece of
//! it is out and it is not the one being filled.
//!
//! A piece is given back by the value ([`ComputeRunner::retire_staging`]),
//! where a staging buffer would go back to the pool: with the batch that
//! records the copy, or once the copy has been waited for. A piece that is
//! only dropped stays out for good: its arena is never written again, which
//! wastes memory but cannot change bytes the card has yet to read.

use crate::runner::{BdaBuffer, ComputeRunner, KeptBuffer};
use ash::vk;
use std::time::{Duration, Instant};

/// Bytes of an arena.
pub(crate) const ARENA: u64 = 16 << 20;
/// Larger uploads get a buffer of their own.
pub(crate) const PIECE_MOST: u64 = 4 << 20;
/// A copy's buffer offset must be a multiple of 4 and of the texel block
/// size: 768 is one of 256 and of the 12-byte formats too.
const ALIGN: u64 = 768;
/// Arenas at most, 256 MiB of system memory.
const MOST: usize = 16;
/// Idle arenas kept however long they lie.
const SPARES: usize = 4;
/// How long an arena beyond [`SPARES`] lies idle before it is freed.
const IDLE: Duration = Duration::from_secs(10);

struct Arena<B> {
    backing: B,
    used: u64,
    /// Pieces cut and not given back.
    out: u32,
    idle_since: Instant,
}

/// Why [`Arenas::cut`] gave no piece.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum NoRoom {
    /// Make an arena, [`Arenas::add`] it and cut again.
    Want,
    /// All [`MOST`] are in use: upload some other way.
    Full,
}

/// The bookkeeping of the arenas, over what backs them.
pub(crate) struct Arenas<B> {
    /// Places stay put: pieces out name them.
    slots: Vec<Option<Arena<B>>>,
    /// The arena being filled.
    open: Option<usize>,
}

impl<B> Default for Arenas<B> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            open: None,
        }
    }
}

impl<B> Arenas<B> {
    /// Cuts `len` bytes: the arena's place and the offset in it.
    pub(crate) fn cut(&mut self, len: u64) -> Result<(usize, u64), NoRoom> {
        let len = len.max(1).next_multiple_of(ALIGN);
        debug_assert!(len <= ARENA);
        let fits = |a: &Arena<B>| a.used + len <= ARENA;
        let i = match self.open {
            Some(i) if self.slots[i].as_ref().is_some_and(fits) => i,
            _ => {
                let free = |(i, a): (usize, &Option<Arena<B>>)| {
                    a.as_ref().is_some_and(|a| a.out == 0).then_some(i)
                };
                let Some(i) = self.slots.iter().enumerate().find_map(free) else {
                    let full = self.slots.iter().flatten().count() >= MOST;
                    return Err(if full { NoRoom::Full } else { NoRoom::Want });
                };
                self.slots[i].as_mut().expect("a free arena").used = 0;
                self.open = Some(i);
                i
            }
        };
        let a = self.slots[i].as_mut().expect("the open arena");
        let at = a.used;
        a.used += len;
        a.out += 1;
        Ok((i, at))
    }

    /// Takes a new arena, unless there are [`MOST`] already.
    pub(crate) fn add(&mut self, backing: B, now: Instant) -> Result<(), B> {
        if self.slots.iter().flatten().count() >= MOST {
            return Err(backing);
        }
        let arena = Some(Arena {
            backing,
            used: 0,
            out: 0,
            idle_since: now,
        });
        match self.slots.iter().position(Option::is_none) {
            Some(i) => self.slots[i] = arena,
            None => self.slots.push(arena),
        }
        Ok(())
    }

    pub(crate) fn backing(&self, i: usize) -> &B {
        &self.slots[i]
            .as_ref()
            .expect("an arena with a piece out")
            .backing
    }

    /// A piece of arena `i` is read no more.
    pub(crate) fn release(&mut self, i: usize, now: Instant) {
        let a = self.slots[i].as_mut().expect("an arena with a piece out");
        a.out -= 1;
        if a.out == 0 {
            a.idle_since = now;
        }
    }

    /// Takes out the arenas beyond [`SPARES`] idle for [`IDLE`].
    pub(crate) fn trim(&mut self, now: Instant) -> Vec<B> {
        let open = self.open;
        let mut spare = 0;
        let mut out = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let Some(a) = slot.as_ref().filter(|a| a.out == 0 && Some(i) != open) else {
                continue;
            };
            spare += 1;
            if spare > SPARES && now.saturating_duration_since(a.idle_since) >= IDLE {
                out.push(slot.take().expect("looked at").backing);
            }
        }
        out
    }

    /// Takes out every arena with no piece out, the open one too.
    pub(crate) fn take_idle(&mut self) -> Vec<B> {
        let mut out = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|a| a.out == 0) {
                out.push(slot.take().expect("looked at").backing);
                if self.open == Some(i) {
                    self.open = None;
                }
            }
        }
        out
    }

    /// Takes out every arena, for a device that is idle or lost.
    pub(crate) fn take_all(&mut self) -> Vec<B> {
        self.open = None;
        self.slots.drain(..).flatten().map(|a| a.backing).collect()
    }

    #[cfg(test)]
    fn pieces_out(&self) -> u32 {
        self.slots.iter().flatten().map(|a| a.out).sum()
    }
}

/// A piece of an arena holding one upload's bytes. Not `Clone`: it is given
/// back once.
#[must_use]
pub(crate) struct Piece {
    arena: usize,
    buffer: vk::Buffer,
    offset: u64,
    bda: u64,
    len: u64,
}

/// The bytes of one upload, where the card reads them from.
#[must_use]
pub(crate) enum Staging {
    Piece(Piece),
    Buffer(BdaBuffer),
}

impl Staging {
    pub(crate) fn buffer(&self) -> vk::Buffer {
        match self {
            Self::Piece(p) => p.buffer,
            Self::Buffer(b) => b.buffer,
        }
    }

    /// Where the bytes begin in [`Self::buffer`].
    pub(crate) fn offset(&self) -> u64 {
        match self {
            Self::Piece(p) => p.offset,
            Self::Buffer(_) => 0,
        }
    }

    /// The address of the first byte.
    pub(crate) fn bda(&self) -> u64 {
        match self {
            Self::Piece(p) => p.bda,
            Self::Buffer(b) => b.bda,
        }
    }

    pub(crate) fn size(&self) -> u64 {
        match self {
            Self::Piece(p) => p.len,
            Self::Buffer(b) => b.size,
        }
    }

    /// `regions`, laid out from the first byte, as they are in the buffer.
    pub(crate) fn place(&self, regions: &[vk::BufferImageCopy]) -> Vec<vk::BufferImageCopy> {
        let offset = self.offset();
        regions
            .iter()
            .map(|r| r.buffer_offset(r.buffer_offset + offset))
            .collect()
    }
}

/// `STRATA_UPLOAD_ARENAS=0`: every upload gets a buffer of its own.
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(crate::envx::var("STRATA_UPLOAD_ARENAS").as_deref(), Ok("0")))
}

impl ComputeRunner {
    /// `src` copied into a piece of an arena; `None` where it is too large,
    /// or there is no arena to be had.
    pub(crate) fn arena_staging(&self, src: &[u8]) -> Option<Staging> {
        let len = src.len() as u64;
        if len > PIECE_MOST || !enabled() {
            return None;
        }
        let lock = || self.upload_arenas.lock().unwrap_or_else(|e| e.into_inner());
        let piece = loop {
            let mut arenas = lock();
            match arenas.cut(len) {
                Ok((arena, offset)) => {
                    let b = &arenas.backing(arena).0;
                    // SAFETY: the piece lies inside the arena's mapping, and
                    // no other piece out overlaps it.
                    let at = unsafe { b.ptr.add(offset as usize) };
                    let piece = Piece {
                        arena,
                        buffer: b.buffer,
                        offset,
                        bda: b.bda + offset,
                        len: len.max(1).next_multiple_of(ALIGN),
                    };
                    drop(arenas);
                    // SAFETY: as above; `len` bytes of it.
                    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), at, src.len()) };
                    break piece;
                }
                Err(NoRoom::Full) => return None,
                Err(NoRoom::Want) => {
                    // Made with the lock free: a refused allocation reclaims,
                    // which takes it.
                    drop(arenas);
                    let new = self
                        .alloc_bda_buffer_with_usage(ARENA, vk::BufferUsageFlags::empty())
                        .ok()?;
                    let added = lock().add(KeptBuffer(new), Instant::now());
                    if let Err(extra) = added {
                        self.destroy_bda_buffer_now(extra.0);
                    }
                }
            }
        };
        Some(Staging::Piece(piece))
    }

    /// Gives staging memory back: with this thread's batch when it has work
    /// recorded, else now, its copy having been waited for.
    pub(crate) fn retire_staging(&self, staging: Staging) {
        match staging {
            Staging::Buffer(b) => self.recycle_staging_buffer(b),
            Staging::Piece(p) => {
                if let Some(p) = self.keep_piece_while_pending(p) {
                    self.release_piece(p);
                }
            }
        }
    }

    /// Nothing reads `piece` any more.
    pub(crate) fn release_piece(&self, piece: Piece) {
        let out = {
            let mut arenas = self.upload_arenas.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            arenas.release(piece.arena, now);
            arenas.trim(now)
        };
        for b in out {
            self.destroy_bda_buffer_now(b.0);
        }
    }

    /// Frees the arenas nothing reads, for an allocation that was refused.
    pub(crate) fn free_idle_upload_arenas(&self) {
        let idle = self
            .upload_arenas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_idle();
        for b in idle {
            self.destroy_bda_buffer_now(b.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arenas(n: usize) -> Arenas<usize> {
        let mut a = Arenas::default();
        for i in 0..n {
            a.add(i, Instant::now()).unwrap();
        }
        a
    }

    #[test]
    fn pieces_append_at_aligned_offsets() {
        let mut a = arenas(0);
        assert_eq!(a.cut(1), Err(NoRoom::Want));
        a.add(0, Instant::now()).unwrap();
        assert_eq!(a.cut(1), Ok((0, 0)));
        assert_eq!(a.cut(ALIGN + 1), Ok((0, ALIGN)));
        let (_, at) = a.cut(0).unwrap();
        assert_eq!(at, 3 * ALIGN);
        for multiple in [4, 16, 12, 256] {
            assert_eq!(at % multiple, 0);
        }
        assert_eq!(a.pieces_out(), 3);
    }

    #[test]
    fn an_arena_with_a_piece_out_is_never_rewound() {
        let mut a = arenas(1);
        let now = Instant::now();
        let held = a.cut(PIECE_MOST).unwrap();
        let rest: Vec<_> = (0..3).map(|_| a.cut(PIECE_MOST)).collect();
        // 4 MiB rounded to the alignment: three fit in 16 MiB, not four.
        assert_eq!(rest[2], Err(NoRoom::Want));
        for piece in rest.into_iter().flatten() {
            a.release(piece.0, now);
        }
        // One piece still out: full, so another arena is wanted.
        assert_eq!(a.cut(PIECE_MOST), Err(NoRoom::Want));
        a.release(held.0, now);
        assert_eq!(a.cut(PIECE_MOST), Ok((0, 0)));
    }

    #[test]
    fn the_open_arena_keeps_appending_after_its_pieces_return() {
        let mut a = arenas(1);
        let (i, _) = a.cut(10).unwrap();
        a.release(i, Instant::now());
        assert_eq!(a.cut(10), Ok((0, ALIGN)));
    }

    #[test]
    fn no_more_than_the_cap() {
        let mut a = arenas(MOST);
        assert!(a.add(MOST, Instant::now()).is_err());
        for _ in 0..MOST * 3 {
            a.cut(PIECE_MOST).unwrap();
        }
        assert_eq!(a.cut(PIECE_MOST), Err(NoRoom::Full));
    }

    #[test]
    fn spares_stay_and_the_rest_expire() {
        let mut a = arenas(SPARES + 3);
        let now = Instant::now();
        let held = a.cut(1).unwrap();
        assert!(a.trim(now).is_empty());
        // The open arena is no spare: two of the six others are over.
        assert_eq!(a.trim(now + IDLE * 2).len(), 2);
        assert_eq!(a.take_idle().len(), SPARES);
        a.release(held.0, now);
        assert_eq!(a.take_idle(), vec![0]);
        assert_eq!(a.cut(1), Err(NoRoom::Want));
    }

    fn out(runner: &ComputeRunner) -> u32 {
        runner.upload_arenas.lock().unwrap().pieces_out()
    }

    /// Uploads read back right, one after another and held in a batch: the
    /// pieces stay out until the batch that copies them has finished.
    #[test]
    fn uploads_from_an_arena_on_the_card() {
        let Ok(runner) = ComputeRunner::new() else {
            assert!(!crate::context::require_gpu_from_env());
            return;
        };
        if !enabled() {
            return;
        }
        let make = || {
            runner
                .create_image_2d(
                    vk::Format::R8G8B8A8_UNORM,
                    8,
                    4,
                    false,
                    vk::ComponentMapping::default(),
                )
                .unwrap()
        };
        let bytes = |k: u8| -> Vec<u8> { (0..128).map(|i| (i as u8).wrapping_mul(k)).collect() };
        let images = [make(), make(), make()];
        for (k, image) in images.iter().enumerate() {
            runner.upload_image(image, &bytes(3 + 2 * k as u8)).unwrap();
        }
        assert_eq!(out(&runner), 0);
        for (k, image) in images.iter().enumerate() {
            let got = runner.read_image(image, 128).unwrap();
            assert_eq!(got, bytes(3 + 2 * k as u8));
        }
        {
            let _batch = runner.open_batch_always();
            runner.deferrable(|| {
                for (k, image) in images.iter().enumerate() {
                    runner
                        .upload_image(image, &bytes(11 + 2 * k as u8))
                        .unwrap();
                }
            });
            assert_eq!(out(&runner), 3, "given back before the copies ran");
            runner.flush_batch().unwrap();
            assert_eq!(out(&runner), 0);
        }
        for (k, image) in images.iter().enumerate() {
            let got = runner.read_image(image, 128).unwrap();
            assert_eq!(got, bytes(11 + 2 * k as u8));
        }
        // On the transfer queue, the piece is out until the upload is finished.
        if let Some(pending) = runner
            .upload_image_levels_async(&images[0], &bytes(29), 1)
            .unwrap()
        {
            assert_eq!(out(&runner), 1);
            runner.finish_upload(pending).unwrap();
            assert_eq!(out(&runner), 0);
            assert_eq!(runner.read_image(&images[0], 128).unwrap(), bytes(29));
        }
        runner.emergency_reclaim();
        assert!(runner.upload_arenas.lock().unwrap().take_all().is_empty());
        for image in images {
            runner.destroy_image(image);
        }
    }
}
