//! Memory for emulated indirect mesh draws, handed out by the GPU: the pass
//! that reads a draw's record also takes room for the groups the record really
//! asks for, and writes the addresses the expansion and the draw use.
//!
//! Before, the CPU reserved room before the title's culling had written the
//! record: at least 512 groups for each draw, though most run none. 256 MiB
//! held about 28 draws, so a frame of 700 went through some 25 arenas, each
//! ending a batch and waiting for the one four before it (a third of the
//! replay in run G260), and a draw past its guess lost its last groups.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use strata_gpu::batch::Ahead;
use strata_gpu::runner::{BdaBuffer, ComputeRunner};

/// The unit the GPU counts an arena in: `u32`s of it never wrap.
const UNIT: u64 = 256;
/// Kept at an arena's start for the expansions' dump slot
/// (`EMU_DUMP_BYTES`): written by many draws, read by none.
const HEAD: u64 = 1024;
const _: () = assert!(HEAD >= strata_shader::geometry::EMU_DUMP_BYTES && HEAD % UNIT == 0);
/// Bytes of the record the clamp writes for one draw: the dispatch, the
/// draw at 16 and the expansion's eight words at [`WORDS_AT`].
pub(crate) const RECORD: u32 = 72;
pub(crate) const WORDS_AT: u64 = 40;

/// Why a mesh draw was left out before it reached the GPU. Those the GPU
/// leaves out (no room, over the budget) are counted in the arenas.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LeftOut {
    /// Its pipeline has no emulated (or native) mesh program.
    NoMeshProgram,
    HangGuard,
    ExpansionPassBuilding,
    /// More groups than one draw runs, not in one row.
    Groups,
    Bindings,
    Targets,
    /// Recording the expansion or the draw failed.
    Record,
}

const REASONS: usize = 7;

/// Counts one left-out draw; the totals, at each power of two.
pub(crate) fn left_out(why: LeftOut) {
    static COUNTS: [AtomicU64; REASONS] = [const { AtomicU64::new(0) }; REASONS];
    static ALL: AtomicU64 = AtomicU64::new(0);
    COUNTS[why as usize].fetch_add(1, Relaxed);
    let all = ALL.fetch_add(1, Relaxed) + 1;
    if all.is_power_of_two() {
        let c = COUNTS.each_ref().map(|n| n.load(Relaxed));
        crate::crash::log_line(&format!(
            "mesh draws left out: {all} (no mesh program {}, hang guard {}, expansion pass building {}, too many groups {}, bindings {}, targets {}, recording {})",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6]
        ));
    }
}

/// `STRATA_MESH_STREAM=0`: the CPU reserves each draw's room, as before.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_MESH_STREAM").is_ok_and(|v| v.trim() == "0"))
}

/// Where one draw's record finds its room: the end of the clamp's push
/// block (`clamp_dispatch_indirect.slang`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Room {
    pub buffer: ash::vk::Buffer,
    pub arena: u64,
    pub counter: u64,
    pub size: u32,
    pub group_indices: u32,
    pub group_vertices: u32,
    pub vertex_stride: u32,
}

impl Room {
    pub(crate) fn push(&self, pc: &mut [u8; 88]) {
        pc[56..64].copy_from_slice(&self.arena.to_le_bytes());
        pc[64..72].copy_from_slice(&self.counter.to_le_bytes());
        for (i, v) in [
            self.size,
            self.group_indices,
            self.group_vertices,
            self.vertex_stride,
        ]
        .into_iter()
        .enumerate()
        {
            pc[72 + i * 4..76 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

struct Arena {
    /// Its draws' measure is in the scale already.
    learnt: bool,
    memory: BdaBuffer,
    /// Host memory the GPU counts in: units taken, draws left out.
    counter: BdaBuffer,
    /// Bytes from the start that may hold an earlier use's indices.
    dirty: u64,
    /// What the CPU guessed its draws would take.
    guessed: u64,
}

// SAFETY: plain Vulkan handles and a mapped pointer to memory the arena
// owns, used under the queue's lock.
unsafe impl Send for Arena {}

impl Arena {
    /// The bytes its draws asked for and how many did not fit. Only once
    /// the GPU is done with it.
    fn counted(&self) -> (u64, u32) {
        // SAFETY: 16 mapped bytes, written by no one now.
        let c = unsafe { self.counter.as_slice::<u32>(2) };
        (u64::from(c[0]) * UNIT, c[1])
    }

    /// Draws cut to the cap, the most groups one asked for, and draws over
    /// the submission's budget. As above.
    fn cut(&self) -> [u32; 3] {
        // SAFETY: as above.
        let c = unsafe { self.counter.as_slice::<u32>(5) };
        [c[2], c[3], c[4]]
    }

    fn reset(&mut self) {
        // SAFETY: as above.
        let c = unsafe { self.counter.as_mut_slice::<u32>(5) };
        c.copy_from_slice(&[(HEAD / UNIT) as u32, 0, 0, 0, 0]);
        self.guessed = 0;
        self.learnt = false;
    }
}

pub(crate) struct MeshStream {
    cur: Option<Arena>,
    retired: VecDeque<(Arena, u64)>,
    /// What draws took for each byte guessed, with some to spare.
    scale: f64,
    refused: bool,
    left_out: u64,
    /// Arenas with draws cut short.
    cut: u64,
}

impl Default for MeshStream {
    fn default() -> Self {
        Self {
            cur: None,
            retired: VecDeque::new(),
            scale: 2.0,
            refused: false,
            left_out: 0,
            cut: 0,
        }
    }
}

const LEAST_SCALE: f64 = 1.0;

/// The next [`MeshStream::scale`] after an arena guessed at `guessed` bytes
/// took `took`: up at once, down slowly, and never so far that the next cut
/// of the scene overruns the arenas already planned: with 0.25 as the least,
/// 943 MiB of guesses went in one arena and took 615 of its 384 (run G303:
/// 1,405 models gone from that frame).
fn next_scale(scale: f64, guessed: u64, took: u64) -> f64 {
    let seen = took as f64 / guessed.max(1) as f64 * 1.25;
    seen.max(scale * 0.9).clamp(LEAST_SCALE, 64.0)
}

/// What a call plans to put in an arena of `size` bytes: two thirds. The
/// guess is of what a draw took last time; a cut or a turn of the camera
/// brings more (in run G270 thirteen arenas were asked for up to half as
/// much again as they held, and 6,724 draws were left out of the picture).
fn planned(size: u64) -> u64 {
    size / 3 * 2 - HEAD
}

/// The bytes of an arena that plans for `bytes`.
pub(crate) fn arena_bytes(bytes: u64) -> u64 {
    (bytes / 2 * 3).next_multiple_of(UNIT)
}

impl MeshStream {
    /// The arena for a draw guessed at `guess` bytes: its buffer, address,
    /// counter and size. The first draw of an arena records the clearing of
    /// the indices an earlier use left. `None`: no memory for it.
    pub(crate) fn arena(
        &mut self,
        runner: &ComputeRunner,
        size: u64,
        ring: usize,
        guess: u64,
        ahead: bool,
    ) -> Option<(ash::vk::Buffer, u64, u64, u32)> {
        if self.refused {
            return None;
        }
        let fits = self.cur.as_ref().is_some_and(|a| {
            a.guessed == 0 || (a.guessed + guess) as f64 * self.scale <= planned(size) as f64
        });
        if !fits {
            self.next(runner, size, ring)?;
            let a = self.cur.as_mut()?;
            let clear = runner.ahead(ahead.then_some(Ahead::Arguments), || {
                runner.deferrable(|| runner.fill_buffer(a.memory.buffer, 0, a.dirty, 0))
            });
            if let Err(error) = clear {
                crate::crash::log_line(&format!("mesh stream: {error}"));
                // Its old indices are still there: opened anew next time.
                a.guessed = u64::MAX / 4;
                return None;
            }
            if !ahead {
                runner.mark_compute_barrier_needed();
            }
        }
        let a = self.cur.as_mut()?;
        a.guessed += guess;
        Some((a.memory.buffer, a.memory.bda, a.counter.bda, size as u32))
    }

    fn next(&mut self, runner: &ComputeRunner, size: u64, ring: usize) -> Option<()> {
        if let Some(a) = self.cur.take() {
            if let Err(error) = runner.flush_batch_async() {
                crate::crash::log_line(&format!("mesh stream: {error}"));
                self.cur = Some(a);
                return None;
            }
            self.retired.push_back((a, runner.submission_mark()));
        }
        let idle = |mark: u64| {
            runner.submission_mark() > mark
                && runner.submissions_done_before(mark.saturating_add(1))
        };
        // Learnt from as soon as the GPU is done, not when their turn to be
        // used again comes.
        for (a, mark) in &mut self.retired {
            if !a.learnt && a.guessed < u64::MAX / 4 && idle(*mark) {
                a.learnt = true;
                let took = a.counted().0;
                self.scale = next_scale(self.scale, a.guessed, took - HEAD.min(took));
            }
        }
        if let Some(&(_, mark)) = self.retired.front()
            && (idle(mark) || self.retired.len() >= ring)
        {
            if !idle(mark) {
                let wait = if runner.submission_mark() <= mark {
                    runner.flush_batch_async().map(|_| ())
                } else {
                    Ok(())
                }
                .and_then(|()| runner.wait_submissions_before(mark.saturating_add(1)));
                if let Err(error) = wait {
                    crate::crash::log_line(&format!("mesh stream: {error}"));
                    return None;
                }
            }
            let (mut a, _) = self.retired.pop_front()?;
            let (took, out) = a.counted();
            let [cut, most, over] = a.cut();
            if cut + over > 0 {
                self.cut += 1;
                if self.cut.is_power_of_two() {
                    crate::crash::log_line(&format!(
                        "mesh stream: {cut} draws cut (one asked for {most} groups), {over} over the work budget, in one arena; {} arenas so far",
                        self.cut
                    ));
                }
            }
            // Not one opened and never cleared.
            if a.guessed < u64::MAX / 4 {
                if !a.learnt {
                    self.scale = next_scale(self.scale, a.guessed, took - HEAD.min(took));
                }
                a.dirty = took.min(size);
            } else {
                a.dirty = size;
            }
            if out > 0 {
                self.left_out += u64::from(out);
                if self.left_out.is_power_of_two() || out > 16 {
                    crate::crash::log_line(&format!(
                        "mesh stream: {out} draws did not fit an arena of {} MiB (asked {} MiB, guessed {} MiB); {} so far",
                        size >> 20,
                        took >> 20,
                        a.guessed >> 20,
                        self.left_out
                    ));
                }
            }
            a.reset();
            self.cur = Some(a);
            return Some(());
        }
        let made = runner.alloc_vram_bda_buffer(size, &[]).and_then(|memory| {
            match runner.alloc_bda_buffer(UNIT) {
                Ok(counter) => Ok((memory, counter)),
                Err(error) => {
                    runner.free_bda_buffer(memory);
                    Err(error)
                }
            }
        });
        match made {
            Ok((memory, counter)) => {
                let mut a = Arena {
                    memory,
                    counter,
                    dirty: size,
                    guessed: 0,
                    learnt: false,
                };
                a.reset();
                self.cur = Some(a);
                crate::crash::log_line(&format!(
                    "mesh stream: arena {} of {ring} made ({} MiB of VRAM)",
                    self.retired.len() + 1,
                    size >> 20
                ));
                Some(())
            }
            Err(error) if self.retired.is_empty() => {
                crate::crash::log_line(&format!(
                    "mesh stream: VRAM refused ({error}); the CPU reserves each draw's room"
                ));
                self.refused = true;
                None
            }
            // Fewer than the ring: wait for one of those there are.
            Err(_) => self.next(runner, size, 1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_guess_too_low_is_corrected_at_once_and_one_too_high_slowly() {
        assert_eq!(next_scale(2.0, 100, 400), 5.0);
        assert_eq!(next_scale(2.0, 100, 10), 1.8);
        assert_eq!(next_scale(LEAST_SCALE, 100, 0), LEAST_SCALE);
        assert_eq!(next_scale(2.0, 0, 0), 1.8);
    }

    #[test]
    fn an_arena_has_half_again_what_is_planned() {
        let size = arena_bytes(256 << 20);
        assert_eq!(size, 384 << 20);
        assert_eq!(planned(size), (256 << 20) - HEAD);
    }

    /// Draws clamped side by side get room of their own for the groups
    /// their records ask for, and one that does not fit runs empty.
    #[test]
    fn the_gpu_gives_every_draw_its_own_room() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let words: Vec<u32> = strata_runtime_shaders::CLAMP_DISPATCH_INDIRECT_SPV
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let hash = strata_gpu::runner::spirv_hash(&words);
        const N: usize = 300;
        let size = 32u64 << 20;
        let asks: Vec<u32> = (0..N as u32)
            .map(|i| match i {
                7 => 60_000, // held to the cap
                _ if i % 3 == 0 => 0,
                _ => i % 40,
            })
            .collect();
        let (idx, vert, stride, cap) = (124 * 12u32, 64 * 144u32, 144u32, 500u32);
        let mut src = runner.alloc_bda_buffer(N as u64 * 12).unwrap();
        let dst = runner
            .alloc_bda_buffer(N as u64 * u64::from(RECORD))
            .unwrap();
        for (i, r) in unsafe { src.as_mut_slice::<[u32; 3]>(N) }
            .iter_mut()
            .enumerate()
        {
            *r = [asks[i], 1, 1];
        }
        let mut stream = MeshStream::default();
        let batch = runner.open_batch_always();
        let mut arena = 0;
        for i in 0..N as u64 {
            let (buffer, bda, counter, sz) = stream.arena(&runner, size, 2, 1, true).unwrap();
            arena = bda;
            let room = Room {
                buffer,
                arena: bda,
                counter,
                size: sz,
                group_indices: idx,
                group_vertices: vert,
                vertex_stride: stride,
            };
            let mut pc = [0u8; 88];
            pc[0..8].copy_from_slice(&(src.bda + i * 12).to_le_bytes());
            pc[8..16].copy_from_slice(&(dst.bda + i * u64::from(RECORD)).to_le_bytes());
            for (k, v) in [12, 1, 3, cap, idx / 4].into_iter().enumerate() {
                pc[24 + k * 4..28 + k * 4].copy_from_slice(&v.to_le_bytes());
            }
            room.push(&mut pc);
            runner
                .ahead(Some(Ahead::Arguments), || {
                    runner.deferrable(|| {
                        runner.dispatch_internal_spirv_hashed(hash, &words, &pc, [1, 1, 1])
                    })
                })
                .unwrap();
        }
        runner.flush_batch().unwrap();
        let mut taken: Vec<(u64, u64)> = Vec::new();
        let mut left_out = 0;
        for (i, r) in unsafe { dst.as_slice::<[u32; 18]>(N) }.iter().enumerate() {
            let want = asks[i].min(cap);
            if r[0] == 0 {
                assert_eq!((r[4], r[5]), (0, 0), "draw {i} is empty");
                left_out += u32::from(want > 0);
                continue;
            }
            assert_eq!(r[..3], [want, 1, 1], "draw {i}");
            assert_eq!(r[4..6], [want * idx / 4, 1]);
            let at = |k: usize| (u64::from(r[k]) | u64::from(r[k + 1]) << 32) - arena;
            let (vert_at, idx_at) = (at(10), at(12));
            // The draw's record names the same places as the expansion's.
            assert_eq!(u64::from(r[6]) * 4, idx_at);
            assert_eq!(u64::from(r[7]) * u64::from(stride), vert_at);
            assert_eq!(at(15), 0, "the dump is the arena's start");
            assert!(idx_at >= HEAD);
            let (i_end, v_end) = (
                idx_at + u64::from(want * idx),
                vert_at + u64::from(want * vert),
            );
            assert!(i_end <= vert_at && v_end <= size, "draw {i}");
            taken.push((idx_at, v_end));
        }
        taken.sort_unstable();
        assert!(taken.windows(2).all(|w| w[0].1 <= w[1].0), "no overlap");
        let (_, out) = stream.cur.as_ref().unwrap().counted();
        assert_eq!(out, left_out);
        assert_eq!(stream.cur.as_ref().unwrap().cut(), [1, 60_000, 0]);
        assert!(left_out > 0 && taken.len() > 20, "both cases met");
        drop(batch);
    }
}
