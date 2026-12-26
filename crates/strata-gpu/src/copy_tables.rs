//! Texture copies into and out of the console's tiled layout by one dispatch
//! (`copy_elements.slang`).
//!
//! A tiled texture's neighbours lie apart, so such a copy is up to 65,536
//! pieces of 16 bytes. As a `vkCmdCopyBuffer` of as many regions each one of
//! run G320 took 3.5 ms of the card, and finding the pieces' buffers a third
//! of the replay thread. An element's place is a part of its column and a part
//! of its row, so one small table does for all copies into a level, wherever
//! in it they go (a virtual texture's pages go somewhere else each time).

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};
use crate::thin_list::{Surface, TextureCopy, Tiling};

/// Levels kept.
const MOST: usize = 256;

/// Copies of fewer elements are as cheap as regions.
const FEWEST: u32 = 64;

/// Destination and source (from, to), as offsets from each surface's address.
pub type Spans = [(u64, u64); 2];

/// What a column or a row adds to an element's place: the part to add, and the
/// part within a block to xor.
type Part = [u32; 2];

/// The columns' and rows' parts of one slice of one level.
#[derive(Debug, PartialEq)]
struct Parts {
    columns: Vec<Part>,
    rows: Vec<Part>,
}

impl Parts {
    /// `None` where the layout is not of that kind.
    fn of(tiling: Tiling, bpe: u32, z: u32) -> Option<Self> {
        const WIDEST: u32 = 1 << 14;
        let place = Surface {
            va: 0,
            row_pitch: 0,
            slice_pitch: 0,
            bpe,
            tiling: Some(tiling),
        }
        .locator()?;
        let first = u32::try_from(place(0, 0, z)?).ok()?;
        let along = |at: &dyn Fn(u32) -> Option<u64>| -> Option<Vec<u32>> {
            (0..WIDEST)
                .map_while(at)
                .map(|o| u32::try_from(o).ok())
                .collect()
        };
        let columns = along(&|x| place(x, 0, z))?;
        let rows = along(&|y| place(0, y, z))?;
        // Blocks of 64 KiB, 4 KiB, 256 bytes and 256 KiB.
        [16, 12, 8, 18].into_iter().find_map(|bits| {
            let low = (1u32 << bits) - 1;
            let parts = Parts {
                columns: columns.iter().map(|&o| [o & !low, o & low]).collect(),
                rows: rows
                    .iter()
                    .map(|&o| Some([(o & !low).checked_sub(first & !low)?, (o ^ first) & low]))
                    .collect::<Option<_>>()?,
            };
            parts.are_true(&place, z).then_some(parts)
        })
    }

    fn at(&self, x: usize, y: usize) -> u64 {
        let (a, b) = (self.columns[x], self.rows[y]);
        u64::from(a[0]) + u64::from(b[0]) + u64::from(a[1] ^ b[1])
    }

    /// Whether they place elements as the layout does: every corner of the
    /// level and some thousands of others.
    fn are_true(&self, place: &impl Fn(u32, u32, u32) -> Option<u64>, z: u32) -> bool {
        let (w, h) = (self.columns.len(), self.rows.len());
        let same = |x: usize, y: usize| place(x as u32, y as u32, z) == Some(self.at(x, y));
        let mut seed = 0x9E37_79B9u32;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize % n
        };
        same(w - 1, h - 1)
            && same(w - 1, 0)
            && same(0, h - 1)
            && (0..4096).all(|_| same(next(w), next(h)))
    }
}

/// Which level: its layout, the bytes of an element, the slice.
type Level = (Tiling, u32, u32);

struct Kept {
    level: Level,
    /// `None`: not of the kind, not asked again.
    parts: Option<(Parts, BdaBuffer)>,
    used: u64,
}

#[derive(Default)]
pub(crate) struct CopyTables {
    kept: Vec<Kept>,
    clock: u64,
    made: u64,
}

// SAFETY: the buffers' mapped pointers (none: they are the card's) are only
// used under the lock around this.
unsafe impl Send for CopyTables {}

impl CopyTables {
    pub(crate) fn take_all(&mut self) -> Vec<BdaBuffer> {
        self.kept
            .drain(..)
            .filter_map(|k| Some(k.parts?.1))
            .collect()
    }

    fn level(&mut self, runner: &ComputeRunner, level: Level) -> Option<&(Parts, BdaBuffer)> {
        self.clock += 1;
        let now = self.clock;
        let at = match self.kept.iter().position(|k| k.level == level) {
            Some(at) => at,
            None => {
                if self.kept.len() >= MOST {
                    let oldest = (0..self.kept.len()).min_by_key(|&n| self.kept[n].used)?;
                    if let Some((_, b)) = self.kept.swap_remove(oldest).parts {
                        // (Kept until work that may read it is over.)
                        runner.free_bda_buffer(b);
                    }
                }
                let parts = match Parts::of(level.0, level.1, level.2) {
                    Some(p) => {
                        let bytes: Vec<u8> = p
                            .columns
                            .iter()
                            .chain(&p.rows)
                            .flatten()
                            .flat_map(|w| w.to_le_bytes())
                            .collect();
                        let b = runner
                            .alloc_vram_bda_buffer(bytes.len() as u64, &bytes)
                            .ok()?;
                        Some((p, b))
                    }
                    None => None,
                };
                self.made += 1;
                if self.made <= 4 || self.made.is_power_of_two() {
                    eprintln!(
                        "[strata-gpu] tiled copies: table #{} made ({:?}{})",
                        self.made,
                        level,
                        if parts.is_some() {
                            ""
                        } else {
                            ": not of columns and rows, copied in pieces"
                        }
                    );
                }
                self.kept.push(Kept {
                    level,
                    parts,
                    used: now,
                });
                self.kept.len() - 1
            }
        };
        self.kept[at].used = now;
        self.kept[at].parts.as_ref()
    }
}

/// One side of a copy, ready for the shader.
#[derive(Debug, Clone, Copy)]
struct Side {
    columns: u64,
    rows: u64,
    pitch: u32,
    /// The first element's offset where linear.
    first: u64,
    span: (u64, u64),
}

/// A copy one dispatch can do ([`ComputeRunner::tiled_copy`]).
#[derive(Debug, Clone, Copy)]
pub struct TiledCopy {
    sides: [Side; 2],
    extent: [u32; 2],
    size: u32,
}

impl TiledCopy {
    pub fn spans(&self) -> Spans {
        self.sides.map(|s| s.span)
    }
}

impl ComputeRunner {
    /// A texture copy as one dispatch, if that is the way to do it: elements of
    /// 4, 8 or 16 bytes, enough of them, in one slice.
    pub fn tiled_copy(&self, c: &TextureCopy) -> Option<TiledCopy> {
        let ([w, h, 1], size) = (c.extent, c.dst.bpe) else {
            return None;
        };
        if c.src.bpe != size
            || !matches!(size, 4 | 8 | 16)
            || w.max(h) > 0xffff
            || w.saturating_mul(h) < FEWEST
        {
            return None;
        }
        let mut tables = self.copy_tables.lock().unwrap_or_else(|e| e.into_inner());
        let mut side = |s: &Surface, [x, y, z]: [u32; 3]| -> Option<Side> {
            let Some(tiling) = s.tiling else {
                let first = u64::from(z)
                    .checked_mul(s.slice_pitch)?
                    .checked_add(u64::from(y).checked_mul(s.row_pitch)?)?
                    .checked_add(u64::from(x) * u64::from(size))?;
                let row = u64::from(w) * u64::from(size);
                let end = first
                    .checked_add(u64::from(h - 1).checked_mul(s.row_pitch)?)?
                    .checked_add(row)?;
                return (first % 4 == 0 && s.row_pitch % 4 == 0 && s.row_pitch >= row).then_some(
                    Side {
                        columns: 0,
                        rows: 0,
                        pitch: u32::try_from(s.row_pitch).ok()?,
                        first,
                        span: (first, end),
                    },
                );
            };
            let (parts, buffer) = tables.level(self, (tiling, size, z))?;
            let (x, y) = (x as usize, y as usize);
            let columns = parts.columns.get(x..x.checked_add(w as usize)?)?;
            let rows = parts.rows.get(y..y.checked_add(h as usize)?)?;
            let mut span = (u64::MAX, 0);
            for b in rows {
                for a in columns {
                    let at = u64::from(a[0]) + u64::from(b[0]) + u64::from(a[1] ^ b[1]);
                    span = (span.0.min(at), span.1.max(at));
                }
            }
            Some(Side {
                columns: buffer.bda + 8 * x as u64,
                rows: buffer.bda + 8 * (parts.columns.len() + y) as u64,
                pitch: 0,
                first: 0,
                span: (span.0, span.1 + u64::from(size)),
            })
        };
        Some(TiledCopy {
            sides: [side(&c.dst, c.dst_origin)?, side(&c.src, c.src_origin)?],
            extent: [w, h],
            size,
        })
    }

    /// Does a [`Self::tiled_copy`] between two surfaces at these device
    /// addresses, in its place among the commands of the open batch.
    pub(crate) fn copy_elements(&self, dst: u64, src: u64, c: &TiledCopy) -> Result<(), GpuError> {
        static SPV: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
        let (hash, words) = SPV.get_or_init(|| {
            let w = crate::passes::spirv_words(strata_runtime_shaders::COPY_ELEMENTS_SPV);
            (crate::runner::spirv_hash(&w), w)
        });
        let [d, s] = c.sides;
        let [w, h] = c.extent;
        let mut pc = Vec::with_capacity(64);
        for v in [
            dst.wrapping_add(d.first),
            src.wrapping_add(s.first),
            d.columns,
            d.rows,
            s.columns,
            s.rows,
        ] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        for v in [d.pitch, s.pitch, w | h << 16, c.size / 4] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let _as = crate::gpu_times::label_named("title copies, tiled");
        // A copy waits for the work before it and is not predicated.
        self.mark_compute_barrier_needed();
        let done = self.with_predicate(None, || {
            self.deferrable(|| {
                self.dispatch_internal_spirv_hashed(
                    *hash,
                    words,
                    &pc,
                    [w.div_ceil(8), h.div_ceil(8), 1],
                )
            })
        });
        self.mark_compute_barrier_needed();
        done
    }
}

#[cfg(test)]
mod tests {
    use crate::thin_list::{Surface, TextureCopy, Tiling};

    fn copy(bpe: u32, origin: [u32; 3]) -> TextureCopy {
        TextureCopy {
            dst: Surface {
                va: 0,
                row_pitch: 256 * u64::from(bpe),
                slice_pitch: 65536 * u64::from(bpe),
                bpe,
                tiling: Some(Tiling {
                    mode: 5,
                    three_d: false,
                    width: 1024,
                    height: 1024,
                    depth: 1,
                    mips: 11,
                    block: 4,
                    level: 0,
                    slice: 0,
                }),
            },
            dst_origin: origin,
            src: Surface {
                va: 0,
                row_pitch: 4096,
                slice_pitch: 4096 * 256,
                bpe,
                tiling: None,
            },
            src_origin: [0; 3],
            extent: [120, 100, 1],
        }
    }

    /// The dispatch moves the same bytes to the same places as the copy's
    /// pieces do, into a tiled texture and out of one, and nothing else.
    #[test]
    fn a_dispatch_copies_tiled_textures_as_their_pieces_say() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        const SIZE: u64 = 4 << 20;
        for bpe in [4, 8, 16] {
            for (origin, back) in [([0; 3], false), ([64, 32, 0], false), ([64, 32, 0], true)] {
                let mut c = copy(bpe, origin);
                if back {
                    std::mem::swap(&mut c.dst, &mut c.src);
                    std::mem::swap(&mut c.dst_origin, &mut c.src_origin);
                }
                let mut src = runner.alloc_bda_buffer(SIZE).unwrap();
                let mut dst = runner.alloc_bda_buffer(SIZE).unwrap();
                let n = (SIZE / 4) as usize;
                // SAFETY: mapped; no work uses them yet.
                let given: Vec<u32> = unsafe {
                    for (k, w) in src.as_mut_slice::<u32>(n).iter_mut().enumerate() {
                        *w = k as u32 ^ 0x5a5a_0000;
                    }
                    dst.as_mut_slice::<u32>(n).fill(7);
                    src.as_slice::<u32>(n).to_vec()
                };
                let mut want = vec![7u32; n];
                let runs = c.runs().unwrap();
                for &(d, s, len) in &runs {
                    let (d, s, len) = (d as usize / 4, s as usize / 4, len as usize / 4);
                    want[d..d + len].copy_from_slice(&given[s..s + len]);
                }
                let one = runner.tiled_copy(&c).unwrap();
                let from = runs.iter().map(|r| r.0).min().unwrap();
                let to = runs.iter().map(|r| r.0 + r.2).max().unwrap();
                assert_eq!(one.spans()[0], (from, to));
                runner.copy_elements(dst.bda, src.bda, &one).unwrap();
                runner.flush_batch().unwrap();
                // SAFETY: the work is done.
                let got = unsafe { dst.as_slice::<u32>(n) };
                assert!(got == want, "{bpe} bytes at {origin:?}, back {back}");
                runner.free_bda_buffer(src);
                runner.free_bda_buffer(dst);
            }
        }
        // One table for each size of element, wherever the copies went.
        assert_eq!(runner.copy_tables.lock().unwrap().made, 3);
    }

    /// Every level of the layouts titles copy into is of columns and rows,
    /// each element of it.
    #[test]
    fn columns_and_rows_place_every_element() {
        for mode in [1, 5, 9, 17, 21, 25, 27] {
            for bpe in [4u32, 8, 16] {
                for level in 0..9 {
                    let t = Tiling {
                        mode,
                        three_d: false,
                        width: 1024,
                        height: 512,
                        depth: 2,
                        mips: 9,
                        block: 4,
                        level,
                        slice: 1,
                    };
                    let s = Surface {
                        va: 0,
                        row_pitch: 0,
                        slice_pitch: 0,
                        bpe,
                        tiling: Some(t),
                    };
                    let Some(place) = s.locator().filter(|p| p(0, 0, 0).is_some()) else {
                        continue;
                    };
                    let Some(p) = super::Parts::of(t, bpe, 0) else {
                        assert!(mode != 5, "level {level}, {bpe} bytes");
                        eprintln!("mode {mode}, level {level}, {bpe} bytes: in pieces");
                        continue;
                    };
                    let (w, h) = (p.columns.len(), p.rows.len());
                    assert_eq!((w, h), ((256 >> level).max(1), (128 >> level).max(1)));
                    for y in 0..h {
                        for x in 0..w {
                            assert_eq!(place(x as u32, y as u32, 0), Some(p.at(x, y)));
                        }
                    }
                }
            }
        }
    }
}
