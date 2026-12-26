//! Texture copies into and out of the console's tiled layout by one dispatch
//! (`copy_elements.slang`).
//!
//! A tiled texture's neighbours lie apart, so such a copy is up to 65,536
//! pieces of 16 bytes. As a `vkCmdCopyBuffer` of as many regions each one of
//! run G320 took 3.5 ms of the card, and finding the pieces' buffers a third
//! of the replay thread. Where each element goes depends only on the shapes,
//! so that is worked out once per shape and kept on the card.

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};
use crate::thin_list::TextureCopy;

/// Bytes of tables kept.
const MOST: u64 = 32 << 20;

/// Copies of fewer pieces are as cheap as regions.
const FEWEST: u32 = 64;

/// Destination and source (from, to), as offsets from each surface's address.
pub type Spans = [(u64, u64); 2];

struct Kept {
    /// The copy with both addresses 0.
    shape: TextureCopy,
    table: BdaBuffer,
    count: u32,
    spans: Spans,
    bytes: u64,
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
        self.kept.drain(..).map(|k| k.table).collect()
    }
}

fn shape_of(c: &TextureCopy) -> TextureCopy {
    let mut shape = *c;
    shape.dst.va = 0;
    shape.src.va = 0;
    shape
}

/// The elements' offsets at the destination and the source, and what they
/// span; `None` where the shader cannot do the copy.
fn table_of(shape: &TextureCopy) -> Option<(Vec<[u32; 2]>, Spans)> {
    let size = shape.dst.bpe;
    if shape.src.bpe != size || !matches!(size, 4 | 8 | 16) {
        return None;
    }
    let (dst, src) = (shape.dst.locator()?, shape.src.locator()?);
    let [w, h, d] = shape.extent;
    let count = u64::from(w)
        .checked_mul(u64::from(h))?
        .checked_mul(u64::from(d))?;
    if count == 0 || count > MOST / 8 {
        return None;
    }
    let mut table = Vec::with_capacity(count as usize);
    let mut spans = [(u64::MAX, 0u64); 2];
    let end = u64::from(size);
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let mut pair = [0u32; 2];
                let sides = [
                    (&dst as &dyn Fn(_, _, _) -> _, shape.dst_origin),
                    (&src, shape.src_origin),
                ];
                for (n, (at, o)) in sides.into_iter().enumerate() {
                    let off: u64 = at(
                        o[0].checked_add(x)?,
                        o[1].checked_add(y)?,
                        o[2].checked_add(z)?,
                    )?;
                    if off % 4 != 0 {
                        return None;
                    }
                    pair[n] = u32::try_from(off).ok()?;
                    spans[n] = (spans[n].0.min(off), spans[n].1.max(off + end));
                }
                table.push(pair);
            }
        }
    }
    Some((table, spans))
}

impl ComputeRunner {
    /// What a texture copy with a tiled side touches, if one dispatch is the way
    /// to do it ([`crate::uma::UmaManager::gpu_copy_tiled`]).
    pub fn tiled_copy_spans(&self, c: &TextureCopy) -> Option<Spans> {
        let [w, h, d] = c.extent;
        if w.saturating_mul(h).saturating_mul(d) < FEWEST {
            return None;
        }
        self.copy_table(c).map(|t| t.2)
    }

    /// The table for `c` (made if there is none yet): its address, its
    /// elements and what they span.
    pub(crate) fn copy_table(&self, c: &TextureCopy) -> Option<(u64, u32, Spans)> {
        let shape = shape_of(c);
        let mut tables = self.copy_tables.lock().unwrap_or_else(|e| e.into_inner());
        tables.clock += 1;
        let now = tables.clock;
        if let Some(k) = tables.kept.iter_mut().find(|k| k.shape == shape) {
            k.used = now;
            return Some((k.table.bda, k.count, k.spans));
        }
        let (table, spans) = table_of(&shape)?;
        let words: Vec<u8> = table
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let bytes = words.len() as u64;
        while tables.kept.iter().map(|k| k.bytes).sum::<u64>() + bytes > MOST {
            let oldest = (0..tables.kept.len()).min_by_key(|&n| tables.kept[n].used)?;
            // (Kept until work that may read it is over.)
            self.free_bda_buffer(tables.kept.swap_remove(oldest).table);
        }
        let buffer = self.alloc_vram_bda_buffer(bytes, &words).ok()?;
        tables.made += 1;
        if tables.made <= 4 || tables.made.is_power_of_two() {
            eprintln!(
                "[strata-gpu] tiled copies: table #{} made ({} elements of {} bytes), {} kept",
                tables.made,
                table.len(),
                shape.dst.bpe,
                tables.kept.len() + 1
            );
        }
        let (bda, count) = (buffer.bda, table.len() as u32);
        tables.kept.push(Kept {
            shape,
            table: buffer,
            count,
            spans,
            bytes,
            used: now,
        });
        Some((bda, count, spans))
    }

    /// Copies `count` elements of `size` bytes by a table, in its place among
    /// the commands of the open batch.
    pub(crate) fn copy_elements(
        &self,
        dst: u64,
        src: u64,
        (table, count): (u64, u32),
        size: u32,
    ) -> Result<(), GpuError> {
        static SPV: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
        let (hash, words) = SPV.get_or_init(|| {
            let w = crate::passes::spirv_words(strata_runtime_shaders::COPY_ELEMENTS_SPV);
            (crate::runner::spirv_hash(&w), w)
        });
        let mut pc = Vec::with_capacity(32);
        for v in [dst, src, table] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        for v in [count, size / 4] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let _as = crate::gpu_times::label_named("title copies, tiled");
        // A copy waits for the work before it and is not predicated.
        self.mark_compute_barrier_needed();
        let done = self.with_predicate(None, || {
            self.deferrable(|| {
                self.dispatch_internal_spirv_hashed(*hash, words, &pc, [count.div_ceil(64), 1, 1])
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
                let (table, count, spans) = runner.copy_table(&c).unwrap();
                assert_eq!(count, 120 * 100);
                let to = runs.iter().map(|r| r.0 + r.2).max().unwrap();
                assert_eq!(spans[0].1, to);
                runner
                    .copy_elements(dst.bda, src.bda, (table, count), bpe)
                    .unwrap();
                runner.flush_batch().unwrap();
                // The same shape elsewhere uses the same table.
                c.dst.va = 1 << 20;
                assert_eq!(runner.copy_table(&c).unwrap().0, table);
                // SAFETY: the work is done.
                let got = unsafe { dst.as_slice::<u32>(n) };
                assert!(got == want, "{bpe} bytes at {origin:?}, back {back}");
                runner.free_bda_buffer(src);
                runner.free_bda_buffer(dst);
            }
        }
    }
}
