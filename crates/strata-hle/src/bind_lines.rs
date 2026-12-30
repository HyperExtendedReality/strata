//! Descriptor tables read a few descriptors at a time, for one draw.
//!
//! A draw names some ten images, each by a chain of pointers from the same few
//! tables. Each dword pair and each descriptor was looked for among the writes
//! of unfinished work and then in title memory, some 200,000 times a frame.
//! Here a table's surroundings are looked for and read once for the draw.

/// Bytes read at once.
const LINE: u64 = 512;
const DWORDS: usize = LINE as usize / 4;
const PLACES: usize = 32;
/// No line begins here.
const NONE: u64 = u64::MAX;

/// What one draw has read so far.
pub(crate) struct Lines {
    at: [u64; PLACES],
    /// Lines not to be read whole: work not finished writes there, or they
    /// cannot be read.
    whole: [bool; PLACES],
    dwords: [[u32; DWORDS]; PLACES],
}

impl Lines {
    pub(crate) fn new() -> Self {
        Self {
            at: [NONE; PLACES],
            whole: [false; PLACES],
            dwords: [[0; DWORDS]; PLACES],
        }
    }

    /// Runs `f` with a thread-local `Lines` buffer whose tags are cleared
    /// (`forget()`, 256 B) instead of zero-initializing the 16 KiB `dwords`
    /// array on every draw. Falls back to a fresh `Lines` if nested.
    #[inline]
    pub(crate) fn with_reused<R>(f: impl FnOnce(&mut Self) -> R) -> R {
        thread_local! {
            static REUSED: std::cell::RefCell<Lines> = std::cell::RefCell::new(Lines::new());
        }
        REUSED.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                guard.forget();
                f(&mut guard)
            } else {
                let mut fresh = Self::new();
                f(&mut fresh)
            }
        })
    }

    /// Reads `dst` at `addr` out of its line (or two adjacent lines when a
    /// read straddles a line boundary), which `fill` reads if not cached yet.
    /// False where that cannot be: to be read by itself.
    #[inline]
    pub(crate) fn read(
        &mut self,
        addr: u64,
        dst: &mut [u32],
        mut fill: impl FnMut(u64, &mut [u32]) -> bool,
    ) -> bool {
        if addr & 3 != 0 || dst.len() > DWORDS {
            return false;
        }
        if dst.is_empty() {
            return true;
        }
        let line = addr & !(LINE - 1);
        let first = (addr - line) as usize / 4;
        if first + dst.len() <= DWORDS {
            let place = (line / LINE) as usize % PLACES;
            if self.at[place] != line {
                self.at[place] = line;
                self.whole[place] = fill(line, &mut self.dwords[place]);
            }
            if self.whole[place] {
                dst.copy_from_slice(&self.dwords[place][first..first + dst.len()]);
            }
            return self.whole[place];
        }
        let head = DWORDS - first;
        let tail = dst.len() - head;
        let next_line = line + LINE;
        let place0 = (line / LINE) as usize % PLACES;
        let place1 = (next_line / LINE) as usize % PLACES;
        if self.at[place0] != line {
            self.at[place0] = line;
            self.whole[place0] = fill(line, &mut self.dwords[place0]);
        }
        if !self.whole[place0] {
            return false;
        }
        if self.at[place1] != next_line {
            self.at[place1] = next_line;
            self.whole[place1] = fill(next_line, &mut self.dwords[place1]);
        }
        if !self.whole[place1] {
            return false;
        }
        dst[..head].copy_from_slice(&self.dwords[place0][first..DWORDS]);
        dst[head..].copy_from_slice(&self.dwords[place1][..tail]);
        true
    }

    /// Something may have written since: all is read anew.
    pub(crate) fn forget(&mut self) {
        self.at = [NONE; PLACES];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_read_once_and_gives_what_memory_holds() {
        let mut lines = Lines::new();
        let mut reads = 0;
        let mut get = |lines: &mut Lines, addr: u64, n: usize| {
            let mut out = vec![0; n];
            lines
                .read(addr, &mut out, |a, d| {
                    reads += 1;
                    assert_eq!((a % LINE, d.len()), (0, DWORDS));
                    for (k, w) in (0u32..).zip(d) {
                        *w = a as u32 + 4 * k;
                    }
                    a != 0x3000
                })
                .then_some(out)
        };
        assert_eq!(get(&mut lines, 0x1010, 2), Some(vec![0x1010, 0x1014]));
        assert_eq!(get(&mut lines, 0x11f8, 2), Some(vec![0x11f8, 0x11fc]));
        // Straddling a line boundary reads both lines once; unaligned or wider
        // than a line goes by itself.
        assert_eq!(get(&mut lines, 0x11fc, 2), Some(vec![0x11fc, 0x1200]));
        assert_eq!(get(&mut lines, 0x1204, 1), Some(vec![0x1204]));
        assert_eq!(get(&mut lines, 0x1002, 1), None);
        assert_eq!(get(&mut lines, 0, DWORDS + 1), None);
        // Another line in the same place (PLACES * LINE = 0x4000).
        assert_eq!(get(&mut lines, 0x5000, 1), Some(vec![0x5000]));
        assert_eq!(get(&mut lines, 0x1010, 1), Some(vec![0x1010]));
        // One that cannot be read whole is asked for once.
        assert_eq!(get(&mut lines, 0x3000, 1), None);
        assert_eq!(get(&mut lines, 0x3010, 1), None);
        lines.forget();
        assert_eq!(get(&mut lines, 0x1010, 1), Some(vec![0x1010]));
        assert_eq!(reads, 6);
    }

    #[test]
    fn straddling_256_byte_table_read_hits_lines_and_caches_adjacent_lines() {
        let mut lines = Lines::new();
        let reads = std::cell::RefCell::new(Vec::new());
        let mut out = [0u32; 64];
        let mut fill = |a: u64, d: &mut [u32]| {
            reads.borrow_mut().push(a);
            for (k, w) in d.iter_mut().enumerate() {
                *w = (a as u32) + (k as u32) * 4;
            }
            true
        };
        assert!(lines.read(0x2180, &mut out, &mut fill));
        assert_eq!(*reads.borrow(), vec![0x2000, 0x2200]);
        assert_eq!(out[0], 0x2180);
        assert_eq!(out[31], 0x21fc);
        assert_eq!(out[32], 0x2200);
        assert_eq!(out[63], 0x227c);
        // Second straddling read hits both cached lines with no extra fills.
        assert!(lines.read(0x2180, &mut out, &mut fill));
        assert_eq!(reads.borrow().len(), 2);
        // Adjacent reads inside either cached line also hit.
        let mut single = [0u32; 1];
        assert!(lines.read(0x2040, &mut single, &mut fill));
        assert_eq!(single, [0x2040]);
        assert!(lines.read(0x23fc, &mut single, &mut fill));
        assert_eq!(single, [0x23fc]);
        assert_eq!(reads.borrow().len(), 2);
    }
}
