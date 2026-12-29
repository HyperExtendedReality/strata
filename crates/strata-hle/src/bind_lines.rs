//! Descriptor tables read a few descriptors at a time, for one draw.
//!
//! A draw names some ten images, each by a chain of pointers from the same few
//! tables. Each dword pair and each descriptor was looked for among the writes
//! of unfinished work and then in title memory, some 200,000 times a frame.
//! Here a table's surroundings are looked for and read once for the draw.

/// Bytes read at once.
const LINE: u64 = 256;
const DWORDS: usize = LINE as usize / 4;
const PLACES: usize = 8;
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
    /// (`forget()`, 64 B) instead of zero-initializing the 2 KiB `dwords`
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

    /// Reads `dst` at `addr` out of its line, which `fill` reads if it was
    /// not yet. False where that cannot be: to be read by itself.
    #[inline]
    pub(crate) fn read(
        &mut self,
        addr: u64,
        dst: &mut [u32],
        fill: impl FnOnce(u64, &mut [u32]) -> bool,
    ) -> bool {
        let line = addr & !(LINE - 1);
        let first = (addr - line) as usize / 4;
        if addr & 3 != 0 || first + dst.len() > DWORDS {
            return false;
        }
        let place = (line / LINE) as usize % PLACES;
        if self.at[place] != line {
            self.at[place] = line;
            self.whole[place] = fill(line, &mut self.dwords[place]);
        }
        if self.whole[place] {
            dst.copy_from_slice(&self.dwords[place][first..first + dst.len()]);
        }
        self.whole[place]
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
        assert_eq!(get(&mut lines, 0x10f8, 2), Some(vec![0x10f8, 0x10fc]));
        // Over the end of the line, or not of whole dwords: by itself.
        assert_eq!(get(&mut lines, 0x10fc, 2), None);
        assert_eq!(get(&mut lines, 0x1002, 1), None);
        assert_eq!(get(&mut lines, 0, 80), None);
        // Another line in the same place.
        assert_eq!(get(&mut lines, 0x1800, 1), Some(vec![0x1800]));
        assert_eq!(get(&mut lines, 0x1010, 1), Some(vec![0x1010]));
        // One that cannot be read whole is asked for once.
        assert_eq!(get(&mut lines, 0x3000, 1), None);
        assert_eq!(get(&mut lines, 0x3010, 1), None);
        lines.forget();
        assert_eq!(get(&mut lines, 0x1010, 1), Some(vec![0x1010]));
        assert_eq!(reads, 5);
    }
}
