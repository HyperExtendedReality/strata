//! What a crash report says about memory something else wrote over.
//!
//! Run G247 crashed on two title objects whose pointers had lost their low
//! half: the dword `0x80` stood at every 32nd byte across unrelated heap
//! blocks. A strided store like that has a size and a start, which tell whose
//! element array it was meant for; the 256-byte dumps of a report show
//! neither. [`describe`] finds such a pattern around an address and measures
//! it, and says whether the GPU can write there at all.

/// How far a pattern is followed each way.
const REACH: usize = 1 << 20;
const PAGE: usize = 0x1000;
/// Equal dwords in a row that make a pattern.
const MIN_RUN: usize = 6;
const STEPS: [usize; 5] = [16, 32, 64, 128, 256];

/// One dword repeated every `step` bytes over otherwise differing memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Strided {
    pub first: usize,
    pub last: usize,
    pub step: usize,
    pub value: u32,
}

impl Strided {
    pub(crate) fn count(&self) -> usize {
        (self.last - self.first) / self.step + 1
    }
}

/// Finds a strided dword within `STEPS × MIN_RUN` bytes of `at`. `page` reads
/// one 4 KiB page, `None` when it is not mapped.
pub(crate) fn find(at: usize, page: impl Fn(usize) -> Option<Vec<u8>>) -> Option<Strided> {
    let cache = std::cell::RefCell::new(std::collections::HashMap::new());
    let dword = |a: usize| -> Option<u32> {
        let mut cache = cache.borrow_mut();
        let bytes: &Option<Vec<u8>> = cache
            .entry(a & !(PAGE - 1))
            .or_insert_with_key(|&p| page(p));
        let i = a & (PAGE - 1);
        Some(u32::from_le_bytes(
            bytes.as_ref()?.get(i..i + 4)?.try_into().ok()?,
        ))
    };
    let mut best: Option<Strided> = None;
    for step in STEPS {
        for phase in (0..step).step_by(4) {
            let start = (at & !(step - 1)) + phase;
            let Some(value) = dword(start) else { continue };
            if value == 0 || value == u32::MAX {
                continue;
            }
            // A filled block repeats every dword. Checked before following it:
            // the walk is long there, and this runs in the crash handler.
            let row = at & !(step - 1);
            if (0..step).step_by(4).all(|o| dword(row + o) == Some(value)) {
                continue;
            }
            let (mut first, mut last) = (start, start);
            while first >= step && start - first < REACH && dword(first - step) == Some(value) {
                first -= step;
            }
            while last - start < REACH && dword(last + step) == Some(value) {
                last += step;
            }
            let found = Strided {
                first,
                last,
                step,
                value,
            };
            // An array of equal records repeats all of its dwords; a stray
            // field repeats alone.
            let differs = (first..=last).step_by(step).any(|a| {
                (4..step)
                    .step_by(4)
                    .any(|o| dword(a + o) != dword(first + o))
            });
            if found.count() >= MIN_RUN
                && differs
                && best.is_none_or(|b| found.last - found.first > b.last - b.first)
            {
                best = Some(found);
            }
        }
    }
    best
}

/// Report lines about the title memory at `at` (none outside of it).
pub(crate) fn describe(at: usize) -> Vec<String> {
    if !crate::xmem_reserve::is_reserved_range(at as u64, 1) {
        return Vec::new();
    }
    let mut out = vec![match crate::xmem_reserve::needs_materialize_at(at as u64) {
        Some((chunk, _)) => {
            format!(
                "the GPU cannot write {at:#x}: chunk {chunk:#x} was never imported (or the table is busy)"
            )
        }
        None => format!("the GPU can write {at:#x}: its chunk is imported"),
    }];
    if let Some(s) = find(at, |p| crate::crash::read_process_bytes(p, PAGE)) {
        out.push(format!(
            "strided store over {at:#x}: {:#x} every {} bytes from {:#x} to {:#x}, {} times",
            s.value,
            s.step,
            s.first,
            s.last,
            s.count()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A heap page of unrelated data with `0x80` stored every 32 bytes over
    /// part of it, as in G247.
    fn page(stored: std::ops::RangeInclusive<usize>) -> impl Fn(usize) -> Option<Vec<u8>> {
        move |p| {
            (p == 0x5000 || p == 0x6000).then(|| {
                (0..PAGE / 4)
                    .flat_map(|i| {
                        let a = p + i * 4;
                        let v = if a % 32 == 0 && stored.contains(&a) {
                            0x80
                        } else {
                            (a as u32).wrapping_mul(0x9e37_79b1)
                        };
                        v.to_le_bytes()
                    })
                    .collect()
            })
        }
    }

    #[test]
    fn a_strided_store_is_measured_across_pages() {
        let got = find(0x5fd4, page(0x5a20..=0x6d40)).unwrap();
        assert_eq!(
            got,
            Strided {
                first: 0x5a20,
                last: 0x6d40,
                step: 32,
                value: 0x80
            }
        );
        assert_eq!(got.count(), (0x6d40 - 0x5a20) / 32 + 1);
    }

    #[test]
    fn a_pattern_stops_at_unmapped_memory() {
        let got = find(0x6100, page(0..=usize::MAX)).unwrap();
        assert_eq!((got.first, got.last), (0x5000, 0x6fe0));
    }

    #[test]
    fn plain_and_filled_memory_have_no_pattern() {
        assert_eq!(find(0x5100, page(1..=1)), None);
        assert_eq!(find(0x5100, |_| Some([7, 0, 0, 0].repeat(PAGE / 4))), None);
        assert_eq!(find(0x5100, |_| Some(vec![0; PAGE])), None);
        assert_eq!(find(0x5100, |_| None), None);
    }
}
