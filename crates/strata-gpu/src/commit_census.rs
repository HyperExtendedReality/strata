//! Where the process's private commit sits, once a minute in the log.
//!
//! Why: in boots G5/G6 (2026-12-18, RX 580, 32 GB, 2.8 GB page file) the
//! process went from 8 to 19 GB of private commit during the world load and
//! Windows ran out of commit (G6 froze at 174 s, G5 ended in a bugcheck).
//! The title's own memory explained about 8 GB of it; the rest was not named
//! by any counter. This walk names it before anything is capped.
//!
//! A background thread walks the address space with `VirtualQuery` every
//! 60 s (`STRATA_COMMIT_CENSUS=0` turns it off, `=<seconds>` sets the
//! period), groups committed bytes by allocation base and prints one line:
//! private bytes in title memory (the caller's classifier), in process
//! heaps, and in other allocations by size class, plus the largest other
//! allocations. Mapped (section) and image bytes are given apart: they are
//! not process private. It only reads; nothing is changed.

use std::collections::HashMap;
use std::sync::OnceLock;

const MIB: u64 = 1 << 20;

/// The title's address ranges (`(base, len)`: its reservations, the pager
/// arena), asked once per walk so the walk takes no lock per region.
pub type TitleRanges = fn() -> Vec<(u64, u64)>;

static STARTED: OnceLock<()> = OnceLock::new();

/// Starts the census thread once; later calls do nothing.
pub fn start(title: TitleRanges) {
    let period = match crate::envx::var("STRATA_COMMIT_CENSUS") {
        Ok(v) if v.trim() == "0" => return,
        Ok(v) => v
            .trim()
            .parse::<u64>()
            .ok()
            .filter(|&s| s >= 5)
            .unwrap_or(60),
        Err(_) => 60,
    };
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("strata-commit-census".into())
            .spawn(move || {
                // The first walk after the boot settles, then every `period`.
                std::thread::sleep(std::time::Duration::from_secs(20));
                loop {
                    if let Some(c) = walk() {
                        let mut ranges = title();
                        ranges.sort_unstable();
                        eprintln!("[strata-gpu] {}", c.line(|b| in_ranges(&ranges, b)));
                    }
                    std::thread::sleep(std::time::Duration::from_secs(period));
                }
            });
    });
}

/// Whether `at` lies in one of the sorted `(base, len)` ranges.
pub fn in_ranges(ranges: &[(u64, u64)], at: u64) -> bool {
    let i = ranges.partition_point(|&(b, _)| b <= at);
    i > 0 && at < ranges[i - 1].0.saturating_add(ranges[i - 1].1)
}

/// Committed bytes of one allocation (one `AllocationBase`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub private: u64,
    pub mapped: u64,
    pub image: u64,
    pub regions: u32,
}

/// One walk's result.
#[derive(Default, Debug)]
pub struct Census {
    pub by_base: HashMap<u64, Allocation>,
    pub heaps: Vec<u64>,
    pub took_ms: u64,
}

/// The size classes "other" private allocations are counted in.
const CLASSES: [(u64, &str); 5] = [
    (MIB, "<1M"),
    (16 * MIB, "<16M"),
    (64 * MIB, "<64M"),
    (256 * MIB, "<256M"),
    (u64::MAX, ">=256M"),
];

impl Census {
    /// The log line, with `title` telling title allocations apart.
    pub fn line(&self, title: impl Fn(u64) -> bool) -> String {
        let (mut t, mut heap, mut mapped, mut image) = (0u64, 0u64, 0u64, 0u64);
        let mut class = [(0u64, 0u32); CLASSES.len()];
        let mut other: Vec<(u64, Allocation)> = Vec::new();
        for (&base, a) in &self.by_base {
            mapped += a.mapped;
            image += a.image;
            if a.private == 0 {
                continue;
            }
            if title(base) {
                t += a.private;
            } else if self.heaps.contains(&base) {
                heap += a.private;
            } else {
                let i = CLASSES
                    .iter()
                    .position(|&(lim, _)| a.private < lim)
                    .unwrap_or(CLASSES.len() - 1);
                class[i].0 += a.private;
                class[i].1 += 1;
                other.push((base, *a));
            }
        }
        other.sort_by(|a, b| b.1.private.cmp(&a.1.private));
        let total_other: u64 = class.iter().map(|c| c.0).sum();
        let classes: Vec<String> = CLASSES
            .iter()
            .zip(class.iter())
            .filter(|(_, c)| c.1 > 0)
            .map(|((_, name), c)| format!("{name} {}x {}M", c.1, c.0 / MIB))
            .collect();
        let top: Vec<String> = other
            .iter()
            .take(8)
            .map(|(b, a)| format!("{b:#x} {}M/{}r", a.private / MIB, a.regions))
            .collect();
        format!(
            "commit census ({} ms): private title {} MiB, heaps {} MiB ({}), other {} MiB [{}]; largest other: {}; not private: mapped {} MiB, image {} MiB",
            self.took_ms,
            t / MIB,
            heap / MIB,
            self.heaps.len(),
            total_other / MIB,
            classes.join(", "),
            top.join(", "),
            mapped / MIB,
            image / MIB
        )
    }
}

/// Walks the address space once.
#[cfg(windows)]
pub fn walk() -> Option<Census> {
    #[repr(C)]
    #[derive(Default)]
    struct Mbi {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualQuery(addr: *const std::ffi::c_void, info: *mut Mbi, len: usize) -> usize;
        fn GetProcessHeaps(n: u32, heaps: *mut *mut std::ffi::c_void) -> u32;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_PRIVATE: u32 = 0x2_0000;
    const MEM_MAPPED: u32 = 0x4_0000;
    const MEM_IMAGE: u32 = 0x100_0000;
    const TOP: usize = 0x7FFF_FFFF_0000;

    let started = std::time::Instant::now();
    let mut c = Census::default();
    let mut heaps = vec![std::ptr::null_mut(); 256];
    // SAFETY: the buffer holds `heaps.len()` handles.
    let n = unsafe { GetProcessHeaps(heaps.len() as u32, heaps.as_mut_ptr()) } as usize;
    c.heaps = heaps[..n.min(heaps.len())]
        .iter()
        .map(|&h| h as u64)
        .collect();

    let mut addr = 0usize;
    let mut mbi = Mbi::default();
    while addr < TOP {
        // SAFETY: VirtualQuery only writes the out-structure of the given size.
        let got = unsafe { VirtualQuery(addr as *const _, &mut mbi, std::mem::size_of::<Mbi>()) };
        if got == 0 || mbi.region_size == 0 {
            break;
        }
        if mbi.state == MEM_COMMIT {
            let a = c.by_base.entry(mbi.allocation_base as u64).or_default();
            let len = mbi.region_size as u64;
            match mbi.kind {
                MEM_PRIVATE => a.private += len,
                MEM_MAPPED => a.mapped += len,
                MEM_IMAGE => a.image += len,
                _ => {}
            }
            a.regions = a.regions.saturating_add(1);
        }
        addr = mbi.base_address.saturating_add(mbi.region_size);
    }
    c.took_ms = started.elapsed().as_millis() as u64;
    Some(c)
}

#[cfg(not(windows))]
pub fn walk() -> Option<Census> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_splits_title_heaps_and_others() {
        let mut c = Census {
            heaps: vec![0x1000],
            ..Default::default()
        };
        c.by_base.insert(
            0x1000,
            Allocation {
                private: 10 * MIB,
                regions: 2,
                ..Default::default()
            },
        );
        c.by_base.insert(
            0x9_0000_0000,
            Allocation {
                private: 100 * MIB,
                regions: 9,
                ..Default::default()
            },
        );
        c.by_base.insert(
            0x2000_0000,
            Allocation {
                private: 300 * MIB,
                regions: 1,
                ..Default::default()
            },
        );
        c.by_base.insert(
            0x3000_0000,
            Allocation {
                mapped: 50 * MIB,
                regions: 1,
                ..Default::default()
            },
        );
        let line = c.line(|b| b >= 0x9_0000_0000);
        assert!(line.contains("private title 100 MiB"), "{line}");
        assert!(line.contains("heaps 10 MiB (1)"), "{line}");
        assert!(line.contains("other 300 MiB [>=256M 1x 300M]"), "{line}");
        assert!(line.contains("largest other: 0x20000000 300M/1r"), "{line}");
        assert!(line.contains("mapped 50 MiB"), "{line}");
    }

    #[test]
    fn ranges_lookup() {
        let r = vec![(0x1000, 0x1000), (0x10000, 0x100)];
        assert!(in_ranges(&r, 0x1000) && in_ranges(&r, 0x1fff) && in_ranges(&r, 0x100ff));
        assert!(!in_ranges(&r, 0xfff) && !in_ranges(&r, 0x2000) && !in_ranges(&r, 0x10100));
    }

    #[cfg(windows)]
    #[test]
    fn walk_finds_this_process() {
        let c = walk().unwrap();
        assert!(!c.heaps.is_empty());
        assert!(c.by_base.values().any(|a| a.image > 0));
    }
}
