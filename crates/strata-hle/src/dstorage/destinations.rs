//! Ported from MiniXS (`larp-hle/src/modules/dstorage/destinations.rs`):
//! the index of the title-memory ranges that DirectStorage reads still write.
//!
//! The streaming pager asks while holding its allocator lock. Do not walk
//! thousands of queued reads under the storage scheduler's lock for each
//! block it tries to reuse. Overlaps, duplicates and adjacent requests are
//! distinct; a read remains indexed until its destination has actually landed.
use std::collections::BTreeMap;

pub(super) struct Destinations {
    // Host destinations can be wider than the source ABI's u32 length.
    ranges: [BTreeMap<(usize, usize), usize>; usize::BITS as usize],
    nonempty: u64,
}

impl Default for Destinations {
    fn default() -> Self {
        Self {
            ranges: std::array::from_fn(|_| BTreeMap::new()),
            nonempty: 0,
        }
    }
}

impl Destinations {
    fn key((at, len): (usize, usize)) -> (usize, (usize, usize)) {
        let len = len.max(1);
        (len.ilog2() as usize, (at, at.saturating_add(len)))
    }

    pub(super) fn add(&mut self, dest: Option<(usize, usize)>) {
        let Some(dest) = dest else { return };
        let (class, key) = Self::key(dest);
        *self.ranges[class].entry(key).or_default() += 1;
        self.nonempty |= 1 << class;
    }

    pub(super) fn remove(&mut self, dest: Option<(usize, usize)>) {
        let Some(dest) = dest else { return };
        let (class, key) = Self::key(dest);
        let range = &mut self.ranges[class];
        if let std::collections::btree_map::Entry::Occupied(mut e) = range.entry(key) {
            *e.get_mut() -= 1;
            if *e.get() == 0 {
                e.remove();
            }
        }
        if range.is_empty() {
            self.nonempty &= !(1 << class);
        }
    }

    pub(super) fn meets(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        let mut active = self.nonempty;
        while active != 0 {
            let class = active.trailing_zeros() as usize;
            active &= active - 1;
            let max_len = if class + 1 == usize::BITS as usize {
                usize::MAX
            } else {
                (1usize << (class + 1)) - 1
            };
            let first = at.saturating_sub(max_len - 1);
            if self.ranges[class]
                .range((first, 0)..(end, 0))
                .rev()
                .any(|(&(_, to), _)| at < to)
            {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(live: &[(usize, usize)], at: usize, len: usize) -> bool {
        live.iter()
            .any(|&(a, n)| a < at.saturating_add(len.max(1)) && at < a.saturating_add(n.max(1)))
    }

    #[test]
    fn a_block_is_reusable_only_after_its_last_overlapping_read_lands_or_is_cancelled() {
        let mut idx = Destinations::default();
        let mut live = vec![
            (0x18000, 0x24000),
            (0x20000, 0x200),
            (0x20000, 0x200),
            (0x40000, 0),
        ];
        for &r in &live {
            idx.add(Some(r));
        }
        for _ in 0..=live.len() {
            for at in [
                0x17fff, 0x18000, 0x20000, 0x201ff, 0x20200, 0x3bfff, 0x3c000, 0x40000, 0x40001,
            ] {
                for len in [0, 1, 0x10000] {
                    assert_eq!(idx.meets(at, len), scan(&live, at, len));
                }
            }
            if !live.is_empty() {
                idx.remove(Some(live.remove(0)));
            }
        }
        assert_eq!(idx.nonempty, 0);
        idx.add(Some((usize::MAX - 5, u32::MAX as usize)));
        assert!(idx.meets(usize::MAX - 1, 0));
        assert!(!idx.meets(0, 1));
    }

    #[test]
    fn large_host_ranges_are_indexed() {
        let mut idx = Destinations::default();
        let range = (0x1000, (u32::MAX as usize) + 1);
        idx.add(Some(range));
        assert!(idx.meets(0x1000 + u32::MAX as usize, 1));
        assert!(!idx.meets(0x1000 + range.1, 1));
        idx.remove(Some(range));
        assert!(!idx.meets(0x1000, 1));
    }
}
