use crate::jobs::fan::{hands, offer};
use std::arch::x86_64::_rdtsc;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const PIECE: u64 = 14_000;
const MOST: u64 = 8;

pub(super) struct Pace(AtomicU32);

impl Pace {
    pub(super) const fn new(ticks: u32) -> Self {
        Self(AtomicU32::new(ticks))
    }

    pub(super) fn run(&self, units: usize, body: &(dyn Fn(Range<usize>) + Sync)) {
        if units == 0 {
            return;
        }
        let each = u64::from(self.0.load(Ordering::Relaxed));
        let pieces = (units as u64 * each / PIECE)
            .clamp(1, u64::from(hands()).clamp(1, MOST))
            .min(units as u64) as usize;
        let spent = AtomicU64::new(0);
        offer(pieces as u32, &|piece| {
            let piece = piece as usize;
            let began = unsafe { _rdtsc() };
            body(units * piece / pieces..units * (piece + 1) / pieces);
            spent.fetch_add(unsafe { _rdtsc() }.wrapping_sub(began), Ordering::Relaxed);
        });
        let seen = (spent.into_inner() / units as u64).min(each * 4);
        self.0
            .store(((each * 7 + seen) / 8).max(8) as u32, Ordering::Relaxed);
    }
}
