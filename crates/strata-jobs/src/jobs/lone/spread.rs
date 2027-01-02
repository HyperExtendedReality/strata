use super::fan::fan;
use std::arch::x86_64::_rdtsc;
use std::sync::atomic::{AtomicU32, Ordering};

const PROBE: u64 = 24_000;
const PIECE: u64 = 68_000;
const MOST: u64 = 8;

pub(super) fn spread(count: u32, body: &(dyn Fn(u32) + Sync)) {
    let began = unsafe { _rdtsc() };
    let mut done = 0;
    let mut spent = 0;
    while done < count && spent < PROBE {
        body(done);
        done += 1;
        spent = unsafe { _rdtsc() }.wrapping_sub(began);
    }
    let left = count - done;
    if left == 0 {
        return;
    }
    let ahead = spent / u64::from(done) * u64::from(left);
    let pieces = (ahead / PIECE + 1).min(MOST).min(u64::from(left)) as u32;
    share(done, count, pieces, body);
}

pub(super) fn share(first: u32, count: u32, pieces: u32, body: &(dyn Fn(u32) + Sync)) {
    let left = count.saturating_sub(first);
    if pieces < 2 || left < 2 {
        return (first..count).for_each(body);
    }
    let step = (left / (pieces * 4)).max(1);
    let next = AtomicU32::new(first);
    fan(pieces, &|_| {
        loop {
            let from = next.fetch_add(step, Ordering::Relaxed);
            if from >= count {
                break;
            }
            (from..count.min(from + step)).for_each(body);
        }
    });
}
