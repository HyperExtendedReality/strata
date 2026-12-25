//! A clock for timing what runs thousands of times a frame.
//!
//! `Instant::now` asks Windows for the performance counter; around every
//! descriptor and draw that came to 6% of the replay thread (run G270). The
//! processor's own cycle counter is one instruction. It only feeds the log's
//! figures: anything that waits or decides by time keeps `Instant`.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// A moment, in cycles.
#[derive(Debug, Clone, Copy)]
pub struct Tick(u64);

/// Nanoseconds per cycle, measured once over a few milliseconds.
fn scale() -> f64 {
    static SCALE: OnceLock<f64> = OnceLock::new();
    *SCALE.get_or_init(|| {
        let (from, t) = (Tick::now(), Instant::now());
        while t.elapsed() < Duration::from_millis(3) {
            std::hint::spin_loop();
        }
        let cycles = Tick::now().0.saturating_sub(from.0).max(1);
        t.elapsed().as_nanos() as f64 / cycles as f64
    })
}

impl Tick {
    #[inline]
    pub fn now() -> Self {
        // SAFETY: every x86-64 processor has it.
        Self(unsafe { std::arch::x86_64::_rdtsc() })
    }

    /// Time since, zero if the counter went back (another core).
    #[inline]
    pub fn elapsed(self) -> Duration {
        let cycles = Self::now().0.saturating_sub(self.0);
        Duration::from_nanos((cycles as f64 * scale()) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_agrees_with_the_system_clock() {
        scale();
        let (tick, t) = (Tick::now(), Instant::now());
        std::thread::sleep(Duration::from_millis(40));
        let (a, b) = (tick.elapsed().as_secs_f64(), t.elapsed().as_secs_f64());
        assert!((a - b).abs() < 0.1 * b, "{a} against {b}");
    }
}
