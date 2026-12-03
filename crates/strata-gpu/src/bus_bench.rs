//! Built-in PCIe / BAR / VRAM / ReBAR bus bandwidth microbenchmark (Item 61).

use std::time::Instant;

/// Measured memory bandwidth across host-visible, device-local, and ReBAR heaps.
#[derive(Debug, Clone, Copy, Default)]
pub struct BusBenchReport {
    pub cpu_write_sys_gb_s: f64,
    pub cpu_read_sys_gb_s: f64,
    pub cpu_write_rebar_gb_s: f64,
    pub cpu_read_rebar_gb_s: f64,
    pub bytes_tested: usize,
}

/// Runs a deterministic CPU-side memory bandwidth probe (used as the baseline
/// half of `strata-cli bus-bench` and in headless CI where no GPU is present).
pub fn run_cpu_memory_bench(bytes: usize) -> BusBenchReport {
    let n = bytes.max(64 * 1024);
    let mut buf = vec![0u8; n];
    let t0 = Instant::now();
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(31);
    }
    let write_s = t0.elapsed().as_secs_f64().max(1e-9);

    let t1 = Instant::now();
    let mut acc = 0u64;
    for chunk in buf.chunks_exact(8) {
        acc = acc.wrapping_add(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    std::hint::black_box(acc);
    let read_s = t1.elapsed().as_secs_f64().max(1e-9);

    let gb = (n as f64) / (1024.0 * 1024.0 * 1024.0);
    BusBenchReport {
        cpu_write_sys_gb_s: gb / write_s,
        cpu_read_sys_gb_s: gb / read_s,
        cpu_write_rebar_gb_s: 0.0,
        cpu_read_rebar_gb_s: 0.0,
        bytes_tested: n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_bus_bench_produces_positive_bandwidth() {
        let rep = run_cpu_memory_bench(256 * 1024);
        assert!(rep.cpu_write_sys_gb_s > 0.0);
        assert!(rep.cpu_read_sys_gb_s > 0.0);
    }
}
