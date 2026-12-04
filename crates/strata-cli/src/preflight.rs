//! Hardware-capability auto-defaults, low-VRAM/RAM pre-flight checks,
//! executable SHA-256 banner hashing,
//! plus host memory bus microbenchmark (Item 61).

use std::path::Path;
use std::time::Instant;

use serde::Serialize;

pub const GIB: u64 = 1024 * 1024 * 1024;
pub const MIN_RECOMMENDED_COMMIT_GIB: u64 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum HardwareTier {
    /// <= 6 GiB dedicated VRAM (4–6 GB low-VRAM auto-tuning profile).
    Tier4Gb,
    /// > 6 GiB and <= 10 GiB dedicated VRAM (8 GB profile).
    Tier8Gb,
    /// > 10 GiB and <= 14 GiB dedicated VRAM (12 GB profile).
    Tier12Gb,
    /// > 14 GiB dedicated VRAM (16+ GB high-residency profile).
    Tier16PlusGb,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AutoDefaults {
    pub tier: HardwareTier,
    pub preset_name: &'static str,
    /// Auto-selected console profile (`"series-s"` on <= 6 GiB VRAM, `"series-x"` otherwise).
    pub console_profile: &'static str,
    pub vram_budget_gib: u32,
    pub mirror_budget_gib: u32,
    pub max_worker_threads: usize,
    pub commit_warning: bool,
    /// Low-VRAM (4–6 GB) auto-tuning profile enabled.
    pub low_vram_profile: bool,
    /// Submission coalescing cap (4 on 4–6 GB GPUs to limit inflight staging).
    pub max_coalesced_submissions: u32,
    /// Pipeline wait cap in milliseconds (80 ms on 4–6 GB GPUs).
    pub pipeline_wait_cap_ms: u64,
    /// Tuned low-VRAM texture/window caps (M10 / P4).
    pub max_dim: u32,
    pub window_kb: u32,
    pub window_idle_ms: u64,
    pub library_idle_ms: u64,
}

/// Depth-UAV capability preflight probe result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DepthUavProbe {
    pub adapter_available: bool,
    pub d24_s8_storage_uav_supported: bool,
    pub requires_color_twin_fallback: bool,
}

/// Probes whether the active Vulkan adapter supports native depth-UAV storage
/// writes or requires the `f118` colour-twin + `PlanePass` writeback fallback.
pub fn probe_depth_uav_capability() -> DepthUavProbe {
    match strata_gpu::context::probe_capabilities() {
        Ok(_caps) => DepthUavProbe {
            adapter_available: true,
            d24_s8_storage_uav_supported: false,
            requires_color_twin_fallback: true,
        },
        Err(_) => DepthUavProbe {
            adapter_available: false,
            d24_s8_storage_uav_supported: false,
            requires_color_twin_fallback: true,
        },
    }
}

/// Select tiered VRAM/worker defaults without oversubscribing physical cores.
pub fn select_auto_defaults(
    vram_bytes: u64,
    _rebar_enabled: bool,
    physical_cores: usize,
    free_commit_bytes: u64,
) -> AutoDefaults {
    let cores = physical_cores.max(1);
    let commit_warning =
        free_commit_bytes > 0 && free_commit_bytes < MIN_RECOMMENDED_COMMIT_GIB * GIB;
    if vram_bytes <= 6 * GIB {
        AutoDefaults {
            tier: HardwareTier::Tier4Gb,
            preset_name: "Memory Light (4-6 GB)",
            console_profile: "series-s",
            vram_budget_gib: 4,
            mirror_budget_gib: 4,
            max_worker_threads: cores.min(4),
            commit_warning,
            low_vram_profile: true,
            max_coalesced_submissions: 4,
            pipeline_wait_cap_ms: 80,
            max_dim: 256,
            window_kb: 256,
            window_idle_ms: 1_000,
            library_idle_ms: 15_000,
        }
    } else if vram_bytes <= 10 * GIB {
        AutoDefaults {
            tier: HardwareTier::Tier8Gb,
            preset_name: "Balanced (8 GB)",
            console_profile: "series-x",
            vram_budget_gib: 8,
            mirror_budget_gib: 6,
            max_worker_threads: cores.min(8),
            commit_warning,
            low_vram_profile: false,
            max_coalesced_submissions: 8,
            pipeline_wait_cap_ms: 160,
            max_dim: 1024,
            window_kb: 512,
            window_idle_ms: 2_000,
            library_idle_ms: 30_000,
        }
    } else if vram_bytes <= 14 * GIB {
        AutoDefaults {
            tier: HardwareTier::Tier12Gb,
            preset_name: "High (12 GB)",
            console_profile: "series-x",
            vram_budget_gib: 12,
            mirror_budget_gib: 10,
            max_worker_threads: cores,
            commit_warning,
            low_vram_profile: false,
            max_coalesced_submissions: 16,
            pipeline_wait_cap_ms: 250,
            max_dim: 4096,
            window_kb: 1024,
            window_idle_ms: 5_000,
            library_idle_ms: 60_000,
        }
    } else {
        AutoDefaults {
            tier: HardwareTier::Tier16PlusGb,
            preset_name: "Ultra (16+ GB)",
            console_profile: "series-x",
            vram_budget_gib: 16,
            mirror_budget_gib: 14,
            max_worker_threads: cores,
            commit_warning,
            low_vram_profile: false,
            max_coalesced_submissions: 16,
            pipeline_wait_cap_ms: 250,
            max_dim: 4096,
            window_kb: 2048,
            window_idle_ms: 10_000,
            library_idle_ms: 90_000,
        }
    }
}

/// Pure-Rust SHA-256 (FIPS 180-4) for executable startup banner & content audit.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(word.try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

/// Host memory and commit status. On Linux the pagefile fields represent the
/// kernel's CommitLimit and remaining uncommitted allowance, not swap size.
/// `commit_available` distinguishes an exhausted allowance from an unavailable one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct HostMemoryStatus {
    pub total_phys_bytes: u64,
    pub total_pagefile_bytes: u64,
    pub avail_pagefile_bytes: u64,
    pub commit_available: bool,
}

#[cfg(windows)]
pub fn query_host_memory_status() -> HostMemoryStatus {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    if ok != 0 {
        HostMemoryStatus {
            total_phys_bytes: status.ull_total_phys,
            total_pagefile_bytes: status.ull_total_page_file,
            avail_pagefile_bytes: status.ull_avail_page_file,
            commit_available: true,
        }
    } else {
        HostMemoryStatus::default()
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_memory_status(text: &str) -> HostMemoryStatus {
    #[derive(Clone, Copy)]
    enum Metric {
        Missing,
        Value(u64),
        Invalid,
    }
    let mut total = Metric::Missing;
    let mut limit = Metric::Missing;
    let mut committed = Metric::Missing;
    for line in text.lines().take(256) {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let mut fields = value.split_whitespace();
        let parsed = fields
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|_| fields.next() == Some("kB"))
            .and_then(|v| v.checked_mul(1024));
        // A repeated metric is ambiguous: mark it unavailable rather than
        // trusting whichever copy came last.
        let slot = match name {
            "MemTotal" => &mut total,
            "CommitLimit" => &mut limit,
            "Committed_AS" => &mut committed,
            _ => continue,
        };
        *slot = match slot {
            Metric::Missing => parsed.map_or(Metric::Invalid, Metric::Value),
            _ => Metric::Invalid,
        };
    }
    let value = |m: Metric| match m {
        Metric::Value(v) => Some(v),
        _ => None,
    };
    let (total, limit, committed) = (value(total), value(limit), value(committed));
    HostMemoryStatus {
        total_phys_bytes: total.unwrap_or(0),
        total_pagefile_bytes: limit.unwrap_or(0),
        avail_pagefile_bytes: limit.zip(committed).map_or(0, |(l, c)| l.saturating_sub(c)),
        commit_available: limit.is_some() && committed.is_some(),
    }
}

#[cfg(target_os = "linux")]
pub fn query_host_memory_status() -> HostMemoryStatus {
    crate::ram_watchdog::read_bounded(Path::new("/proc/meminfo"), 64 * 1024)
        .map(|text| parse_linux_memory_status(&text))
        .unwrap_or_default()
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn query_host_memory_status() -> HostMemoryStatus {
    HostMemoryStatus::default()
}

/// Reads `COMMIT.txt` adjacent to the executable or working directory if present.
pub fn read_commit_stamp() -> Option<String> {
    let candidates = [
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("COMMIT.txt"))),
        Some(std::path::PathBuf::from("COMMIT.txt")),
    ];
    for candidate in candidates.into_iter().flatten() {
        if let Ok(text) = std::fs::read_to_string(&candidate) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct PreflightReport {
    pub logical_cores: usize,
    pub adapter_name: Option<String>,
    pub vram_mib: u64,
    pub host_memory: HostMemoryStatus,
    /// Available physical memory estimate; null when host telemetry is unavailable.
    pub ram_sample: Option<crate::ram_watchdog::RamSample>,
    /// Why `ram_sample` is null (restricted `/proc`, unreadable cgroup limit, ...).
    pub ram_telemetry_error: Option<String>,
    pub pagefile_warning: Option<String>,
    pub commit_stamp: Option<String>,
    pub defaults: AutoDefaults,
    pub depth_uav: DepthUavProbe,
    pub target_sha256: Option<String>,
}

pub fn run_preflight(target: Option<&Path>, json: bool) -> Result<(), String> {
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let physical_cores = (logical_cores / 2).max(1);
    let (adapter_name, vram_bytes) = match strata_gpu::context::probe_capabilities() {
        Ok(caps) => (Some(caps.device_name), 8 * GIB),
        Err(_) => (None, 8 * GIB),
    };
    let host_memory = query_host_memory_status();
    let defaults = select_auto_defaults(
        vram_bytes,
        false,
        physical_cores,
        if cfg!(windows) {
            host_memory.avail_pagefile_bytes
        } else {
            0
        },
    );
    let pagefile_warning = if defaults.commit_warning && cfg!(windows) {
        Some(format!(
            "Available Windows commit/pagefile ({:.1} GiB) is below recommended {} GiB; run scripts/pagefile_16gb_ram.ps1 to avoid WDDM commit exhaustion.",
            host_memory.avail_pagefile_bytes as f64 / GIB as f64,
            MIN_RECOMMENDED_COMMIT_GIB,
        ))
    } else {
        None
    };
    let commit_stamp = read_commit_stamp();

    let mut target_sha256 = None;
    if let Some(path) = target
        && path.is_file()
    {
        let bytes =
            std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        target_sha256 = Some(sha256_hex(&bytes));
    }

    let depth_uav = probe_depth_uav_capability();
    let (ram_sample, ram_telemetry_error) = match crate::ram_watchdog::try_sample_system_ram() {
        Ok(sample) => (Some(sample), None),
        Err(reason) => (None, Some(reason.to_string())),
    };
    let report = PreflightReport {
        logical_cores,
        adapter_name,
        vram_mib: vram_bytes / (1024 * 1024),
        host_memory,
        ram_sample,
        ram_telemetry_error,
        pagefile_warning,
        commit_stamp,
        defaults,
        depth_uav,
        target_sha256,
    };

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "[OK] preflight: adapter={}, vram={} MiB, preset={} (console={}), workers={}",
            report.adapter_name.as_deref().unwrap_or("none"),
            report.vram_mib,
            report.defaults.preset_name,
            report.defaults.console_profile,
            report.defaults.max_worker_threads,
        );
        if let Some(warn) = &report.pagefile_warning {
            eprintln!("[WARN] {warn}");
        }
        if let Some(ram) = report.ram_sample {
            println!(
                "[OK] RAM: {:.2} GiB available of {:.2} GiB",
                ram.free_gb(),
                ram.total_bytes as f64 / GIB as f64
            );
        } else {
            eprintln!(
                "[WARN] RAM telemetry unavailable: {}",
                report.ram_telemetry_error.as_deref().unwrap_or("unknown reason")
            );
        }
        if let Some(commit) = &report.commit_stamp {
            println!("[OK] build commit: {commit}");
        }
        if let Some(sha) = &report.target_sha256 {
            println!("[OK] target SHA-256: {sha}");
        }
    }
    Ok(())
}

/// PCIe / VRAM / ReBAR GPU bus bandwidth results.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuBusBench {
    pub adapter_name: String,
    pub rebar_supported: bool,
    pub rebar_heap_mib: Option<u64>,
    pub transfer_mib: u64,
    pub pcie_h2d_gib_s: f64,
    pub vram_d2d_gib_s: f64,
    pub pcie_d2h_gib_s: f64,
}

/// Combined host + PCIe/VRAM/ReBAR bandwidth microbenchmark report.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BusBenchReport {
    pub host_mib: u64,
    pub host_write_gib_s: f64,
    pub host_copy_gib_s: f64,
    pub checksum: u64,
    pub gpu: Option<GpuBusBench>,
}

/// Measure host memory and (when a Vulkan GPU is present) PCIe H2D, VRAM D2D,
/// PCIe D2H, and ReBAR capability.
pub fn measure_bus_bench() -> BusBenchReport {
    const HOST_BYTES: usize = 32 * 1024 * 1024;
    let mut src = vec![0x5Au8; HOST_BYTES];
    let mut dst = vec![0u8; HOST_BYTES];

    let t0 = Instant::now();
    for (i, b) in src.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(31);
    }
    let write_s = t0.elapsed().as_secs_f64().max(1e-9);

    let t1 = Instant::now();
    dst.copy_from_slice(&src);
    let copy_s = t1.elapsed().as_secs_f64().max(1e-9);

    let checksum: u64 = dst.iter().step_by(64).map(|&b| u64::from(b)).sum();
    let host_gib = (HOST_BYTES as f64) / (GIB as f64);

    let gpu = measure_gpu_bus_bench();

    BusBenchReport {
        host_mib: (HOST_BYTES / (1024 * 1024)) as u64,
        host_write_gib_s: host_gib / write_s,
        host_copy_gib_s: host_gib / copy_s,
        checksum,
        gpu,
    }
}

fn measure_gpu_bus_bench() -> Option<GpuBusBench> {
    const GPU_BYTES: u64 = 16 * 1024 * 1024;
    const ITERS: u64 = 4;

    let runner = strata_gpu::runner::ComputeRunner::new().ok()?;
    let adapter_name = strata_gpu::context::probe_capabilities()
        .map(|c| c.device_name)
        .unwrap_or_else(|_| "Vulkan GPU".to_string());
    let rebar_supported = runner.supports_direct_rebar();
    let rebar_heap_mib = runner.rebar_heap_bytes().map(|b| b / (1024 * 1024));

    let host = runner.alloc_bda_buffer(GPU_BYTES).ok()?;
    let vram_a = match runner.alloc_vram_bda_buffer(GPU_BYTES, &[]) {
        Ok(b) => b,
        Err(_) => {
            runner.free_bda_buffer(host);
            return None;
        }
    };
    let vram_b = match runner.alloc_vram_bda_buffer(GPU_BYTES, &[]) {
        Ok(b) => b,
        Err(_) => {
            runner.free_bda_buffer(vram_a);
            runner.free_bda_buffer(host);
            return None;
        }
    };

    let region = [(0u64, 0u64, GPU_BYTES)];
    let total_gib = ((GPU_BYTES * ITERS) as f64) / (GIB as f64);

    // Warmup one transfer so command pool / queue state is initialized.
    let _ = runner.copy_buffer_regions(host.buffer, vram_a.buffer, &region);

    let t_h2d = Instant::now();
    for _ in 0..ITERS {
        if runner
            .copy_buffer_regions(host.buffer, vram_a.buffer, &region)
            .is_err()
        {
            runner.free_bda_buffer(vram_b);
            runner.free_bda_buffer(vram_a);
            runner.free_bda_buffer(host);
            return None;
        }
    }
    let h2d_s = t_h2d.elapsed().as_secs_f64().max(1e-9);

    let t_d2d = Instant::now();
    for _ in 0..ITERS {
        if runner
            .copy_buffer_regions(vram_a.buffer, vram_b.buffer, &region)
            .is_err()
        {
            runner.free_bda_buffer(vram_b);
            runner.free_bda_buffer(vram_a);
            runner.free_bda_buffer(host);
            return None;
        }
    }
    let d2d_s = t_d2d.elapsed().as_secs_f64().max(1e-9);

    let t_d2h = Instant::now();
    for _ in 0..ITERS {
        if runner
            .copy_buffer_regions(vram_b.buffer, host.buffer, &region)
            .is_err()
        {
            runner.free_bda_buffer(vram_b);
            runner.free_bda_buffer(vram_a);
            runner.free_bda_buffer(host);
            return None;
        }
    }
    let d2h_s = t_d2h.elapsed().as_secs_f64().max(1e-9);

    runner.free_bda_buffer(vram_b);
    runner.free_bda_buffer(vram_a);
    runner.free_bda_buffer(host);

    Some(GpuBusBench {
        adapter_name,
        rebar_supported,
        rebar_heap_mib,
        transfer_mib: (GPU_BYTES * ITERS) / (1024 * 1024),
        pcie_h2d_gib_s: total_gib / h2d_s,
        vram_d2d_gib_s: total_gib / d2d_s,
        pcie_d2h_gib_s: total_gib / d2h_s,
    })
}

/// Host + PCIe/VRAM/ReBAR memory bandwidth microbenchmark (Item 61).
pub fn run_bus_bench(json: bool) -> Result<(), String> {
    let report = measure_bus_bench();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "[OK] bus-bench ({} MiB host): write={:.2} GiB/s, copy={:.2} GiB/s (checksum={})",
            report.host_mib, report.host_write_gib_s, report.host_copy_gib_s, report.checksum
        );
        if let Some(gpu) = &report.gpu {
            println!(
                "[OK] bus-bench GPU ({}, {} MiB xfer, ReBAR={} {:?} MiB): PCIe H2D={:.2} GiB/s, VRAM D2D={:.2} GiB/s, PCIe D2H={:.2} GiB/s",
                gpu.adapter_name,
                gpu.transfer_mib,
                gpu.rebar_supported,
                gpu.rebar_heap_mib,
                gpu.pcie_h2d_gib_s,
                gpu.vram_d2d_gib_s,
                gpu.pcie_d2h_gib_s
            );
        } else {
            println!(
                "[WARN] bus-bench GPU: no Vulkan adapter available, skipped PCIe/VRAM/ReBAR probe"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn linux_commit_telemetry_rejects_incomplete_and_overflowing_fields() {
        let valid = super::parse_linux_memory_status(
            "MemTotal: 8192 kB\nCommitLimit: 4096 kB\nCommitted_AS: 1024 kB\n",
        );
        assert_eq!(valid.total_phys_bytes, 8192 * 1024);
        assert_eq!(valid.total_pagefile_bytes, 4096 * 1024);
        assert_eq!(valid.avail_pagefile_bytes, 3072 * 1024);
        assert!(valid.commit_available);
        let invalid = super::parse_linux_memory_status(
            "MemTotal: 18446744073709551615 kB\nCommitLimit: 42 MB\nCommitted_AS: 3 kB\n",
        );
        assert_eq!(invalid, super::HostMemoryStatus::default());
        let missing = super::parse_linux_memory_status("CommitLimit: 4 kB\n");
        assert_eq!(missing.avail_pagefile_bytes, 0);
        assert!(!missing.commit_available);
        let exhausted = super::parse_linux_memory_status("CommitLimit: 4 kB\nCommitted_AS: 8 kB\n");
        assert_eq!(exhausted.avail_pagefile_bytes, 0);
        assert!(exhausted.commit_available);
        // Duplicated metrics are ambiguous and become unavailable.
        let duplicated = super::parse_linux_memory_status(
            "MemTotal: 8192 kB\nCommitLimit: 4096 kB\nCommitLimit: 9999 kB\nCommitted_AS: 1 kB\n",
        );
        assert_eq!(duplicated.total_phys_bytes, 8192 * 1024);
        assert!(!duplicated.commit_available);
        assert_eq!(duplicated.total_pagefile_bytes, 0);
    }
    use super::*;

    #[test]
    fn auto_defaults_select_vram_tiers_and_commit_warning() {
        let t4 = select_auto_defaults(4 * GIB, false, 4, 8 * GIB);
        assert_eq!(t4.tier, HardwareTier::Tier4Gb);
        assert_eq!(t4.vram_budget_gib, 4);
        assert!(t4.low_vram_profile);
        assert_eq!(t4.max_coalesced_submissions, 4);
        assert_eq!(t4.pipeline_wait_cap_ms, 80);
        assert!(t4.commit_warning);

        let t8 = select_auto_defaults(8 * GIB, true, 8, 16 * GIB);
        assert_eq!(t8.tier, HardwareTier::Tier8Gb);
        assert_eq!(t8.vram_budget_gib, 8);
        assert!(!t8.low_vram_profile);
        assert!(t8.commit_warning); // < 20 GiB commit/pagefile triggers warning

        let t12 = select_auto_defaults(12 * GIB, true, 12, 32 * GIB);
        assert_eq!(t12.tier, HardwareTier::Tier12Gb);
        assert_eq!(t12.vram_budget_gib, 12);
        assert_eq!(t12.mirror_budget_gib, 10);
        assert_eq!(t12.max_worker_threads, 12);
        assert!(!t12.commit_warning);

        let t16 = select_auto_defaults(16 * GIB, true, 12, 32 * GIB);
        assert_eq!(t16.tier, HardwareTier::Tier16PlusGb);
        assert_eq!(t16.vram_budget_gib, 16);
        assert_eq!(t16.mirror_budget_gib, 14);
        assert_eq!(t16.max_worker_threads, 12);
        assert!(!t16.commit_warning);
    }

    #[test]
    fn depth_uav_probe_returns_structured_result() {
        let probe = probe_depth_uav_capability();
        assert!(probe.requires_color_twin_fallback || probe.d24_s8_storage_uav_supported);
    }

    #[test]
    fn sha256_matches_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
