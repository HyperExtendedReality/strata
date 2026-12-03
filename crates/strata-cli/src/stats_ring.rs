//! Zero-alloc cross-process shared-memory stats ring & live monitor (Item 59).
//!
//! Layout: `RING_SLOTS` (512) × `METRICS_PER_SLOT` (64) `u64`s per slot, with
//! self-describing metric names in the header and scene-aligned A/B comparison
//! by `(mesh_hash, pixel_hash)` first-bind anchors.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub const STATS_RING_MAGIC: u64 = 0x5354_5241_5441_5247; // "STRATARG"
pub const STATS_RING_VERSION: u32 = 1;
pub const RING_SLOTS: usize = 512;
pub const METRICS_PER_SLOT: usize = 64;
pub const PAYLOAD_METRICS: usize = METRICS_PER_SLOT - 2;

pub const METRIC_FRAME_US: usize = 0;
pub const METRIC_GPU_NS: usize = 1;
pub const METRIC_PREP_NS: usize = 2;
pub const METRIC_FENCE_WAIT_NS: usize = 3;
pub const METRIC_UPLOAD_BYTES: usize = 4;
pub const METRIC_READBACK_BYTES: usize = 5;
pub const METRIC_DRAW_CALLS: usize = 6;
pub const METRIC_MESH_HASH: usize = 7;
pub const METRIC_PIXEL_HASH: usize = 8;
pub const METRIC_VRAM_USAGE_BYTES: usize = 9;
pub const METRIC_VRAM_BUDGET_BYTES: usize = 10;
pub const METRIC_COMMIT_AVAIL_BYTES: usize = 11;

pub const DEFAULT_METRIC_NAMES: &[&str] = &[
    "frame_us",
    "gpu_ns",
    "prep_ns",
    "fence_wait_ns",
    "upload_bytes",
    "readback_bytes",
    "draw_calls",
    "mesh_hash",
    "pixel_hash",
    "vram_usage_bytes",
    "vram_budget_bytes",
    "commit_avail_bytes",
];

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatsSlot {
    pub frame_index: u64,
    pub timestamp_ns: u64,
    pub metrics: [u64; PAYLOAD_METRICS],
}

impl Default for StatsSlot {
    fn default() -> Self {
        Self {
            frame_index: 0,
            timestamp_ns: 0,
            metrics: [0u64; PAYLOAD_METRICS],
        }
    }
}

impl StatsSlot {
    pub fn to_le_bytes(&self) -> [u8; METRICS_PER_SLOT * 8] {
        let mut buf = [0u8; METRICS_PER_SLOT * 8];
        buf[0..8].copy_from_slice(&self.frame_index.to_le_bytes());
        buf[8..16].copy_from_slice(&self.timestamp_ns.to_le_bytes());
        for (i, &m) in self.metrics.iter().enumerate() {
            let off = (i + 2) * 8;
            buf[off..off + 8].copy_from_slice(&m.to_le_bytes());
        }
        buf
    }

    pub fn from_le_bytes(buf: &[u8; METRICS_PER_SLOT * 8]) -> Self {
        let frame_index = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let timestamp_ns = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let mut metrics = [0u64; PAYLOAD_METRICS];
        for (i, m) in metrics.iter_mut().enumerate() {
            let off = (i + 2) * 8;
            *m = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
        }
        Self {
            frame_index,
            timestamp_ns,
            metrics,
        }
    }
}

/// In-process / file-backed zero-alloc 512 × 64 u64 stats ring.
pub struct StatsRing {
    write_seq: AtomicU64,
    metric_names: [[u8; 32]; PAYLOAD_METRICS],
    slots: Box<[StatsSlot; RING_SLOTS]>,
}

impl Default for StatsRing {
    fn default() -> Self {
        Self::new()
    }
}

impl StatsRing {
    pub fn new() -> Self {
        let mut metric_names = [[0u8; 32]; PAYLOAD_METRICS];
        for (i, name) in DEFAULT_METRIC_NAMES.iter().enumerate() {
            let bytes = name.as_bytes();
            let len = bytes.len().min(32);
            metric_names[i][..len].copy_from_slice(&bytes[..len]);
        }
        Self {
            write_seq: AtomicU64::new(0),
            metric_names,
            slots: Box::new([StatsSlot::default(); RING_SLOTS]),
        }
    }

    pub fn metric_name(&self, idx: usize) -> &str {
        if idx >= PAYLOAD_METRICS {
            return "";
        }
        let raw = &self.metric_names[idx];
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        std::str::from_utf8(&raw[..end]).unwrap_or("")
    }

    pub fn push(&mut self, slot: StatsSlot) -> u64 {
        let seq = self.write_seq.load(Ordering::Relaxed);
        self.slots[(seq as usize) % RING_SLOTS] = slot;
        let next = seq.wrapping_add(1);
        self.write_seq.store(next, Ordering::Release);
        next
    }

    pub fn write_seq(&self) -> u64 {
        self.write_seq.load(Ordering::Acquire)
    }

    pub fn read_since(&self, since_seq: &mut u64) -> Vec<StatsSlot> {
        let head = self.write_seq.load(Ordering::Acquire);
        if head <= *since_seq {
            return Vec::new();
        }
        let available = (head - *since_seq).min(RING_SLOTS as u64);
        let start = head - available;
        let mut out = Vec::with_capacity(available as usize);
        for seq in start..head {
            out.push(self.slots[(seq as usize) % RING_SLOTS]);
        }
        *since_seq = head;
        out
    }

    /// Persist the ring snapshot to a cross-process shared-memory backing file.
    pub fn write_shm_file(&self, path: &Path) -> io::Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        file.write_all(&STATS_RING_MAGIC.to_le_bytes())?;
        file.write_all(&STATS_RING_VERSION.to_le_bytes())?;
        file.write_all(&(RING_SLOTS as u32).to_le_bytes())?;
        file.write_all(&(METRICS_PER_SLOT as u32).to_le_bytes())?;
        file.write_all(&0u32.to_le_bytes())?;
        file.write_all(&self.write_seq().to_le_bytes())?;
        for name in &self.metric_names {
            file.write_all(name)?;
        }
        for slot in self.slots.iter() {
            file.write_all(&slot.to_le_bytes())?;
        }
        file.flush()
    }

    /// Read a cross-process shared-memory backing file.
    pub fn read_shm_file(path: &Path) -> io::Result<Self> {
        let mut file = OpenOptions::new().read(true).open(path)?;
        file.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; 32];
        file.read_exact(&mut hdr)?;
        let magic = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        if magic != STATS_RING_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid stats ring magic",
            ));
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != STATS_RING_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported stats ring version {version}"),
            ));
        }
        let write_seq = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
        let mut metric_names = [[0u8; 32]; PAYLOAD_METRICS];
        for name in &mut metric_names {
            file.read_exact(name)?;
        }
        let mut slots = Box::new([StatsSlot::default(); RING_SLOTS]);
        let mut buf = [0u8; METRICS_PER_SLOT * 8];
        for slot in slots.iter_mut() {
            file.read_exact(&mut buf)?;
            *slot = StatsSlot::from_le_bytes(&buf);
        }
        Ok(Self {
            write_seq: AtomicU64::new(write_seq),
            metric_names,
            slots,
        })
    }
}

/// First-bind scene anchor `(mesh_hash, pixel_hash)` for scene-aligned A/B comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SceneAnchor {
    pub mesh_hash: u64,
    pub pixel_hash: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneComparison {
    pub anchor: SceneAnchor,
    pub samples_a: usize,
    pub samples_b: usize,
    pub median_a_ms: f64,
    pub median_b_ms: f64,
    pub delta_ms: f64,
}

fn median_ms(values_us: &[u64]) -> f64 {
    if values_us.is_empty() {
        return 0.0;
    }
    let mut sorted = values_us.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    let med_us = (sorted[(n - 1) / 2] as f64 + sorted[n / 2] as f64) / 2.0;
    med_us / 1000.0
}

/// Align two runs by `(mesh_hash, pixel_hash)` anchors and compare median frame times.
pub fn compare_ab_by_anchor(run_a: &[StatsSlot], run_b: &[StatsSlot]) -> Vec<SceneComparison> {
    let mut map_a: BTreeMap<SceneAnchor, Vec<u64>> = BTreeMap::new();
    let mut map_b: BTreeMap<SceneAnchor, Vec<u64>> = BTreeMap::new();

    for s in run_a {
        let anchor = SceneAnchor {
            mesh_hash: s.metrics[METRIC_MESH_HASH],
            pixel_hash: s.metrics[METRIC_PIXEL_HASH],
        };
        if anchor.mesh_hash != 0 || anchor.pixel_hash != 0 {
            map_a
                .entry(anchor)
                .or_default()
                .push(s.metrics[METRIC_FRAME_US]);
        }
    }
    for s in run_b {
        let anchor = SceneAnchor {
            mesh_hash: s.metrics[METRIC_MESH_HASH],
            pixel_hash: s.metrics[METRIC_PIXEL_HASH],
        };
        if anchor.mesh_hash != 0 || anchor.pixel_hash != 0 {
            map_b
                .entry(anchor)
                .or_default()
                .push(s.metrics[METRIC_FRAME_US]);
        }
    }

    let mut out = Vec::new();
    for (anchor, vals_a) in &map_a {
        if let Some(vals_b) = map_b.get(anchor) {
            let med_a = median_ms(vals_a);
            let med_b = median_ms(vals_b);
            out.push(SceneComparison {
                anchor: *anchor,
                samples_a: vals_a.len(),
                samples_b: vals_b.len(),
                median_a_ms: med_a,
                median_b_ms: med_b,
                delta_ms: med_b - med_a,
            });
        }
    }
    out
}

/// Format slots as CSV for live timeline export.
pub fn format_slots_csv(slots: &[StatsSlot]) -> String {
    let mut out = String::from(
        "frame_index,timestamp_ns,frame_us,gpu_ns,prep_ns,fence_wait_ns,upload_bytes,readback_bytes,draw_calls,mesh_hash,pixel_hash,vram_usage_bytes,vram_budget_bytes,commit_avail_bytes\n",
    );
    for s in slots {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{:#018x},{:#018x},{},{},{}\n",
            s.frame_index,
            s.timestamp_ns,
            s.metrics[METRIC_FRAME_US],
            s.metrics[METRIC_GPU_NS],
            s.metrics[METRIC_PREP_NS],
            s.metrics[METRIC_FENCE_WAIT_NS],
            s.metrics[METRIC_UPLOAD_BYTES],
            s.metrics[METRIC_READBACK_BYTES],
            s.metrics[METRIC_DRAW_CALLS],
            s.metrics[METRIC_MESH_HASH],
            s.metrics[METRIC_PIXEL_HASH],
            s.metrics[METRIC_VRAM_USAGE_BYTES],
            s.metrics[METRIC_VRAM_BUDGET_BYTES],
            s.metrics[METRIC_COMMIT_AVAIL_BYTES],
        ));
    }
    out
}

pub fn command() -> Result<(), String> {
    let mut args = std::env::args().skip(2);
    let Some(path_str) = args.next() else {
        return Err("Usage: strata-cli monitor <shm-ring-file> [--csv OUT]".into());
    };
    let mut csv_out = None;
    while let Some(arg) = args.next() {
        if arg == "--csv" {
            csv_out = Some(
                args.next()
                    .ok_or_else(|| "--csv requires an output path".to_string())?,
            );
        }
    }
    let ring = StatsRing::read_shm_file(Path::new(&path_str))
        .map_err(|e| format!("failed to read stats ring {path_str}: {e}"))?;
    let mut cursor = 0u64;
    let slots = ring.read_since(&mut cursor);
    println!(
        "[OK] stats-ring: {} slots captured (write_seq={}, metric[0]={})",
        slots.len(),
        ring.write_seq(),
        ring.metric_name(0)
    );
    if let Some(csv_path) = csv_out {
        let csv = format_slots_csv(&slots);
        std::fs::write(&csv_path, csv)
            .map_err(|e| format!("failed to write CSV {csv_path}: {e}"))?;
        println!("[OK] exported {} rows to {csv_path}", slots.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_push_wrap_and_shm_roundtrip() {
        let mut ring = StatsRing::new();
        assert_eq!(ring.metric_name(METRIC_FRAME_US), "frame_us");
        assert_eq!(ring.metric_name(METRIC_MESH_HASH), "mesh_hash");

        for i in 0..(RING_SLOTS as u64 + 10) {
            let mut slot = StatsSlot {
                frame_index: i,
                timestamp_ns: i * 16_666_666,
                metrics: [0; PAYLOAD_METRICS],
            };
            slot.metrics[METRIC_FRAME_US] = 16_000 + i;
            ring.push(slot);
        }
        assert_eq!(ring.write_seq(), RING_SLOTS as u64 + 10);

        let mut cursor = 0;
        let read = ring.read_since(&mut cursor);
        assert_eq!(read.len(), RING_SLOTS);
        assert_eq!(read[0].frame_index, 10);
        assert_eq!(read.last().unwrap().frame_index, RING_SLOTS as u64 + 9);
        assert!(ring.read_since(&mut cursor).is_empty());

        let tmp = std::env::temp_dir().join("strata_stats_ring_test.shm");
        ring.write_shm_file(&tmp).expect("write shm");
        let loaded = StatsRing::read_shm_file(&tmp).expect("read shm");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.write_seq(), ring.write_seq());
        assert_eq!(loaded.metric_name(METRIC_PIXEL_HASH), "pixel_hash");
    }

    #[test]
    fn scene_aligned_ab_comparison_matches_anchors() {
        let make_slot = |frame, us, mesh, pixel| {
            let mut s = StatsSlot {
                frame_index: frame,
                timestamp_ns: frame * 16_000_000,
                metrics: [0; PAYLOAD_METRICS],
            };
            s.metrics[METRIC_FRAME_US] = us;
            s.metrics[METRIC_MESH_HASH] = mesh;
            s.metrics[METRIC_PIXEL_HASH] = pixel;
            s
        };
        let run_a = vec![
            make_slot(1, 20_000, 0xAAAA, 0x1111),
            make_slot(2, 22_000, 0xAAAA, 0x1111),
            make_slot(3, 30_000, 0xBBBB, 0x2222),
        ];
        let run_b = vec![
            make_slot(1, 16_000, 0xAAAA, 0x1111),
            make_slot(2, 16_000, 0xAAAA, 0x1111),
            make_slot(3, 18_000, 0xCCCC, 0x3333),
        ];
        let cmp = compare_ab_by_anchor(&run_a, &run_b);
        assert_eq!(cmp.len(), 1);
        assert_eq!(cmp[0].anchor.mesh_hash, 0xAAAA);
        assert!((cmp[0].median_a_ms - 21.0).abs() < 1e-6);
        assert!((cmp[0].median_b_ms - 16.0).abs() < 1e-6);
        assert!((cmp[0].delta_ms - (-5.0)).abs() < 1e-6);
    }
}
