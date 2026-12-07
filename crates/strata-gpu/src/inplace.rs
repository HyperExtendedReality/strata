//! Guest memory in-place for GPU (`STRATA_GUEST_IN_PLACE` / `STRATA_INPLACE=2`).
//!
//! Tracks shader-write ranges to flights under late wait, splits reader/writer
//! parts, enforces the shared `STRATA_INPLACE_MB` cap
//! and >4 GiB guard, and exposes a `live_inplace_slots` liveness guard for
//! cold resource eviction.

use std::collections::{HashMap, HashSet};

/// 4 GiB hard ceiling for in-place guest memory mapping.
pub const INPLACE_MAX_BYTES_4GIB: u64 = 4 * 1024 * 1024 * 1024;

/// Configuration for guest memory in-place mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestInPlaceConfig {
    /// Mode: 0 = off, 1 = read-only in-place, 2 = read-write guest in-place.
    pub mode: u8,
    /// Shared byte cap (`STRATA_INPLACE_MB`), clamped to <= 4 GiB.
    pub cap_bytes: u64,
}

impl GuestInPlaceConfig {
    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let first = |a: &str, b: &str| get(a).or_else(|| get(b));
        let explicit_guest = first("STRATA_GUEST_IN_PLACE", "STRATA_GUEST_IN_PLACE")
            .is_some_and(|v| v.trim() == "1");
        let mode = if explicit_guest {
            2
        } else {
            first("STRATA_INPLACE", "STRATA_INPLACE")
                .and_then(|v| v.trim().parse::<u8>().ok())
                .unwrap_or(0)
                .min(2)
        };
        let mb = first("STRATA_INPLACE_MB", "STRATA_INPLACE_MB")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(2048);
        let cap_bytes = mb.saturating_mul(1024 * 1024).min(INPLACE_MAX_BYTES_4GIB);
        Self { mode, cap_bytes }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }

    pub const fn enabled(&self) -> bool {
        self.mode >= 2
    }
}

/// A shader-written byte range `[start, end)` owned by a specific GPU flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InPlaceWriteRange {
    pub start: u64,
    pub end: u64,
    pub flight_id: u64,
}

impl InPlaceWriteRange {
    pub const fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    pub const fn overlaps(&self, start: u64, end: u64) -> bool {
        self.start < end && start < self.end
    }
}

/// Partition of a guest buffer into non-overlapping reader-only and writer-active parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartSplit {
    pub reader_ranges: Vec<(u64, u64)>,
    pub writer_ranges: Vec<(u64, u64)>,
}

/// Tracks active guest in-place mappings, flight shader writes, and live eviction guards.
#[derive(Debug, Default)]
pub struct GuestInPlaceTracker {
    pub config: GuestInPlaceConfig,
    /// Active mapped guest regions: `base_va -> byte_len`.
    mapped: HashMap<u64, u64>,
    mapped_bytes: u64,
    /// Pending shader-write ranges attached to in-flight GPU submissions.
    flight_writes: Vec<InPlaceWriteRange>,
    /// Live in-place descriptor/resource slots guarded against cold eviction.
    live_inplace_slots: HashSet<u64>,
}

impl Default for GuestInPlaceConfig {
    fn default() -> Self {
        Self {
            mode: 0,
            cap_bytes: 2048 * 1024 * 1024,
        }
    }
}

impl GuestInPlaceTracker {
    pub fn new(config: GuestInPlaceConfig) -> Self {
        Self {
            config,
            ..Default::default()
        }
    }

    /// Computes total mapped interior bytes across `[start_va, end_va)` even when
    /// the first and/or last pages of the streaming texture are unmapped (`4.4`).
    pub fn mapped_bytes_across_unmapped_endpoints(&self, start_va: u64, end_va: u64) -> u64 {
        if end_va <= start_va {
            return 0;
        }
        let mut intervals: Vec<(u64, u64)> = self
            .mapped
            .iter()
            .filter_map(|(&base, &len)| {
                let end = base.saturating_add(len);
                let s = base.max(start_va);
                let e = end.min(end_va);
                (e > s).then_some((s, e))
            })
            .collect();
        if intervals.is_empty() {
            return 0;
        }
        intervals.sort_unstable();
        let mut total = 0u64;
        let mut cur_s = intervals[0].0;
        let mut cur_e = intervals[0].1;
        for (s, e) in intervals.into_iter().skip(1) {
            if s <= cur_e {
                cur_e = cur_e.max(e);
            } else {
                total = total.saturating_add(cur_e - cur_s);
                cur_s = s;
                cur_e = e;
            }
        }
        total.saturating_add(cur_e - cur_s)
    }

    /// Attempts to register a guest VA range for in-place GPU access.
    /// Enforces the >4 GiB guard and shared `cap_bytes` budget.
    pub fn try_map(&mut self, base_va: u64, byte_len: u64) -> bool {
        if !self.config.enabled() || byte_len == 0 || byte_len > INPLACE_MAX_BYTES_4GIB {
            return false;
        }
        if let Some(&existing) = self.mapped.get(&base_va) {
            if existing >= byte_len {
                return true;
            }
            let delta = byte_len - existing;
            if self.mapped_bytes.saturating_add(delta) > self.config.cap_bytes {
                return false;
            }
            self.mapped.insert(base_va, byte_len);
            self.mapped_bytes += delta;
            return true;
        }
        if self.mapped_bytes.saturating_add(byte_len) > self.config.cap_bytes {
            return false;
        }
        self.mapped.insert(base_va, byte_len);
        self.mapped_bytes += byte_len;
        true
    }

    /// Records a shader-write range `[start, end)` for `flight_id` under late wait.
    pub fn record_shader_write(&mut self, start: u64, end: u64, flight_id: u64) {
        if end > start {
            self.flight_writes.push(InPlaceWriteRange {
                start,
                end,
                flight_id,
            });
        }
    }

    /// Returns the highest flight ID that must complete before CPU/reader access to `[start, end)`.
    pub fn required_flight_for_range(&self, start: u64, end: u64) -> Option<u64> {
        self.flight_writes
            .iter()
            .filter(|w| w.overlaps(start, end))
            .map(|w| w.flight_id)
            .max()
    }

    /// Retires all tracked shader writes for flights `<= completed_flight`.
    pub fn retire_flight(&mut self, completed_flight: u64) {
        self.flight_writes
            .retain(|w| w.flight_id > completed_flight);
    }

    /// Splits `[start, end)` into reader-only subranges and writer-active subranges
    /// based on currently in-flight shader writes.
    pub fn split_reader_writer(&self, start: u64, end: u64) -> PartSplit {
        if end <= start {
            return PartSplit {
                reader_ranges: Vec::new(),
                writer_ranges: Vec::new(),
            };
        }
        let mut writes: Vec<(u64, u64)> = self
            .flight_writes
            .iter()
            .filter(|w| w.overlaps(start, end))
            .map(|w| (w.start.max(start), w.end.min(end)))
            .collect();
        writes.sort_unstable();

        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (ws, we) in writes {
            if let Some(last) = merged.last_mut()
                && ws <= last.1
            {
                last.1 = last.1.max(we);
            } else {
                merged.push((ws, we));
            }
        }

        let mut readers = Vec::new();
        let mut cursor = start;
        for &(ws, we) in &merged {
            if ws > cursor {
                readers.push((cursor, ws));
            }
            cursor = cursor.max(we);
        }
        if cursor < end {
            readers.push((cursor, end));
        }

        PartSplit {
            reader_ranges: readers,
            writer_ranges: merged,
        }
    }

    /// Marks a slot/resource VA as live in-place so cold eviction will not reclaim it.
    pub fn mark_slot_live(&mut self, slot_va: u64) {
        self.live_inplace_slots.insert(slot_va);
    }

    /// Releases the liveness guard for `slot_va`.
    pub fn unmark_slot_live(&mut self, slot_va: u64) {
        self.live_inplace_slots.remove(&slot_va);
    }

    /// Returns `true` if `slot_va` is protected from cold eviction.
    pub fn is_eviction_guarded(&self, slot_va: u64) -> bool {
        self.live_inplace_slots.contains(&slot_va)
    }

    pub fn mapped_bytes(&self) -> u64 {
        self.mapped_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_in_place_config_enforces_4gib_guard_and_mode() {
        let cfg = GuestInPlaceConfig::parse_from(|k| match k {
            "STRATA_GUEST_IN_PLACE" => Some("1".into()),
            "STRATA_INPLACE_MB" => Some("8192".into()),
            _ => None,
        });
        assert!(cfg.enabled());
        assert_eq!(cfg.mode, 2);
        assert_eq!(cfg.cap_bytes, INPLACE_MAX_BYTES_4GIB);

        let cfg2 = GuestInPlaceConfig::parse_from(|k| match k {
            "STRATA_INPLACE" => Some("2".into()),
            "STRATA_INPLACE_MB" => Some("512".into()),
            _ => None,
        });
        assert!(cfg2.enabled());
        assert_eq!(cfg2.cap_bytes, 512 * 1024 * 1024);
    }

    #[test]
    fn tracker_splits_reader_writer_ranges_and_guards_eviction() {
        let cfg = GuestInPlaceConfig {
            mode: 2,
            cap_bytes: 1024 * 1024,
        };
        let mut tracker = GuestInPlaceTracker::new(cfg);
        assert!(tracker.try_map(0x1000_0000, 4096));
        assert!(!tracker.try_map(0x2000_0000, 2 * 1024 * 1024)); // exceeds cap

        tracker.record_shader_write(0x1000_0200, 0x1000_0400, 7);
        tracker.record_shader_write(0x1000_0300, 0x1000_0600, 9);
        assert_eq!(
            tracker.required_flight_for_range(0x1000_0250, 0x1000_0350),
            Some(9)
        );

        let split = tracker.split_reader_writer(0x1000_0000, 0x1000_1000);
        assert_eq!(
            split.reader_ranges,
            vec![(0x1000_0000, 0x1000_0200), (0x1000_0600, 0x1000_1000)]
        );
        assert_eq!(split.writer_ranges, vec![(0x1000_0200, 0x1000_0600)]);

        tracker.mark_slot_live(0x1000_0000);
        assert!(tracker.is_eviction_guarded(0x1000_0000));
        tracker.unmark_slot_live(0x1000_0000);
        assert!(!tracker.is_eviction_guarded(0x1000_0000));

        tracker.retire_flight(9);
        assert_eq!(
            tracker.required_flight_for_range(0x1000_0000, 0x1000_1000),
            None
        );
    }

    #[test]
    fn mapped_bytes_across_unmapped_endpoints_counts_interior() {
        let mut tracker = GuestInPlaceTracker::new(GuestInPlaceConfig {
            mode: 2,
            cap_bytes: 64 * 1024 * 1024,
        });
        assert!(tracker.try_map(0x2001_0000, 0x2_0000));
        assert_eq!(
            tracker.mapped_bytes_across_unmapped_endpoints(0x2000_0000, 0x2004_0000),
            0x2_0000
        );
    }
}
