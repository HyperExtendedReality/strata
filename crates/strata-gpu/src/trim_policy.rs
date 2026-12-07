//! Granular idle RAM/VRAM trim knobs, pressure-aware idle CPU snapshot return (#9),
//! window tails (`WINDOW_TAILS`), `ARENA_MIRROR_MAX_MB`, and automatic 256 KiB shadow
//! window cut + tiered VRAM budgets on <24 GiB RAM PCs (#10).

/// Granular idle RAM/VRAM trim knobs (`STRATA_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GranularTrimConfig {
    pub snapshot_pool_mb: u64,
    pub exact_trim: bool,
    pub dstorage_ram_accounting: bool,
    pub scratch_spare_mb: u64,
    pub pool_idle_blocks: usize,
    pub staging_spares: usize,
    pub staging_pack: bool,
    pub tile_idle_release: bool,
}

impl Default for GranularTrimConfig {
    fn default() -> Self {
        Self {
            snapshot_pool_mb: 256,
            exact_trim: true,
            dstorage_ram_accounting: true,
            scratch_spare_mb: 64,
            pool_idle_blocks: 2,
            staging_spares: 2,
            staging_pack: true,
            tile_idle_release: true,
        }
    }
}

impl GranularTrimConfig {
    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let first = |a: &str, b: &str| get(a).or_else(|| get(b));
        let u64_or = |a: &str, b: &str, def: u64| {
            first(a, b)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(def)
        };
        let bool_or = |a: &str, b: &str, def: bool| match first(a, b).as_deref().map(str::trim) {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => def,
        };
        let def = Self::default();
        Self {
            snapshot_pool_mb: u64_or(
                "STRATA_SNAPSHOT_POOL_MB",
                "STRATA_SNAPSHOT_POOL_MB",
                def.snapshot_pool_mb,
            ),
            exact_trim: bool_or("STRATA_EXACT_TRIM", "STRATA_EXACT_TRIM", def.exact_trim),
            dstorage_ram_accounting: bool_or(
                "STRATA_DSTORAGE_RAM_ACCOUNTING",
                "STRATA_DSTORAGE_RAM_ACCOUNTING",
                def.dstorage_ram_accounting,
            ),
            scratch_spare_mb: u64_or(
                "STRATA_SCRATCH_SPARE_MB",
                "STRATA_SCRATCH_SPARE_MB",
                def.scratch_spare_mb,
            ),
            pool_idle_blocks: u64_or(
                "STRATA_POOL_IDLE_BLOCKS",
                "STRATA_POOL_IDLE_BLOCKS",
                def.pool_idle_blocks as u64,
            ) as usize,
            staging_spares: u64_or(
                "STRATA_STAGING_SPARES",
                "STRATA_STAGING_SPARES",
                def.staging_spares as u64,
            ) as usize,
            staging_pack: bool_or(
                "STRATA_STAGING_PACK",
                "STRATA_STAGING_PACK",
                def.staging_pack,
            ),
            tile_idle_release: bool_or(
                "STRATA_TILE_IDLE_RELEASE",
                "STRATA_TILE_IDLE_RELEASE",
                def.tile_idle_release,
            ),
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

/// Pressure-aware idle CPU snapshot return policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdleSnapshotEntry {
    pub id: u64,
    pub bytes: u64,
    pub idle_ms: u64,
}

/// Selects idle CPU snapshots to return to the OS based on current RAM pressure
/// (`avail_ram_mb`) and `snapshot_pool_mb` ceiling.
pub fn select_snapshots_to_return(
    entries: &[IdleSnapshotEntry],
    avail_ram_mb: u64,
    pool_cap_mb: u64,
    normal_idle_ms: u64,
) -> Vec<u64> {
    // Under low available RAM (< 2 GiB), cut the idle threshold to 1/4 for aggressive return.
    let effective_idle_ms = if avail_ram_mb < 2048 {
        (normal_idle_ms / 4).max(250)
    } else if avail_ram_mb < 4096 {
        (normal_idle_ms / 2).max(500)
    } else {
        normal_idle_ms
    };

    let cap_bytes = pool_cap_mb.saturating_mul(1024 * 1024);
    let mut total_bytes: u64 = entries.iter().map(|e| e.bytes).sum();
    let mut sorted: Vec<IdleSnapshotEntry> = entries.to_vec();
    // Return oldest-idle snapshots first.
    sorted.sort_by(|a, b| b.idle_ms.cmp(&a.idle_ms));

    let mut returned = Vec::new();
    for entry in sorted {
        if entry.idle_ms >= effective_idle_ms || total_bytes > cap_bytes {
            returned.push(entry.id);
            total_bytes = total_bytes.saturating_sub(entry.bytes);
        }
    }
    returned
}

/// Window tails (`WINDOW_TAILS`), `ARENA_MIRROR_MAX_MB`, and automatic 256 KiB
/// shadow window cut + tiered VRAM budgets on <24 GiB RAM systems (#10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowWindowTierConfig {
    pub window_tails: bool,
    pub arena_mirror_max_mb: u64,
    pub shadow_window_kb: u32,
    pub vram_budget_mb: u64,
}

impl ShadowWindowTierConfig {
    pub fn compute(
        total_ram_gib: u64,
        total_vram_gib: u64,
        window_tails: bool,
        arena_mirror_max_mb: Option<u64>,
    ) -> Self {
        let shadow_window_kb = if total_ram_gib < 24 { 256 } else { 1024 };
        let vram_budget_mb = if total_vram_gib >= 20 {
            // Tier >= 20 GiB VRAM
            total_vram_gib.saturating_mul(1024).saturating_sub(1536)
        } else if total_vram_gib >= 12 {
            // Tier 12-19 GiB VRAM
            total_vram_gib.saturating_mul(1024).saturating_sub(1024)
        } else {
            total_vram_gib.saturating_mul(1024).saturating_sub(768)
        };
        let default_mirror_max = if total_ram_gib < 24 { 2048 } else { 4096 };
        Self {
            window_tails,
            arena_mirror_max_mb: arena_mirror_max_mb.unwrap_or(default_mirror_max),
            shadow_window_kb,
            vram_budget_mb,
        }
    }

    pub fn parse_from<F>(total_ram_gib: u64, total_vram_gib: u64, get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let first = |a: &str, b: &str| get(a).or_else(|| get(b));
        let window_tails =
            first("STRATA_WINDOW_TAILS", "STRATA_WINDOW_TAILS").is_some_and(|v| v.trim() == "1");
        let arena_mirror_max_mb = first("STRATA_ARENA_MIRROR_MAX_MB", "STRATA_ARENA_MIRROR_MAX_MB")
            .and_then(|v| v.trim().parse::<u64>().ok());
        Self::compute(
            total_ram_gib,
            total_vram_gib,
            window_tails,
            arena_mirror_max_mb,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granular_trim_knobs_parse_env_overrides() {
        let cfg = GranularTrimConfig::parse_from(|k| match k {
            "STRATA_SNAPSHOT_POOL_MB" => Some("128".into()),
            "STRATA_EXACT_TRIM" => Some("0".into()),
            "STRATA_STAGING_SPARES" => Some("4".into()),
            "STRATA_TILE_IDLE_RELEASE" => Some("0".into()),
            _ => None,
        });
        assert_eq!(cfg.snapshot_pool_mb, 128);
        assert!(!cfg.exact_trim);
        assert_eq!(cfg.staging_spares, 4);
        assert!(!cfg.tile_idle_release);
    }

    #[test]
    fn pressure_aware_idle_snapshot_return_accelerates_under_low_ram() {
        let entries = [
            IdleSnapshotEntry {
                id: 1,
                bytes: 64 << 20,
                idle_ms: 1500,
            },
            IdleSnapshotEntry {
                id: 2,
                bytes: 64 << 20,
                idle_ms: 300,
            },
        ];
        // Plenty of RAM -> neither hits 4000ms threshold
        assert!(select_snapshots_to_return(&entries, 8192, 512, 4000).is_empty());
        // Low RAM (< 2 GiB) -> threshold drops to 1000ms -> id=1 returned
        assert_eq!(
            select_snapshots_to_return(&entries, 1024, 512, 4000),
            vec![1]
        );
    }

    #[test]
    fn shadow_window_cuts_to_256kib_on_sub_24gib_ram_and_tiers_vram() {
        let low_ram = ShadowWindowTierConfig::parse_from(16, 12, |k| match k {
            "STRATA_WINDOW_TAILS" => Some("1".into()),
            "STRATA_ARENA_MIRROR_MAX_MB" => Some("1536".into()),
            _ => None,
        });
        assert!(low_ram.window_tails);
        assert_eq!(low_ram.shadow_window_kb, 256);
        assert_eq!(low_ram.arena_mirror_max_mb, 1536);
        assert_eq!(low_ram.vram_budget_mb, 11 * 1024);

        let high_ram = ShadowWindowTierConfig::compute(32, 24, false, None);
        assert_eq!(high_ram.shadow_window_kb, 1024);
        assert_eq!(high_ram.vram_budget_mb, 24 * 1024 - 1536);
    }
}

// ============================================================================
// 4.14 Pressure-Aware `give_back` / `excess_snapshots` for Idle CPU Snapshots
// ============================================================================

/// Pool of idle CPU snapshot buffers that honors memory pressure on `give_back()`
/// so completed submissions do not refill the pool between sweeps (`4.14`).
#[derive(Debug, Default)]
pub struct SnapshotReturnPool {
    pool_cap_bytes: u64,
    pooled: Vec<(u64, u64)>, // (snapshot_id, bytes)
    pooled_bytes: u64,
    pub dropped_on_give_back: u64,
}

impl SnapshotReturnPool {
    pub fn new(pool_cap_mb: u64) -> Self {
        Self {
            pool_cap_bytes: pool_cap_mb.saturating_mul(1024 * 1024),
            pooled: Vec::new(),
            pooled_bytes: 0,
            dropped_on_give_back: 0,
        }
    }

    /// Returns a completed submission's CPU snapshot buffer to the pool.
    /// When `under_pressure` is true or pooling would exceed `pool_cap_bytes`,
    /// the buffer is immediately released to the OS (`returns false`) instead of
    /// refilling the pool between sweeps (`4.14`).
    pub fn give_back(&mut self, snapshot_id: u64, bytes: u64, under_pressure: bool) -> bool {
        if under_pressure || self.pooled_bytes.saturating_add(bytes) > self.pool_cap_bytes {
            self.dropped_on_give_back += 1;
            return false;
        }
        self.pooled.push((snapshot_id, bytes));
        self.pooled_bytes = self.pooled_bytes.saturating_add(bytes);
        true
    }

    /// Drains and returns IDs of excess snapshots above the effective cap
    /// (which drops to 0 when `under_pressure` is true) (`4.14`).
    pub fn excess_snapshots(&mut self, under_pressure: bool) -> Vec<u64> {
        let target_cap = if under_pressure {
            0
        } else {
            self.pool_cap_bytes
        };
        let mut evicted = Vec::new();
        while self.pooled_bytes > target_cap {
            let Some((id, bytes)) = self.pooled.pop() else {
                break;
            };
            self.pooled_bytes = self.pooled_bytes.saturating_sub(bytes);
            evicted.push(id);
        }
        evicted
    }

    pub fn pooled_bytes(&self) -> u64 {
        self.pooled_bytes
    }

    pub fn len(&self) -> usize {
        self.pooled.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pooled.is_empty()
    }

    pub fn pooled_count(&self) -> usize {
        self.pooled.len()
    }
}

#[cfg(test)]
mod snapshot_give_back_tests {
    use super::*;

    #[test]
    fn give_back_and_excess_snapshots_honor_memory_pressure() {
        let mut pool = SnapshotReturnPool::new(128);
        assert!(pool.give_back(1, 64 << 20, false));
        assert!(pool.give_back(2, 64 << 20, false));
        // Over cap -> immediately released instead of pooled
        assert!(!pool.give_back(3, 16 << 20, false));
        // Under pressure -> immediately released even if small
        assert!(!pool.give_back(4, 1 << 20, true));
        assert_eq!(pool.dropped_on_give_back, 2);

        // Pressure sweep drains all pooled snapshots
        let evicted = pool.excess_snapshots(true);
        assert_eq!(evicted.len(), 2);
        assert_eq!(pool.pooled_bytes(), 0);
    }
}
