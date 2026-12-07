//! Physical-page aliasing for transient Render Targets, Depth, and UAVs
//! (`STRATA_ALIAS_TARGETS`, safe default **off** to avoid square glass tiles /
//! white clothing blocks when transient lifetimes overlap).

/// Lifetime interval `[first_pass, last_pass]` of a transient render target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransientTargetLifetime {
    pub target_id: u64,
    pub size_bytes: u64,
    pub alignment: u64,
    pub first_pass: u32,
    pub last_pass: u32,
}

/// Physical offset assignment within the transient aliasing pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AliasedPlacement {
    pub target_id: u64,
    pub pool_offset: u64,
    pub size_bytes: u64,
}

/// Physical-page aliasing allocator for transient RTs/Depth/UAVs.
///
/// Safe default is `enabled = false` (`STRATA_ALIAS_TARGETS=0`).
#[derive(Debug)]
pub struct TransientTargetAliaser {
    pub enabled: bool,
    pub peak_pool_bytes: u64,
    pub unaliased_total_bytes: u64,
}

impl Default for TransientTargetAliaser {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_ALIAS_TARGETS")
            .map(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Self::new(enabled)
    }
}

impl TransientTargetAliaser {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            peak_pool_bytes: 0,
            unaliased_total_bytes: 0,
        }
    }

    /// Assign physical pool offsets to transient targets. When disabled, every
    /// target gets a disjoint non-overlapping offset (safe default).
    pub fn pack(&mut self, targets: &[TransientTargetLifetime]) -> Vec<AliasedPlacement> {
        self.unaliased_total_bytes = targets.iter().map(|t| t.size_bytes).sum();
        let mut placements: Vec<(TransientTargetLifetime, u64)> = Vec::with_capacity(targets.len());
        let mut out = Vec::with_capacity(targets.len());
        let mut peak = 0u64;

        for &t in targets {
            let align = t.alignment.max(65_536);
            let mut candidate = 0u64;

            if self.enabled {
                loop {
                    candidate = (candidate + align - 1) & !(align - 1);
                    let end = candidate.saturating_add(t.size_bytes);
                    let mut conflict_end = None;
                    for &(other, other_off) in &placements {
                        let lifetime_overlaps =
                            t.first_pass <= other.last_pass && other.first_pass <= t.last_pass;
                        if !lifetime_overlaps {
                            continue;
                        }
                        let other_end = other_off.saturating_add(other.size_bytes);
                        if candidate < other_end && other_off < end {
                            conflict_end =
                                Some(conflict_end.map_or(other_end, |c: u64| c.max(other_end)));
                        }
                    }
                    if let Some(next_start) = conflict_end {
                        candidate = next_start;
                    } else {
                        break;
                    }
                }
            } else {
                candidate = (peak + align - 1) & !(align - 1);
            }

            peak = peak.max(candidate.saturating_add(t.size_bytes));
            placements.push((t, candidate));
            out.push(AliasedPlacement {
                target_id: t.target_id,
                pool_offset: candidate,
                size_bytes: t.size_bytes,
            });
        }

        self.peak_pool_bytes = peak;
        out
    }

    pub fn bytes_saved(&self) -> u64 {
        self.unaliased_total_bytes
            .saturating_sub(self.peak_pool_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_non_aliased_and_enabled_aliases_disjoint_lifetimes() {
        let targets = [
            TransientTargetLifetime {
                target_id: 1,
                size_bytes: 1024 * 1024,
                alignment: 65_536,
                first_pass: 0,
                last_pass: 2,
            },
            TransientTargetLifetime {
                target_id: 2,
                size_bytes: 1024 * 1024,
                alignment: 65_536,
                first_pass: 3,
                last_pass: 5,
            },
        ];

        let mut safe = TransientTargetAliaser::new(false);
        let safe_p = safe.pack(&targets);
        assert_eq!(safe_p[0].pool_offset, 0);
        assert_eq!(safe_p[1].pool_offset, 1024 * 1024);
        assert_eq!(safe.bytes_saved(), 0);

        let mut aliased = TransientTargetAliaser::new(true);
        let aliased_p = aliased.pack(&targets);
        assert_eq!(aliased_p[0].pool_offset, 0);
        assert_eq!(aliased_p[1].pool_offset, 0);
        assert_eq!(aliased.bytes_saved(), 1024 * 1024);
    }
}
