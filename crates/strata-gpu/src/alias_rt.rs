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

    #[test]
    fn safe_rt_alias_only_aliases_overlapping_guest_physical_intervals() {
        let gib = 1024 * 1024 * 1024;
        assert!(safe_rt_aliasing_enabled_from(8 * gib, |_| None));
        assert!(safe_rt_aliasing_enabled_from(12 * gib, |_| None));
        assert!(!safe_rt_aliasing_enabled_from(16 * gib, |_| None));
        assert!(!safe_rt_aliasing_enabled_from(8 * gib, |_| Some(
            "0".into()
        )));
        assert!(safe_rt_aliasing_enabled_from(24 * gib, |_| Some(
            "1".into()
        )));

        let targets = [
            GuestPhysicalTarget {
                target_id: 1,
                guest_phys_start: 0x1000_0000,
                size_bytes: 2 * 1024 * 1024,
                format: ash::vk::Format::R8G8B8A8_UNORM,
                alignment: 65_536,
            },
            // Overlaps target 1 in guest physical memory -> shares offset 0.
            GuestPhysicalTarget {
                target_id: 2,
                guest_phys_start: 0x1010_0000,
                size_bytes: 1024 * 1024,
                format: ash::vk::Format::R8G8B8A8_UNORM,
                alignment: 65_536,
            },
            // Disjoint guest physical interval -> gets its own offset.
            GuestPhysicalTarget {
                target_id: 3,
                guest_phys_start: 0x2000_0000,
                size_bytes: 1024 * 1024,
                format: ash::vk::Format::R8G8B8A8_UNORM,
                alignment: 65_536,
            },
            // Isolated format overlaps target 1, but must never be aliased.
            GuestPhysicalTarget {
                target_id: 4,
                guest_phys_start: 0x1000_0000,
                size_bytes: 1024 * 1024,
                format: ash::vk::Format::B10G11R11_UFLOAT_PACK32,
                alignment: 65_536,
            },
        ];

        let mut aliaser = GuestPhysicalPageAliaser::new(true);
        let placed = aliaser.pack(&targets);
        assert_eq!(placed[0].pool_offset, 0);
        assert_eq!(placed[1].pool_offset, 1024 * 1024);
        assert_eq!(placed[2].pool_offset, 2 * 1024 * 1024);
        assert_eq!(placed[3].pool_offset, 3 * 1024 * 1024);
        assert_eq!(aliaser.bytes_saved(), 1024 * 1024);
    }
}

/// Auto-enables safe guest-physical-page RT aliasing on GPUs with `<= 12 GiB` VRAM,
/// unless overridden by `STRATA_SAFE_RT_ALIAS`.
pub fn safe_rt_aliasing_enabled(vram_bytes: u64) -> bool {
    safe_rt_aliasing_enabled_from(vram_bytes, |k| crate::envx::var(k).ok())
}

pub fn safe_rt_aliasing_enabled_from<F: Fn(&str) -> Option<String>>(
    vram_bytes: u64,
    get: F,
) -> bool {
    const TWELVE_GIB: u64 = 12 * 1024 * 1024 * 1024;
    match get("STRATA_SAFE_RT_ALIAS") {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => vram_bytes <= TWELVE_GIB,
    }
}

/// Render target described by its guest physical address range for safe aliasing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestPhysicalTarget {
    pub target_id: u64,
    pub guest_phys_start: u64,
    pub size_bytes: u64,
    pub format: ash::vk::Format,
    pub alignment: u64,
}

/// Safe RT aliaser that only shares pool offsets between targets whose guest
/// physical intervals actually overlap, skipping formats flagged by
/// [`crate::image_pool::alias_pool_isolated`].
#[derive(Debug)]
pub struct GuestPhysicalPageAliaser {
    pub enabled: bool,
    pub peak_pool_bytes: u64,
    pub unaliased_total_bytes: u64,
}

impl GuestPhysicalPageAliaser {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            peak_pool_bytes: 0,
            unaliased_total_bytes: 0,
        }
    }

    pub fn pack(&mut self, targets: &[GuestPhysicalTarget]) -> Vec<AliasedPlacement> {
        self.unaliased_total_bytes = targets.iter().map(|t| t.size_bytes).sum();
        let mut placed: Vec<(GuestPhysicalTarget, u64)> = Vec::with_capacity(targets.len());
        let mut out = Vec::with_capacity(targets.len());
        let mut peak = 0u64;

        for &t in targets {
            let align = t.alignment.max(65_536);
            let t_end = t.guest_phys_start.saturating_add(t.size_bytes);
            let isolated = crate::image_pool::alias_pool_isolated(t.format);
            let mut pool_offset = None;

            if self.enabled && !isolated && t.size_bytes > 0 {
                for &(other, other_pool_off) in &placed {
                    if crate::image_pool::alias_pool_isolated(other.format) {
                        continue;
                    }
                    let o_end = other.guest_phys_start.saturating_add(other.size_bytes);
                    let overlaps = t.guest_phys_start < o_end && other.guest_phys_start < t_end;
                    if !overlaps {
                        continue;
                    }
                    let candidate = if t.guest_phys_start >= other.guest_phys_start {
                        other_pool_off.saturating_add(t.guest_phys_start - other.guest_phys_start)
                    } else {
                        continue;
                    };
                    if candidate.is_multiple_of(align)
                        && candidate.saturating_add(t.size_bytes)
                            <= other_pool_off.saturating_add(other.size_bytes)
                    {
                        pool_offset = Some(candidate);
                        break;
                    }
                }
            }

            let chosen = pool_offset.unwrap_or_else(|| (peak + align - 1) & !(align - 1));
            peak = peak.max(chosen.saturating_add(t.size_bytes));
            placed.push((t, chosen));
            out.push(AliasedPlacement {
                target_id: t.target_id,
                pool_offset: chosen,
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
