//! Arena & pool tile-kind census (`STRATA_TILE_KINDS=1`).
//!
//! Classifies 64 KiB arena/pool tiles by usage kind so VRAM fragmentation and
//! pool occupancy can be audited per category.

use std::collections::BTreeMap;

/// Standard 64 KiB GPU tile size.
pub const TILE_BYTES: u64 = 64 * 1024;

/// Classification of an arena/pool tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TileKind {
    ColorTarget,
    DepthStencil,
    BlockCompressedTexture,
    UncompressedTexture,
    Buffer,
    RayTracingBvh,
    FreeHole,
    Unknown,
}

impl TileKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ColorTarget => "color_rt",
            Self::DepthStencil => "depth_stencil",
            Self::BlockCompressedTexture => "bc_tex",
            Self::UncompressedTexture => "raw_tex",
            Self::Buffer => "buffer",
            Self::RayTracingBvh => "rt_bvh",
            Self::FreeHole => "free_hole",
            Self::Unknown => "unknown",
        }
    }
}

/// Counts of tiles and bytes per `TileKind`.
#[derive(Debug, Default, Clone)]
pub struct TileKindCensus {
    counts: BTreeMap<TileKind, u64>,
}

impl TileKindCensus {
    pub fn env_enabled() -> bool {
        crate::envx::var("STRATA_TILE_KINDS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    }

    pub fn add_tiles(&mut self, kind: TileKind, tiles: u64) {
        *self.counts.entry(kind).or_default() += tiles;
    }

    pub fn remove_tiles(&mut self, kind: TileKind, tiles: u64) {
        let entry = self.counts.entry(kind).or_default();
        *entry = entry.saturating_sub(tiles);
    }

    pub fn tiles(&self, kind: TileKind) -> u64 {
        self.counts.get(&kind).copied().unwrap_or(0)
    }

    pub fn total_tiles(&self) -> u64 {
        self.counts.values().sum()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_tiles().saturating_mul(TILE_BYTES)
    }

    pub fn format_dump(&self) -> String {
        let mut lines = Vec::with_capacity(self.counts.len() + 1);
        lines.push(format!(
            "tile-kinds total={} tiles ({:.2} MiB)",
            self.total_tiles(),
            self.total_bytes() as f64 / (1024.0 * 1024.0)
        ));
        for (kind, &tiles) in &self.counts {
            if tiles > 0 {
                let mib = (tiles * TILE_BYTES) as f64 / (1024.0 * 1024.0);
                lines.push(format!(
                    "  {:14} {:8} tiles ({:7.2} MiB)",
                    kind.name(),
                    tiles,
                    mib
                ));
            }
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_and_dumps_tile_kinds() {
        let mut census = TileKindCensus::default();
        census.add_tiles(TileKind::BlockCompressedTexture, 160); // 10 MiB
        census.add_tiles(TileKind::FreeHole, 16); // 1 MiB
        census.remove_tiles(TileKind::FreeHole, 8);
        assert_eq!(census.tiles(TileKind::FreeHole), 8);
        assert_eq!(census.total_tiles(), 168);
        let dump = census.format_dump();
        assert!(dump.contains("bc_tex"));
        assert!(dump.contains("free_hole"));
    }
}
