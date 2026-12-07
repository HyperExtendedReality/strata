//! Detailed XMem per-category physical allocation breakdown telemetry.
//!
//! Tracks live and peak physical allocations grouped by Xbox/GDK memory
//! category (graphics, audio, streaming, heap, title scratch, system) so
//! 16 GB RAM budgets can be audited accurately.

use std::collections::BTreeMap;

/// Allocation category for XMem physical/virtual memory accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum XMemCategory {
    GraphicsTexture,
    GraphicsBuffer,
    GraphicsRenderTarget,
    Audio,
    StreamingPager,
    TitleHeap,
    SystemReserved,
    Unknown,
}

impl XMemCategory {
    pub const fn label(self) -> &'static str {
        match self {
            Self::GraphicsTexture => "gfx_texture",
            Self::GraphicsBuffer => "gfx_buffer",
            Self::GraphicsRenderTarget => "gfx_rt",
            Self::Audio => "audio",
            Self::StreamingPager => "streaming",
            Self::TitleHeap => "title_heap",
            Self::SystemReserved => "system",
            Self::Unknown => "unknown",
        }
    }

    /// Maps an Xbox XMem allocator tag / attributes byte to a category.
    pub const fn from_allocator_id(id: u8) -> Self {
        match id {
            0x01 | 0x02 => Self::GraphicsTexture,
            0x03 | 0x04 => Self::GraphicsBuffer,
            0x05 => Self::GraphicsRenderTarget,
            0x06 | 0x07 => Self::Audio,
            0x08 | 0x09 => Self::StreamingPager,
            0x0A..=0x1F => Self::TitleHeap,
            0x20..=0x2F => Self::SystemReserved,
            _ => Self::Unknown,
        }
    }
}

/// Live & peak accounting for one XMem category.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CategoryStats {
    pub live_allocs: u64,
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub total_allocs: u64,
}

/// Per-category XMem allocation breakdown tracker.
#[derive(Debug, Default, Clone)]
pub struct XMemBreakdown {
    categories: BTreeMap<XMemCategory, CategoryStats>,
}

impl XMemBreakdown {
    pub fn record_alloc(&mut self, category: XMemCategory, bytes: u64) {
        let entry = self.categories.entry(category).or_default();
        entry.live_allocs = entry.live_allocs.saturating_add(1);
        entry.total_allocs = entry.total_allocs.saturating_add(1);
        entry.live_bytes = entry.live_bytes.saturating_add(bytes);
        entry.peak_bytes = entry.peak_bytes.max(entry.live_bytes);
    }

    pub fn record_free(&mut self, category: XMemCategory, bytes: u64) {
        let entry = self.categories.entry(category).or_default();
        entry.live_allocs = entry.live_allocs.saturating_sub(1);
        entry.live_bytes = entry.live_bytes.saturating_sub(bytes);
    }

    pub fn stats(&self, category: XMemCategory) -> CategoryStats {
        self.categories.get(&category).copied().unwrap_or_default()
    }

    pub fn total_live_bytes(&self) -> u64 {
        self.categories.values().map(|s| s.live_bytes).sum()
    }

    pub fn format_report(&self) -> String {
        let mut lines = Vec::with_capacity(self.categories.len() + 1);
        lines.push(format!(
            "xmem-breakdown total={:.2} MiB",
            self.total_live_bytes() as f64 / (1024.0 * 1024.0)
        ));
        for (cat, st) in &self.categories {
            lines.push(format!(
                "  {:14} live={:8.2} MiB peak={:8.2} MiB allocs={} (total {})",
                cat.label(),
                st.live_bytes as f64 / (1024.0 * 1024.0),
                st.peak_bytes as f64 / (1024.0 * 1024.0),
                st.live_allocs,
                st.total_allocs
            ));
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_categories_and_formats_report() {
        let mut bd = XMemBreakdown::default();
        bd.record_alloc(XMemCategory::from_allocator_id(0x01), 64 * 1024 * 1024);
        bd.record_alloc(XMemCategory::StreamingPager, 128 * 1024 * 1024);
        bd.record_free(XMemCategory::StreamingPager, 32 * 1024 * 1024);

        assert_eq!(
            bd.stats(XMemCategory::GraphicsTexture).live_bytes,
            64 * 1024 * 1024
        );
        assert_eq!(
            bd.stats(XMemCategory::StreamingPager).live_bytes,
            96 * 1024 * 1024
        );
        assert_eq!(
            bd.stats(XMemCategory::StreamingPager).peak_bytes,
            128 * 1024 * 1024
        );
        assert_eq!(bd.total_live_bytes(), 160 * 1024 * 1024);

        let report = bd.format_report();
        assert!(report.contains("gfx_texture"));
        assert!(report.contains("streaming"));
    }
}
