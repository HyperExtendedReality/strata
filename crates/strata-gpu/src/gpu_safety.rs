//! GPU safety, bounds, and arithmetic overflow hardening helpers (G3).
//!
//! Covers:
//! - Shift-overflow guards in `subresource` / mip-extent calculations on large mip levels.
//! - Zero-length and overflow range guards.
//! - Pipeline stream subobject bounds validation.
//! - `joined_piece_runs` preserving the lowest `from` offset when merging runs.
//! - Checked-addition forward-progress guards in committed memory queries.

/// Checked mip extent (`max(1, base >> mip)`) that guards against shift overflow
/// when `mip >= 32`.
#[inline]
pub fn mip_extent_checked(base: u32, mip: u32) -> u32 {
    if mip >= 32 { 1 } else { (base >> mip).max(1) }
}

/// Checked D3D12 subresource index calculation:
/// `mip + array_slice * mip_levels + plane_slice * mip_levels * array_size`.
/// Returns `None` on overflow or out-of-bounds indices.
#[inline]
pub fn subresource_index_checked(
    mip: u32,
    array_slice: u32,
    plane_slice: u32,
    mip_levels: u32,
    array_size: u32,
) -> Option<u32> {
    if mip_levels == 0 || array_size == 0 || mip >= mip_levels || array_slice >= array_size {
        return None;
    }
    let slice_term = array_slice.checked_mul(mip_levels)?;
    let plane_stride = mip_levels.checked_mul(array_size)?;
    let plane_term = plane_slice.checked_mul(plane_stride)?;
    mip.checked_add(slice_term)?.checked_add(plane_term)
}

/// Validates a non-empty `[start, start + len)` byte range without overflow.
/// Returns `None` if `len == 0` or `start + len` overflows `u64`.
#[inline]
pub fn checked_byte_range(start: u64, len: u64) -> Option<(u64, u64)> {
    if len == 0 {
        return None;
    }
    let end = start.checked_add(len)?;
    Some((start, end))
}

/// Validates that a pipeline state stream subobject at `offset` of size
/// `subobject_size` lies completely within `stream` without integer overflow.
#[inline]
pub fn validate_pipeline_stream_subobject(
    stream: &[u8],
    offset: usize,
    subobject_size: usize,
) -> Option<&[u8]> {
    if subobject_size == 0 {
        return None;
    }
    let end = offset.checked_add(subobject_size)?;
    stream.get(offset..end)
}

/// A contiguous piece run `[from, to)` used when coalescing memory/buffer pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PieceRun {
    pub from: u64,
    pub to: u64,
}

/// Merges overlapping or adjacent [`PieceRun`]s while preserving the lowest
/// `from` offset of every merged run and dropping zero-length/inverted runs.
pub fn joined_piece_runs(mut runs: Vec<PieceRun>) -> Vec<PieceRun> {
    runs.retain(|r| r.from < r.to);
    if runs.is_empty() {
        return runs;
    }
    runs.sort_unstable_by_key(|r| (r.from, r.to));
    let mut out: Vec<PieceRun> = Vec::with_capacity(runs.len());
    for run in runs {
        if let Some(last) = out.last_mut() {
            if run.from <= last.to {
                last.from = last.from.min(run.from);
                last.to = last.to.max(run.to);
                continue;
            }
        }
        out.push(run);
    }
    out
}

/// Checked forward-progress guard for committed memory query loops.
/// Returns `Some(next_cursor)` only when `step > 0`, `cursor + step` does not
/// overflow, and `next_cursor <= limit` (clamping to `limit` if within bounds).
#[inline]
pub fn checked_committed_memory_advance(cursor: u64, step: u64, limit: u64) -> Option<u64> {
    if step == 0 || cursor >= limit {
        return None;
    }
    let next = cursor.checked_add(step)?;
    Some(next.min(limit))
}

/// Returns `true` when live texture index vertex-stream bounding is enabled
/// (`STRATA_STREAM_BOUND`, default `true`).
pub fn stream_bound_enabled() -> bool {
    crate::envx::var("STRATA_STREAM_BOUND")
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
        .unwrap_or(true)
}

/// Live index of active texture base virtual addresses used to bound
/// vertex-stream shadow copies up to the next live texture in use (4.5).
#[derive(Debug, Default, Clone)]
pub struct LiveTextureStreamIndex {
    pub enabled: bool,
    live_texture_vas: std::collections::BTreeSet<u64>,
}

impl LiveTextureStreamIndex {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            live_texture_vas: std::collections::BTreeSet::new(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(stream_bound_enabled())
    }

    pub fn register_texture(&mut self, base_va: u64) {
        self.live_texture_vas.insert(base_va);
    }

    pub fn unregister_texture(&mut self, base_va: u64) -> bool {
        self.live_texture_vas.remove(&base_va)
    }

    pub fn live_count(&self) -> usize {
        self.live_texture_vas.len()
    }

    /// Bounds a vertex-stream shadow copy `[stream_va, stream_va + requested_len)`
    /// so it does not overrun into the next live texture address in use.
    pub fn bound_vertex_stream_copy(&self, stream_va: u64, requested_len: u64) -> u64 {
        if !self.enabled || requested_len == 0 {
            return requested_len;
        }
        let Some(&next_tex_va) = self
            .live_texture_vas
            .range((
                std::ops::Bound::Excluded(stream_va),
                std::ops::Bound::Unbounded,
            ))
            .next()
        else {
            return requested_len;
        };
        requested_len.min(next_tex_va.saturating_sub(stream_va))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_and_subresource_guards_handle_large_values() {
        assert_eq!(mip_extent_checked(1024, 0), 1024);
        assert_eq!(mip_extent_checked(1024, 32), 1);
        assert_eq!(mip_extent_checked(1024, 99), 1);
        assert_eq!(subresource_index_checked(2, 1, 0, 4, 2), Some(6));
        assert_eq!(subresource_index_checked(4, 0, 0, 4, 2), None);
        assert_eq!(subresource_index_checked(0, 0, u32::MAX, 16, 16), None);
    }

    #[test]
    fn range_and_stream_bounds_guards() {
        assert_eq!(checked_byte_range(0x1000, 0), None);
        assert_eq!(checked_byte_range(u64::MAX, 1), None);
        assert_eq!(checked_byte_range(0x1000, 64), Some((0x1000, 0x1040)));

        let stream = [0u8; 32];
        assert!(validate_pipeline_stream_subobject(&stream, 0, 0).is_none());
        assert!(validate_pipeline_stream_subobject(&stream, 24, 16).is_none());
        assert!(validate_pipeline_stream_subobject(&stream, usize::MAX, 4).is_none());
        assert_eq!(
            validate_pipeline_stream_subobject(&stream, 8, 16).map(|s| s.len()),
            Some(16)
        );
    }

    #[test]
    fn joined_piece_runs_preserves_lowest_from_and_drops_empty() {
        let merged = joined_piece_runs(vec![
            PieceRun { from: 200, to: 300 },
            PieceRun { from: 100, to: 220 },
            PieceRun { from: 500, to: 500 }, // empty
            PieceRun { from: 300, to: 400 },
        ]);
        assert_eq!(merged, vec![PieceRun { from: 100, to: 400 }]);
    }

    #[test]
    fn committed_memory_advance_guarantees_forward_progress() {
        assert_eq!(checked_committed_memory_advance(0, 0, 4096), None);
        assert_eq!(checked_committed_memory_advance(4096, 64, 4096), None);
        assert_eq!(
            checked_committed_memory_advance(u64::MAX - 4, 16, u64::MAX),
            None
        );
        assert_eq!(checked_committed_memory_advance(0, 4096, 8192), Some(4096));
    }

    #[test]
    fn live_texture_stream_index_bounds_vertex_stream_copies() {
        let mut idx = LiveTextureStreamIndex::new(true);
        idx.register_texture(0x1001_0000);
        idx.register_texture(0x1008_0000);
        assert_eq!(idx.bound_vertex_stream_copy(0x1000_0000, 0x40000), 0x10000);
        assert_eq!(idx.bound_vertex_stream_copy(0x1001_0000, 0x80000), 0x70000);
        assert!(idx.unregister_texture(0x1001_0000));
        assert_eq!(idx.bound_vertex_stream_copy(0x1000_0000, 0x40000), 0x40000);
    }
}
