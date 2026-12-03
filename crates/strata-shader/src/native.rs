//! Per-draw native compute/graphics pipeline variant selection
//! (`STRATA_NATIVE_COMPUTE`, `STRATA_NATIVE_GRAPHICS`) and fixed NGG triangle
//! translation.
//!
//! Enables selecting specialized native pipeline variants per draw/dispatch
//! (e.g., Wave32 vs Wave64, early-depth, procedural NGG triangle expansion)
//! and fixes NGG triangle primitive export winding and index clamping.

use std::collections::HashMap;

/// Returns `true` when `STRATA_NATIVE_COMPUTE` (or `STRATA_NATIVE_COMPUTE`) is enabled.
/// Default: `true`.
pub fn native_compute_enabled() -> bool {
    let strata = std::env::var_os("STRATA_NATIVE_COMPUTE").is_none_or(|v| v != "0");
    strata
}

/// Returns `true` when `STRATA_NATIVE_GRAPHICS` (or `STRATA_NATIVE_GRAPHICS`) is enabled.
/// Default: `true`.
pub fn native_graphics_enabled() -> bool {
    let strata = std::env::var_os("STRATA_NATIVE_GRAPHICS").is_none_or(|v| v != "0");
    strata
}

/// Per-draw pipeline variant key for native compute/graphics selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeVariantKey {
    /// Base shader/pipeline digest.
    pub pipeline_hash: u64,
    /// True for compute, false for graphics.
    pub is_compute: bool,
    /// Active wavefront size (`32` or `64`).
    pub wave_size: u32,
    /// Active primitive topology code (0 for compute).
    pub topology: u8,
    /// True when `ForceEarlyDepthStencil` is active for this draw.
    pub early_depth: bool,
    /// True when NGG procedural triangle translation is active.
    pub ngg_triangle: bool,
}

/// Selected native pipeline variant handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeVariantHandle {
    pub variant_id: u32,
    pub key: NativeVariantKey,
}

/// Per-draw native pipeline variant selector/cache.
#[derive(Debug, Default)]
pub struct NativePipelineSelector {
    variants: HashMap<NativeVariantKey, u32>,
    next_id: u32,
}

impl NativePipelineSelector {
    pub fn new() -> Self {
        Self {
            variants: HashMap::new(),
            next_id: 1,
        }
    }

    /// Selects or allocates a native pipeline variant for `key`.
    /// Returns `None` if the corresponding native mode is disabled via env.
    pub fn select(&mut self, key: NativeVariantKey) -> Option<NativeVariantHandle> {
        if key.is_compute && !native_compute_enabled() {
            return None;
        }
        if !key.is_compute && !native_graphics_enabled() {
            return None;
        }
        let variant_id = *self.variants.entry(key).or_insert_with(|| {
            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            id
        });
        Some(NativeVariantHandle { variant_id, key })
    }

    /// Number of cached native pipeline variants.
    pub fn len(&self) -> usize {
        self.variants.len()
    }

    pub fn is_empty(&self) -> bool {
        self.variants.is_empty()
    }
}

/// Configuration for fixed NGG triangle primitive translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NggTriangleConfig {
    /// Maximum vertices per NGG workgroup (clamped to 256).
    pub max_verts: u32,
    /// Maximum primitives per NGG workgroup (clamped to 256).
    pub max_prims: u32,
    /// True if winding order must be flipped (e.g., CW -> CCW).
    pub flip_winding: bool,
    /// True if null/culled primitives (bit 0 of RDNA2 `exp prim` payload) are skipped.
    pub cull_null_prims: bool,
}

impl Default for NggTriangleConfig {
    fn default() -> Self {
        Self {
            max_verts: 256,
            max_prims: 256,
            flip_winding: false,
            cull_null_prims: true,
        }
    }
}

/// Decoded and fixed NGG triangle primitive export (`exp prim`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NggTrianglePrim {
    /// Vertex indices `[i0, i1, i2]` clamped to `0..max_verts`.
    pub indices: [u16; 3],
    /// True if the primitive is culled (null primitive bit set).
    pub culled: bool,
}

/// Decodes an RDNA2 `exp prim` 32-bit payload into a fixed [`NggTrianglePrim`].
///
/// RDNA2 `exp prim` layout:
/// - bit 0: `null_prim` (1 = culled)
/// - bits 1..=9: `index0` (9 bits)
/// - bits 10..=18: `index1` (9 bits)
/// - bits 19..=27: `index2` (9 bits)
#[inline]
pub fn fix_ngg_triangle_prim_export(payload: u32, cfg: NggTriangleConfig) -> NggTrianglePrim {
    let culled = cfg.cull_null_prims && ((payload & 1) != 0);
    let max_v = cfg.max_verts.clamp(1, 256) as u16;
    let i0 = (((payload >> 1) & 0x1ff) as u16).min(max_v - 1);
    let i1 = (((payload >> 10) & 0x1ff) as u16).min(max_v - 1);
    let i2 = (((payload >> 19) & 0x1ff) as u16).min(max_v - 1);
    let indices = if cfg.flip_winding {
        [i0, i2, i1]
    } else {
        [i0, i1, i2]
    };
    NggTrianglePrim { indices, culled }
}

/// Translates a batch of raw RDNA2 NGG `exp prim` payloads into live triangle
/// index triples, filtering culled primitives and enforcing vertex bounds.
pub fn translate_ngg_triangle_draw(
    prim_payloads: &[u32],
    cfg: NggTriangleConfig,
) -> Vec<[u16; 3]> {
    let limit = cfg.max_prims.min(256) as usize;
    let mut out = Vec::with_capacity(prim_payloads.len().min(limit));
    for &payload in prim_payloads.iter().take(limit) {
        let prim = fix_ngg_triangle_prim_export(payload, cfg);
        if !prim.culled {
            out.push(prim.indices);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_selector_deduplicates_identical_keys_and_splits_variants() {
        let mut sel = NativePipelineSelector::new();
        let k1 = NativeVariantKey {
            pipeline_hash: 0x1111,
            is_compute: false,
            wave_size: 32,
            topology: 4,
            early_depth: true,
            ngg_triangle: true,
        };
        let k2 = NativeVariantKey {
            early_depth: false,
            ..k1
        };
        let h1a = sel.select(k1).expect("enabled");
        let h1b = sel.select(k1).expect("cached");
        let h2 = sel.select(k2).expect("distinct");
        assert_eq!(h1a.variant_id, h1b.variant_id);
        assert_ne!(h1a.variant_id, h2.variant_id);
        assert_eq!(sel.len(), 2);
    }

    #[test]
    fn ngg_triangle_translation_clamps_indices_flips_winding_and_culls_nulls() {
        let live_payload = (1u32 << 1) | (2u32 << 10) | (300u32 << 19);
        let culled_payload = 1u32 | (0u32 << 1) | (1u32 << 10) | (2u32 << 19);
        let cfg = NggTriangleConfig {
            max_verts: 64,
            max_prims: 16,
            flip_winding: true,
            cull_null_prims: true,
        };
        let tris = translate_ngg_triangle_draw(&[live_payload, culled_payload], cfg);
        assert_eq!(tris.len(), 1);
        // i0=1, i1=2, i2=clamped(300 -> 63), flipped => [1, 63, 2]
        assert_eq!(tris[0], [1, 63, 2]);
    }
}
